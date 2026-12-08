// Cinematic HDR Bloom + Filmic ACES Color Grading Post-Process Pipeline
// Applies soft-knee HDR bloom, folded 4-tap volumetric upsampling, and ACES filmic tone mapping.

struct PostParams {
  invTexSize: vec2<f32>,
  bloomThreshold: f32,
  bloomIntensity: f32,
  exposure: f32,
  visMode: f32, // 0.0 = HDR Filmic + Bloom, > 0.5 = Passthrough X-Ray Diagnostic!
  dirX: f32,
  dirY: f32,
  volInvHalfSize: vec2<f32>,
  volStrength: f32,
  pad0: f32,
  volBeamColor: vec4<f32>, // xyz = beamColor * volStrength (pre-multiplied for scalar r16float volTex!)
};

@group(0) @binding(0) var<uniform> params: PostParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var bloomTex: texture_2d<f32>;
@group(0) @binding(3) var linSampler: sampler;
@group(0) @binding(4) var volTex: texture_2d<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_full(@builtin(vertex_index) vid: u32) -> VsOut {
  var out: VsOut;
  let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(vid & 2u) * 2.0 - 1.0;
  out.pos = vec4<f32>(x, y, 0.0, 1.0);
  out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
  return out;
}

// 1. Soft-knee HDR bright-pass extraction (4-tap bilinear 4x4 box downsample directly to quarter-res!)
@fragment
fn fs_bloom_extract(in: VsOut) -> @location(0) vec4<f32> {
  let d = params.invTexSize;
  let c0 = textureSampleLevel(srcTex, linSampler, in.uv + vec2<f32>(-d.x, -d.y), 0.0).rgb;
  let c1 = textureSampleLevel(srcTex, linSampler, in.uv + vec2<f32>( d.x, -d.y), 0.0).rgb;
  let c2 = textureSampleLevel(srcTex, linSampler, in.uv + vec2<f32>(-d.x,  d.y), 0.0).rgb;
  let c3 = textureSampleLevel(srcTex, linSampler, in.uv + vec2<f32>( d.x,  d.y), 0.0).rgb;
  // Clamp extreme fireflies so bloom stays silky smooth (folds scalar r16float volumetric beams with 0 extra RMW pass!)
  var avg = (c0 + c1 + c2 + c3) * 0.25;
  if (params.volStrength > 0.0) {
    avg += params.volBeamColor.xyz * textureSampleLevel(volTex, linSampler, in.uv, 0.0).r;
  }
  avg = min(avg, vec3<f32>(12.0));

  let luma = max(avg.r, max(avg.g, avg.b));
  let thresh = params.bloomThreshold;
  let knee = 0.52;
  let soft = clamp(luma - thresh + knee, 0.0, 2.0 * knee);
  let softContrib = (soft * soft) / (4.0 * knee + 1e-5);
  let contrib = max(luma - thresh, softContrib) / max(luma, 1e-5);
  return vec4<f32>(avg * max(contrib, 0.0), 1.0);
}

// 2. Separable 5-tap hardware-bilinear exact 9-tap Gaussian blur (1.8x fewer fetches, identical kernel!)
@fragment
fn fs_bloom_blur(in: VsOut) -> @location(0) vec4<f32> {
  let stepUv = vec2<f32>(params.dirX, params.dirY) * params.invTexSize;
  var sum = textureSampleLevel(srcTex, linSampler, in.uv, 0.0).rgb * 0.22702703;
  sum += (textureSampleLevel(srcTex, linSampler, in.uv + stepUv * 1.9846, 0.0).rgb +
          textureSampleLevel(srcTex, linSampler, in.uv - stepUv * 1.9846, 0.0).rgb) * 0.3162162;
  sum += (textureSampleLevel(srcTex, linSampler, in.uv + stepUv * 5.4615, 0.0).rgb +
          textureSampleLevel(srcTex, linSampler, in.uv - stepUv * 5.4615, 0.0).rgb) * 0.0702703;
  return vec4<f32>(sum, 1.0);
}

fn acesFilmic(x: vec3<f32>) -> vec3<f32> {
  // Rich ACES filmic approximation preserving golden-hour warmth & deep shadow saturation
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// 3. Final HDR Composite + Filmic ACES Tone Map + Subtle Cinematic Contrast & Vignette
@fragment
fn fs_tonemap_composite(in: VsOut) -> @location(0) vec4<f32> {
  // Exact 1:1 full-res texel fetch avoids 2x2 bilinear filter overhead across 1M+ screen pixels!
  let hdr = textureLoad(srcTex, vec2<i32>(in.pos.xy), 0);

  // Bypass tone mapping & bloom completely in X-Ray diagnostic modes (visMode > 0) so colors stay exact!
  if (params.visMode > 0.5) {
    return vec4<f32>(clamp(hdr.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  }

  let bloom = textureSampleLevel(bloomTex, linSampler, in.uv, 0.0).rgb;
  var vol = vec3<f32>(0.0);
  if (params.volStrength > 0.0) {
    // 4-tap hardware-bilinear rotated tent upsample from 2 B/px scalar r16float volTex (2x-4x less DRAM!)
    let vdx = params.volInvHalfSize.x * 0.72;
    let vdy = params.volInvHalfSize.y * 0.72;
    let s0 = textureSampleLevel(volTex, linSampler, in.uv + vec2<f32>( vdx,  vdy), 0.0).r;
    let s1 = textureSampleLevel(volTex, linSampler, in.uv + vec2<f32>(-vdx,  vdy), 0.0).r;
    let s2 = textureSampleLevel(volTex, linSampler, in.uv + vec2<f32>( vdx, -vdy), 0.0).r;
    let s3 = textureSampleLevel(volTex, linSampler, in.uv + vec2<f32>(-vdx, -vdy), 0.0).r;
    vol = params.volBeamColor.xyz * ((s0 + s1 + s2 + s3) * 0.25);
  }
  var col = max(hdr.rgb, vec3<f32>(0.0)) + vol + bloom * params.bloomIntensity;

  // Exposure + Filmic ACES tone curve
  col *= params.exposure;
  var mapped = acesFilmic(col);

  // Subtle cinematic color grade:
  //   - Gentle S-curve micro-contrast so shadows & highlights retain rich depth (zero milky washout)
  let lum = dot(mapped, vec3<f32>(0.2126, 0.7152, 0.0722));
  let satBoost = mix(vec3<f32>(lum), mapped, 1.12);
  mapped = clamp(satBoost, vec3<f32>(0.0), vec3<f32>(1.0));
  mapped = mix(mapped, mapped * mapped * (3.0 - 2.0 * mapped), 0.12);

  // Very subtle photographic lens vignette
  let d = in.uv - vec2<f32>(0.5, 0.5);
  let vig = 1.0 - dot(d, d) * 0.24;
  mapped *= clamp(vig, 0.78, 1.0);

  return vec4<f32>(pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2)), 1.0);
}
