// Generic Shadow-Mapped 3D Volumetric Light Scattering Pass
// Ray-marches interleaved-gradient-jittered samples through the live directional shadow map
// with analytical shadow-frustum ray clipping and a compile-time density hook.
// Composed with a scene-provided `evalVolumetricZoneDensity(wp: vec3<f32>) -> f32` hook!

struct VolParams {
  invViewProj: mat4x4<f32>,
  shadowViewProj: mat4x4<f32>,
  camPosAndTime: vec4<f32>,     // xyz = camPos, w = timeSec
  sunDirAndStrength: vec4<f32>, // xyz = sunDir, w = intensity
  resInfo: vec4<f32>,           // x = fullW, y = fullH, z = maxRayDist, w = visMode
  beamColorAndParam: vec4<f32>, // xyz = RGB beam color, w = user scene param
};

@group(0) @binding(0) var<uniform> vp: VolParams;
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var shadowMapTex: texture_depth_2d;
@group(0) @binding(3) var shadowCmpSampler: sampler_comparison;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) ndc: vec2<f32>,
  @location(2) @interpolate(flat) uvCam: vec3<f32>,
};

@vertex
fn vs_vol(@builtin(vertex_index) vid: u32) -> VsOut {
  var out: VsOut;
  let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(vid & 2u) * 2.0 - 1.0;
  out.pos = vec4<f32>(x, y, 0.0, 1.0);
  out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
  out.ndc = vec2<f32>(x, y);
  // Hoist constant camera shadow-space origin once per fullscreen triangle (saves 250K-300K mat4 muls/frame!)
  let sCam = (vp.shadowViewProj * vec4<f32>(vp.camPosAndTime.xyz, 1.0)).xyz;
  out.uvCam = vec3<f32>(sCam.x * 0.5 + 0.5, 0.5 - sCam.y * 0.5, sCam.z - 0.0008);
  return out;
}

fn ign(p: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn henyeyGreenstein(cosTheta: f32, g: f32) -> f32 {
  let g2 = g * g;
  let denom = max(1.0 + g2 - 2.0 * g * cosTheta, 0.05);
  let invSqrtD = inverseSqrt(denom);
  return (1.0 - g2) * (0.25 / 3.14159265) * (invSqrtD * invSqrtD * invSqrtD);
}

@fragment
fn fs_vol(in: VsOut) -> @location(0) vec4<f32> {
  if (vp.sunDirAndStrength.w <= 0.0 || vp.resInfo.w > 0.5) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }
  let fullSize = vec2<i32>(i32(vp.resInfo.x), i32(vp.resInfo.y));
  let fc = clamp(vec2<i32>(in.uv * vec2<f32>(fullSize)), vec2<i32>(0), fullSize - vec2<i32>(1));
  let depth = textureLoad(depthTex, fc, 0);

  let pHit = vp.invViewProj * vec4<f32>(in.ndc, min(depth, 0.99995), 1.0);
  let worldHit = pHit.xyz / pHit.w;

  let rayVec = worldHit - vp.camPosAndTime.xyz;
  let rayLen2 = dot(rayVec, rayVec);
  let invHitDist = inverseSqrt(max(rayLen2, 1e-8));
  let hitDist = rayLen2 * invHitDist;
  let rayDir = rayVec * invHitDist;
  let marchDist = min(hitDist, vp.resInfo.z);

  let sunDir = vp.sunDirAndStrength.xyz;
  let cosTheta = dot(rayDir, sunDir);
  let phase = henyeyGreenstein(cosTheta, 0.68) * 1.55 + 0.07;

  let jitter = ign(in.pos.xy);
  // Constant physical step spacing (~maxRayDist/20): far rays (>= maxRayDist) march full 20 steps
  // (bit-exact!), while near/mid geometry (15-60m) marches 4-10 steps at identical or finer spacing!
  let maxRay = max(vp.resInfo.z, 1.0);
  let numSteps: i32 = clamp(i32(ceil(marchDist * (20.0 / maxRay))), 4, 20);
  let dt = marchDist / f32(numSteps);
  let wStep = rayDir * dt;

  // 3x3 shadow-space ray step (skips w=0 column) using vertex-hoisted uvCam!
  let sDir = vp.shadowViewProj[0].xyz * wStep.x
           + vp.shadowViewProj[1].xyz * wStep.y
           + vp.shadowViewProj[2].xyz * wStep.z;
  let uvDir = vec3<f32>(sDir.x * 0.5, -sDir.y * 0.5, sDir.z);
  let suv0 = in.uvCam + uvDir * jitter;
  let wp0 = vp.camPosAndTime.xyz + wStep * jitter;

  // Branchless vectorized slab clip of [0..numSteps-1] against shadow box [0.005..0.995]x[0.005..0.995]x[0..1]
  // Eliminates dynamic vector-component indexing and per-axis branching!
  let bMin = vec3<f32>(0.005, 0.005, 0.0);
  let bMax = vec3<f32>(0.995, 0.995, 1.0);
  let safeD = select(uvDir, vec3<f32>(1e-7), abs(uvDir) < vec3<f32>(1e-7));
  let invD = vec3<f32>(1.0) / safeD;
  let tA = (bMin - suv0) * invD;
  let tB = (bMax - suv0) * invD;
  let tMin3 = min(tA, tB);
  let tMax3 = max(tA, tB);
  let tLo = max(0.0, max(tMin3.x, max(tMin3.y, tMin3.z)));
  let tHi = min(f32(numSteps - 1), min(tMax3.x, min(tMax3.y, tMax3.z)));

  let iStart = max(0, i32(ceil(tLo)));
  let iEnd = min(numSteps - 1, i32(floor(tHi)));
  if (iStart > iEnd) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }

  var suvPos = suv0 + uvDir * f32(iStart);
  var wp = wp0 + wStep * f32(iStart);
  let uvDir2 = uvDir * 2.0;
  let uvDir3 = uvDir * 3.0;
  let uvDir4 = uvDir * 4.0;
  let wStep2 = wStep * 2.0;
  let wStep3 = wStep * 3.0;
  let wStep4 = wStep * 4.0;
  var accum = 0.0;
  // 4-wide unrolled parallel shadow-fetch loop: keeps 4 shadowMapTex taps in flight per iteration,
  // skipping all 4 density calls in 1 branch when fully shadowed and pipelining branchlessly when sunlit!
  var i: i32 = iStart;
  while (i + 3 <= iEnd) {
    let suv1 = suvPos + uvDir;
    let suv2 = suvPos + uvDir2;
    let suv3 = suvPos + uvDir3;
    let lit0 = textureSampleCompareLevel(shadowMapTex, shadowCmpSampler, suvPos.xy, suvPos.z);
    let lit1 = textureSampleCompareLevel(shadowMapTex, shadowCmpSampler, suv1.xy, suv1.z);
    let lit2 = textureSampleCompareLevel(shadowMapTex, shadowCmpSampler, suv2.xy, suv2.z);
    let lit3 = textureSampleCompareLevel(shadowMapTex, shadowCmpSampler, suv3.xy, suv3.z);
    if (lit0 + lit1 + lit2 + lit3 > 0.001) {
      accum += lit0 * evalVolumetricZoneDensity(wp)
             + lit1 * evalVolumetricZoneDensity(wp + wStep)
             + lit2 * evalVolumetricZoneDensity(wp + wStep2)
             + lit3 * evalVolumetricZoneDensity(wp + wStep3);
    }
    suvPos += uvDir4;
    wp += wStep4;
    i += 4;
  }
  while (i + 1 <= iEnd) {
    let suv1 = suvPos + uvDir;
    let lit0 = textureSampleCompareLevel(shadowMapTex, shadowCmpSampler, suvPos.xy, suvPos.z);
    let lit1 = textureSampleCompareLevel(shadowMapTex, shadowCmpSampler, suv1.xy, suv1.z);
    if (lit0 + lit1 > 0.001) {
      accum += lit0 * evalVolumetricZoneDensity(wp)
             + lit1 * evalVolumetricZoneDensity(wp + wStep);
    }
    suvPos += uvDir2;
    wp += wStep2;
    i += 2;
  }
  if (i <= iEnd) {
    let lit = textureSampleCompareLevel(shadowMapTex, shadowCmpSampler, suvPos.xy, suvPos.z);
    if (lit > 0.001) { accum += lit * evalVolumetricZoneDensity(wp); }
  }

  // Output scalar scattering strength into narrow r16float (2 B/px; beamColor RGB applied in postprocess!)
  let beamStrength = accum * dt * phase * vp.sunDirAndStrength.w;
  return vec4<f32>(min(beamStrength, 1.15), 0.0, 0.0, 1.0);
}
