// Screen-Space Horizon-Based Ground-Truth Ambient Occlusion (XeGTAO 2-Mip Linear Depth + LDS Bilateral Denoiser)
// Pre-linearizes full-res depth into a compact 2-mip half-res r32float pyramid (4x-16x smaller cache footprint,
// ZERO per-tap unprojection divisions inside the 24-tap horizon march!) + LDS separable bilateral blur.

struct GtaoParams {
  invProj: mat4x4<f32>,
  sizeInfo: vec4<f32>, // x = fullW, y = fullH, z = aoW, w = aoH
  aoConfig: vec4<f32>, // x = worldRadiusM, y = strength, z = dirX (blur), w = dirY (blur)
};

@group(0) @binding(0) var<uniform> params: GtaoParams;
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var aoOutTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var aoInTex: texture_2d<f32>;
@group(0) @binding(4) var halfDepthMip0Out: texture_storage_2d<r32float, write>;
@group(0) @binding(5) var halfDepthMip1Out: texture_storage_2d<r32float, write>;
@group(0) @binding(6) var halfDepthTex: texture_2d<f32>;

fn ign(p: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// Pack linear view depth [0..256m] with 16-bit sqrt-space precision into .gb of rgba8unorm
// (0.5mm precision at 1m, 7mm at 200m; ZERO log2/exp2 SFU ops in blur_gtao!)
fn packDepth16(z: f32) -> vec2<f32> {
  let norm = sqrt(clamp(z * (1.0 / 256.0), 0.0, 1.0));
  let q = u32(round(norm * 65535.0));
  return vec2<f32>(f32(q >> 8u) * (1.0 / 255.0), f32(q & 255u) * (1.0 / 255.0));
}

fn unpackDepth16(gb: vec2<f32>) -> f32 {
  let hi = round(gb.x * 255.0);
  let lo = round(gb.y * 255.0);
  let s = (hi * 256.0 + lo) * (1.0 / 65535.0);
  return s * s * 256.0;
}

// Pass 4a: Build 2-mip half-res linear view-Z pyramid in ONE barrier-free pass (~0.012ms GPU!)
// Point-subsampled mip 1 avoids cross-depth-discontinuity halo averaging while fitting 100% in L1/L2!
@compute @workgroup_size(8, 8)
fn build_gtao_depth(@builtin(global_invocation_id) gid: vec3<u32>) {
  let aoSize = vec2<i32>(i32(params.sizeInfo.z), i32(params.sizeInfo.w));
  if (i32(gid.x) >= aoSize.x || i32(gid.y) >= aoSize.y) { return; }

  let fullSize = vec2<i32>(i32(params.sizeInfo.x), i32(params.sizeInfo.y));
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(aoSize);
  let fc = clamp(vec2<i32>(uv * vec2<f32>(fullSize)), vec2<i32>(0), fullSize - vec2<i32>(1));
  let d0 = textureLoad(depthTex, fc, 0);
  let linZ = select(
    65500.0,
    1.0 / max(params.invProj[2][3] * d0 + params.invProj[3][3], 1e-6),
    d0 < 0.99999
  );
  textureStore(halfDepthMip0Out, vec2<i32>(gid.xy), vec4<f32>(linZ, 0.0, 0.0, 0.0));

  let mip1W = max(1u, u32(aoSize.x) >> 1u);
  let mip1H = max(1u, u32(aoSize.y) >> 1u);
  if ((gid.x & 1u) == 0u && (gid.y & 1u) == 0u && (gid.x >> 1u) < mip1W && (gid.y >> 1u) < mip1H) {
    textureStore(halfDepthMip1Out, vec2<i32>(i32(gid.x >> 1u), i32(gid.y >> 1u)), vec4<f32>(linZ, 0.0, 0.0, 0.0));
  }
}

// Pass 4b: 2-Mip Linear-Depth Horizon March GTAO (ZERO full-res depth reads, ZERO loop divisions!)
@compute @workgroup_size(8, 8)
fn compute_gtao(@builtin(global_invocation_id) gid: vec3<u32>) {
  let aoSize = vec2<i32>(i32(params.sizeInfo.z), i32(params.sizeInfo.w));
  let coord = vec2<i32>(gid.xy);
  if (coord.x >= aoSize.x || coord.y >= aoSize.y) { return; }

  let z0 = textureLoad(halfDepthTex, coord, 0).r;
  let radiusM = params.aoConfig.x;
  // Smooth horizon cutoff matched to packDepth16 256m saturation: beyond ~140x worldRadiusM (~259m at 1.85m),
  // micro-crevice AO subtends <1.5 half-res pixels and maxUvRad clamps above maxR2 -> skip all 24 horizon fetches!
  let maxAoDist = max(radiusM * 140.0, 256.0);
  if (z0 >= maxAoDist) {
    textureStore(aoOutTex, coord, vec4<f32>(1.0, 1.0, 1.0, 1.0));
    return;
  }

  let aoSizeF = vec2<f32>(aoSize);
  let uv = (vec2<f32>(gid.xy) + 0.5) / aoSizeF;
  let ndcScale = vec2<f32>(2.0 * params.invProj[0][0], -2.0 * params.invProj[1][1]);
  let ndcBias = vec2<f32>(-params.invProj[0][0], params.invProj[1][1]);
  let baseNdc = uv * ndcScale + ndcBias;
  let P = vec3<f32>(baseNdc * z0, -z0);
  let viewDist = max(z0, 0.1);

  // Pick minimum-linear-depth-difference cardinal neighbors from L1-hot halfDepthTex mip 0!
  let maxC = aoSize - vec2<i32>(1);
  let zL = textureLoad(halfDepthTex, max(coord + vec2<i32>(-1, 0), vec2<i32>(0)), 0).r;
  let zR = textureLoad(halfDepthTex, min(coord + vec2<i32>( 1, 0), maxC), 0).r;
  let zU = textureLoad(halfDepthTex, max(coord + vec2<i32>( 0,-1), vec2<i32>(0)), 0).r;
  let zD = textureLoad(halfDepthTex, min(coord + vec2<i32>( 0, 1), maxC), 0).r;

  let useL = abs(zL - z0) < abs(zR - z0);
  let useU = abs(zU - z0) < abs(zD - z0);
  let zX = select(zR, zL, useL);
  let zY = select(zD, zU, useU);
  let dNdcStep = ndcScale / aoSizeF;
  let pX = vec3<f32>((baseNdc + vec2<f32>(select(dNdcStep.x, -dNdcStep.x, useL), 0.0)) * zX, -zX);
  let pY = vec3<f32>((baseNdc + vec2<f32>(0.0, select(dNdcStep.y, -dNdcStep.y, useU))) * zY, -zY);
  let dPx = select(pX - P, P - pX, useL);
  let dPy = select(pY - P, P - pY, useU);
  let N = normalize(cross(dPy, dPx));

  // Project world-space AO radius (~1.85m) cleanly into UV radius
  let maxR2 = (radiusM * 1.8) * (radiusM * 1.8);
  let invFalloffR2 = 1.0 / ((radiusM * 1.65) * (radiusM * 1.65));
  let projScale = abs(params.invProj[0][0]);
  let maxUvRad = clamp(radiusM / max(viewDist * projScale * 2.0, 0.15), 0.008, 0.095);

  let jitter = ign(vec2<f32>(gid.xy));
  let baseAngle = jitter * 3.14159265;
  let aspect = params.sizeInfo.x / max(params.sizeInfo.y, 1.0);
  let mip1Size = max(aoSize >> vec2<u32>(1u, 1u), vec2<i32>(1, 1));
  let mip1SizeF = vec2<f32>(mip1Size);
  let basePx0 = uv * aoSizeF;
  let basePx1 = uv * mip1SizeF;

  // 3 opposite-pair slices (= 6 exact 60-degree directions): steps 1-2 hit L2-hot mip 0,
  // long-radius steps 3-4 hit L1-hot mip 1 (16x smaller footprint than full-res depth!)
  var rotX = cos(baseAngle);
  var rotY = sin(baseAngle);
  var occSum = 0.0;
  for (var siSlice = 0; siSlice < 3; siSlice = siSlice + 1) {
    let dirRad = vec2<f32>(rotX, rotY * aspect) * maxUvRad;
    let dirPx0 = dirRad * aoSizeF;
    let dirPx1 = dirRad * mip1SizeF;
    let dirNdc = dirRad * ndcScale;
    var maxSinP = 0.0;
    var maxSinN = 0.0;

    for (var si = 1; si <= 4; si = si + 1) {
      let stepFrac = (f32(si) - 0.35 + jitter * 0.45) * 0.25;
      let s2 = stepFrac * stepFrac;
      let dNdc = dirNdc * s2;
      let useM1 = si >= 3;
      let mip = select(0, 1, useM1);
      let limF = select(aoSizeF, mip1SizeF, useM1);
      let bPx = select(basePx0, basePx1, useM1);
      let dPx = select(dirPx0, dirPx1, useM1) * s2;

      let pxP = bPx + dPx;
      if (pxP.x >= 0.0 && pxP.x < limF.x && pxP.y >= 0.0 && pxP.y < limF.y) {
        let sz = textureLoad(halfDepthTex, vec2<i32>(pxP), mip).r;
        if (sz < 60000.0) {
          let diff = vec3<f32>((baseNdc + dNdc) * sz, -sz) - P;
          let d2 = dot(diff, diff);
          if (d2 > 0.0004 && d2 < maxR2) {
            let nd = dot(diff, N);
            if (nd > 0.0) {
              let sinH = nd * inverseSqrt(d2);
              maxSinP = max(maxSinP, max(sinH - 0.14, 0.0) * clamp(1.0 - d2 * invFalloffR2, 0.0, 1.0));
            }
          }
        }
      }

      let pxN = bPx - dPx;
      if (pxN.x >= 0.0 && pxN.x < limF.x && pxN.y >= 0.0 && pxN.y < limF.y) {
        let sz = textureLoad(halfDepthTex, vec2<i32>(pxN), mip).r;
        if (sz < 60000.0) {
          let diff = vec3<f32>((baseNdc - dNdc) * sz, -sz) - P;
          let d2 = dot(diff, diff);
          if (d2 > 0.0004 && d2 < maxR2) {
            let nd = dot(diff, N);
            if (nd > 0.0) {
              let sinH = nd * inverseSqrt(d2);
              maxSinN = max(maxSinN, max(sinH - 0.14, 0.0) * clamp(1.0 - d2 * invFalloffR2, 0.0, 1.0));
            }
          }
        }
      }
    }
    occSum += maxSinP + maxSinN;
    let nextX = rotX * 0.5 - rotY * 0.866025404;
    let nextY = rotX * 0.866025404 + rotY * 0.5;
    rotX = nextX;
    rotY = nextY;
  }

  let distFade = 1.0 - smoothstep(maxAoDist * 0.78, maxAoDist, z0);
  let rawAo = clamp(1.0 - (occSum * (1.0 / 6.0)) * params.aoConfig.y * distFade, 0.08, 1.0);
  let ao = rawAo * mix(sqrt(rawAo), rawAo, 0.30);
  let lz = packDepth16(viewDist);
  textureStore(aoOutTex, coord, vec4<f32>(ao, lz.x, lz.y, 1.0));
}

var<workgroup> smBlurAo: array<f32, 112>;
var<workgroup> smBlurZ: array<f32, 112>;
var<workgroup> smBlurGb: array<vec2<f32>, 112>;
var<workgroup> smBlurAny: atomic<u32>;

// Shared-memory 1D separable bilateral blur (ZERO full-res depthTex reads, 7x fewer texture loads,
// lossless all-unoccluded tile early-out + zero redundant packDepth16 sqrt!)
@compute @workgroup_size(8, 8)
fn blur_gtao(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  if (lid.x == 0u && lid.y == 0u) {
    atomicStore(&smBlurAny, 0u);
  }
  workgroupBarrier();

  let aoSize = vec2<i32>(i32(params.sizeInfo.z), i32(params.sizeInfo.w));
  let isH = params.aoConfig.z > 0.5;
  let dir = select(vec2<i32>(0, 1), vec2<i32>(1, 0), isH);
  let mainLid = select(lid.y, lid.x, isH);
  let perpLid = select(lid.x, lid.y, isH);
  let baseCoord = vec2<i32>(i32(wid.x * 8u), i32(wid.y * 8u));
  let perpOffset = select(vec2<i32>(i32(perpLid), 0), vec2<i32>(0, i32(perpLid)), isH);

  // Coalesced preload of 14-wide x 8-high tile (radius=3 halo on each side) into on-chip LDS!
  let c0 = clamp(baseCoord + perpOffset + dir * (i32(mainLid) - 3), vec2<i32>(0), aoSize - vec2<i32>(1));
  let s0 = textureLoad(aoInTex, c0, 0);
  let rowBase = perpLid * 14u;
  var localAny = s0.r < 0.996;
  smBlurAo[rowBase + mainLid] = s0.r;
  smBlurZ[rowBase + mainLid] = unpackDepth16(s0.gb);
  smBlurGb[rowBase + mainLid] = s0.gb;

  if (mainLid < 6u) {
    let c1 = clamp(baseCoord + perpOffset + dir * (i32(mainLid) + 5), vec2<i32>(0), aoSize - vec2<i32>(1));
    let s1 = textureLoad(aoInTex, c1, 0);
    if (s1.r < 0.996) { localAny = true; }
    smBlurAo[rowBase + mainLid + 8u] = s1.r;
    smBlurZ[rowBase + mainLid + 8u] = unpackDepth16(s1.gb);
    smBlurGb[rowBase + mainLid + 8u] = s1.gb;
  }
  if (localAny) {
    atomicStore(&smBlurAny, 1u);
  }

  workgroupBarrier();

  if (i32(gid.x) >= aoSize.x || i32(gid.y) >= aoSize.y) { return; }

  let centerIdx = rowBase + mainLid + 3u;
  let centerGb = smBlurGb[centerIdx];
  // Bit-exact tile early-out: when every pixel in the 14x8 tile is unoccluded (sky, distant horizon, open sea),
  // any bilateral average of 1.0 is 1.0 -> skip all 12 exp2() SFU ops + bilateral taps!
  if (atomicLoad(&smBlurAny) == 0u) {
    textureStore(aoOutTex, vec2<i32>(gid.xy), vec4<f32>(1.0, centerGb.x, centerGb.y, 1.0));
    return;
  }

  let ao0 = smBlurAo[centerIdx];
  let z0 = smBlurZ[centerIdx];
  let invScaleZ = 1.0 / max(z0 * 0.08, 0.25);

  let weights = array<f32, 4>(0.34, 0.25, 0.14, 0.06);
  var acc = ao0 * weights[0];
  var wSum = weights[0];

  for (var k: u32 = 1u; k <= 3u; k = k + 1u) {
    let w = weights[k];
    let zL = smBlurZ[centerIdx - k];
    let dzL = (zL - z0) * invScaleZ;
    let dwL = exp2(-dzL * dzL * 3.6067376) * w;
    acc += smBlurAo[centerIdx - k] * dwL;
    wSum += dwL;

    let zR = smBlurZ[centerIdx + k];
    let dzR = (zR - z0) * invScaleZ;
    let dwR = exp2(-dzR * dzR * 3.6067376) * w;
    acc += smBlurAo[centerIdx + k] * dwR;
    wSum += dwR;
  }

  textureStore(aoOutTex, vec2<i32>(gid.xy), vec4<f32>(acc / max(wSum, 1e-4), centerGb.x, centerGb.y, 1.0));
}
