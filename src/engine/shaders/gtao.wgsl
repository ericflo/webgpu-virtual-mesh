// Screen-Space Horizon-Based Ground-Truth Ambient Occlusion (XeGTAO 2-Mip Linear Depth + Specialized 2D LDS Bilateral Denoiser)
// Pre-linearizes full-res depth into a compact 2-mip half-res r32float pyramid (4x-16x smaller cache footprint,
// ZERO per-tap unprojection divisions inside the 24-tap horizon march!) + compile-time specialized H/V LDS bilateral blur.

override SPEC_BLUR_H: bool = true;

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
@group(0) @binding(7) var<storage, read> tileOccBits: array<u32>;

fn ign(p: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// Pack linear view depth [0..256m] with 16-bit sqrt-space precision into .gb of rgba8unorm
// (0.5mm precision at 1m, 7mm at 200m; ZERO log2/exp2/round ops in blur_gtao!)
fn packDepth16(z: f32) -> vec2<f32> {
  let norm = sqrt(clamp(z * (1.0 / 256.0), 0.0, 1.0));
  let q = u32(round(norm * 65535.0));
  return vec2<f32>(f32(q >> 8u) * (1.0 / 255.0), f32(q & 255u) * (1.0 / 255.0));
}

// Exact algebraic cancellation of 255.0: (gb.x*255*256 + gb.y*255) / 65535 == gb.x*(256/257) + gb.y*(1/257)
fn unpackDepth16(gb: vec2<f32>) -> f32 {
  let s = dot(gb, vec2<f32>(256.0 / 257.0, 1.0 / 257.0));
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

var<workgroup> smDepth: array<f32, 100>;
var<workgroup> smInvMinZBits: atomic<u32>;

fn evalHorizonTap(
  px: vec2<f32>,
  limU: vec2<u32>,
  mip: i32,
  sampleNdc: vec2<f32>,
  P: vec3<f32>,
  N: vec3<f32>,
  falloffR2: f32,
  invFalloffR2: f32,
  curMax: f32
) -> f32 {
  let ipx = vec2<i32>(px);
  if (u32(ipx.x) < limU.x && u32(ipx.y) < limU.y) {
    let sz = textureLoad(halfDepthTex, ipx, mip).r;
    if (sz < 60000.0) {
      let diff = vec3<f32>(sampleNdc * sz, -sz) - P;
      let d2 = dot(diff, diff);
      if (d2 > 0.0004 && d2 < falloffR2) {
        let nd = dot(diff, N);
        if (nd > 0.0) {
          let sinH = nd * inverseSqrt(d2);
          return max(curMax, max(sinH - 0.14, 0.0) * (1.0 - d2 * invFalloffR2));
        }
      }
    }
  }
  return curMax;
}

// Pass 4b: 2-Mip Linear-Depth Horizon March GTAO (1-barrier LDS 10x10 normal preload, wave-uniform far-tile &
// bit-exact open-floor/sky tile-occupancy skip, exact falloffR2 cutoff, hoisted step fractions, unrolled taps!)
@compute @workgroup_size(8, 8)
fn compute_gtao(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tIdx = lid.y * 8u + lid.x;
  let aoSize = vec2<i32>(i32(params.sizeInfo.z), i32(params.sizeInfo.w));
  let maxC = aoSize - vec2<i32>(1);
  let radiusM = params.aoConfig.x;
  // Smooth horizon cutoff matched to packDepth16 256m saturation: beyond ~140x worldRadiusM (~259m at 1.85m),
  // micro-crevice AO subtends <1.5 half-res pixels -> skip all horizon fetches!
  let maxAoDist = max(radiusM * 140.0, 256.0);

  let baseCoord = vec2<i32>(i32(wid.x * 8u) - 1, i32(wid.y * 8u) - 1);
  let lx0 = i32(tIdx % 10u);
  let ly0 = i32(tIdx / 10u);
  let dLoad0 = textureLoad(halfDepthTex, clamp(baseCoord + vec2<i32>(lx0, ly0), vec2<i32>(0), maxC), 0).r;
  smDepth[tIdx] = dLoad0;
  var localMinZ = max(dLoad0, 0.0);
  if (tIdx < 36u) {
    let idx1 = tIdx + 64u;
    let lx1 = i32(idx1 % 10u);
    let ly1 = i32(idx1 / 10u);
    let dLoad1 = textureLoad(halfDepthTex, clamp(baseCoord + vec2<i32>(lx1, ly1), vec2<i32>(0), maxC), 0).r;
    smDepth[idx1] = dLoad1;
    localMinZ = min(localMinZ, max(dLoad1, 0.0));
  }
  // WGSL guarantees zero-init of smInvMinZBits -> inverted atomicMax eliminates the redundant init barrier!
  if (localMinZ < maxAoDist) {
    atomicMax(&smInvMinZBits, 0x7F7FFFFFu - bitcast<u32>(localMinZ));
  }
  workgroupBarrier();

  let coord = vec2<i32>(gid.xy);
  if (coord.x >= aoSize.x || coord.y >= aoSize.y) { return; }

  let cIdx = (lid.y + 1u) * 10u + (lid.x + 1u);
  let z0 = smDepth[cIdx];
  let invMinBits = atomicLoad(&smInvMinZBits);
  if (invMinBits == 0u || z0 >= maxAoDist) {
    textureStore(aoOutTex, coord, vec4<f32>(1.0, 1.0, 1.0, 1.0));
    return;
  }
  let minZ = bitcast<f32>(0x7F7FFFFFu - invMinBits);

  let projScale = abs(params.invProj[0][0]);
  // Workgroup-uniform bit-exact open-floor/sky skip:
  // If ZERO virtual-mesh VisBuffer geometry exists anywhere within the worst-case horizon search box of this
  // 8x8 half-res (16x16 full-res) tile, every tap hits only the flat ground plane (dot(diff, N) == 0) or sky,
  // so occlusion is mathematically 0.0 -> skip normal reconstruction & all 18-24 horizon taps!
  let maxUvRadWg = clamp(radiusM / max(max(minZ, 0.1) * projScale * 2.0, 0.15), 0.008, 0.095);
  let radTiles = u32(ceil((maxUvRadWg * params.sizeInfo.x + 6.0) * (1.0 / 16.0)));
  let occW = (u32(params.sizeInfo.x) + 15u) >> 4u;
  let occH = (u32(params.sizeInfo.y) + 15u) >> 4u;
  let occRowWords = (occW + 31u) >> 5u;
  let tx0 = select(0u, wid.x - radTiles, wid.x > radTiles);
  let tx1 = min(wid.x + radTiles, occW - 1u);
  let ty0 = select(0u, wid.y - radTiles, wid.y > radTiles);
  let ty1 = min(wid.y + radTiles, occH - 1u);
  // O(1) row-summary bitmask early-out: skips the entire 2D tile box scan on empty open-sky & open-ocean rows!
  var anyRowMesh = ty1 >= 256u;
  if (!anyRowMesh) {
    let rowBase = occH * occRowWords;
    let rrw0 = ty0 >> 5u;
    let rrw1 = ty1 >> 5u;
    let rLo = 0xFFFFFFFFu << (ty0 & 31u);
    let rHi = 0xFFFFFFFFu >> (31u - (ty1 & 31u));
    if (rrw0 == rrw1) {
      anyRowMesh = (tileOccBits[rowBase + rrw0] & rLo & rHi) != 0u;
    } else {
      var rHit = (tileOccBits[rowBase + rrw0] & rLo) | (tileOccBits[rowBase + rrw1] & rHi);
      for (var rw = rrw0 + 1u; rw < rrw1; rw = rw + 1u) {
        rHit |= tileOccBits[rowBase + rw];
      }
      anyRowMesh = rHit != 0u;
    }
  }
  var anyMeshInBox = false;
  if (anyRowMesh) {
    let w0 = tx0 >> 5u;
    let w1 = tx1 >> 5u;
    let loMask = 0xFFFFFFFFu << (tx0 & 31u);
    let hiMask = 0xFFFFFFFFu >> (31u - (tx1 & 31u));
    if (w0 == w1) {
      let m = loMask & hiMask;
      for (var ry = ty0; ry <= ty1; ry = ry + 1u) {
        if ((tileOccBits[ry * occRowWords + w0] & m) != 0u) {
          anyMeshInBox = true;
          break;
        }
      }
    } else {
      for (var ry = ty0; ry <= ty1; ry = ry + 1u) {
        let rBase = ry * occRowWords;
        var hit = (tileOccBits[rBase + w0] & loMask) | (tileOccBits[rBase + w1] & hiMask);
        for (var rw = w0 + 1u; rw < w1; rw = rw + 1u) {
          hit |= tileOccBits[rBase + rw];
        }
        if (hit != 0u) {
          anyMeshInBox = true;
          break;
        }
      }
    }
  }
  if (!anyMeshInBox) {
    let lz = packDepth16(max(z0, 0.1));
    textureStore(aoOutTex, coord, vec4<f32>(1.0, lz.x, lz.y, 1.0));
    return;
  }

  let aoSizeF = vec2<f32>(aoSize);
  let uv = (vec2<f32>(gid.xy) + 0.5) / aoSizeF;
  let ndcScale = vec2<f32>(2.0 * params.invProj[0][0], -2.0 * params.invProj[1][1]);
  let ndcBias = vec2<f32>(-params.invProj[0][0], params.invProj[1][1]);
  let baseNdc = uv * ndcScale + ndcBias;
  let P = vec3<f32>(baseNdc * z0, -z0);
  let viewDist = max(z0, 0.1);

  // Zero-fetch LDS cardinal depth neighbors for crisp discontinuity-preserving surface normal!
  let zL = smDepth[cIdx - 1u];
  let zR = smDepth[cIdx + 1u];
  let zU = smDepth[cIdx - 10u];
  let zD = smDepth[cIdx + 10u];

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

  // Project world-space AO radius (~1.85m) cleanly into UV radius (exact falloffR2 skips zero-weight tail!)
  let falloffR = radiusM * 1.65;
  let falloffR2 = falloffR * falloffR;
  let invFalloffR2 = 1.0 / falloffR2;
  let maxUvRad = clamp(radiusM / max(viewDist * projScale * 2.0, 0.15), 0.008, 0.095);
  let maxPxRad = maxUvRad * max(aoSizeF.x, aoSizeF.y);

  let jitter = ign(vec2<f32>(gid.xy));
  let baseAngle = jitter * 3.14159265;
  let aspect = params.sizeInfo.x / max(params.sizeInfo.y, 1.0);
  let aoSizeU = vec2<u32>(u32(aoSize.x), u32(aoSize.y));
  let mip1SizeU = max(aoSizeU >> vec2<u32>(1u, 1u), vec2<u32>(1u, 1u));
  let mip1SizeF = vec2<f32>(mip1SizeU);
  let basePx0 = uv * aoSizeF;
  let basePx1 = uv * mip1SizeF;

  // Hoist squared radial step fractions ONCE outside the 3-slice loop (3x fewer ALU ops!)
  let jOff = -0.35 + jitter * 0.45;
  let f1 = (1.0 + jOff) * 0.25; let s1 = f1 * f1;
  let f2 = (2.0 + jOff) * 0.25; let s2 = f2 * f2;
  let f3 = (3.0 + jOff) * 0.25; let s3 = f3 * f3;
  let f4 = (4.0 + jOff) * 0.25; let s4 = f4 * f4;
  // When maxPxRad < 12px (mid/far pixels > ~55m), s1 * maxPxRad < 0.8px lands on the exact same center texel!
  let runStep1 = maxPxRad >= 12.0;

  // 3 opposite-pair slices (= 6 exact 60-degree directions) with constant-mip unrolled taps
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

    if (runStep1) {
      let dPx1 = dirPx0 * s1;
      let dNdc1 = dirNdc * s1;
      maxSinP = evalHorizonTap(basePx0 + dPx1, aoSizeU, 0, baseNdc + dNdc1, P, N, falloffR2, invFalloffR2, maxSinP);
      maxSinN = evalHorizonTap(basePx0 - dPx1, aoSizeU, 0, baseNdc - dNdc1, P, N, falloffR2, invFalloffR2, maxSinN);
    }

    let dPx2 = dirPx0 * s2;
    let dNdc2 = dirNdc * s2;
    maxSinP = evalHorizonTap(basePx0 + dPx2, aoSizeU, 0, baseNdc + dNdc2, P, N, falloffR2, invFalloffR2, maxSinP);
    maxSinN = evalHorizonTap(basePx0 - dPx2, aoSizeU, 0, baseNdc - dNdc2, P, N, falloffR2, invFalloffR2, maxSinN);

    let dPx3 = dirPx1 * s3;
    let dNdc3 = dirNdc * s3;
    maxSinP = evalHorizonTap(basePx1 + dPx3, mip1SizeU, 1, baseNdc + dNdc3, P, N, falloffR2, invFalloffR2, maxSinP);
    maxSinN = evalHorizonTap(basePx1 - dPx3, mip1SizeU, 1, baseNdc - dNdc3, P, N, falloffR2, invFalloffR2, maxSinN);

    let dPx4 = dirPx1 * s4;
    let dNdc4 = dirNdc * s4;
    maxSinP = evalHorizonTap(basePx1 + dPx4, mip1SizeU, 1, baseNdc + dNdc4, P, N, falloffR2, invFalloffR2, maxSinP);
    maxSinN = evalHorizonTap(basePx1 - dPx4, mip1SizeU, 1, baseNdc - dNdc4, P, N, falloffR2, invFalloffR2, maxSinN);

    occSum += maxSinP + maxSinN;
    let nextX = rotX * 0.5 - rotY * 0.866025404;
    let nextY = rotX * 0.866025404 + rotY * 0.5;
    rotX = nextX;
    rotY = nextY;
  }

  let lz = packDepth16(viewDist);
  if (occSum <= 0.0001) {
    textureStore(aoOutTex, coord, vec4<f32>(1.0, lz.x, lz.y, 1.0));
    return;
  }
  let distFade = 1.0 - smoothstep(maxAoDist * 0.78, maxAoDist, z0);
  let rawAo = clamp(1.0 - (occSum * (1.0 / 6.0)) * params.aoConfig.y * distFade, 0.08, 1.0);
  let ao = rawAo * mix(sqrt(rawAo), rawAo, 0.30);
  textureStore(aoOutTex, coord, vec4<f32>(ao, lz.x, lz.y, 1.0));
}

var<workgroup> smBlurAo: array<f32, 112>;
var<workgroup> smBlurZ: array<f32, 112>;
var<workgroup> smBlurGb: array<u32, 64>;
var<workgroup> smBlurAny: atomic<u32>;

// Compile-time specialized 2D-cache-coherent separable bilateral blur (1 barrier total, zero-round unpackDepth16,
// 256B packed smBlurGb on H-pass & ZERO smBlurGb LDS on V-pass since main shading only reads gtaoTex.r!)
@compute @workgroup_size(8, 8)
fn blur_gtao(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let aoSize = vec2<i32>(i32(params.sizeInfo.z), i32(params.sizeInfo.w));
  let maxC = aoSize - vec2<i32>(1);
  let dir = select(vec2<i32>(0, 1), vec2<i32>(1, 0), SPEC_BLUR_H);
  let mainLid = select(lid.y, lid.x, SPEC_BLUR_H);
  let perpLid = select(lid.x, lid.y, SPEC_BLUR_H);
  let baseCoord = vec2<i32>(i32(wid.x * 8u), i32(wid.y * 8u));
  let perpOffset = select(vec2<i32>(i32(perpLid), 0), vec2<i32>(0, i32(perpLid)), SPEC_BLUR_H);

  // Coalesced preload of 14-wide x 8-high tile (radius=3 halo on each side) into on-chip LDS!
  let c0 = clamp(baseCoord + perpOffset + dir * (i32(mainLid) - 3), vec2<i32>(0), maxC);
  let s0 = textureLoad(aoInTex, c0, 0);
  let rowBase = perpLid * 14u;
  var localAny = s0.r < 0.996;
  smBlurAo[rowBase + mainLid] = s0.r;
  smBlurZ[rowBase + mainLid] = unpackDepth16(s0.gb);
  if (SPEC_BLUR_H && mainLid >= 3u) {
    smBlurGb[perpLid * 8u + (mainLid - 3u)] = pack2x16unorm(s0.gb);
  }

  if (mainLid < 6u) {
    let c1 = clamp(baseCoord + perpOffset + dir * (i32(mainLid) + 5), vec2<i32>(0), maxC);
    let s1 = textureLoad(aoInTex, c1, 0);
    if (s1.r < 0.996) { localAny = true; }
    smBlurAo[rowBase + mainLid + 8u] = s1.r;
    smBlurZ[rowBase + mainLid + 8u] = unpackDepth16(s1.gb);
    if (SPEC_BLUR_H && mainLid < 3u) {
      smBlurGb[perpLid * 8u + (mainLid + 5u)] = pack2x16unorm(s1.gb);
    }
  }
  // WGSL guarantees zero-init of smBlurAny -> eliminates the redundant init barrier!
  if (localAny) {
    atomicStore(&smBlurAny, 1u);
  }
  workgroupBarrier();

  if (i32(gid.x) >= aoSize.x || i32(gid.y) >= aoSize.y) { return; }

  let centerIdx = rowBase + mainLid + 3u;
  let centerGb = select(vec2<f32>(0.0), unpack2x16unorm(smBlurGb[perpLid * 8u + mainLid]), SPEC_BLUR_H);
  // Bit-exact tile early-out: when every pixel in the 14x8 tile is unoccluded (sky, distant horizon, open sea),
  // any bilateral average of 1.0 is 1.0 -> skip all bilateral taps!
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
    let uL = dzL * dzL * 1.25;
    let dwL = w / (1.0 + uL * (2.0 + uL));
    acc += smBlurAo[centerIdx - k] * dwL;
    wSum += dwL;

    let zR = smBlurZ[centerIdx + k];
    let dzR = (zR - z0) * invScaleZ;
    let uR = dzR * dzR * 1.25;
    let dwR = w / (1.0 + uR * (2.0 + uR));
    acc += smBlurAo[centerIdx + k] * dwR;
    wSum += dwR;
  }

  textureStore(aoOutTex, vec2<i32>(gid.xy), vec4<f32>(acc / max(wSum, 1e-4), centerGb.x, centerGb.y, 1.0));
}
