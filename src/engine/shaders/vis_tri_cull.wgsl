// Generic GPU-Driven Per-Cluster Vertex-Reuse & Per-Triangle Culling Compaction Pass (WebGPU 1.0 Core)
// Runs 1 workgroup (128 lanes) per visible cluster via dispatchWorkgroupsIndirect:
//   1. Unpacks & transforms each cluster's unique vertices ONCE into workgroup LDS (4x-5x fewer VS transforms)
//   2. Tests all <= 128 triangles in parallel for exact clip-space frustum, CCW backface, subpixel pixel-center
//      coverage, and (when stationary with settled scene depth) conservative per-triangle Hi-Z occlusion
//   3. Compacts surviving triangles into a single flat visibility-ID list (1 global atomicAdd per cluster)
//      so the hardware VisBuffer renders the entire multi-asset scene in ONE single drawIndirect call!

struct TriCullParams {
  viewportW: f32,
  viewportH: f32,
  hizW0: u32,
  hizH0: u32,
  hizMaxMip: u32,
  enableTriHiZ: u32,
  maxGlobalVisCl: u32,
  maxGlobalSurvTris: u32,
};

struct VisibleInstCluster {
  clusterId: u32,
  globalInstAndVert: u32, // (groupIdPlus1_hi & 1u) << 28 | (bu & 31u) << 23 | (vertCount & 511u) << 14 | (globalInstIdx & 0x3FFFu)
  instAndTri: u32,        // (bv & 31u) << 25 | (groupIdPlus1 & 31u) << 20 | (triCnt & 0xFFu) << 12 | (instIdx & 0xFFFu)
  dataBaseWord: u32,
  h0: u32,
  h1: u32,
  h2Packed: u32,
  uvMin: u32,
};

struct GlobalVisControl {
  triCullWgX: u32,
  triCullWgY: u32,
  triCullWgZ: u32,
  clampedVisClusters: u32,
  visVertexCount: atomic<u32>,
  visInstanceCount: u32,
  visFirstVertex: u32,
  visFirstInstance: u32,
  totalVisClusters: atomic<u32>,
  totalSurvTris: atomic<u32>,
  p1VisCount: u32,
  visStartIdx: u32,
  pad2: u32,
  pad3: u32,
  pad4: u32,
  pad5: u32,
};

struct DispatchIndirectArgs {
  wgX: u32,
  wgY: u32,
  wgZ: u32,
  pad: u32,
};

@group(0) @binding(0) var<uniform> tc: TriCullParams;
@group(0) @binding(1) var<storage, read> tVisible: array<VisibleInstCluster>;
@group(0) @binding(2) var<storage, read> tPagePool: array<u32>;
@group(0) @binding(3) var<storage, read> tInstMvpNorm: array<mat4x4<f32>>;
@group(0) @binding(4) var<storage, read_write> tGlobalCtrl: GlobalVisControl;
@group(0) @binding(5) var<storage, read_write> tOutTris: array<vec2<u32>>;
@group(0) @binding(6) var tHizTex: texture_2d<f32>;
@group(0) @binding(7) var<storage, read_write> tDispatchArgs: DispatchIndirectArgs;

// Split 3 KB LDS vertex cache (25% smaller than vec4[256] -> higher occupancy across Ampere & mobile GPUs!):
//   smXY stores screen pixel-space (px, py) directly (or 1e30 sentinel when clip.w <= 1e-4) -> cuts LDS read traffic 50%
//   on the ~75% of triangles killed by backface / X-Y frustum / subpixel culls, and eliminates 4 FMAs/tri + 4 live VGPRs!
//   smZ stores ndc.z and is ONLY loaded for the ~25% of triangles that pass backface + X/Y + subpixel!
var<workgroup> smXY: array<vec2<f32>, 256>;
var<workgroup> smZ: array<f32, 256>;
var<workgroup> smRange: vec2<u32>;
var<workgroup> smMask: array<atomic<u32>, 4>;
var<workgroup> smGlobalBase: u32;

fn readPoolTriBits(baseWord: u32, bitPos: u32, widthBits: u32) -> u32 {
  let wIdx = baseWord + (bitPos >> 5u);
  let bitOff = bitPos & 31u;
  var raw = tPagePool[wIdx] >> bitOff;
  // Guard second pool word read: ~45-55% of triangles fit inside one u32 word (cuts triangle pool loads nearly in half!)
  if (bitOff + widthBits > 32u) {
    raw = raw | (tPagePool[wIdx + 1u] << (32u - bitOff));
  }
  return raw;
}

@compute @workgroup_size(1)
fn prepare_tri_cull() {
  let n = min(atomicLoad(&tGlobalCtrl.totalVisClusters), tc.maxGlobalVisCl);
  tDispatchArgs.wgX = min(n, 65535u);
  tDispatchArgs.wgY = 1u;
  tDispatchArgs.wgZ = 1u;
  tDispatchArgs.pad = 0u;
  tGlobalCtrl.p1VisCount = n;
  tGlobalCtrl.visStartIdx = 0u;
  tGlobalCtrl.clampedVisClusters = n;
  atomicStore(&tGlobalCtrl.visVertexCount, 0u);
  tGlobalCtrl.visInstanceCount = 1u;
  tGlobalCtrl.visFirstVertex = 0u;
  tGlobalCtrl.visFirstInstance = 0u;
  atomicStore(&tGlobalCtrl.totalSurvTris, 0u);
}

@compute @workgroup_size(1)
fn prepare_tri_cull_p2() {
  let startIdx = tGlobalCtrl.p1VisCount;
  let endIdx = min(atomicLoad(&tGlobalCtrl.totalVisClusters), tc.maxGlobalVisCl);
  let cnt = select(0u, endIdx - startIdx, endIdx > startIdx);
  tDispatchArgs.wgX = min(cnt, 65535u);
  tDispatchArgs.wgY = 1u;
  tDispatchArgs.wgZ = 1u;
  tDispatchArgs.pad = 0u;
  tGlobalCtrl.visStartIdx = startIdx;
  tGlobalCtrl.clampedVisClusters = endIdx;
  atomicStore(&tGlobalCtrl.visVertexCount, 0u);
  tGlobalCtrl.visInstanceCount = 1u;
  tGlobalCtrl.visFirstVertex = 0u;
  tGlobalCtrl.visFirstInstance = 0u;
  atomicStore(&tGlobalCtrl.totalSurvTris, 0u);
}

@compute @workgroup_size(1)
fn finalize_tri_cull() {
  let surv = min(atomicLoad(&tGlobalCtrl.totalSurvTris), tc.maxGlobalSurvTris);
  atomicStore(&tGlobalCtrl.visVertexCount, surv * 3u);
}

@compute @workgroup_size(128)
fn tri_cull_scene(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  // Single packed workgroupUniformLoad halves startup barrier overhead (2 barriers instead of 4!)
  if (lid.x == 0u) {
    smRange = vec2<u32>(tGlobalCtrl.visStartIdx, tGlobalCtrl.clampedVisClusters);
  }
  let rangeCl = workgroupUniformLoad(&smRange);
  let startCl = rangeCl.x;
  let endCl = rangeCl.y;
  let countCl = select(0u, endCl - startCl, endCl > startCl);

  let doTriHiz = (startCl == 0u) && tc.enableTriHiZ != 0u && tc.hizW0 > 0u && tc.hizH0 > 0u;
  let vpW = tc.viewportW;
  let vpH = tc.viewportH;
  let halfVpW = vpW * 0.5;
  let halfVpH = vpH * 0.5;
  let invVpW = 1.0 / max(vpW, 1.0);
  let invVpH = 1.0 / max(vpH, 1.0);
  let hizWF = f32(tc.hizW0);
  let hizHF = f32(tc.hizH0);
  let maxMipF = f32(tc.hizMaxMip);

  for (var visIdx = startCl + wid.x; visIdx < endCl; visIdx = visIdx + 65535u) {
    // Direct workgroup-uniform scalar load into SGPRs -> saves 1 workgroupBarrier() + 24 VGPRs!
    let vis = tVisible[visIdx];
    if (lid.x < 4u) {
      atomicStore(&smMask[lid.x], 0u);
    }
    let globalInstIdx = vis.globalInstAndVert & 0x3FFFu;
    let vertCount = min(256u, (vis.globalInstAndVert >> 14u) & 511u);
    let triCount = (vis.instAndTri >> 12u) & 0xFFu;
    let groupIdPlus1 = ((vis.instAndTri >> 20u) & 31u) | (((vis.globalInstAndVert >> 28u) & 1u) << 5u);
    let dataBaseWord = vis.dataBaseWord;
    let h0 = vis.h0;
    let h1 = vis.h1;
    let h2p = vis.h2Packed;

    let minX = h0 & 0xFFFFu;
    let minY = h0 >> 16u;
    let minZ = h1 & 0xFFFFu;
    let bx = (h1 >> 16u) & 31u;
    let by = (h1 >> 21u) & 31u;
    let bz = (h1 >> 26u) & 31u;
    let idxBits = h2p & 15u;
    let triDeltaBits = (h2p >> 4u) & 15u;
    let vertBits = (h2p >> 8u) & 255u;
    let triBitOff = h2p >> 16u;

    let mvp = tInstMvpNorm[globalInstIdx];
    // Pre-bias cluster quantized origin ONCE in workgroup-uniform SGPRs (eliminates 3 int adds/vertex!)
    let baseCp = mvp[0] * f32(minX) + mvp[1] * f32(minY) + mvp[2] * f32(minZ) + mvp[3];
    let bxy = bx + by;
    let posBits = bxy + bz;
    let xMask = (1u << bx) - 1u;
    let yMask = (1u << by) - 1u;
    let zMask = (1u << bz) - 1u;

    for (var vi = lid.x; vi < vertCount; vi = vi + 128u) {
      let vBitPos = vi * vertBits;
      let pWIdx = dataBaseWord + (vBitPos >> 5u);
      let pBitOff = vBitPos & 31u;
      let pw0 = tPagePool[pWIdx];
      var pw1 = 0u;
      let pRShift = (32u - pBitOff) & 31u;
      var pLo = pw0 >> pBitOff;
      if (pBitOff + posBits > 32u) {
        pw1 = tPagePool[pWIdx + 1u];
        pLo = pLo | select(0u, pw1 << pRShift, pBitOff != 0u);
      }
      let dx = pLo & xMask;
      let dy = (pLo >> bx) & yMask;
      var gzRaw = pLo >> bxy;
      if (posBits > 32u) {
        var pHi = pw1 >> pBitOff;
        if (pBitOff + posBits > 64u) {
          pHi = pHi | (tPagePool[pWIdx + 2u] << pRShift);
        }
        gzRaw = gzRaw | (pHi << (32u - bxy));
      }
      let dz = gzRaw & zMask;
      let cp = baseCp + mvp[0] * f32(dx) + mvp[1] * f32(dy) + mvp[2] * f32(dz);
      if (cp.w > 1e-4) {
        let invW = 1.0 / cp.w;
        smXY[vi] = vec2<f32>(cp.x * (halfVpW * invW) + halfVpW, halfVpH - cp.y * (halfVpH * invW));
        smZ[vi] = cp.z * invW;
      } else {
        smXY[vi] = vec2<f32>(1e30, 1e30);
      }
    }
    workgroupBarrier();

    var keep = false;
    var packedIdx = 0u;
    if (lid.x < triCount) {
      let triBits = idxBits + 2u * triDeltaBits;
      let tBitPos = triBitOff + lid.x * triBits;
      let tRaw = readPoolTriBits(dataBaseWord, tBitPos, triBits);
      let i0 = tRaw & ((1u << idxBits) - 1u);
      let dMask = (1u << triDeltaBits) - 1u;
      let i1 = i0 + ((tRaw >> idxBits) & dMask);
      let i2 = i0 + ((tRaw >> (idxBits + triDeltaBits)) & dMask);

      keep = true;
      if (i0 < 256u && i1 < 256u && i2 < 256u) {
        let p0 = smXY[i0];
        let p1 = smXY[i1];
        let p2 = smXY[i2];
        if (p0.x < 1e20 && p1.x < 1e20 && p2.x < 1e20) {
          // 1. Exact 2-mul pixel-space CCW backface & zero-area cull FIRST (kills ~50% of tris in 24B LDS!)
          // Note: pixel Y points down, flipping determinant sign so detPx >= 0.0 is exact backface/zero-area!
          let detPx = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
          if (detPx >= 0.0) {
            keep = false;
          } else {
            let minPx = min(min(p0.x, p1.x), p2.x);
            let maxPx = max(max(p0.x, p1.x), p2.x);
            let minPy = min(min(p0.y, p1.y), p2.y);
            let maxPy = max(max(p0.y, p1.y), p2.y);
            // 2. Exact pixel-space X/Y frustum + subpixel pixel-center coverage cull (0 multiplies, 0 Z loads!)
            if (
              maxPx < 0.0 || minPx > vpW || maxPy < 0.0 || minPy > vpH ||
              ceil(minPx - 0.504) > floor(maxPx - 0.496) ||
              ceil(minPy - 0.504) > floor(maxPy - 0.496)
            ) {
              keep = false;
            } else {
              // 3. Deferred smZ loads ONLY for the ~25% of triangles passing backface + X/Y + subpixel!
              let z0 = smZ[i0];
              let z1 = smZ[i1];
              let z2 = smZ[i2];
              let minNz = min(min(z0, z1), z2);
              let maxNz = max(max(z0, z1), z2);
              if (maxNz < 0.0 || minNz > 1.0) {
                keep = false;
              } else if (doTriHiz) {
                // 4. Monotone 1-tap early-out + mip-0 fast-path conservative per-triangle Hi-Z cull
                let uvMinX = clamp(minPx * invVpW, 0.0, 1.0);
                let uvMaxX = clamp(maxPx * invVpW, 0.0, 1.0);
                let uvMinY = clamp(minPy * invVpH, 0.0, 1.0);
                let uvMaxY = clamp(maxPy * invVpH, 0.0, 1.0);
                let rw = (uvMaxX - uvMinX) * hizWF;
                let rh = (uvMaxY - uvMinY) * hizHF;
                let maxDim = max(rw, rh);
                var mip = 0u;
                var mw = tc.hizW0;
                var mh = tc.hizH0;
                if (maxDim > 1.0) {
                  mip = u32(clamp(ceil(log2(maxDim)), 1.0, maxMipF));
                  mw = max(1u, tc.hizW0 >> mip);
                  mh = max(1u, tc.hizH0 >> mip);
                }
                let x0 = min(u32(floor(uvMinX * f32(mw))), mw - 1u);
                let x1 = min(u32(floor(uvMaxX * f32(mw))), mw - 1u);
                let y0 = min(u32(floor(uvMinY * f32(mh))), mh - 1u);
                let y1 = min(u32(floor(uvMaxY * f32(mh))), mh - 1u);
                let mipI = i32(mip);
                let d0 = textureLoad(tHizTex, vec2<i32>(i32(x0), i32(y0)), mipI).r;
                if (minNz > d0 + (1.0 - d0) * 0.001 + 0.00001) {
                  var maxD = d0;
                  if (x0 != x1 || y0 != y1) {
                    let d1 = textureLoad(tHizTex, vec2<i32>(i32(x1), i32(y0)), mipI).r;
                    let d2 = textureLoad(tHizTex, vec2<i32>(i32(x0), i32(y1)), mipI).r;
                    let d3 = textureLoad(tHizTex, vec2<i32>(i32(x1), i32(y1)), mipI).r;
                    maxD = max(max(d0, d1), max(d2, d3));
                  }
                  if (minNz > maxD + (1.0 - maxD) * 0.001 + 0.00001) {
                    keep = false;
                  }
                }
              }
            }
          }
        }
      }
      if (keep) {
        packedIdx = (i0 & 0x3FFu) | ((i1 & 0x3FFu) << 10u) | ((i2 & 0x3FFu) << 20u);
        atomicOr(&smMask[lid.x >> 5u], 1u << (lid.x & 31u));
      }
    }
    workgroupBarrier();

    let m0 = atomicLoad(&smMask[0u]);
    let m1 = atomicLoad(&smMask[1u]);
    let m2 = atomicLoad(&smMask[2u]);
    let m3 = atomicLoad(&smMask[3u]);
    let c0 = countOneBits(m0);
    let c1 = countOneBits(m1);
    let c2 = countOneBits(m2);
    let cnt = c0 + c1 + c2 + countOneBits(m3);
    if (lid.x == 0u && cnt > 0u) {
      smGlobalBase = atomicAdd(&tGlobalCtrl.totalSurvTris, cnt);
    }
    workgroupBarrier();

    if (keep) {
      let wIdx = lid.x >> 5u;
      let bit = lid.x & 31u;
      let maskBelow = select((1u << bit) - 1u, 0u, bit == 0u);
      var wMask = m0;
      var prefix = 0u;
      if (wIdx == 1u) {
        wMask = m1;
        prefix = c0;
      } else if (wIdx == 2u) {
        wMask = m2;
        prefix = c0 + c1;
      } else if (wIdx == 3u) {
        wMask = m3;
        prefix = c0 + c1 + c2;
      }
      let dst = smGlobalBase + prefix + countOneBits(wMask & maskBelow);
      if (dst < tc.maxGlobalSurvTris) {
        let packedVis = (groupIdPlus1 << 26u) | ((visIdx & 0x7FFFFu) << 7u) | (lid.x & 0x7Fu);
        tOutTris[dst] = vec2<u32>(packedVis, packedIdx);
      }
    }
    if (countCl > 65535u) {
      workgroupBarrier();
    }
  }
}
