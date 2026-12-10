// Unified Single-Dispatch Multi-Asset Control Reset & Instance MVP/Hi-Z Prepass (WebGPU 1.0 Core)
// Collapses N per-asset reset_scene_indirect dispatches (each triggering a full-GPU storage barrier
// on shared allMainCtrlBuf / sceneInstMvpBuf) into ONE single parallel dispatchWorkgroups(numGroups)!

// Shared per-frame camera & frustum header (512B written ONCE per slice instead of duplicated per asset!)
struct FrameCullCamera {
  viewProj: mat4x4<f32>,
  frustumPlanes: array<vec4<f32>, 6>,
  camPosAndProjScale: vec4<f32>,
  cullCamPosAndThresh: vec4<f32>,
  prevView: mat4x4<f32>,
  prevProj: mat4x4<f32>,
  curView: mat4x4<f32>,
  curProj: mat4x4<f32>,
  hizInfo: vec4<u32>,
  frameMeta: vec4<u32>, // x = frameIndex, y = visMode, z = baseFlags, w = maxGlobalVis
  extraF: vec4<f32>,    // x = prioScale, y = isShadowF, z = nearPlane / maxLookPrio, w = 0
  pad0: vec4<u32>,
};

// Ultra-dense 384-byte (exact 3x 128B cache-line aligned!) per-asset cull slot:
// ALL hot cull_scene_all metadata (params1, offsets, visInstMeta, bypassMask, pageStride) sits in Cache Line 0 (0..95B)!
struct CompactGroupCullSlot {
  params1: vec4<u32>,
  offsets: vec4<u32>,
  visInstMeta: vec4<u32>, // x = visCount, y = useCompact, z = full flags (baseFlags | hasBypass), w = globalInstOffset
  bypassMask: vec4<u32>,  // 128-bit per-slot hasBypass bitmask
  aabbMinAndPageStride: vec4<f32>,
  aabbExtentAndTotalClusters: vec4<f32>,
  padAlign: array<vec4<u32>, 2>,
  visInstPack: array<vec4<u32>, 16>,
};

struct MeshInstance {
  model: mat4x4<f32>,
  normalMat: mat4x4<f32>,
  instInfo: vec4<f32>,
  worldSphere: vec4<f32>,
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

struct SceneControlBlock {
  b0VertexCount: u32,
  b0InstanceCount: atomic<u32>,
  b0FirstVertex: u32,
  b0FirstInstance: u32,
  b1VertexCount: u32,
  b1InstanceCount: atomic<u32>,
  b1FirstVertex: u32,
  b1FirstInstance: u32,
  b2VertexCount: u32,
  b2InstanceCount: atomic<u32>,
  b2FirstVertex: u32,
  b2FirstInstance: u32,
  b3VertexCount: u32,
  b3InstanceCount: atomic<u32>,
  b3FirstVertex: u32,
  b3FirstInstance: u32,
  visibleClusters: atomic<u32>,
  visibleTriangles: atomic<u32>,
  frustumCulled: atomic<u32>,
  backfaceCulled: atomic<u32>,
  fallbackClusters: atomic<u32>,
  requestedGroups: atomic<u32>,
  occludedCulled: atomic<u32>,
  pad1: atomic<u32>,
  instHizMask: array<u32, 4>,
  instP2Mask: array<u32, 4>,
};

struct SceneAllControl {
  global: GlobalVisControl,
  groups: array<SceneControlBlock>,
};

@group(0) @binding(0) var<storage, read> allGroups: array<CompactGroupCullSlot>;
@group(0) @binding(3) var<storage, read> allInstances: array<MeshInstance>;
@group(0) @binding(5) var<storage, read_write> allCtrl: SceneAllControl;
@group(0) @binding(9) var<uniform> cam: FrameCullCamera;
@group(0) @binding(10) var<storage, read_write> cInstMvpNorm: array<mat4x4<f32>>;

@group(1) @binding(0) var cHizTex: texture_2d<f32>;
@group(1) @binding(1) var cHizTexCur: texture_2d<f32>;

var<workgroup> smInstHizMask: array<atomic<u32>, 4>;

fn getVisInstIdx(groupIdx: u32, slot: u32) -> u32 {
  if (allGroups[groupIdx].visInstMeta.y == 0u) { return slot; }
  let vecIdx = slot >> 3u;
  let compIdx = (slot >> 1u) & 3u;
  let halfShift = (slot & 1u) * 16u;
  return (allGroups[groupIdx].visInstPack[vecIdx][compIdx] >> halfShift) & 0xFFFFu;
}

fn isOccludedByHiZEx(sphereIn: vec4<f32>, forceCurrent: bool) -> bool {
  let hizInfo = cam.hizInfo;
  let hizW0 = hizInfo.x;
  let hizH0 = hizInfo.y;
  let maxMip = hizInfo.z;
  if (hizW0 == 0u || hizH0 == 0u || (!forceCurrent && hizInfo.w == 0u)) {
    return false;
  }

  let isMotion = !forceCurrent && ((cam.frameMeta.z & 64u) != 0u);
  let rScale = select(1.03, 1.14, isMotion);
  let r = sphereIn.w * rScale;
  var vMat = cam.prevView;
  var pMat = cam.prevProj;
  if (forceCurrent) {
    vMat = cam.curView;
    pMat = cam.curProj;
  }
  let viewC = (vMat * vec4<f32>(sphereIn.xyz, 1.0)).xyz;
  let z = -viewC.z;
  let nearP = max(cam.extraF.z, 0.1);
  if (z - r <= nearP + 0.05) {
    return false;
  }

  let p00 = pMat[0][0];
  let p11 = pMat[1][1];

  let cx = viewC.x;
  let lx2 = cx * cx + z * z;
  var minNdcX = -1.0;
  var maxNdcX = 1.0;
  if (lx2 > r * r) {
    let invL = inverseSqrt(lx2);
    let ux = cx * invL;
    let uz = z * invL;
    let sinA = r * invL;
    let cosA = sqrt(max(0.0, 1.0 - sinA * sinA));
    let leftX = ux * cosA - uz * sinA;
    let leftZ = uz * cosA + ux * sinA;
    let rightX = ux * cosA + uz * sinA;
    let rightZ = uz * cosA - ux * sinA;
    if (leftZ > 1e-4) { minNdcX = p00 * (leftX / leftZ); }
    if (rightZ > 1e-4) { maxNdcX = p00 * (rightX / rightZ); }
  }

  let cy = viewC.y;
  let ly2 = cy * cy + z * z;
  var minNdcY = -1.0;
  var maxNdcY = 1.0;
  if (ly2 > r * r) {
    let invL = inverseSqrt(ly2);
    let uy = cy * invL;
    let uz = z * invL;
    let sinA = r * invL;
    let cosA = sqrt(max(0.0, 1.0 - sinA * sinA));
    let botY = uy * cosA - uz * sinA;
    let botZ = uz * cosA + uy * sinA;
    let topY = uy * cosA + uz * sinA;
    let topZ = uz * cosA - uy * sinA;
    if (botZ > 1e-4) { minNdcY = p11 * (botY / botZ); }
    if (topZ > 1e-4) { maxNdcY = p11 * (topY / topZ); }
  }

  if (isMotion && (minNdcX < -1.0 || maxNdcX > 1.0 || minNdcY < -1.0 || maxNdcY > 1.0)) {
    return false;
  }

  let uvMinX = clamp(minNdcX * 0.5 + 0.5, 0.0, 1.0);
  let uvMaxX = clamp(maxNdcX * 0.5 + 0.5, 0.0, 1.0);
  let uvMinY = clamp(0.5 - maxNdcY * 0.5, 0.0, 1.0);
  let uvMaxY = clamp(0.5 - minNdcY * 0.5, 0.0, 1.0);
  if (uvMaxX <= uvMinX || uvMaxY <= uvMinY) {
    return false;
  }

  let zNearSphere = z - r;
  let clipZ = pMat[2][2] * (-zNearSphere) + pMat[3][2];
  let ndcZMin = clipZ / zNearSphere;

  let rectW = (uvMaxX - uvMinX) * f32(hizW0);
  let rectH = (uvMaxY - uvMinY) * f32(hizH0);
  let mip = u32(clamp(ceil(log2(max(max(rectW, rectH) * (1.0 / 3.0), 1.0))), 0.0, f32(maxMip)));

  let mipW = max(1u, hizW0 >> mip);
  let mipH = max(1u, hizH0 >> mip);
  let x0 = min(u32(floor(uvMinX * f32(mipW))), mipW - 1u);
  let x1 = min(u32(floor(uvMaxX * f32(mipW))), mipW - 1u);
  let y0 = min(u32(floor(uvMinY * f32(mipH))), mipH - 1u);
  let y1 = min(u32(floor(uvMaxY * f32(mipH))), mipH - 1u);

  let mipI = i32(mip);
  var d00: f32;
  var d10: f32;
  var d01: f32;
  var d11: f32;
  if (forceCurrent) {
    d00 = textureLoad(cHizTexCur, vec2<i32>(i32(x0), i32(y0)), mipI).r;
    d10 = textureLoad(cHizTexCur, vec2<i32>(i32(x1), i32(y0)), mipI).r;
    d01 = textureLoad(cHizTexCur, vec2<i32>(i32(x0), i32(y1)), mipI).r;
    d11 = textureLoad(cHizTexCur, vec2<i32>(i32(x1), i32(y1)), mipI).r;
  } else {
    d00 = textureLoad(cHizTex, vec2<i32>(i32(x0), i32(y0)), mipI).r;
    d10 = textureLoad(cHizTex, vec2<i32>(i32(x1), i32(y0)), mipI).r;
    d01 = textureLoad(cHizTex, vec2<i32>(i32(x0), i32(y1)), mipI).r;
    d11 = textureLoad(cHizTex, vec2<i32>(i32(x1), i32(y1)), mipI).r;
  }
  let maxCornerZ = max(max(d00, d10), max(d01, d11));
  if (ndcZMin <= (maxCornerZ + (1.0 - maxCornerZ) * 0.008 + 0.00001)) {
    return false;
  }
  if ((x1 - x0) > 1u || (y1 - y0) > 1u) {
    for (var y = y0; y <= y1; y = y + 1u) {
      for (var x = x0; x <= x1; x = x + 1u) {
        if ((x == x0 || x == x1) && (y == y0 || y == y1)) { continue; }
        var d: f32;
        if (forceCurrent) {
          d = textureLoad(cHizTexCur, vec2<i32>(i32(x), i32(y)), mipI).r;
        } else {
          d = textureLoad(cHizTex, vec2<i32>(i32(x), i32(y)), mipI).r;
        }
        if (ndcZMin <= (d + (1.0 - d) * 0.008 + 0.00001)) {
          return false;
        }
      }
    }
  }
  return true;
}

@compute @workgroup_size(64)
fn reset_scene_all(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let groupIdx = wid.x;
  if (lid.x == 0u) {
    if (groupIdx == 0u) {
      allCtrl.global.triCullWgX = 0u;
      allCtrl.global.triCullWgY = 1u;
      allCtrl.global.triCullWgZ = 1u;
      allCtrl.global.clampedVisClusters = 0u;
      atomicStore(&allCtrl.global.visVertexCount, 0u);
      allCtrl.global.visInstanceCount = 1u;
      allCtrl.global.visFirstVertex = 0u;
      allCtrl.global.visFirstInstance = 0u;
      atomicStore(&allCtrl.global.totalVisClusters, 0u);
      atomicStore(&allCtrl.global.totalSurvTris, 0u);
      allCtrl.global.p1VisCount = 0u;
      allCtrl.global.visStartIdx = 0u;
    }

    allCtrl.groups[groupIdx].b0VertexCount = 144u;
    atomicStore(&allCtrl.groups[groupIdx].b0InstanceCount, 0u);
    allCtrl.groups[groupIdx].b0FirstVertex = 0u;
    allCtrl.groups[groupIdx].b0FirstInstance = 0u;

    allCtrl.groups[groupIdx].b1VertexCount = 252u;
    atomicStore(&allCtrl.groups[groupIdx].b1InstanceCount, 0u);
    allCtrl.groups[groupIdx].b1FirstVertex = 512u;
    allCtrl.groups[groupIdx].b1FirstInstance = 0u;

    allCtrl.groups[groupIdx].b2VertexCount = 336u;
    atomicStore(&allCtrl.groups[groupIdx].b2InstanceCount, 0u);
    allCtrl.groups[groupIdx].b2FirstVertex = 1024u;
    allCtrl.groups[groupIdx].b2FirstInstance = 0u;

    allCtrl.groups[groupIdx].b3VertexCount = 384u;
    atomicStore(&allCtrl.groups[groupIdx].b3InstanceCount, 0u);
    allCtrl.groups[groupIdx].b3FirstVertex = 1536u;
    allCtrl.groups[groupIdx].b3FirstInstance = 0u;

    atomicStore(&allCtrl.groups[groupIdx].visibleClusters, 0u);
    atomicStore(&allCtrl.groups[groupIdx].visibleTriangles, 0u);
    atomicStore(&allCtrl.groups[groupIdx].frustumCulled, 0u);
    atomicStore(&allCtrl.groups[groupIdx].backfaceCulled, 0u);
    atomicStore(&allCtrl.groups[groupIdx].fallbackClusters, 0u);
    atomicStore(&allCtrl.groups[groupIdx].requestedGroups, 0u);
    atomicStore(&allCtrl.groups[groupIdx].occludedCulled, 0u);
    atomicStore(&allCtrl.groups[groupIdx].pad1, 0u);
  }

  if (lid.x < 4u) {
    atomicStore(&smInstHizMask[lid.x], 0u);
  }
  workgroupBarrier();

  let visMeta = allGroups[groupIdx].visInstMeta;
  let visCount = visMeta.x;
  let globalInstOffset = visMeta.w;
  if (visCount > 0u) {
    let baseFlags = cam.frameMeta.z;
    let params1 = allGroups[groupIdx].params1;
    let isShadowF = cam.extraF.y;
    let hizInfo = cam.hizInfo;
    let vp = cam.viewProj;
    let invPosMax = select(1.0 / 16383.0, 1.0 / 32767.0, (params1.w & 2u) != 0u);
    let aMin = allGroups[groupIdx].aabbMinAndPageStride.xyz;
    let aExtQ = allGroups[groupIdx].aabbExtentAndTotalClusters.xyz * invPosMax;
    let doInstHiZ = (isShadowF <= 0.5) && ((baseFlags & 16u) != 0u) && (hizInfo.w != 0u);
    let runPhase2 = (isShadowF <= 0.5) && ((baseFlags & 512u) != 0u);
    for (var s = lid.x; s < visCount; s = s + 64u) {
      let idx = getVisInstIdx(groupIdx, s);
      let gInst = globalInstOffset + idx;
      let isDynamic = allInstances[gInst].instInfo.w > 0.5;
      let occlPrev = doInstHiZ && !isDynamic && isOccludedByHiZEx(allInstances[gInst].worldSphere, false);
      if (!occlPrev && s < 128u) {
        atomicOr(&smInstHizMask[s >> 5u], 1u << (s & 31u));
      }
      if (!occlPrev || runPhase2) {
        let m = allInstances[gInst].model;
        let mQuant = mat4x4<f32>(
          m[0] * aExtQ.x,
          m[1] * aExtQ.y,
          m[2] * aExtQ.z,
          m * vec4<f32>(aMin, 1.0)
        );
        cInstMvpNorm[gInst] = vp * mQuant;
      }
    }
  }

  workgroupBarrier();
  if (lid.x < 4u) {
    allCtrl.groups[groupIdx].instHizMask[lid.x] = atomicLoad(&smInstHizMask[lid.x]);
    allCtrl.groups[groupIdx].instP2Mask[lid.x] = 0u;
  }
}

@compute @workgroup_size(64)
fn reset_scene_phase2_all(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let groupIdx = wid.x;
  if (lid.x < 4u) {
    atomicStore(&smInstHizMask[lid.x], 0u);
  }
  workgroupBarrier();

  let visMeta = allGroups[groupIdx].visInstMeta;
  let visCount = min(visMeta.x, 128u);
  let globalInstOffset = visMeta.w;
  for (var s = lid.x; s < visCount; s = s + 64u) {
    let wIdx = s >> 5u;
    let bit = 1u << (s & 31u);
    if ((allCtrl.groups[groupIdx].instHizMask[wIdx] & bit) != 0u) {
      continue;
    }
    let idx = getVisInstIdx(groupIdx, s);
    let gInst = globalInstOffset + idx;
    if (!isOccludedByHiZEx(allInstances[gInst].worldSphere, true)) {
      atomicOr(&smInstHizMask[wIdx], bit);
    }
  }

  workgroupBarrier();
  if (lid.x < 4u) {
    allCtrl.groups[groupIdx].instP2Mask[lid.x] = atomicLoad(&smInstHizMask[lid.x]);
  }
}
