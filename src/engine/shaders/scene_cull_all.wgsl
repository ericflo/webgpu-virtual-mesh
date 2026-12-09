// Unified Single-Dispatch Multi-Asset GPU Micro-LOD Culling (WebGPU 1.0 Core, exactly 8 storage buffers!)
// Collapses N serialized per-asset cull_scene / cull_lookahead_requests / cull_scene_phase2 dispatches
// (each triggering a full-GPU storage barrier on shared allMainCtrlBuf / sceneVisibleBuf) into ONE
// barrier-free dispatchWorkgroups(totalWgs) with O(1) L0-constant-cached workgroup lookup & ZERO empty 2D waves!

const PAGE_NOT_RESIDENT: u32 = 0xFFFFFFFFu;
const INVALID_GROUP: u32 = 0xFFFFFFFFu;
override SPEC_ENABLE_HIZ: bool = true;

struct SceneInstUniforms {
  viewProj: mat4x4<f32>,
  frustumPlanes: array<vec4<f32>, 6>,
  camPosAndProjScale: vec4<f32>,
  cullCamPosAndThresh: vec4<f32>,
  aabbMinAndPageStride: vec4<f32>,
  aabbExtentAndTotalClusters: vec4<f32>,
  params0: vec4<u32>,
  params1: vec4<u32>,
  matTintAndScale: vec4<f32>,
  matExtra: vec4<f32>,
  prevView: mat4x4<f32>,
  prevProj: mat4x4<f32>,
  hizInfo: vec4<u32>,
  visInstMeta: vec4<u32>,
  visInstPack: array<vec4<u32>, 16>,
  visInstMaxWgX: array<vec4<u32>, 16>,
  curView: mat4x4<f32>,
  curProj: mat4x4<f32>,
};

// Exact 1280-byte stride matching INST_UNIFORM_STRIDE in allInstUniformBuf (1088B + 16B offsets + 176B pad)
// offsets: x = clusterMetaWordOffset, y = pageTableWordOffset, z = groupReqWordOffset, w = pageUseWordOffset
struct SceneInstUniformSlot {
  u: SceneInstUniforms,
  offsets: vec4<u32>,
  padStrided: array<vec4<u32>, 11>,
};

struct MeshInstance {
  model: mat4x4<f32>,
  normalMat: mat4x4<f32>,
  instInfo: vec4<f32>,
  worldSphere: vec4<f32>,
};

struct VisibleInstCluster {
  clusterId: u32,
  globalInstAndVert: u32,
  instAndTri: u32,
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

// 1 uniform buffer + exactly 8 storage buffers (100% WebGPU 1.0 Core portable!)
@group(0) @binding(0) var<uniform> cullWork: array<vec4<u32>, 4096>;
@group(0) @binding(1) var<storage, read> allUniforms: array<SceneInstUniformSlot>;
@group(0) @binding(2) var<storage, read> allClustersRaw: array<u32>;
@group(0) @binding(3) var<storage, read> allPageTable: array<u32>;
@group(0) @binding(4) var<storage, read> allInstances: array<MeshInstance>;
@group(0) @binding(5) var<storage, read_write> visibleList: array<VisibleInstCluster>;
@group(0) @binding(6) var<storage, read_write> allCtrl: SceneAllControl;
@group(0) @binding(7) var<storage, read_write> allFeedback: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> cPagePool: array<u32>;

@group(1) @binding(0) var cHizTex: texture_2d<f32>;
@group(1) @binding(1) var cHizTexCur: texture_2d<f32>;

fn getGroupStateBits(ptOff: u32, groupBitsWordOff: u32, groupId: u32) -> u32 {
  let wordIdx = ptOff + groupBitsWordOff + (groupId >> 4u);
  let shift = (groupId & 15u) << 1u;
  return (allPageTable[wordIdx] >> shift) & 3u;
}

fn isGroupReady(ptOff: u32, groupBitsWordOff: u32, groupId: u32) -> bool {
  return (getGroupStateBits(ptOff, groupBitsWordOff, groupId) & 1u) != 0u;
}

fn isForceRefine(ptOff: u32, groupBitsWordOff: u32, groupId: u32) -> bool {
  return (getGroupStateBits(ptOff, groupBitsWordOff, groupId) & 2u) != 0u;
}

fn getVisInstIdx(groupIdx: u32, slot: u32) -> u32 {
  let vecIdx = slot >> 3u;
  let compIdx = (slot >> 1u) & 3u;
  let halfShift = (slot & 1u) * 16u;
  return (allUniforms[groupIdx].u.visInstPack[vecIdx][compIdx] >> halfShift) & 0xFFFFu;
}

fn getVisInstMaxWgX(groupIdx: u32, slot: u32) -> u32 {
  let vecIdx = slot >> 3u;
  let compIdx = (slot >> 1u) & 3u;
  let halfShift = (slot & 1u) * 16u;
  return (allUniforms[groupIdx].u.visInstMaxWgX[vecIdx][compIdx] >> halfShift) & 0xFFFFu;
}

fn transformSphereMat(s: vec4<f32>, m: mat4x4<f32>, sc: f32) -> vec4<f32> {
  let wc = (m * vec4<f32>(s.xyz, 1.0)).xyz;
  return vec4<f32>(wc, s.w * sc);
}

fn projectError(worldErr: f32, sphere: vec4<f32>, camPos: vec3<f32>, projScale: f32) -> f32 {
  let dist = max(length(sphere.xyz - camPos) - sphere.w, 0.08);
  return (worldErr * projScale) / dist;
}

fn sphereInFrustum(groupIdx: u32, sphere: vec4<f32>) -> bool {
  // Test NEAR (4) first -> rejects behind-camera clusters on plane 1 instead of plane 5!
  let p4 = allUniforms[groupIdx].u.frustumPlanes[4u];
  if (dot(p4.xyz, sphere.xyz) + p4.w < -sphere.w) { return false; }
  let p0 = allUniforms[groupIdx].u.frustumPlanes[0u];
  if (dot(p0.xyz, sphere.xyz) + p0.w < -sphere.w) { return false; }
  let p1 = allUniforms[groupIdx].u.frustumPlanes[1u];
  if (dot(p1.xyz, sphere.xyz) + p1.w < -sphere.w) { return false; }
  let p5 = allUniforms[groupIdx].u.frustumPlanes[5u];
  if (dot(p5.xyz, sphere.xyz) + p5.w < -sphere.w) { return false; }
  let p2 = allUniforms[groupIdx].u.frustumPlanes[2u];
  if (dot(p2.xyz, sphere.xyz) + p2.w < -sphere.w) { return false; }
  let p3 = allUniforms[groupIdx].u.frustumPlanes[3u];
  if (dot(p3.xyz, sphere.xyz) + p3.w < -sphere.w) { return false; }
  return true;
}

fn unpackSnorm8(b: u32) -> f32 {
  let s = i32(b << 24u) >> 24;
  return clamp(f32(s) / 127.0, -1.0, 1.0);
}

fn isBackfaceCulledLocal(
  localSphere: vec4<f32>,
  conePacked: u32,
  gInst: u32,
  modelPos: vec3<f32>,
  camPos: vec3<f32>,
  isUniformScale: bool,
  precomputedLocalCam: vec3<f32>
) -> bool {
  let cutoff = unpackSnorm8((conePacked >> 24u) & 0xFFu);
  if (cutoff >= 0.99 || cutoff < -0.99) {
    return false;
  }
  var localCam = precomputedLocalCam;
  if (!isUniformScale) {
    let normalMat = allInstances[gInst].normalMat;
    let camDelta = camPos - modelPos;
    localCam = vec3<f32>(
      dot(normalMat[0].xyz, camDelta),
      dot(normalMat[1].xyz, camDelta),
      dot(normalMat[2].xyz, camDelta)
    );
  }
  let rawAxis = vec3<f32>(
    unpackSnorm8(conePacked & 0xFFu),
    unpackSnorm8((conePacked >> 8u) & 0xFFu),
    unpackSnorm8((conePacked >> 16u) & 0xFFu)
  );
  let toCenter = localSphere.xyz - localCam;
  let cRaw = dot(toCenter, rawAxis);
  if (cRaw <= 0.0) { return false; }
  let c = cRaw * inverseSqrt(dot(rawAxis, rawAxis));
  let s = sqrt(max(0.0, dot(toCenter, toCenter) - c * c));
  let cosT = sqrt(max(0.0, 1.0 - cutoff * cutoff));
  return (c * cosT - s * cutoff) > localSphere.w;
}

fn isOccludedByHiZEx(groupIdx: u32, sphereIn: vec4<f32>, forceCurrent: bool) -> bool {
  let hizInfo = allUniforms[groupIdx].u.hizInfo;
  let hizW0 = hizInfo.x;
  let hizH0 = hizInfo.y;
  let maxMip = hizInfo.z;
  if (hizW0 == 0u || hizH0 == 0u || (!forceCurrent && hizInfo.w == 0u)) {
    return false;
  }

  let isMotion = !forceCurrent && ((allUniforms[groupIdx].u.params0.z & 64u) != 0u);
  let rScale = select(1.03, 1.14, isMotion);
  let r = sphereIn.w * rScale;
  var vMat = allUniforms[groupIdx].u.prevView;
  var pMat = allUniforms[groupIdx].u.prevProj;
  if (forceCurrent) {
    vMat = allUniforms[groupIdx].u.curView;
    pMat = allUniforms[groupIdx].u.curProj;
  }
  let viewC = (vMat * vec4<f32>(sphereIn.xyz, 1.0)).xyz;
  let z = -viewC.z;
  let nearP = max(allUniforms[groupIdx].u.matExtra.z, 0.1);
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

// Workgroup LDS 64-lane compaction buffers (32 B total -> zero occupancy hit, up to 64x fewer global L2 atomics
// on totalVisClusters & stat counters + 100% coalesced visibleList[] writes!)
var<workgroup> smCullVisMask: array<atomic<u32>, 2>;
var<workgroup> smCullStats: array<atomic<u32>, 5>; // [0]=frustum, [1]=backface, [2]=occluded, [3]=visTris, [4]=fallback
var<workgroup> smCullBaseGi: u32;

@compute @workgroup_size(64)
fn cull_scene_all(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let workWord = cullWork[wid.x >> 2u][wid.x & 3u];
  let groupIdx = workWord >> 26u;
  let visSlot = (workWord >> 19u) & 127u;
  let localWgX = workWord & 0x7FFFFu;
  let cid = localWgX * 64u + lid.x;

  let params1 = allUniforms[groupIdx].u.params1;
  let totalClusters = params1.z;
  let flags = allUniforms[groupIdx].u.params0.z;
  let maxVis = allUniforms[groupIdx].u.params0.w;
  let wantStats = (flags & 128u) != 0u;
  let hizWord = allCtrl.groups[groupIdx].instHizMask[visSlot >> 5u];
  let hizActive = ((hizWord >> (visSlot & 31u)) & 1u) != 0u;

  var isVis = false;
  var savedSlot = 0u;
  var savedClusterDataOff = 0u;
  var savedVertCnt = 0u;
  var savedTriCnt = 0u;
  var savedGlobalInstIdx = 0u;
  var savedInstIdx = 0u;

  loop {
    if (cid >= totalClusters || !hizActive) { break; }

    let instIdx = getVisInstIdx(groupIdx, visSlot);
    let globalInstIdx = allUniforms[groupIdx].u.visInstMeta.w + instIdx;
    let offsets = allUniforms[groupIdx].offsets;
    let cmOff = offsets.x;
    let ptOff = offsets.y;
    let reqOff = offsets.z;
    let useOff = offsets.w;
    let groupBitsWordOff = params1.y;

    let instInfo = allInstances[globalInstIdx].instInfo;
    let sc = instInfo.x;
    let cullCamPos = allUniforms[groupIdx].u.cullCamPosAndThresh.xyz;
    let errorThreshold = allUniforms[groupIdx].u.cullCamPosAndThresh.w;
    let projScale = allUniforms[groupIdx].u.camPosAndProjScale.w;

    let hotBase = cmOff + cid * 6u;
    let parentErrRaw = bitcast<f32>(allClustersRaw[hotBase + 4u]);
    let lodAndGroup = allClustersRaw[hotBase + 5u];
    let ownGroupId = (lodAndGroup >> 8u) & 0xFFFFFFu;
    let rawMaxWgX = getVisInstMaxWgX(groupIdx, visSlot);
    let hasBypass = ((flags & 256u) != 0u) && ((rawMaxWgX & 0x8000u) != 0u);
    let isUniformScale = instInfo.z > 0.5;
    var lCam = vec3<f32>(0.0);
    if (isUniformScale) {
      // Compute lCam in a tight scope so the 64B model matrix does NOT stay live in 16 VGPRs across 95%-rejected clusters!
      let invSc2 = 1.0 / (sc * sc);
      let camD = cullCamPos - allInstances[globalInstIdx].model[3].xyz;
      lCam = vec3<f32>(
        dot(allInstances[globalInstIdx].model[0].xyz, camD),
        dot(allInstances[globalInstIdx].model[1].xyz, camD),
        dot(allInstances[globalInstIdx].model[2].xyz, camD)
      ) * invSc2;
    }
    var parentErrPx: f32;
    if (parentErrRaw > 1e20) {
      parentErrPx = 1e20;
    } else if (parentErrRaw < 0.0) {
      parentErrPx = 0.0;
    } else if (isUniformScale) {
      let psX = bitcast<f32>(allClustersRaw[hotBase + 0u]);
      let psY = bitcast<f32>(allClustersRaw[hotBase + 1u]);
      let psZ = bitcast<f32>(allClustersRaw[hotBase + 2u]);
      let psW = bitcast<f32>(allClustersRaw[hotBase + 3u]);
      let dist = max(length(vec3<f32>(psX, psY, psZ) - lCam) - psW, 0.08 / sc);
      parentErrPx = (parentErrRaw * projScale) / dist;
    } else {
      let parentSphere = vec4<f32>(
        bitcast<f32>(allClustersRaw[hotBase + 0u]),
        bitcast<f32>(allClustersRaw[hotBase + 1u]),
        bitcast<f32>(allClustersRaw[hotBase + 2u]),
        bitcast<f32>(allClustersRaw[hotBase + 3u])
      );
      let wParentSphere = transformSphereMat(parentSphere, allInstances[globalInstIdx].model, sc);
      parentErrPx = projectError(parentErrRaw * sc, wParentSphere, cullCamPos, projScale);
    }
    if (parentErrPx <= errorThreshold) {
      if (!hasBypass || !isForceRefine(ptOff, groupBitsWordOff, ownGroupId)) { break; }
    }

    let coldBase = cmOff + totalClusters * 6u + cid * 14u;
    let pageId = allClustersRaw[coldBase + 10u] & 0xFFFFu;
    let slot = allPageTable[ptOff + pageId];
    let ownGrpReady = isGroupReady(ptOff, groupBitsWordOff, ownGroupId);
    if (slot == PAGE_NOT_RESIDENT && ownGrpReady) { break; }
    let isReady = (slot != PAGE_NOT_RESIDENT) && ownGrpReady;
    let waitingHizWarmup = (flags & 32u) != 0u;
    if (!isReady && waitingHizWarmup) { break; }

    let childGroupId = allClustersRaw[coldBase + 11u];
    let ownErrRaw = bitcast<f32>(allClustersRaw[coldBase + 8u]);
    var ownErrPx: f32;
    if (ownErrRaw < 0.0) {
      ownErrPx = 0.0;
    } else if (ownErrRaw > 1e20) {
      ownErrPx = 1e20;
    } else {
      let ownSphere = vec4<f32>(
        bitcast<f32>(allClustersRaw[coldBase + 4u]),
        bitcast<f32>(allClustersRaw[coldBase + 5u]),
        bitcast<f32>(allClustersRaw[coldBase + 6u]),
        bitcast<f32>(allClustersRaw[coldBase + 7u])
      );
      if (isUniformScale) {
        let dist = max(length(ownSphere.xyz - lCam) - ownSphere.w, 0.08 / sc);
        ownErrPx = (ownErrRaw * projScale) / dist;
      } else {
        let wOwnSphere = transformSphereMat(ownSphere, allInstances[globalInstIdx].model, sc);
        ownErrPx = projectError(ownErrRaw * sc, wOwnSphere, cullCamPos, projScale);
      }
    }
    let wantsFiner =
      (childGroupId != INVALID_GROUP) &&
      ((ownErrPx > errorThreshold) || (hasBypass && isForceRefine(ptOff, groupBitsWordOff, childGroupId)));

    var isFallback = false;
    if (isReady) {
      if (wantsFiner) {
        if (isGroupReady(ptOff, groupBitsWordOff, childGroupId)) { break; }
        isFallback = true;
      }
    } else {
      if (wantsFiner) { break; }
    }

    let cullSphere = vec4<f32>(
      bitcast<f32>(allClustersRaw[coldBase + 0u]),
      bitcast<f32>(allClustersRaw[coldBase + 1u]),
      bitcast<f32>(allClustersRaw[coldBase + 2u]),
      bitcast<f32>(allClustersRaw[coldBase + 3u])
    );
    let recordStats = isReady && wantStats;
    let model = allInstances[globalInstIdx].model;
    let wCullSphere = transformSphereMat(cullSphere, model, sc);
    if ((flags & 1u) != 0u && !sphereInFrustum(groupIdx, wCullSphere)) {
      if (recordStats) { atomicAdd(&smCullStats[0u], 1u); }
      break;
    }
    let normalConePacked = allClustersRaw[coldBase + 9u];
    if ((flags & 2u) != 0u && isBackfaceCulledLocal(cullSphere, normalConePacked, globalInstIdx, model[3].xyz, cullCamPos, isUniformScale, lCam)) {
      if (recordStats) { atomicAdd(&smCullStats[1u], 1u); }
      break;
    }
    if (SPEC_ENABLE_HIZ && (flags & 16u) != 0u && (instInfo.w <= 0.5) && isOccludedByHiZEx(groupIdx, wCullSphere, false)) {
      if (recordStats && (flags & 512u) == 0u) { atomicAdd(&smCullStats[2u], 1u); }
      break;
    }

    if (!isReady) {
      let prio = u32(clamp(parentErrPx * 1024.0, 1.0, 268435455.0)) | 0x80000000u;
      let prev = atomicMax(&allFeedback[reqOff + ownGroupId], prio);
      if (prev == 0u) {
        atomicAdd(&allCtrl.groups[groupIdx].requestedGroups, 1u);
      }
      break;
    }

    let curF = allUniforms[groupIdx].u.params0.x;
    let deferLruToWarmup = waitingHizWarmup && wantStats;
    if (!deferLruToWarmup && atomicLoad(&allFeedback[useOff + pageId]) != curF) {
      atomicStore(&allFeedback[useOff + pageId], curF);
    }
    if (isFallback && childGroupId != INVALID_GROUP && !waitingHizWarmup) {
      let prio = u32(clamp(ownErrPx * 1024.0, 1.0, 268435455.0));
      let prev = atomicMax(&allFeedback[reqOff + childGroupId], prio);
      if (prev == 0u) {
        atomicAdd(&allCtrl.groups[groupIdx].requestedGroups, 1u);
      }
    }

    let clusterDataOff = allClustersRaw[coldBase + 12u];
    let vertCountTriCnt = allClustersRaw[coldBase + 13u];
    let vertCnt = vertCountTriCnt & 0xFFFFu;
    let triCnt = (vertCountTriCnt >> 16u) & 0x7FFFu;

    savedSlot = slot;
    savedClusterDataOff = clusterDataOff;
    savedVertCnt = vertCnt;
    savedTriCnt = triCnt;
    savedGlobalInstIdx = globalInstIdx;
    savedInstIdx = instIdx;
    isVis = true;
    atomicOr(&smCullVisMask[lid.x >> 5u], 1u << (lid.x & 31u));
    if (recordStats) {
      atomicAdd(&smCullStats[3u], triCnt);
      if (isFallback) {
        atomicAdd(&smCullStats[4u], 1u);
      }
    }
    break;
  }

  workgroupBarrier();

  let m0 = atomicLoad(&smCullVisMask[0u]);
  let m1 = atomicLoad(&smCullVisMask[1u]);
  let c0 = countOneBits(m0);
  let visCnt = c0 + countOneBits(m1);
  if (lid.x == 0u) {
    var baseGi = 0u;
    if (visCnt > 0u) {
      baseGi = atomicAdd(&allCtrl.global.totalVisClusters, visCnt);
      smCullBaseGi = baseGi;
    }
    if (wantStats) {
      let sF = atomicLoad(&smCullStats[0u]);
      if (sF > 0u) { atomicAdd(&allCtrl.groups[groupIdx].frustumCulled, sF); }
      let sB = atomicLoad(&smCullStats[1u]);
      if (sB > 0u) { atomicAdd(&allCtrl.groups[groupIdx].backfaceCulled, sB); }
      let sO = atomicLoad(&smCullStats[2u]);
      if (sO > 0u) { atomicAdd(&allCtrl.groups[groupIdx].occludedCulled, sO); }
      if (visCnt > 0u && baseGi < maxVis) {
        let visAdded = min(visCnt, maxVis - baseGi);
        atomicAdd(&allCtrl.groups[groupIdx].visibleClusters, visAdded);
        let sT = atomicLoad(&smCullStats[3u]);
        if (sT > 0u) { atomicAdd(&allCtrl.groups[groupIdx].visibleTriangles, sT); }
        let sFb = atomicLoad(&smCullStats[4u]);
        if (sFb > 0u) { atomicAdd(&allCtrl.groups[groupIdx].fallbackClusters, sFb); }
      }
    }
  }

  workgroupBarrier();

  if (isVis) {
    let wIdx = lid.x >> 5u;
    let bit = lid.x & 31u;
    let maskBelow = select((1u << bit) - 1u, 0u, bit == 0u);
    let localSlot = select(countOneBits(m0 & maskBelow), c0 + countOneBits(m1 & maskBelow), wIdx != 0u);
    let gi = smCullBaseGi + localSlot;
    if (gi < maxVis) {
      let pageStrideWords = bitcast<u32>(allUniforms[groupIdx].u.aabbMinAndPageStride.w);
      let clusterBaseWord = savedSlot * pageStrideWords + savedClusterDataOff;
      let hasUvs = (params1.w & 1u) != 0u;
      let h0 = cPagePool[clusterBaseWord + 0u];
      let h1 = cPagePool[clusterBaseWord + 1u];
      let h2 = cPagePool[clusterBaseWord + 2u];
      var uvMin = 0u;
      var bu = 0u;
      var bv = 0u;
      if (hasUvs) {
        uvMin = cPagePool[clusterBaseWord + 3u];
        let h4 = cPagePool[clusterBaseWord + 4u];
        bu = h4 & 31u;
        bv = (h4 >> 5u) & 31u;
      }
      let bx = (h1 >> 16u) & 31u;
      let by = (h1 >> 21u) & 31u;
      let bz = (h1 >> 26u) & 31u;
      let vertBits = bx + by + bz + select(22u, 16u, hasUvs) + bu + bv;
      let h2Packed = (h2 & 0xFFFF00FFu) | ((vertBits & 0xFFu) << 8u);
      let dataBaseWord = clusterBaseWord + select(3u, 5u, hasUvs);
      let groupIdPlus1 = (groupIdx + 1u) & 63u;
      visibleList[gi] = VisibleInstCluster(
        cid,
        (((groupIdPlus1 >> 5u) & 1u) << 28u) | ((bu & 31u) << 23u) | ((savedVertCnt & 511u) << 14u) | (savedGlobalInstIdx & 0x3FFFu),
        ((bv & 31u) << 25u) | ((groupIdPlus1 & 31u) << 20u) | ((savedTriCnt & 0xFFu) << 12u) | (savedInstIdx & 0xFFFu),
        dataBaseWord,
        h0,
        h1,
        h2Packed,
        uvMin
      );
    }
  }
}

@compute @workgroup_size(64)
fn cull_lookahead_all(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let workWord = cullWork[wid.x >> 2u][wid.x & 3u];
  let groupIdx = workWord >> 26u;
  let visSlot = (workWord >> 19u) & 127u;
  let localWgX = workWord & 0x7FFFFu;
  let cid = localWgX * 64u + lid.x;

  let params1 = allUniforms[groupIdx].u.params1;
  let totalClusters = params1.z;
  if (cid >= totalClusters) { return; }

  let instIdx = getVisInstIdx(groupIdx, visSlot);
  let globalInstIdx = allUniforms[groupIdx].u.visInstMeta.w + instIdx;
  let offsets = allUniforms[groupIdx].offsets;
  let cmOff = offsets.x;
  let ptOff = offsets.y;
  let reqOff = offsets.z;
  let useOff = offsets.w;
  let groupBitsWordOff = params1.y;

  let instInfo = allInstances[globalInstIdx].instInfo;
  let sc = instInfo.x;
  let lookPos = allUniforms[groupIdx].u.cullCamPosAndThresh.xyz;
  let effThresh = allUniforms[groupIdx].u.cullCamPosAndThresh.w;
  let projScale = allUniforms[groupIdx].u.camPosAndProjScale.w;

  let hotBase = cmOff + cid * 6u;
  let parentErrRaw = bitcast<f32>(allClustersRaw[hotBase + 4u]);
  let lodAndGroup = allClustersRaw[hotBase + 5u];
  let ownGroupId = (lodAndGroup >> 8u) & 0xFFFFFFu;
  let isUniformScale = instInfo.z > 0.5;
  var lCam = vec3<f32>(0.0);
  if (isUniformScale) {
    let invSc2 = 1.0 / (sc * sc);
    let camD = lookPos - allInstances[globalInstIdx].model[3].xyz;
    lCam = vec3<f32>(
      dot(allInstances[globalInstIdx].model[0].xyz, camD),
      dot(allInstances[globalInstIdx].model[1].xyz, camD),
      dot(allInstances[globalInstIdx].model[2].xyz, camD)
    ) * invSc2;
  }
  var parentErrPx: f32;
  if (parentErrRaw > 1e20) {
    parentErrPx = 1e20;
  } else if (parentErrRaw < 0.0) {
    parentErrPx = 0.0;
  } else if (isUniformScale) {
    let ps = vec4<f32>(
      bitcast<f32>(allClustersRaw[hotBase + 0u]),
      bitcast<f32>(allClustersRaw[hotBase + 1u]),
      bitcast<f32>(allClustersRaw[hotBase + 2u]),
      bitcast<f32>(allClustersRaw[hotBase + 3u])
    );
    let dist = max(length(ps.xyz - lCam) - ps.w, 0.08 / sc);
    parentErrPx = (parentErrRaw * projScale) / dist;
  } else {
    let ps = vec4<f32>(
      bitcast<f32>(allClustersRaw[hotBase + 0u]),
      bitcast<f32>(allClustersRaw[hotBase + 1u]),
      bitcast<f32>(allClustersRaw[hotBase + 2u]),
      bitcast<f32>(allClustersRaw[hotBase + 3u])
    );
    let wPs = transformSphereMat(ps, allInstances[globalInstIdx].model, sc);
    parentErrPx = projectError(parentErrRaw * sc, wPs, lookPos, projScale);
  }
  if (parentErrPx <= effThresh) { return; }

  let coldBase = cmOff + totalClusters * 6u + cid * 14u;
  let pageId = allClustersRaw[coldBase + 10u] & 0xFFFFu;
  let slot = allPageTable[ptOff + pageId];
  let ownGrpReady = isGroupReady(ptOff, groupBitsWordOff, ownGroupId);
  if (slot == PAGE_NOT_RESIDENT && ownGrpReady) { return; }
  let isReady = (slot != PAGE_NOT_RESIDENT) && ownGrpReady;

  let childGroupId = allClustersRaw[coldBase + 11u];
  let ownErrRaw = bitcast<f32>(allClustersRaw[coldBase + 8u]);
  var ownErrPx: f32;
  if (ownErrRaw < 0.0) {
    ownErrPx = 0.0;
  } else if (ownErrRaw > 1e20) {
    ownErrPx = 1e20;
  } else {
    let ownSphere = vec4<f32>(
      bitcast<f32>(allClustersRaw[coldBase + 4u]),
      bitcast<f32>(allClustersRaw[coldBase + 5u]),
      bitcast<f32>(allClustersRaw[coldBase + 6u]),
      bitcast<f32>(allClustersRaw[coldBase + 7u])
    );
    if (isUniformScale) {
      let dist = max(length(ownSphere.xyz - lCam) - ownSphere.w, 0.08 / sc);
      ownErrPx = (ownErrRaw * projScale) / dist;
    } else {
      let wOwn = transformSphereMat(ownSphere, allInstances[globalInstIdx].model, sc);
      ownErrPx = projectError(ownErrRaw * sc, wOwn, lookPos, projScale);
    }
  }

  let wantsFiner = (childGroupId != INVALID_GROUP) && (ownErrPx > effThresh);
  let prioScale = allUniforms[groupIdx].u.matExtra.x;
  let maxPrio = allUniforms[groupIdx].u.matExtra.z;
  let flags = allUniforms[groupIdx].u.params0.z;

  if (!wantsFiner) {
    if (!isReady) {
      let prio = u32(clamp(parentErrPx * 1024.0 * prioScale, 1.0, maxPrio));
      let prev = atomicMax(&allFeedback[reqOff + ownGroupId], prio);
      if (prev == 0u) { atomicAdd(&allCtrl.groups[groupIdx].requestedGroups, 1u); }
    } else if ((flags & 32u) != 0u) {
      let curF = allUniforms[groupIdx].u.params0.x;
      if (atomicLoad(&allFeedback[useOff + pageId]) != curF) {
        atomicStore(&allFeedback[useOff + pageId], curF);
      }
    }
  } else if (isReady && !isGroupReady(ptOff, groupBitsWordOff, childGroupId)) {
    let prio = u32(clamp(ownErrPx * 1024.0 * prioScale, 1.0, maxPrio));
    let prev = atomicMax(&allFeedback[reqOff + childGroupId], prio);
    if (prev == 0u) { atomicAdd(&allCtrl.groups[groupIdx].requestedGroups, 1u); }
  }
}

@compute @workgroup_size(64)
fn cull_scene_phase2_all(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let workWord = cullWork[wid.x >> 2u][wid.x & 3u];
  let groupIdx = workWord >> 26u;
  let visSlot = (workWord >> 19u) & 127u;
  let localWgX = workWord & 0x7FFFFu;
  let cid = localWgX * 64u + lid.x;

  let params1 = allUniforms[groupIdx].u.params1;
  let totalClusters = params1.z;
  if (cid >= totalClusters) { return; }

  let wIdx = visSlot >> 5u;
  let bit = 1u << (visSlot & 31u);
  let inP1 = (allCtrl.groups[groupIdx].instHizMask[wIdx] & bit) != 0u;
  let inP2 = (allCtrl.groups[groupIdx].instP2Mask[wIdx] & bit) != 0u;
  if (!inP1 && !inP2) { return; }

  let instIdx = getVisInstIdx(groupIdx, visSlot);
  let globalInstIdx = allUniforms[groupIdx].u.visInstMeta.w + instIdx;
  let flags = allUniforms[groupIdx].u.params0.z;
  let offsets = allUniforms[groupIdx].offsets;
  let cmOff = offsets.x;
  let ptOff = offsets.y;
  let reqOff = offsets.z;
  let useOff = offsets.w;
  let groupBitsWordOff = params1.y;

  let model = allInstances[globalInstIdx].model;
  let instInfo = allInstances[globalInstIdx].instInfo;
  let sc = instInfo.x;
  let cullCamPos = allUniforms[groupIdx].u.cullCamPosAndThresh.xyz;
  let errorThreshold = allUniforms[groupIdx].u.cullCamPosAndThresh.w;
  let projScale = allUniforms[groupIdx].u.camPosAndProjScale.w;

  let hotBase = cmOff + cid * 6u;
  let parentErrRaw = bitcast<f32>(allClustersRaw[hotBase + 4u]);
  let lodAndGroup = allClustersRaw[hotBase + 5u];
  let ownGroupId = (lodAndGroup >> 8u) & 0xFFFFFFu;
  let rawMaxWgX = getVisInstMaxWgX(groupIdx, visSlot);
  let hasBypass = ((flags & 256u) != 0u) && ((rawMaxWgX & 0x8000u) != 0u);
  let isUniformScale = instInfo.z > 0.5;
  var lCam = vec3<f32>(0.0);
  if (isUniformScale) {
    let invSc2 = 1.0 / (sc * sc);
    let camD = cullCamPos - model[3].xyz;
    lCam = vec3<f32>(dot(model[0].xyz, camD), dot(model[1].xyz, camD), dot(model[2].xyz, camD)) * invSc2;
  }
  var parentErrPx: f32;
  if (parentErrRaw > 1e20) {
    parentErrPx = 1e20;
  } else if (parentErrRaw < 0.0) {
    parentErrPx = 0.0;
  } else if (isUniformScale) {
    let ps = vec4<f32>(
      bitcast<f32>(allClustersRaw[hotBase + 0u]),
      bitcast<f32>(allClustersRaw[hotBase + 1u]),
      bitcast<f32>(allClustersRaw[hotBase + 2u]),
      bitcast<f32>(allClustersRaw[hotBase + 3u])
    );
    let dist = max(length(ps.xyz - lCam) - ps.w, 0.08 / sc);
    parentErrPx = (parentErrRaw * projScale) / dist;
  } else {
    let ps = vec4<f32>(
      bitcast<f32>(allClustersRaw[hotBase + 0u]),
      bitcast<f32>(allClustersRaw[hotBase + 1u]),
      bitcast<f32>(allClustersRaw[hotBase + 2u]),
      bitcast<f32>(allClustersRaw[hotBase + 3u])
    );
    let wPs = transformSphereMat(ps, model, sc);
    parentErrPx = projectError(parentErrRaw * sc, wPs, cullCamPos, projScale);
  }
  if (parentErrPx <= errorThreshold) {
    if (!hasBypass || !isForceRefine(ptOff, groupBitsWordOff, ownGroupId)) { return; }
  }

  let coldBase = cmOff + totalClusters * 6u + cid * 14u;
  let pageId = allClustersRaw[coldBase + 10u] & 0xFFFFu;
  let slot = allPageTable[ptOff + pageId];
  let ownGrpReady = isGroupReady(ptOff, groupBitsWordOff, ownGroupId);
  if (slot == PAGE_NOT_RESIDENT && ownGrpReady) { return; }
  let isReady = (slot != PAGE_NOT_RESIDENT) && ownGrpReady;

  let childGroupId = allClustersRaw[coldBase + 11u];
  let ownErrRaw = bitcast<f32>(allClustersRaw[coldBase + 8u]);
  var ownErrPx: f32;
  if (ownErrRaw < 0.0) {
    ownErrPx = 0.0;
  } else if (ownErrRaw > 1e20) {
    ownErrPx = 1e20;
  } else {
    let ownSphere = vec4<f32>(
      bitcast<f32>(allClustersRaw[coldBase + 4u]),
      bitcast<f32>(allClustersRaw[coldBase + 5u]),
      bitcast<f32>(allClustersRaw[coldBase + 6u]),
      bitcast<f32>(allClustersRaw[coldBase + 7u])
    );
    if (isUniformScale) {
      let dist = max(length(ownSphere.xyz - lCam) - ownSphere.w, 0.08 / sc);
      ownErrPx = (ownErrRaw * projScale) / dist;
    } else {
      let wOwn = transformSphereMat(ownSphere, model, sc);
      ownErrPx = projectError(ownErrRaw * sc, wOwn, cullCamPos, projScale);
    }
  }
  let wantsFiner =
    (childGroupId != INVALID_GROUP) &&
    ((ownErrPx > errorThreshold) || (hasBypass && isForceRefine(ptOff, groupBitsWordOff, childGroupId)));

  var isFallback = false;
  if (isReady) {
    if (wantsFiner) {
      if (isGroupReady(ptOff, groupBitsWordOff, childGroupId)) { return; }
      isFallback = true;
    }
  } else {
    if (wantsFiner) { return; }
  }

  let cullSphere = vec4<f32>(
    bitcast<f32>(allClustersRaw[coldBase + 0u]),
    bitcast<f32>(allClustersRaw[coldBase + 1u]),
    bitcast<f32>(allClustersRaw[coldBase + 2u]),
    bitcast<f32>(allClustersRaw[coldBase + 3u])
  );
  let wCullSphere = transformSphereMat(cullSphere, model, sc);
  if ((flags & 1u) != 0u && !sphereInFrustum(groupIdx, wCullSphere)) { return; }
  let normalConePacked = allClustersRaw[coldBase + 9u];
  if ((flags & 2u) != 0u && isBackfaceCulledLocal(cullSphere, normalConePacked, globalInstIdx, model[3].xyz, cullCamPos, isUniformScale, lCam)) { return; }

  if (inP1 && ((instInfo.w > 0.5) || !isOccludedByHiZEx(groupIdx, wCullSphere, false))) {
    return;
  }
  let recordStats = isReady && ((flags & 128u) != 0u);
  if (isOccludedByHiZEx(groupIdx, wCullSphere, true)) {
    if (recordStats) { atomicAdd(&allCtrl.groups[groupIdx].occludedCulled, 1u); }
    return;
  }

  if (!isReady) {
    let prio = u32(clamp(parentErrPx * 1024.0, 1.0, 268435455.0)) | 0x80000000u;
    let prev = atomicMax(&allFeedback[reqOff + ownGroupId], prio);
    if (prev == 0u) {
      atomicAdd(&allCtrl.groups[groupIdx].requestedGroups, 1u);
    }
    return;
  }

  let curF = allUniforms[groupIdx].u.params0.x;
  if (atomicLoad(&allFeedback[useOff + pageId]) != curF) {
    atomicStore(&allFeedback[useOff + pageId], curF);
  }
  if (isFallback && childGroupId != INVALID_GROUP) {
    let prio = u32(clamp(ownErrPx * 1024.0, 1.0, 268435455.0));
    let prev = atomicMax(&allFeedback[reqOff + childGroupId], prio);
    if (prev == 0u) {
      atomicAdd(&allCtrl.groups[groupIdx].requestedGroups, 1u);
    }
  }

  let clusterDataOff = allClustersRaw[coldBase + 12u];
  let vertCountTriCnt = allClustersRaw[coldBase + 13u];
  let vertCnt = vertCountTriCnt & 0xFFFFu;
  let triCnt = (vertCountTriCnt >> 16u) & 0x7FFFu;
  let maxVis = allUniforms[groupIdx].u.params0.w;
  let gi = atomicAdd(&allCtrl.global.totalVisClusters, 1u);
  if (gi < maxVis) {
    let pageStrideWords = bitcast<u32>(allUniforms[groupIdx].u.aabbMinAndPageStride.w);
    let clusterBaseWord = slot * pageStrideWords + clusterDataOff;
    let hasUvs = (params1.w & 1u) != 0u;
    let h0 = cPagePool[clusterBaseWord + 0u];
    let h1 = cPagePool[clusterBaseWord + 1u];
    let h2 = cPagePool[clusterBaseWord + 2u];
    var uvMin = 0u;
    var bu = 0u;
    var bv = 0u;
    if (hasUvs) {
      uvMin = cPagePool[clusterBaseWord + 3u];
      let h4 = cPagePool[clusterBaseWord + 4u];
      bu = h4 & 31u;
      bv = (h4 >> 5u) & 31u;
    }
    let bx = (h1 >> 16u) & 31u;
    let by = (h1 >> 21u) & 31u;
    let bz = (h1 >> 26u) & 31u;
    let vertBits = bx + by + bz + select(22u, 16u, hasUvs) + bu + bv;
    let h2Packed = (h2 & 0xFFFF00FFu) | ((vertBits & 0xFFu) << 8u);
    let dataBaseWord = clusterBaseWord + select(3u, 5u, hasUvs);
    let groupIdPlus1 = (groupIdx + 1u) & 63u;
    visibleList[gi] = VisibleInstCluster(
      cid,
      (((groupIdPlus1 >> 5u) & 1u) << 28u) | ((bu & 31u) << 23u) | ((vertCnt & 511u) << 14u) | (globalInstIdx & 0x3FFFu),
      ((bv & 31u) << 25u) | ((groupIdPlus1 & 31u) << 20u) | ((triCnt & 0xFFu) << 12u) | (instIdx & 0xFFFu),
      dataBaseWord,
      h0,
      h1,
      h2Packed,
      uvMin
    );
    if (recordStats) {
      atomicAdd(&allCtrl.groups[groupIdx].visibleClusters, 1u);
      atomicAdd(&allCtrl.groups[groupIdx].visibleTriangles, triCnt);
      if (isFallback) {
        atomicAdd(&allCtrl.groups[groupIdx].fallbackClusters, 1u);
      }
    }
  }
}

// Unified Single-Dispatch Shadow Map Culling across ALL compact asset groups (0 inter-group barriers!)
// Writes directly into a single global sceneShadowVisibleBuf using the 4 tight indirect-draw buckets
// in allCtrl.groups[0] so the entire directional shadow pass renders in 4 drawIndirect calls total!
@compute @workgroup_size(64)
fn cull_shadow_all(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let workWord = cullWork[wid.x >> 2u][wid.x & 3u];
  let groupIdx = workWord >> 26u;
  let visSlot = (workWord >> 19u) & 127u;
  let localWgX = workWord & 0x7FFFFu;
  let cid = localWgX * 64u + lid.x;

  let params1 = allUniforms[groupIdx].u.params1;
  let totalClusters = params1.z;
  if (cid >= totalClusters) { return; }

  let instIdx = getVisInstIdx(groupIdx, visSlot);
  let globalInstIdx = allUniforms[groupIdx].u.visInstMeta.w + instIdx;
  let flags = allUniforms[groupIdx].u.params0.z;
  let offsets = allUniforms[groupIdx].offsets;
  let cmOff = offsets.x;
  let ptOff = offsets.y;
  let groupBitsWordOff = params1.y;

  let sc = allInstances[globalInstIdx].instInfo.x;
  let errorThreshold = allUniforms[groupIdx].u.cullCamPosAndThresh.w;
  let projScale = allUniforms[groupIdx].u.camPosAndProjScale.w;

  let hotBase = cmOff + cid * 6u;
  let parentErrRaw = bitcast<f32>(allClustersRaw[hotBase + 4u]);
  let lodAndGroup = allClustersRaw[hotBase + 5u];
  let ownLod = lodAndGroup & 0xFFu;
  let ownGroupId = (lodAndGroup >> 8u) & 0xFFFFFFu;
  let shadowStopLod = (params1.w >> 16u) & 31u;
  let rawMaxWgX = getVisInstMaxWgX(groupIdx, visSlot);
  let hasBypass = ((flags & 256u) != 0u) && ((rawMaxWgX & 0x8000u) != 0u);

  // Exact orthographic directional shadow projection: screen error = worldErr * maxScale * orthoScale (0 sphere loads!)
  var parentErrPx: f32;
  if (parentErrRaw > 1e20) {
    parentErrPx = 1e20;
  } else if (parentErrRaw < 0.0) {
    parentErrPx = 0.0;
  } else {
    parentErrPx = parentErrRaw * sc * projScale;
  }
  if (parentErrPx <= errorThreshold) {
    if (!hasBypass || !isForceRefine(ptOff, groupBitsWordOff, ownGroupId)) { return; }
  }

  let coldBase = cmOff + totalClusters * 6u + cid * 14u;
  let pageId = allClustersRaw[coldBase + 10u] & 0xFFFFu;
  let slot = allPageTable[ptOff + pageId];
  let ownGrpReady = isGroupReady(ptOff, groupBitsWordOff, ownGroupId);
  if (slot == PAGE_NOT_RESIDENT || !ownGrpReady) { return; }

  let childGroupId = allClustersRaw[coldBase + 11u];
  let ownErrRaw = bitcast<f32>(allClustersRaw[coldBase + 8u]);
  var ownErrPx: f32;
  if (ownErrRaw < 0.0) {
    ownErrPx = 0.0;
  } else if (ownErrRaw > 1e20) {
    ownErrPx = 1e20;
  } else {
    ownErrPx = ownErrRaw * sc * projScale;
  }
  let wantsFiner =
    (childGroupId != INVALID_GROUP) &&
    (shadowStopLod == 0u || ownLod > shadowStopLod) &&
    ((ownErrPx > errorThreshold) || (hasBypass && isForceRefine(ptOff, groupBitsWordOff, childGroupId)));
  if (wantsFiner && isGroupReady(ptOff, groupBitsWordOff, childGroupId)) { return; }

  // Defer 64B model matrix load until after ~98% of clusters exit via LOD/residency checks!
  let model = allInstances[globalInstIdx].model;
  let cullSphere = vec4<f32>(
    bitcast<f32>(allClustersRaw[coldBase + 0u]),
    bitcast<f32>(allClustersRaw[coldBase + 1u]),
    bitcast<f32>(allClustersRaw[coldBase + 2u]),
    bitcast<f32>(allClustersRaw[coldBase + 3u])
  );
  let wCullSphere = transformSphereMat(cullSphere, model, sc);
  if ((flags & 1u) != 0u && !sphereInFrustum(groupIdx, wCullSphere)) { return; }

  let clusterDataOff = allClustersRaw[coldBase + 12u];
  let vertCountTriCnt = allClustersRaw[coldBase + 13u];
  let vertCnt = vertCountTriCnt & 0xFFFFu;
  let triCnt = (vertCountTriCnt >> 16u) & 0x7FFFu;
  let maxVis = allUniforms[groupIdx].u.params0.w;

  let b0Cap = maxVis >> 4u;
  let b1Base = b0Cap;
  let b1Cap = (maxVis * 3u) >> 4u;
  let b2Base = maxVis >> 2u;
  let b2Cap = (maxVis * 5u) >> 4u;
  let b3Base = b2Base + b2Cap;
  let b3Cap = maxVis - b3Base;

  var visIdx = maxVis;
  if (triCnt <= 48u) {
    let li = atomicAdd(&allCtrl.groups[0].b0InstanceCount, 1u);
    if (li < b0Cap) { visIdx = li; }
  } else if (triCnt <= 84u) {
    let li = atomicAdd(&allCtrl.groups[0].b1InstanceCount, 1u);
    if (li < b1Cap) { visIdx = b1Base + li; }
  } else if (triCnt <= 112u) {
    let li = atomicAdd(&allCtrl.groups[0].b2InstanceCount, 1u);
    if (li < b2Cap) { visIdx = b2Base + li; }
  } else {
    let li = atomicAdd(&allCtrl.groups[0].b3InstanceCount, 1u);
    if (li < b3Cap) { visIdx = b3Base + li; }
  }

  if (visIdx < maxVis) {
    let pageStrideWords = bitcast<u32>(allUniforms[groupIdx].u.aabbMinAndPageStride.w);
    let clusterBaseWord = slot * pageStrideWords + clusterDataOff;
    let hasUvs = (params1.w & 1u) != 0u;
    let h0 = cPagePool[clusterBaseWord + 0u];
    let h1 = cPagePool[clusterBaseWord + 1u];
    let h2 = cPagePool[clusterBaseWord + 2u];
    var bu = 0u;
    var bv = 0u;
    if (hasUvs) {
      let h4 = cPagePool[clusterBaseWord + 4u];
      bu = h4 & 31u;
      bv = (h4 >> 5u) & 31u;
    }
    let bx = (h1 >> 16u) & 31u;
    let by = (h1 >> 21u) & 31u;
    let bz = (h1 >> 26u) & 31u;
    let vertBits = bx + by + bz + select(22u, 16u, hasUvs) + bu + bv;
    let h2Packed = (h2 & 0xFFFF00FFu) | ((vertBits & 0xFFu) << 8u);
    let dataBaseWord = clusterBaseWord + select(3u, 5u, hasUvs);
    visibleList[visIdx] = VisibleInstCluster(
      cid,
      ((bu & 31u) << 23u) | ((vertCnt & 511u) << 14u) | (globalInstIdx & 0x3FFFu),
      ((bv & 31u) << 25u) | ((triCnt & 0xFFu) << 12u) | (instIdx & 0xFFFu),
      dataBaseWord,
      h0,
      h1,
      h2Packed,
      0u
    );
  }
}
