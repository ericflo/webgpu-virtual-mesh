// Generic Multi-Asset GPU-Driven Virtualized Geometry Pipeline (WebGPU 1.0 Core)
// Features:
//   - Full 3D mat4x4 instance transforms + inverse-transpose normal matrices (100M+ effective tris)
//   - 128-bit constant-cache instance frustum pre-cull + exact local-space spherical normal-cone backface cull
//   - Perspective-invariant 3x3 Hi-Z occlusion culling + 3-bucket drawIndirect (<=64, 65..96, 97..128 tris, firstInstance=0)
//   - Single-pass Hardware Visibility Buffer (r32uint ID + depth32float) with 3-load bit-packed vertex pulling
//   - 8x8 screen-tile deferred VisBuffer resolve with analytical homogeneous barycentrics, cotangent TBN,
//     explicit-grad triplanar dominant-axis pruning, rotated 5-tap PCF shadows, GTAO, and all 6 X-Ray debug modes
//   - Compile-time pluggable material/lighting/sky/floor hooks (`default_scene_hooks.wgsl` or scene-provided hooks)

const PAGE_NOT_RESIDENT: u32 = 0xFFFFFFFFu;
const INVALID_GROUP: u32 = 0xFFFFFFFFu;
const MAX_CLUSTER_VERTS_DRAW: u32 = 384u;

struct SceneInstUniforms {
  viewProj: mat4x4<f32>,
  frustumPlanes: array<vec4<f32>, 6>,
  camPosAndProjScale: vec4<f32>,         // xyz = render camPos, w = projScale
  cullCamPosAndThresh: vec4<f32>,        // xyz = cull/LOD camPos, w = errorThresholdPx
  aabbMinAndPageStride: vec4<f32>,       // xyz = local aabbMin, w = bitcast<f32>(pageStrideWords)
  aabbExtentAndTotalClusters: vec4<f32>, // xyz = local aabbExtent, w = bitcast<f32>(totalClusters)
  params0: vec4<u32>,                    // x = frameIndex, y = visMode, z = flags, w = maxVisible
  params1: vec4<u32>,                    // x = instanceCount, y = groupBitsWordOffset, z = totalClusters, w = hasUvs | (pos15<<1) | (matClass<<8) | (shadowStopLod<<16)
  matTintAndScale: vec4<f32>,            // xyz = albedoTint, w = triplanarScale
  matExtra: vec4<f32>,                   // x = roughnessScale, y = isShadowCull (1 or 0), z = nearPlane, w = bitcast<f32>(groupIndex)
  prevView: mat4x4<f32>,                 // previous-frame view matrix for GPU Hi-Z occlusion culling
  prevProj: mat4x4<f32>,                 // previous-frame proj matrix for GPU Hi-Z occlusion culling
  hizInfo: vec4<u32>,                    // x = hizW0, y = hizH0, z = maxMip, w = useHiZ (1 or 0)
  visInstMeta: vec4<u32>,                // x = visInstCount, y = useCompactList (1 or 0), z = fullWgX, w = globalInstOffset
  visInstPack: array<vec4<u32>, 16>,     // 128 compact visible instance IDs packed 2x u16 per u32 (supports up to 4096 instances/asset)
  visInstMaxWgX: array<vec4<u32>, 16>,   // 128 exact conservative per-instance LOD cutoff wgX packed 2x u16 per u32
  curView: mat4x4<f32>,                  // current-frame view matrix for Phase-2 / warmup Hi-Z occlusion culling
  curProj: mat4x4<f32>,                  // current-frame proj matrix for Phase-2 / warmup Hi-Z occlusion culling
};

struct SceneLightUniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  shadowViewProj: mat4x4<f32>,
  camPosAndTime: vec4<f32>,    // xyz = camPos, w = timeSec
  sunDirAndShadow: vec4<f32>,  // xyz = sunDir, w = invShadowSize
  viewportAndVis: vec4<f32>,   // x = width, y = height, z = visMode, w = hdrOutput
  sceneParams: vec4<f32>,      // x = proceduralFloor (1 or 0), y = floorY, z = user0, w = user1
  extraParams0: vec4<f32>,     // dynamic application shader params 0..3
  extraParams1: vec4<f32>,     // dynamic application shader params 4..7
  extraParams2: vec4<f32>,     // x = floorExtent, yzw = dynamic application shader params 8..10
};

struct ClusterMeta {
  cullSphere: vec4<f32>,
  ownSphere: vec4<f32>,
  parentSphere: vec4<f32>,
  ownError: f32,
  parentError: f32,
  normalConePacked: u32,
  pageAndChildPage: u32,
  childGroupId: u32,
  clusterDataOff: u32,
  vertCountTriCnt: u32,
  lodAndGroup: u32,
};

struct MeshInstance {
  model: mat4x4<f32>,
  normalMat: mat4x4<f32>,
  instInfo: vec4<f32>,    // x = maxScale, y = tintVar, z = pad, w = pad
  worldSphere: vec4<f32>, // xyz = world bounding center, w = conservative world radius
};

struct VisibleInstCluster {
  clusterId: u32,
  globalInstAndVert: u32, // (groupIdPlus1_hi & 1u) << 28 | (bu & 31u) << 23 | (vertCount & 511u) << 14 | (globalInstIdx & 0x3FFFu)
  instAndTri: u32,        // (bv & 31u) << 25 | (groupIdPlus1 & 31u) << 20 | (triCnt & 0xFFu) << 12 | (instIdx & 0xFFFu)
  dataBaseWord: u32,      // clusterBaseWord + select(3u, 5u, hasUvs)
  h0: u32,                // minX | (minY << 16u)
  h1: u32,                // minZ | (bx << 16u) | (by << 21u) | (bz << 26u)
  h2Packed: u32,          // idxBits(4) | triDeltaBits(4) | vertBits(8) | triBitOff(16)
  uvMin: u32,             // h3: minU | (minV << 16u) when hasUvs (eliminates 2 per-pixel rPagePool loads in fs_vis_tile!)
};

struct GlobalVisControl {
  // 0..15: dispatchWorkgroupsIndirect args for tri_cull_scene
  triCullWgX: u32,
  triCullWgY: u32,
  triCullWgZ: u32,
  clampedVisClusters: u32,
  // 16..31: drawIndirect args for single-draw visPass
  visVertexCount: atomic<u32>,
  visInstanceCount: u32,
  visFirstVertex: u32,
  visFirstInstance: u32,
  // 32..47: global atomic counters
  totalVisClusters: atomic<u32>,
  totalSurvTris: atomic<u32>,
  p1VisCount: u32,
  visStartIdx: u32,
  // 48..63: pad to 64 bytes
  pad2: u32,
  pad3: u32,
  pad4: u32,
  pad5: u32,
};

struct SceneControlBlock {
  // Bucket 0: <= 48 tris (144 verts) -> [0 .. b0Cap) (used by shadow pass)
  b0VertexCount: u32,
  b0InstanceCount: atomic<u32>,
  b0FirstVertex: u32,
  b0FirstInstance: u32,
  // Bucket 1: 49..84 tris (252 verts) -> [b1Base .. b2Base)
  b1VertexCount: u32,
  b1InstanceCount: atomic<u32>,
  b1FirstVertex: u32,
  b1FirstInstance: u32,
  // Bucket 2: 85..112 tris (336 verts) -> [b2Base .. b3Base)
  b2VertexCount: u32,
  b2InstanceCount: atomic<u32>,
  b2FirstVertex: u32,
  b2FirstInstance: u32,
  // Bucket 3: 113..128 tris (384 verts) -> [b3Base .. maxVisible)
  b3VertexCount: u32,
  b3InstanceCount: atomic<u32>,
  b3FirstVertex: u32,
  b3FirstInstance: u32,

  // GpuFrameStats at byte offset 64 (8 x u32 = 32 bytes)
  visibleClusters: atomic<u32>,
  visibleTriangles: atomic<u32>,
  frustumCulled: atomic<u32>,
  backfaceCulled: atomic<u32>,
  fallbackClusters: atomic<u32>,
  requestedGroups: atomic<u32>,
  occludedCulled: atomic<u32>,
  pad1: atomic<u32>,

  // 128-bit GPU instance Hi-Z visibility mask at byte offset 96 (4 x u32 = 16 bytes)
  instHizMask: array<u32, 4>,
  // 128-bit GPU Phase-2 rescued instance mask at byte offset 112 (4 x u32 = 16 bytes -> exact 128B stride!)
  instP2Mask: array<u32, 4>,
};

struct SceneAllControl {
  global: GlobalVisControl,
  groups: array<SceneControlBlock>,
};

struct SceneSurface {
  albedo: vec3<f32>,
  normal: vec3<f32>,
  roughness: f32,
  matAo: f32,
};

// =========================================================================
// COMPUTE STAGE: Main Camera & Directional Shadow Virtualized Culling
// =========================================================================
@group(0) @binding(0) var<uniform> u: SceneInstUniforms;
// Hot/Cold split ClusterMeta in ONE storage buffer (zero extra bindings):
//   Hot  [0 .. totalClusters * 6):  24B/cluster (parentSphere.xyzw + parentError + lodAndGroup)
//   Cold [totalClusters * 6 ..):    56B/cluster (cullSphere, ownSphere, ownError, cone, page, child, dataOff, counts)
@group(0) @binding(1) var<storage, read> clustersRaw: array<u32>;
@group(0) @binding(2) var<storage, read> pageTable: array<u32>;
@group(0) @binding(3) var<storage, read> instances: array<MeshInstance>;
@group(0) @binding(4) var<storage, read_write> visibleList: array<VisibleInstCluster>;
@group(0) @binding(5) var<storage, read_write> allCtrl: SceneAllControl;
@group(0) @binding(6) var<storage, read_write> groupRequests: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> pageLastUsed: array<u32>;
@group(0) @binding(8) var<storage, read> cPagePool: array<u32>;
@group(0) @binding(10) var<storage, read_write> cInstMvpNorm: array<mat4x4<f32>>;

var<workgroup> smInstHizMask: array<atomic<u32>, 4>;

@group(1) @binding(0) var cHizTex: texture_2d<f32>;
@group(1) @binding(1) var cHizTexCur: texture_2d<f32>;

fn getGroupState(gid: u32) -> u32 {
  let base = u.params1.y;
  let w = pageTable[base + (gid >> 4u)];
  return (w >> ((gid & 15u) * 2u)) & 3u;
}

fn isGroupReady(gid: u32) -> bool {
  return (getGroupState(gid) & 1u) != 0u;
}

fn isForceRefine(gid: u32) -> bool {
  return (getGroupState(gid) & 2u) != 0u;
}

fn transformSphereMat(sp: vec4<f32>, model: mat4x4<f32>, maxScale: f32) -> vec4<f32> {
  let wp = (model * vec4<f32>(sp.xyz, 1.0)).xyz;
  return vec4<f32>(wp, sp.w * maxScale);
}

fn projectError(worldErr: f32, sphere: vec4<f32>, camPos: vec3<f32>, projScale: f32) -> f32 {
  if (worldErr < 0.0) { return 0.0; }
  if (worldErr > 1e20) { return 1e20; }
  let dist = max(length(sphere.xyz - camPos) - sphere.w, 0.08);
  return (worldErr * projScale) / dist;
}

fn sphereInFrustumScaled(sphere: vec4<f32>, radiusScale: f32) -> bool {
  let r = sphere.w * radiusScale;
  for (var i = 0u; i < 6u; i = i + 1u) {
    let p = u.frustumPlanes[i];
    if (dot(p.xyz, sphere.xyz) + p.w < -r) {
      return false;
    }
  }
  return true;
}

fn sphereInFrustum(sphere: vec4<f32>) -> bool {
  return sphereInFrustumScaled(sphere, 1.0);
}

fn unpackSnorm8(b: u32) -> f32 {
  let s = bitcast<i32>(b << 24u) >> 24u;
  return f32(s) / 127.0;
}

fn isBackfaceCulledLocal(localSphere: vec4<f32>, conePacked: u32, instIdx: u32, instPos: vec3<f32>, camPos: vec3<f32>) -> bool {
  let cutoff = unpackSnorm8((conePacked >> 24u) & 0xFFu);
  if (cutoff >= 0.99) { return false; }
  // Deferred 64B normalMat load: ONLY touched by <4% of threads that pass parentErr + frustum culling!
  let normalMat = instances[instIdx].normalMat;
  // Exact local-space backface test: (Mp - ME).((M^-1)^T n) == (p - M^-1 E).n, 100% exact under non-uniform scale!
  let camDelta = camPos - instPos;
  let localCam = vec3<f32>(
    dot(normalMat[0].xyz, camDelta),
    dot(normalMat[1].xyz, camDelta),
    dot(normalMat[2].xyz, camDelta)
  );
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

fn isOccludedByHiZEx(sphereIn: vec4<f32>, forceCurrent: bool) -> bool {
  let hizW0 = u.hizInfo.x;
  let hizH0 = u.hizInfo.y;
  let maxMip = u.hizInfo.z;
  if (hizW0 == 0u || hizH0 == 0u || (!forceCurrent && u.hizInfo.w == 0u)) {
    return false;
  }

  let isMotion = !forceCurrent && ((u.params0.z & 64u) != 0u);
  let rScale = select(1.03, 1.14, isMotion);
  let r = sphereIn.w * rScale;
  var vMat = u.prevView;
  var pMat = u.prevProj;
  if (forceCurrent) {
    vMat = u.curView;
    pMat = u.curProj;
  }
  let viewC = (vMat * vec4<f32>(sphereIn.xyz, 1.0)).xyz;
  let z = -viewC.z;
  let nearP = max(u.matExtra.z, 0.1);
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

  // When camera is moving, spheres extending past the previous viewport edge could rotate into view;
  // when stationary or testing against current-frame Hi-Z, clamping NDC to [-1, 1] is 100% mathematically conservative!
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
  // ceil(log2(R/3)) guarantees (x1-x0) <= 3 and (y1-y0) <= 3: 1 full mip sharper than 2x2/3x3 on 50% of sizes!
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
    // Full conservative [x0..x1] x [y0..y1] interior check (<= 4x4, early-outs on first failing texel!)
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

fn isOccludedByHiZ(sphereIn: vec4<f32>) -> bool {
  return isOccludedByHiZEx(sphereIn, false);
}

fn getVisibleInstIdx(slot: u32) -> u32 {
  if (u.visInstMeta.y == 0u) { return slot; }
  let vecIdx = slot >> 3u;
  let compIdx = (slot >> 1u) & 3u;
  let halfShift = (slot & 1u) * 16u;
  return (u.visInstPack[vecIdx][compIdx] >> halfShift) & 0xFFFFu;
}

fn getVisibleInstMaxWgX(slot: u32) -> u32 {
  if (u.visInstMeta.y == 0u) { return u.visInstMeta.z; }
  let vecIdx = slot >> 3u;
  let compIdx = (slot >> 1u) & 3u;
  let halfShift = (slot & 1u) * 16u;
  return (u.visInstMaxWgX[vecIdx][compIdx] >> halfShift) & 0xFFFFu;
}

@compute @workgroup_size(64)
fn reset_scene_indirect(@builtin(local_invocation_id) lid: vec3<u32>) {
  let groupIdx = bitcast<u32>(u.matExtra.w);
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

    // firstInstance MUST be 0 for universal WebGPU 1.0 Core compatibility;
    // shadow pass uses 4 tight buckets encoded in core firstVertex (0 / 512 / 1024 / 1536)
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

  let visCount = u.visInstMeta.x;
  let globalInstOffset = u.visInstMeta.w;
  let invPosMax = select(1.0 / 16383.0, 1.0 / 32767.0, (u.params1.w & 2u) != 0u);
  let aMin = u.aabbMinAndPageStride.xyz;
  let aExtQ = u.aabbExtentAndTotalClusters.xyz * invPosMax;
  let doInstHiZ = (u.matExtra.y <= 0.5) && ((u.params0.z & 16u) != 0u) && (u.hizInfo.w != 0u);
  let runPhase2 = (u.matExtra.y <= 0.5) && ((u.params0.z & 512u) != 0u);
  for (var s = lid.x; s < visCount; s = s + 64u) {
    let idx = getVisibleInstIdx(s);
    let isDynamic = instances[idx].instInfo.w > 0.5;
    let occlPrev = doInstHiZ && !isDynamic && isOccludedByHiZ(instances[idx].worldSphere);
    if (!occlPrev && s < 128u) {
      atomicOr(&smInstHizMask[s >> 5u], 1u << (s & 31u));
    }
    // Always populate cInstMvpNorm when not occluded OR when Phase-2 disocclusion rescue may revive this instance!
    if (!occlPrev || runPhase2) {
      let m = instances[idx].model;
      let mQuant = mat4x4<f32>(
        m[0] * aExtQ.x,
        m[1] * aExtQ.y,
        m[2] * aExtQ.z,
        m * vec4<f32>(aMin, 1.0)
      );
      cInstMvpNorm[globalInstOffset + idx] = u.viewProj * mQuant;
    }
  }

  workgroupBarrier();
  if (lid.x < 4u) {
    allCtrl.groups[groupIdx].instHizMask[lid.x] = atomicLoad(&smInstHizMask[lid.x]);
    allCtrl.groups[groupIdx].instP2Mask[lid.x] = 0u;
  }
}

@compute @workgroup_size(64)
fn reset_scene_phase2(@builtin(local_invocation_id) lid: vec3<u32>) {
  let groupIdx = bitcast<u32>(u.matExtra.w);
  if (lid.x < 4u) {
    atomicStore(&smInstHizMask[lid.x], 0u);
  }
  workgroupBarrier();

  let visCount = min(u.visInstMeta.x, 128u);
  for (var s = lid.x; s < visCount; s = s + 64u) {
    let wIdx = s >> 5u;
    let bit = 1u << (s & 31u);
    if ((allCtrl.groups[groupIdx].instHizMask[wIdx] & bit) != 0u) {
      continue;
    }
    let idx = getVisibleInstIdx(s);
    if (!isOccludedByHiZEx(instances[idx].worldSphere, true)) {
      atomicOr(&smInstHizMask[wIdx], bit);
    }
  }

  workgroupBarrier();
  if (lid.x < 4u) {
    allCtrl.groups[groupIdx].instP2Mask[lid.x] = atomicLoad(&smInstHizMask[lid.x]);
  }
}

@compute @workgroup_size(64)
fn cull_warmup_requests(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let totalClusters = u.params1.z;
  let visCount = u.visInstMeta.x;
  let cid = gid.x;
  let visSlot = gid.y;
  if (cid >= totalClusters || visSlot >= visCount) { return; }

  let rawMaxWgX = getVisibleInstMaxWgX(visSlot);
  let instMaxWgX = select(rawMaxWgX, rawMaxWgX & 0x7FFFu, u.visInstMeta.y != 0u);
  if (wid.x >= instMaxWgX) { return; }

  let instIdx = getVisibleInstIdx(visSlot);
  let flags = u.params0.z;
  let wInstSphere = instances[instIdx].worldSphere;
  if (u.visInstMeta.y == 0u && (flags & 1u) != 0u && !sphereInFrustum(wInstSphere)) { return; }
  if (isOccludedByHiZEx(wInstSphere, true)) { return; }

  let groupIdx = bitcast<u32>(u.matExtra.w);
  let model = instances[instIdx].model;
  let sc = instances[instIdx].instInfo.x;
  let cullCamPos = u.cullCamPosAndThresh.xyz;
  let errorThreshold = u.cullCamPosAndThresh.w;
  let projScale = u.camPosAndProjScale.w;

  let hotBase = cid * 6u;
  let parentErrRaw = bitcast<f32>(clustersRaw[hotBase + 4u]);
  let lodAndGroup = clustersRaw[hotBase + 5u];
  let ownGroupId = (lodAndGroup >> 8u) & 0xFFFFFFu;
  let hasBypass = ((flags & 256u) != 0u) && (u.visInstMeta.y == 0u || (rawMaxWgX & 0x8000u) != 0u);
  let isUniformScale = instances[instIdx].instInfo.z > 0.5;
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
      bitcast<f32>(clustersRaw[hotBase + 0u]),
      bitcast<f32>(clustersRaw[hotBase + 1u]),
      bitcast<f32>(clustersRaw[hotBase + 2u]),
      bitcast<f32>(clustersRaw[hotBase + 3u])
    );
    let dist = max(length(ps.xyz - lCam) - ps.w, 0.08 / sc);
    parentErrPx = (parentErrRaw * projScale) / dist;
  } else {
    let ps = vec4<f32>(
      bitcast<f32>(clustersRaw[hotBase + 0u]),
      bitcast<f32>(clustersRaw[hotBase + 1u]),
      bitcast<f32>(clustersRaw[hotBase + 2u]),
      bitcast<f32>(clustersRaw[hotBase + 3u])
    );
    let wPs = transformSphereMat(ps, model, sc);
    parentErrPx = projectError(parentErrRaw * sc, wPs, cullCamPos, projScale);
  }
  if (parentErrPx <= errorThreshold) {
    if (!hasBypass || !isForceRefine(ownGroupId)) { return; }
  }

  let coldBase = totalClusters * 6u + cid * 14u;
  let pageId = clustersRaw[coldBase + 10u] & 0xFFFFu;
  let slot = pageTable[pageId];
  let ownGrpReady = isGroupReady(ownGroupId);
  if (slot == PAGE_NOT_RESIDENT && ownGrpReady) { return; }
  let isReady = (slot != PAGE_NOT_RESIDENT) && ownGrpReady;

  let childGroupId = clustersRaw[coldBase + 11u];
  let ownErrRaw = bitcast<f32>(clustersRaw[coldBase + 8u]);
  var ownErrPx: f32;
  if (ownErrRaw < 0.0) {
    ownErrPx = 0.0;
  } else if (ownErrRaw > 1e20) {
    ownErrPx = 1e20;
  } else {
    let ownSphere = vec4<f32>(
      bitcast<f32>(clustersRaw[coldBase + 4u]),
      bitcast<f32>(clustersRaw[coldBase + 5u]),
      bitcast<f32>(clustersRaw[coldBase + 6u]),
      bitcast<f32>(clustersRaw[coldBase + 7u])
    );
    if (isUniformScale) {
      let dist = max(length(ownSphere.xyz - lCam) - ownSphere.w, 0.08 / sc);
      ownErrPx = (ownErrRaw * projScale) / dist;
    } else {
      let wOwn = transformSphereMat(ownSphere, model, sc);
      ownErrPx = projectError(ownErrRaw * sc, wOwn, cullCamPos, projScale);
    }
  }
  let wantsFiner = (childGroupId != INVALID_GROUP) && ((ownErrPx > errorThreshold) || (hasBypass && isForceRefine(childGroupId)));
  let needsReq = (!isReady && !wantsFiner) || (isReady && wantsFiner && !isGroupReady(childGroupId));
  let stampLru = ((flags & 32u) != 0u) && isReady && (!wantsFiner || !isGroupReady(childGroupId));
  if (!needsReq && !stampLru) { return; }

  let cullSphere = vec4<f32>(
    bitcast<f32>(clustersRaw[coldBase + 0u]),
    bitcast<f32>(clustersRaw[coldBase + 1u]),
    bitcast<f32>(clustersRaw[coldBase + 2u]),
    bitcast<f32>(clustersRaw[coldBase + 3u])
  );
  let wCullSphere = transformSphereMat(cullSphere, model, sc);
  if ((flags & 1u) != 0u && !sphereInFrustum(wCullSphere)) { return; }
  let normalConePacked = clustersRaw[coldBase + 9u];
  if ((flags & 2u) != 0u && isBackfaceCulledLocal(cullSphere, normalConePacked, instIdx, model[3].xyz, cullCamPos)) { return; }
  if (isOccludedByHiZEx(wCullSphere, true)) { return; }

  if (stampLru) {
    let curF = u.params0.x;
    if (pageLastUsed[pageId] != curF) {
      pageLastUsed[pageId] = curF;
    }
  }
  if (!needsReq) { return; }

  if (!isReady) {
    let prio = u32(clamp(parentErrPx * 1024.0, 1.0, 268435455.0)) | 0x80000000u;
    let prev = atomicMax(&groupRequests[ownGroupId], prio);
    if (prev == 0u) { atomicAdd(&allCtrl.groups[groupIdx].requestedGroups, 1u); }
  } else {
    let prio = u32(clamp(ownErrPx * 1024.0, 1.0, 268435455.0));
    let prev = atomicMax(&groupRequests[childGroupId], prio);
    if (prev == 0u) { atomicAdd(&allCtrl.groups[groupIdx].requestedGroups, 1u); }
  }
}

// Pure GPU-driven spatial lookahead streaming prefetch pass:
// Evaluates cluster LOD error from a caller-supplied lookahead world position (no frustum/Hi-Z clip)
// and atomically seeds lower-priority (bit 31 = 0, strictly capped below on-screen GPU demand)
// groupRequests directly into the existing coalesced feedback buffer.
@compute @workgroup_size(64)
fn cull_lookahead_requests(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let totalClusters = u.params1.z;
  let visCount = u.visInstMeta.x;
  let cid = gid.x;
  let visSlot = gid.y;
  if (cid >= totalClusters || visSlot >= visCount) { return; }

  let rawMaxWgX = getVisibleInstMaxWgX(visSlot);
  let instMaxWgX = select(rawMaxWgX, rawMaxWgX & 0x7FFFu, u.visInstMeta.y != 0u);
  if (wid.x >= instMaxWgX) { return; }

  let instIdx = getVisibleInstIdx(visSlot);
  let groupIdx = bitcast<u32>(u.matExtra.w);
  let model = instances[instIdx].model;
  let sc = instances[instIdx].instInfo.x;
  let lookPos = u.cullCamPosAndThresh.xyz;
  let effThresh = u.cullCamPosAndThresh.w;
  let projScale = u.camPosAndProjScale.w;

  let hotBase = cid * 6u;
  let parentErrRaw = bitcast<f32>(clustersRaw[hotBase + 4u]);
  let lodAndGroup = clustersRaw[hotBase + 5u];
  let ownGroupId = (lodAndGroup >> 8u) & 0xFFFFFFu;
  let isUniformScale = instances[instIdx].instInfo.z > 0.5;
  var lCam = vec3<f32>(0.0);
  if (isUniformScale) {
    let invSc2 = 1.0 / (sc * sc);
    let camD = lookPos - model[3].xyz;
    lCam = vec3<f32>(dot(model[0].xyz, camD), dot(model[1].xyz, camD), dot(model[2].xyz, camD)) * invSc2;
  }
  var parentErrPx: f32;
  if (parentErrRaw > 1e20) {
    parentErrPx = 1e20;
  } else if (parentErrRaw < 0.0) {
    parentErrPx = 0.0;
  } else if (isUniformScale) {
    let ps = vec4<f32>(
      bitcast<f32>(clustersRaw[hotBase + 0u]),
      bitcast<f32>(clustersRaw[hotBase + 1u]),
      bitcast<f32>(clustersRaw[hotBase + 2u]),
      bitcast<f32>(clustersRaw[hotBase + 3u])
    );
    let dist = max(length(ps.xyz - lCam) - ps.w, 0.08 / sc);
    parentErrPx = (parentErrRaw * projScale) / dist;
  } else {
    let ps = vec4<f32>(
      bitcast<f32>(clustersRaw[hotBase + 0u]),
      bitcast<f32>(clustersRaw[hotBase + 1u]),
      bitcast<f32>(clustersRaw[hotBase + 2u]),
      bitcast<f32>(clustersRaw[hotBase + 3u])
    );
    let wPs = transformSphereMat(ps, model, sc);
    parentErrPx = projectError(parentErrRaw * sc, wPs, lookPos, projScale);
  }
  if (parentErrPx <= effThresh) { return; }

  let coldBase = totalClusters * 6u + cid * 14u;
  let pageId = clustersRaw[coldBase + 10u] & 0xFFFFu;
  let slot = pageTable[pageId];
  let ownGrpReady = isGroupReady(ownGroupId);
  if (slot == PAGE_NOT_RESIDENT && ownGrpReady) { return; }
  let isReady = (slot != PAGE_NOT_RESIDENT) && ownGrpReady;

  let childGroupId = clustersRaw[coldBase + 11u];
  let ownErrRaw = bitcast<f32>(clustersRaw[coldBase + 8u]);
  var ownErrPx: f32;
  if (ownErrRaw < 0.0) {
    ownErrPx = 0.0;
  } else if (ownErrRaw > 1e20) {
    ownErrPx = 1e20;
  } else {
    let ownSphere = vec4<f32>(
      bitcast<f32>(clustersRaw[coldBase + 4u]),
      bitcast<f32>(clustersRaw[coldBase + 5u]),
      bitcast<f32>(clustersRaw[coldBase + 6u]),
      bitcast<f32>(clustersRaw[coldBase + 7u])
    );
    if (isUniformScale) {
      let dist = max(length(ownSphere.xyz - lCam) - ownSphere.w, 0.08 / sc);
      ownErrPx = (ownErrRaw * projScale) / dist;
    } else {
      let wOwn = transformSphereMat(ownSphere, model, sc);
      ownErrPx = projectError(ownErrRaw * sc, wOwn, lookPos, projScale);
    }
  }

  let wantsFiner = (childGroupId != INVALID_GROUP) && (ownErrPx > effThresh);
  let prioScale = u.matExtra.x;
  let maxPrio = u.matExtra.z;
  let flags = u.params0.z;

  if (!wantsFiner) {
    if (!isReady) {
      // Bit 31 intentionally 0: lower-priority, ghost-bypass-friendly lookahead prefetch!
      let prio = u32(clamp(parentErrPx * 1024.0 * prioScale, 1.0, maxPrio));
      let prev = atomicMax(&groupRequests[ownGroupId], prio);
      if (prev == 0u) { atomicAdd(&allCtrl.groups[groupIdx].requestedGroups, 1u); }
    } else if ((flags & 32u) != 0u) {
      let curF = u.params0.x;
      if (pageLastUsed[pageId] != curF) {
        pageLastUsed[pageId] = curF;
      }
    }
  } else if (isReady && !isGroupReady(childGroupId)) {
    let prio = u32(clamp(ownErrPx * 1024.0 * prioScale, 1.0, maxPrio));
    let prev = atomicMax(&groupRequests[childGroupId], prio);
    if (prev == 0u) { atomicAdd(&allCtrl.groups[groupIdx].requestedGroups, 1u); }
  }
}

@compute @workgroup_size(64)
fn cull_scene(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let totalClusters = u.params1.z;
  let visCount = u.visInstMeta.x;
  let cid = gid.x;
  let visSlot = gid.y;
  if (cid >= totalClusters || visSlot >= visCount) { return; }

  let groupIdx = bitcast<u32>(u.matExtra.w);
  // Cycle-1 wave-uniform instance Hi-Z + LOD-prefix early-outs BEFORE touching instances[] or clusters[]!
  if (visSlot < 128u) {
    let hizWord = allCtrl.groups[groupIdx].instHizMask[visSlot >> 5u];
    if (((hizWord >> (visSlot & 31u)) & 1u) == 0u) { return; }
  }
  let rawMaxWgX = getVisibleInstMaxWgX(visSlot);
  let instMaxWgX = select(rawMaxWgX, rawMaxWgX & 0x7FFFu, u.visInstMeta.y != 0u);
  if (wid.x >= instMaxWgX) { return; }

  let instIdx = getVisibleInstIdx(visSlot);
  let flags = u.params0.z;
  let isShadow = u.matExtra.y > 0.5;
  if (u.visInstMeta.y == 0u && (flags & 1u) != 0u && !sphereInFrustum(instances[instIdx].worldSphere)) { return; }

  // Load ONLY model + maxScale upfront (defer 64B normalMat until after 92%-kill LOD & frustum culls!)
  let model = instances[instIdx].model;
  let sc = instances[instIdx].instInfo.x;
  let cullCamPos = u.cullCamPosAndThresh.xyz;
  let errorThreshold = u.cullCamPosAndThresh.w;
  let projScale = u.camPosAndProjScale.w;

  // Hot 24B ClusterMeta read (parentSphere + parentError + lodAndGroup) + wave-uniform localCam!
  let hotBase = cid * 6u;
  let parentErrRaw = bitcast<f32>(clustersRaw[hotBase + 4u]);
  let lodAndGroup = clustersRaw[hotBase + 5u];
  let ownGroupId = (lodAndGroup >> 8u) & 0xFFFFFFu;
  let ownLod = lodAndGroup & 0xFFu;
  let shadowStopLod = (u.params1.w >> 16u) & 31u;
  if (shadowStopLod > 0u && ownLod < shadowStopLod) { return; }
  let hasBypass = ((flags & 256u) != 0u) && (u.visInstMeta.y == 0u || (rawMaxWgX & 0x8000u) != 0u);
  let isUniformScale = !isShadow && (instances[instIdx].instInfo.z > 0.5);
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
  } else if (isShadow) {
    // Exact orthographic directional shadow projection: screen error = worldErr * maxScale * orthoScale (0 sphere loads!)
    parentErrPx = parentErrRaw * sc * projScale;
  } else if (isUniformScale) {
    let psX = bitcast<f32>(clustersRaw[hotBase + 0u]);
    let psY = bitcast<f32>(clustersRaw[hotBase + 1u]);
    let psZ = bitcast<f32>(clustersRaw[hotBase + 2u]);
    let psW = bitcast<f32>(clustersRaw[hotBase + 3u]);
    // Exact similarity transform (uniform scale, including reflections): ||M*p - E|| == sc * ||p - M^-1*E|| -> 0 mat4x4 muls!
    let dist = max(length(vec3<f32>(psX, psY, psZ) - lCam) - psW, 0.08 / sc);
    parentErrPx = (parentErrRaw * projScale) / dist;
  } else {
    let parentSphere = vec4<f32>(
      bitcast<f32>(clustersRaw[hotBase + 0u]),
      bitcast<f32>(clustersRaw[hotBase + 1u]),
      bitcast<f32>(clustersRaw[hotBase + 2u]),
      bitcast<f32>(clustersRaw[hotBase + 3u])
    );
    let wParentSphere = transformSphereMat(parentSphere, model, sc);
    parentErrPx = projectError(parentErrRaw * sc, wParentSphere, cullCamPos, projScale);
  }
  if (parentErrPx <= errorThreshold) {
    if (!hasBypass || !isForceRefine(ownGroupId)) { return; }
  }

  // Defer Cold 56B loads: check page residency & ghost-bypass FIRST (only 1 word load!),
  // then own-error cut using wave-uniform lCam BEFORE loading cullSphere/cone/offsets!
  let coldBase = totalClusters * 6u + cid * 14u;
  let pageId = clustersRaw[coldBase + 10u] & 0xFFFFu;
  let slot = pageTable[pageId];
  let ownGrpReady = isGroupReady(ownGroupId);
  if (slot == PAGE_NOT_RESIDENT && ownGrpReady) {
    // Ghost-bypassed ancestor group: all children are ready & forceRefine=1 -> delegates with 0 bytes in VRAM!
    return;
  }
  let isReady = (slot != PAGE_NOT_RESIDENT) && ownGrpReady;
  let waitingHizWarmup = (flags & 32u) != 0u;
  // Wait 1 frame for prev-frame Hi-Z pyramid so Frame 2 sees the complete Hi-Z-culled target cut
  // (avoids f=1 requesting 300+ intermediate ancestor pages that ghost-bypass skips 10ms later on f=2!)
  if (!isReady && (isShadow || waitingHizWarmup)) { return; }

  let childGroupId = clustersRaw[coldBase + 11u];
  let ownErrRaw = bitcast<f32>(clustersRaw[coldBase + 8u]);
  var ownErrPx: f32;
  if (ownErrRaw < 0.0) {
    ownErrPx = 0.0;
  } else if (ownErrRaw > 1e20) {
    ownErrPx = 1e20;
  } else if (isShadow) {
    ownErrPx = ownErrRaw * sc * projScale;
  } else {
    let ownSphere = vec4<f32>(
      bitcast<f32>(clustersRaw[coldBase + 4u]),
      bitcast<f32>(clustersRaw[coldBase + 5u]),
      bitcast<f32>(clustersRaw[coldBase + 6u]),
      bitcast<f32>(clustersRaw[coldBase + 7u])
    );
    if (isUniformScale) {
      let dist = max(length(ownSphere.xyz - lCam) - ownSphere.w, 0.08 / sc);
      ownErrPx = (ownErrRaw * projScale) / dist;
    } else {
      let wOwnSphere = transformSphereMat(ownSphere, model, sc);
      ownErrPx = projectError(ownErrRaw * sc, wOwnSphere, cullCamPos, projScale);
    }
  }
  let wantsFiner =
    (childGroupId != INVALID_GROUP) &&
    (shadowStopLod == 0u || ownLod > shadowStopLod) &&
    ((ownErrPx > errorThreshold) || (hasBypass && isForceRefine(childGroupId)));

  var isFallback = false;
  if (isReady) {
    if (wantsFiner) {
      if (isGroupReady(childGroupId)) { return; }
      isFallback = true;
    }
  } else {
    if (wantsFiner) { return; }
  }

  let cullSphere = vec4<f32>(
    bitcast<f32>(clustersRaw[coldBase + 0u]),
    bitcast<f32>(clustersRaw[coldBase + 1u]),
    bitcast<f32>(clustersRaw[coldBase + 2u]),
    bitcast<f32>(clustersRaw[coldBase + 3u])
  );
  let recordStats = isReady && !isShadow && ((flags & 128u) != 0u);
  let wCullSphere = transformSphereMat(cullSphere, model, sc);
  if ((flags & 1u) != 0u && !sphereInFrustum(wCullSphere)) {
    if (recordStats) { atomicAdd(&allCtrl.groups[groupIdx].frustumCulled, 1u); }
    return;
  }
  let normalConePacked = clustersRaw[coldBase + 9u];
  if (!isShadow && (flags & 2u) != 0u && isBackfaceCulledLocal(cullSphere, normalConePacked, instIdx, model[3].xyz, cullCamPos)) {
    if (recordStats) { atomicAdd(&allCtrl.groups[groupIdx].backfaceCulled, 1u); }
    return;
  }
  if (!isShadow && (flags & 16u) != 0u && (instances[instIdx].instInfo.w <= 0.5) && isOccludedByHiZ(wCullSphere)) {
    if (recordStats && (flags & 512u) == 0u) { atomicAdd(&allCtrl.groups[groupIdx].occludedCulled, 1u); }
    return;
  }

  if (!isReady) {
    // Bit 31 (0x80000000) marks direct target-cut draw demand so ghost-bypass never skips a drawn group!
    let prio = u32(clamp(parentErrPx * 1024.0, 1.0, 268435455.0)) | 0x80000000u;
    let prev = atomicMax(&groupRequests[ownGroupId], prio);
    if (prev == 0u) {
      atomicAdd(&allCtrl.groups[groupIdx].requestedGroups, 1u);
    }
    return;
  }

  if (!isShadow) {
    let curF = u.params0.x;
    let deferLruToWarmup = waitingHizWarmup && ((flags & 128u) != 0u);
    if (!deferLruToWarmup && pageLastUsed[pageId] != curF) {
      pageLastUsed[pageId] = curF;
    }
    if (isFallback && childGroupId != INVALID_GROUP && !waitingHizWarmup) {
      let prio = u32(clamp(ownErrPx * 1024.0, 1.0, 268435455.0));
      let prev = atomicMax(&groupRequests[childGroupId], prio);
      if (prev == 0u) {
        atomicAdd(&allCtrl.groups[groupIdx].requestedGroups, 1u);
      }
    }
  }

  let clusterDataOff = clustersRaw[coldBase + 12u];
  let vertCountTriCnt = clustersRaw[coldBase + 13u];
  let vertCnt = vertCountTriCnt & 0xFFFFu;
  let triCnt = (vertCountTriCnt >> 16u) & 0x7FFFu;
  let maxVis = u.params0.w;
  var visIdx = maxVis;

  if (!isShadow) {
    // Unified flat visible cluster list across all assets -> feeds 1-dispatch GPU tri_cull_scene!
    let gi = atomicAdd(&allCtrl.global.totalVisClusters, 1u);
    if (gi < maxVis) { visIdx = gi; }
  } else {
    // Shadow pass keeps compact 4-bucket drawIndirect directly per asset
    let b0Cap = maxVis >> 4u;
    let b1Base = b0Cap;
    let b1Cap = (maxVis * 3u) >> 4u;
    let b2Base = maxVis >> 2u;
    let b2Cap = (maxVis * 5u) >> 4u;
    let b3Base = b2Base + b2Cap;
    let b3Cap = maxVis - b3Base;

    if (triCnt <= 48u) {
      let li = atomicAdd(&allCtrl.groups[groupIdx].b0InstanceCount, 1u);
      if (li < b0Cap) { visIdx = li; }
    } else if (triCnt <= 84u) {
      let li = atomicAdd(&allCtrl.groups[groupIdx].b1InstanceCount, 1u);
      if (li < b1Cap) { visIdx = b1Base + li; }
    } else if (triCnt <= 112u) {
      let li = atomicAdd(&allCtrl.groups[groupIdx].b2InstanceCount, 1u);
      if (li < b2Cap) { visIdx = b2Base + li; }
    } else {
      let li = atomicAdd(&allCtrl.groups[groupIdx].b3InstanceCount, 1u);
      if (li < b3Cap) { visIdx = b3Base + li; }
    }
  }

  if (visIdx < maxVis) {
    // Pre-cache cluster bitstream header ONCE per visible cluster -> eliminates 4 rPagePool loads
    // and 1 full dependent memory latency hop across tri_cull_scene, vs_scene_vis, and fs_vis_tile!
    let pageStrideWords = bitcast<u32>(u.aabbMinAndPageStride.w);
    let clusterBaseWord = slot * pageStrideWords + clusterDataOff;
    let hasUvs = (u.params1.w & 1u) != 0u;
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
    let globalInstIdx = u.visInstMeta.w + instIdx;
    let groupIdPlus1 = select(0u, (groupIdx + 1u) & 63u, !isShadow);
    visibleList[visIdx] = VisibleInstCluster(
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

// Phase-2 Exact Dis-Occlusion Rescue Pass (runs ONLY when camera is moving or pages installed):
// Re-tests every instance & cluster skipped by prev-frame Hi-Z against the fresh current-frame Hi-Z pyramid
// built from Phase-1 depth, rescuing 100% of newly dis-occluded geometry with zero duplicates and zero holes!
@compute @workgroup_size(64)
fn cull_scene_phase2(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let totalClusters = u.params1.z;
  let visCount = u.visInstMeta.x;
  let cid = gid.x;
  let visSlot = gid.y;
  if (cid >= totalClusters || visSlot >= visCount) { return; }

  let groupIdx = bitcast<u32>(u.matExtra.w);
  var inP1 = true;
  var inP2 = false;
  if (visSlot < 128u) {
    let wIdx = visSlot >> 5u;
    let bit = 1u << (visSlot & 31u);
    inP1 = (allCtrl.groups[groupIdx].instHizMask[wIdx] & bit) != 0u;
    inP2 = (allCtrl.groups[groupIdx].instP2Mask[wIdx] & bit) != 0u;
    if (!inP1 && !inP2) { return; }
  }
  let rawMaxWgX = getVisibleInstMaxWgX(visSlot);
  let instMaxWgX = select(rawMaxWgX, rawMaxWgX & 0x7FFFu, u.visInstMeta.y != 0u);
  if (wid.x >= instMaxWgX) { return; }

  let instIdx = getVisibleInstIdx(visSlot);
  let flags = u.params0.z;
  if (u.visInstMeta.y == 0u && (flags & 1u) != 0u && !sphereInFrustum(instances[instIdx].worldSphere)) { return; }

  let model = instances[instIdx].model;
  let sc = instances[instIdx].instInfo.x;
  let cullCamPos = u.cullCamPosAndThresh.xyz;
  let errorThreshold = u.cullCamPosAndThresh.w;
  let projScale = u.camPosAndProjScale.w;

  let hotBase = cid * 6u;
  let parentErrRaw = bitcast<f32>(clustersRaw[hotBase + 4u]);
  let lodAndGroup = clustersRaw[hotBase + 5u];
  let ownGroupId = (lodAndGroup >> 8u) & 0xFFFFFFu;
  let hasBypass = ((flags & 256u) != 0u) && (u.visInstMeta.y == 0u || (rawMaxWgX & 0x8000u) != 0u);
  let isUniformScale = instances[instIdx].instInfo.z > 0.5;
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
      bitcast<f32>(clustersRaw[hotBase + 0u]),
      bitcast<f32>(clustersRaw[hotBase + 1u]),
      bitcast<f32>(clustersRaw[hotBase + 2u]),
      bitcast<f32>(clustersRaw[hotBase + 3u])
    );
    let dist = max(length(ps.xyz - lCam) - ps.w, 0.08 / sc);
    parentErrPx = (parentErrRaw * projScale) / dist;
  } else {
    let ps = vec4<f32>(
      bitcast<f32>(clustersRaw[hotBase + 0u]),
      bitcast<f32>(clustersRaw[hotBase + 1u]),
      bitcast<f32>(clustersRaw[hotBase + 2u]),
      bitcast<f32>(clustersRaw[hotBase + 3u])
    );
    let wPs = transformSphereMat(ps, model, sc);
    parentErrPx = projectError(parentErrRaw * sc, wPs, cullCamPos, projScale);
  }
  if (parentErrPx <= errorThreshold) {
    if (!hasBypass || !isForceRefine(ownGroupId)) { return; }
  }

  let coldBase = totalClusters * 6u + cid * 14u;
  let pageId = clustersRaw[coldBase + 10u] & 0xFFFFu;
  let slot = pageTable[pageId];
  let ownGrpReady = isGroupReady(ownGroupId);
  if (slot == PAGE_NOT_RESIDENT && ownGrpReady) { return; }
  let isReady = (slot != PAGE_NOT_RESIDENT) && ownGrpReady;

  let childGroupId = clustersRaw[coldBase + 11u];
  let ownErrRaw = bitcast<f32>(clustersRaw[coldBase + 8u]);
  var ownErrPx: f32;
  if (ownErrRaw < 0.0) {
    ownErrPx = 0.0;
  } else if (ownErrRaw > 1e20) {
    ownErrPx = 1e20;
  } else {
    let ownSphere = vec4<f32>(
      bitcast<f32>(clustersRaw[coldBase + 4u]),
      bitcast<f32>(clustersRaw[coldBase + 5u]),
      bitcast<f32>(clustersRaw[coldBase + 6u]),
      bitcast<f32>(clustersRaw[coldBase + 7u])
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
    ((ownErrPx > errorThreshold) || (hasBypass && isForceRefine(childGroupId)));

  var isFallback = false;
  if (isReady) {
    if (wantsFiner) {
      if (isGroupReady(childGroupId)) { return; }
      isFallback = true;
    }
  } else {
    if (wantsFiner) { return; }
  }

  let cullSphere = vec4<f32>(
    bitcast<f32>(clustersRaw[coldBase + 0u]),
    bitcast<f32>(clustersRaw[coldBase + 1u]),
    bitcast<f32>(clustersRaw[coldBase + 2u]),
    bitcast<f32>(clustersRaw[coldBase + 3u])
  );
  let wCullSphere = transformSphereMat(cullSphere, model, sc);
  if ((flags & 1u) != 0u && !sphereInFrustum(wCullSphere)) { return; }
  let normalConePacked = clustersRaw[coldBase + 9u];
  if ((flags & 2u) != 0u && isBackfaceCulledLocal(cullSphere, normalConePacked, instIdx, model[3].xyz, cullCamPos)) { return; }

  // Exact Phase-2 complementarity:
  //   - If instance was active in Phase 1, skip clusters that ALREADY passed prev-HiZ in Phase 1 (zero duplicates!)
  //   - Re-test against CURRENT-FRAME Hi-Z (cHizTexCur): if still occluded, drop; otherwise rescue!
  if (inP1 && ((instances[instIdx].instInfo.w > 0.5) || !isOccludedByHiZ(wCullSphere))) {
    return;
  }
  let recordStats = isReady && ((flags & 128u) != 0u);
  if (isOccludedByHiZEx(wCullSphere, true)) {
    if (recordStats) { atomicAdd(&allCtrl.groups[groupIdx].occludedCulled, 1u); }
    return;
  }

  if (!isReady) {
    let prio = u32(clamp(parentErrPx * 1024.0, 1.0, 268435455.0)) | 0x80000000u;
    let prev = atomicMax(&groupRequests[ownGroupId], prio);
    if (prev == 0u) {
      atomicAdd(&allCtrl.groups[groupIdx].requestedGroups, 1u);
    }
    return;
  }

  let curF = u.params0.x;
  if (pageLastUsed[pageId] != curF) {
    pageLastUsed[pageId] = curF;
  }
  if (isFallback && childGroupId != INVALID_GROUP) {
    let prio = u32(clamp(ownErrPx * 1024.0, 1.0, 268435455.0));
    let prev = atomicMax(&groupRequests[childGroupId], prio);
    if (prev == 0u) {
      atomicAdd(&allCtrl.groups[groupIdx].requestedGroups, 1u);
    }
  }

  let clusterDataOff = clustersRaw[coldBase + 12u];
  let vertCountTriCnt = clustersRaw[coldBase + 13u];
  let vertCnt = vertCountTriCnt & 0xFFFFu;
  let triCnt = (vertCountTriCnt >> 16u) & 0x7FFFu;
  let maxVis = u.params0.w;
  let gi = atomicAdd(&allCtrl.global.totalVisClusters, 1u);
  if (gi < maxVis) {
    let pageStrideWords = bitcast<u32>(u.aabbMinAndPageStride.w);
    let clusterBaseWord = slot * pageStrideWords + clusterDataOff;
    let hasUvs = (u.params1.w & 1u) != 0u;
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
    let globalInstIdx = u.visInstMeta.w + instIdx;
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

// =========================================================================
// RENDER STAGES: Shadow Depth, Hardware VisBuffer Raster, Deferred Tile Resolve
// =========================================================================
@group(0) @binding(0) var<uniform> ru: SceneInstUniforms;
@group(0) @binding(1) var<storage, read> rClustersRaw: array<u32>;
@group(0) @binding(2) var<storage, read> rVisible: array<VisibleInstCluster>;
@group(0) @binding(3) var<storage, read> rPagePool: array<u32>;
@group(0) @binding(4) var<storage, read> rInstances: array<MeshInstance>;
@group(0) @binding(5) var<storage, read> rPageLoadFrames: array<u32>;
@group(0) @binding(6) var diffTex: texture_2d<f32>;
@group(0) @binding(7) var norTex: texture_2d<f32>; // UV: packed (nor.x, nor.y, arm.ao, arm.rough); Triplanar: (nor.x, nor.y)
@group(0) @binding(9) var matSampler: sampler;
@group(0) @binding(11) var<storage, read> rInstMvpNorm: array<mat4x4<f32>>;
@group(0) @binding(12) var<storage, read> rSurvTris: array<vec2<u32>>;
// Unified texture_2d_array VisBuffer resolve bindings (2-draw UV+Triplanar resolve, 0 cross-asset tile overdraw!)
struct SceneGroupMatMeta {
  aabbMinAndFlags: vec4<f32>,    // xyz = aabbMin, w = bitcast<f32>(hasUvs | (pos15<<1) | (diffLayer<<8) | (norLayer<<16))
  aabbExtentAndRough: vec4<f32>, // xyz = aabbExtent, w = roughnessScale
  matTintAndScale: vec4<f32>,    // xyz = albedoTint, w = triplanarScale
};
struct SceneAllMatMeta {
  groups: array<SceneGroupMatMeta, 64>,
};
@group(0) @binding(13) var<uniform> rAllMatMeta: SceneAllMatMeta;
@group(0) @binding(14) var diffTexArr: texture_2d_array<f32>;
@group(0) @binding(15) var norTexArr: texture_2d_array<f32>;

@group(1) @binding(0) var<uniform> clight: SceneLightUniforms;
@group(1) @binding(1) var shadowMapTex: texture_depth_2d;
@group(1) @binding(2) var shadowCmpSampler: sampler_comparison;
@group(1) @binding(3) var gtaoTex: texture_2d<f32>;
@group(1) @binding(4) var clampSampler: sampler;
@group(1) @binding(5) var floorDiffTex: texture_2d<f32>;
@group(1) @binding(6) var floorNorTex: texture_2d<f32>;
@group(1) @binding(7) var tileSampler: sampler;
@group(1) @binding(8) var visTex: texture_2d<u32>;
@group(1) @binding(9) var<storage, read> visTileList: array<u32>;
@group(1) @binding(10) var noiseLutTex: texture_2d<f32>;
@group(1) @binding(11) var<storage, read> visTileOcc: array<u32>;

fn decodeOctNormal(ox: f32, oy: f32) -> vec3<f32> {
  var n = vec3<f32>(ox, oy, 1.0 - abs(ox) - abs(oy));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.y += select(t, -t, n.y >= 0.0);
  return normalize(n);
}

// Unconditional adjacent 64-bit pair load (safe via +16B pool tail guard)
fn readPoolU32(baseWord: u32, bitPos: u32) -> u32 {
  let wIdx = baseWord + (bitPos >> 5u);
  let bitOff = bitPos & 31u;
  let w0 = rPagePool[wIdx];
  let w1 = rPagePool[wIdx + 1u];
  return (w0 >> bitOff) | select(0u, w1 << ((32u - bitOff) & 31u), bitOff != 0u);
}

// Position-only fast vertex pull for Shadow Depth & Single-Draw Compacted Hardware VisBuffer Raster
// Zero header loads from rPagePool (pre-cached in 32B VisibleInstCluster -> 3 serial hops instead of 4!)
fn pullClusterPosOnlyTri(triIdx: u32, corner: u32, instanceIndex: u32, checkTriCount: bool) -> vec4<f32> {
  if (checkTriCount) {
    let triCount = (rVisible[instanceIndex].instAndTri >> 12u) & 0xFFu;
    if (triIdx >= triCount) { return vec4<f32>(0.0, 0.0, 2.0, 1.0); }
  }
  // Field-selective scalar loads skip unused clusterId & uvMin across shadow vertex invocations!
  let mvpIdx = rVisible[instanceIndex].globalInstAndVert & 0x3FFFu;
  let dataBaseWord = rVisible[instanceIndex].dataBaseWord;
  let h0 = rVisible[instanceIndex].h0;
  let h1 = rVisible[instanceIndex].h1;
  let h2p = rVisible[instanceIndex].h2Packed;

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

  let triBits = idxBits + 2u * triDeltaBits;
  let tBitPos = triBitOff + triIdx * triBits;
  let tRaw = readPoolU32(dataBaseWord, tBitPos);
  let v0 = tRaw & ((1u << idxBits) - 1u);
  let dShift = select(idxBits, idxBits + triDeltaBits, corner == 2u);
  let dMask = (1u << triDeltaBits) - 1u;
  let localVert = v0 + select(0u, (tRaw >> dShift) & dMask, corner != 0u);

  // bx <= 15, by <= 15 -> bx + by <= 30 <= 32 ALWAYS: single 64-bit load unpacks gx & gy unconditionally,
  // +1 tail word unpacks gz ONLY when posBits > 32!
  let bxy = bx + by;
  let posBits = bxy + bz;
  let vBitPos = localVert * vertBits;
  let pWIdx = dataBaseWord + (vBitPos >> 5u);
  let pBitOff = vBitPos & 31u;
  let pw0 = rPagePool[pWIdx];
  let pw1 = rPagePool[pWIdx + 1u];
  let pRShift = (32u - pBitOff) & 31u;
  let pLo = (pw0 >> pBitOff) | select(0u, pw1 << pRShift, pBitOff != 0u);
  let gx = minX + (pLo & ((1u << bx) - 1u));
  let gy = minY + ((pLo >> bx) & ((1u << by) - 1u));
  var gzRaw = pLo >> bxy;
  if (posBits > 32u) {
    var pHi = pw1 >> pBitOff;
    if (pBitOff + posBits > 64u) {
      pHi = pHi | (rPagePool[pWIdx + 2u] << pRShift);
    }
    gzRaw = gzRaw | (pHi << (32u - bxy));
  }
  let gz = minZ + (gzRaw & ((1u << bz) - 1u));

  return rInstMvpNorm[mvpIdx] * vec4<f32>(f32(gx), f32(gy), f32(gz), 1.0);
}

fn pullClusterPosOnly(vertexIndex: u32, instanceIndex: u32) -> vec4<f32> {
  let triIdx = (vertexIndex * 0xAAABu) >> 17u;
  let corner = vertexIndex - triIdx * 3u;
  return pullClusterPosOnlyTri(triIdx, corner, instanceIndex, true);
}

fn resolveBucketBase(bucket: u32) -> u32 {
  let mv = ru.params0.w;
  let b1Base = mv >> 4u;
  let b2Base = mv >> 2u;
  let b3Base = b2Base + ((mv * 5u) >> 4u);
  return select(select(0u, b1Base, bucket == 1u), select(b2Base, b3Base, bucket == 3u), bucket >= 2u);
}

// 1. Unified Virtualized Shadow Depth Vertex Shader (bucket encoded in firstVertex 0/512/1024/1536 -> 0 switches!)
@vertex
fn vs_scene_depth(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> @builtin(position) vec4<f32> {
  let bucket = vertexIndex >> 9u;
  let localV = vertexIndex & 511u;
  let visIdx = resolveBucketBase(bucket) + instanceIndex;
  return pullClusterPosOnly(localV, visIdx);
}

// 2. Single-Draw Compacted Hardware Visibility Buffer Vertex + Fragment Shaders
// Renders ONLY triangles surviving compute frustum + backface + subpixel + per-tri Hi-Z culling
// across ALL assets in ONE single drawIndirect call (zero bucket padding, zero bindGroup switches)!
struct VisRasterOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) @interpolate(flat) visId: u32,
};

// Direct vertex-index position pull for Single-Draw Compacted Hardware VisBuffer Raster:
// Pre-unpacked (i0, i1, i2) from tri_cull_scene eliminates 2 rPagePool loads & 1 full serial hop per vertex!
fn pullClusterPosDirect(localVert: u32, visIdx: u32) -> vec4<f32> {
  // Load only the 5 required fields of VisibleInstCluster (skips unused clusterId, instAndTri, uvMin across 6M+ verts!)
  let mvpIdx = rVisible[visIdx].globalInstAndVert & 0x3FFFu;
  let dataBaseWord = rVisible[visIdx].dataBaseWord;
  let h0 = rVisible[visIdx].h0;
  let h1 = rVisible[visIdx].h1;
  let vertBits = (rVisible[visIdx].h2Packed >> 8u) & 255u;

  let minX = h0 & 0xFFFFu;
  let minY = h0 >> 16u;
  let minZ = h1 & 0xFFFFu;
  let bx = (h1 >> 16u) & 31u;
  let by = (h1 >> 21u) & 31u;
  let bz = (h1 >> 26u) & 31u;

  let bxy = bx + by;
  let posBits = bxy + bz;
  let vBitPos = localVert * vertBits;
  let pWIdx = dataBaseWord + (vBitPos >> 5u);
  let pBitOff = vBitPos & 31u;
  let pw0 = rPagePool[pWIdx];
  let pw1 = rPagePool[pWIdx + 1u];
  let pRShift = (32u - pBitOff) & 31u;
  let pLo = (pw0 >> pBitOff) | select(0u, pw1 << pRShift, pBitOff != 0u);
  let gx = minX + (pLo & ((1u << bx) - 1u));
  let gy = minY + ((pLo >> bx) & ((1u << by) - 1u));
  var gzRaw = pLo >> bxy;
  if (posBits > 32u) {
    var pHi = pw1 >> pBitOff;
    if (pBitOff + posBits > 64u) {
      pHi = pHi | (rPagePool[pWIdx + 2u] << pRShift);
    }
    gzRaw = gzRaw | (pHi << (32u - bxy));
  }
  let gz = minZ + (gzRaw & ((1u << bz) - 1u));

  return rInstMvpNorm[mvpIdx] * vec4<f32>(f32(gx), f32(gy), f32(gz), 1.0);
}

@vertex
fn vs_scene_vis(
  @builtin(vertex_index) vertexIndex: u32
) -> VisRasterOut {
  var out: VisRasterOut;
  let triSlot = vertexIndex / 3u;
  let corner = vertexIndex - triSlot * 3u;
  let triData = rSurvTris[triSlot];
  let packed = triData.x;
  let visIdx = (packed >> 7u) & 0x7FFFFu;
  let localVert = (triData.y >> (corner * 10u)) & 0x3FFu;
  out.clipPos = pullClusterPosDirect(localVert, visIdx);
  out.visId = packed;
  return out;
}

@fragment
fn fs_scene_vis(in: VisRasterOut) -> @location(0) u32 {
  return in.visId;
}

@fragment
fn fs_vis_zero() -> @location(0) u32 {
  return 0u;
}

// =========================================================================
// REUSABLE SHADING, NOISE, TBN, SHADOW PCF & COOK-TORRANCE PBR UTILITIES
// =========================================================================
fn hashU32(xIn: u32) -> u32 {
  var x = xIn;
  x = ((x >> 16u) ^ x) * 0x45d9f3bu;
  x = ((x >> 16u) ^ x) * 0x45d9f3bu;
  x = (x >> 16u) ^ x;
  return x;
}

fn hsvToRgb(h: f32, s: f32, v: f32) -> vec3<f32> {
  let k = vec3<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0);
  let p = abs(fract(vec3<f32>(h) + k) * 6.0 - 3.0);
  return v * mix(vec3<f32>(1.0), clamp(p - 1.0, vec3<f32>(0.0), vec3<f32>(1.0)), s);
}

fn lodHeatmapColor(lod: u32) -> vec3<f32> {
  switch (min(lod, 7u)) {
    case 0u: { return vec3<f32>(0.24, 0.94, 0.98); }
    case 1u: { return vec3<f32>(0.22, 0.88, 0.56); }
    case 2u: { return vec3<f32>(0.68, 0.90, 0.24); }
    case 3u: { return vec3<f32>(0.98, 0.78, 0.18); }
    case 4u: { return vec3<f32>(0.98, 0.45, 0.18); }
    case 5u: { return vec3<f32>(0.92, 0.20, 0.38); }
    case 6u: { return vec3<f32>(0.68, 0.16, 0.72); }
    default: { return vec3<f32>(0.36, 0.18, 0.78); }
  }
}

fn acesFilm(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn srgbToLinear(c: vec3<f32>) -> vec3<f32> {
  return c * (c * (c * 0.305306011 + 0.682171111) + 0.012522878);
}

// Full 32-bit PCG2D integer hash (aperiodic 2^32 cycle, zero mobile FP precision collapse!)
fn pcg2d(vIn: vec2<u32>) -> vec2<u32> {
  var v = vIn * 1664525u + 1013904223u;
  v.x += v.y * 1664525u;
  v.y += v.x * 1664525u;
  v = v ^ (v >> vec2<u32>(16u));
  v.x += v.y * 1664525u;
  v.y += v.x * 1664525u;
  v = v ^ (v >> vec2<u32>(16u));
  return v;
}

fn hash21(pIn: vec2<f32>) -> f32 {
  let q = vec2<u32>(bitcast<u32>(i32(floor(pIn.x))), bitcast<u32>(i32(floor(pIn.y))));
  return f32(pcg2d(q).x >> 8u) * (1.0 / 16777216.0);
}

fn hash22(pIn: vec2<f32>) -> vec2<f32> {
  let q = vec2<u32>(bitcast<u32>(i32(floor(pIn.x))), bitcast<u32>(i32(floor(pIn.y))));
  return vec2<f32>(pcg2d(q) >> vec2<u32>(8u)) * (1.0 / 16777216.0);
}

fn simplexGrad2(ix: i32, iy: i32) -> vec2<f32> {
  let h = pcg2d(vec2<u32>(bitcast<u32>(ix), bitcast<u32>(iy)));
  let ang = f32(h.x >> 8u) * (6.28318530718 / 16777216.0);
  return vec2<f32>(cos(ang), sin(ang));
}

// Isotropic C2-continuous 2D Simplex Gradient Noise with EXACT analytic derivatives!
// Returns vec3(val in [0, 1], dVal/dx, dVal/dy) — zero square grid axes, zero C1/C2 normal creases!
fn snoise2Grad(p: vec2<f32>) -> vec3<f32> {
  const K1 = 0.3660254037844386; // (sqrt(3) - 1) / 2
  const K2 = 0.2113248654051871; // (3 - sqrt(3)) / 6

  let i = floor(p + (p.x + p.y) * K1);
  let a = p - i + (i.x + i.y) * K2;
  let o = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), a.x > a.y);
  let b = a - o + vec2<f32>(K2);
  let c = a - vec2<f32>(1.0 - 2.0 * K2);

  let i0 = vec2<i32>(i32(i.x), i32(i.y));
  let io = vec2<i32>(i32(o.x), i32(o.y));
  let g0 = simplexGrad2(i0.x, i0.y);
  let g1 = simplexGrad2(i0.x + io.x, i0.y + io.y);
  let g2 = simplexGrad2(i0.x + 1, i0.y + 1);

  let t = max(vec3<f32>(0.5) - vec3<f32>(dot(a, a), dot(b, b), dot(c, c)), vec3<f32>(0.0));
  let t2 = t * t;
  let t3 = t2 * t;
  let t4 = t2 * t2;

  let m = vec3<f32>(dot(g0, a), dot(g1, b), dot(g2, c));
  let n = dot(t4, m);
  let grad = (t4.x * g0 - 8.0 * t3.x * m.x * a)
           + (t4.y * g1 - 8.0 * t3.y * m.y * b)
           + (t4.z * g2 - 8.0 * t3.z * m.z * c);

  return vec3<f32>(clamp(0.5 + 35.0 * n, 0.0, 1.0), grad * 35.0);
}

fn vnoise2(p: vec2<f32>) -> f32 {
  return snoise2Grad(p).x;
}

// L2-hot 256x256 rgba8unorm hardware-bilinear seamless periodic C2 gradient-noise LUT (period = 32 cells, 256KB):
//   .r = val in [0, 1], .gb = zero-bias analytical (dVal/dx, dVal/dy) in [-1.5, +1.5], .a = independent 2x-freq octave!
// 2x full-rate hardware bilinear TMU throughput & 50% smaller cache footprint vs rgba16float!
fn sampleNoiseGrad(p: vec2<f32>) -> vec3<f32> {
  let s = textureSampleLevel(noiseLutTex, tileSampler, p * (1.0 / 32.0), 0.0);
  return vec3<f32>(s.r, s.g * 3.01181102 - 1.5, s.b * 3.01181102 - 1.5);
}

fn sampleNoiseVal(p: vec2<f32>) -> f32 {
  return textureSampleLevel(noiseLutTex, tileSampler, p * (1.0 / 32.0), 0.0).r;
}

fn sampleNoiseFbm2(p: vec2<f32>) -> f32 {
  let s = textureSampleLevel(noiseLutTex, tileSampler, p * (1.0 / 32.0), 0.0);
  return s.r * 0.67 + s.a * 0.33;
}

// L0-resident 16x16 screen-tile geometry-occupancy bitmask (~548B at 1477x682):
// returns true iff the 16x16 screen tile containing `px` has >= 1 virtual-mesh VisBuffer pixel!
fn visTileHasGeometryFast(px: vec2<i32>, occRowWords: u32) -> bool {
  let ox = u32(px.x) >> 4u;
  let oy = u32(px.y) >> 4u;
  return ((visTileOcc[oy * occRowWords + (ox >> 5u)] >> (ox & 31u)) & 1u) != 0u;
}

fn visTileHasGeometry(px: vec2<i32>, vpSize: vec2<f32>) -> bool {
  let occW = (u32(vpSize.x) + 15u) >> 4u;
  let occRowWords = (occW + 31u) >> 5u;
  return visTileHasGeometryFast(px, occRowWords);
}

// O(1) L0-cached scalar lower-bound screen Y (in pixels) of all virtual-mesh VisBuffer pixels!
// Returns 0.0 when no virtual-mesh geometry is visible, or (maxGeomTileY + 1) * 16.0.
fn visMaxGeomPxY(occRowWords: u32, occH: u32) -> f32 {
  return f32(visTileOcc[occH * occRowWords + 8u] << 4u);
}

// O(1) L0-cached row-summary bitmask test: returns true iff ANY 16x16 tile in rows [oyMin..oyMax] has geometry!
fn visRowsHaveGeometry(oyMinIn: u32, oyMaxIn: u32, occRowWords: u32, occH: u32) -> bool {
  if (oyMaxIn >= 256u) { return true; }
  let oyMin = min(oyMinIn, occH - 1u);
  let oyMax = min(oyMaxIn, occH - 1u);
  if (oyMin > oyMax) { return false; }
  let rowBase = occH * occRowWords;
  let rw0 = oyMin >> 5u;
  let rw1 = oyMax >> 5u;
  let rLo = 0xFFFFFFFFu << (oyMin & 31u);
  let rHi = 0xFFFFFFFFu >> (31u - (oyMax & 31u));
  if (rw0 == rw1) {
    return (visTileOcc[rowBase + rw0] & rLo & rHi) != 0u;
  }
  var hit = (visTileOcc[rowBase + rw0] & rLo) | (visTileOcc[rowBase + rw1] & rHi);
  for (var rw = rw0 + 1u; rw < rw1; rw = rw + 1u) {
    hit |= visTileOcc[rowBase + rw];
  }
  return hit != 0u;
}

fn fbm2(pIn: vec2<f32>) -> f32 {
  var p = pIn;
  var v = 0.0;
  var a = 0.5;
  let rot = mat2x2<f32>(1.60, 1.20, -1.20, 1.60);
  for (var i = 0; i < 4; i = i + 1) {
    v += a * snoise2Grad(p).x;
    p = rot * p + vec2<f32>(17.3, -23.7);
    a *= 0.5;
  }
  return v;
}

// Multi-directional 4-octave rotated C2 simplex water waves with exact chain-rule analytic slopes:
// returns vec3(height01, dHeight/dx, dHeight/dz) — zero axis-aligned grid artifacts & 2x faster than finite diff!
fn waterWaveGrad(p: vec2<f32>, timeSec: f32, speed: f32, baseFreq: f32) -> vec3<f32> {
  let m0 = mat2x2<f32>( 0.92,  0.39, -0.39,  0.92) * baseFreq;
  let m1 = mat2x2<f32>(-0.54,  0.84, -0.84, -0.54) * (baseFreq * 2.13);
  let m2 = mat2x2<f32>( 0.31, -0.95,  0.95,  0.31) * (baseFreq * 4.67);
  let m3 = mat2x2<f32>(-0.88, -0.47,  0.47, -0.88) * (baseFreq * 9.35);

  let t = timeSec * speed;
  let s0 = snoise2Grad(m0 * p + vec2<f32>( t * 0.42, -t * 0.29));
  let s1 = snoise2Grad(m1 * p + vec2<f32>(-t * 0.61,  t * 0.48) + vec2<f32>(11.4, -7.2));
  let s2 = snoise2Grad(m2 * p + vec2<f32>( t * 0.88,  t * 0.67) + vec2<f32>(-19.1, 13.8));
  let s3 = snoise2Grad(m3 * p + vec2<f32>(-t * 1.15, -t * 0.92) + vec2<f32>(27.5, 19.3));

  let h = s0.x * 0.46 + s1.x * 0.28 + s2.x * 0.16 + s3.x * 0.10;
  let grad = (s0.yz * m0) * 0.24
           + (s1.yz * m1) * 0.085
           + (s2.yz * m2) * 0.032
           + (s3.yz * m3) * 0.014;
  return vec3<f32>(h, grad.x, grad.y);
}

fn perturbNormalCotangentAnalytic(
  N: vec3<f32>,
  dp1: vec3<f32>,
  dp2: vec3<f32>,
  duv1: vec2<f32>,
  duv2: vec2<f32>,
  mapN: vec3<f32>
) -> vec3<f32> {
  let dp2perp = cross(dp2, N);
  let dp1perp = cross(N, dp1);
  let T = dp2perp * duv1.x + dp1perp * duv2.x;
  let B = dp2perp * duv1.y + dp1perp * duv2.y;
  let invmax = inverseSqrt(max(dot(T, T), dot(B, B)) + 1e-8);
  let tNorm = T * invmax;
  let bNorm = B * invmax;
  return normalize(tNorm * mapN.x + bNorm * mapN.y + N * mapN.z);
}

fn ignScreen(p: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// 4-tap rotated-quad PCF directional shadow lookup with back-lit early-out
// (0 ignScreen/sin/cos SFU ops, 20% fewer shadow fetches, zero dither shimmer on moving water!)
fn sampleSceneShadowPCF(worldPos: vec3<f32>, N: vec3<f32>, sunDir: vec3<f32>, clipXY: vec2<f32>) -> f32 {
  _ = clipXY;
  if (dot(N, sunDir) <= -0.02) {
    return 0.0;
  }
  let biasPos = worldPos + N * 0.14 + sunDir * 0.10;
  let ndc = (clight.shadowViewProj * vec4<f32>(biasPos, 1.0)).xyz;
  let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let minEdge = min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y));
  if (minEdge <= 0.0011 || ndc.z <= 0.0 || ndc.z >= 1.0) {
    return 1.0;
  }
  let zRef = clamp(ndc.z - 0.00055, 0.0, 1.0);
  let rad = clight.sunDirAndShadow.w * 1.65;
  let uvC = clamp(suv, vec2<f32>(0.002), vec2<f32>(0.998));

  // Fixed 22.5-deg rotated 4-rook quad (4 independent TEX fetches issued back-to-back!)
  let rA = rad * 0.88;
  let rB = rad * 0.36;
  let o0 = vec2<f32>( rA,  rB);
  let o1 = vec2<f32>(-rB,  rA);

  let s0 = textureSampleCompareLevel(shadowMapTex, shadowCmpSampler, uvC + o0, zRef);
  let s1 = textureSampleCompareLevel(shadowMapTex, shadowCmpSampler, uvC - o0, zRef);
  let s2 = textureSampleCompareLevel(shadowMapTex, shadowCmpSampler, uvC + o1, zRef);
  let s3 = textureSampleCompareLevel(shadowMapTex, shadowCmpSampler, uvC - o1, zRef);
  let shadow = (s0 + s1 + s2 + s3) * 0.25;
  // Interior fast-path skips 4 smoothstep() calls + mix() on ~88% of shadowed pixels (bit-exact)!
  if (minEdge >= 0.06) {
    return shadow;
  }
  let inBox = smoothstep(0.0, 0.06, suv.x) * smoothstep(1.0, 0.94, suv.x) *
              smoothstep(0.0, 0.06, suv.y) * smoothstep(1.0, 0.94, suv.y);
  return mix(1.0, shadow, inBox);
}

// Direct directional light GGX Cook-Torrance BRDF with geometric specular AA & shadowed early-out
fn evalSunCookTorrance(
  N: vec3<f32>,
  V: vec3<f32>,
  sunDir: vec3<f32>,
  albedo: vec3<f32>,
  roughnessIn: f32,
  normalVariance: f32,
  F0: vec3<f32>,
  sunCol: vec3<f32>,
  sunVis: f32
) -> vec3<f32> {
  let NdotL = max(dot(N, sunDir), 0.0);
  if (NdotL <= 0.0 || sunVis <= 0.001) {
    return vec3<f32>(0.0);
  }
  let variance = clamp(normalVariance, 0.0, 0.30);
  let roughness = sqrt(clamp(roughnessIn * roughnessIn + variance, 0.06, 0.96));
  let NdotV = max(dot(N, V), 0.001);
  let H = normalize(V + sunDir);
  let NdotH = max(dot(N, H), 0.0);
  let VdotH = max(dot(V, H), 0.0);
  let a = roughness * roughness;
  let a2 = a * a;
  let k = ((roughness + 1.0) * (roughness + 1.0)) / 8.0;
  let denomD = (NdotH * NdotH * (a2 - 1.0) + 1.0);
  let D = a2 / (3.14159265 * denomD * denomD + 1e-5);
  let invK = 1.0 - k;
  let visSmith = 0.25 / max((NdotV * invK + k) * (NdotL * invK + k), 1e-5);
  let f1 = 1.0 - VdotH;
  let f2 = f1 * f1;
  let F = F0 + (1.0 - F0) * (f2 * f2 * f1);
  let spec = (D * visSmith) * F;
  let kD = vec3<f32>(1.0) - F;
  return (kD * albedo * 0.318309886 + spec) * sunCol * (NdotL * sunVis);
}

fn shadeSceneSurface(
  worldPos: vec3<f32>,
  N: vec3<f32>,
  albedo: vec3<f32>,
  roughnessIn: f32,
  aoCombined: f32,
  sunVis: f32
) -> vec3<f32> {
  let dndu = dpdx(N);
  let dndv = dpdy(N);
  let variance = 0.24 * (dot(dndu, dndu) + dot(dndv, dndv));
  return shadeSceneSurfaceCore(worldPos, N, albedo, roughnessIn, aoCombined, sunVis, variance);
}

// =========================================================================
// DEFERRED VISIBILITY-BUFFER 8x8 TILE MATERIAL RESOLVE (ZERO QUAD OVERSHADING!)
// =========================================================================
// Compact packed vertex payload: defers 3x decodeOctNormal + 3x UV/cavity decode until AFTER
// mvpQ (16 regs) + homogeneous barycentrics (24+ regs) die -> slashes ~16 peak live VGPRs in fs_vis_tile!
struct TriVertPacked {
  qPos: vec3<f32>,
  ncRaw: u32,
  uvRaw: u32,
};

// Contiguous 3-word bitstream vertex decoder (cuts rPagePool loads per vertex from 6 -> 3 and eliminates all FP divs!)
fn decodeSingleClusterVertPacked(
  dataBaseWord: u32,
  localVert: u32,
  vertBits: u32,
  minX: u32, minY: u32, minZ: u32,
  bx: u32, by: u32, bz: u32,
  hasUvs: bool
) -> TriVertPacked {
  let vBitPos = localVert * vertBits;
  let pWIdx = dataBaseWord + (vBitPos >> 5u);
  let pBitOff = vBitPos & 31u;
  let w0 = rPagePool[pWIdx];
  let w1 = rPagePool[pWIdx + 1u];
  var w2 = 0u;
  if (pBitOff + vertBits > 64u) {
    w2 = rPagePool[pWIdx + 2u];
  }
  var w3 = 0u;
  if (pBitOff + vertBits > 96u) {
    w3 = rPagePool[pWIdx + 3u];
  }
  let rShift = (32u - pBitOff) & 31u;
  let nzOff = pBitOff != 0u;
  let q0 = (w0 >> pBitOff) | select(0u, w1 << rShift, nzOff);
  let q1 = (w1 >> pBitOff) | select(0u, w2 << rShift, nzOff);
  let q2 = (w2 >> pBitOff) | select(0u, w3 << rShift, nzOff);

  let bxy = bx + by;
  let posBits = bxy + bz;
  let gx = minX + (q0 & ((1u << bx) - 1u));
  let gy = minY + ((q0 >> bx) & ((1u << by) - 1u));
  var gzRaw = q0 >> bxy;
  if (posBits > 32u) {
    gzRaw = gzRaw | (q1 << (32u - bxy));
  }
  let gz = minZ + (gzRaw & ((1u << bz) - 1u));

  var ncRaw: u32;
  if (posBits < 32u) {
    ncRaw = (q0 >> posBits) | select(0u, q1 << ((32u - posBits) & 31u), posBits != 0u);
  } else {
    let ps = posBits - 32u;
    ncRaw = (q1 >> ps) | select(0u, q2 << ((32u - ps) & 31u), ps != 0u);
  }

  var uvRaw = 0u;
  if (hasUvs) {
    let uvOff = posBits + 16u;
    if (uvOff < 32u) {
      uvRaw = (q0 >> uvOff) | (q1 << (32u - uvOff));
    } else {
      let us = uvOff - 32u;
      uvRaw = (q1 >> us) | select(0u, q2 << ((32u - us) & 31u), us != 0u);
    }
  }

  var out: TriVertPacked;
  out.qPos = vec3<f32>(f32(gx), f32(gy), f32(gz));
  out.ncRaw = ncRaw;
  out.uvRaw = uvRaw;
  return out;
}

fn decodeOctNormalU32(ncRaw: u32) -> vec3<f32> {
  return decodeOctNormal(
    f32(ncRaw & 0xFFu) * (1.0 / 127.0) - (128.0 / 127.0),
    f32((ncRaw >> 8u) & 0xFFu) * (1.0 / 127.0) - (128.0 / 127.0)
  );
}

@vertex
fn vs_vis_tile(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) instIdx: u32
) -> @builtin(position) vec4<f32> {
  let W = max(clight.viewportAndVis.x, 1.0);
  let H = max(clight.viewportAndVis.y, 1.0);
  let tilesX = (u32(W) + 7u) >> 3u;
  let tilesY = (u32(H) + 7u) >> 3u;
  let groupIdx = bitcast<u32>(ru.matExtra.w);
  let packed = visTileList[groupIdx * (tilesX * tilesY) + instIdx];
  let tx = packed >> 16u;
  let ty = packed & 0xFFFFu;

  let px0 = f32(tx * 8u);
  let py0 = f32(ty * 8u);
  let px1 = min(W, px0 + 8.0);
  let py1 = min(H, py0 + 8.0);

  let xL = (px0 / W) * 2.0 - 1.0;
  let xR = (px1 / W) * 2.0 - 1.0;
  let yT = 1.0 - (py0 / H) * 2.0;
  let yB = 1.0 - (py1 / H) * 2.0;

  let corners = array<vec2<f32>, 6>(
    vec2<f32>(xL, yT),
    vec2<f32>(xL, yB),
    vec2<f32>(xR, yB),
    vec2<f32>(xL, yT),
    vec2<f32>(xR, yB),
    vec2<f32>(xR, yT)
  );
  let p = corners[vid];
  return vec4<f32>(p.x, p.y, 0.0, 1.0);
}

// Compile-time specialization constants for fs_vis_tile:
// eliminates dead UV/triplanar branches and X-Ray debug shaders on normal PBR frames (~25-37% faster!)
override SPEC_HAS_UVS: bool = true;
override SPEC_DEBUG_VIS: bool = false;

@fragment
fn fs_vis_tile(@builtin(position) clipPos: vec4<f32>) -> @location(0) vec4<f32> {
  let px = vec2<i32>(clipPos.xy);
  let visRaw = textureLoad(visTex, px, 0).r;
  let groupIdx = bitcast<u32>(ru.matExtra.w);
  if (visRaw == 0u || ((visRaw >> 26u) - 1u) != groupIdx) {
    discard;
  }

  let visIdx = (visRaw >> 7u) & 0x7FFFFu;
  let triIdx = visRaw & 0x7Fu;
  // Field-selective scalar loads skip clusterId & defer uvMin/bu/bv until AFTER mvpQ + barycentrics die!
  let globalInstAndVert = rVisible[visIdx].globalInstAndVert;
  let instAndTri = rVisible[visIdx].instAndTri;
  let dataBaseWord = rVisible[visIdx].dataBaseWord;
  let h0 = rVisible[visIdx].h0;
  let h1 = rVisible[visIdx].h1;
  let h2p = rVisible[visIdx].h2Packed;
  let instIdx = instAndTri & 0xFFFu;
  let globalInstIdx = globalInstAndVert & 0x3FFFu;
  let buBv = ((globalInstAndVert >> 23u) & 31u) | (((instAndTri >> 25u) & 31u) << 5u);
  let hasUvs = select(SPEC_HAS_UVS, (ru.params1.w & 1u) != 0u, SPEC_DEBUG_VIS);
  let visMode = ru.params0.y;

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

  let triBits = idxBits + 2u * triDeltaBits;
  let tBitPos = triBitOff + triIdx * triBits;
  let tRaw = readPoolU32(dataBaseWord, tBitPos);
  let i0 = tRaw & ((1u << idxBits) - 1u);
  let dMask = (1u << triDeltaBits) - 1u;
  let i1 = i0 + ((tRaw >> idxBits) & dMask);
  let i2 = i0 + ((tRaw >> (idxBits + triDeltaBits)) & dMask);

  let v0 = decodeSingleClusterVertPacked(dataBaseWord, i0, vertBits, minX, minY, minZ, bx, by, bz, hasUvs);
  let v1 = decodeSingleClusterVertPacked(dataBaseWord, i1, vertBits, minX, minY, minZ, bx, by, bz, hasUvs);
  let v2 = decodeSingleClusterVertPacked(dataBaseWord, i2, vertBits, minX, minY, minZ, bx, by, bz, hasUvs);

  // Load mvpQ AFTER packed vertex decode & defer oct-normal/UV decode + model/normalMat until post-barycentrics:
  // slashes ~16-19 peak live VGPRs right across mvpQ + homogeneous barycentrics!
  let mvpQ = rInstMvpNorm[globalInstIdx];
  let c0 = mvpQ * vec4<f32>(v0.qPos, 1.0);
  let c1 = mvpQ * vec4<f32>(v1.qPos, 1.0);
  let c2 = mvpQ * vec4<f32>(v2.qPos, 1.0);

  let invWH = vec2<f32>(1.0 / max(clight.viewportAndVis.x, 1.0), 1.0 / max(clight.viewportAndVis.y, 1.0));
  let screenUv = clamp(clipPos.xy * invWH, vec2<f32>(0.001), vec2<f32>(0.999));
  let ndc = vec2<f32>(screenUv.x * 2.0 - 1.0, 1.0 - screenUv.y * 2.0);
  let dX = 2.0 * invWH.x;
  let dY = -2.0 * invWH.y;

  // Exact analytical homogeneous barycentrics + screen-space derivatives in ONE division
  let q0 = c0.xy - ndc * c0.w;
  let q1 = c1.xy - ndc * c1.w;
  let q2 = c2.xy - ndc * c2.w;
  let a0 = q1.x * q2.y - q1.y * q2.x;
  let a1 = q2.x * q0.y - q2.y * q0.x;
  let a2 = q0.x * q1.y - q0.y * q1.x;
  let s = a0 + a1 + a2;
  let invS = select(0.0, 1.0 / s, abs(s) > 1e-12);
  let bRaw = vec3<f32>(a0, a1, a2) * invS;

  let daDx = vec3<f32>(
    c1.y * c2.w - c1.w * c2.y,
    c2.y * c0.w - c2.w * c0.y,
    c0.y * c1.w - c0.w * c1.y
  ) * dX;
  let daDy = vec3<f32>(
    c1.w * c2.x - c1.x * c2.w,
    c2.w * c0.x - c2.x * c0.w,
    c0.w * c1.x - c0.x * c1.w
  ) * dY;
  let db_dx = (daDx - bRaw * (daDx.x + daDx.y + daDx.z)) * invS;
  let db_dy = (daDy - bRaw * (daDy.x + daDy.y + daDy.z)) * invS;
  var b = clamp(bRaw, vec3<f32>(0.0), vec3<f32>(1.0));
  b = b / max(b.x + b.y + b.z, 1e-6);

  // Post-barycentric world & normal decode: decode oct-normals & normVar FIRST while only packed
  // v0..v2.uvRaw (3 u32s) are live, so normalMat/decodeOctNormal never overlap with modelMat/UV textures!
  let invPosMax = select(1.0 / 16383.0, 1.0 / 32767.0, (ru.params1.w & 2u) != 0u);
  let aExtQ = ru.aabbExtentAndTotalClusters.xyz * invPosMax;
  let dq1 = v1.qPos - v0.qPos;
  let dq2 = v2.qPos - v0.qPos;
  let qPos = v0.qPos + dq1 * b.y + dq2 * b.z;
  let localPos = ru.aabbMinAndPageStride.xyz + qPos * aExtQ;

  let n0 = decodeOctNormalU32(v0.ncRaw);
  let dn1 = decodeOctNormalU32(v1.ncRaw) - n0;
  let dn2 = decodeOctNormalU32(v2.ncRaw) - n0;
  let localN = n0 + dn1 * b.y + dn2 * b.z;
  let dNDx = dn1 * db_dx.y + dn2 * db_dx.z;
  let dNDy = dn1 * db_dy.y + dn2 * db_dy.z;
  let normVar = 0.24 * (dot(dNDx, dNDx) + dot(dNDy, dNDy));
  let nm0 = rInstances[instIdx].normalMat[0].xyz;
  let nm1 = rInstances[instIdx].normalMat[1].xyz;
  let nm2 = rInstances[instIdx].normalMat[2].xyz;
  let baseN = normalize(nm0 * localN.x + nm1 * localN.y + nm2 * localN.z);
  var cavity = 1.0;
  if (!hasUvs) {
    let cav0 = f32((v0.ncRaw >> 16u) & 63u);
    let cav1 = f32((v1.ncRaw >> 16u) & 63u);
    let cav2 = f32((v2.ncRaw >> 16u) & 63u);
    cavity = (cav0 + (cav1 - cav0) * b.y + (cav2 - cav0) * b.z) * (1.0 / 63.0);
  }

  let modelMat = rInstances[instIdx].model;
  let worldPos = (modelMat * vec4<f32>(localPos, 1.0)).xyz;
  let sunDir = clight.sunDirAndShadow.xyz;

  var surf: SceneSurface;
  if (hasUvs) {
    let dLpDx = (dq1 * db_dx.y + dq2 * db_dx.z) * aExtQ;
    let dLpDy = (dq1 * db_dy.y + dq2 * db_dy.z) * aExtQ;
    let dWpDx = (modelMat * vec4<f32>(dLpDx, 0.0)).xyz;
    let dWpDy = (modelMat * vec4<f32>(dLpDy, 0.0)).xyz;

    let uvMin = rVisible[visIdx].uvMin;
    let minU = uvMin & 0xFFFFu;
    let minV = uvMin >> 16u;
    let bu = buBv & 31u;
    let bv = buBv >> 5u;
    let uMask = (1u << bu) - 1u;
    let vMask = (1u << bv) - 1u;
    let u0q = f32(v0.uvRaw & uMask);
    let v0q = f32((v0.uvRaw >> bu) & vMask);
    let du1q = f32(v1.uvRaw & uMask) - u0q;
    let dv1q = f32((v1.uvRaw >> bu) & vMask) - v0q;
    let du2q = f32(v2.uvRaw & uMask) - u0q;
    let dv2q = f32((v2.uvRaw >> bu) & vMask) - v0q;
    let uvBase = vec2<f32>(f32(i32(minU) - 32768) + u0q, f32(i32(minV) - 32768) + v0q);
    let uv = (uvBase + vec2<f32>(du1q, dv1q) * b.y + vec2<f32>(du2q, dv2q) * b.z) * (1.0 / 2048.0);
    let duv1 = vec2<f32>(du1q, dv1q) * (1.0 / 2048.0);
    let duv2 = vec2<f32>(du2q, dv2q) * (1.0 / 2048.0);
    let dUvDx = clamp(duv1 * db_dx.y + duv2 * db_dx.z, vec2<f32>(-0.25), vec2<f32>(0.25));
    let dUvDy = clamp(duv1 * db_dy.y + duv2 * db_dy.z, vec2<f32>(-0.25), vec2<f32>(0.25));

    let uvDiffSrgb = textureSampleGrad(diffTex, matSampler, uv, dUvDx, dUvDy).rgb;
    // Single packed NorArm fetch (nor.xy + arm.ao/rough) eliminates the 3rd 2K texture sample & cuts VRAM 33%!
    let uvNorArm = textureSampleGrad(norTex, matSampler, uv, dUvDx, dUvDy);
    let uvNorXY = uvNorArm.xy * 2.0 - 1.0;
    let uvNorZ  = sqrt(max(1.0 - dot(uvNorXY, uvNorXY), 0.04));

    let baseDiff = srgbToLinear(uvDiffSrgb);
    let instVar = mix(0.88, 1.12, rInstances[instIdx].instInfo.y);
    surf.albedo = baseDiff * ru.matTintAndScale.xyz * instVar;
    // perturbNormalCotangentAnalytic already normalizes the linear combination -> skip redundant normalize(mapN)!
    surf.normal = perturbNormalCotangentAnalytic(
      baseN,
      dWpDx,
      dWpDy,
      dUvDx,
      dUvDy,
      vec3<f32>(uvNorXY * 1.15, uvNorZ)
    );
    surf.matAo = mix(0.45, 1.0, uvNorArm.z);
    surf.roughness = clamp(uvNorArm.w * ru.matExtra.x, 0.20, 0.95);
    surf = modifySceneUvSurface(surf, worldPos);
  } else {
    let n2 = baseN * baseN;
    let wRaw = n2 * n2;
    let wPruned = select(vec3<f32>(0.0), wRaw, wRaw > vec3<f32>(0.015 * (wRaw.x + wRaw.y + wRaw.z)));
    let wSum = wPruned / max(wPruned.x + wPruned.y + wPruned.z, 1e-4);
    let ts = ru.matTintAndScale.w;
    let dLpDx = clamp((dq1 * db_dx.y + dq2 * db_dx.z) * (aExtQ * ts), vec3<f32>(-0.25), vec3<f32>(0.25));
    let dLpDy = clamp((dq1 * db_dy.y + dq2 * db_dy.z) * (aExtQ * ts), vec3<f32>(-0.25), vec3<f32>(0.25));

    // Explicit-grad dominant-axis triplanar pruning (skips 2-4 redundant 2K fetches per non-UV pixel!)
    var triDiffSrgb = vec3<f32>(0.0);
    var triPerturb = vec3<f32>(0.0);
    if (wSum.x > 0.0) {
      triDiffSrgb += textureSampleGrad(diffTex, matSampler, localPos.zy * ts, dLpDx.zy, dLpDy.zy).rgb * wSum.x;
      let txN = textureSampleGrad(norTex, matSampler, localPos.zy * ts, dLpDx.zy, dLpDy.zy).xy * 2.0 - 1.0;
      triPerturb.y += txN.y * wSum.x;
      triPerturb.z += txN.x * wSum.x;
    }
    if (wSum.y > 0.0) {
      triDiffSrgb += textureSampleGrad(diffTex, matSampler, localPos.xz * ts, dLpDx.xz, dLpDy.xz).rgb * wSum.y;
      let tyN = textureSampleGrad(norTex, matSampler, localPos.xz * ts, dLpDx.xz, dLpDy.xz).xy * 2.0 - 1.0;
      triPerturb.x += tyN.x * wSum.y;
      triPerturb.z += tyN.y * wSum.y;
    }
    if (wSum.z > 0.0) {
      triDiffSrgb += textureSampleGrad(diffTex, matSampler, localPos.xy * ts, dLpDx.xy, dLpDy.xy).rgb * wSum.z;
      let tzN = textureSampleGrad(norTex, matSampler, localPos.xy * ts, dLpDx.xy, dLpDy.xy).xy * 2.0 - 1.0;
      triPerturb.x += tzN.x * wSum.z;
      triPerturb.y += tzN.y * wSum.z;
    }

    let stoneGrain = srgbToLinear(triDiffSrgb);
    let c01 = clamp(cavity, 0.0, 1.0);
    let cavPow = c01 * mix(sqrt(c01), c01, 0.30);
    surf = buildSceneTriplanarSurface(baseN, stoneGrain, triPerturb, cavity, cavPow, ru.matTintAndScale.xyz, ru.matExtra.x);
  }

  // Evaluate GTAO & 4-tap PCF shadows AFTER vertex/barycentric temporaries die -> dramatically higher wave occupancy!
  let gtao = textureSampleLevel(gtaoTex, clampSampler, screenUv, 0.0).r;
  let sunVis = sampleSceneShadowPCF(worldPos, baseN, sunDir, clipPos.xy);
  let aoCombined = clamp(gtao * surf.matAo, 0.08, 1.0);
  let litHdr = shadeSceneSurfaceCore(worldPos, surf.normal, surf.albedo, surf.roughness, aoCombined, sunVis, normVar);

  if (!SPEC_DEBUG_VIS || visMode == 0u) {
    return vec4<f32>(max(litHdr, vec3<f32>(0.0)), 1.0);
  }

  let clusterId = rVisible[visIdx].clusterId;
  let ndl = (0.30 + 0.70 * max(dot(baseN, sunDir), 0.0)) * mix(0.45, 1.0, gtao);
  let pbrSrgb = pow(acesFilm(litHdr * 1.05), vec3<f32>(1.0 / 2.2));
  var rgb = pbrSrgb;

  if (visMode == 1u) {
    let clHashId = clusterId ^ (instIdx * 1664525u + ru.params1.z * 37u);
    let h = hashU32(clHashId * 2654435761u + 17u);
    let hue = f32(h & 0xFFFFu) / 65535.0;
    let sat = 0.60 + 0.28 * (f32((h >> 16u) & 0xFFu) / 255.0);
    let val = 0.74 + 0.22 * (f32((h >> 24u) & 0xFFu) / 255.0);
    rgb = hsvToRgb(hue, sat, val) * ndl * mix(0.68, 1.05, cavity);
  } else if (visMode == 2u) {
    let lodLevel = rClustersRaw[clusterId * 6u + 5u] & 0xFFu;
    rgb = lodHeatmapColor(lodLevel) * ndl * mix(0.68, 1.05, cavity);
  } else if (visMode == 3u) {
    let dBary = max(abs(db_dx) + abs(db_dy), vec3<f32>(1e-5));
    let edgeDist = smoothstep(vec3<f32>(0.0), dBary * 0.95, b);
    let edgeFactor = 1.0 - min(min(edgeDist.x, edgeDist.y), edgeDist.z);
    let derivMag = clamp(length(dBary) * 1.65, 0.0, 1.0);
    let wireCol = mix(vec3<f32>(0.22, 0.94, 1.0), vec3<f32>(1.0, 0.68, 0.20), derivMag);
    rgb = mix(pbrSrgb * 0.72, wireCol, edgeFactor * 0.78);
  } else if (visMode == 4u) {
    let coldBase = ru.params1.z * 6u + clusterId * 14u;
    let pageId = rClustersRaw[coldBase + 10u] & 0xFFFFu;
    let loadFrame = rPageLoadFrames[pageId];
    let curFrame = ru.params0.x;
    let age = select(1000u, curFrame - loadFrame, curFrame >= loadFrame);
    let pulse = exp(-f32(age) / 48.0);
    let isRoot = pageId == 0u;
    let pageTint = select(vec3<f32>(0.12, 0.96, 1.0), vec3<f32>(0.98, 0.52, 0.14), isRoot);
    rgb = mix(pbrSrgb * 0.68, pageTint * 1.35, clamp(pulse * 0.92 + select(0.0, 0.22, isRoot), 0.0, 1.0));
  } else {
    rgb = surf.normal * 0.5 + 0.5;
  }
  return vec4<f32>(rgb, 1.0);
}

// =========================================================================
// UNIFIED 2-DRAW TEXTURE_2D_ARRAY DEFERRED VISIBILITY BUFFER TILE RESOLVE
// Shades ALL UV assets in 1 drawIndirect and ALL Triplanar assets in 1 drawIndirect:
// eliminates 30+ per-asset drawIndirect/setBindGroup calls & 100% of cross-asset 8x8 tile overdraw!
// =========================================================================
@vertex
fn vs_vis_tile_all(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) instIdx: u32
) -> @builtin(position) vec4<f32> {
  let W = max(clight.viewportAndVis.x, 1.0);
  let H = max(clight.viewportAndVis.y, 1.0);
  let tilesX = (u32(W) + 7u) >> 3u;
  let tilesY = (u32(H) + 7u) >> 3u;
  let slot = select(1u, 0u, SPEC_HAS_UVS);
  let packed = visTileList[slot * (tilesX * tilesY) + instIdx];
  let tx = packed >> 16u;
  let ty = packed & 0xFFFFu;

  let px0 = f32(tx * 8u);
  let py0 = f32(ty * 8u);
  let px1 = min(W, px0 + 8.0);
  let py1 = min(H, py0 + 8.0);

  let xL = (px0 / W) * 2.0 - 1.0;
  let xR = (px1 / W) * 2.0 - 1.0;
  let yT = 1.0 - (py0 / H) * 2.0;
  let yB = 1.0 - (py1 / H) * 2.0;

  let corners = array<vec2<f32>, 6>(
    vec2<f32>(xL, yT),
    vec2<f32>(xL, yB),
    vec2<f32>(xR, yB),
    vec2<f32>(xL, yT),
    vec2<f32>(xR, yB),
    vec2<f32>(xR, yT)
  );
  let p = corners[vid];
  return vec4<f32>(p.x, p.y, 0.0, 1.0);
}

@fragment
fn fs_vis_tile_all(@builtin(position) clipPos: vec4<f32>) -> @location(0) vec4<f32> {
  let px = vec2<i32>(clipPos.xy);
  let visRaw = textureLoad(visTex, px, 0).r;
  if (visRaw == 0u) {
    discard;
  }
  let groupIdx = (visRaw >> 26u) - 1u;
  let gFlags = bitcast<u32>(rAllMatMeta.groups[groupIdx].aabbMinAndFlags.w);
  if (((gFlags & 1u) != 0u) != SPEC_HAS_UVS) {
    discard;
  }

  let visIdx = (visRaw >> 7u) & 0x7FFFFu;
  let triIdx = visRaw & 0x7Fu;
  let globalInstAndVert = rVisible[visIdx].globalInstAndVert;
  let instAndTri = rVisible[visIdx].instAndTri;
  let dataBaseWord = rVisible[visIdx].dataBaseWord;
  let h0 = rVisible[visIdx].h0;
  let h1 = rVisible[visIdx].h1;
  let h2p = rVisible[visIdx].h2Packed;
  let globalInstIdx = globalInstAndVert & 0x3FFFu;
  let buBv = ((globalInstAndVert >> 23u) & 31u) | (((instAndTri >> 25u) & 31u) << 5u);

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

  let triBits = idxBits + 2u * triDeltaBits;
  let tBitPos = triBitOff + triIdx * triBits;
  let tRaw = readPoolU32(dataBaseWord, tBitPos);
  let i0 = tRaw & ((1u << idxBits) - 1u);
  let dMask = (1u << triDeltaBits) - 1u;
  let i1 = i0 + ((tRaw >> idxBits) & dMask);
  let i2 = i0 + ((tRaw >> (idxBits + triDeltaBits)) & dMask);

  let v0 = decodeSingleClusterVertPacked(dataBaseWord, i0, vertBits, minX, minY, minZ, bx, by, bz, SPEC_HAS_UVS);
  let v1 = decodeSingleClusterVertPacked(dataBaseWord, i1, vertBits, minX, minY, minZ, bx, by, bz, SPEC_HAS_UVS);
  let v2 = decodeSingleClusterVertPacked(dataBaseWord, i2, vertBits, minX, minY, minZ, bx, by, bz, SPEC_HAS_UVS);

  let mvpQ = rInstMvpNorm[globalInstIdx];
  let c0 = mvpQ * vec4<f32>(v0.qPos, 1.0);
  let c1 = mvpQ * vec4<f32>(v1.qPos, 1.0);
  let c2 = mvpQ * vec4<f32>(v2.qPos, 1.0);

  let invWH = vec2<f32>(1.0 / max(clight.viewportAndVis.x, 1.0), 1.0 / max(clight.viewportAndVis.y, 1.0));
  let screenUv = clamp(clipPos.xy * invWH, vec2<f32>(0.001), vec2<f32>(0.999));
  let ndc = vec2<f32>(screenUv.x * 2.0 - 1.0, 1.0 - screenUv.y * 2.0);
  let dX = 2.0 * invWH.x;
  let dY = -2.0 * invWH.y;

  let q0 = c0.xy - ndc * c0.w;
  let q1 = c1.xy - ndc * c1.w;
  let q2 = c2.xy - ndc * c2.w;
  let a0 = q1.x * q2.y - q1.y * q2.x;
  let a1 = q2.x * q0.y - q2.y * q0.x;
  let a2 = q0.x * q1.y - q0.y * q1.x;
  let s = a0 + a1 + a2;
  let invS = select(0.0, 1.0 / s, abs(s) > 1e-12);
  let bRaw = vec3<f32>(a0, a1, a2) * invS;

  let daDx = vec3<f32>(
    c1.y * c2.w - c1.w * c2.y,
    c2.y * c0.w - c2.w * c0.y,
    c0.y * c1.w - c0.w * c1.y
  ) * dX;
  let daDy = vec3<f32>(
    c1.w * c2.x - c1.x * c2.w,
    c2.w * c0.x - c2.x * c0.w,
    c0.w * c1.x - c0.x * c1.w
  ) * dY;
  let db_dx = (daDx - bRaw * (daDx.x + daDx.y + daDx.z)) * invS;
  let db_dy = (daDy - bRaw * (daDy.x + daDy.y + daDy.z)) * invS;
  var b = clamp(bRaw, vec3<f32>(0.0), vec3<f32>(1.0));
  b = b / max(b.x + b.y + b.z, 1e-6);

  // Load 48B L0-constant group material metadata AFTER mvpQ & barycentrics die -> minimal live VGPRs!
  let gMeta = rAllMatMeta.groups[groupIdx];
  let invPosMax = select(1.0 / 16383.0, 1.0 / 32767.0, (gFlags & 2u) != 0u);
  let aExtQ = gMeta.aabbExtentAndRough.xyz * invPosMax;
  let dq1 = v1.qPos - v0.qPos;
  let dq2 = v2.qPos - v0.qPos;
  let qPos = v0.qPos + dq1 * b.y + dq2 * b.z;
  let localPos = gMeta.aabbMinAndFlags.xyz + qPos * aExtQ;

  let n0 = decodeOctNormalU32(v0.ncRaw);
  let dn1 = decodeOctNormalU32(v1.ncRaw) - n0;
  let dn2 = decodeOctNormalU32(v2.ncRaw) - n0;
  let localN = n0 + dn1 * b.y + dn2 * b.z;
  let dNDx = dn1 * db_dx.y + dn2 * db_dx.z;
  let dNDy = dn1 * db_dy.y + dn2 * db_dy.z;
  let normVar = 0.24 * (dot(dNDx, dNDx) + dot(dNDy, dNDy));
  let nm0 = rInstances[globalInstIdx].normalMat[0].xyz;
  let nm1 = rInstances[globalInstIdx].normalMat[1].xyz;
  let nm2 = rInstances[globalInstIdx].normalMat[2].xyz;
  let baseN = normalize(nm0 * localN.x + nm1 * localN.y + nm2 * localN.z);
  var cavity = 1.0;
  if (!SPEC_HAS_UVS) {
    let cav0 = f32((v0.ncRaw >> 16u) & 63u);
    let cav1 = f32((v1.ncRaw >> 16u) & 63u);
    let cav2 = f32((v2.ncRaw >> 16u) & 63u);
    cavity = (cav0 + (cav1 - cav0) * b.y + (cav2 - cav0) * b.z) * (1.0 / 63.0);
  }

  let modelMat = rInstances[globalInstIdx].model;
  let worldPos = (modelMat * vec4<f32>(localPos, 1.0)).xyz;
  let sunDir = clight.sunDirAndShadow.xyz;
  let diffLayer = (gFlags >> 8u) & 255u;
  let norLayer = (gFlags >> 16u) & 255u;

  var surf: SceneSurface;
  if (SPEC_HAS_UVS) {
    let dLpDx = (dq1 * db_dx.y + dq2 * db_dx.z) * aExtQ;
    let dLpDy = (dq1 * db_dy.y + dq2 * db_dy.z) * aExtQ;
    let dWpDx = (modelMat * vec4<f32>(dLpDx, 0.0)).xyz;
    let dWpDy = (modelMat * vec4<f32>(dLpDy, 0.0)).xyz;

    let uvMin = rVisible[visIdx].uvMin;
    let minU = uvMin & 0xFFFFu;
    let minV = uvMin >> 16u;
    let bu = buBv & 31u;
    let bv = buBv >> 5u;
    let uMask = (1u << bu) - 1u;
    let vMask = (1u << bv) - 1u;
    let u0q = f32(v0.uvRaw & uMask);
    let v0q = f32((v0.uvRaw >> bu) & vMask);
    let du1q = f32(v1.uvRaw & uMask) - u0q;
    let dv1q = f32((v1.uvRaw >> bu) & vMask) - v0q;
    let du2q = f32(v2.uvRaw & uMask) - u0q;
    let dv2q = f32((v2.uvRaw >> bu) & vMask) - v0q;
    let uvBase = vec2<f32>(f32(i32(minU) - 32768) + u0q, f32(i32(minV) - 32768) + v0q);
    let uv = (uvBase + vec2<f32>(du1q, dv1q) * b.y + vec2<f32>(du2q, dv2q) * b.z) * (1.0 / 2048.0);
    let duv1 = vec2<f32>(du1q, dv1q) * (1.0 / 2048.0);
    let duv2 = vec2<f32>(du2q, dv2q) * (1.0 / 2048.0);
    let dUvDx = clamp(duv1 * db_dx.y + duv2 * db_dx.z, vec2<f32>(-0.25), vec2<f32>(0.25));
    let dUvDy = clamp(duv1 * db_dy.y + duv2 * db_dy.z, vec2<f32>(-0.25), vec2<f32>(0.25));

    let uvDiffSrgb = textureSampleGrad(diffTexArr, matSampler, uv, diffLayer, dUvDx, dUvDy).rgb;
    let uvNorArm = textureSampleGrad(norTexArr, matSampler, uv, norLayer, dUvDx, dUvDy);
    let uvNorXY = uvNorArm.xy * 2.0 - 1.0;
    let uvNorZ  = sqrt(max(1.0 - dot(uvNorXY, uvNorXY), 0.04));

    let baseDiff = srgbToLinear(uvDiffSrgb);
    let instVar = mix(0.88, 1.12, rInstances[globalInstIdx].instInfo.y);
    surf.albedo = baseDiff * gMeta.matTintAndScale.xyz * instVar;
    surf.normal = perturbNormalCotangentAnalytic(
      baseN,
      dWpDx,
      dWpDy,
      dUvDx,
      dUvDy,
      vec3<f32>(uvNorXY * 1.15, uvNorZ)
    );
    surf.matAo = mix(0.45, 1.0, uvNorArm.z);
    surf.roughness = clamp(uvNorArm.w * gMeta.aabbExtentAndRough.w, 0.20, 0.95);
    surf = modifySceneUvSurface(surf, worldPos);
  } else {
    let n2 = baseN * baseN;
    let wRaw = n2 * n2;
    let wPruned = select(vec3<f32>(0.0), wRaw, wRaw > vec3<f32>(0.015 * (wRaw.x + wRaw.y + wRaw.z)));
    let wSum = wPruned / max(wPruned.x + wPruned.y + wPruned.z, 1e-4);
    let ts = gMeta.matTintAndScale.w;
    let dLpDx = clamp((dq1 * db_dx.y + dq2 * db_dx.z) * (aExtQ * ts), vec3<f32>(-0.25), vec3<f32>(0.25));
    let dLpDy = clamp((dq1 * db_dy.y + dq2 * db_dy.z) * (aExtQ * ts), vec3<f32>(-0.25), vec3<f32>(0.25));

    var triDiffSrgb = vec3<f32>(0.0);
    var triPerturb = vec3<f32>(0.0);
    if (wSum.x > 0.0) {
      triDiffSrgb += textureSampleGrad(diffTexArr, matSampler, localPos.zy * ts, diffLayer, dLpDx.zy, dLpDy.zy).rgb * wSum.x;
      let txN = textureSampleGrad(norTexArr, matSampler, localPos.zy * ts, norLayer, dLpDx.zy, dLpDy.zy).xy * 2.0 - 1.0;
      triPerturb.y += txN.y * wSum.x;
      triPerturb.z += txN.x * wSum.x;
    }
    if (wSum.y > 0.0) {
      triDiffSrgb += textureSampleGrad(diffTexArr, matSampler, localPos.xz * ts, diffLayer, dLpDx.xz, dLpDy.xz).rgb * wSum.y;
      let tyN = textureSampleGrad(norTexArr, matSampler, localPos.xz * ts, norLayer, dLpDx.xz, dLpDy.xz).xy * 2.0 - 1.0;
      triPerturb.x += tyN.x * wSum.y;
      triPerturb.z += tyN.y * wSum.y;
    }
    if (wSum.z > 0.0) {
      triDiffSrgb += textureSampleGrad(diffTexArr, matSampler, localPos.xy * ts, diffLayer, dLpDx.xy, dLpDy.xy).rgb * wSum.z;
      let tzN = textureSampleGrad(norTexArr, matSampler, localPos.xy * ts, norLayer, dLpDx.xy, dLpDy.xy).xy * 2.0 - 1.0;
      triPerturb.x += tzN.x * wSum.z;
      triPerturb.y += tzN.y * wSum.z;
    }

    let stoneGrain = srgbToLinear(triDiffSrgb);
    let c01 = clamp(cavity, 0.0, 1.0);
    let cavPow = c01 * mix(sqrt(c01), c01, 0.30);
    surf = buildSceneTriplanarSurface(baseN, stoneGrain, triPerturb, cavity, cavPow, gMeta.matTintAndScale.xyz, gMeta.aabbExtentAndRough.w);
  }

  let gtao = textureSampleLevel(gtaoTex, clampSampler, screenUv, 0.0).r;
  let sunVis = sampleSceneShadowPCF(worldPos, baseN, sunDir, clipPos.xy);
  let aoCombined = clamp(gtao * surf.matAo, 0.08, 1.0);
  let litHdr = shadeSceneSurfaceCore(worldPos, surf.normal, surf.albedo, surf.roughness, aoCombined, sunVis, normVar);
  return vec4<f32>(max(litHdr, vec3<f32>(0.0)), 1.0);
}

// =========================================================================
// GROUND PLANE, SKY DOME & FROZEN FRUSTUM WIREFRAME
// =========================================================================
struct FloorOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
};

@vertex
fn vs_scene_floor(@builtin(vertex_index) vid: u32) -> FloorOut {
  let ext = clight.extraParams2.x;
  let corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>( 1.0, -1.0)
  );
  // Original showcase footprint: x = [-420, 420], z = [-420, 260].
  var p = vec2<f32>(0.0, -80.0) + corners[vid] * vec2<f32>(420.0, 340.0);
  if (ext > 0.0) {
    let camSnap = floor(clight.camPosAndTime.xz / 64.0) * 64.0;
    p = camSnap + corners[vid] * ext;
  }
  let wp = vec3<f32>(p.x, clight.sceneParams.y, p.y);
  var out: FloorOut;
  out.clipPos = clight.viewProj * vec4<f32>(wp, 1.0);
  out.worldPos = wp;
  return out;
}

override SPEC_PROCEDURAL_FLOOR: bool = false;

@fragment
fn fs_scene_floor(in: FloorOut) -> @location(0) vec4<f32> {
  // Runs AFTER visResolvePipeline with depthCompare='equal': hardware Early-Z rejects 100% of occluded floor pixels!
  let proceduralFloor = SPEC_PROCEDURAL_FLOOR || (clight.sceneParams.x > 0.5);
  var diffSrgb = vec3<f32>(0.5);
  var norRaw = vec3<f32>(0.0, 0.0, 1.0);
  if (!SPEC_PROCEDURAL_FLOOR && !proceduralFloor) {
    let uv = in.worldPos.xz * 0.14;
    diffSrgb = textureSample(floorDiffTex, tileSampler, uv).rgb;
    norRaw = textureSample(floorNorTex, tileSampler, uv).xyz * 2.0 - 1.0;
  }
  if (clight.viewportAndVis.z > 0.5) {
    return vec4<f32>(vec3<f32>(0.08, 0.09, 0.12), 1.0);
  }
  let screenUv = clamp(in.clipPos.xy / max(clight.viewportAndVis.xy, vec2<f32>(1.0)), vec2<f32>(0.001), vec2<f32>(0.999));
  let gtao = textureSampleLevel(gtaoTex, clampSampler, screenUv, 0.0).r;
  let sunDir = clight.sunDirAndShadow.xyz;
  let col = shadeSceneFloor(in.worldPos, in.clipPos.xy, diffSrgb, norRaw, gtao, sunDir, clight.camPosAndTime.w);
  return vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
}

struct SkyOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) rayDir: vec3<f32>,
};

@vertex
fn vs_scene_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
  var out: SkyOut;
  let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(vid & 2u) * 2.0 - 1.0;
  out.pos = vec4<f32>(x, y, 1.0, 1.0);
  // Exact affine perspective unprojection at constant z_ndc = 1.0 (eliminates 2 mat4*vec4 + 2 divs per sky pixel!)
  let pFar = clight.invViewProj * vec4<f32>(x, y, 1.0, 1.0);
  out.rayDir = (pFar.xyz / pFar.w) - clight.camPosAndTime.xyz;
  return out;
}

@fragment
fn fs_scene_sky(in: SkyOut) -> @location(0) vec4<f32> {
  let dir = normalize(in.rayDir);
  let sunDir = clight.sunDirAndShadow.xyz;
  let skyLin = evalSceneSky(dir, sunDir, clight.camPosAndTime.w);
  if (clight.viewportAndVis.z > 0.5) {
    return vec4<f32>(pow(acesFilm(skyLin * 0.75), vec3<f32>(1.0 / 2.2)), 0.0);
  }
  return vec4<f32>(max(skyLin, vec3<f32>(0.0)), 0.0);
}

@vertex
fn vs_scene_frustum(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
  return clight.viewProj * vec4<f32>(pos, 1.0);
}

@fragment
fn fs_scene_frustum() -> @location(0) vec4<f32> {
  return vec4<f32>(0.22, 0.98, 1.0, 0.96);
}
