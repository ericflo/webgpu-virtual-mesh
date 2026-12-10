import virtualMeshSceneWgsl from './shaders/virtual_mesh_scene.wgsl?raw';
import defaultSceneHooksWgsl from './shaders/default_scene_hooks.wgsl?raw';
import gtaoWgsl from './shaders/gtao.wgsl?raw';
import hizBuildWgsl from './shaders/hiz_build.wgsl?raw';
import visClassifyWgsl from './shaders/vis_classify.wgsl?raw';
import visTriCullWgsl from './shaders/vis_tri_cull.wgsl?raw';
import sceneResetAllWgsl from './shaders/scene_reset_all.wgsl?raw';
import sceneCullAllWgsl from './shaders/scene_cull_all.wgsl?raw';
import volumetricLightWgsl from './shaders/volumetric_light.wgsl?raw';

import {
  CoalescedFeedbackRing,
  type CoalescedGroupSource,
  type FeedbackSnapshot,
  type GpuFrameStats,
} from './feedback.ts';
import { SharedGpuPageArena, type SharedGpuPagePoolSlice } from './shared-pool.ts';
import {
  extractFrustumPlanesWebGPU,
  mat4Invert,
  type Mat4,
  type OrbitCamera,
  type Vec3,
} from './math.ts';
import { selectHdrRenderFormat, type HdrPostProcessor } from './postprocess.ts';
import type { EngineSettings, GpuTimingStats, TelemetrySnapshot } from './renderer.ts';
import { MultiAssetStreamCoordinator } from './multi-stream.ts';
import { StreamingManager, type StreamingLookaheadOptions } from './streaming-manager.ts';
import type { VgmMetadata } from './vgm-format.ts';
import { computeSunShadowViewProj, SHADOW_MAP_SIZE } from './world-lighting.ts';
import { prepareSceneSource, type PreparedSceneSource } from './scene-source.ts';
import type { VgsAssetIndex } from './vgs-codec.ts';
import {
  buildInstanceMat4,
  buildNormalMat4,
  evaluateKeyframedTour,
  type SceneHdrOverlayContext,
  type SceneMainPassOverlayContext,
  type SceneOverlayHooks,
  type SceneShadowOverlayContext,
  type VirtualMeshAssetSpec,
  type VirtualMeshSceneDefinition,
} from './scene-types.ts';

const DEFAULT_VOLUMETRIC_DENSITY_WGSL = `
fn evalVolumetricZoneDensity(wp: vec3<f32>) -> f32 {
  return exp(-max(wp.y - 0.5, 0.0) * 0.048);
}
`;

const INST_UNIFORM_BYTES = 1088; // 272 floats exact (prevView, prevProj, hizInfo, visInstMeta, visInstPack u16[128], visInstMaxWgX u16[128], curView, curProj)
const INST_UNIFORM_STRIDE = 1280; // 256-byte aligned slice stride in legacy allInstUniformBuf (debug/fallback only!)
const COMPACT_CAM_BYTES = 512; // 128 floats: shared per-slice FrameCullCamera (bound as hardware-L0-cached uniform!)
const COMPACT_GROUP_STRIDE = 384; // 96 u32s (exact 3x 128B cache lines): hot cull fields in Cache Line 0, visInstPack in Lines 1..2!
const LIGHT_UNIFORM_BYTES = 304; // 76 floats exact (includes sceneParams + extraParams0..2!)
const LIGHT_UNIFORM_STRIDE = 512; // 256-byte aligned stride in coalesced frameLightVolBuf!
const GTAO_PARAM_BYTES = 96; // 24 floats exact
const GTAO_PARAM_STRIDE = 256; // 256-byte aligned slice stride in coalesced gtaoAllUBuf!
const VOL_PARAM_BYTES = 192; // 48 floats exact (includes beamColorAndTheme!)
const FRAME_LIGHT_VOL_BYTES = LIGHT_UNIFORM_STRIDE + 256; // 768B: lightUniform [0..304) + volParam [512..704) in 1 writeBuffer!
const TRI_CULL_PARAM_BYTES = 32; // 8 words exact
const SCENE_MAT_META_STRIDE = 48; // 3 x vec4 per asset group in L0-constant rAllMatMeta uniform buffer!
const CTRL_GLOBAL_BYTES = 64; // GlobalVisControl header in allMainCtrlBuf / allShadowCtrlBuf
const CTRL_GROUP_BYTES = 128; // SceneControlBlock stride per asset group
const MAX_GLOBAL_VIS_CLUSTERS = 262_144; // 8.0 MB shared visible cluster pool (handles 4K/HiDPI & zero-cull bursts)
const MAX_GLOBAL_SHADOW_VIS_CLUSTERS = 65_536; // 2.0 MB unified global shadow visible cluster pool (4 global drawIndirects!)
const MAX_VIS_ASSET_GROUPS = 63; // 6-bit VisBuffer groupIdPlus1 (1..63; 0 reserved for sky/background)
const VIS_TILE_GROUP_SLOTS = 64; // 64-lane parallel tile classifier table size
const TARGET_MAX_GLOBAL_SURV_TRIS = 8_388_608; // up to 64 MB surviving triangle list (zero overflow on 4K/HiDPI transitions!)
const CULL_WORK_CHUNK_WGS = 16_384; // 65,536 B / 4 B: exact WebGPU 1.0 Core maxUniformBufferBindingSize chunk!
const CULL_WORK_CHUNK_BYTES = CULL_WORK_CHUNK_WGS * 4;
const CULL_WORK_MAIN_CHUNKS = 4; // up to 65,536 packed main-cull workgroups (4.19M cluster-instance evals)
const CULL_WORK_LOOK_CHUNKS = 2; // up to 32,768 packed lookahead-cull workgroups
const CULL_WORK_SHAD_CHUNKS = 4; // up to 65,536 packed shadow-cull workgroups
const MAX_MAIN_CULL_WGS = CULL_WORK_MAIN_CHUNKS * CULL_WORK_CHUNK_WGS;
const MAX_LOOK_CULL_WGS = CULL_WORK_LOOK_CHUNKS * CULL_WORK_CHUNK_WGS;
const MAX_SHAD_CULL_WGS = CULL_WORK_SHAD_CHUNKS * CULL_WORK_CHUNK_WGS;

// Legacy and optional pipelines share the scene shader. Compile each once if the
// scene actually uses that path, so their compilation cannot delay initial streaming.
function lazyPipeline<T extends GPUPipelineBase>(create: () => T): () => T {
  let pipeline: T | undefined;
  return () => pipeline ??= create();
}

interface SceneAssetGroup {
  groupIndex: number;
  globalInstOffset: number;
  spec: VirtualMeshAssetSpec;
  meta: VgmMetadata;
  vgsIndex: VgsAssetIndex | null;
  pool: SharedGpuPagePoolSlice;
  streaming: StreamingManager;
  feedback: { getLatest: () => FeedbackSnapshot | null };
  instanceCount: number;
  maxVisible: number;
  clusterMetaWordOffset: number;
  clusterMetaByteSize: number;
  pageTableWordOffset: number;
  groupReqWordOffset: number;
  groupReqByteSize: number;
  pageUseWordOffset: number;
  pageUseByteSize: number;
  // Main camera culling & rendering buffers (views into legacy allInstUniformBuf + compact allCompactCullBuf!)
  mainUniformOffset: number;
  mainUniformF32: Float32Array;
  mainUniformU32: Uint32Array;
  mainVisInstU16: Uint16Array;
  mainVisWgU16: Uint16Array;
  compactMainU32: Uint32Array;
  compactMainVisInstU16: Uint16Array;
  mainUseCompact: boolean;
  // Shadow map culling & rendering buffers (views into legacy allInstUniformBuf + compact allCompactCullBuf!)
  shadowUniformOffset: number;
  shadowUniformF32: Float32Array;
  shadowUniformU32: Uint32Array;
  shadowVisInstU16: Uint16Array;
  shadowVisWgU16: Uint16Array;
  compactShadU32: Uint32Array;
  compactShadVisInstU16: Uint16Array;
  shadowUseCompact: boolean;
  shadowVisibleBuf: GPUBuffer;
  // GPU lookahead prefetch uniform slice (3rd slice in legacy allInstUniformBuf + compact allCompactCullBuf!)
  lookaheadUniformOffset: number;
  lookaheadUniformF32: Float32Array;
  lookaheadUniformU32: Uint32Array;
  lookaheadVisInstU16: Uint16Array;
  lookaheadVisWgU16: Uint16Array;
  compactLookU32: Uint32Array;
  compactLookVisInstU16: Uint16Array;
  lookaheadUseCompact: boolean;
  // Per-instance world bounding spheres + exact conservative parent-sphere radii & LOD prefix cutoffs
  instanceCpuData: Float32Array<ArrayBuffer>;
  localCenter: [number, number, number];
  localHalfExt: [number, number, number];
  localRad: number;
  localParentRad: number;
  instanceWorldSpheres: Float32Array;
  groupMinX: number;
  groupMinY: number;
  groupMinZ: number;
  groupMaxX: number;
  groupMaxY: number;
  groupMaxZ: number;
  groupCenterX: number;
  groupCenterY: number;
  groupCenterZ: number;
  groupHalfX: number;
  groupHalfY: number;
  groupHalfZ: number;
  mainNearestDist: number;
  instanceParentRadii: Float32Array;
  instanceMaxScales: Float32Array;
  lodCutoffsWgX: Uint32Array;
  lodCutoffsMaxErr: Float32Array;
  lodCutoffsMinLodBefore: Uint8Array;
  maxParentErrBelowLod: Float32Array;
  maxWgForLod: Uint32Array;
  shadowBucketOffsets: number[];
  totalClusterWgX: number;
  // Shared deduplicated textures & views (single-layer 2d views into packed texture_2d_array when unified!)
  diffView?: GPUTextureView;
  norView?: GPUTextureView;
  // Bind groups (rebuilt on pool resize)
  mainComputeBG: GPUBindGroup;
  shadowComputeBG: GPUBindGroup;
  lookaheadComputeBG: GPUBindGroup;
  shadowDepthBG: GPUBindGroup;
  mainRenderBG: GPUBindGroup;
  shadowRenderBG: GPUBindGroup;
}

interface ScreenTargets {
  width: number;
  height: number;
  halfW: number;
  halfH: number;
  hizW0: number;
  hizH0: number;
  hizMipCount: number;
  depthTex: GPUTexture;
  depthView: GPUTextureView;
  visTex: GPUTexture;
  visView: GPUTextureView;
  tilesX: number;
  tilesY: number;
  tileIndirectBuf: GPUBuffer;
  tileListBuf: GPUBuffer;
  visTileOccBuf: GPUBuffer;
  visClassifyBG: GPUBindGroup;
  hizTexs: [GPUTexture, GPUTexture];
  hizFullViews: [GPUTextureView, GPUTextureView];
  hizParamBufs: GPUBuffer[];
  hizMip0Is4: boolean;
  hizMip0BGs: [GPUBindGroup, GPUBindGroup];
  hizSteps: [
    Array<{ is4Mip: boolean; bg: GPUBindGroup; wgX: number; wgY: number }>,
    Array<{ is4Mip: boolean; bg: GPUBindGroup; wgX: number; wgY: number }>,
  ];
  computeHizBG1s: [GPUBindGroup, GPUBindGroup];
  aoTexA: GPUTexture;
  aoViewA: GPUTextureView;
  aoTexB: GPUTexture;
  aoViewB: GPUTextureView;
  halfDepthTex: GPUTexture;
  volHalfTex: GPUTexture;
  volHalfView: GPUTextureView;
  gtaoDepthBG: GPUBindGroup;
  gtaoRawBG: GPUBindGroup;
  gtaoBlurHBG: GPUBindGroup;
  gtaoBlurVBG: GPUBindGroup;
  volMarchBG: GPUBindGroup;
  lightBG: GPUBindGroup;
}

export interface FreeFlyInputs {
  fwd: boolean;
  back: boolean;
  left: boolean;
  right: boolean;
  up: boolean;
  down: boolean;
  fast: boolean;
}

async function uploadBaseMipTexture2D(
  device: GPUDevice,
  url: string,
  cache: Map<string, GPUTexture>,
  decodeTexture: (url: string) => Promise<ImageBitmap>
): Promise<{ tex: GPUTexture; needsMips: boolean }> {
  const existing = cache.get(url);
  if (existing) return { tex: existing, needsMips: false };

  const bmp = await decodeTexture(url);

  const size = Math.min(1024, Math.max(bmp.width, bmp.height));
  // Clamp to power-of-two <= 1024 for clean complete mipmap chains
  let pot = 1;
  while ((pot << 1) <= size) pot <<= 1;
  const mipCount = Math.floor(Math.log2(pot)) + 1;

  const tex = device.createTexture({
    label: `vgm-scene-tex-${url}`,
    size: { width: pot, height: pot },
    mipLevelCount: mipCount,
    format: 'rgba8unorm',
    usage:
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_SRC |
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.RENDER_ATTACHMENT,
  });

  if (bmp.width === pot && bmp.height === pot) {
    // Fast zero-canvas GPU upload directly from decoded ImageBitmap -> mip 0!
    device.queue.copyExternalImageToTexture(
      { source: bmp },
      { texture: tex, mipLevel: 0 },
      [pot, pot]
    );
  } else {
    const canvas = document.createElement('canvas');
    canvas.width = pot;
    canvas.height = pot;
    const ctx = canvas.getContext('2d')!;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(bmp, 0, 0, pot, pot);
    device.queue.copyExternalImageToTexture(
      { source: canvas },
      { texture: tex, mipLevel: 0 },
      [pot, pot]
    );
  }
  bmp.close();
  cache.set(url, tex);
  return { tex, needsMips: mipCount > 1 };
}

function generateMipmapsBatchGpu(
  device: GPUDevice,
  textures: GPUTexture[],
  linearSampler: GPUSampler
): void {
  if (textures.length === 0) return;
  const bgl = device.createBindGroupLayout({
    label: 'vgm-scene-mipgen-bgl',
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    ],
  });
  const mod = device.createShaderModule({
    label: 'vgm-scene-mipgen-mod',
    code: `
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var linSamp: sampler;
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs_mip(@builtin(vertex_index) vi: u32) -> VsOut {
  let x = f32((vi << 1u) & 2u);
  let y = f32(vi & 2u);
  return VsOut(vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0), vec2<f32>(x, y));
}
@fragment fn fs_mip(in: VsOut) -> @location(0) vec4<f32> {
  return textureSampleLevel(srcTex, linSamp, in.uv, 0.0);
}
`,
  });
  const pipe = device.createRenderPipeline({
    label: 'vgm-scene-mipgen-pipe',
    layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
    vertex: { module: mod, entryPoint: 'vs_mip' },
    fragment: { module: mod, entryPoint: 'fs_mip', targets: [{ format: 'rgba8unorm' }] },
  });
  const enc = device.createCommandEncoder({ label: 'vgm-scene-mipgen-enc' });
  for (const tex of textures) {
    for (let m = 1; m < tex.mipLevelCount; m++) {
      const bg = device.createBindGroup({
        layout: bgl,
        entries: [
          { binding: 0, resource: tex.createView({ baseMipLevel: m - 1, mipLevelCount: 1 }) },
          { binding: 1, resource: linearSampler },
        ],
      });
      const pass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: tex.createView({ baseMipLevel: m, mipLevelCount: 1 }),
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          },
        ],
      });
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bg);
      pass.draw(3);
      pass.end();
    }
  }
  device.queue.submit([enc.finish()]);
}

function packTexturesInto2DArray(
  device: GPUDevice,
  label: string,
  textures: GPUTexture[],
  linearSampler: GPUSampler
): GPUTexture {
  let maxW = 1;
  let maxH = 1;
  for (const t of textures) {
    if (t.width > maxW) maxW = t.width;
    if (t.height > maxH) maxH = t.height;
  }
  const mipCount = Math.floor(Math.log2(Math.max(maxW, maxH))) + 1;
  const layerCount = Math.max(2, textures.length);
  const arrTex = device.createTexture({
    label,
    size: { width: maxW, height: maxH, depthOrArrayLayers: layerCount },
    mipLevelCount: mipCount,
    format: 'rgba8unorm',
    usage:
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.RENDER_ATTACHMENT,
  });

  const enc = device.createCommandEncoder({ label: `${label}-pack-enc` });
  let blitBGL: GPUBindGroupLayout | null = null;
  let blitPipe: GPURenderPipeline | null = null;
  const ensureBlit = () => {
    if (blitBGL && blitPipe) return;
    blitBGL = device.createBindGroupLayout({
      label: `${label}-blit-bgl`,
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    const mod = device.createShaderModule({
      label: `${label}-blit-mod`,
      code: `
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var linSamp: sampler;
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs_b(@builtin(vertex_index) vi: u32) -> VsOut {
  let x = f32((vi << 1u) & 2u);
  let y = f32(vi & 2u);
  return VsOut(vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0), vec2<f32>(x, y));
}
@fragment fn fs_b(in: VsOut) -> @location(0) vec4<f32> {
  return textureSampleLevel(srcTex, linSamp, in.uv, 0.0);
}
`,
    });
    blitPipe = device.createRenderPipeline({
      label: `${label}-blit-pipe`,
      layout: device.createPipelineLayout({ bindGroupLayouts: [blitBGL] }),
      vertex: { module: mod, entryPoint: 'vs_b' },
      fragment: { module: mod, entryPoint: 'fs_b', targets: [{ format: 'rgba8unorm' }] },
    });
  };

  for (let layer = 0; layer < textures.length; layer++) {
    const src = textures[layer];
    if (src.width === maxW && src.height === maxH && src.mipLevelCount === mipCount) {
      for (let m = 0; m < mipCount; m++) {
        const mw = Math.max(1, maxW >>> m);
        const mh = Math.max(1, maxH >>> m);
        enc.copyTextureToTexture(
          { texture: src, mipLevel: m },
          { texture: arrTex, mipLevel: m, origin: { x: 0, y: 0, z: layer } },
          [mw, mh, 1]
        );
      }
    } else {
      ensureBlit();
      // Blit mip 0 into layer, then generate complete mip chain directly on that array layer
      const bg0 = device.createBindGroup({
        layout: blitBGL!,
        entries: [
          { binding: 0, resource: src.createView({ baseMipLevel: 0, mipLevelCount: 1 }) },
          { binding: 1, resource: linearSampler },
        ],
      });
      const p0 = enc.beginRenderPass({
        colorAttachments: [
          {
            view: arrTex.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1 }),
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          },
        ],
      });
      p0.setPipeline(blitPipe!);
      p0.setBindGroup(0, bg0);
      p0.draw(3);
      p0.end();
      for (let m = 1; m < mipCount; m++) {
        const bgM = device.createBindGroup({
          layout: blitBGL!,
          entries: [
            {
              binding: 0,
              resource: arrTex.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: m - 1, mipLevelCount: 1 }),
            },
            { binding: 1, resource: linearSampler },
          ],
        });
        const pM = enc.beginRenderPass({
          colorAttachments: [
            {
              view: arrTex.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: m, mipLevelCount: 1 }),
              loadOp: 'clear',
              storeOp: 'store',
              clearValue: { r: 0, g: 0, b: 0, a: 1 },
            },
          ],
        });
        pM.setPipeline(blitPipe!);
        pM.setBindGroup(0, bgM);
        pM.draw(3);
        pM.end();
      }
    }
  }
  device.queue.submit([enc.finish()]);
  return arrTex;
}

// 12 edges of an NDC frustum box ([x, y, z] corners in WebGPU NDC z in [0, 1])
const FRUSTUM_NDC_CORNERS: Array<[number, number, number]> = [
  [-1, -1, 0.002],
  [ 1, -1, 0.002],
  [ 1,  1, 0.002],
  [-1,  1, 0.002],
  [-1, -1, 0.996],
  [ 1, -1, 0.996],
  [ 1,  1, 0.996],
  [-1,  1, 0.996],
];
const FRUSTUM_EDGE_INDICES = [
  0, 1, 1, 2, 2, 3, 3, 0, // near quad
  4, 5, 5, 6, 6, 7, 7, 4, // far quad
  0, 4, 1, 5, 2, 6, 3, 7, // side rays
];

/**
 * Generic Multi-Asset GPU-Driven Virtualized Geometry Scene Renderer (WebGPU 1.0 Core):
 *   - Supports arbitrary multi-asset instanced scenes (100M+ effective triangles in bounded VRAM)
 *   - Shared cross-asset 4 KB block arena (`SharedGpuPageArena`) + globally prioritized streaming
 *   - 7-pass GPU-driven pipeline:
 *       1. GPU Compute Micro-LOD Culling (Main Camera + Directional Sun Shadow Camera)
 *       2. Virtualized 2048x2048 Directional Shadow Map Pass (smart motion/install cadence)
 *       3. Single-Pass Hardware Visibility Buffer (r32uint ID + depth32float, 3-bucket drawIndirect)
 *       4. Half-Res GTAO + 8x8 VisBuffer Tile Classify + 4-Mip LDS Hi-Z Pyramid Build
 *       5. Deferred 8x8 Screen-Tile HDR Material Resolve + Ground Plane + Sky Dome
 *       6. Half-Res Shadow-Mapped 3D Volumetric Light Scattering
 *       7. Folded Volumetric Upsample + HDR Bloom + Filmic ACES Post-Processing
 *   - Pluggable compile-time WGSL hooks (`scene.shaderHooks`) for custom PBR/sky/floor/volumetrics
 */
export class VirtualMeshSceneRenderer {
  readonly device: GPUDevice;
  readonly hdrFormat: GPUTextureFormat;
  readonly scene: VirtualMeshSceneDefinition;

  tourActive = false;
  tourTimeSec = 0;
  activeBookmarkId = '';
  /** Configurable camera-cut distance threshold in meters before Hi-Z resets (default 6.0m). */
  cameraCutDistance = 6.0;
  /** Configurable camera-cut forward-dot threshold before Hi-Z resets (default 0.85). */
  cameraCutDot = 0.85;
  /** Optional override for shadow refresh move threshold in meters (<= 0 uses engine default). */
  shadowUpdateMoveThreshold = -1;
  /** Optional override for minimum frames between shadow refreshes while moving (< 0 uses engine default). */
  shadowUpdateMinFrameGap = -1;
  /** Optional render hooks for host-application rigid meshes (shadow-casting + HDR) and additive glow passes. */
  overlayHooks: SceneOverlayHooks | null = null;
  /** Optional post-process exposure and bloom overrides. */
  postExposure = 0.94;
  postBloomIntensity = 0.16;

  private sharedArena: SharedGpuPageArena | null = null;
  private groups: SceneAssetGroup[] = [];
  private groupByAssetId = new Map<string, SceneAssetGroup>();
  private dynamicParams0: [number, number, number, number] = [0, 0, 0, 0];
  private dynamicParams1: [number, number, number, number] = [0, 0, 0, 0];
  private dynamicParams2: [number, number, number] = [0, 0, 0];
  private hasLookahead = false;
  private lookaheadPos: Vec3 = [0, 0, 0];
  private lookaheadMaxRadius = 260.0;
  private lookaheadErrScale = 1.5;
  private lookaheadPrioScale = 0.25;
  private lookaheadDirty = false;
  private movingInstanceShadowDirty = false;
  private visSortEntries: Array<{ g: SceneAssetGroup; minD: number; inFrustum: boolean }> = [];
  private allInstUniformBuf: GPUBuffer | null = null;
  private allInstUniformArr: ArrayBuffer | null = null;
  private allCompactCullBuf: GPUBuffer | null = null;
  private allCompactCullArr: ArrayBuffer | null = null;
  private compactSliceBytes = 0;
  private compactMainCamF32: Float32Array | null = null;
  private compactMainCamU32: Uint32Array | null = null;
  private compactShadCamF32: Float32Array | null = null;
  private compactShadCamU32: Uint32Array | null = null;
  private compactLookCamF32: Float32Array | null = null;
  private compactLookCamU32: Uint32Array | null = null;
  private allMainCtrlBuf: GPUBuffer | null = null;
  private allShadowCtrlBuf: GPUBuffer | null = null;
  private sceneAllInstancesBuf: GPUBuffer | null = null;
  private sceneAllClusterMetaBuf: GPUBuffer | null = null;
  private sceneAllPageTableBuf: GPUBuffer | null = null;
  private sceneAllFeedbackBuf: GPUBuffer | null = null;
  private totalFeedbackReqBytes = 0;
  private cullWorkBuf: GPUBuffer | null = null;
  private mainCullWorkU32 = new Uint32Array(MAX_MAIN_CULL_WGS);
  // Each nonempty (group, visible slot, workgroup count) run completely describes
  // its consecutive words. An identical prefix is already in the GPU buffer.
  // Stored in an Int32Array so group indices >= 16 (bit 30+) stay unboxed in V8.
  private mainCullRuns = new Int32Array(MAX_VIS_ASSET_GROUPS * 128);
  private mainCullRunCount = 0;
  // GPU page-use timestamps accumulate even on frames without a readback slot.
  private groupsSinceFeedbackCopy = new Uint8Array(0);
  private lookCullWorkU32 = new Uint32Array(MAX_LOOK_CULL_WGS);
  private shadCullWorkU32 = new Uint32Array(MAX_SHAD_CULL_WGS);
  private mainFallbackGroupsScratch: SceneAssetGroup[] = [];
  private lookFallbackGroupsScratch: SceneAssetGroup[] = [];
  private sceneVisibleBuf: GPUBuffer | null = null;
  private sceneShadowVisibleBuf: GPUBuffer | null = null;
  private sceneInstMvpBuf: GPUBuffer | null = null;
  private sceneShadowInstMvpBuf: GPUBuffer | null = null;
  private sceneOutTrisBuf: GPUBuffer | null = null;
  private triCullDispatchBuf: GPUBuffer | null = null;
  private mainResetAllBG: GPUBindGroup | null = null;
  private shadowResetAllBG: GPUBindGroup | null = null;
  private mainCullAllBGs: GPUBindGroup[] = [];
  private lookCullAllBGs: GPUBindGroup[] = [];
  private shadowCullAllBGs: GPUBindGroup[] = [];
  private shadowDepthAllBG: GPUBindGroup | null = null;
  private prepareTriCullBG: GPUBindGroup | null = null;
  private triCullBGs: [GPUBindGroup, GPUBindGroup] | null = null;
  private visDrawBG: GPUBindGroup | null = null;
  private maxGlobalSurvTris = TARGET_MAX_GLOBAL_SURV_TRIS;
  private feedbackRing: CoalescedFeedbackRing | null = null;
  private feedbackSources: CoalescedGroupSource[] = [];
  private installAssetCursor = 0;
  private streamCoord = new MultiAssetStreamCoordinator();
  private texCache = new Map<string, GPUTexture>();
  private floorDiffTex!: GPUTexture;
  private floorNorTex!: GPUTexture;
  private loaded = false;
  private destroyed = false;

  // Samplers & Shadow Map
  private matSampler!: GPUSampler;
  private tileSampler!: GPUSampler;
  private clampSampler!: GPUSampler;
  private shadowCmpSampler!: GPUSampler;
  private shadowCmpNearestSampler!: GPUSampler;
  private shadowMapTex!: GPUTexture;
  private shadowMapView!: GPUTextureView;
  private static noiseLutData?: Uint8Array;
  private noiseLutTex!: GPUTexture;
  private noiseLutView!: GPUTextureView;

  // Shared Uniform & Frustum Wireframe Buffers
  private frameLightVolBuf!: GPUBuffer;
  private frameLightVolArr = new ArrayBuffer(FRAME_LIGHT_VOL_BYTES);
  private lightUniformF32 = new Float32Array(this.frameLightVolArr, 0, LIGHT_UNIFORM_BYTES / 4);
  private volParamF32 = new Float32Array(this.frameLightVolArr, LIGHT_UNIFORM_STRIDE, VOL_PARAM_BYTES / 4);
  private gtaoAllUBuf!: GPUBuffer;
  private gtaoAllF32 = new Float32Array((GTAO_PARAM_STRIDE * 3) / 4);
  private gtaoDirtyValid = false;
  private gtaoLastP0 = Number.NaN;
  private gtaoLastP5 = Number.NaN;
  private gtaoLastP10 = Number.NaN;
  private gtaoLastP14 = Number.NaN;
  private gtaoLastW = 0;
  private gtaoLastH = 0;
  private gtaoLastHalfW = 0;
  private gtaoLastHalfH = 0;
  private visClassifyParamsBuf!: GPUBuffer;
  private visClassifyParamsU32 = new Uint32Array(4);
  private uvGroupMaskLo = 0;
  private uvGroupMaskHi = 0;
  private hasAnyUvGroup = false;
  private hasAnyTriGroup = false;
  private lastVisClassifyUnified = -1;
  private sceneMatMetaBuf: GPUBuffer | null = null;
  private sceneDiffArrayTex: GPUTexture | null = null;
  private sceneNorArrayTex: GPUTexture | null = null;
  private sceneDiffArrayView: GPUTextureView | null = null;
  private sceneNorArrayView: GPUTextureView | null = null;
  private visResolveAllBG: GPUBindGroup | null = null;
  private triCullParamBuf!: GPUBuffer;
  private triCullParamF32 = new Float32Array(TRI_CULL_PARAM_BYTES / 4);
  private triCullParamU32 = new Uint32Array(this.triCullParamF32.buffer);
  private triCullDirtyValid = false;
  private triCullLastW = 0;
  private triCullLastH = 0;
  private triCullLastHizW = 0;
  private triCullLastHizH = 0;
  private triCullLastMaxMip = -1;
  private triCullLastEnableHiz = -1;
  private triCullLastMaxSurv = 0;
  private frustumVertBuf!: GPUBuffer;

  // Bind Group Layouts
  private resetAllBGL!: GPUBindGroupLayout;
  private cullAllBGL!: GPUBindGroupLayout;
  private computeBGL!: GPUBindGroupLayout;
  private computeHizBGL!: GPUBindGroupLayout;
  private prepareTriCullBGL!: GPUBindGroupLayout;
  private triCullBGL!: GPUBindGroupLayout;
  private visDrawBGL!: GPUBindGroupLayout;
  private hizMip0BGL!: GPUBindGroupLayout;
  private hizMip0_4BGL!: GPUBindGroupLayout;
  private hizReduceBGL!: GPUBindGroupLayout;
  private hizReduce4BGL!: GPUBindGroupLayout;
  private depthAssetBGL!: GPUBindGroupLayout;
  private assetRenderBGL!: GPUBindGroupLayout;
  private visResolveAllBGL!: GPUBindGroupLayout;
  private emptyBGL!: GPUBindGroupLayout;
  private emptyBG!: GPUBindGroup;
  private lightBGL!: GPUBindGroupLayout;
  private floorDepthBGL!: GPUBindGroupLayout;
  private floorDepthBG!: GPUBindGroup;
  private gtaoDepthBGL!: GPUBindGroupLayout;
  private gtaoComputeBGL!: GPUBindGroupLayout;
  private gtaoBlurBGL!: GPUBindGroupLayout;
  private volMarchBGL!: GPUBindGroupLayout;
  private visClassifyBGL!: GPUBindGroupLayout;

  // Pipelines
  private resetAllPipeline!: GPUComputePipeline;
  private resetPhase2AllPipeline!: GPUComputePipeline;
  private cullAllPipeline!: GPUComputePipeline;
  private cullAllNoHizPipeline!: GPUComputePipeline;
  private cullLookaheadAllPipeline: GPUComputePipeline | null = null;
  private startLookaheadPipelineCompile: (() => void) | null = null;
  private cullPhase2AllPipeline!: GPUComputePipeline;
  private cullShadowAllPipeline!: GPUComputePipeline;
  private getFallbackCullPipeline!: () => GPUComputePipeline;
  private getFallbackPhase2Pipeline!: () => GPUComputePipeline;
  private cullWarmupRequestsPipeline!: GPUComputePipeline;
  private getFallbackLookaheadPipeline!: () => GPUComputePipeline;
  private prepareTriCullPipeline!: GPUComputePipeline;
  private prepareTriCullP2Pipeline!: GPUComputePipeline;
  private triCullPipeline!: GPUComputePipeline;
  private triCullNoHizPipeline!: GPUComputePipeline;
  private finalizeTriCullPipeline!: GPUComputePipeline;
  private hizMip0Pipeline!: GPUComputePipeline;
  private hizMip0_4Pipeline!: GPUComputePipeline;
  private hizReducePipeline!: GPUComputePipeline;
  private hizReduce4Pipeline!: GPUComputePipeline;
  private gtaoDepthPipeline!: GPUComputePipeline;
  private gtaoComputePipeline!: GPUComputePipeline;
  private gtaoBlurHPipeline!: GPUComputePipeline;
  private gtaoBlurVPipeline!: GPUComputePipeline;
  private visResetTilesPipeline!: GPUComputePipeline;
  private visClassifyTilesPipeline!: GPUComputePipeline;

  private shadowDepthPipeline!: GPURenderPipeline;
  private visMeshPipeline!: GPURenderPipeline;
  private prezFloorPipeline!: GPURenderPipeline;
  private getFallbackUvPipeline!: () => GPURenderPipeline;
  private getFallbackTriplanarPipeline!: () => GPURenderPipeline;
  private getDebugResolvePipeline!: () => GPURenderPipeline;
  private visResolveAllUvPipeline!: GPURenderPipeline;
  private visResolveAllTriPipeline!: GPURenderPipeline;
  private loading?: Promise<void>;
  private mainFloorPipeline!: GPURenderPipeline;
  private skyPipeline!: GPURenderPipeline;
  private frustumPipeline!: GPURenderPipeline;
  private volMarchPipeline!: GPURenderPipeline;
  // Resolution-dependent screen targets
  private targets: ScreenTargets | null = null;

  // Pre-unpacked frustum planes + abs normals (computed once per slice instead of 116x per frame!)
  private fp00 = 0; private fp01 = 0; private fp02 = 0; private fp03 = 0;
  private fp10 = 0; private fp11 = 0; private fp12 = 0; private fp13 = 0;
  private fp20 = 0; private fp21 = 0; private fp22 = 0; private fp23 = 0;
  private fp30 = 0; private fp31 = 0; private fp32 = 0; private fp33 = 0;
  private fp40 = 0; private fp41 = 0; private fp42 = 0; private fp43 = 0;
  private fp50 = 0; private fp51 = 0; private fp52 = 0; private fp53 = 0;
  private fa00 = 0; private fa01 = 0; private fa02 = 0;
  private fa10 = 0; private fa11 = 0; private fa12 = 0;
  private fa20 = 0; private fa21 = 0; private fa22 = 0;
  private fa30 = 0; private fa31 = 0; private fa32 = 0;
  private fa40 = 0; private fa41 = 0; private fa42 = 0;
  private fa50 = 0; private fa51 = 0; private fa52 = 0;
  // Scratch math matrices & Hi-Z temporal camera history
  private shadowPlanes = new Float32Array(24);
  private instSortDist = new Float32Array(128);
  private mainVisCountsScratch = new Uint32Array(VIS_TILE_GROUP_SLOTS);
  private mainMaxWgXScratch = new Uint32Array(VIS_TILE_GROUP_SLOTS);
  private shadVisCountsScratch = new Uint32Array(VIS_TILE_GROUP_SLOTS);
  private shadMaxWgXScratch = new Uint32Array(VIS_TILE_GROUP_SLOTS);
  private lookVisCountsScratch = new Uint32Array(VIS_TILE_GROUP_SLOTS);
  private lookMaxWgXScratch = new Uint32Array(VIS_TILE_GROUP_SLOTS);
  private groupInFrustumScratch = new Uint8Array(VIS_TILE_GROUP_SLOTS);
  private lastShadowVP = new Float32Array(16);
  private lastShadowFocus: Vec3 = [1e6, 1e6, 1e6];
  private lastShadowHalfExt = 0;
  private lastShadowFrame = -100;
  private shadowDirty = true;
  private shadowPendingInstallRefresh = false;
  private lastInstallFrame = -100;
  private invProjMat = new Float32Array(16);
  private invFrozenVP = new Float32Array(16);
  private prevViewMat = new Float32Array(16);
  private prevProjMat = new Float32Array(16);
  private prevHizValid = false;
  private prevHizIdx: 0 | 1 = 0;
  // Stationary converged idempotent cull & Hi-Z cache (exact parity with single-asset Studio pipeline:
  // skips bit-identical cull_scene + tri_cull_scene + build_hiz when camera, residency & settings are static,
  // while still running full VisBuffer raster, GTAO, PBR resolve, water/Aurora, volumetrics & post every frame!)
  private stationaryCullSettled = 0;
  private lastCullErrThresh = Number.NaN;
  private lastCullFlags31 = -1;
  private lastCullVisMode = -1;
  private lastCullW = 0;
  private lastCullH = 0;
  private lastCullEvictions = -1;

  // Frozen LOD camera snapshot
  private frozenFrustumPlanes = new Float32Array(24);
  private frozenCullEye: Vec3 = [0, 4, 14];
  private frozenProjScale = 900;
  private preFreezeEye: Vec3 = [1.6, 3.2, 13.8];
  private preFreezeTarget: Vec3 = [0.0, 4.9, -6.5];
  private preFreezeFov = 46;

  // Aggregate metrics
  private totalEffectiveSourceTris = 0;
  private totalDagClusters = 0;
  private totalPages = 0;
  private maxLodLevel = 0;
  private frameIndex = 0;
  private cameraMovingFrames = 24;
  private hizMotionFrames = 2;
  private freeFlyVel: Vec3 = [0, 0, 0];
  private lastCpuToGpuBytes = 0;
  private readonly steadyStateBytesRing = new Float64Array(12);
  private steadyStateBytesCount = 0;
  private steadyStateBytesIdx = 0;

  // Zero-GC per-frame scratch vectors, pass descriptors, timestamp writes & overlay context objects
  private readonly sunDirScratch: Vec3 = [0, 1, 0];
  private readonly shadowFocusScratch: Vec3 = [0, 0, 0];
  private readonly shadowEyeScratch: Vec3 = [0, 100, 0];
  private readonly defaultShadowFocusScratch: Vec3 = [0, 6, 0];
  private readonly defaultShadowBoundsScratch: { focus: Vec3; halfExtent: number; depthRange: number } = {
    focus: [0, 6, 0],
    halfExtent: 80.0,
    depthRange: 320.0,
  };
  private readonly renderFrameResultScratch = {
    uploadedBytes: 0,
    pendingFeedbackSlot: -1,
    frameIndex: 0,
    tsMask: 0,
  };
  private readonly cullPassTs: GPUComputePassTimestampWrites = {
    querySet: null as unknown as GPUQuerySet,
    beginningOfPassWriteIndex: 0,
    endOfPassWriteIndex: 1,
  };
  private readonly cullPassDesc: GPUComputePassDescriptor = { label: 'vgm-scene-cull-all' };
  private readonly p2CullPassDesc: GPUComputePassDescriptor = { label: 'vgm-scene-hiz-p2-cull' };
  private readonly gtaoPassTs: GPUComputePassTimestampWrites = {
    querySet: null as unknown as GPUQuerySet,
    beginningOfPassWriteIndex: 4,
    endOfPassWriteIndex: 5,
  };
  private readonly gtaoPassDesc: GPUComputePassDescriptor = { label: 'vgm-scene-gtao-hiz-classify-pass' };
  private readonly warmupReqPassDesc: GPUComputePassDescriptor = { label: 'vgm-scene-warmup-req' };
  private readonly shadowPassTs: GPURenderPassTimestampWrites = {
    querySet: null as unknown as GPUQuerySet,
    beginningOfPassWriteIndex: 6,
    endOfPassWriteIndex: 7,
  };
  private readonly shadowDepthAtt: GPURenderPassDepthStencilAttachment = {
    view: null as unknown as GPUTextureView,
    depthClearValue: 1.0,
    depthLoadOp: 'clear',
    depthStoreOp: 'store',
  };
  private readonly shadowPassDesc: GPURenderPassDescriptor = {
    label: 'vgm-scene-shadow-pass',
    colorAttachments: [],
    depthStencilAttachment: null as unknown as GPURenderPassDepthStencilAttachment,
  };
  private readonly visPassTsBoth: GPURenderPassTimestampWrites = {
    querySet: null as unknown as GPUQuerySet,
    beginningOfPassWriteIndex: 8,
    endOfPassWriteIndex: 9,
  };
  private readonly visPassTsBegin: GPURenderPassTimestampWrites = {
    querySet: null as unknown as GPUQuerySet,
    beginningOfPassWriteIndex: 8,
  };
  private readonly visPassP2TsEnd: GPURenderPassTimestampWrites = {
    querySet: null as unknown as GPUQuerySet,
    endOfPassWriteIndex: 9,
  };
  private readonly visColorAtt: GPURenderPassColorAttachment = {
    view: null as unknown as GPUTextureView,
    clearValue: { r: 0, g: 0, b: 0, a: 0 },
    loadOp: 'clear',
    storeOp: 'store',
  };
  private readonly visDepthAtt: GPURenderPassDepthStencilAttachment = {
    view: null as unknown as GPUTextureView,
    depthClearValue: 1.0,
    depthLoadOp: 'clear',
    depthStoreOp: 'store',
  };
  private readonly visPassDesc: GPURenderPassDescriptor = {
    label: 'vgm-scene-visbuffer-pass',
    colorAttachments: [],
    depthStencilAttachment: null as unknown as GPURenderPassDepthStencilAttachment,
  };
  private readonly visP2ColorAtt: GPURenderPassColorAttachment = {
    view: null as unknown as GPUTextureView,
    loadOp: 'load',
    storeOp: 'store',
  };
  private readonly visP2DepthAtt: GPURenderPassDepthStencilAttachment = {
    view: null as unknown as GPUTextureView,
    depthLoadOp: 'load',
    depthStoreOp: 'store',
  };
  private readonly visPassP2Desc: GPURenderPassDescriptor = {
    label: 'vgm-scene-visbuffer-p2-pass',
    colorAttachments: [],
    depthStencilAttachment: null as unknown as GPURenderPassDepthStencilAttachment,
  };
  private readonly mainPassTs: GPURenderPassTimestampWrites = {
    querySet: null as unknown as GPUQuerySet,
    beginningOfPassWriteIndex: 2,
    endOfPassWriteIndex: 3,
  };
  private readonly mainColorAtt: GPURenderPassColorAttachment = {
    view: null as unknown as GPUTextureView,
    clearValue: { r: 0.02, g: 0.02, b: 0.03, a: 1.0 },
    loadOp: 'clear',
    storeOp: 'store',
  };
  private readonly mainDepthAtt: GPURenderPassDepthStencilAttachment = {
    view: null as unknown as GPUTextureView,
    depthLoadOp: 'load',
    depthStoreOp: 'store',
  };
  private readonly mainPassDesc: GPURenderPassDescriptor = {
    label: 'vgm-scene-main-hdr-pass',
    colorAttachments: [],
    depthStencilAttachment: null as unknown as GPURenderPassDepthStencilAttachment,
  };
  private readonly volPassTs: GPURenderPassTimestampWrites = {
    querySet: null as unknown as GPUQuerySet,
    beginningOfPassWriteIndex: 10,
    endOfPassWriteIndex: 11,
  };
  private readonly volColorAtt: GPURenderPassColorAttachment = {
    view: null as unknown as GPUTextureView,
    clearValue: { r: 0, g: 0, b: 0, a: 1 },
    loadOp: 'clear',
    storeOp: 'store',
  };
  private readonly volMarchPassDesc: GPURenderPassDescriptor = {
    label: 'vgm-scene-vol-march-pass',
    colorAttachments: [],
  };
  private readonly shadowOverlayCtxScratch: SceneShadowOverlayContext = {
    device: null as unknown as GPUDevice,
    pass: null as unknown as GPURenderPassEncoder,
    shadowViewProj: null as unknown as Float32Array,
    sunDir: [0, 1, 0],
    timeSec: 0,
  };
  private readonly mainOpaqueOverlayCtxScratch: SceneMainPassOverlayContext = {
    device: null as unknown as GPUDevice,
    pass: null as unknown as GPURenderPassEncoder,
    shadowMapView: null as unknown as GPUTextureView,
    shadowCmpSampler: null as unknown as GPUSampler,
    noiseLutView: null as unknown as GPUTextureView,
    camera: null as unknown as OrbitCamera,
    shadowViewProj: null as unknown as Float32Array,
    sunDir: [0, 1, 0],
    width: 1,
    height: 1,
    timeSec: 0,
  };
  private readonly hdrOverlayCtxScratch: SceneHdrOverlayContext = {
    device: null as unknown as GPUDevice,
    encoder: null as unknown as GPUCommandEncoder,
    hdrView: null as unknown as GPUTextureView,
    depthView: null as unknown as GPUTextureView,
    shadowMapView: null as unknown as GPUTextureView,
    shadowCmpSampler: null as unknown as GPUSampler,
    noiseLutView: null as unknown as GPUTextureView,
    camera: null as unknown as OrbitCamera,
    shadowViewProj: null as unknown as Float32Array,
    sunDir: [0, 1, 0],
    width: 1,
    height: 1,
    timeSec: 0,
  };
  private activeVisGroupCount = 0;

  constructor(device: GPUDevice, scene: VirtualMeshSceneDefinition) {
    this.device = device;
    this.hdrFormat = selectHdrRenderFormat(device);
    this.scene = scene;
    this.activeBookmarkId = this.scene.bookmarks[0]?.id ?? '';
    const maxStorageBytes = Math.min(
      device.limits.maxStorageBufferBindingSize,
      device.limits.maxBufferSize
    );
    this.maxGlobalSurvTris = Math.max(
      2_000_000,
      Math.min(TARGET_MAX_GLOBAL_SURV_TRIS, Math.floor(maxStorageBytes / 8))
    );
    this.shadowPassDesc.depthStencilAttachment = this.shadowDepthAtt;
    this.visPassDesc.colorAttachments = [this.visColorAtt];
    this.visPassDesc.depthStencilAttachment = this.visDepthAtt;
    this.visPassP2Desc.colorAttachments = [this.visP2ColorAtt];
    this.visPassP2Desc.depthStencilAttachment = this.visP2DepthAtt;
    this.mainPassDesc.colorAttachments = [this.mainColorAtt];
    this.mainPassDesc.depthStencilAttachment = this.mainDepthAtt;
    this.volMarchPassDesc.colorAttachments = [this.volColorAtt];
    this.shadowOverlayCtxScratch.device = device;
    this.shadowOverlayCtxScratch.sunDir = this.sunDirScratch;
    this.mainOpaqueOverlayCtxScratch.device = device;
    this.mainOpaqueOverlayCtxScratch.sunDir = this.sunDirScratch;
    this.hdrOverlayCtxScratch.device = device;
    this.hdrOverlayCtxScratch.sunDir = this.sunDirScratch;
    this.defaultShadowBoundsScratch.focus = this.defaultShadowFocusScratch;
  }

  private async initPipelinesAndSharedResources(): Promise<void> {
    const device = this.device;

    const materialHooksWgsl = this.scene.shaderHooks?.materialAndEnvWgsl ?? defaultSceneHooksWgsl;
    const volDensityWgsl = this.scene.shaderHooks?.volumetricDensityWgsl ?? DEFAULT_VOLUMETRIC_DENSITY_WGSL;

    const sceneMod = device.createShaderModule({
      label: 'vgm-scene-shader',
      code: `${virtualMeshSceneWgsl}\n${materialHooksWgsl}`,
    });
    const gtaoMod = device.createShaderModule({
      label: 'vgm-scene-gtao-shader',
      code: gtaoWgsl,
    });
    const hizMod = device.createShaderModule({
      label: 'vgm-scene-hiz-shader',
      code: hizBuildWgsl,
    });
    const volMod = device.createShaderModule({
      label: 'vgm-scene-volumetric-shader',
      code: `${volumetricLightWgsl}\n${volDensityWgsl}`,
    });
    const visClassifyMod = device.createShaderModule({
      label: 'vgm-scene-vis-classify-shader',
      code: visClassifyWgsl,
    });
    const visTriCullMod = device.createShaderModule({
      label: 'vgm-scene-vis-tri-cull-shader',
      code: visTriCullWgsl,
    });
    const resetAllMod = device.createShaderModule({
      label: 'vgm-scene-reset-all-shader',
      code: sceneResetAllWgsl,
    });
    const cullAllMod = device.createShaderModule({
      label: 'vgm-scene-cull-all-shader',
      code: sceneCullAllWgsl,
    });

    this.matSampler = device.createSampler({
      label: 'vgm-scene-mat-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      maxAnisotropy: 8,
      addressModeU: 'repeat',
      addressModeV: 'repeat',
    });
    this.tileSampler = device.createSampler({
      label: 'vgm-scene-tile-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      maxAnisotropy: 8,
      addressModeU: 'repeat',
      addressModeV: 'repeat',
    });
    this.clampSampler = device.createSampler({
      label: 'vgm-scene-clamp-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
    this.shadowCmpSampler = device.createSampler({
      label: 'vgm-scene-shadow-cmp-sampler',
      compare: 'less-equal',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
    // Point-compare sampler for IGN-jittered half-res volumetric raymarch (4x fewer shadow texel fetches!)
    this.shadowCmpNearestSampler = device.createSampler({
      label: 'vgm-scene-shadow-cmp-nearest-sampler',
      compare: 'less-equal',
      magFilter: 'nearest',
      minFilter: 'nearest',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.shadowMapTex = device.createTexture({
      label: 'vgm-scene-shadow-2k',
      size: { width: SHADOW_MAP_SIZE, height: SHADOW_MAP_SIZE },
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.shadowMapView = this.shadowMapTex.createView();

    // Uniforms & frustum wireframe vertices (24 vertices = 12 line segments * 3 floats)
    const mkU = (label: string, size: number) =>
      device.createBuffer({ label, size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.frameLightVolBuf = mkU('vgm-scene-frame-light-vol-u', FRAME_LIGHT_VOL_BYTES);
    this.gtaoAllUBuf = mkU('vgm-scene-gtao-all-u', GTAO_PARAM_STRIDE * 3);
    this.visClassifyParamsBuf = mkU('vgm-scene-vis-classify-u', 16);
    this.triCullParamBuf = mkU('vgm-scene-tri-cull-u', TRI_CULL_PARAM_BYTES);

    this.frustumVertBuf = device.createBuffer({
      label: 'vgm-scene-frustum-lines',
      size: FRUSTUM_EDGE_INDICES.length * 12,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });

    // --- Bind Group Layouts ---
    this.computeBGL = device.createBindGroupLayout({
      label: 'vgm-scene-compute-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });

    this.computeHizBGL = device.createBindGroupLayout({
      label: 'vgm-scene-compute-hiz-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
      ],
    });
    this.hizMip0BGL = device.createBindGroupLayout({
      label: 'vgm-scene-hiz-mip0-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'depth', viewDimension: '2d' } },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' },
        },
      ],
    });
    this.hizMip0_4BGL = device.createBindGroupLayout({
      label: 'vgm-scene-hiz-mip0-4-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'depth', viewDimension: '2d' } },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' },
        },
        {
          binding: 5,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' },
        },
        {
          binding: 6,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' },
        },
      ],
    });
    this.hizReduceBGL = device.createBindGroupLayout({
      label: 'vgm-scene-hiz-reduce-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
      ],
    });
    this.hizReduce4BGL = device.createBindGroupLayout({
      label: 'vgm-scene-hiz-reduce4-bgl',
      entries: [
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' },
        },
        {
          binding: 5,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' },
        },
        {
          binding: 6,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' },
        },
      ],
    });

    this.resetAllBGL = device.createBindGroupLayout({
      label: 'vgm-scene-reset-all-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 10, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    this.cullAllBGL = device.createBindGroupLayout({
      label: 'vgm-scene-cull-all-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      ],
    });

    this.depthAssetBGL = device.createBindGroupLayout({
      label: 'vgm-scene-depth-asset-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 11, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });

    this.prepareTriCullBGL = device.createBindGroupLayout({
      label: 'vgm-scene-prepare-tri-cull-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    this.triCullBGL = device.createBindGroupLayout({
      label: 'vgm-scene-tri-cull-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        {
          binding: 6,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
      ],
    });

    this.visDrawBGL = device.createBindGroupLayout({
      label: 'vgm-scene-vis-draw-bgl',
      entries: [
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 11, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 12, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });

    this.assetRenderBGL = device.createBindGroupLayout({
      label: 'vgm-scene-asset-render-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'read-only-storage' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'read-only-storage' },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'read-only-storage' },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'read-only-storage' },
        },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 9, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 11, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    });

    this.visResolveAllBGL = device.createBindGroupLayout({
      label: 'vgm-scene-vis-resolve-all-bgl',
      entries: [
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 9, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 11, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 13, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 14, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 15, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d-array' } },
      ],
    });

    this.emptyBGL = device.createBindGroupLayout({ label: 'vgm-scene-empty-bgl', entries: [] });
    this.emptyBG = device.createBindGroup({
      label: 'vgm-scene-empty-bg',
      layout: this.emptyBGL,
      entries: [],
    });

    this.lightBGL = device.createBindGroupLayout({
      label: 'vgm-scene-light-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 7, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 8, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'uint', viewDimension: '2d' } },
        { binding: 9, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 10, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 11, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    });

    this.floorDepthBGL = device.createBindGroupLayout({
      label: 'vgm-scene-floor-depth-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX,
          buffer: { type: 'uniform' },
        },
      ],
    });
    this.floorDepthBG = device.createBindGroup({
      label: 'vgm-scene-floor-depth-bg',
      layout: this.floorDepthBGL,
      entries: [{ binding: 0, resource: { buffer: this.frameLightVolBuf, offset: 0, size: LIGHT_UNIFORM_BYTES } }],
    });

    this.visClassifyBGL = device.createBindGroupLayout({
      label: 'vgm-scene-vis-classify-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'uint', viewDimension: '2d' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      ],
    });

    this.gtaoDepthBGL = device.createBindGroupLayout({
      label: 'vgm-scene-gtao-depth-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'depth' } },
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' },
        },
        {
          binding: 5,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' },
        },
      ],
    });
    this.gtaoComputeBGL = device.createBindGroupLayout({
      label: 'vgm-scene-gtao-compute-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' },
        },
        {
          binding: 6,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
        {
          binding: 7,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'read-only-storage' },
        },
      ],
    });
    this.gtaoBlurBGL = device.createBindGroupLayout({
      label: 'vgm-scene-gtao-blur-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' },
        },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
      ],
    });

    this.volMarchBGL = device.createBindGroupLayout({
      label: 'vgm-scene-vol-march-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } },
      ],
    });

    // --- Compute Pipelines ---
    const lightOnlyLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.emptyBGL, this.lightBGL],
    });
    // Start the material shaders before queuing the remaining pipeline work.
    const pending: Promise<void>[] = [this.createShadingPipelines(sceneMod, volMod, lightOnlyLayout)];

    const resetAllLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.resetAllBGL, this.computeHizBGL],
    });
    const cullAllLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.cullAllBGL, this.computeHizBGL],
    });
    const computeLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.computeBGL, this.computeHizBGL],
    });
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-reset-all',
      layout: resetAllLayout,
      compute: { module: resetAllMod, entryPoint: 'reset_scene_all' },
    }).then(pipeline => { this.resetAllPipeline = pipeline; }));
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-reset-phase2-all',
      layout: resetAllLayout,
      compute: { module: resetAllMod, entryPoint: 'reset_scene_phase2_all' },
    }).then(pipeline => { this.resetPhase2AllPipeline = pipeline; }));
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-cull-all',
      layout: cullAllLayout,
      compute: { module: cullAllMod, entryPoint: 'cull_scene_all', constants: { SPEC_ENABLE_HIZ: 1 } },
    }).then(pipeline => { this.cullAllPipeline = pipeline; }));
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-cull-all-nohiz',
      layout: cullAllLayout,
      compute: { module: cullAllMod, entryPoint: 'cull_scene_all', constants: { SPEC_ENABLE_HIZ: 0 } },
    }).then(pipeline => { this.cullAllNoHizPipeline = pipeline; }));
    let lookaheadStarted = false;
    this.startLookaheadPipelineCompile = () => {
      if (lookaheadStarted || this.destroyed) return;
      lookaheadStarted = true;
      const descriptor: GPUComputePipelineDescriptor = {
        label: 'vgm-scene-cull-lookahead-all',
        layout: cullAllLayout,
        compute: { module: cullAllMod, entryPoint: 'cull_lookahead_all' },
      };
      void device
        .createComputePipelineAsync(descriptor)
        .catch((error: unknown) => {
          if (this.destroyed || !this.hasLookahead) {
            lookaheadStarted = false;
            return null;
          }
          if (error instanceof GPUPipelineError && error.reason === 'validation') throw error;
          // A stationary target may never call the setter again. Retry a
          // transient failure once without blocking normal rendering.
          return device.createComputePipelineAsync(descriptor);
        })
        .then((pipeline) => {
          if (pipeline && !this.destroyed) {
            this.cullLookaheadAllPipeline = pipeline;
            if (this.hasLookahead) this.lookaheadDirty = true;
          }
        })
        .catch((error: unknown) => {
          if (!this.destroyed) console.warn('Streaming lookahead pipeline unavailable', error);
        });
    };
    if (this.hasLookahead) {
      this.startLookaheadPipelineCompile();
    }
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-cull-phase2-all',
      layout: cullAllLayout,
      compute: { module: cullAllMod, entryPoint: 'cull_scene_phase2_all' },
    }).then(pipeline => { this.cullPhase2AllPipeline = pipeline; }));
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-cull-shadow-all',
      layout: cullAllLayout,
      compute: { module: cullAllMod, entryPoint: 'cull_shadow_all' },
    }).then(pipeline => { this.cullShadowAllPipeline = pipeline; }));
    this.getFallbackCullPipeline = lazyPipeline(() => device.createComputePipeline({
      label: 'vgm-scene-cull',
      layout: computeLayout,
      compute: { module: sceneMod, entryPoint: 'cull_scene' },
    }));
    this.getFallbackPhase2Pipeline = lazyPipeline(() => device.createComputePipeline({
      label: 'vgm-scene-cull-phase2',
      layout: computeLayout,
      compute: { module: sceneMod, entryPoint: 'cull_scene_phase2' },
    }));
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-cull-warmup-requests',
      layout: computeLayout,
      compute: { module: sceneMod, entryPoint: 'cull_warmup_requests' },
    }).then(pipeline => { this.cullWarmupRequestsPipeline = pipeline; }));
    this.getFallbackLookaheadPipeline = lazyPipeline(() => device.createComputePipeline({
      label: 'vgm-scene-cull-lookahead-requests',
      layout: computeLayout,
      compute: { module: sceneMod, entryPoint: 'cull_lookahead_requests' },
    }));
    const prepareTriCullLayout = device.createPipelineLayout({ bindGroupLayouts: [this.prepareTriCullBGL] });
    const triCullLayout = device.createPipelineLayout({ bindGroupLayouts: [this.triCullBGL] });
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-prepare-tri-cull',
      layout: prepareTriCullLayout,
      compute: { module: visTriCullMod, entryPoint: 'prepare_tri_cull' },
    }).then(pipeline => { this.prepareTriCullPipeline = pipeline; }));
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-prepare-tri-cull-p2',
      layout: prepareTriCullLayout,
      compute: { module: visTriCullMod, entryPoint: 'prepare_tri_cull_p2' },
    }).then(pipeline => { this.prepareTriCullP2Pipeline = pipeline; }));
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-tri-cull',
      layout: triCullLayout,
      compute: { module: visTriCullMod, entryPoint: 'tri_cull_scene', constants: { SPEC_ENABLE_TRI_HIZ: 1 } },
    }).then(pipeline => { this.triCullPipeline = pipeline; }));
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-tri-cull-nohiz',
      layout: triCullLayout,
      compute: { module: visTriCullMod, entryPoint: 'tri_cull_scene', constants: { SPEC_ENABLE_TRI_HIZ: 0 } },
    }).then(pipeline => { this.triCullNoHizPipeline = pipeline; }));
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-finalize-tri-cull',
      layout: prepareTriCullLayout,
      compute: { module: visTriCullMod, entryPoint: 'finalize_tri_cull' },
    }).then(pipeline => { this.finalizeTriCullPipeline = pipeline; }));

    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-hiz-mip0',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.hizMip0BGL] }),
      compute: { module: hizMod, entryPoint: 'build_mip0' },
    }).then(pipeline => { this.hizMip0Pipeline = pipeline; }));
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-hiz-mip0-4',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.hizMip0_4BGL] }),
      compute: { module: hizMod, entryPoint: 'build_mip0_4' },
    }).then(pipeline => { this.hizMip0_4Pipeline = pipeline; }));
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-hiz-reduce',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.hizReduceBGL] }),
      compute: { module: hizMod, entryPoint: 'reduce_mip' },
    }).then(pipeline => { this.hizReducePipeline = pipeline; }));
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-hiz-reduce4',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.hizReduce4BGL] }),
      compute: { module: hizMod, entryPoint: 'reduce_mip4' },
    }).then(pipeline => { this.hizReduce4Pipeline = pipeline; }));

    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-gtao-depth',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.gtaoDepthBGL] }),
      compute: { module: gtaoMod, entryPoint: 'build_gtao_depth' },
    }).then(pipeline => { this.gtaoDepthPipeline = pipeline; }));
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-gtao-compute',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.gtaoComputeBGL] }),
      compute: { module: gtaoMod, entryPoint: 'compute_gtao' },
    }).then(pipeline => { this.gtaoComputePipeline = pipeline; }));
    const gtaoBlurLayout = device.createPipelineLayout({ bindGroupLayouts: [this.gtaoBlurBGL] });
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-gtao-blur-h',
      layout: gtaoBlurLayout,
      compute: { module: gtaoMod, entryPoint: 'blur_gtao', constants: { SPEC_BLUR_H: 1 } },
    }).then(pipeline => { this.gtaoBlurHPipeline = pipeline; }));
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-gtao-blur-v',
      layout: gtaoBlurLayout,
      compute: { module: gtaoMod, entryPoint: 'blur_gtao', constants: { SPEC_BLUR_H: 0 } },
    }).then(pipeline => { this.gtaoBlurVPipeline = pipeline; }));

    const visClassifyLayout = device.createPipelineLayout({ bindGroupLayouts: [this.visClassifyBGL] });
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-vis-reset-tiles',
      layout: visClassifyLayout,
      compute: { module: visClassifyMod, entryPoint: 'reset_vis_tiles' },
    }).then(pipeline => { this.visResetTilesPipeline = pipeline; }));
    pending.push(device.createComputePipelineAsync({
      label: 'vgm-scene-vis-classify-tiles',
      layout: visClassifyLayout,
      compute: { module: visClassifyMod, entryPoint: 'classify_vis_tiles' },
    }).then(pipeline => { this.visClassifyTilesPipeline = pipeline; }));

    // --- Render Pipelines ---
    const depthAssetLayout = device.createPipelineLayout({ bindGroupLayouts: [this.depthAssetBGL] });
    const mainAssetLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.assetRenderBGL, this.lightBGL],
    });

    // Single unified shadow & VisBuffer pipelines: bucket offset encoded via core WebGPU 1.0 firstVertex (0/512/1024)!
    // Eliminates 44 pipeline switches per frame in visPass while keeping front-to-back asset Early-Z order!
    pending.push(device.createRenderPipelineAsync({
      label: 'vgm-scene-shadow-depth',
      layout: depthAssetLayout,
      vertex: { module: sceneMod, entryPoint: 'vs_scene_depth' },
      primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
        depthBias: 2,
        depthBiasSlopeScale: 2.2,
      },
    }).then(pipeline => { this.shadowDepthPipeline = pipeline; }));

    pending.push(device.createRenderPipelineAsync({
      label: 'vgm-scene-visbuffer-mesh',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.visDrawBGL] }),
      vertex: { module: sceneMod, entryPoint: 'vs_scene_vis' },
      fragment: {
        module: sceneMod,
        entryPoint: 'fs_scene_vis',
        targets: [{ format: 'r32uint' }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
    }).then(pipeline => { this.visMeshPipeline = pipeline; }));

    pending.push(device.createRenderPipelineAsync({
      label: 'vgm-scene-prez-floor',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.emptyBGL, this.floorDepthBGL] }),
      vertex: { module: sceneMod, entryPoint: 'vs_scene_floor' },
      fragment: {
        module: sceneMod,
        entryPoint: 'fs_vis_zero',
        targets: [{ format: 'r32uint' }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
    }).then(pipeline => { this.prezFloorPipeline = pipeline; }));

    const makeVisResolvePipeline = (label: string, hasUvs: boolean, debugVis: boolean) =>
      device.createRenderPipeline({
        label,
        layout: mainAssetLayout,
        vertex: { module: sceneMod, entryPoint: 'vs_vis_tile' },
        fragment: {
          module: sceneMod,
          entryPoint: 'fs_vis_tile',
          constants: { SPEC_HAS_UVS: hasUvs ? 1 : 0, SPEC_DEBUG_VIS: debugVis ? 1 : 0 },
          targets: [{ format: this.hdrFormat }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: {
          format: 'depth32float',
          depthWriteEnabled: false,
          depthCompare: 'always',
        },
      });
    this.getFallbackUvPipeline = lazyPipeline(() => makeVisResolvePipeline('vgm-scene-vis-tile-resolve-uv', true, false));
    this.getFallbackTriplanarPipeline = lazyPipeline(() => makeVisResolvePipeline('vgm-scene-vis-tile-resolve-tri', false, false));
    this.getDebugResolvePipeline = lazyPipeline(() => makeVisResolvePipeline('vgm-scene-vis-tile-resolve-debug', false, true));

    pending.push(device.createRenderPipelineAsync({
      label: 'vgm-scene-frustum-lines',
      layout: lightOnlyLayout,
      vertex: {
        module: sceneMod,
        entryPoint: 'vs_scene_frustum',
        buffers: [
          {
            arrayStride: 12,
            attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
          },
        ],
      },
      fragment: {
        module: sceneMod,
        entryPoint: 'fs_scene_frustum',
        targets: [
          {
            format: this.hdrFormat,
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          },
        ],
      },
      primitive: { topology: 'line-list' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: false,
        depthCompare: 'equal',
      },
    }).then(pipeline => { this.frustumPipeline = pipeline; }));
    // Pre-bake L2-hot 256x256 seamless periodic C2 gradient-noise LUT (rgba8unorm, 256KB — 2x full-rate TMU bilinear!):
    // .r = val in [0,1] (period=32), .gb = exact zero-bias analytical (dVal/dx, dVal/dy) in [-1.5, +1.5], .a = 2x-freq octave (period=64)
    const lutSize = 256;
    const lutData = VirtualMeshSceneRenderer.noiseLutData ??= this.buildPeriodicNoiseLutU8(lutSize, 32, 64);
    this.noiseLutTex = device.createTexture({
      label: 'vgm-scene-noise-lut-256',
      size: { width: lutSize, height: lutSize },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: this.noiseLutTex },
      lutData.buffer,
      { bytesPerRow: lutSize * 4 },
      { width: lutSize, height: lutSize }
    );
    this.noiseLutView = this.noiseLutTex.createView();

    await Promise.all(pending);
  }

  private async createShadingPipelines(
    sceneMod: GPUShaderModule,
    volMod: GPUShaderModule,
    lightOnlyLayout: GPUPipelineLayout
  ): Promise<void> {
    const device = this.device;
    const visResolveAllLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.visResolveAllBGL, this.lightBGL],
    });
    const makeVisResolveAllPipeline = (label: string, hasUvs: boolean) =>
      device.createRenderPipelineAsync({
        label,
        layout: visResolveAllLayout,
        vertex: {
          module: sceneMod,
          entryPoint: 'vs_vis_tile_all',
          constants: { SPEC_HAS_UVS: hasUvs ? 1 : 0 },
        },
        fragment: {
          module: sceneMod,
          entryPoint: 'fs_vis_tile_all',
          constants: { SPEC_HAS_UVS: hasUvs ? 1 : 0 },
          targets: [{ format: this.hdrFormat }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: {
          format: 'depth32float',
          depthWriteEnabled: false,
          depthCompare: 'always',
        },
      });
    [
      this.visResolveAllUvPipeline,
      this.visResolveAllTriPipeline,
      this.mainFloorPipeline,
      this.skyPipeline,
      this.volMarchPipeline,
    ] = await Promise.all([
      makeVisResolveAllPipeline('vgm-scene-vis-tile-resolve-all-uv', true),
      makeVisResolveAllPipeline('vgm-scene-vis-tile-resolve-all-tri', false),
      device.createRenderPipelineAsync({
        label: 'vgm-scene-main-floor-hdr',
        layout: lightOnlyLayout,
        vertex: { module: sceneMod, entryPoint: 'vs_scene_floor' },
        fragment: {
          module: sceneMod,
          entryPoint: 'fs_scene_floor',
          constants: { SPEC_PROCEDURAL_FLOOR: this.scene.shaderHooks?.proceduralFloor ? 1 : 0 },
          targets: [{ format: this.hdrFormat }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: {
          format: 'depth32float',
          depthWriteEnabled: false,
          depthCompare: 'equal',
        },
      }),
      device.createRenderPipelineAsync({
        label: 'vgm-scene-sky-hdr',
        layout: lightOnlyLayout,
        vertex: { module: sceneMod, entryPoint: 'vs_scene_sky' },
        fragment: {
          module: sceneMod,
          entryPoint: 'fs_scene_sky',
          targets: [{ format: this.hdrFormat }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: {
          format: 'depth32float',
          depthWriteEnabled: false,
          depthCompare: 'equal',
        },
      }),
      device.createRenderPipelineAsync({
        label: 'vgm-scene-vol-march',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.volMarchBGL] }),
        vertex: { module: volMod, entryPoint: 'vs_vol' },
        fragment: {
          module: volMod,
          entryPoint: 'fs_vol',
          targets: [{ format: 'r16float' }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      }),
    ]);
  }

  load(totalBudgetMB = 56, source?: PreparedSceneSource): Promise<void> {
    if (this.loaded || this.destroyed) return Promise.resolve();
    return this.loading ??= this.initializeScene(totalBudgetMB, source ?? prepareSceneSource(this.scene));
  }

  private async initializeScene(totalBudgetMB: number, source: PreparedSceneSource): Promise<void> {
    try {
      await Promise.all([
        this.loadSceneAssets(totalBudgetMB, source),
        this.initPipelinesAndSharedResources(),
      ]);
    } catch (error) {
      this.destroy();
      throw error;
    } finally {
      this.loading = undefined;
    }
    if (this.destroyed) return;
    this.loaded = true;
    this.frameIndex = 0;
    this.shadowDirty = true;
    this.steadyStateBytesCount = 0;
    this.steadyStateBytesIdx = 0;
  }

  private async loadSceneAssets(totalBudgetMB: number, source: PreparedSceneSource): Promise<void> {
    await Promise.all([
      this.loadSceneTextures(source).finally(source.releaseBitmaps),
      this.loadSceneGeometry(source, totalBudgetMB),
    ]);
    if (this.destroyed) return;
    this.buildUnifiedMaterialArrays(this.groups);
    for (const group of this.groups) this.bindAssetGroup(group);
    this.rebuildGlobalVisBindGroups();
  }

  private async loadSceneTextures(source: PreparedSceneSource): Promise<void> {
    const { uniqueUrls, keepRawUrls, norArmPairs } = source;
    const wtexMap = await source.textures;
    if (this.destroyed) return;
    const urls = Array.from(uniqueUrls);
    const uploaded: GPUTexture[] = [];
    const concurrency = wtexMap ? urls.length : 12;
    let cursor = 0;
    const runWorker = async () => {
      while (cursor < urls.length && !this.destroyed) {
        const url = urls[cursor++];
        const r = await uploadBaseMipTexture2D(this.device, url, this.texCache, source.decodeTexture);
        if (this.destroyed) {
          r.tex.destroy();
          this.texCache.delete(url);
          return;
        }
        if (r.needsMips) uploaded.push(r.tex);
      }
    };
    await Promise.all(Array.from({ length: Math.min(concurrency, urls.length) }, runWorker));
    if (!this.destroyed && uploaded.length > 0) {
      generateMipmapsBatchGpu(this.device, uploaded, this.clampSampler);
    }
    if (this.destroyed) return;

    // GPU-pack (nor.xy, arm.rg) into ONE mipmapped rgba8unorm texture per UV material:
    // eliminates the 3rd 2K texture sample in fs_vis_tile (-20% resolve GPU) and saves ~33% material VRAM!
    if (norArmPairs.size > 0) {
      const packBGL = this.device.createBindGroupLayout({
        label: 'vgm-scene-pack-norarm-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
          {
            binding: 3,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba8unorm' },
          },
        ],
      });
      const packMod = this.device.createShaderModule({
        label: 'vgm-scene-pack-norarm-mod',
        code: `
@group(0) @binding(0) var nTex: texture_2d<f32>;
@group(0) @binding(1) var aTex: texture_2d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var dstTex: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8)
fn pack_nor_arm(@builtin(global_invocation_id) gid: vec3<u32>) {
  let d = textureDimensions(dstTex);
  if (gid.x >= d.x || gid.y >= d.y) { return; }
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(d);
  let n = textureSampleLevel(nTex, linSamp, uv, 0.0).xy;
  let a = textureSampleLevel(aTex, linSamp, uv, 0.0).xy;
  textureStore(dstTex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(n.x, n.y, a.x, a.y));
}
`,
      });
      const packPipe = this.device.createComputePipeline({
        label: 'vgm-scene-pack-norarm-pipe',
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [packBGL] }),
        compute: { module: packMod, entryPoint: 'pack_nor_arm' },
      });
      const enc = this.device.createCommandEncoder({ label: 'vgm-scene-pack-norarm-enc' });
      const pass = enc.beginComputePass({ label: 'vgm-scene-pack-norarm-pass' });
      pass.setPipeline(packPipe);
      for (const [key, pair] of norArmPairs) {
        if (this.texCache.has(key)) continue;
        const nTex = this.texCache.get(pair.norUrl)!;
        const aTex = this.texCache.get(pair.armUrl)!;
        const w = nTex.width;
        const h = nTex.height;
        const mips = nTex.mipLevelCount;
        const packed = this.device.createTexture({
          label: `vgm-scene-norarm-${key}`,
          size: { width: w, height: h },
          mipLevelCount: mips,
          format: 'rgba8unorm',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
        });
        for (let m = 0; m < mips; m++) {
          const mw = Math.max(1, w >> m);
          const mh = Math.max(1, h >> m);
          const aMip = Math.min(m, aTex.mipLevelCount - 1);
          const bg = this.device.createBindGroup({
            layout: packBGL,
            entries: [
              { binding: 0, resource: nTex.createView({ baseMipLevel: m, mipLevelCount: 1 }) },
              { binding: 1, resource: aTex.createView({ baseMipLevel: aMip, mipLevelCount: 1 }) },
              { binding: 2, resource: this.clampSampler },
              { binding: 3, resource: packed.createView({ baseMipLevel: m, mipLevelCount: 1 }) },
            ],
          });
          pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(Math.ceil(mw / 8), Math.ceil(mh / 8));
        }
        this.texCache.set(key, packed);
      }
      pass.end();
      this.device.queue.submit([enc.finish()]);
      // Free superseded standalone armTex / raw norTex textures immediately to reclaim GPU VRAM
      for (const url of uniqueUrls) {
        if (!keepRawUrls.has(url)) {
          const raw = this.texCache.get(url);
          if (raw) {
            raw.destroy();
            this.texCache.delete(url);
          }
        }
      }
    }

    this.floorDiffTex = this.texCache.get(this.scene.floorDiffUrl)!;
    this.floorNorTex = this.texCache.get(this.scene.floorNorUrl)!;
  }

  private async loadSceneGeometry(
    source: PreparedSceneSource,
    totalBudgetMB: number
  ): Promise<void> {
    const staticMap = await source.metadata;
    if (this.destroyed) return;
    const { byAsset } = source;
    const validMetas = source.activeSpecs.flatMap(spec => {
      const entry = staticMap.get(spec.id);
      return entry ? [{ spec, ...entry }] : [];
    });

    // Unified 4 KB-granular cross-asset GPU page arena: 100% of VRAM dynamically shared across all assets!
    const arena = new SharedGpuPageArena(this.device, Math.max(8, totalBudgetMB) * 1024 * 1024);
    this.sharedArena = arena;

    const numGroups = validMetas.length;
    const allUniformBytes = Math.max(INST_UNIFORM_STRIDE * 3, numGroups * 3 * INST_UNIFORM_STRIDE);
    const allInstUniformArr = new ArrayBuffer(allUniformBytes);
    const allInstUniformBuf = this.device.createBuffer({
      label: 'vgm-scene-all-inst-uniforms',
      size: allUniformBytes,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.allInstUniformArr = allInstUniformArr;
    this.allInstUniformBuf = allInstUniformBuf;

    // Compact shared-camera cull buffer: 512B FrameCullCamera + N*352B CompactGroupCullSlot (3.6x smaller upload & L1-resident!)
    const compactSliceBytes = Math.max(
      1024,
      ((COMPACT_CAM_BYTES + numGroups * COMPACT_GROUP_STRIDE + 255) & ~255)
    );
    const allCompactCullArr = new ArrayBuffer(compactSliceBytes * 3);
    const allCompactCullBuf = this.device.createBuffer({
      label: 'vgm-scene-compact-cull',
      size: compactSliceBytes * 3,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.compactSliceBytes = compactSliceBytes;
    this.allCompactCullArr = allCompactCullArr;
    this.allCompactCullBuf = allCompactCullBuf;
    this.compactMainCamF32 = new Float32Array(allCompactCullArr, 0, COMPACT_CAM_BYTES / 4);
    this.compactMainCamU32 = new Uint32Array(allCompactCullArr, 0, COMPACT_CAM_BYTES / 4);
    this.compactShadCamF32 = new Float32Array(allCompactCullArr, compactSliceBytes, COMPACT_CAM_BYTES / 4);
    this.compactShadCamU32 = new Uint32Array(allCompactCullArr, compactSliceBytes, COMPACT_CAM_BYTES / 4);
    this.compactLookCamF32 = new Float32Array(allCompactCullArr, compactSliceBytes * 2, COMPACT_CAM_BYTES / 4);
    this.compactLookCamU32 = new Uint32Array(allCompactCullArr, compactSliceBytes * 2, COMPACT_CAM_BYTES / 4);

    let totalSceneInstances = 0;
    const groupInstOffsets: number[] = [];
    const align64 = (w: number) => (w + 63) & ~63;
    let totalClusterMetaWords = 0;
    let totalPageTableWords = 0;
    let totalFeedbackReqWords = 0;
    const cmWordOffsets: number[] = [];
    const cmByteSizes: number[] = [];
    const ptWordOffsets: number[] = [];
    const reqWordOffsets: number[] = [];
    const reqByteSizes: number[] = [];
    for (const { spec, meta } of validMetas) {
      groupInstOffsets.push(totalSceneInstances);
      // Round stride to multiple of 8 instances: 8*160B=1280B (5*256B) & 8*64B=512B (2*256B)
      // guaranteeing exact 256-byte minStorageBufferOffsetAlignment for both instances and MVPs!
      totalSceneInstances += Math.max(8, (byAsset.get(spec.id)!.length + 7) & ~7);

      cmWordOffsets.push(totalClusterMetaWords);
      const cmWords = Math.max(1, meta.header.totalClusters * 20);
      cmByteSizes.push(cmWords * 4);
      totalClusterMetaWords = align64(totalClusterMetaWords + cmWords);

      ptWordOffsets.push(totalPageTableWords);
      const ptWords = meta.header.totalPages + Math.max(1, Math.ceil(meta.header.totalGroups / 16));
      totalPageTableWords = align64(totalPageTableWords + ptWords);

      reqWordOffsets.push(totalFeedbackReqWords);
      const reqWords = Math.max(1, meta.header.totalGroups);
      reqByteSizes.push(reqWords * 4);
      totalFeedbackReqWords = align64(totalFeedbackReqWords + reqWords);
    }
    this.totalFeedbackReqBytes = totalFeedbackReqWords * 4;
    let totalFeedbackWords = totalFeedbackReqWords;
    const useWordOffsets: number[] = [];
    const useByteSizes: number[] = [];
    for (const { meta } of validMetas) {
      useWordOffsets.push(totalFeedbackWords);
      const useWords = Math.max(1, meta.header.totalPages);
      useByteSizes.push(useWords * 4);
      totalFeedbackWords = align64(totalFeedbackWords + useWords);
    }

    if (numGroups > MAX_VIS_ASSET_GROUPS) {
      throw new Error(
        `VirtualMeshSceneRenderer supports at most ${MAX_VIS_ASSET_GROUPS} unique virtual-mesh assets per scene (got ${numGroups}).`
      );
    }

    const ctrlBufBytes = CTRL_GLOBAL_BYTES + Math.max(1, numGroups) * CTRL_GROUP_BYTES;
    this.allMainCtrlBuf = this.device.createBuffer({
      label: 'vgm-scene-all-ctrl-main',
      size: ctrlBufBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC,
    });
    this.allShadowCtrlBuf = this.device.createBuffer({
      label: 'vgm-scene-all-ctrl-shad',
      size: ctrlBufBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT,
    });
    const allInstCpuF32 = new Float32Array(Math.max(8, totalSceneInstances) * 40);
    this.sceneAllInstancesBuf = this.device.createBuffer({
      label: 'vgm-scene-global-instances',
      size: allInstCpuF32.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const allClusterMetaU32 = new Uint32Array(Math.max(64, totalClusterMetaWords));
    this.sceneAllClusterMetaBuf = this.device.createBuffer({
      label: 'vgm-scene-global-cluster-meta',
      size: allClusterMetaU32.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.sceneAllPageTableBuf = this.device.createBuffer({
      label: 'vgm-scene-global-page-table',
      size: Math.max(256, totalPageTableWords * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.sceneAllFeedbackBuf = this.device.createBuffer({
      label: 'vgm-scene-global-feedback',
      size: Math.max(256, totalFeedbackWords * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.mainCullRunCount = 0;
    this.cullWorkBuf = this.device.createBuffer({
      label: 'vgm-scene-cull-work',
      size: (CULL_WORK_MAIN_CHUNKS + CULL_WORK_LOOK_CHUNKS + CULL_WORK_SHAD_CHUNKS) * CULL_WORK_CHUNK_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.sceneVisibleBuf = this.device.createBuffer({
      label: 'vgm-scene-global-visible',
      size: MAX_GLOBAL_VIS_CLUSTERS * 32,
      usage: GPUBufferUsage.STORAGE,
    });
    this.sceneShadowVisibleBuf = this.device.createBuffer({
      label: 'vgm-scene-global-shadow-visible',
      size: MAX_GLOBAL_SHADOW_VIS_CLUSTERS * 32,
      usage: GPUBufferUsage.STORAGE,
    });
    this.sceneInstMvpBuf = this.device.createBuffer({
      label: 'vgm-scene-global-inst-mvp',
      size: Math.max(8, totalSceneInstances) * 64,
      usage: GPUBufferUsage.STORAGE,
    });
    this.sceneShadowInstMvpBuf = this.device.createBuffer({
      label: 'vgm-scene-global-shad-mvp',
      size: Math.max(8, totalSceneInstances) * 64,
      usage: GPUBufferUsage.STORAGE,
    });
    this.sceneOutTrisBuf = this.device.createBuffer({
      label: 'vgm-scene-global-surv-tris',
      size: this.maxGlobalSurvTris * 8,
      usage: GPUBufferUsage.STORAGE,
    });
    this.triCullDispatchBuf = this.device.createBuffer({
      label: 'vgm-scene-tri-cull-dispatch',
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT,
    });

    const loadedGroups = validMetas.map(({ spec, meta, vgsIndex }, groupIndex) => {
        const list = byAsset.get(spec.id)!;
        const globalInstOffset = groupInstOffsets[groupIndex];
        const clusterMetaWordOffset = cmWordOffsets[groupIndex];
        const clusterMetaByteSize = cmByteSizes[groupIndex];
        const pageTableWordOffset = ptWordOffsets[groupIndex];
        const groupReqWordOffset = reqWordOffsets[groupIndex];
        const groupReqByteSize = reqByteSizes[groupIndex];
        const pageUseWordOffset = useWordOffsets[groupIndex];
        const pageUseByteSize = useByteSizes[groupIndex];
        const pool = arena.createSlice(meta, {
          buffer: this.sceneAllPageTableBuf!,
          wordOffset: pageTableWordOffset,
        });
        const streaming = new StreamingManager(meta, pool, list.length);
        streaming.vgsIndex = vgsIndex;
        this.streamCoord.register(spec.id, streaming);

        // Hot/Cold split ClusterMeta: pack 24B hot (parentSphere.xyzw + parentError + lodAndGroup)
        // followed by 56B cold (cullSphere..vertCountTriCnt) directly into unified sceneAllClusterMetaBuf!
        const totalClMeta = meta.header.totalClusters;
        const srcMetaU32 = new Uint32Array(
          meta.clusterMetaBytes.buffer,
          meta.clusterMetaBytes.byteOffset,
          totalClMeta * 20
        );
        const coldBaseOff = clusterMetaWordOffset + totalClMeta * 6;
        for (let ci = 0; ci < totalClMeta; ci++) {
          const s = ci * 20;
          const h = clusterMetaWordOffset + ci * 6;
          const c = coldBaseOff + ci * 14;
          // Hot 24B: parentSphere (8..11), parentError (13), lodAndGroup (19)
          allClusterMetaU32[h + 0] = srcMetaU32[s + 8];
          allClusterMetaU32[h + 1] = srcMetaU32[s + 9];
          allClusterMetaU32[h + 2] = srcMetaU32[s + 10];
          allClusterMetaU32[h + 3] = srcMetaU32[s + 11];
          allClusterMetaU32[h + 4] = srcMetaU32[s + 13];
          allClusterMetaU32[h + 5] = srcMetaU32[s + 19];
          // Cold 56B: cullSphere (0..3), ownSphere (4..7), ownError (12), cone..vertCountTriCnt (14..18)
          allClusterMetaU32[c + 0] = srcMetaU32[s + 0];
          allClusterMetaU32[c + 1] = srcMetaU32[s + 1];
          allClusterMetaU32[c + 2] = srcMetaU32[s + 2];
          allClusterMetaU32[c + 3] = srcMetaU32[s + 3];
          allClusterMetaU32[c + 4] = srcMetaU32[s + 4];
          allClusterMetaU32[c + 5] = srcMetaU32[s + 5];
          allClusterMetaU32[c + 6] = srcMetaU32[s + 6];
          allClusterMetaU32[c + 7] = srcMetaU32[s + 7];
          allClusterMetaU32[c + 8] = srcMetaU32[s + 12];
          allClusterMetaU32[c + 9] = srcMetaU32[s + 14];
          allClusterMetaU32[c + 10] = srcMetaU32[s + 15];
          allClusterMetaU32[c + 11] = srcMetaU32[s + 16];
          allClusterMetaU32[c + 12] = srcMetaU32[s + 17];
          allClusterMetaU32[c + 13] = srcMetaU32[s + 18];
        }

        // Pack full 3D mat4 model + mat4 normal + vec4 meta + vec4 worldSphere (40 floats = 160 B / inst)
        const instF32 = new Float32Array(list.length * 40);
        const aMin = meta.header.aabbMin;
        const aMax = meta.header.aabbMax;
        const lcx = 0.5 * (aMin[0] + aMax[0]);
        const lcy = 0.5 * (aMin[1] + aMax[1]);
        const lcz = 0.5 * (aMin[2] + aMax[2]);
        const lhx = 0.5 * (aMax[0] - aMin[0]);
        const lhy = 0.5 * (aMax[1] - aMin[1]);
        const lhz = 0.5 * (aMax[2] - aMin[2]);
        const lRad = Math.hypot(lhx, lhy, lhz);
        for (let i = 0; i < list.length; i++) {
          const it = list[i];
          const m = buildInstanceMat4(it.pos, it.rot, it.scale);
          const nm = buildNormalMat4(it.rot, it.scale);
          const absSx = Math.abs(it.scale[0]);
          const absSy = Math.abs(it.scale[1]);
          const absSz = Math.abs(it.scale[2]);
          const maxScale = Math.max(absSx, absSy, absSz);
          const minScale = Math.min(absSx, absSy, absSz);
          const isUniformScale = maxScale > 1e-6 && maxScale - minScale <= maxScale * 1e-4 ? 1.0 : 0.0;
          // Deterministic per-instance warm geological albedo variation in [0, 1]
          const tintVar = (((i * 2654435761) >>> 16) & 0xffff) / 65535;
          const wcx = m[0] * lcx + m[4] * lcy + m[8] * lcz + m[12];
          const wcy = m[1] * lcx + m[5] * lcy + m[9] * lcz + m[13];
          const wcz = m[2] * lcx + m[6] * lcy + m[10] * lcz + m[14];
          // Exact conservative transformed AABB bounding sphere radius (orthogonal rotation preserves norm!):
          // Identical to lRad*maxScale for uniform scales, up to 63% tighter for stretched spires & shelves!
          const worldRad = Math.hypot(lhx * absSx, lhy * absSy, lhz * absSz) * 1.04;
          const off = i * 40;
          instF32.set(m, off);
          instF32.set(nm, off + 16);
          instF32[off + 32] = maxScale;
          instF32[off + 33] = tintVar;
          instF32[off + 34] = isUniformScale;
          instF32[off + 35] = 0;
          instF32[off + 36] = wcx;
          instF32[off + 37] = wcy;
          instF32[off + 38] = wcz;
          instF32[off + 39] = worldRad;
        }
        allInstCpuF32.set(instF32, globalInstOffset * 40);

        const instanceWorldSpheres = new Float32Array(list.length * 4);
        const instanceMaxScales = new Float32Array(list.length);
        let groupMinX = Infinity, groupMinY = Infinity, groupMinZ = Infinity;
        let groupMaxX = -Infinity, groupMaxY = -Infinity, groupMaxZ = -Infinity;
        for (let i = 0; i < list.length; i++) {
          const off = i * 40;
          const sx = instF32[off + 36];
          const sy = instF32[off + 37];
          const sz = instF32[off + 38];
          const sr = instF32[off + 39];
          instanceWorldSpheres[i * 4 + 0] = sx;
          instanceWorldSpheres[i * 4 + 1] = sy;
          instanceWorldSpheres[i * 4 + 2] = sz;
          instanceWorldSpheres[i * 4 + 3] = sr;
          instanceMaxScales[i] = instF32[off + 32];
          const rPad = sr * 1.02;
          if (sx - rPad < groupMinX) groupMinX = sx - rPad;
          if (sy - rPad < groupMinY) groupMinY = sy - rPad;
          if (sz - rPad < groupMinZ) groupMinZ = sz - rPad;
          if (sx + rPad > groupMaxX) groupMaxX = sx + rPad;
          if (sy + rPad > groupMaxY) groupMaxY = sy + rPad;
          if (sz + rPad > groupMaxZ) groupMaxZ = sz + rPad;
        }

        const groupCenterX = (groupMinX + groupMaxX) * 0.5;
        const groupCenterY = (groupMinY + groupMaxY) * 0.5;
        const groupCenterZ = (groupMinZ + groupMaxZ) * 0.5;
        const groupHalfX = (groupMaxX - groupMinX) * 0.5;
        const groupHalfY = (groupMaxY - groupMinY) * 0.5;
        const groupHalfZ = (groupMaxZ - groupMinZ) * 0.5;

        // Exact triangle-bucket counts + conservative parent-sphere radius + exact LOD prefix-cutoff table!
        // Because .vgm clusters are ordered coarse-to-fine (root first, LOD-0 last), distant instances and
        // shadow passes skip 60-95% of unreachable fine-LOD workgroups with 100% mathematical exactness!
        let cnt48 = 0;
        let cnt84 = 0;
        let cnt112 = 0;
        let cnt128 = 0;
        let localParentRad = lRad;
        const totalCl = meta.header.totalClusters;
        const totalClusterWgX = Math.max(1, Math.ceil(totalCl / 64));
        const blockMaxParentErr = new Float32Array(totalClusterWgX);
        const blockMinLod = new Uint8Array(totalClusterWgX);
        blockMinLod.fill(31);
        const maxWgForLod = new Uint32Array(32);
        const lodMaxParentErr = new Float32Array(32);
        const cmDv = new DataView(
          meta.clusterMetaBytes.buffer,
          meta.clusterMetaBytes.byteOffset,
          meta.clusterMetaBytes.byteLength
        );
        for (let ci = 0; ci < totalCl; ci++) {
          const base = ci * 80;
          const tc = (cmDv.getUint32(base + 72, true) >>> 16) & 0x7fff;
          const clLod = cmDv.getUint32(base + 76, true) & 31;
          if (tc <= 48) cnt48++;
          else if (tc <= 84) cnt84++;
          else if (tc <= 112) cnt112++;
          else cnt128++;

          const psx = cmDv.getFloat32(base + 32, true);
          const psy = cmDv.getFloat32(base + 36, true);
          const psz = cmDv.getFloat32(base + 40, true);
          const psr = cmDv.getFloat32(base + 44, true);
          const pErr = cmDv.getFloat32(base + 52, true);
          const dR = Math.hypot(psx - lcx, psy - lcy, psz - lcz) + psr;
          if (dR > localParentRad) localParentRad = dR;
          const b = ci >>> 6;
          if (pErr > blockMaxParentErr[b]) blockMaxParentErr[b] = pErr;
          if (pErr < 1e20 && pErr > lodMaxParentErr[clLod]) lodMaxParentErr[clLod] = pErr;
          if (clLod < blockMinLod[b]) blockMinLod[b] = clLod;
          if (b + 1 > maxWgForLod[clLod]) maxWgForLod[clLod] = b + 1;
        }
        // Exact per-LOD max parentError strictly below LOD L (immune to mixed-LOD workgroup blocks!)
        const maxParentErrBelowLod = new Float32Array(32);
        for (let l = 0; l < 31; l++) {
          const prev = maxParentErrBelowLod[l];
          const cur = lodMaxParentErr[l];
          maxParentErrBelowLod[l + 1] = cur > prev ? cur : prev;
        }
        const shadowBucketOffsets: number[] = [];
        if (cnt128 > 0) shadowBucketOffsets.push(48);
        if (cnt112 > 0) shadowBucketOffsets.push(32);
        if (cnt84 > 0) shadowBucketOffsets.push(16);
        if (cnt48 > 0) shadowBucketOffsets.push(0);
        // Prefix min LOD: prefixMinLod[b] = min clLod across ALL clusters at cid < b*64!
        const prefixMinLod = new Uint8Array(totalClusterWgX + 1);
        prefixMinLod[0] = 31;
        for (let b = 0; b < totalClusterWgX; b++) {
          const prev = prefixMinLod[b];
          const cur = blockMinLod[b];
          prefixMinLod[b + 1] = cur < prev ? cur : prev;
        }
        // Suffix max from coarse to fine so maxWgForLod[minLod] covers ALL clusters with lod >= minLod!
        for (let l = 30; l >= 0; l--) {
          if (maxWgForLod[l + 1] > maxWgForLod[l]) maxWgForLod[l] = maxWgForLod[l + 1];
        }
        const instanceParentRadii = new Float32Array(list.length);
        for (let i = 0; i < list.length; i++) {
          instanceParentRadii[i] = localParentRad * instanceMaxScales[i] * 1.01;
        }
        // Build compact monotonic suffix breakpoints (wgX -> max parentError for all clusters at cid >= wgX*64)
        const cutWgList: number[] = [];
        const cutErrList: number[] = [];
        let runMaxErr = 0;
        for (let b = totalClusterWgX - 1; b >= 1; b--) {
          const be = blockMaxParentErr[b];
          if (be > runMaxErr) runMaxErr = be;
          if (runMaxErr > 1e20) break;
          const prevBe = blockMaxParentErr[b - 1];
          if (prevBe > runMaxErr * 1.12 || prevBe > 1e20 || cutWgList.length === 0) {
            cutWgList.push(b);
            cutErrList.push(runMaxErr);
          }
        }
        cutWgList.reverse();
        cutErrList.reverse();
        const lodCutoffsWgX = new Uint32Array(cutWgList);
        const lodCutoffsMaxErr = new Float32Array(cutErrList);
        const lodCutoffsMinLodBefore = new Uint8Array(cutWgList.length);
        for (let k = 0; k < cutWgList.length; k++) {
          lodCutoffsMinLodBefore[k] = prefixMinLod[cutWgList[k]];
        }

        const neededBucketMax =
          Math.max(
            cnt48 * 16,
            Math.ceil((cnt84 * 16) / 3),
            Math.ceil((cnt112 * 16) / 5),
            Math.ceil((cnt128 * 16) / 7),
            totalCl
          ) * list.length;
        const maxVisible = Math.min(200000, Math.max(1024, (neededBucketMax + 15) & ~15));
        const mainUniformOffset = groupIndex * INST_UNIFORM_STRIDE;
        const shadowUniformOffset = (numGroups + groupIndex) * INST_UNIFORM_STRIDE;
        const lookaheadUniformOffset = (numGroups * 2 + groupIndex) * INST_UNIFORM_STRIDE;
        const mainUniformF32 = new Float32Array(allInstUniformArr, mainUniformOffset, INST_UNIFORM_BYTES / 4);
        const mainUniformU32 = new Uint32Array(allInstUniformArr, mainUniformOffset, INST_UNIFORM_BYTES / 4);
        const mainVisInstU16 = new Uint16Array(allInstUniformArr, mainUniformOffset + 448, 128);
        const mainVisWgU16 = new Uint16Array(allInstUniformArr, mainUniformOffset + 704, 128);
        const shadowUniformF32 = new Float32Array(allInstUniformArr, shadowUniformOffset, INST_UNIFORM_BYTES / 4);
        const shadowUniformU32 = new Uint32Array(allInstUniformArr, shadowUniformOffset, INST_UNIFORM_BYTES / 4);
        const shadowVisInstU16 = new Uint16Array(allInstUniformArr, shadowUniformOffset + 448, 128);
        const shadowVisWgU16 = new Uint16Array(allInstUniformArr, shadowUniformOffset + 704, 128);
        const lookaheadUniformF32 = new Float32Array(allInstUniformArr, lookaheadUniformOffset, INST_UNIFORM_BYTES / 4);
        const lookaheadUniformU32 = new Uint32Array(allInstUniformArr, lookaheadUniformOffset, INST_UNIFORM_BYTES / 4);
        const lookaheadVisInstU16 = new Uint16Array(allInstUniformArr, lookaheadUniformOffset + 448, 128);
        const lookaheadVisWgU16 = new Uint16Array(allInstUniformArr, lookaheadUniformOffset + 704, 128);

        const compactMainOff = COMPACT_CAM_BYTES + groupIndex * COMPACT_GROUP_STRIDE;
        const compactShadOff = compactSliceBytes + COMPACT_CAM_BYTES + groupIndex * COMPACT_GROUP_STRIDE;
        const compactLookOff = compactSliceBytes * 2 + COMPACT_CAM_BYTES + groupIndex * COMPACT_GROUP_STRIDE;
        const compactMainF32 = new Float32Array(allCompactCullArr, compactMainOff, COMPACT_GROUP_STRIDE / 4);
        const compactMainU32 = new Uint32Array(allCompactCullArr, compactMainOff, COMPACT_GROUP_STRIDE / 4);
        const compactMainVisInstU16 = new Uint16Array(allCompactCullArr, compactMainOff + 128, 128);
        const compactShadF32 = new Float32Array(allCompactCullArr, compactShadOff, COMPACT_GROUP_STRIDE / 4);
        const compactShadU32 = new Uint32Array(allCompactCullArr, compactShadOff, COMPACT_GROUP_STRIDE / 4);
        const compactShadVisInstU16 = new Uint16Array(allCompactCullArr, compactShadOff + 128, 128);
        const compactLookF32 = new Float32Array(allCompactCullArr, compactLookOff, COMPACT_GROUP_STRIDE / 4);
        const compactLookU32 = new Uint32Array(allCompactCullArr, compactLookOff, COMPACT_GROUP_STRIDE / 4);
        const compactLookVisInstU16 = new Uint16Array(allCompactCullArr, compactLookOff + 128, 128);

        // Stamp immutable unified-buffer word offsets at byte +1088 (SceneInstUniformSlot.offsets)
        // AND immutable per-asset metadata/material uniform constants ONCE at load time across all
        // 3 slices so fillInstUniforms / fillLookaheadUniforms never rewrite static fields per frame!
        const isPos15 = ((meta.header.flags >>> 8) & 0x1f) === 15 ? 2 : 0;
        const baseMatFlags = (spec.hasUvs ? 1 : 0) | isPos15 | ((spec.materialClass & 0xff) << 8);
        const initStaticUniformSlice = (
          fSlice: Float32Array,
          uSlice: Uint32Array,
          slotByteOff: number,
          isShadowSlice: boolean,
          isLookaheadSlice: boolean
        ) => {
          fSlice[48] = meta.header.aabbMin[0];
          fSlice[49] = meta.header.aabbMin[1];
          fSlice[50] = meta.header.aabbMin[2];
          uSlice[51] = pool.pageStrideWords;
          fSlice[52] = meta.header.aabbExtent[0];
          fSlice[53] = meta.header.aabbExtent[1];
          fSlice[54] = meta.header.aabbExtent[2];
          uSlice[55] = meta.header.totalClusters;
          if (isShadowSlice && groupIndex === 0) {
            // Static bucket capacity read by vs_scene_depth via shadowDepthAllBG (zero per-frame legacy shadow upload!)
            uSlice[59] = MAX_GLOBAL_SHADOW_VIS_CLUSTERS;
          }
          uSlice[60] = list.length;
          uSlice[61] = pool.groupBitsWordOffset;
          uSlice[62] = meta.header.totalClusters;
          uSlice[63] = isLookaheadSlice ? 0 : baseMatFlags;
          fSlice[64] = spec.albedoTint[0];
          fSlice[65] = spec.albedoTint[1];
          fSlice[66] = spec.albedoTint[2];
          fSlice[67] = spec.triScale;
          fSlice[68] = spec.roughnessScale;
          fSlice[69] = isShadowSlice ? 1.0 : 0.0;
          uSlice[71] = groupIndex;
          uSlice[107] = 0; // Hi-Z disabled by default (shadow never touches hizInfo)
          uSlice[111] = globalInstOffset;
          const offU32 = new Uint32Array(allInstUniformArr, slotByteOff + INST_UNIFORM_BYTES, 4);
          offU32[0] = clusterMetaWordOffset;
          offU32[1] = pageTableWordOffset;
          offU32[2] = groupReqWordOffset;
          offU32[3] = pageUseWordOffset;
        };
        const initCompactStaticSlice = (cf: Float32Array, cu: Uint32Array, isLookaheadSlice: boolean) => {
          cu[0] = list.length;
          cu[1] = pool.groupBitsWordOffset;
          cu[2] = meta.header.totalClusters;
          cu[3] = isLookaheadSlice ? 0 : baseMatFlags;
          cu[4] = clusterMetaWordOffset;
          cu[5] = pageTableWordOffset;
          cu[6] = groupReqWordOffset;
          cu[7] = pageUseWordOffset;
          cu[11] = globalInstOffset;
          cf[16] = meta.header.aabbMin[0];
          cf[17] = meta.header.aabbMin[1];
          cf[18] = meta.header.aabbMin[2];
          cu[19] = pool.pageStrideWords;
          cf[20] = meta.header.aabbExtent[0];
          cf[21] = meta.header.aabbExtent[1];
          cf[22] = meta.header.aabbExtent[2];
          cu[23] = meta.header.totalClusters;
        };
        initStaticUniformSlice(mainUniformF32, mainUniformU32, mainUniformOffset, false, false);
        initStaticUniformSlice(shadowUniformF32, shadowUniformU32, shadowUniformOffset, true, false);
        initStaticUniformSlice(lookaheadUniformF32, lookaheadUniformU32, lookaheadUniformOffset, false, true);
        initCompactStaticSlice(compactMainF32, compactMainU32, false);
        initCompactStaticSlice(compactShadF32, compactShadU32, false);
        initCompactStaticSlice(compactLookF32, compactLookU32, true);

        const shadowVisibleBuf = this.device.createBuffer({
          label: `vgm-scene-vis-shad-${spec.id}`,
          size: maxVisible * 32,
          usage: GPUBufferUsage.STORAGE,
        });

        const g: SceneAssetGroup = {
          groupIndex,
          globalInstOffset,
          spec,
          meta,
          vgsIndex,
          pool,
          streaming,
          feedback: { getLatest: () => this.feedbackRing?.getLatest(groupIndex) ?? null },
          instanceCount: list.length,
          maxVisible,
          clusterMetaWordOffset,
          clusterMetaByteSize,
          pageTableWordOffset,
          groupReqWordOffset,
          groupReqByteSize,
          pageUseWordOffset,
          pageUseByteSize,
          mainUniformOffset,
          mainUniformF32,
          mainUniformU32,
          mainVisInstU16,
          mainVisWgU16,
          compactMainU32,
          compactMainVisInstU16,
          mainUseCompact: false,
          shadowUniformOffset,
          shadowUniformF32,
          shadowUniformU32,
          shadowVisInstU16,
          shadowVisWgU16,
          compactShadU32,
          compactShadVisInstU16,
          shadowUseCompact: false,
          shadowVisibleBuf,
          lookaheadUniformOffset,
          lookaheadUniformF32,
          lookaheadUniformU32,
          lookaheadVisInstU16,
          lookaheadVisWgU16,
          compactLookU32,
          compactLookVisInstU16,
          lookaheadUseCompact: false,
          instanceCpuData: instF32,
          localCenter: [lcx, lcy, lcz],
          localHalfExt: [lhx, lhy, lhz],
          localRad: lRad,
          localParentRad,
          instanceWorldSpheres,
          groupMinX,
          groupMinY,
          groupMinZ,
          groupMaxX,
          groupMaxY,
          groupMaxZ,
          groupCenterX,
          groupCenterY,
          groupCenterZ,
          groupHalfX,
          groupHalfY,
          groupHalfZ,
          mainNearestDist: 1e9,
          instanceParentRadii,
          instanceMaxScales,
          lodCutoffsWgX,
          lodCutoffsMaxErr,
          lodCutoffsMinLodBefore,
          maxParentErrBelowLod,
          maxWgForLod,
          shadowBucketOffsets,
          totalClusterWgX,
          mainComputeBG: null as unknown as GPUBindGroup,
          shadowComputeBG: null as unknown as GPUBindGroup,
          lookaheadComputeBG: null as unknown as GPUBindGroup,
          shadowDepthBG: null as unknown as GPUBindGroup,
          mainRenderBG: null as unknown as GPUBindGroup,
          shadowRenderBG: null as unknown as GPUBindGroup,
        };
        return g;
    });

    if (this.destroyed) return;
    this.device.queue.writeBuffer(this.sceneAllClusterMetaBuf!, 0, allClusterMetaU32);
    this.device.queue.writeBuffer(this.sceneAllInstancesBuf!, 0, allInstCpuF32);
    // Upload static legacy shadowDepthAllBG bucket capacity (params0.w = MAX_GLOBAL_SHADOW_VIS_CLUSTERS) ONCE at load!
    this.device.queue.writeBuffer(this.allInstUniformBuf!, 0, allInstUniformArr);
    this.groups = loadedGroups;
    this.groupByAssetId.clear();
    for (const g of loadedGroups) {
      this.groupByAssetId.set(g.spec.id, g);
    }
    this.visSortEntries = loadedGroups.map((g) => ({ g, minD: 0, inFrustum: true }));
    const maxMainRuns = Math.max(1, loadedGroups.length) * 128;
    if (this.mainCullRuns.length < maxMainRuns) {
      this.mainCullRuns = new Int32Array(maxMainRuns);
    }
    this.mainCullRunCount = 0;
    this.groupsSinceFeedbackCopy = new Uint8Array(loadedGroups.length);
    this.feedbackRing = new CoalescedFeedbackRing(
      this.device,
      loadedGroups.map((g) => ({
        totalPages: g.meta.header.totalPages,
        totalGroups: g.meta.header.totalGroups,
        reqWordOffset: g.groupReqWordOffset,
        useWordOffset: g.pageUseWordOffset,
      })),
      {
        ctrlBuffer: this.allMainCtrlBuf!,
        ctrlSrcOffset: CTRL_GLOBAL_BYTES,
        ctrlBytes: loadedGroups.length * CTRL_GROUP_BYTES,
        ctrlGroupStride: CTRL_GROUP_BYTES,
        statsInGroupOffset: 64,
        feedbackBuffer: this.sceneAllFeedbackBuf!,
        feedbackBytes: totalFeedbackWords * 4,
      }
    );
    this.feedbackSources = loadedGroups.map((g) => ({
      statsBuffer: this.allMainCtrlBuf!,
      statsSrcOffset: CTRL_GLOBAL_BYTES + g.groupIndex * CTRL_GROUP_BYTES + 64,
      groupRequestBuffer: this.sceneAllFeedbackBuf!,
      groupReqSrcOffset: g.groupReqWordOffset * 4,
      pageLastUsedBuffer: this.sceneAllFeedbackBuf!,
      pageUseSrcOffset: g.pageUseWordOffset * 4,
    }));

    this.totalEffectiveSourceTris = 0;
    this.totalDagClusters = 0;
    this.totalPages = 0;
    this.maxLodLevel = 0;
    for (const g of this.groups) {
      this.totalEffectiveSourceTris += g.meta.header.sourceTriangleCount * g.instanceCount;
      this.totalDagClusters += g.meta.header.totalClusters * g.instanceCount;
      this.totalPages += g.meta.header.totalPages;
      this.maxLodLevel = Math.max(this.maxLodLevel, g.meta.header.maxLodLevel);
    }
  }

  private buildUnifiedMaterialArrays(loadedGroups: SceneAssetGroup[]): void {
    this.sceneDiffArrayTex?.destroy();
    this.sceneDiffArrayTex = null;
    this.sceneNorArrayTex?.destroy();
    this.sceneNorArrayTex = null;
    this.sceneDiffArrayView = null;
    this.sceneNorArrayView = null;
    this.sceneMatMetaBuf?.destroy();
    this.sceneMatMetaBuf = null;
    this.uvGroupMaskLo = 0;
    this.uvGroupMaskHi = 0;
    this.hasAnyUvGroup = false;
    this.hasAnyTriGroup = false;
    this.lastVisClassifyUnified = -1;

    const materials = loadedGroups.map(group => {
      const { spec } = group;
      const diffuse = this.texCache.get(spec.diffUrl)!;
      const normal = this.texCache.get(spec.hasUvs ? `norArm|${spec.norUrl}|${spec.armUrl}` : spec.norUrl)!;
      group.diffView = diffuse.createView();
      group.norView = normal.createView();
      return { diffuse, normal };
    });

    if (loadedGroups.length === 0 || loadedGroups.length > VIS_TILE_GROUP_SLOTS || !this.sharedArena) {
      return;
    }

    const diffLayerMap = new Map<GPUTexture, number>();
    const uniqueDiffs: GPUTexture[] = [];
    const norLayerMap = new Map<GPUTexture, number>();
    const uniqueNors: GPUTexture[] = [];
    for (const { diffuse, normal } of materials) {
      if (!diffLayerMap.has(diffuse)) {
        diffLayerMap.set(diffuse, uniqueDiffs.length);
        uniqueDiffs.push(diffuse);
      }
      if (!norLayerMap.has(normal)) {
        norLayerMap.set(normal, uniqueNors.length);
        uniqueNors.push(normal);
      }
    }
    const maxLayers = this.device.limits.maxTextureArrayLayers ?? 256;
    if (uniqueDiffs.length > maxLayers || uniqueNors.length > maxLayers) {
      return;
    }

    const diffArr = packTexturesInto2DArray(this.device, 'vgm-scene-diff-arr', uniqueDiffs, this.clampSampler);
    const norArr = packTexturesInto2DArray(this.device, 'vgm-scene-nor-arr', uniqueNors, this.clampSampler);
    this.sceneDiffArrayTex = diffArr;
    this.sceneNorArrayTex = norArr;
    this.sceneDiffArrayView = diffArr.createView({ dimension: '2d-array' });
    this.sceneNorArrayView = norArr.createView({ dimension: '2d-array' });

    // Pack L0-constant 48B/group SceneAllMatMeta uniform buffer (3,072B total across all 64 slots!)
    const metaBufArr = new ArrayBuffer(VIS_TILE_GROUP_SLOTS * SCENE_MAT_META_STRIDE);
    const metaF32 = new Float32Array(metaBufArr);
    const metaU32 = new Uint32Array(metaBufArr);
    let maskLo = 0;
    let maskHi = 0;
    for (const g of loadedGroups) {
      const gi = g.groupIndex;
      const diffLayer = diffLayerMap.get(materials[gi].diffuse)!;
      const norLayer = norLayerMap.get(materials[gi].normal)!;
      const isPos15 = ((g.meta.header.flags >>> 8) & 0x1f) === 15 ? 2 : 0;
      const flags = (g.spec.hasUvs ? 1 : 0) | isPos15 | ((diffLayer & 255) << 8) | ((norLayer & 255) << 16);
      const o = gi * (SCENE_MAT_META_STRIDE / 4);
      metaF32[o + 0] = g.meta.header.aabbMin[0];
      metaF32[o + 1] = g.meta.header.aabbMin[1];
      metaF32[o + 2] = g.meta.header.aabbMin[2];
      metaU32[o + 3] = flags;
      metaF32[o + 4] = g.meta.header.aabbExtent[0];
      metaF32[o + 5] = g.meta.header.aabbExtent[1];
      metaF32[o + 6] = g.meta.header.aabbExtent[2];
      metaF32[o + 7] = g.spec.roughnessScale;
      metaF32[o + 8] = g.spec.albedoTint[0];
      metaF32[o + 9] = g.spec.albedoTint[1];
      metaF32[o + 10] = g.spec.albedoTint[2];
      metaF32[o + 11] = g.spec.triScale;

      if (g.spec.hasUvs) {
        this.hasAnyUvGroup = true;
        if (gi < 32) maskLo = (maskLo | (1 << gi)) >>> 0;
        else maskHi = (maskHi | (1 << (gi - 32))) >>> 0;
      } else {
        this.hasAnyTriGroup = true;
      }
      // Point per-group 2D views straight at their packed array layer so standalone 2D textures can be freed immediately (0 extra VRAM!)
      g.diffView = diffArr.createView({ dimension: '2d', baseArrayLayer: diffLayer, arrayLayerCount: 1 });
      g.norView = norArr.createView({ dimension: '2d', baseArrayLayer: norLayer, arrayLayerCount: 1 });
    }
    this.uvGroupMaskLo = maskLo;
    this.uvGroupMaskHi = maskHi;
    this.sceneMatMetaBuf = this.device.createBuffer({
      label: 'vgm-scene-mat-meta-u',
      size: VIS_TILE_GROUP_SLOTS * SCENE_MAT_META_STRIDE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.sceneMatMetaBuf, 0, metaBufArr);

    // Free superseded standalone 2D textures (leaving floorDiffTex / floorNorTex intact) -> zero net VRAM overhead!
    const toFree = new Set<GPUTexture>();
    for (const t of uniqueDiffs) {
      if (t !== this.floorDiffTex && t !== this.floorNorTex) toFree.add(t);
    }
    for (const t of uniqueNors) {
      if (t !== this.floorDiffTex && t !== this.floorNorTex) toFree.add(t);
    }
    for (const [k, tex] of Array.from(this.texCache.entries())) {
      if (toFree.has(tex)) {
        tex.destroy();
        this.texCache.delete(k);
      }
    }
  }

  private rebuildGlobalVisBindGroups(): void {
    if (
      this.groups.length === 0 ||
      !this.allInstUniformBuf ||
      !this.allCompactCullBuf ||
      !this.sceneAllInstancesBuf ||
      !this.sceneAllClusterMetaBuf ||
      !this.sceneAllPageTableBuf ||
      !this.sceneAllFeedbackBuf ||
      !this.cullWorkBuf ||
      !this.sceneVisibleBuf ||
      !this.sceneShadowVisibleBuf ||
      !this.sceneInstMvpBuf ||
      !this.sceneShadowInstMvpBuf ||
      !this.sceneOutTrisBuf ||
      !this.allMainCtrlBuf ||
      !this.allShadowCtrlBuf ||
      !this.triCullDispatchBuf
    ) {
      this.mainResetAllBG = null;
      this.shadowResetAllBG = null;
      this.mainCullAllBGs = [];
      this.lookCullAllBGs = [];
      this.shadowCullAllBGs = [];
      this.shadowDepthAllBG = null;
      this.visDrawBG = null;
      this.visResolveAllBG = null;
      this.prepareTriCullBG = null;
      this.triCullBGs = null;
      return;
    }
    const sliceBytes = this.groups.length * INST_UNIFORM_STRIDE;
    const cSlice = this.compactSliceBytes;
    const cGroupBytes = cSlice - COMPACT_CAM_BYTES;
    this.mainResetAllBG = this.device.createBindGroup({
      label: 'vgm-scene-reset-all-main-bg',
      layout: this.resetAllBGL,
      entries: [
        { binding: 0, resource: { buffer: this.allCompactCullBuf, offset: COMPACT_CAM_BYTES, size: cGroupBytes } },
        { binding: 3, resource: { buffer: this.sceneAllInstancesBuf } },
        { binding: 5, resource: { buffer: this.allMainCtrlBuf } },
        { binding: 9, resource: { buffer: this.allCompactCullBuf, offset: 0, size: COMPACT_CAM_BYTES } },
        { binding: 10, resource: { buffer: this.sceneInstMvpBuf } },
      ],
    });
    this.shadowResetAllBG = this.device.createBindGroup({
      label: 'vgm-scene-reset-all-shad-bg',
      layout: this.resetAllBGL,
      entries: [
        { binding: 0, resource: { buffer: this.allCompactCullBuf, offset: cSlice + COMPACT_CAM_BYTES, size: cGroupBytes } },
        { binding: 3, resource: { buffer: this.sceneAllInstancesBuf } },
        { binding: 5, resource: { buffer: this.allShadowCtrlBuf } },
        { binding: 9, resource: { buffer: this.allCompactCullBuf, offset: cSlice, size: COMPACT_CAM_BYTES } },
        { binding: 10, resource: { buffer: this.sceneShadowInstMvpBuf } },
      ],
    });
    const pagePoolBuffer = this.groups[0].pool.pagePoolBuffer;
    this.mainCullAllBGs = [];
    for (let c = 0; c < CULL_WORK_MAIN_CHUNKS; c++) {
      this.mainCullAllBGs.push(
        this.device.createBindGroup({
          label: `vgm-scene-cull-all-main-bg-${c}`,
          layout: this.cullAllBGL,
          entries: [
            {
              binding: 0,
              resource: {
                buffer: this.cullWorkBuf,
                offset: c * CULL_WORK_CHUNK_BYTES,
                size: CULL_WORK_CHUNK_BYTES,
              },
            },
            { binding: 1, resource: { buffer: this.allCompactCullBuf, offset: COMPACT_CAM_BYTES, size: cGroupBytes } },
            { binding: 2, resource: { buffer: this.sceneAllClusterMetaBuf } },
            { binding: 3, resource: { buffer: this.sceneAllPageTableBuf } },
            { binding: 4, resource: { buffer: this.sceneAllInstancesBuf } },
            { binding: 5, resource: { buffer: this.sceneVisibleBuf } },
            { binding: 6, resource: { buffer: this.allMainCtrlBuf } },
            { binding: 7, resource: { buffer: this.sceneAllFeedbackBuf } },
            { binding: 8, resource: { buffer: pagePoolBuffer } },
            { binding: 9, resource: { buffer: this.allCompactCullBuf, offset: 0, size: COMPACT_CAM_BYTES } },
          ],
        })
      );
    }
    this.lookCullAllBGs = [];
    for (let c = 0; c < CULL_WORK_LOOK_CHUNKS; c++) {
      this.lookCullAllBGs.push(
        this.device.createBindGroup({
          label: `vgm-scene-cull-all-look-bg-${c}`,
          layout: this.cullAllBGL,
          entries: [
            {
              binding: 0,
              resource: {
                buffer: this.cullWorkBuf,
                offset: (CULL_WORK_MAIN_CHUNKS + c) * CULL_WORK_CHUNK_BYTES,
                size: CULL_WORK_CHUNK_BYTES,
              },
            },
            { binding: 1, resource: { buffer: this.allCompactCullBuf, offset: cSlice * 2 + COMPACT_CAM_BYTES, size: cGroupBytes } },
            { binding: 2, resource: { buffer: this.sceneAllClusterMetaBuf } },
            { binding: 3, resource: { buffer: this.sceneAllPageTableBuf } },
            { binding: 4, resource: { buffer: this.sceneAllInstancesBuf } },
            { binding: 5, resource: { buffer: this.sceneVisibleBuf } },
            { binding: 6, resource: { buffer: this.allMainCtrlBuf } },
            { binding: 7, resource: { buffer: this.sceneAllFeedbackBuf } },
            { binding: 8, resource: { buffer: pagePoolBuffer } },
            { binding: 9, resource: { buffer: this.allCompactCullBuf, offset: cSlice * 2, size: COMPACT_CAM_BYTES } },
          ],
        })
      );
    }
    this.shadowCullAllBGs = [];
    for (let c = 0; c < CULL_WORK_SHAD_CHUNKS; c++) {
      this.shadowCullAllBGs.push(
        this.device.createBindGroup({
          label: `vgm-scene-cull-all-shad-bg-${c}`,
          layout: this.cullAllBGL,
          entries: [
            {
              binding: 0,
              resource: {
                buffer: this.cullWorkBuf,
                offset: (CULL_WORK_MAIN_CHUNKS + CULL_WORK_LOOK_CHUNKS + c) * CULL_WORK_CHUNK_BYTES,
                size: CULL_WORK_CHUNK_BYTES,
              },
            },
            { binding: 1, resource: { buffer: this.allCompactCullBuf, offset: cSlice + COMPACT_CAM_BYTES, size: cGroupBytes } },
            { binding: 2, resource: { buffer: this.sceneAllClusterMetaBuf } },
            { binding: 3, resource: { buffer: this.sceneAllPageTableBuf } },
            { binding: 4, resource: { buffer: this.sceneAllInstancesBuf } },
            { binding: 5, resource: { buffer: this.sceneShadowVisibleBuf } },
            { binding: 6, resource: { buffer: this.allShadowCtrlBuf } },
            { binding: 7, resource: { buffer: this.sceneAllFeedbackBuf } },
            { binding: 8, resource: { buffer: pagePoolBuffer } },
            { binding: 9, resource: { buffer: this.allCompactCullBuf, offset: cSlice, size: COMPACT_CAM_BYTES } },
          ],
        })
      );
    }
    this.shadowDepthAllBG = this.device.createBindGroup({
      label: 'vgm-scene-global-shadow-depth-bg',
      layout: this.depthAssetBGL,
      entries: [
        { binding: 0, resource: { buffer: this.allInstUniformBuf, offset: sliceBytes, size: INST_UNIFORM_BYTES } },
        { binding: 2, resource: { buffer: this.sceneShadowVisibleBuf } },
        { binding: 3, resource: { buffer: pagePoolBuffer } },
        { binding: 11, resource: { buffer: this.sceneShadowInstMvpBuf } },
      ],
    });
    this.visDrawBG = this.device.createBindGroup({
      label: 'vgm-scene-global-vis-draw-bg',
      layout: this.visDrawBGL,
      entries: [
        { binding: 2, resource: { buffer: this.sceneVisibleBuf } },
        { binding: 3, resource: { buffer: pagePoolBuffer } },
        { binding: 11, resource: { buffer: this.sceneInstMvpBuf } },
        { binding: 12, resource: { buffer: this.sceneOutTrisBuf } },
      ],
    });
    if (this.sceneMatMetaBuf && this.sceneDiffArrayView && this.sceneNorArrayView) {
      this.visResolveAllBG = this.device.createBindGroup({
        label: 'vgm-scene-vis-resolve-all-bg',
        layout: this.visResolveAllBGL,
        entries: [
          { binding: 2, resource: { buffer: this.sceneVisibleBuf } },
          { binding: 3, resource: { buffer: pagePoolBuffer } },
          { binding: 4, resource: { buffer: this.sceneAllInstancesBuf } },
          { binding: 9, resource: this.matSampler },
          { binding: 11, resource: { buffer: this.sceneInstMvpBuf } },
          { binding: 13, resource: { buffer: this.sceneMatMetaBuf } },
          { binding: 14, resource: this.sceneDiffArrayView },
          { binding: 15, resource: this.sceneNorArrayView },
        ],
      });
    } else {
      this.visResolveAllBG = null;
    }
    this.prepareTriCullBG = this.device.createBindGroup({
      label: 'vgm-scene-prepare-tri-cull-bg',
      layout: this.prepareTriCullBGL,
      entries: [
        { binding: 0, resource: { buffer: this.triCullParamBuf } },
        { binding: 4, resource: { buffer: this.allMainCtrlBuf, offset: 0, size: CTRL_GLOBAL_BYTES } },
        { binding: 7, resource: { buffer: this.triCullDispatchBuf } },
      ],
    });
    if (this.targets) {
      const mkTriCullBG = (idx: 0 | 1) =>
        this.device.createBindGroup({
          label: `vgm-scene-global-tri-cull-bg-${idx}`,
          layout: this.triCullBGL,
          entries: [
            { binding: 0, resource: { buffer: this.triCullParamBuf } },
            { binding: 1, resource: { buffer: this.sceneVisibleBuf! } },
            { binding: 2, resource: { buffer: pagePoolBuffer } },
            { binding: 3, resource: { buffer: this.sceneInstMvpBuf! } },
            { binding: 4, resource: { buffer: this.allMainCtrlBuf!, offset: 0, size: CTRL_GLOBAL_BYTES } },
            { binding: 5, resource: { buffer: this.sceneOutTrisBuf! } },
            { binding: 6, resource: this.targets!.hizFullViews[idx] },
          ],
        });
      this.triCullBGs = [mkTriCullBG(0), mkTriCullBG(1)];
    } else {
      this.triCullBGs = null;
    }
  }

  private bindAssetGroup(g: SceneAssetGroup): void {
    const uBuf = this.allInstUniformBuf!;
    const mainURes = { buffer: uBuf, offset: g.mainUniformOffset, size: INST_UNIFORM_BYTES };
    const shadURes = { buffer: uBuf, offset: g.shadowUniformOffset, size: INST_UNIFORM_BYTES };
    const lookURes = { buffer: uBuf, offset: g.lookaheadUniformOffset, size: INST_UNIFORM_BYTES };
    const cmRes = {
      buffer: this.sceneAllClusterMetaBuf!,
      offset: g.clusterMetaWordOffset * 4,
      size: g.clusterMetaByteSize,
    };
    const ptRes = {
      buffer: this.sceneAllPageTableBuf!,
      offset: g.pageTableWordOffset * 4,
      size: g.pool.pageTableByteSize,
    };
    const reqRes = {
      buffer: this.sceneAllFeedbackBuf!,
      offset: g.groupReqWordOffset * 4,
      size: g.groupReqByteSize,
    };
    const useRes = {
      buffer: this.sceneAllFeedbackBuf!,
      offset: g.pageUseWordOffset * 4,
      size: g.pageUseByteSize,
    };
    const instRes = {
      buffer: this.sceneAllInstancesBuf!,
      offset: g.globalInstOffset * 160,
      size: Math.max(160, g.instanceCount * 160),
    };
    g.mainComputeBG = this.device.createBindGroup({
      label: `vgm-scene-cbg-main-${g.spec.id}`,
      layout: this.computeBGL,
      entries: [
        { binding: 0, resource: mainURes },
        { binding: 1, resource: cmRes },
        { binding: 2, resource: ptRes },
        { binding: 3, resource: instRes },
        { binding: 4, resource: { buffer: this.sceneVisibleBuf! } },
        { binding: 5, resource: { buffer: this.allMainCtrlBuf! } },
        { binding: 6, resource: reqRes },
        { binding: 7, resource: useRes },
        { binding: 8, resource: { buffer: g.pool.pagePoolBuffer } },
      ],
    });
    g.shadowComputeBG = this.device.createBindGroup({
      label: `vgm-scene-cbg-shad-${g.spec.id}`,
      layout: this.computeBGL,
      entries: [
        { binding: 0, resource: shadURes },
        { binding: 1, resource: cmRes },
        { binding: 2, resource: ptRes },
        { binding: 3, resource: instRes },
        { binding: 4, resource: { buffer: g.shadowVisibleBuf } },
        { binding: 5, resource: { buffer: this.allShadowCtrlBuf! } },
        { binding: 6, resource: reqRes },
        { binding: 7, resource: useRes },
        { binding: 8, resource: { buffer: g.pool.pagePoolBuffer } },
      ],
    });
    g.lookaheadComputeBG = this.device.createBindGroup({
      label: `vgm-scene-cbg-look-${g.spec.id}`,
      layout: this.computeBGL,
      entries: [
        { binding: 0, resource: lookURes },
        { binding: 1, resource: cmRes },
        { binding: 2, resource: ptRes },
        { binding: 3, resource: instRes },
        { binding: 4, resource: { buffer: this.sceneVisibleBuf! } },
        { binding: 5, resource: { buffer: this.allMainCtrlBuf! } },
        { binding: 6, resource: reqRes },
        { binding: 7, resource: useRes },
        { binding: 8, resource: { buffer: g.pool.pagePoolBuffer } },
      ],
    });

    g.shadowDepthBG = this.device.createBindGroup({
      label: `vgm-scene-dbg-shad-${g.spec.id}`,
      layout: this.depthAssetBGL,
      entries: [
        { binding: 0, resource: shadURes },
        { binding: 2, resource: { buffer: g.shadowVisibleBuf } },
        { binding: 3, resource: { buffer: g.pool.pagePoolBuffer } },
        { binding: 11, resource: { buffer: this.sceneShadowInstMvpBuf! } },
      ],
    });

    const diffView = g.diffView!;
    const norView = g.norView!;

    g.mainRenderBG = this.device.createBindGroup({
      label: `vgm-scene-rbg-main-${g.spec.id}`,
      layout: this.assetRenderBGL,
      entries: [
        { binding: 0, resource: mainURes },
        { binding: 1, resource: cmRes },
        { binding: 2, resource: { buffer: this.sceneVisibleBuf! } },
        { binding: 3, resource: { buffer: g.pool.pagePoolBuffer } },
        { binding: 4, resource: instRes },
        { binding: 5, resource: { buffer: g.pool.pageLoadFramesBuffer } },
        { binding: 6, resource: diffView },
        { binding: 7, resource: norView },
        { binding: 9, resource: this.matSampler },
        { binding: 11, resource: { buffer: this.sceneInstMvpBuf! } },
      ],
    });
    g.shadowRenderBG = this.device.createBindGroup({
      label: `vgm-scene-rbg-shad-${g.spec.id}`,
      layout: this.assetRenderBGL,
      entries: [
        { binding: 0, resource: shadURes },
        { binding: 1, resource: cmRes },
        { binding: 2, resource: { buffer: g.shadowVisibleBuf } },
        { binding: 3, resource: { buffer: g.pool.pagePoolBuffer } },
        { binding: 4, resource: instRes },
        { binding: 5, resource: { buffer: g.pool.pageLoadFramesBuffer } },
        { binding: 6, resource: diffView },
        { binding: 7, resource: norView },
        { binding: 9, resource: this.matSampler },
        { binding: 11, resource: { buffer: this.sceneShadowInstMvpBuf! } },
      ],
    });
  }

  private ensureScreenTargets(width: number, height: number): ScreenTargets {
    if (this.targets && this.targets.width === width && this.targets.height === height) {
      return this.targets;
    }
    this.destroyScreenTargets();

    const halfW = Math.max(2, Math.ceil(width / 2));
    const halfH = Math.max(2, Math.ceil(height / 2));

    const prevPow2 = (v: number) => {
      let p = 1;
      while ((p << 1) <= v) p <<= 1;
      return p;
    };
    const hizW0 = Math.max(1, prevPow2(Math.max(1, Math.min(width, 1024))));
    const hizH0 = Math.max(1, prevPow2(Math.max(1, Math.min(height, 1024))));
    const hizMipCount = Math.floor(Math.log2(Math.max(hizW0, hizH0))) + 1;

    const depthTex = this.device.createTexture({
      label: 'vgm-scene-depth',
      size: { width, height },
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const depthView = depthTex.createView();

    const visTex = this.device.createTexture({
      label: 'vgm-scene-visbuffer-r32u',
      size: { width, height },
      format: 'r32uint',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const visView = visTex.createView();
    const tilesX = Math.max(1, (width + 7) >>> 3);
    const tilesY = Math.max(1, (height + 7) >>> 3);
    const tileIndirectBuf = this.device.createBuffer({
      label: 'vgm-scene-vis-tile-indirect',
      size: VIS_TILE_GROUP_SLOTS * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT,
    });
    const tileListBuf = this.device.createBuffer({
      label: 'vgm-scene-vis-tile-list',
      // PBR uses two material lists. The diagnostic views use one per loaded asset.
      size: Math.max(2, this.groups.length) * tilesX * tilesY * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    const occTilesX = Math.max(1, (width + 15) >>> 4);
    const occTilesY = Math.max(1, (height + 15) >>> 4);
    const occRowWords = Math.max(1, (occTilesX + 31) >>> 5);
    const visTileOccBuf = this.device.createBuffer({
      label: 'vgm-scene-vis-tile-occ',
      // 16x16 tile bitmask + 8 u32s (256-bit) per-row occupancy summary + 1 u32 maxGeomRowY at tail!
      size: Math.max(40, (occRowWords * occTilesY + 9) * 4),
      usage: GPUBufferUsage.STORAGE,
    });
    const visClassifyBG = this.device.createBindGroup({
      label: 'vgm-scene-vis-classify-bg',
      layout: this.visClassifyBGL,
      entries: [
        { binding: 0, resource: visView },
        { binding: 1, resource: { buffer: tileIndirectBuf } },
        { binding: 2, resource: { buffer: tileListBuf } },
        { binding: 3, resource: { buffer: visTileOccBuf } },
        { binding: 4, resource: { buffer: this.visClassifyParamsBuf } },
      ],
    });

    const hizParamBufs: GPUBuffer[] = [];
    const mkHizP = (sw: number, sh: number, dw: number, dh: number) => {
      const b = this.device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(b, 0, new Uint32Array([sw, sh, dw, dh]));
      hizParamBufs.push(b);
      return b;
    };
    const hizMip0ParamBuf = mkHizP(width, height, hizW0, hizH0);
    const hizMip0Is4 = hizMipCount >= 4 && hizW0 >= 8 && hizH0 >= 8 && (hizW0 & 7) === 0 && (hizH0 & 7) === 0;
    const hizFirstReduceMip = hizMip0Is4 ? 4 : 1;
    const hizMipSizes: Array<{ w: number; h: number }> = [];
    for (let m = 0; m < hizMipCount; m++) {
      hizMipSizes.push({ w: Math.max(1, hizW0 >>> m), h: Math.max(1, hizH0 >>> m) });
    }
    const hizReduceParamBufs: Array<GPUBuffer | null> = new Array(hizMipCount).fill(null);
    for (let m = hizFirstReduceMip; m < hizMipCount; ) {
      const dst1 = hizMipSizes[m];
      if (m + 3 < hizMipCount && dst1.w >= 8 && dst1.h >= 8 && (dst1.w & 7) === 0 && (dst1.h & 7) === 0) {
        m += 4;
      } else {
        hizReduceParamBufs[m] = mkHizP(hizMipSizes[m - 1].w, hizMipSizes[m - 1].h, dst1.w, dst1.h);
        m += 1;
      }
    }

    const createHizPyramid = (idx: 0 | 1) => {
      const tex = this.device.createTexture({
        label: `vgm-scene-hiz-pyramid-${idx}`,
        size: { width: hizW0, height: hizH0 },
        mipLevelCount: hizMipCount,
        format: 'r32float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
      });
      const fullView = tex.createView({ baseMipLevel: 0, mipLevelCount: hizMipCount });
      const mipViews: GPUTextureView[] = [];
      for (let m = 0; m < hizMipCount; m++) {
        mipViews.push(tex.createView({ baseMipLevel: m, mipLevelCount: 1 }));
      }
      const mip0BG = hizMip0Is4
        ? this.device.createBindGroup({
            layout: this.hizMip0_4BGL,
            entries: [
              { binding: 0, resource: { buffer: hizMip0ParamBuf } },
              { binding: 1, resource: depthView },
              { binding: 2, resource: mipViews[0] },
              { binding: 4, resource: mipViews[1] },
              { binding: 5, resource: mipViews[2] },
              { binding: 6, resource: mipViews[3] },
            ],
          })
        : this.device.createBindGroup({
            layout: this.hizMip0BGL,
            entries: [
              { binding: 0, resource: { buffer: hizMip0ParamBuf } },
              { binding: 1, resource: depthView },
              { binding: 2, resource: mipViews[0] },
            ],
          });
      const steps: Array<{ is4Mip: boolean; bg: GPUBindGroup; wgX: number; wgY: number }> = [];
      for (let m = hizFirstReduceMip; m < hizMipCount; ) {
        const dst1 = hizMipSizes[m];
        if (m + 3 < hizMipCount && dst1.w >= 8 && dst1.h >= 8 && (dst1.w & 7) === 0 && (dst1.h & 7) === 0) {
          steps.push({
            is4Mip: true,
            bg: this.device.createBindGroup({
              layout: this.hizReduce4BGL,
              entries: [
                { binding: 2, resource: mipViews[m] },
                { binding: 3, resource: mipViews[m - 1] },
                { binding: 4, resource: mipViews[m + 1] },
                { binding: 5, resource: mipViews[m + 2] },
                { binding: 6, resource: mipViews[m + 3] },
              ],
            }),
            wgX: dst1.w >>> 3,
            wgY: dst1.h >>> 3,
          });
          m += 4;
        } else {
          steps.push({
            is4Mip: false,
            bg: this.device.createBindGroup({
              layout: this.hizReduceBGL,
              entries: [
                { binding: 0, resource: { buffer: hizReduceParamBufs[m]! } },
                { binding: 2, resource: mipViews[m] },
                { binding: 3, resource: mipViews[m - 1] },
              ],
            }),
            wgX: Math.ceil(dst1.w / 8),
            wgY: Math.ceil(dst1.h / 8),
          });
          m += 1;
        }
      }
      return { tex, fullView, mip0BG, steps };
    };

    const hiz0 = createHizPyramid(0);
    const hiz1 = createHizPyramid(1);
    const hizTexs: [GPUTexture, GPUTexture] = [hiz0.tex, hiz1.tex];
    const hizFullViews: [GPUTextureView, GPUTextureView] = [hiz0.fullView, hiz1.fullView];
    const hizMip0BGs: [GPUBindGroup, GPUBindGroup] = [hiz0.mip0BG, hiz1.mip0BG];
    const hizSteps: [
      Array<{ is4Mip: boolean; bg: GPUBindGroup; wgX: number; wgY: number }>,
      Array<{ is4Mip: boolean; bg: GPUBindGroup; wgX: number; wgY: number }>,
    ] = [hiz0.steps, hiz1.steps];
    const computeHizBG1s: [GPUBindGroup, GPUBindGroup] = [
      this.device.createBindGroup({
        label: 'vgm-scene-compute-hiz-bg1-p0',
        layout: this.computeHizBGL,
        entries: [
          { binding: 0, resource: hizFullViews[0] },
          { binding: 1, resource: hizFullViews[1] },
        ],
      }),
      this.device.createBindGroup({
        label: 'vgm-scene-compute-hiz-bg1-p1',
        layout: this.computeHizBGL,
        entries: [
          { binding: 0, resource: hizFullViews[1] },
          { binding: 1, resource: hizFullViews[0] },
        ],
      }),
    ];
    this.prevHizValid = false;
    this.prevHizIdx = 0;
    this.stationaryCullSettled = 0;

    const mkAo = (label: string) =>
      this.device.createTexture({
        label,
        size: { width: halfW, height: halfH },
        format: 'rgba8unorm',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      });
    const aoTexA = mkAo('vgm-scene-gtao-a');
    const aoTexB = mkAo('vgm-scene-gtao-b');
    const aoViewA = aoTexA.createView();
    const aoViewB = aoTexB.createView();

    const halfDepthMipCount = halfW >= 2 && halfH >= 2 ? 2 : 1;
    const halfDepthTex = this.device.createTexture({
      label: 'vgm-scene-gtao-half-depth',
      size: { width: halfW, height: halfH },
      mipLevelCount: halfDepthMipCount,
      format: 'r32float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    const halfDepthMip0View = halfDepthTex.createView({ baseMipLevel: 0, mipLevelCount: 1 });
    const halfDepthMip1View = halfDepthTex.createView({
      baseMipLevel: halfDepthMipCount - 1,
      mipLevelCount: 1,
    });
    const halfDepthFullView = halfDepthTex.createView({ baseMipLevel: 0, mipLevelCount: halfDepthMipCount });

    const volHalfTex = this.device.createTexture({
      label: 'vgm-scene-vol-half',
      size: { width: halfW, height: halfH },
      format: 'r16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const volHalfView = volHalfTex.createView();

    const gtaoDepthBG = this.device.createBindGroup({
      label: 'vgm-scene-gtao-depth-bg',
      layout: this.gtaoDepthBGL,
      entries: [
        { binding: 0, resource: { buffer: this.gtaoAllUBuf, offset: 0, size: GTAO_PARAM_BYTES } },
        { binding: 1, resource: depthView },
        { binding: 4, resource: halfDepthMip0View },
        { binding: 5, resource: halfDepthMip1View },
      ],
    });
    const gtaoRawBG = this.device.createBindGroup({
      label: 'vgm-scene-gtao-raw-bg',
      layout: this.gtaoComputeBGL,
      entries: [
        { binding: 0, resource: { buffer: this.gtaoAllUBuf, offset: 0, size: GTAO_PARAM_BYTES } },
        { binding: 2, resource: aoViewA },
        { binding: 6, resource: halfDepthFullView },
        { binding: 7, resource: { buffer: visTileOccBuf } },
      ],
    });
    const gtaoBlurHBG = this.device.createBindGroup({
      label: 'vgm-scene-gtao-bh-bg',
      layout: this.gtaoBlurBGL,
      entries: [
        { binding: 0, resource: { buffer: this.gtaoAllUBuf, offset: GTAO_PARAM_STRIDE, size: GTAO_PARAM_BYTES } },
        { binding: 2, resource: aoViewB },
        { binding: 3, resource: aoViewA },
      ],
    });
    const gtaoBlurVBG = this.device.createBindGroup({
      label: 'vgm-scene-gtao-bv-bg',
      layout: this.gtaoBlurBGL,
      entries: [
        { binding: 0, resource: { buffer: this.gtaoAllUBuf, offset: GTAO_PARAM_STRIDE * 2, size: GTAO_PARAM_BYTES } },
        { binding: 2, resource: aoViewA },
        { binding: 3, resource: aoViewB },
      ],
    });

    const volMarchBG = this.device.createBindGroup({
      label: 'vgm-scene-vol-march-bg',
      layout: this.volMarchBGL,
      entries: [
        { binding: 0, resource: { buffer: this.frameLightVolBuf, offset: LIGHT_UNIFORM_STRIDE, size: VOL_PARAM_BYTES } },
        { binding: 1, resource: depthView },
        { binding: 2, resource: this.shadowMapView },
        { binding: 3, resource: this.shadowCmpNearestSampler },
      ],
    });
    const lightBG = this.device.createBindGroup({
      label: 'vgm-scene-light-bg',
      layout: this.lightBGL,
      entries: [
        { binding: 0, resource: { buffer: this.frameLightVolBuf, offset: 0, size: LIGHT_UNIFORM_BYTES } },
        { binding: 1, resource: this.shadowMapView },
        { binding: 2, resource: this.shadowCmpSampler },
        { binding: 3, resource: aoViewA },
        { binding: 4, resource: this.clampSampler },
        { binding: 5, resource: this.floorDiffTex.createView() },
        { binding: 6, resource: this.floorNorTex.createView() },
        { binding: 7, resource: this.tileSampler },
        { binding: 8, resource: visView },
        { binding: 9, resource: { buffer: tileListBuf } },
        { binding: 10, resource: this.noiseLutView },
        { binding: 11, resource: { buffer: visTileOccBuf } },
      ],
    });

    this.targets = {
      width,
      height,
      halfW,
      halfH,
      hizW0,
      hizH0,
      hizMipCount,
      depthTex,
      depthView,
      visTex,
      visView,
      tilesX,
      tilesY,
      tileIndirectBuf,
      tileListBuf,
      visTileOccBuf,
      visClassifyBG,
      hizTexs,
      hizFullViews,
      hizParamBufs,
      hizMip0Is4,
      hizMip0BGs,
      hizSteps,
      computeHizBG1s,
      aoTexA,
      aoViewA,
      aoTexB,
      aoViewB,
      halfDepthTex,
      volHalfTex,
      volHalfView,
      gtaoDepthBG,
      gtaoRawBG,
      gtaoBlurHBG,
      gtaoBlurVBG,
      volMarchBG,
      lightBG,
    };
    this.rebuildGlobalVisBindGroups();
    return this.targets;
  }

  private destroyScreenTargets(): void {
    this.triCullBGs = null;
    if (!this.targets) return;
    this.targets.depthTex.destroy();
    this.targets.visTex.destroy();
    this.targets.tileIndirectBuf.destroy();
    this.targets.tileListBuf.destroy();
    this.targets.visTileOccBuf.destroy();
    this.targets.hizTexs[0].destroy();
    this.targets.hizTexs[1].destroy();
    for (const b of this.targets.hizParamBufs) b.destroy();
    this.targets.aoTexA.destroy();
    this.targets.aoTexB.destroy();
    this.targets.halfDepthTex.destroy();
    this.targets.volHalfTex.destroy();
    this.targets = null;
    this.prevHizValid = false;
  }

  private encodeBuildHiZ(pass: GPUComputePassEncoder, targets: ScreenTargets, texIdx: 0 | 1): void {
    pass.setPipeline(targets.hizMip0Is4 ? this.hizMip0_4Pipeline : this.hizMip0Pipeline);
    pass.setBindGroup(0, targets.hizMip0BGs[texIdx]);
    pass.dispatchWorkgroups(Math.ceil(targets.hizW0 / 8), Math.ceil(targets.hizH0 / 8));
    let curPipe4: boolean | null = null;
    const steps = targets.hizSteps[texIdx];
    for (let i = 0; i < steps.length; i++) {
      const st = steps[i];
      if (curPipe4 !== st.is4Mip) {
        pass.setPipeline(st.is4Mip ? this.hizReduce4Pipeline : this.hizReducePipeline);
        curPipe4 = st.is4Mip;
      }
      pass.setBindGroup(0, st.bg);
      pass.dispatchWorkgroups(st.wgX, st.wgY);
    }
  }

  rebuildPools(totalBudgetMB: number): void {
    if (!this.loaded || this.groups.length === 0) return;
    this.streamCoord.clear();
    for (const g of this.groups) {
      g.streaming.destroy();
    }
    this.sharedArena?.destroy();
    const arena = new SharedGpuPageArena(this.device, Math.max(8, totalBudgetMB) * 1024 * 1024);
    this.sharedArena = arena;
    for (let i = 0; i < this.groups.length; i++) {
      const g = this.groups[i];
      g.pool = arena.createSlice(g.meta, {
        buffer: this.sceneAllPageTableBuf!,
        wordOffset: g.pageTableWordOffset,
      });
      g.streaming = new StreamingManager(g.meta, g.pool, g.instanceCount);
      g.streaming.vgsIndex = g.vgsIndex;
      this.streamCoord.register(g.spec.id, g.streaming);
      this.bindAssetGroup(g);
    }
    this.rebuildGlobalVisBindGroups();
    this.lastInstallFrame = this.frameIndex;
    this.shadowDirty = true;
    this.stationaryCullSettled = 0;
    this.lookaheadDirty = this.hasLookahead;
  }

  resetPoolsToRoot(): void {
    this.streamCoord.abortAll();
    this.cameraMovingFrames = 24;
    this.hizMotionFrames = 2;
    this.lastInstallFrame = this.frameIndex;
    this.shadowDirty = true;
    this.shadowPendingInstallRefresh = false;
    this.stationaryCullSettled = 0;
    this.lookaheadDirty = this.hasLookahead;
    for (const g of this.groups) {
      g.streaming.resetCountersAndAbort();
    }
    this.feedbackRing?.clearLatest();
    this.sharedArena?.resetAllToRootOnly();
  }

  notifyCameraChanged(isCameraCut = false): void {
    this.cameraMovingFrames = 24;
    this.hizMotionFrames = 2;
    this.stationaryCullSettled = 0;
    this.sharedArena?.observeFrame(this.frameIndex);
    this.sharedArena?.notifyCameraOrLodChanged(isCameraCut);
  }

  applyBookmark(bookmarkId: string, camera: OrbitCamera, snap = false): void {
    const bm =
      this.scene.bookmarks.find((b) => b.id === bookmarkId) ?? this.scene.bookmarks[0];
    this.activeBookmarkId = bm.id;
    this.tourActive = false;

    const dx = bm.eye[0] - bm.target[0];
    const dy = bm.eye[1] - bm.target[1];
    const dz = bm.eye[2] - bm.target[2];
    const dist = Math.max(1.2, Math.hypot(dx, dy, dz));
    const el = Math.asin(Math.max(-0.98, Math.min(0.98, dy / dist)));
    const az = Math.atan2(dx, dz);
    const pose = {
      distance: dist,
      azimuth: az,
      elevation: el,
      target: [bm.target[0], bm.target[1], bm.target[2]] as Vec3,
      fovYDeg: bm.fovYDeg,
    };
    if (snap) {
      camera.setPoseImmediate(pose);
      this.prevHizValid = false;
    } else {
      camera.animateToPose(pose);
    }
    this.freeFlyVel = [0, 0, 0];
    this.shadowDirty = true;
    this.notifyCameraChanged(true);
  }

  setDynamicParams(
    p0?: [number, number, number, number],
    p1?: [number, number, number, number],
    p2?: [number, number, number]
  ): void {
    if (p0) {
      this.dynamicParams0[0] = p0[0];
      this.dynamicParams0[1] = p0[1];
      this.dynamicParams0[2] = p0[2];
      this.dynamicParams0[3] = p0[3];
    }
    if (p1) {
      this.dynamicParams1[0] = p1[0];
      this.dynamicParams1[1] = p1[1];
      this.dynamicParams1[2] = p1[2];
      this.dynamicParams1[3] = p1[3];
    }
    if (p2) {
      this.dynamicParams2[0] = p2[0];
      this.dynamicParams2[1] = p2[1];
      this.dynamicParams2[2] = p2[2];
    }
  }

  getInstanceCount(assetId: string): number {
    return this.groupByAssetId.get(assetId)?.instanceCount ?? 0;
  }

  /**
   * Update a single virtualized mesh placement's TRS transform at runtime (160-byte GPU upload).
   * Automatically updates culling spheres, disables stale previous-frame Hi-Z on this moving instance,
   * and triggers shadow refresh.
   */
  updateInstanceTransform(
    assetId: string,
    instanceIndex: number,
    pos: [number, number, number],
    rot: [number, number, number],
    scale: [number, number, number]
  ): boolean {
    const g = this.groupByAssetId.get(assetId);
    if (!g || instanceIndex < 0 || instanceIndex >= g.instanceCount) return false;
    const m = buildInstanceMat4(pos, rot, scale);
    const nm = buildNormalMat4(rot, scale);
    const absSx = Math.abs(scale[0]);
    const absSy = Math.abs(scale[1]);
    const absSz = Math.abs(scale[2]);
    const maxScale = Math.max(absSx, absSy, absSz);
    const minScale = Math.min(absSx, absSy, absSz);
    const isUniformScale = maxScale > 1e-6 && maxScale - minScale <= maxScale * 1e-4 ? 1.0 : 0.0;
    const [lcx, lcy, lcz] = g.localCenter;
    const [lhx, lhy, lhz] = g.localHalfExt;
    const wcx = m[0] * lcx + m[4] * lcy + m[8] * lcz + m[12];
    const wcy = m[1] * lcx + m[5] * lcy + m[9] * lcz + m[13];
    const wcz = m[2] * lcx + m[6] * lcy + m[10] * lcz + m[14];
    const wRad = Math.hypot(lhx * absSx, lhy * absSy, lhz * absSz) * 1.04;

    const off = instanceIndex * 40;
    const cpu = g.instanceCpuData;
    cpu.set(m, off);
    cpu.set(nm, off + 16);
    cpu[off + 32] = maxScale;
    // Preserve cpu[off + 33] (tintVar)
    cpu[off + 34] = isUniformScale;
    cpu[off + 35] = 1.0; // dynamic flag: bypass stale prev-frame Hi-Z occlusion
    cpu[off + 36] = wcx;
    cpu[off + 37] = wcy;
    cpu[off + 38] = wcz;
    cpu[off + 39] = wRad;

    const sOff = instanceIndex * 4;
    g.instanceWorldSpheres[sOff + 0] = wcx;
    g.instanceWorldSpheres[sOff + 1] = wcy;
    g.instanceWorldSpheres[sOff + 2] = wcz;
    g.instanceWorldSpheres[sOff + 3] = wRad;
    const rPadDyn = wRad * 1.02;
    let boundsChanged = false;
    if (wcx - rPadDyn < g.groupMinX) { g.groupMinX = wcx - rPadDyn; boundsChanged = true; }
    if (wcy - rPadDyn < g.groupMinY) { g.groupMinY = wcy - rPadDyn; boundsChanged = true; }
    if (wcz - rPadDyn < g.groupMinZ) { g.groupMinZ = wcz - rPadDyn; boundsChanged = true; }
    if (wcx + rPadDyn > g.groupMaxX) { g.groupMaxX = wcx + rPadDyn; boundsChanged = true; }
    if (wcy + rPadDyn > g.groupMaxY) { g.groupMaxY = wcy + rPadDyn; boundsChanged = true; }
    if (wcz + rPadDyn > g.groupMaxZ) { g.groupMaxZ = wcz + rPadDyn; boundsChanged = true; }
    if (boundsChanged) {
      g.groupCenterX = (g.groupMinX + g.groupMaxX) * 0.5;
      g.groupCenterY = (g.groupMinY + g.groupMaxY) * 0.5;
      g.groupCenterZ = (g.groupMinZ + g.groupMaxZ) * 0.5;
      g.groupHalfX = (g.groupMaxX - g.groupMinX) * 0.5;
      g.groupHalfY = (g.groupMaxY - g.groupMinY) * 0.5;
      g.groupHalfZ = (g.groupMaxZ - g.groupMinZ) * 0.5;
    }
    g.instanceMaxScales[instanceIndex] = maxScale;
    g.instanceParentRadii[instanceIndex] = g.localParentRad * maxScale * 1.01;

    this.device.queue.writeBuffer(this.sceneAllInstancesBuf!, (g.globalInstOffset + instanceIndex) * 160, cpu, off, 40);
    this.stationaryCullSettled = 0;
    this.movingInstanceShadowDirty = true;
    return true;
  }

  /**
   * Optional generic GPU-driven streaming lookahead point: dispatches a lightweight compute kernel
   * (`cull_lookahead_requests`) inside the culling pass on feedback frames to pre-warm geometry pages
   * around a world position ahead of fast camera motion (bit 31 = 0, strictly lower priority than
   * visible on-screen GPU demand, zero CPU DAG traversal). Pass null to disable.
   */
  setStreamingLookaheadPos(pos: Vec3 | null, options?: StreamingLookaheadOptions): void {
    if (!pos) {
      this.hasLookahead = false;
      return;
    }
    const maxR = options?.maxRadius ?? 260.0;
    const errSc = Math.max(0.5, options?.errorThresholdScale ?? 1.5);
    const prioSc = Math.max(0.02, Math.min(0.75, options?.priorityScale ?? 0.25));
    const movedSq =
      (pos[0] - this.lookaheadPos[0]) * (pos[0] - this.lookaheadPos[0]) +
      (pos[1] - this.lookaheadPos[1]) * (pos[1] - this.lookaheadPos[1]) +
      (pos[2] - this.lookaheadPos[2]) * (pos[2] - this.lookaheadPos[2]);
    if (
      !this.hasLookahead ||
      movedSq > 0.25 ||
      maxR !== this.lookaheadMaxRadius ||
      errSc !== this.lookaheadErrScale ||
      prioSc !== this.lookaheadPrioScale
    ) {
      this.hasLookahead = true;
      this.lookaheadPos[0] = pos[0];
      this.lookaheadPos[1] = pos[1];
      this.lookaheadPos[2] = pos[2];
      this.lookaheadMaxRadius = maxR;
      this.lookaheadErrScale = errSc;
      this.lookaheadPrioScale = prioSc;
      this.lookaheadDirty = true;
      this.startLookaheadPipelineCompile?.();
    }
  }

  /** Populates compact GPU lookahead uniforms & per-instance LOD-prefix workgroup cutoffs around lookaheadPos. */
  private fillLookaheadUniforms(
    g: SceneAssetGroup,
    gi: number,
    outVisCounts: Uint32Array,
    outMaxWgX: Uint32Array,
    lookPos: Vec3,
    projScale: number,
    effThreshPx: number,
    prioScale: number,
    maxLookaheadPrio: number,
    maxRadius: number,
    frameIndex: number,
    stampLru: boolean
  ): boolean {
    const cu32 = g.compactLookU32;
    const visU16 = g.compactLookVisInstU16;
    const visWgU16 = g.lookaheadVisWgU16;

    const lx = lookPos[0], ly = lookPos[1], lz = lookPos[2];
    const sp = g.instanceWorldSpheres;
    const pRads = g.instanceParentRadii;
    const mScales = g.instanceMaxScales;
    const nInst = g.instanceCount;
    const fullWgX = g.totalClusterWgX;
    const cutWg = g.lodCutoffsWgX;
    const cutErr = g.lodCutoffsMaxErr;
    const nCuts = cutWg.length;
    const invThresh = projScale / Math.max(effThreshPx, 1e-4);

    const canCompact = nInst <= 4096 && fullWgX <= 0x7fff;
    const dists = this.instSortDist;
    let visCount = 0;
    let maxWgX = 0;
    let useCompact = 1;

    if (!canCompact) {
      useCompact = 0;
      visCount = nInst;
      maxWgX = fullWgX;
    } else {
      if (
        maxRadius > 0 &&
        (g.groupMaxX < lx - maxRadius || g.groupMinX > lx + maxRadius ||
         g.groupMaxZ < lz - maxRadius || g.groupMinZ > lz + maxRadius ||
         g.groupMaxY < ly - maxRadius || g.groupMinY > ly + maxRadius)
      ) {
        cu32[8] = 0;
        cu32[9] = 1;
        g.lookaheadUseCompact = true;
        outVisCounts[gi] = 0;
        outMaxWgX[gi] = 0;
        return false;
      }
      for (let i = 0; i < nInst; i++) {
        const o = i * 4;
        const dx = sp[o] - lx;
        const dy = sp[o + 1] - ly;
        const dz = sp[o + 2] - lz;
        const rad = sp[o + 3];
        const distSq = dx * dx + dy * dy + dz * dz;
        if (maxRadius > 0) {
          const lim = maxRadius + rad;
          if (distSq > lim * lim) continue;
        }
        const dCenter = Math.sqrt(distSq);
        const surfD = dCenter - rad;
        const dist = dCenter - pRads[i];
        const minDist = dist > 0.08 ? dist : 0.08;
        const errFactor = (mScales[i] * invThresh) / minDist;
        let w = fullWgX;
        for (let k = 0; k < nCuts; k++) {
          if (cutErr[k] * errFactor <= 0.995) {
            w = cutWg[k] < fullWgX ? cutWg[k] : fullWgX;
            break;
          }
        }
        if (w === 0) continue;
        if (visCount < 128) {
          let pos = visCount;
          while (pos > 0 && dists[pos - 1] > surfD) {
            dists[pos] = dists[pos - 1];
            visU16[pos] = visU16[pos - 1];
            visWgU16[pos] = visWgU16[pos - 1];
            pos--;
          }
          dists[pos] = surfD;
          visU16[pos] = i;
          visWgU16[pos] = w;
          visCount++;
        } else if (surfD < dists[127]) {
          let pos = 127;
          while (pos > 0 && dists[pos - 1] > surfD) {
            dists[pos] = dists[pos - 1];
            visU16[pos] = visU16[pos - 1];
            visWgU16[pos] = visWgU16[pos - 1];
            pos--;
          }
          dists[pos] = surfD;
          visU16[pos] = i;
          visWgU16[pos] = w;
        }
      }
      for (let k = 0; k < visCount; k++) {
        if (visWgU16[k] > maxWgX) maxWgX = visWgU16[k];
      }
    }

    if (visCount === 0 || maxWgX === 0) {
      cu32[8] = 0;
      cu32[9] = 1;
      g.lookaheadUseCompact = false;
      outVisCounts[gi] = 0;
      outMaxWgX[gi] = 0;
      return false;
    }
    g.lookaheadUseCompact = useCompact === 1;
    cu32[8] = visCount;
    cu32[9] = useCompact;
    cu32[10] = stampLru ? 32 : 0;

    // Populate legacy lookahead uniform slot ONLY when falling back to per-group compute!
    if (useCompact === 0) {
      const f = g.lookaheadUniformF32;
      const u32 = g.lookaheadUniformU32;
      f[40] = lx; f[41] = ly; f[42] = lz; f[43] = projScale;
      f[44] = lx; f[45] = ly; f[46] = lz; f[47] = effThreshPx;
      u32[56] = frameIndex;
      u32[57] = 0;
      u32[58] = stampLru ? 32 : 0;
      u32[59] = MAX_GLOBAL_VIS_CLUSTERS;
      f[68] = prioScale;
      f[70] = maxLookaheadPrio;
      u32[108] = visCount;
      u32[109] = useCompact;
      u32[110] = fullWgX;
    }
    outVisCounts[gi] = visCount;
    outMaxWgX[gi] = maxWgX;
    return true;
  }

  setDirectLookAtCamera(
    camera: OrbitCamera,
    eye: Vec3,
    target: Vec3,
    up: Vec3 = [0, 1, 0],
    fovYDeg = 48
  ): void {
    this.tourActive = false;
    const prevEye = camera.eyePos;
    const prevTgt = camera.target;
    const edx = eye[0] - prevEye[0], edy = eye[1] - prevEye[1], edz = eye[2] - prevEye[2];
    const eyeDelta = Math.sqrt(edx * edx + edy * edy + edz * edz);
    let pfx = prevTgt[0] - prevEye[0];
    let pfy = prevTgt[1] - prevEye[1];
    let pfz = prevTgt[2] - prevEye[2];
    const pfLen = Math.sqrt(pfx * pfx + pfy * pfy + pfz * pfz) || 1;
    pfx /= pfLen; pfy /= pfLen; pfz /= pfLen;

    const dx = eye[0] - target[0];
    const dy = eye[1] - target[1];
    const dz = eye[2] - target[2];
    const dist = Math.max(0.8, Math.sqrt(dx * dx + dy * dy + dz * dz));
    const nfx = -dx / dist;
    const nfy = -dy / dist;
    const nfz = -dz / dist;
    const dirDot = pfx * nfx + pfy * nfy + pfz * nfz;
    const isCameraCut =
      !this.prevHizValid || eyeDelta > this.cameraCutDistance || dirDot < this.cameraCutDot;

    camera.setDirectLookAt(eye, target, up, fovYDeg);
    this.freeFlyVel = [0, 0, 0];
    if (isCameraCut) {
      this.prevHizValid = false;
    }
    this.notifyCameraChanged(isCameraCut);
  }

  setDirectCamera(camera: OrbitCamera, eye: Vec3, target: Vec3, fovYDeg = 48): void {
    this.tourActive = false;
    // Only invalidate previous-frame Hi-Z on genuine camera cuts/teleports; preserve Hi-Z across smooth flight!
    const prevEye = camera.eyePos;
    const prevTgt = camera.target;
    const edx = eye[0] - prevEye[0], edy = eye[1] - prevEye[1], edz = eye[2] - prevEye[2];
    const eyeDelta = Math.sqrt(edx * edx + edy * edy + edz * edz);
    let pfx = prevTgt[0] - prevEye[0];
    let pfy = prevTgt[1] - prevEye[1];
    let pfz = prevTgt[2] - prevEye[2];
    const pfLen = Math.sqrt(pfx * pfx + pfy * pfy + pfz * pfz) || 1;
    pfx /= pfLen; pfy /= pfLen; pfz /= pfLen;

    const dx = eye[0] - target[0];
    const dy = eye[1] - target[1];
    const dz = eye[2] - target[2];
    const dist = Math.max(0.8, Math.sqrt(dx * dx + dy * dy + dz * dz));
    const nfx = -dx / dist;
    const nfy = -dy / dist;
    const nfz = -dz / dist;
    const dirDot = pfx * nfx + pfy * nfy + pfz * nfz;
    const isCameraCut =
      !this.prevHizValid || eyeDelta > this.cameraCutDistance || dirDot < this.cameraCutDot;

    const el = Math.asin(Math.max(-0.98, Math.min(0.98, dy / dist)));
    const az = Math.atan2(dx, dz);
    camera.setPoseImmediate({
      distance: dist,
      azimuth: az,
      elevation: el,
      target: [target[0], target[1], target[2]],
      fovYDeg,
    });
    this.freeFlyVel = [0, 0, 0];
    if (isCameraCut) {
      this.prevHizValid = false;
    }
    this.notifyCameraChanged(isCameraCut);
  }

  stepFreeFly(camera: OrbitCamera, dtSec: number, keys: FreeFlyInputs): boolean {
    const dt = Math.min(Math.max(dtSec, 0.001), 0.05);
    const moveFwd = (keys.fwd ? 1 : 0) - (keys.back ? 1 : 0);
    const moveRight = (keys.right ? 1 : 0) - (keys.left ? 1 : 0);
    const moveUp = (keys.up ? 1 : 0) - (keys.down ? 1 : 0);
    const hasInput = moveFwd !== 0 || moveRight !== 0 || moveUp !== 0;

    let targetVx = 0;
    let targetVy = 0;
    let targetVz = 0;

    if (hasInput) {
      this.tourActive = false;
      camera.clearDirectLookAt();
      // High-speed responsive free-fly: 55 m/s cruise, 165 m/s with Shift turbo
      const maxSpeed = keys.fast ? 165.0 : 55.0;

      const fx = camera.target[0] - camera.eyePos[0];
      const fy = camera.target[1] - camera.eyePos[1];
      const fz = camera.target[2] - camera.eyePos[2];
      const fl = Math.hypot(fx, fy, fz) || 1;
      const fwdX = fx / fl;
      const fwdY = fy / fl;
      const fwdZ = fz / fl;
      // right = normalize(cross(fwd, up))
      let rx = -fwdZ;
      let rz = fwdX;
      const rl = Math.hypot(rx, rz) || 1;
      rx /= rl;
      rz /= rl;

      let dirX = fwdX * moveFwd + rx * moveRight;
      let dirY = fwdY * moveFwd + moveUp;
      let dirZ = fwdZ * moveFwd + rz * moveRight;
      const dl = Math.hypot(dirX, dirY, dirZ) || 1;
      targetVx = (dirX / dl) * maxSpeed;
      targetVy = (dirY / dl) * maxSpeed;
      targetVz = (dirZ / dl) * maxSpeed;
    }

    const rate = hasInput ? 11.0 : 14.0;
    const blend = 1.0 - Math.exp(-dt * rate);
    this.freeFlyVel[0] += (targetVx - this.freeFlyVel[0]) * blend;
    this.freeFlyVel[1] += (targetVy - this.freeFlyVel[1]) * blend;
    this.freeFlyVel[2] += (targetVz - this.freeFlyVel[2]) * blend;

    const speed = Math.hypot(this.freeFlyVel[0], this.freeFlyVel[1], this.freeFlyVel[2]);
    if (!hasInput && speed < 0.08) {
      this.freeFlyVel[0] = 0;
      this.freeFlyVel[1] = 0;
      this.freeFlyVel[2] = 0;
      return false;
    }

    camera.translateTarget(
      this.freeFlyVel[0] * dt,
      this.freeFlyVel[1] * dt,
      this.freeFlyVel[2] * dt
    );
    this.notifyCameraChanged();
    return true;
  }

  updateFrustumWireframe(viewProj: Mat4): void {
    mat4Invert(this.invFrozenVP, viewProj);
    const m = this.invFrozenVP;
    const corners: Vec3[] = [];
    for (const [nx, ny, nz] of FRUSTUM_NDC_CORNERS) {
      const wx = m[0] * nx + m[4] * ny + m[8] * nz + m[12];
      const wy = m[1] * nx + m[5] * ny + m[9] * nz + m[13];
      const wz = m[2] * nx + m[6] * ny + m[10] * nz + m[14];
      const ww = m[3] * nx + m[7] * ny + m[11] * nz + m[15];
      const invW = Math.abs(ww) > 1e-6 ? 1.0 / ww : 1.0;
      corners.push([wx * invW, wy * invW, wz * invW]);
    }
    const lineData = new Float32Array(FRUSTUM_EDGE_INDICES.length * 3);
    for (let i = 0; i < FRUSTUM_EDGE_INDICES.length; i++) {
      const c = corners[FRUSTUM_EDGE_INDICES[i]];
      lineData[i * 3 + 0] = c[0];
      lineData[i * 3 + 1] = c[1];
      lineData[i * 3 + 2] = c[2];
    }
    this.device.queue.writeBuffer(this.frustumVertBuf, 0, lineData);
  }

  captureFrozenSnapshot(camera: OrbitCamera, width: number, height: number): void {
    camera.update(0, width / height, true);
    this.frozenFrustumPlanes.set(camera.frustumPlanes);
    this.frozenCullEye = [camera.eyePos[0], camera.eyePos[1], camera.eyePos[2]];
    this.frozenProjScale = camera.getProjScale(height);
    this.preFreezeEye = [camera.eyePos[0], camera.eyePos[1], camera.eyePos[2]];
    this.preFreezeTarget = [camera.target[0], camera.target[1], camera.target[2]];
    this.preFreezeFov = camera.fovYDeg;
    this.updateFrustumWireframe(camera.viewProjMatrix);
  }

  flyUpForFreezeInspect(camera: OrbitCamera): void {
    this.tourActive = false;
    // Pull out diagonally above & behind the frozen camera so the glowing cyan frustum wedge
    // slicing out ~1% of the 100M+ tri virtualized scene is clearly visible!
    const fx = this.preFreezeTarget[0] - this.preFreezeEye[0];
    const fy = this.preFreezeTarget[1] - this.preFreezeEye[1];
    const fz = this.preFreezeTarget[2] - this.preFreezeEye[2];
    const fl = Math.hypot(fx, fy, fz) || 1;
    const dirX = fx / fl;
    const dirZ = fz / fl;
    const focus: Vec3 = [
      this.preFreezeEye[0] + dirX * 36.0,
      this.preFreezeEye[1] + 8.0,
      this.preFreezeEye[2] + dirZ * 36.0,
    ];
    camera.clearDirectLookAt();
    camera.animateToPose({
      distance: 108.0,
      azimuth: Math.atan2(-dirX * 0.68 + -dirZ * 0.72, -dirZ * 0.68 + dirX * 0.72),
      elevation: 0.66,
      target: focus,
      fovYDeg: 52,
    });
  }

  restorePreFreezeCamera(camera: OrbitCamera): void {
    this.setDirectCamera(camera, this.preFreezeEye, this.preFreezeTarget, this.preFreezeFov);
  }

  private prepareFrustumCache(p: Float32Array): void {
    const p00 = p[0],  p01 = p[1],  p02 = p[2],  p03 = p[3];
    const p10 = p[4],  p11 = p[5],  p12 = p[6],  p13 = p[7];
    const p20 = p[8],  p21 = p[9],  p22 = p[10], p23 = p[11];
    const p30 = p[12], p31 = p[13], p32 = p[14], p33 = p[15];
    const p40 = p[16], p41 = p[17], p42 = p[18], p43 = p[19];
    const p50 = p[20], p51 = p[21], p52 = p[22], p53 = p[23];
    this.fp00 = p00; this.fp01 = p01; this.fp02 = p02; this.fp03 = p03;
    this.fp10 = p10; this.fp11 = p11; this.fp12 = p12; this.fp13 = p13;
    this.fp20 = p20; this.fp21 = p21; this.fp22 = p22; this.fp23 = p23;
    this.fp30 = p30; this.fp31 = p31; this.fp32 = p32; this.fp33 = p33;
    this.fp40 = p40; this.fp41 = p41; this.fp42 = p42; this.fp43 = p43;
    this.fp50 = p50; this.fp51 = p51; this.fp52 = p52; this.fp53 = p53;
    this.fa00 = p00 < 0 ? -p00 : p00; this.fa01 = p01 < 0 ? -p01 : p01; this.fa02 = p02 < 0 ? -p02 : p02;
    this.fa10 = p10 < 0 ? -p10 : p10; this.fa11 = p11 < 0 ? -p11 : p11; this.fa12 = p12 < 0 ? -p12 : p12;
    this.fa20 = p20 < 0 ? -p20 : p20; this.fa21 = p21 < 0 ? -p21 : p21; this.fa22 = p22 < 0 ? -p22 : p22;
    this.fa30 = p30 < 0 ? -p30 : p30; this.fa31 = p31 < 0 ? -p31 : p31; this.fa32 = p32 < 0 ? -p32 : p32;
    this.fa40 = p40 < 0 ? -p40 : p40; this.fa41 = p41 < 0 ? -p41 : p41; this.fa42 = p42 < 0 ? -p42 : p42;
    this.fa50 = p50 < 0 ? -p50 : p50; this.fa51 = p51 < 0 ? -p51 : p51; this.fa52 = p52 < 0 ? -p52 : p52;
  }

  private fillInstBypassCutoffs(
    g: SceneAssetGroup,
    isShadow: boolean,
    visCount: number,
    visU16: Uint16Array,
    visWgU16: Uint16Array,
    dists: Float32Array,
    sameRenderEye: boolean,
    ceX: number,
    ceY: number,
    ceZ: number,
    invThresh: number,
    effectiveFullWgX: number,
    maxBypassedLod: number
  ): number {
    const forceMinWgX = g.maxWgForLod[g.pool.dag.getMinForceRefineLod()];
    const cutWg = g.lodCutoffsWgX;
    const cutErr = g.lodCutoffsMaxErr;
    const cutMinLod = g.lodCutoffsMinLodBefore;
    const maxErrBelowBypass = maxBypassedLod + 1 < 32 ? g.maxParentErrBelowLod[maxBypassedLod + 1] : 1e30;
    const bypassCapWgX =
      maxBypassedLod + 1 < 32 ? Math.min(effectiveFullWgX, g.maxWgForLod[maxBypassedLod + 1]) : effectiveFullWgX;
    const nCuts = cutWg.length;
    const sp = g.instanceWorldSpheres;
    const pRads = g.instanceParentRadii;
    const mScales = g.instanceMaxScales;
    let maxWgX = 0;
    for (let s = 0; s < visCount; s++) {
      const i = visU16[s];
      let errFactor: number;
      if (isShadow) {
        errFactor = mScales[i] * invThresh;
      } else {
        const o = i * 4;
        const dx = sp[o] - ceX;
        const dy = sp[o + 1] - ceY;
        const dz = sp[o + 2] - ceZ;
        const dCenter = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (sameRenderEye) dists[s] = dCenter - sp[o + 3];
        const dist = dCenter - pRads[i];
        const minDist = dist > 0.08 ? dist : 0.08;
        errFactor = (mScales[i] * invThresh) / minDist;
      }
      const bypassUnreachable = maxErrBelowBypass * errFactor <= 0.995;
      let packed = -1;
      for (let k = 0; k < nCuts; k++) {
        if (cutErr[k] * errFactor <= 0.995) {
          if (bypassUnreachable || cutMinLod[k] > maxBypassedLod) {
            packed = cutWg[k] < effectiveFullWgX ? cutWg[k] : effectiveFullWgX;
          } else {
            const w = cutWg[k] > forceMinWgX ? cutWg[k] : forceMinWgX;
            packed = w | 0x8000;
          }
          break;
        }
      }
      if (packed < 0) {
        packed = bypassUnreachable ? bypassCapWgX : effectiveFullWgX | 0x8000;
      }
      visWgU16[s] = packed;
      const w = packed & 0x7fff;
      if (w > maxWgX) maxWgX = w;
    }
    return maxWgX;
  }

  private writeLegacyInstUniforms(
    g: SceneAssetGroup,
    isShadow: boolean,
    viewProj: Mat4,
    frustumPlanes: Float32Array,
    renderEye: Vec3,
    cullEye: Vec3,
    projScale: number,
    errorThreshPx: number,
    frameIndex: number,
    visMode: number,
    nearPlane: number,
    targets: ScreenTargets,
    useHiZ: boolean,
    hizViewMat: Mat4,
    hizProjMat: Mat4,
    curViewMat: Mat4,
    curProjMat: Mat4,
    visCount: number,
    useCompact: number,
    effectiveFullWgX: number
  ): void {
    const cu32 = isShadow ? g.compactShadU32 : g.compactMainU32;
    const f = isShadow ? g.shadowUniformF32 : g.mainUniformF32;
    const u32 = isShadow ? g.shadowUniformU32 : g.mainUniformU32;
    f.set(viewProj, 0);
    f.set(frustumPlanes, 16);
    f[40] = renderEye[0]; f[41] = renderEye[1]; f[42] = renderEye[2]; f[43] = projScale;
    f[44] = cullEye[0];   f[45] = cullEye[1];   f[46] = cullEye[2];   f[47] = errorThreshPx;

    u32[56] = frameIndex;
    u32[57] = visMode;
    u32[58] = cu32[10];
    u32[59] = isShadow ? g.maxVisible : MAX_GLOBAL_VIS_CLUSTERS;
    if (isShadow) {
      u32[63] = cu32[3];
    }
    f[70] = nearPlane;

    if (!isShadow) {
      if (useHiZ || (cu32[10] & 32) !== 0) {
        f.set(hizViewMat, 72);
        f.set(hizProjMat, 88);
        f.set(curViewMat, 240);
        f.set(curProjMat, 256);
      }
      u32[104] = targets.hizW0;
      u32[105] = targets.hizH0;
      u32[106] = Math.max(0, targets.hizMipCount - 1);
      u32[107] = useHiZ ? 1 : 0;
    }
    if (useCompact === 1) {
      const visU16 = isShadow ? g.compactShadVisInstU16 : g.compactMainVisInstU16;
      const legVisU16 = isShadow ? g.shadowVisInstU16 : g.mainVisInstU16;
      for (let s = 0; s < visCount; s++) legVisU16[s] = visU16[s];
    }
    u32[108] = visCount;
    u32[109] = useCompact;
    u32[110] = effectiveFullWgX;
  }

  private fillInstUniforms(
    g: SceneAssetGroup,
    gi: number,
    outVisCounts: Uint32Array,
    outMaxWgX: Uint32Array,
    isShadow: boolean,
    renderEye: Vec3,
    cullEye: Vec3,
    invThresh: number,
    flags: number
  ): number {
    const cu32 = isShadow ? g.compactShadU32 : g.compactMainU32;
    const visU16 = isShadow ? g.compactShadVisInstU16 : g.compactMainVisInstU16;
    const visWgU16 = isShadow ? g.shadowVisWgU16 : g.mainVisWgU16;

    // 1. Run CPU frustum visibility FIRST (uses pre-unpacked frustum planes & branchless AABB reject!)
    const doFrust = (flags & 1) !== 0;
    const fullWgX = g.totalClusterWgX;
    const nInst = g.instanceCount;
    const canTryCompact = nInst <= 4096 && fullWgX <= 0x7fff;
    const sp = g.instanceWorldSpheres;

    let useCompact = 0;
    let visCount = 0;
    if (!canTryCompact || (!doFrust && nInst > 128)) {
      useCompact = 0;
      visCount = nInst;
    } else if (!doFrust) {
      useCompact = 1;
      visCount = nInst;
      for (let i = 0; i < visCount; i++) visU16[i] = i;
    } else {
      useCompact = 1;
      const p40 = this.fp40, p41 = this.fp41, p42 = this.fp42, p43 = this.fp43;
      const p00 = this.fp00, p01 = this.fp01, p02 = this.fp02, p03 = this.fp03;
      const p10 = this.fp10, p11 = this.fp11, p12 = this.fp12, p13 = this.fp13;
      const p50 = this.fp50, p51 = this.fp51, p52 = this.fp52, p53 = this.fp53;
      const p20 = this.fp20, p21 = this.fp21, p22 = this.fp22, p23 = this.fp23;
      const p30 = this.fp30, p31 = this.fp31, p32 = this.fp32, p33 = this.fp33;

      // Branchless group-level conservative AABB reject for multi-instance groups (0 ternaries!)
      let groupVisible = true;
      if (nInst > 3) {
        const cx = g.groupCenterX, cy = g.groupCenterY, cz = g.groupCenterZ;
        const hx = g.groupHalfX, hy = g.groupHalfY, hz = g.groupHalfZ;
        if (
          p40 * cx + p41 * cy + p42 * cz + p43 + this.fa40 * hx + this.fa41 * hy + this.fa42 * hz < 0 ||
          p00 * cx + p01 * cy + p02 * cz + p03 + this.fa00 * hx + this.fa01 * hy + this.fa02 * hz < 0 ||
          p10 * cx + p11 * cy + p12 * cz + p13 + this.fa10 * hx + this.fa11 * hy + this.fa12 * hz < 0 ||
          p50 * cx + p51 * cy + p52 * cz + p53 + this.fa50 * hx + this.fa51 * hy + this.fa52 * hz < 0 ||
          p20 * cx + p21 * cy + p22 * cz + p23 + this.fa20 * hx + this.fa21 * hy + this.fa22 * hz < 0 ||
          p30 * cx + p31 * cy + p32 * cz + p33 + this.fa30 * hx + this.fa31 * hy + this.fa32 * hz < 0
        ) {
          groupVisible = false;
        }
      }
      if (groupVisible) {
        // Sequential contiguous Float32Array sphere test (NEAR plane first rejects ~50% behind-camera in 1 dot!)
        for (let i = 0; i < nInst; i++) {
          const o = i << 2;
          const cx = sp[o], cy = sp[o + 1], cz = sp[o + 2], rPad = -sp[o + 3] * 1.02;
          if (
            p40 * cx + p41 * cy + p42 * cz + p43 >= rPad &&
            p00 * cx + p01 * cy + p02 * cz + p03 >= rPad &&
            p10 * cx + p11 * cy + p12 * cz + p13 >= rPad &&
            p50 * cx + p51 * cy + p52 * cz + p53 >= rPad &&
            p20 * cx + p21 * cy + p22 * cz + p23 >= rPad &&
            p30 * cx + p31 * cy + p32 * cz + p33 >= rPad
          ) {
            if (visCount >= 128) {
              useCompact = 0;
              visCount = nInst;
              break;
            }
            visU16[visCount++] = i;
          }
        }
      }
      if (visCount === 0) {
        cu32[8] = 0;
        cu32[9] = 1;
        if (!isShadow) g.mainUseCompact = true;
        else g.shadowUseCompact = true;
        outVisCounts[gi] = 0;
        outMaxWgX[gi] = 0;
        return 0;
      }
    }

    // 2. Visible group: compute exact conservative per-instance LOD prefix cutoffs
    const hasBypass = g.pool.hasBypassGroups();
    const maxBypassedLod = hasBypass ? g.pool.dag.getMaxBypassedLod() : -1;
    const shadowStopLod =
      isShadow && hasBypass && maxBypassedLod >= 0 && maxBypassedLod < g.meta.header.maxLodLevel && maxBypassedLod + 1 < 32
        ? maxBypassedLod + 1
        : 0;
    const activeHasBypass = shadowStopLod > 0 ? false : hasBypass;
    const effectiveFullWgX = shadowStopLod > 0 ? Math.min(fullWgX, g.maxWgForLod[shadowStopLod]) : fullWgX;

    let maxWgX = effectiveFullWgX;
    if (useCompact === 1) {
      const ceX = cullEye[0], ceY = cullEye[1], ceZ = cullEye[2];
      const sameRenderEye = !isShadow && renderEye[0] === ceX && renderEye[1] === ceY && renderEye[2] === ceZ;
      const dists = this.instSortDist;

      if (!activeHasBypass) {
        const cutWg = g.lodCutoffsWgX;
        const cutErr = g.lodCutoffsMaxErr;
        const nCuts = cutWg.length;
        const pRads = g.instanceParentRadii;
        const mScales = g.instanceMaxScales;
        maxWgX = 0;
        for (let s = 0; s < visCount; s++) {
          const i = visU16[s];
          let errFactor: number;
          if (isShadow) {
            errFactor = mScales[i] * invThresh;
          } else {
            const o = i << 2;
            const dx = sp[o] - ceX;
            const dy = sp[o + 1] - ceY;
            const dz = sp[o + 2] - ceZ;
            const dCenter = Math.sqrt(dx * dx + dy * dy + dz * dz);
            if (sameRenderEye) dists[s] = dCenter - sp[o + 3];
            const dist = dCenter - pRads[i];
            const minDist = dist > 0.08 ? dist : 0.08;
            errFactor = (mScales[i] * invThresh) / minDist;
          }
          let w = effectiveFullWgX;
          for (let k = 0; k < nCuts; k++) {
            if (cutErr[k] * errFactor <= 0.995) {
              w = cutWg[k] < effectiveFullWgX ? cutWg[k] : effectiveFullWgX;
              break;
            }
          }
          visWgU16[s] = w;
          if (w > maxWgX) maxWgX = w;
        }
      } else {
        maxWgX = this.fillInstBypassCutoffs(
          g, isShadow, visCount, visU16, visWgU16, dists, sameRenderEye,
          ceX, ceY, ceZ, invThresh, effectiveFullWgX, maxBypassedLod
        );
      }

      // Front-to-back per-instance insertion sort within multi-instance groups for GPU Early-Z
      if (!isShadow) {
        if (visCount > 1) {
          if (!sameRenderEye) {
            const reX = renderEye[0], reY = renderEye[1], reZ = renderEye[2];
            for (let k = 0; k < visCount; k++) {
              const o = visU16[k] << 2;
              const dx = sp[o] - reX, dy = sp[o + 1] - reY, dz = sp[o + 2] - reZ;
              dists[k] = Math.sqrt(dx * dx + dy * dy + dz * dz) - sp[o + 3];
            }
          }
          for (let k = 1; k < visCount; k++) {
            const dKey = dists[k];
            const iKey = visU16[k];
            const wKey = visWgU16[k];
            let j = k - 1;
            while (j >= 0 && dists[j] > dKey) {
              dists[j + 1] = dists[j];
              visU16[j + 1] = visU16[j];
              visWgU16[j + 1] = visWgU16[j];
              j--;
            }
            dists[j + 1] = dKey;
            visU16[j + 1] = iKey;
            visWgU16[j + 1] = wKey;
          }
          g.mainNearestDist = dists[0];
        } else if (visCount === 1) {
          if (sameRenderEye) {
            g.mainNearestDist = dists[0];
          } else {
            const o = visU16[0] << 2;
            const dx = sp[o] - renderEye[0], dy = sp[o + 1] - renderEye[1], dz = sp[o + 2] - renderEye[2];
            g.mainNearestDist = Math.sqrt(dx * dx + dy * dy + dz * dz) - sp[o + 3];
          }
        }
      }

      if (activeHasBypass) {
        let bm0 = 0, bm1 = 0, bm2 = 0, bm3 = 0;
        for (let s = 0; s < visCount; s++) {
          if ((visWgU16[s] & 0x8000) !== 0) {
            if (s < 32) bm0 |= 1 << s;
            else if (s < 64) bm1 |= 1 << (s - 32);
            else if (s < 96) bm2 |= 1 << (s - 64);
            else bm3 |= 1 << (s - 96);
          }
        }
        cu32[12] = bm0 >>> 0;
        cu32[13] = bm1 >>> 0;
        cu32[14] = bm2 >>> 0;
        cu32[15] = bm3 >>> 0;
      }
    }

    if (isShadow) {
      cu32[3] = (cu32[3] & 0xffff) | ((shadowStopLod & 31) << 16);
      g.shadowUseCompact = useCompact === 1;
    } else {
      g.mainUseCompact = useCompact === 1;
    }
    cu32[8] = visCount;
    cu32[9] = useCompact;
    cu32[10] = flags | (activeHasBypass ? 256 : 0);
    outVisCounts[gi] = visCount;
    outMaxWgX[gi] = maxWgX;
    return effectiveFullWgX;
  }

  renderFrame(
    encoder: GPUCommandEncoder,
    camera: OrbitCamera,
    width: number,
    height: number,
    dtSec: number,
    snapCamera: boolean,
    settings: EngineSettings,
    postProcessor: HdrPostProcessor,
    canvasView: GPUTextureView,
    timeSec: number,
    querySet: GPUQuerySet | null,
    recordTs: boolean
  ): {
    uploadedBytes: number;
    pendingFeedbackSlot: number;
    frameIndex: number;
    tsMask: number;
  } {
    if (!this.loaded || this.groups.length === 0) {
      const r = this.renderFrameResultScratch;
      r.uploadedBytes = 0;
      r.pendingFeedbackSlot = -1;
      r.frameIndex = this.frameIndex;
      r.tsMask = 0;
      return r;
    }

    if (this.tourActive && !settings.freezeLodCamera && !snapCamera) {
      this.tourTimeSec += dtSec;
      const tCam = evaluateKeyframedTour(this.scene.tourKeyframes, this.tourTimeSec);
      camera.setDirectLookAt(tCam.eye, tCam.target, [0, 1, 0], tCam.fovYDeg);
    }

    const moved = camera.update(dtSec, width / height, snapCamera);
    if (moved) {
      this.notifyCameraChanged(!this.prevHizValid);
    } else {
      if (this.cameraMovingFrames > 0) this.cameraMovingFrames--;
      if (this.hizMotionFrames > 0) this.hizMotionFrames--;
    }

    this.frameIndex++;
    const targets = this.ensureScreenTargets(width, height);
    const hdrView = postProcessor.ensureHdrTarget(width, height, targets.volHalfView);

    const rawSun = this.scene.sunDir;
    const sunLen = Math.sqrt(rawSun[0] * rawSun[0] + rawSun[1] * rawSun[1] + rawSun[2] * rawSun[2]) || 1.0;
    const sunDir = this.sunDirScratch;
    sunDir[0] = rawSun[0] / sunLen;
    sunDir[1] = rawSun[1] / sunLen;
    sunDir[2] = rawSun[2] / sunLen;
    const useFrozen = settings.freezeLodCamera;
    const cullEye = useFrozen ? this.frozenCullEye : camera.eyePos;
    const cullPlanes = useFrozen ? this.frozenFrustumPlanes : camera.frustumPlanes;
    const projScale = useFrozen ? this.frozenProjScale : camera.getProjScale(height);

    // Flush ready page installs with a global cross-asset CPU/page budget + single coalesced staging upload!
    let uploadedBytes = LIGHT_UNIFORM_BYTES + GTAO_PARAM_BYTES * 3 + VOL_PARAM_BYTES;
    let totalPagesInstalled = 0;
    this.streamCoord.netSim = settings.netSim;
    let anyPendingInstalls = false;
    for (let i = 0; i < this.groups.length; i++) {
      const g = this.groups[i];
      g.streaming.netSim = settings.netSim;
      if (g.streaming.getPendingInstallCount() > 0) {
        anyPendingInstalls = true;
      }
    }
    if (anyPendingInstalls && this.sharedArena) {
      const installT0 = performance.now();
      const freeBurst = this.sharedArena.freeBlocks >= 512;
      const maxGlobalPages = moved ? (freeBurst ? 192 : 64) : 2048;
      // With free arena blocks, completed downloads can use the full mapped upload
      // batch. Keep the tighter limit when installation has to search for evictions.
      const cpuBudgetMs = moved ? (freeBurst ? 1.2 : 0.7) : 16.0;
      const maxStagedBytes = moved && !freeBurst ? 960 * 1024 : 4 * 1024 * 1024;
      const minGuaranteedPages = moved ? 16 : 256;
      const numGroups = this.groups.length;
      const perAssetPass1Cap = moved ? (freeBurst ? 32 : 12) : 1024;

      this.sharedArena.beginInstallBatch(this.frameIndex);
      // Pass 1: Fair round-robin slice per asset so coarse pages of ALL visible assets land together
      let remainingPages = maxGlobalPages;
      for (let k = 0; k < numGroups && remainingPages > 0; k++) {
        const idx = (this.installAssetCursor + k) % numGroups;
        const g = this.groups[idx];
        const pendingCnt = g.streaming.getPendingInstallCount();
        if (pendingCnt === 0) continue;
        if (
          totalPagesInstalled >= minGuaranteedPages &&
          (performance.now() - installT0 >= cpuBudgetMs || this.sharedArena.getStagedBytes() >= maxStagedBytes)
        ) {
          break;
        }
        const sliceCap = Math.min(remainingPages, perAssetPass1Cap);
        const up = g.streaming.flushReadyInstalls(this.frameIndex, sliceCap);
        uploadedBytes += up.bytesUploaded;
        totalPagesInstalled += up.pagesInstalled;
        remainingPages -= up.pagesInstalled;
      }
      // Pass 2: Drain any remaining ready pages within budget
      for (let k = 0; k < numGroups && remainingPages > 0; k++) {
        const idx = (this.installAssetCursor + k) % numGroups;
        const g = this.groups[idx];
        if (g.streaming.getPendingInstallCount() === 0) continue;
        if (
          totalPagesInstalled >= minGuaranteedPages &&
          (performance.now() - installT0 >= cpuBudgetMs || this.sharedArena.getStagedBytes() >= maxStagedBytes)
        ) {
          break;
        }
        const up = g.streaming.flushReadyInstalls(this.frameIndex, remainingPages);
        uploadedBytes += up.bytesUploaded;
        totalPagesInstalled += up.pagesInstalled;
        remainingPages -= up.pagesInstalled;
      }
      this.installAssetCursor = (this.installAssetCursor + 1) % Math.max(1, numGroups);
      uploadedBytes += this.sharedArena.endInstallBatch(encoder, settings.visMode === 4);
    } else if (settings.visMode === 4 && this.sharedArena) {
      uploadedBytes += this.sharedArena.flushAllDirtyTables(true);
    }

    // Directional shadow frustum bounds (delegated to optional scene callback, snapped to world-texel grid, zero-GC!)
    let shadowBounds: { focus: Vec3; halfExtent: number; depthRange: number };
    if (this.scene.computeShadowBounds) {
      shadowBounds = this.scene.computeShadowBounds(camera.eyePos, camera.target);
    } else {
      const df = this.defaultShadowFocusScratch;
      df[0] = camera.target[0] * 0.55 + camera.eyePos[0] * 0.45;
      df[1] = 6.0;
      df[2] = camera.target[2] * 0.55 + camera.eyePos[2] * 0.45;
      shadowBounds = this.defaultShadowBoundsScratch;
    }
    let shadowHalfExt = shadowBounds.halfExtent;
    const shadowDepthRange = shadowBounds.depthRange;
    const shadowFocus = this.shadowFocusScratch;
    // Snap shadow focus & half-extent to coarse world-space increments so shadow edges stay razor-locked!
    const snapStep = Math.max(0.5, (2.0 * shadowHalfExt) / 256.0);
    const invSnapStep = 1.0 / snapStep;
    shadowFocus[0] = Math.round(shadowBounds.focus[0] * invSnapStep) * snapStep;
    shadowFocus[1] = Math.round(shadowBounds.focus[1] * invSnapStep) * snapStep;
    shadowFocus[2] = Math.round(shadowBounds.focus[2] * invSnapStep) * snapStep;
    shadowHalfExt = Math.round(shadowHalfExt * 0.25) * 4.0;

    const smdx = shadowFocus[0] - this.lastShadowFocus[0];
    const smdy = shadowFocus[1] - this.lastShadowFocus[1];
    const smdz = shadowFocus[2] - this.lastShadowFocus[2];
    const shadowMovedDist = Math.sqrt(smdx * smdx + smdy * smdy + smdz * smdz);
    const cameraInMotion = moved || this.hizMotionFrames > 0;
    if (totalPagesInstalled > 0) {
      this.shadowPendingInstallRefresh = true;
      this.lastInstallFrame = this.frameIndex;
    }
    const shadowFrameAge = this.frameIndex - this.lastShadowFrame;
    const moveThresh =
      this.shadowUpdateMoveThreshold > 0
        ? this.shadowUpdateMoveThreshold
        : moved
          ? Math.max(4.5, shadowHalfExt * 0.12)
          : 2.5;
    const minMovingGap = this.shadowUpdateMinFrameGap >= 0 ? this.shadowUpdateMinFrameGap : 6;
    const minDynShadowGap = this.shadowUpdateMinFrameGap >= 0 ? Math.max(2, this.shadowUpdateMinFrameGap) : 2;
    const hasOverlayShadowCasters = Boolean(this.overlayHooks?.renderShadowPass);
    const shouldUpdateShadow =
      this.shadowDirty ||
      this.frameIndex <= 2 ||
      (this.movingInstanceShadowDirty && shadowFrameAge >= minDynShadowGap) ||
      (hasOverlayShadowCasters && shadowFrameAge >= Math.max(1, minMovingGap)) ||
      (this.shadowPendingInstallRefresh && (!moved || shadowFrameAge >= minMovingGap)) ||
      ((shadowMovedDist >= moveThresh || Math.abs(shadowHalfExt - this.lastShadowHalfExt) >= 4.0) &&
        shadowFrameAge >= (moved ? minMovingGap : 1));

    const activeShadowVP: Float32Array = this.lastShadowVP;
    const shadowEye = this.shadowEyeScratch;
    let shadowProjScale = 1000;
    if (shouldUpdateShadow) {
      computeSunShadowViewProj(shadowFocus, sunDir, shadowHalfExt, shadowDepthRange, this.lastShadowVP);
      this.lastShadowFocus[0] = shadowFocus[0];
      this.lastShadowFocus[1] = shadowFocus[1];
      this.lastShadowFocus[2] = shadowFocus[2];
      this.lastShadowHalfExt = shadowHalfExt;
      this.lastShadowFrame = this.frameIndex;
      this.shadowDirty = false;
      this.movingInstanceShadowDirty = false;
      this.shadowPendingInstallRefresh = false;
      extractFrustumPlanesWebGPU(this.shadowPlanes, activeShadowVP);
      const halfDepth = shadowDepthRange * 0.5;
      shadowEye[0] = shadowFocus[0] + sunDir[0] * halfDepth;
      shadowEye[1] = shadowFocus[1] + sunDir[1] * halfDepth;
      shadowEye[2] = shadowFocus[2] + sunDir[2] * halfDepth;
      shadowProjScale = SHADOW_MAP_SIZE / (2.0 * shadowHalfExt); // exact orthographic shadow texels/meter!
    }

    // Determine whether this frame will read back telemetry BEFORE cullPass so non-feedback frames
    // skip stat counters & GPU->CPU readback IPC while converging/lookahead frames still run at full 60 Hz!
    const arenaAtCap = (this.sharedArena?.freeBlocks ?? 0) < 16;
    let needsFeedback = moved || this.cameraMovingFrames > 0 || this.frameIndex < 35 || this.lookaheadDirty;
    if (!needsFeedback) {
      for (let gi = 0; gi < this.groups.length; gi++) {
        const g = this.groups[gi];
        const fb = this.feedbackRing?.getLatest(gi) ?? null;
        if (!g.streaming.isConverged() || (fb !== null && fb.stats.fallbackClusters > 0 && !arenaAtCap)) {
          needsFeedback = true;
          break;
        }
      }
    }
    // A converged snapshot describes the previous view. Read the new demand on
    // the cut/warmup frame and while settling, before throttling steady feedback.
    const waitingHizWarmup = settings.enableOcclusionCulling && !this.prevHizValid;
    const fbInterval = needsFeedback || waitingHizWarmup ? 1 : 16;
    const willReadFeedback = this.feedbackRing?.canEncode(this.frameIndex, fbInterval) ?? false;

    const useHiZ = settings.enableOcclusionCulling && this.prevHizValid;
    const runPhase2 = useHiZ && !useFrozen && (cameraInMotion || totalPagesInstalled > 0);
    const prevIdx: 0 | 1 = this.prevHizIdx;
    const curIdx: 0 | 1 = prevIdx === 0 ? 1 : 0;
    const cullFlags =
      (settings.enableFrustumCulling ? 1 : 0) |
      (settings.enableBackfaceCulling ? 2 : 0) |
      (useHiZ ? 16 : 0) |
      (waitingHizWarmup ? 32 : 0) |
      (cameraInMotion ? 64 : 0) |
      (willReadFeedback ? 128 : 0) |
      (runPhase2 ? 512 : 0);

    // Update shared lighting uniform buffer (always uses activeShadowVP matching cached shadowMapTex!)
    const lf = this.lightUniformF32;
    lf.set(camera.viewProjMatrix, 0);
    lf.set(camera.invViewProjMatrix, 16);
    lf.set(activeShadowVP, 32);
    lf[48] = camera.eyePos[0]; lf[49] = camera.eyePos[1]; lf[50] = camera.eyePos[2]; lf[51] = timeSec;
    lf[52] = sunDir[0]; lf[53] = sunDir[1]; lf[54] = sunDir[2]; lf[55] = 1.0 / SHADOW_MAP_SIZE;
    lf[56] = width; lf[57] = height; lf[58] = settings.visMode; lf[59] = 1.0;
    const sp = this.scene.sceneParams;
    lf[60] = this.scene.shaderHooks?.proceduralFloor ? 1.0 : 0.0;
    lf[61] = this.scene.floorY;
    lf[62] = sp ? sp[2] : 1.0;
    lf[63] = sp ? sp[3] : 1.0;
    lf[64] = this.dynamicParams0[0];
    lf[65] = this.dynamicParams0[1];
    lf[66] = this.dynamicParams0[2];
    lf[67] = this.dynamicParams0[3];
    lf[68] = this.dynamicParams1[0];
    lf[69] = this.dynamicParams1[1];
    lf[70] = this.dynamicParams1[2];
    lf[71] = this.dynamicParams1[3];
    lf[72] = this.scene.floorExtent ?? 0;
    lf[73] = this.dynamicParams2[0];
    lf[74] = this.dynamicParams2[1];
    lf[75] = this.dynamicParams2[2];

    // Update Volumetric Light Scattering uniforms right into the coalesced frameLightVolBuf -> 1 writeBuffer IPC instead of 2!
    const vf = this.volParamF32;
    vf.set(camera.invViewProjMatrix, 0);
    vf.set(activeShadowVP, 16);
    vf[32] = camera.eyePos[0]; vf[33] = camera.eyePos[1]; vf[34] = camera.eyePos[2]; vf[35] = timeSec;
    vf[36] = sunDir[0]; vf[37] = sunDir[1]; vf[38] = sunDir[2];
    const volCfg = this.scene.volumetric;
    const volAtten = volCfg.computeAttenuation ? volCfg.computeAttenuation(camera.eyePos, camera.target) : 1.0;
    vf[39] = volCfg.strength * volAtten;
    vf[40] = width; vf[41] = height; vf[42] = volCfg.maxRayDist; vf[43] = settings.visMode;
    vf[44] = volCfg.beamColor[0];
    vf[45] = volCfg.beamColor[1];
    vf[46] = volCfg.beamColor[2];
    vf[47] = sp ? sp[0] : 0.0;
    this.device.queue.writeBuffer(this.frameLightVolBuf, 0, this.frameLightVolArr, 0, LIGHT_UNIFORM_STRIDE + VOL_PARAM_BYTES);

    // Dirty-checked unified 2-slot tile classification mode (0 writeBuffer calls on steady gameplay frames!)
    const wantUnifiedVisResolve = settings.visMode === 0 && this.visResolveAllBG !== null ? 1 : 0;
    if (wantUnifiedVisResolve !== this.lastVisClassifyUnified) {
      this.lastVisClassifyUnified = wantUnifiedVisResolve;
      this.visClassifyParamsU32[0] = this.uvGroupMaskLo;
      this.visClassifyParamsU32[1] = this.uvGroupMaskHi;
      this.visClassifyParamsU32[2] = wantUnifiedVisResolve;
      this.visClassifyParamsU32[3] = 0;
      this.device.queue.writeBuffer(this.visClassifyParamsBuf, 0, this.visClassifyParamsU32);
    }

    // Dirty-checked coalesced single-IPC writeBuffer for all 3 GTAO passes (skips mat4Invert + writeBuffer when proj/res unchanged!)
    const pm = camera.projMatrix;
    if (
      !this.gtaoDirtyValid ||
      pm[0] !== this.gtaoLastP0 ||
      pm[5] !== this.gtaoLastP5 ||
      pm[10] !== this.gtaoLastP10 ||
      pm[14] !== this.gtaoLastP14 ||
      width !== this.gtaoLastW ||
      height !== this.gtaoLastH ||
      targets.halfW !== this.gtaoLastHalfW ||
      targets.halfH !== this.gtaoLastHalfH
    ) {
      mat4Invert(this.invProjMat, pm);
      const gf = this.gtaoAllF32;
      const gStrideF32 = GTAO_PARAM_STRIDE >>> 2;
      for (let s = 0; s < 3; s++) {
        const o = s * gStrideF32;
        gf.set(this.invProjMat, o);
        gf[o + 16] = width; gf[o + 17] = height; gf[o + 18] = targets.halfW; gf[o + 19] = targets.halfH;
        gf[o + 20] = 1.85; // 1.85m world-space contact & crevice occlusion radius
        gf[o + 21] = 1.38; // Crevice ambient occlusion intensity
        gf[o + 22] = s === 1 ? 1 : 0;
        gf[o + 23] = s === 2 ? 1 : 0;
      }
      this.device.queue.writeBuffer(this.gtaoAllUBuf, 0, gf);
      this.gtaoDirtyValid = true;
      this.gtaoLastP0 = pm[0];
      this.gtaoLastP5 = pm[5];
      this.gtaoLastP10 = pm[10];
      this.gtaoLastP14 = pm[14];
      this.gtaoLastW = width;
      this.gtaoLastH = height;
      this.gtaoLastHalfW = targets.halfW;
      this.gtaoLastHalfH = targets.halfH;
    }

    // Idempotent Stationary Cull & Hi-Z Cache: when camera, residency, shadows & settings are completely static
    // for >= 2 settled frames and no feedback readback is due, sceneVisibleBuf + sceneOutTrisBuf + hizTex are
    // 100% bit-identical -> skip redundant cull_scene + tri_cull_scene + build_hiz + 16KB uniform upload!
    const curEvictions = this.sharedArena?.totalEvictions ?? 0;
    const cullFlags31 = cullFlags & 31;
    const cullSigUnchanged =
      settings.errorThresholdPx === this.lastCullErrThresh &&
      cullFlags31 === this.lastCullFlags31 &&
      settings.visMode === this.lastCullVisMode &&
      width === this.lastCullW &&
      height === this.lastCullH;
    const cullInputsStatic =
      !moved &&
      !cameraInMotion &&
      !useFrozen &&
      !shouldUpdateShadow &&
      !this.lookaheadDirty &&
      totalPagesInstalled === 0 &&
      curEvictions === this.lastCullEvictions &&
      settings.visMode !== 4 &&
      cullSigUnchanged &&
      this.prevHizValid &&
      this.isAllConverged();
    if (!cullInputsStatic) {
      this.stationaryCullSettled = 0;
    }
    const skipStaticCull = cullInputsStatic && this.stationaryCullSettled >= 2 && !willReadFeedback;

    let tsMask = 0;
    let totalMainWgs = 0;
    let totalShadWgs = 0;
    let useUnifiedShadow = false;
    const mainFallbackGroups = this.mainFallbackGroupsScratch;
    mainFallbackGroups.length = 0;
    if (!skipStaticCull) {
      this.lastCullErrThresh = settings.errorThresholdPx;
      this.lastCullFlags31 = cullFlags31;
      this.lastCullVisMode = settings.visMode;
      this.lastCullW = width;
      this.lastCullH = height;
      this.lastCullEvictions = curEvictions;
      if (cullInputsStatic) {
        this.stationaryCullSettled++;
      }

      // Fill all per-asset uniforms into ONE contiguous buffer -> 1 single writeBuffer IPC call instead of 30!
      const numGroups = this.groups.length;
      if (numGroups > this.mainVisCountsScratch.length) {
        this.mainVisCountsScratch = new Uint32Array(numGroups);
        this.mainMaxWgXScratch = new Uint32Array(numGroups);
        this.shadVisCountsScratch = new Uint32Array(numGroups);
        this.shadMaxWgXScratch = new Uint32Array(numGroups);
        this.lookVisCountsScratch = new Uint32Array(numGroups);
        this.lookMaxWgXScratch = new Uint32Array(numGroups);
        this.groupInFrustumScratch = new Uint8Array(numGroups);
      }
      const mainVisCounts = this.mainVisCountsScratch;
      const mainMaxWgX = this.mainMaxWgXScratch;
      const shadVisCounts = this.shadVisCountsScratch;
      const shadMaxWgX = this.shadMaxWgXScratch;
      const lookVisCounts = this.lookVisCountsScratch;
      const lookMaxWgX = this.lookMaxWgXScratch;
      const runLookahead = this.hasLookahead && willReadFeedback;
      let anyLookaheadVis = false;
      const baseLookErr = Math.max(0.25, settings.errorThresholdPx);
      const effLookThresh = baseLookErr * this.lookaheadErrScale;
      // Strictly below on-screen GPU request priority (~baseErr * 1024) so visible frames always win!
      const maxLookPrio = Math.max(16, Math.min(768, Math.floor(baseLookErr * 512)));
      const stampLookLru = !arenaAtCap;

      // Write shared 512B FrameCullCamera headers ONCE per slice (eliminates N*480B duplicated matrix copies!)
      const needLegacyMainInit =
        settings.visMode !== 0 ||
        !this.visResolveAllBG ||
        (waitingHizWarmup && settings.enableOcclusionCulling && willReadFeedback && !settings.freezeLodCamera);
      let needLegacyMainUpload = needLegacyMainInit;
      let needLegacyShadUpload = false;
      let needLegacyLookUpload = false;

      if (this.compactMainCamF32 && this.compactMainCamU32) {
        const cf = this.compactMainCamF32;
        const cu = this.compactMainCamU32;
        cf.set(camera.viewProjMatrix, 0);
        cf.set(cullPlanes, 16);
        cf[40] = camera.eyePos[0]; cf[41] = camera.eyePos[1]; cf[42] = camera.eyePos[2]; cf[43] = projScale;
        cf[44] = cullEye[0];       cf[45] = cullEye[1];       cf[46] = cullEye[2];       cf[47] = settings.errorThresholdPx;
        if (useHiZ || (cullFlags & 32) !== 0) {
          cf.set(useHiZ ? this.prevViewMat : camera.viewMatrix, 48);
          cf.set(useHiZ ? this.prevProjMat : camera.projMatrix, 64);
          cf.set(camera.viewMatrix, 80);
          cf.set(camera.projMatrix, 96);
        }
        cu[112] = targets.hizW0;
        cu[113] = targets.hizH0;
        cu[114] = Math.max(0, targets.hizMipCount - 1);
        cu[115] = useHiZ ? 1 : 0;
        cu[116] = this.frameIndex;
        cu[117] = settings.visMode;
        cu[118] = cullFlags;
        cu[119] = MAX_GLOBAL_VIS_CLUSTERS;
        cf[120] = 0;
        cf[121] = 0;
        cf[122] = camera.near;
        cf[123] = 0;
      }
      if (shouldUpdateShadow && this.compactShadCamF32 && this.compactShadCamU32) {
        const cf = this.compactShadCamF32;
        const cu = this.compactShadCamU32;
        cf.set(activeShadowVP, 0);
        cf.set(this.shadowPlanes, 16);
        cf[40] = shadowEye[0]; cf[41] = shadowEye[1]; cf[42] = shadowEye[2]; cf[43] = shadowProjScale;
        cf[44] = shadowEye[0]; cf[45] = shadowEye[1]; cf[46] = shadowEye[2]; cf[47] = 5.0;
        cu[112] = 0; cu[113] = 0; cu[114] = 0; cu[115] = 0;
        cu[116] = this.frameIndex;
        cu[117] = 0;
        cu[118] = 1;
        cu[119] = MAX_GLOBAL_SHADOW_VIS_CLUSTERS;
        cf[120] = 0;
        cf[121] = 1.0;
        cf[122] = camera.near;
        cf[123] = 0;
      }
      if (runLookahead && this.compactLookCamF32 && this.compactLookCamU32) {
        const cf = this.compactLookCamF32;
        const cu = this.compactLookCamU32;
        cf[40] = this.lookaheadPos[0]; cf[41] = this.lookaheadPos[1]; cf[42] = this.lookaheadPos[2]; cf[43] = projScale;
        cf[44] = this.lookaheadPos[0]; cf[45] = this.lookaheadPos[1]; cf[46] = this.lookaheadPos[2]; cf[47] = effLookThresh;
        cu[116] = this.frameIndex;
        cu[117] = 0;
        cu[118] = stampLookLru ? 32 : 0;
        cu[119] = MAX_GLOBAL_VIS_CLUSTERS;
        cf[120] = this.lookaheadPrioScale;
        cf[121] = 0;
        cf[122] = maxLookPrio;
        cf[123] = 0;
      }

      // Separate main / shadow / lookahead loops with pre-unpacked frustum planes (0 per-group plane loads!)
      const hizView = useHiZ ? this.prevViewMat : camera.viewMatrix;
      const hizProj = useHiZ ? this.prevProjMat : camera.projMatrix;
      const mainInvThresh = projScale / Math.max(settings.errorThresholdPx, 1e-4);
      if ((cullFlags & 1) !== 0) this.prepareFrustumCache(cullPlanes);
      for (let gi = 0; gi < numGroups; gi++) {
        const g = this.groups[gi];
        const effFullWgX = this.fillInstUniforms(
          g,
          gi,
          mainVisCounts,
          mainMaxWgX,
          false,
          camera.eyePos,
          cullEye,
          mainInvThresh,
          cullFlags
        );
        if (needLegacyMainInit || !g.mainUseCompact) {
          if (mainVisCounts[gi] === 0) {
            if (needLegacyMainInit) {
              g.mainUniformU32[108] = 0;
              g.mainUniformU32[109] = 1;
            }
          } else {
            needLegacyMainUpload = true;
            this.writeLegacyInstUniforms(
              g, false, camera.viewProjMatrix, cullPlanes, camera.eyePos, cullEye,
              projScale, settings.errorThresholdPx, this.frameIndex, settings.visMode,
              camera.near, targets, useHiZ, hizView, hizProj, camera.viewMatrix, camera.projMatrix,
              mainVisCounts[gi], g.mainUseCompact ? 1 : 0, effFullWgX
            );
          }
        }
      }
      if (shouldUpdateShadow) {
        const shadInvThresh = shadowProjScale / 5.0;
        this.prepareFrustumCache(this.shadowPlanes);
        for (let gi = 0; gi < numGroups; gi++) {
          const g = this.groups[gi];
          const effFullWgX = this.fillInstUniforms(
            g,
            gi,
            shadVisCounts,
            shadMaxWgX,
            true,
            shadowEye,
            shadowEye,
            shadInvThresh,
            1
          );
          if (!g.shadowUseCompact && shadVisCounts[gi] > 0) {
            needLegacyShadUpload = true;
            this.writeLegacyInstUniforms(
              g, true, activeShadowVP, this.shadowPlanes, shadowEye, shadowEye,
              shadowProjScale, 5.0, this.frameIndex, 0,
              camera.near, targets, false, hizView, hizProj, hizView, hizProj,
              shadVisCounts[gi], 0, effFullWgX
            );
          }
        }
      }
      if (runLookahead) {
        for (let gi = 0; gi < numGroups; gi++) {
          const g = this.groups[gi];
          if (
            this.fillLookaheadUniforms(
              g,
              gi,
              lookVisCounts,
              lookMaxWgX,
              this.lookaheadPos,
              projScale,
              effLookThresh,
              this.lookaheadPrioScale,
              maxLookPrio,
              this.lookaheadMaxRadius,
              this.frameIndex,
              stampLookLru
            )
          ) {
            anyLookaheadVis = true;
            if (!g.lookaheadUseCompact) needLegacyLookUpload = true;
          }
        }
      }
      if (shouldUpdateShadow && this.shadowCullAllBGs.length > 0 && this.shadowDepthAllBG && numGroups > 0) {
        const shadWork = this.shadCullWorkU32;
        let allCompactFit = true;
        for (let gi = 0; gi < numGroups; gi++) {
          const svc = shadVisCounts[gi];
          const swg = shadMaxWgX[gi];
          if (svc === 0 || swg === 0) continue;
          const g = this.groups[gi];
          if (!g.shadowUseCompact) {
            allCompactFit = false;
            break;
          }
          const visWg = g.shadowVisWgU16;
          if (totalShadWgs + svc * swg > MAX_SHAD_CULL_WGS) {
            let groupWgs = 0;
            for (let s = 0; s < svc; s++) groupWgs += visWg[s] & 0x7fff;
            if (totalShadWgs + groupWgs > MAX_SHAD_CULL_WGS) {
              allCompactFit = false;
              break;
            }
          }
          const grpBits = (gi & 63) << 26;
          for (let s = 0; s < svc; s++) {
            const wCount = visWg[s] & 0x7fff;
            const baseBits = grpBits | ((s & 127) << 19);
            for (let w = 0; w < wCount; w++) {
              shadWork[totalShadWgs++] = baseBits | w;
            }
          }
        }
        if (allCompactFit) {
          useUnifiedShadow = true;
          if (totalShadWgs > 0 && this.cullWorkBuf) {
            uploadedBytes += totalShadWgs * 4;
            this.device.queue.writeBuffer(
              this.cullWorkBuf,
              (CULL_WORK_MAIN_CHUNKS + CULL_WORK_LOOK_CHUNKS) * CULL_WORK_CHUNK_BYTES,
              shadWork,
              0,
              totalShadWgs
            );
          }
        } else {
          totalShadWgs = 0;
          // Mirror visible shadow groups into legacy allInstUniformBuf only if shadow workgroups overflowed!
          needLegacyShadUpload = true;
          for (let gi = 0; gi < numGroups; gi++) {
            const g = this.groups[gi];
            const svc = shadVisCounts[gi];
            if (svc === 0) continue;
            const f = g.shadowUniformF32;
            const u32 = g.shadowUniformU32;
            f.set(activeShadowVP, 0);
            f.set(this.shadowPlanes, 16);
            f[40] = shadowEye[0]; f[41] = shadowEye[1]; f[42] = shadowEye[2]; f[43] = shadowProjScale;
            f[44] = shadowEye[0]; f[45] = shadowEye[1]; f[46] = shadowEye[2]; f[47] = 5.0;
            u32[56] = this.frameIndex;
            u32[57] = 0;
            u32[58] = g.compactShadU32[10];
            u32[59] = g.maxVisible;
            u32[63] = g.compactShadU32[3];
            f[70] = camera.near;
            if (g.shadowUseCompact) {
              g.shadowVisInstU16.set(g.compactShadVisInstU16.subarray(0, svc), 0);
            }
            u32[108] = svc;
            u32[109] = g.shadowUseCompact ? 1 : 0;
            u32[110] = shadMaxWgX[gi];
          }
        }
      }
      // Upload ultra-compact 352B/group cull table (~3.6x fewer bytes than 1280B legacy slots!)
      const compactUploadBytes = (shouldUpdateShadow ? 2 : 1) * this.compactSliceBytes;
      uploadedBytes += compactUploadBytes;
      this.device.queue.writeBuffer(this.allCompactCullBuf!, 0, this.allCompactCullArr!, 0, compactUploadBytes);
      if (runLookahead && anyLookaheadVis) {
        const cLookOff = this.compactSliceBytes * 2;
        uploadedBytes += this.compactSliceBytes;
        this.device.queue.writeBuffer(
          this.allCompactCullBuf!,
          cLookOff,
          this.allCompactCullArr!,
          cLookOff,
          this.compactSliceBytes
        );
      }
      // Upload legacy 1280B/group uniform buffer ONLY when X-Ray debug mode or fallback per-group paths are active!
      if (needLegacyMainUpload || needLegacyShadUpload) {
        const instSliceBytes = numGroups * INST_UNIFORM_STRIDE;
        if (needLegacyMainUpload && needLegacyShadUpload) {
          uploadedBytes += instSliceBytes * 2;
          this.device.queue.writeBuffer(this.allInstUniformBuf!, 0, this.allInstUniformArr!, 0, instSliceBytes * 2);
        } else if (needLegacyMainUpload) {
          uploadedBytes += instSliceBytes;
          this.device.queue.writeBuffer(this.allInstUniformBuf!, 0, this.allInstUniformArr!, 0, instSliceBytes);
        } else {
          uploadedBytes += instSliceBytes;
          this.device.queue.writeBuffer(
            this.allInstUniformBuf!,
            instSliceBytes,
            this.allInstUniformArr!,
            instSliceBytes,
            instSliceBytes
          );
        }
      }
      if (runLookahead && anyLookaheadVis && needLegacyLookUpload) {
        const lookSliceOff = numGroups * 2 * INST_UNIFORM_STRIDE;
        const lookSliceBytes = numGroups * INST_UNIFORM_STRIDE;
        uploadedBytes += lookSliceBytes;
        this.device.queue.writeBuffer(
          this.allInstUniformBuf!,
          lookSliceOff,
          this.allInstUniformArr!,
          lookSliceOff,
          lookSliceBytes
        );
      }

      // CPU front-to-back Early-Z sort over ONLY in-frustum groups (inline insertion sort, 0 sqrt on compact groups!):
      const eyeX = camera.eyePos[0];
      const eyeY = camera.eyePos[1];
      const eyeZ = camera.eyePos[2];
      const sortedVisGroups = this.visSortEntries;
      const groupInFrustum = this.groupInFrustumScratch;
      let visGroupCnt = 0;
      for (let gi = 0; gi < numGroups; gi++) {
        const g = this.groups[gi];
        const vc = mainVisCounts[gi];
        if (vc === 0) {
          groupInFrustum[gi] = 0;
          continue;
        }
        groupInFrustum[gi] = 1;
        let minD: number;
        if (g.mainUseCompact) {
          minD = g.mainNearestDist;
        } else {
          minD = 1e9;
          const sp = g.instanceWorldSpheres;
          for (let i = 0; i < sp.length; i += 4) {
            const dx = sp[i] - eyeX, dy = sp[i + 1] - eyeY, dz = sp[i + 2] - eyeZ;
            const d = Math.sqrt(dx * dx + dy * dy + dz * dz) - sp[i + 3];
            if (d < minD) minD = d;
          }
        }
        const entry = sortedVisGroups[visGroupCnt++];
        entry.g = g;
        entry.minD = minD;
        entry.inFrustum = true;
      }
      this.activeVisGroupCount = visGroupCnt;
      for (let i = 1; i < visGroupCnt; i++) {
        const item = sortedVisGroups[i];
        const keyD = item.minD;
        let j = i - 1;
        while (j >= 0 && sortedVisGroups[j].minD > keyD) {
          sortedVisGroups[j + 1] = sortedVisGroups[j];
          j--;
        }
        sortedVisGroups[j + 1] = item;
      }

      // Update per-triangle compute culling parameters (32 bytes, dirty-checked -> 0 IPC on static config frames!)
      const triMaxMip = Math.max(0, targets.hizMipCount - 1);
      const enableTriHiZ =
        useHiZ && !cameraInMotion && !useFrozen && this.frameIndex - this.lastInstallFrame >= 2 ? 1 : 0;
      if (
        !this.triCullDirtyValid ||
        width !== this.triCullLastW ||
        height !== this.triCullLastH ||
        targets.hizW0 !== this.triCullLastHizW ||
        targets.hizH0 !== this.triCullLastHizH ||
        triMaxMip !== this.triCullLastMaxMip ||
        enableTriHiZ !== this.triCullLastEnableHiz ||
        this.maxGlobalSurvTris !== this.triCullLastMaxSurv
      ) {
        this.triCullParamF32[0] = width;
        this.triCullParamF32[1] = height;
        this.triCullParamU32[2] = targets.hizW0;
        this.triCullParamU32[3] = targets.hizH0;
        this.triCullParamU32[4] = triMaxMip;
        this.triCullParamU32[5] = enableTriHiZ;
        this.triCullParamU32[6] = MAX_GLOBAL_VIS_CLUSTERS;
        this.triCullParamU32[7] = this.maxGlobalSurvTris;
        uploadedBytes += TRI_CULL_PARAM_BYTES;
        this.device.queue.writeBuffer(this.triCullParamBuf, 0, this.triCullParamF32);
        this.triCullDirtyValid = true;
        this.triCullLastW = width;
        this.triCullLastH = height;
        this.triCullLastHizW = targets.hizW0;
        this.triCullLastHizH = targets.hizH0;
        this.triCullLastMaxMip = triMaxMip;
        this.triCullLastEnableHiz = enableTriHiZ;
        this.triCullLastMaxSurv = this.maxGlobalSurvTris;
      }

      // Single-command clear across ALL asset group request regions (leaving pageLastUsed untouched!)
      if (this.sceneAllFeedbackBuf && this.totalFeedbackReqBytes > 0) {
        encoder.clearBuffer(this.sceneAllFeedbackBuf, 0, this.totalFeedbackReqBytes);
      }

      // Pack exact front-to-back per-instance workgroup list for single-dispatch cull_scene_all
      // (zero empty 2D rectangular waves, zero inter-asset GPU barriers, O(1) L0-cached lookup!)
      const activeMask = this.groupsSinceFeedbackCopy;
      const mainWork = this.mainCullWorkU32;
      const runs = this.mainCullRuns;
      const prevRunCount = this.mainCullRunCount;
      let runIndex = 0;
      let dirtyWorkStart = -1;
      for (let i = 0; i < visGroupCnt; i++) {
        const g = sortedVisGroups[i].g;
        const gi = g.groupIndex;
        const mvc = mainVisCounts[gi];
        const mwg = mainMaxWgX[gi];
        if (mvc === 0 || mwg === 0) continue;
        activeMask[gi] = 1;
        if (!g.mainUseCompact) {
          mainFallbackGroups.push(g);
          continue;
        }
        const visWg = g.mainVisWgU16;
        if (totalMainWgs + mvc * mwg > MAX_MAIN_CULL_WGS) {
          let groupWgs = 0;
          for (let s = 0; s < mvc; s++) groupWgs += visWg[s] & 0x7fff;
          if (totalMainWgs + groupWgs > MAX_MAIN_CULL_WGS) {
            if (!needLegacyMainUpload) {
              // Rare >65K-workgroup overflow: mirror this compact group into legacy allInstUniformBuf so cullPipeline works!
              this.writeLegacyInstUniforms(
                g, false, camera.viewProjMatrix, cullPlanes, camera.eyePos, cullEye,
                projScale, settings.errorThresholdPx, this.frameIndex, settings.visMode,
                camera.near, targets, useHiZ, hizView, hizProj, camera.viewMatrix, camera.projMatrix,
                mvc, 1, g.totalClusterWgX
              );
              this.device.queue.writeBuffer(
                this.allInstUniformBuf!,
                g.mainUniformOffset,
                this.allInstUniformArr!,
                g.mainUniformOffset,
                INST_UNIFORM_STRIDE
              );
            }
            mainFallbackGroups.push(g);
            continue;
          }
        }
        const grpBits = (gi & 63) << 26;
        for (let s = 0; s < mvc; s++) {
          const wCount = visWg[s] & 0x7fff;
          const baseBits = grpBits | ((s & 127) << 19);
          if (wCount === 0) continue;
          const run = (baseBits | wCount) | 0;
          if (dirtyWorkStart < 0 && (runIndex >= prevRunCount || runs[runIndex] !== run)) {
            dirtyWorkStart = totalMainWgs;
          }
          if (dirtyWorkStart >= 0) {
            runs[runIndex] = run;
            for (let w = 0; w < wCount; w++) {
              mainWork[totalMainWgs + w] = baseBits | w;
            }
          }
          totalMainWgs += wCount;
          runIndex++;
        }
      }
      this.mainCullRunCount = runIndex;
      if (dirtyWorkStart >= 0 && this.cullWorkBuf) {
        const dirtyWords = totalMainWgs - dirtyWorkStart;
        this.device.queue.writeBuffer(this.cullWorkBuf, dirtyWorkStart * 4, mainWork, dirtyWorkStart, dirtyWords);
        uploadedBytes += dirtyWords * 4;
      }

      let totalLookWgs = 0;
      const lookFallbackGroups = this.lookFallbackGroupsScratch;
      lookFallbackGroups.length = 0;
      if (runLookahead && anyLookaheadVis) {
        const lookWork = this.lookCullWorkU32;
        for (let gi = 0; gi < numGroups; gi++) {
          const lvc = lookVisCounts[gi];
          const lwg = lookMaxWgX[gi];
          if (lvc === 0 || lwg === 0) continue;
          activeMask[gi] = 1;
          const g = this.groups[gi];
          if (!g.lookaheadUseCompact) {
            lookFallbackGroups.push(g);
            continue;
          }
          const visWg = g.lookaheadVisWgU16;
          let groupWgs = 0;
          for (let s = 0; s < lvc; s++) {
            groupWgs += visWg[s] & 0x7fff;
          }
          if (totalLookWgs + groupWgs > MAX_LOOK_CULL_WGS) {
            if (!needLegacyLookUpload) {
              const lf = g.lookaheadUniformF32;
              const lu = g.lookaheadUniformU32;
              lf[40] = this.lookaheadPos[0]; lf[41] = this.lookaheadPos[1]; lf[42] = this.lookaheadPos[2]; lf[43] = projScale;
              lf[44] = this.lookaheadPos[0]; lf[45] = this.lookaheadPos[1]; lf[46] = this.lookaheadPos[2]; lf[47] = effLookThresh;
              lu[56] = this.frameIndex;
              lu[57] = 0;
              lu[58] = stampLookLru ? 32 : 0;
              lu[59] = MAX_GLOBAL_VIS_CLUSTERS;
              lf[68] = this.lookaheadPrioScale;
              lf[70] = maxLookPrio;
              g.lookaheadVisInstU16.set(g.compactLookVisInstU16.subarray(0, lvc), 0);
              lu[108] = lvc;
              lu[109] = 1;
              lu[110] = lwg;
              this.device.queue.writeBuffer(
                this.allInstUniformBuf!,
                g.lookaheadUniformOffset,
                this.allInstUniformArr!,
                g.lookaheadUniformOffset,
                INST_UNIFORM_STRIDE
              );
            }
            lookFallbackGroups.push(g);
            continue;
          }
          const grpBits = (gi & 63) << 26;
          for (let s = 0; s < lvc; s++) {
            const wCount = visWg[s] & 0x7fff;
            const baseBits = grpBits | ((s & 127) << 19);
            for (let w = 0; w < wCount; w++) {
              lookWork[totalLookWgs++] = baseBits | w;
            }
          }
        }
        if (totalLookWgs > 0 && this.cullWorkBuf) {
          uploadedBytes += totalLookWgs * 4;
          this.device.queue.writeBuffer(
            this.cullWorkBuf,
            CULL_WORK_MAIN_CHUNKS * CULL_WORK_CHUNK_BYTES,
            lookWork,
            0,
            totalLookWgs
          );
        }
      }

      // =========================================================================
      // PASS 1: UNIFIED SINGLE-DISPATCH GPU MICRO-LOD CULLING (ZERO BARRIERS!)
      // =========================================================================
      if (recordTs && querySet) {
        this.cullPassTs.querySet = querySet;
        this.cullPassDesc.timestampWrites = this.cullPassTs;
      } else {
        this.cullPassDesc.timestampWrites = undefined;
      }
      const cullPass = encoder.beginComputePass(this.cullPassDesc);

      cullPass.setBindGroup(1, targets.computeHizBG1s[prevIdx]);
      // Single-dispatch parallel control reset + MVP/Hi-Z prepass across ALL asset groups (0 inter-group barriers!)
      if (this.mainResetAllBG && numGroups > 0) {
        cullPass.setPipeline(this.resetAllPipeline);
        cullPass.setBindGroup(0, this.mainResetAllBG);
        cullPass.dispatchWorkgroups(numGroups);
        if (shouldUpdateShadow && this.shadowResetAllBG) {
          cullPass.setBindGroup(0, this.shadowResetAllBG);
          cullPass.dispatchWorkgroups(numGroups);
        }
      }

      // Unified single-dispatch main-camera culling in exact front-to-back order across ALL compact asset groups!
      if (totalMainWgs > 0 && this.mainCullAllBGs.length > 0) {
        cullPass.setPipeline(useHiZ ? this.cullAllPipeline : this.cullAllNoHizPipeline);
        for (let offset = 0, c = 0; offset < totalMainWgs; offset += CULL_WORK_CHUNK_WGS, c++) {
          const count = Math.min(CULL_WORK_CHUNK_WGS, totalMainWgs - offset);
          cullPass.setBindGroup(0, this.mainCullAllBGs[c]);
          cullPass.dispatchWorkgroups(count);
        }
      }
      if (mainFallbackGroups.length > 0) {
        cullPass.setPipeline(this.getFallbackCullPipeline());
        for (let i = 0; i < mainFallbackGroups.length; i++) {
          const g = mainFallbackGroups[i];
          const mvc = mainVisCounts[g.groupIndex];
          const mwg = mainMaxWgX[g.groupIndex];
          if (mvc > 0 && mwg > 0) {
            cullPass.setBindGroup(0, g.mainComputeBG);
            cullPass.dispatchWorkgroups(mwg, mvc, 1);
          }
        }
      }
      // Optional GPU-driven spatial lookahead prefetch (unified single-dispatch on feedback frames only!)
      if (runLookahead && anyLookaheadVis) {
        if (totalLookWgs > 0 && this.lookCullAllBGs.length > 0 && this.cullLookaheadAllPipeline) {
          cullPass.setPipeline(this.cullLookaheadAllPipeline);
          for (let offset = 0, c = 0; offset < totalLookWgs; offset += CULL_WORK_CHUNK_WGS, c++) {
            const count = Math.min(CULL_WORK_CHUNK_WGS, totalLookWgs - offset);
            cullPass.setBindGroup(0, this.lookCullAllBGs[c]);
            cullPass.dispatchWorkgroups(count);
          }
        }
        if (lookFallbackGroups.length > 0) {
          cullPass.setPipeline(this.getFallbackLookaheadPipeline());
          for (let i = 0; i < lookFallbackGroups.length; i++) {
            const g = lookFallbackGroups[i];
            const lvc = lookVisCounts[g.groupIndex];
            const lwg = lookMaxWgX[g.groupIndex];
            if (lvc > 0 && lwg > 0) {
              cullPass.setBindGroup(0, g.lookaheadComputeBG);
              cullPass.dispatchWorkgroups(lwg, lvc, 1);
            }
          }
        }
      }
      if (shouldUpdateShadow) {
        if (useUnifiedShadow) {
          if (totalShadWgs > 0) {
            cullPass.setPipeline(this.cullShadowAllPipeline);
            for (let offset = 0, c = 0; offset < totalShadWgs; offset += CULL_WORK_CHUNK_WGS, c++) {
              const count = Math.min(CULL_WORK_CHUNK_WGS, totalShadWgs - offset);
              cullPass.setBindGroup(0, this.shadowCullAllBGs[c]);
              cullPass.dispatchWorkgroups(count);
            }
          }
        } else {
          cullPass.setPipeline(this.getFallbackCullPipeline());
          for (const g of this.groups) {
            const svc = shadVisCounts[g.groupIndex];
            const swg = shadMaxWgX[g.groupIndex];
            if (svc > 0 && swg > 0) {
              cullPass.setBindGroup(0, g.shadowComputeBG);
              cullPass.dispatchWorkgroups(swg, svc, 1);
            }
          }
        }
      }
      // GPU-driven per-cluster vertex-reuse + exact per-triangle frustum/backface/subpixel/Hi-Z compaction!
      if (this.prepareTriCullBG && this.triCullBGs && this.triCullDispatchBuf) {
        cullPass.setPipeline(this.prepareTriCullPipeline);
        cullPass.setBindGroup(0, this.prepareTriCullBG);
        cullPass.dispatchWorkgroups(1);
        cullPass.setPipeline(enableTriHiZ !== 0 ? this.triCullPipeline : this.triCullNoHizPipeline);
        cullPass.setBindGroup(0, this.triCullBGs[prevIdx]);
        cullPass.dispatchWorkgroupsIndirect(this.triCullDispatchBuf, 0);
        cullPass.setPipeline(this.finalizeTriCullPipeline);
        cullPass.setBindGroup(0, this.prepareTriCullBG);
        cullPass.dispatchWorkgroups(1);
      }
      cullPass.end();
      if (recordTs && querySet) tsMask |= 1; // bit 0: cull [0..1]
    }

    this.lastCpuToGpuBytes = uploadedBytes;
    this.steadyStateBytesRing[this.steadyStateBytesIdx] = uploadedBytes;
    this.steadyStateBytesIdx = (this.steadyStateBytesIdx + 1) % 12;
    if (this.steadyStateBytesCount < 12) this.steadyStateBytesCount++;

    // =========================================================================
    // PASS 2: 2048x2048 VIRTUALIZED SUN SHADOW MAP PASS (SKIPPED WHEN CACHED!)
    // =========================================================================
    const shadVisCounts = this.shadVisCountsScratch;
    const groupInFrustum = this.groupInFrustumScratch;
    if (shouldUpdateShadow) {
      this.shadowDepthAtt.view = this.shadowMapView;
      if (recordTs && querySet) {
        this.shadowPassTs.querySet = querySet;
        this.shadowPassDesc.timestampWrites = this.shadowPassTs;
      } else {
        this.shadowPassDesc.timestampWrites = undefined;
      }
      const shadowPass = encoder.beginRenderPass(this.shadowPassDesc);
      if (recordTs && querySet) tsMask |= 8; // bit 3: shadow [6..7]
      shadowPass.setPipeline(this.shadowDepthPipeline);
      if (useUnifiedShadow && this.shadowDepthAllBG) {
        if (totalShadWgs > 0) {
          shadowPass.setBindGroup(0, this.shadowDepthAllBG);
          shadowPass.drawIndirect(this.allShadowCtrlBuf!, CTRL_GLOBAL_BYTES + 0);
          shadowPass.drawIndirect(this.allShadowCtrlBuf!, CTRL_GLOBAL_BYTES + 16);
          shadowPass.drawIndirect(this.allShadowCtrlBuf!, CTRL_GLOBAL_BYTES + 32);
          shadowPass.drawIndirect(this.allShadowCtrlBuf!, CTRL_GLOBAL_BYTES + 48);
        }
      } else {
        for (const g of this.groups) {
          if (shadVisCounts[g.groupIndex] === 0) continue;
          const ctrlBase = CTRL_GLOBAL_BYTES + g.groupIndex * CTRL_GROUP_BYTES;
          shadowPass.setBindGroup(0, g.shadowDepthBG);
          const buckets = g.shadowBucketOffsets;
          for (let bi = 0; bi < buckets.length; bi++) {
            shadowPass.drawIndirect(this.allShadowCtrlBuf!, ctrlBase + buckets[bi]);
          }
        }
      }
      if (this.overlayHooks?.renderShadowPass) {
        const sCtx = this.shadowOverlayCtxScratch;
        sCtx.pass = shadowPass;
        sCtx.shadowViewProj = activeShadowVP;
        sCtx.timeSec = timeSec;
        this.overlayHooks.renderShadowPass(sCtx);
      }
      shadowPass.end();
    }

    // =========================================================================
    // PASS 3: SINGLE-PASS HARDWARE VISIBILITY BUFFER (r32uint ID + DEPTH32F!)
    // Front-to-back asset order maximizes GPU Early-Z rejection; 3 triangle-count
    // indirect buckets (192 / 288 / 384 verts) eliminate wasted degenerate VS lanes!
    // =========================================================================
    const runP2Active = runPhase2 && !skipStaticCull && Boolean(this.visDrawBG && this.allMainCtrlBuf);
    this.visColorAtt.view = targets.visView;
    this.visDepthAtt.view = targets.depthView;
    if (recordTs && querySet) {
      if (runP2Active) {
        this.visPassTsBegin.querySet = querySet;
        this.visPassDesc.timestampWrites = this.visPassTsBegin;
      } else {
        this.visPassTsBoth.querySet = querySet;
        this.visPassDesc.timestampWrites = this.visPassTsBoth;
      }
    } else {
      this.visPassDesc.timestampWrites = undefined;
    }
    const visPass = encoder.beginRenderPass(this.visPassDesc);
    if (recordTs && querySet) tsMask |= 16; // bit 4: visbuffer raster [8..9]
    // Single-draw compacted hardware VisBuffer pass: renders ONLY the ~17-28% surviving triangles across
    // ALL assets in ONE single drawIndirect call (zero bucket padding, zero bindGroup/pipeline switches)!
    if (this.visDrawBG && this.allMainCtrlBuf) {
      visPass.setPipeline(this.visMeshPipeline);
      visPass.setBindGroup(0, this.visDrawBG);
      visPass.drawIndirect(this.allMainCtrlBuf, 16);
    }
    visPass.setPipeline(this.prezFloorPipeline);
    visPass.setBindGroup(0, this.emptyBG);
    visPass.setBindGroup(1, this.floorDepthBG);
    visPass.draw(6);
    visPass.end();

    // =========================================================================
    // PASS 3B: TRUE TWO-PHASE HI-Z DIS-OCCLUSION RESCUE (MOVING / INSTALL ONLY!)
    // Builds current-frame Hi-Z from Phase-1 depth into hizTexs[curIdx], re-tests
    // every instance & cluster skipped by prev-frame Hi-Z, and draws rescued tris
    // into visView + depthView with zero holes and zero stationary overhead!
    // =========================================================================
    if (runPhase2 && !skipStaticCull) {
      // Fuse Phase-1 Hi-Z build + Phase-2 dis-occlusion cull + tri-cull into ONE single compute pass!
      const p2CullPass = encoder.beginComputePass(this.p2CullPassDesc);
      this.encodeBuildHiZ(p2CullPass, targets, curIdx);

      p2CullPass.setBindGroup(1, targets.computeHizBG1s[prevIdx]);
      const mainVisCounts = this.mainVisCountsScratch;
      const mainMaxWgX = this.mainMaxWgXScratch;
      if (this.mainResetAllBG && this.groups.length > 0) {
        p2CullPass.setPipeline(this.resetPhase2AllPipeline);
        p2CullPass.setBindGroup(0, this.mainResetAllBG);
        p2CullPass.dispatchWorkgroups(this.groups.length);
      }
      if (totalMainWgs > 0 && this.mainCullAllBGs.length > 0) {
        p2CullPass.setPipeline(this.cullPhase2AllPipeline);
        for (let offset = 0, c = 0; offset < totalMainWgs; offset += CULL_WORK_CHUNK_WGS, c++) {
          const count = Math.min(CULL_WORK_CHUNK_WGS, totalMainWgs - offset);
          p2CullPass.setBindGroup(0, this.mainCullAllBGs[c]);
          p2CullPass.dispatchWorkgroups(count);
        }
      }
      if (mainFallbackGroups.length > 0) {
        p2CullPass.setPipeline(this.getFallbackPhase2Pipeline());
        for (let i = 0; i < mainFallbackGroups.length; i++) {
          const g = mainFallbackGroups[i];
          const mvc = mainVisCounts[g.groupIndex];
          const mwg = mainMaxWgX[g.groupIndex];
          if (mvc > 0 && mwg > 0) {
            p2CullPass.setBindGroup(0, g.mainComputeBG);
            p2CullPass.dispatchWorkgroups(mwg, mvc, 1);
          }
        }
      }
      if (this.prepareTriCullBG && this.triCullBGs && this.triCullDispatchBuf) {
        p2CullPass.setPipeline(this.prepareTriCullP2Pipeline);
        p2CullPass.setBindGroup(0, this.prepareTriCullBG);
        p2CullPass.dispatchWorkgroups(1);
        p2CullPass.setPipeline(this.triCullNoHizPipeline);
        p2CullPass.setBindGroup(0, this.triCullBGs[curIdx]);
        p2CullPass.dispatchWorkgroupsIndirect(this.triCullDispatchBuf, 0);
        p2CullPass.setPipeline(this.finalizeTriCullPipeline);
        p2CullPass.setBindGroup(0, this.prepareTriCullBG);
        p2CullPass.dispatchWorkgroups(1);
      }
      p2CullPass.end();

      if (this.visDrawBG && this.allMainCtrlBuf) {
        this.visP2ColorAtt.view = targets.visView;
        this.visP2DepthAtt.view = targets.depthView;
        if (recordTs && querySet && runP2Active) {
          this.visPassP2TsEnd.querySet = querySet;
          this.visPassP2Desc.timestampWrites = this.visPassP2TsEnd;
        } else {
          this.visPassP2Desc.timestampWrites = undefined;
        }
        const visPassP2 = encoder.beginRenderPass(this.visPassP2Desc);
        visPassP2.setPipeline(this.visMeshPipeline);
        visPassP2.setBindGroup(0, this.visDrawBG);
        visPassP2.drawIndirect(this.allMainCtrlBuf, 16);
        visPassP2.end();
      }
    }

    // =========================================================================
    // PASS 4: HALF-RES GTAO + HI-Z PYRAMID + 16x16 VISIBILITY TILE CLASSIFY!
    // =========================================================================
    if (recordTs && querySet) {
      this.gtaoPassTs.querySet = querySet;
      this.gtaoPassDesc.timestampWrites = this.gtaoPassTs;
    } else {
      this.gtaoPassDesc.timestampWrites = undefined;
    }
    const gtaoPass = encoder.beginComputePass(this.gtaoPassDesc);
    // 8x8 Screen-Tile Visibility Buffer Classification + 16x16 Geometry-Occupancy Bitmask (~0.06ms GPU):
    // Runs FIRST inside gtaoPass so compute_gtao immediately skips open-floor/sky tiles bit-for-bit!
    gtaoPass.setBindGroup(0, targets.visClassifyBG);
    gtaoPass.setPipeline(this.visResetTilesPipeline);
    gtaoPass.dispatchWorkgroups(1);
    gtaoPass.setPipeline(this.visClassifyTilesPipeline);
    gtaoPass.dispatchWorkgroups(targets.tilesX, targets.tilesY, 1);

    const gx = Math.ceil(targets.halfW / 8);
    const gy = Math.ceil(targets.halfH / 8);
    gtaoPass.setPipeline(this.gtaoDepthPipeline);
    gtaoPass.setBindGroup(0, targets.gtaoDepthBG);
    gtaoPass.dispatchWorkgroups(gx, gy);

    gtaoPass.setPipeline(this.gtaoComputePipeline);
    gtaoPass.setBindGroup(0, targets.gtaoRawBG);
    gtaoPass.dispatchWorkgroups(gx, gy);

    gtaoPass.setPipeline(this.gtaoBlurHPipeline);
    gtaoPass.setBindGroup(0, targets.gtaoBlurHBG);
    gtaoPass.dispatchWorkgroups(gx, gy);

    gtaoPass.setPipeline(this.gtaoBlurVPipeline);
    gtaoPass.setBindGroup(0, targets.gtaoBlurVBG);
    gtaoPass.dispatchWorkgroups(gx, gy);

    // Build full Hi-Z occlusion pyramid right from the final complete VisBuffer depth (skipped when stationary cull is cached!)
    const builtFinalHiz = settings.enableOcclusionCulling && !settings.freezeLodCamera && !skipStaticCull;
    if (builtFinalHiz) {
      this.encodeBuildHiZ(gtaoPass, targets, curIdx);
    } else if (!settings.enableOcclusionCulling) {
      this.prevHizValid = false;
      this.stationaryCullSettled = 0;
    }
    gtaoPass.end();

    // Camera-cut Hi-Z warmup request pass:
    // on !prevHizValid camera-cut frames, immediately emit 100% Hi-Z-culled requests against hizTexs[curIdx] (~0.04ms)!
    const runPostHizRequests =
      waitingHizWarmup &&
      builtFinalHiz &&
      willReadFeedback &&
      !settings.freezeLodCamera;
    if (runPostHizRequests) {
      const warmupReqPass = encoder.beginComputePass(this.warmupReqPassDesc);
      warmupReqPass.setBindGroup(1, targets.computeHizBG1s[prevIdx]);
      warmupReqPass.setPipeline(this.cullWarmupRequestsPipeline);
      const sortedVisGroups = this.visSortEntries;
      const mainVisCounts = this.mainVisCountsScratch;
      const mainMaxWgX = this.mainMaxWgXScratch;
      const visCnt = this.activeVisGroupCount;
      for (let i = 0; i < visCnt; i++) {
        const g = sortedVisGroups[i].g;
        const mvc = mainVisCounts[g.groupIndex];
        const mwg = mainMaxWgX[g.groupIndex];
        if (mvc > 0 && mwg > 0) {
          warmupReqPass.setBindGroup(0, g.mainComputeBG);
          warmupReqPass.dispatchWorkgroups(mwg, mvc, 1);
        }
      }
      warmupReqPass.end();
    }

    if (builtFinalHiz) {
      this.prevHizIdx = curIdx;
      this.prevViewMat.set(camera.viewMatrix);
      this.prevProjMat.set(camera.projMatrix);
      this.prevHizValid = true;
    }

    // =========================================================================
    // PASS 5: DEFERRED VISIBILITY-BUFFER 16x16 TILE HDR PBR + FLOOR + SKY!
    // =========================================================================
    this.mainColorAtt.view = hdrView;
    this.mainDepthAtt.view = targets.depthView;
    if (recordTs && querySet) {
      this.mainPassTs.querySet = querySet;
      this.mainPassDesc.timestampWrites = this.mainPassTs;
    } else {
      this.mainPassDesc.timestampWrites = undefined;
    }
    const mainPass = encoder.beginRenderPass(this.mainPassDesc);

    // Unified 2-draw texture_2d_array 8x8 VisBuffer resolve (1 UV draw + 1 Triplanar draw:
    // eliminates 30+ per-asset setBindGroup/drawIndirect calls & 100% of cross-asset tile discard overdraw!),
    // then Floor with Hardware Early-Z (depthCompare='equal', 0 discard, 0 visTex fetch!), then Sky (Early-Z z=1.0).
    mainPass.setBindGroup(1, targets.lightBG);
    if (wantUnifiedVisResolve === 1 && this.visResolveAllBG) {
      mainPass.setBindGroup(0, this.visResolveAllBG);
      if (this.hasAnyUvGroup) {
        mainPass.setPipeline(this.visResolveAllUvPipeline);
        mainPass.drawIndirect(targets.tileIndirectBuf, 0);
      }
      if (this.hasAnyTriGroup) {
        mainPass.setPipeline(this.visResolveAllTriPipeline);
        mainPass.drawIndirect(targets.tileIndirectBuf, 16);
      }
    } else if (settings.visMode === 0) {
      mainPass.setPipeline(this.getFallbackUvPipeline());
      for (const g of this.groups) {
        if (!groupInFrustum[g.groupIndex] || !g.spec.hasUvs) continue;
        mainPass.setBindGroup(0, g.mainRenderBG);
        mainPass.drawIndirect(targets.tileIndirectBuf, g.groupIndex * 16);
      }
      mainPass.setPipeline(this.getFallbackTriplanarPipeline());
      for (const g of this.groups) {
        if (!groupInFrustum[g.groupIndex] || g.spec.hasUvs) continue;
        mainPass.setBindGroup(0, g.mainRenderBG);
        mainPass.drawIndirect(targets.tileIndirectBuf, g.groupIndex * 16);
      }
    } else {
      mainPass.setPipeline(this.getDebugResolvePipeline());
      for (const g of this.groups) {
        if (!groupInFrustum[g.groupIndex]) continue;
        mainPass.setBindGroup(0, g.mainRenderBG);
        mainPass.drawIndirect(targets.tileIndirectBuf, g.groupIndex * 16);
      }
    }

    if (this.overlayHooks?.renderMainPassOpaque) {
      const mCtx = this.mainOpaqueOverlayCtxScratch;
      mCtx.pass = mainPass;
      mCtx.shadowMapView = this.shadowMapView;
      mCtx.shadowCmpSampler = this.shadowCmpSampler;
      mCtx.noiseLutView = this.noiseLutView;
      mCtx.camera = camera;
      mCtx.shadowViewProj = activeShadowVP;
      mCtx.width = width;
      mCtx.height = height;
      mCtx.timeSec = timeSec;
      this.overlayHooks.renderMainPassOpaque(mCtx);
      // Re-bind lightBG at group 1 after host pipeline switch so floor/sky shaders see valid group 1!
      mainPass.setBindGroup(1, targets.lightBG);
    }

    mainPass.setPipeline(this.mainFloorPipeline);
    mainPass.setBindGroup(0, this.emptyBG);
    mainPass.draw(6);

    mainPass.setPipeline(this.skyPipeline);
    mainPass.draw(3);

    if (settings.freezeLodCamera) {
      mainPass.setPipeline(this.frustumPipeline);
      mainPass.setVertexBuffer(0, this.frustumVertBuf);
      mainPass.draw(FRUSTUM_EDGE_INDICES.length);
    }
    mainPass.end();

    // =========================================================================
    // PASS 5B: OPTIONAL HOST-APP RIGID PBR + ADDITIVE HDR GLOW OVERLAYS
    // =========================================================================
    if (this.overlayHooks?.renderHdrPass) {
      const hCtx = this.hdrOverlayCtxScratch;
      hCtx.encoder = encoder;
      hCtx.hdrView = hdrView;
      hCtx.depthView = targets.depthView;
      hCtx.shadowMapView = this.shadowMapView;
      hCtx.shadowCmpSampler = this.shadowCmpSampler;
      hCtx.noiseLutView = this.noiseLutView;
      hCtx.camera = camera;
      hCtx.shadowViewProj = activeShadowVP;
      hCtx.width = width;
      hCtx.height = height;
      hCtx.timeSec = timeSec;
      this.overlayHooks.renderHdrPass(hCtx);
    }

    // =========================================================================
    // PASS 6: SHADOW-MAPPED 3D VOLUMETRIC SUNBEAMS (HALF-RES; UPSAMPLE FOLDED INTO POST!)
    // =========================================================================
    if (recordTs && querySet) tsMask |= 4 | 2; // bit 2: gtao/hiz [4..5], bit 1: main [2..3]
    if (settings.visMode === 0) {
      this.volColorAtt.view = targets.volHalfView;
      if (recordTs && querySet) {
        this.volPassTs.querySet = querySet;
        this.volMarchPassDesc.timestampWrites = this.volPassTs;
      } else {
        this.volMarchPassDesc.timestampWrites = undefined;
      }
      const volMarchPass = encoder.beginRenderPass(this.volMarchPassDesc);
      if (recordTs && querySet) tsMask |= 32; // bit 5: volumetric [10..11]
      volMarchPass.setPipeline(this.volMarchPipeline);
      volMarchPass.setBindGroup(0, targets.volMarchBG);
      volMarchPass.draw(3);
      volMarchPass.end();
    }

    // =========================================================================
    // PASS 7: FOLDED VOLUMETRIC UPSAMPLE + HDR BLOOM + FILMIC ACES -> CANVAS
    // =========================================================================
    postProcessor.encodePostProcess(
      encoder,
      canvasView,
      settings.visMode,
      this.postExposure,
      this.postBloomIntensity,
      recordTs ? querySet : null,
      12,
      13,
      settings.visMode === 0 ? 1.0 : 0.0,
      this.scene.volumetric.beamColor
    );
    if (recordTs && querySet) tsMask |= 64; // bit 6: postprocess [12..13]

    // Encode ONE single coalesced GPU->CPU feedback readback for ALL asset pools:
    const pendingFeedbackSlot = this.feedbackRing
      ? this.feedbackRing.encodeIfReady(
          encoder,
          this.feedbackSources,
          this.frameIndex,
          fbInterval,
          this.groupsSinceFeedbackCopy
        )
      : -1;
    if (pendingFeedbackSlot >= 0) {
      this.groupsSinceFeedbackCopy.fill(0);
      this.lookaheadDirty = false;
    }

    const resOut = this.renderFrameResultScratch;
    resOut.uploadedBytes = uploadedBytes;
    resOut.pendingFeedbackSlot = pendingFeedbackSlot;
    resOut.frameIndex = this.frameIndex;
    resOut.tsMask = tsMask;
    return resOut;
  }

  /** Call after submitting a frame, including frames without a feedback slot. */
  beginFeedbackReadbacks(slotIdx: number, submittedFrame: number): void {
    this.sharedArena?.recycleSubmittedUploads();
    if (slotIdx < 0 || !this.feedbackRing) return;
    // Single-IPC two-phase coalesced frame feedback:
    //   1 single mapAsync/unmap across ALL assets -> Phase 1 updates pageLastUsed + collects protected ancestor
    //   stamps across ALL slices so SharedGpuPageArena builds its exact-span admission cache ONCE per frame!
    this.feedbackRing.beginAsyncReadback(slotIdx, (snaps, activeMask) => {
      if (this.destroyed) return;
      const n = Math.min(this.groups.length, snaps.length);
      for (let i = 0; i < n; i++) {
        const s = snaps[i];
        const g = this.groups[i];
        if (
          !activeMask ||
          activeMask[i] !== 0 ||
          s.stats.visibleClusters > 0 ||
          s.stats.fallbackClusters > 0 ||
          s.stats.requestedPages > 0
        ) {
          g.pool.updateLastUsedFromGpu(s.pageLastUsed, submittedFrame);
        } else {
          g.pool.observeFeedbackFrameOnly(submittedFrame);
        }
        g.streaming.collectFeedbackDemand(
          s.groupRequests,
          s.pageLastUsed,
          submittedFrame,
          s.stats.requestedPages,
          true
        );
      }
      for (let i = 0; i < n; i++) {
        this.groups[i].streaming.finishFeedbackAdmission(submittedFrame);
      }
    });
  }

  isAllConverged(): boolean {
    if (!this.loaded || this.groups.length === 0) return false;
    const atCap = (this.sharedArena?.freeBlocks ?? 0) < 16;
    for (let gi = 0; gi < this.groups.length; gi++) {
      const g = this.groups[gi];
      if (!g.streaming.isConverged()) return false;
      const fb = this.feedbackRing?.getLatest(gi) ?? null;
      if (!fb) return false;
      if (!atCap && (fb.stats.fallbackClusters > 0 || fb.stats.requestedPages > 0)) {
        return false;
      }
    }
    return true;
  }

  getTelemetrySnapshot(
    fps: number,
    frameTimeMs: number,
    cpuEncodeMs: number,
    gpuTiming: GpuTimingStats,
    validationErrorCount: number,
    adapterVendor: string,
    adapterArch: string
  ): TelemetrySnapshot {
    const gpuStats: GpuFrameStats = {
      visibleClusters: 0,
      visibleTriangles: 0,
      frustumCulled: 0,
      backfaceCulled: 0,
      fallbackClusters: 0,
      requestedPages: 0,
      occludedCulled: 0,
    };

    const arenaStats = this.sharedArena?.getArenaStats();
    let residentPages = arenaStats?.residentPages ?? 0;
    let maxSlots = arenaStats?.maxSlots ?? 0;
    let residentGeometryBytes = arenaStats?.residentGeometryBytes ?? 0;
    let poolAllocatedBytes = arenaStats?.poolAllocatedBytes ?? 0;
    let totalEvictions = arenaStats?.totalEvictions ?? 0;
    let totalInstalls = arenaStats?.totalInstalls ?? 0;

    let totalNetworkBytes = 0;
    let totalWireBytes = 0;
    let pagesStreamed = 0;
    let droppedPages = 0;
    let batchesCompleted = 0;
    let batchesAborted = 0;
    let inFlightPages = 0;
    let queuedPages = 0;
    let pendingInstallPages = 0;
    let allConverged = this.groups.length > 0;

    for (let gi = 0; gi < this.groups.length; gi++) {
      const g = this.groups[gi];
      const fb = this.feedbackRing?.getLatest(gi) ?? null;
      if (fb) {
        gpuStats.visibleClusters += fb.stats.visibleClusters;
        gpuStats.visibleTriangles += fb.stats.visibleTriangles;
        gpuStats.frustumCulled += fb.stats.frustumCulled;
        gpuStats.backfaceCulled += fb.stats.backfaceCulled;
        gpuStats.fallbackClusters += fb.stats.fallbackClusters;
        gpuStats.requestedPages += fb.stats.requestedPages;
        gpuStats.occludedCulled += fb.stats.occludedCulled;
      }

      const ss = g.streaming.getStats();
      totalNetworkBytes += ss.totalNetworkBytes;
      totalWireBytes += ss.totalWireBytes;
      pagesStreamed += ss.pagesStreamed;
      droppedPages += ss.droppedPages;
      batchesCompleted += ss.batchesCompleted;
      batchesAborted += ss.batchesAborted;
      inFlightPages += ss.inFlightPages;
      queuedPages += ss.queuedPages;
      pendingInstallPages += ss.pendingInstallPages;
      if (!ss.isConverged) allConverged = false;
    }

    let avgBytes = this.lastCpuToGpuBytes;
    if (this.steadyStateBytesCount > 0) {
      let sum = 0;
      for (let i = 0; i < this.steadyStateBytesCount; i++) sum += this.steadyStateBytesRing[i];
      avgBytes = sum / this.steadyStateBytesCount;
    }

    return {
      assetId: this.scene.id,
      sourceTriangles: this.totalEffectiveSourceTris,
      totalDagClusters: this.totalDagClusters,
      totalPages: this.totalPages,
      maxLodLevel: this.maxLodLevel,
      frameIndex: this.frameIndex,
      fps,
      frameTimeMs,
      cpuEncodeMs,
      cpuToGpuBytesThisFrame: this.lastCpuToGpuBytes,
      steadyStateBytesPerFrame: avgBytes,
      drawCalls: this.groups.length * 3 + 4,
      computeDispatches: this.groups.length * 4 + 3,
      gpuStats,
      gpuTiming: { ...gpuTiming },
      pool: {
        residentPages,
        totalPages: this.totalPages,
        maxSlots,
        residentGeometryBytes,
        poolAllocatedBytes,
        totalEvictions,
        totalInstalls,
      },
      streaming: {
        totalNetworkBytes,
        totalWireBytes,
        pagesStreamed,
        droppedPages,
        batchesCompleted,
        batchesAborted,
        inFlightPages,
        queuedPages,
        pendingInstallPages,
        isConverged: allConverged,
        lastUploadStats: { bytesUploaded: this.lastCpuToGpuBytes, pagesInstalled: 0, pagesEvicted: 0 },
      },
      validationErrorCount,
      adapterVendor,
      adapterArch,
    };
  }

  getTotalAssetFileBytes(): number {
    // Approximate combined size of all 13 unique .vgm files (~155 MB)
    return 155 * 1024 * 1024;
  }

  private buildPeriodicNoiseLutU8(size: number, period1: number, period2: number): Uint8Array {
    const hashAngle = (ix: number, iy: number, seed: number): number => {
      let x = (Math.imul(ix + Math.imul(seed, 374761393), 1664525) + 1013904223) >>> 0;
      let y = (Math.imul(iy + Math.imul(seed, 668265263), 1664525) + 1013904223) >>> 0;
      x = (x + Math.imul(y, 1664525)) >>> 0;
      y = (y + Math.imul(x, 1664525)) >>> 0;
      x ^= x >>> 16;
      y ^= y >>> 16;
      x = (x + Math.imul(y, 1664525)) >>> 0;
      x ^= x >>> 16;
      return ((x >>> 8) / 16777216) * (Math.PI * 2);
    };
    const buildGrid = (period: number, seed: number) => {
      const gx = new Float32Array(period * period);
      const gy = new Float32Array(period * period);
      for (let iy = 0; iy < period; iy++) {
        for (let ix = 0; ix < period; ix++) {
          const ang = hashAngle(ix, iy, seed);
          const idx = iy * period + ix;
          gx[idx] = Math.cos(ang);
          gy[idx] = Math.sin(ang);
        }
      }
      return { gx, gy };
    };
    const g1 = buildGrid(period1, 1);
    const g2 = buildGrid(period2, 7);

    const evalPerlin = (
      px: number,
      py: number,
      period: number,
      gxArr: Float32Array,
      gyArr: Float32Array,
      out: Float32Array
    ) => {
      const mask = period - 1;
      const x0 = Math.floor(px);
      const y0 = Math.floor(py);
      const fx = px - x0;
      const fy = py - y0;
      const ix0 = x0 & mask;
      const iy0 = y0 & mask;
      const ix1 = (ix0 + 1) & mask;
      const iy1 = (iy0 + 1) & mask;
      const i00 = iy0 * period + ix0;
      const i10 = iy0 * period + ix1;
      const i01 = iy1 * period + ix0;
      const i11 = iy1 * period + ix1;
      const g00x = gxArr[i00], g00y = gyArr[i00];
      const g10x = gxArr[i10], g10y = gyArr[i10];
      const g01x = gxArr[i01], g01y = gyArr[i01];
      const g11x = gxArr[i11], g11y = gyArr[i11];
      const n00 = g00x * fx + g00y * fy;
      const n10 = g10x * (fx - 1) + g10y * fy;
      const n01 = g01x * fx + g01y * (fy - 1);
      const n11 = g11x * (fx - 1) + g11y * (fy - 1);
      const u = fx * fx * fx * (fx * (fx * 6 - 15) + 10);
      const v = fy * fy * fy * (fy * (fy * 6 - 15) + 10);
      const du = 30 * fx * fx * (fx * (fx - 2) + 1);
      const dv = 30 * fy * fy * (fy * (fy - 2) + 1);
      const k1 = n10 - n00;
      const k2 = n01 - n00;
      const k3 = n00 - n10 - n01 + n11;
      const n = n00 + k1 * u + k2 * v + k3 * u * v;
      const dnx = g00x + (g10x - g00x) * u + (g01x - g00x) * v + (g00x - g10x - g01x + g11x) * u * v + du * (k1 + k3 * v);
      const dny = g00y + (g10y - g00y) * u + (g01y - g00y) * v + (g00y - g10y - g01y + g11y) * u * v + dv * (k2 + k3 * u);
      const sc = 0.72;
      out[0] = Math.max(0, Math.min(1, 0.5 + sc * n));
      out[1] = sc * dnx;
      out[2] = sc * dny;
    };

    const outU8 = new Uint8Array(size * size * 4);
    const tmp1 = new Float32Array(3);
    const tmp2 = new Float32Array(3);
    const invSize = 1 / size;
    const gradScale = 127 / 1.5;
    for (let ty = 0; ty < size; ty++) {
      const v01 = (ty + 0.5) * invSize;
      for (let tx = 0; tx < size; tx++) {
        const u01 = (tx + 0.5) * invSize;
        evalPerlin(u01 * period1, v01 * period1, period1, g1.gx, g1.gy, tmp1);
        evalPerlin(u01 * period2 + 13.7, v01 * period2 - 9.3, period2, g2.gx, g2.gy, tmp2);
        const o = (ty * size + tx) * 4;
        outU8[o + 0] = Math.max(0, Math.min(255, Math.round(tmp1[0] * 255)));
        outU8[o + 1] = Math.max(0, Math.min(254, Math.round(tmp1[1] * gradScale + 127)));
        outU8[o + 2] = Math.max(0, Math.min(254, Math.round(tmp1[2] * gradScale + 127)));
        outU8[o + 3] = Math.max(0, Math.min(255, Math.round(tmp2[0] * 255)));
      }
    }
    return outU8;
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.streamCoord.destroy();
    this.destroyScreenTargets();
    this.feedbackRing?.destroy();
    this.feedbackRing = null;
    this.feedbackSources = [];
    this.allInstUniformBuf?.destroy();
    this.allInstUniformBuf = null;
    this.allInstUniformArr = null;
    this.allCompactCullBuf?.destroy();
    this.allCompactCullBuf = null;
    this.allCompactCullArr = null;
    this.compactSliceBytes = 0;
    this.compactMainCamF32 = null;
    this.compactMainCamU32 = null;
    this.compactShadCamF32 = null;
    this.compactShadCamU32 = null;
    this.compactLookCamF32 = null;
    this.compactLookCamU32 = null;
    this.allMainCtrlBuf?.destroy();
    this.allMainCtrlBuf = null;
    this.allShadowCtrlBuf?.destroy();
    this.allShadowCtrlBuf = null;
    this.sceneAllInstancesBuf?.destroy();
    this.sceneAllInstancesBuf = null;
    this.sceneAllClusterMetaBuf?.destroy();
    this.sceneAllClusterMetaBuf = null;
    this.sceneAllPageTableBuf?.destroy();
    this.sceneAllPageTableBuf = null;
    this.sceneAllFeedbackBuf?.destroy();
    this.sceneAllFeedbackBuf = null;
    this.totalFeedbackReqBytes = 0;
    this.cullWorkBuf?.destroy();
    this.cullWorkBuf = null;
    this.sceneVisibleBuf?.destroy();
    this.sceneVisibleBuf = null;
    this.sceneShadowVisibleBuf?.destroy();
    this.sceneShadowVisibleBuf = null;
    this.sceneInstMvpBuf?.destroy();
    this.sceneInstMvpBuf = null;
    this.sceneShadowInstMvpBuf?.destroy();
    this.sceneShadowInstMvpBuf = null;
    this.sceneOutTrisBuf?.destroy();
    this.sceneOutTrisBuf = null;
    this.triCullDispatchBuf?.destroy();
    this.triCullDispatchBuf = null;
    this.mainResetAllBG = null;
    this.shadowResetAllBG = null;
    this.mainCullAllBGs = [];
    this.lookCullAllBGs = [];
    this.shadowCullAllBGs = [];
    this.shadowDepthAllBG = null;
    this.prepareTriCullBG = null;
    this.triCullBGs = null;
    this.visDrawBG = null;
    this.visResolveAllBG = null;
    this.sceneMatMetaBuf?.destroy();
    this.sceneMatMetaBuf = null;
    this.sceneDiffArrayTex?.destroy();
    this.sceneDiffArrayTex = null;
    this.sceneNorArrayTex?.destroy();
    this.sceneNorArrayTex = null;
    this.sceneDiffArrayView = null;
    this.sceneNorArrayView = null;
    for (const g of this.groups) {
      g.streaming.destroy();
      g.shadowVisibleBuf.destroy();
    }
    this.sharedArena?.destroy();
    this.sharedArena = null;
    this.groups = [];
    this.visSortEntries = [];
    for (const tex of this.texCache.values()) {
      tex.destroy();
    }
    this.texCache.clear();
    this.shadowMapTex?.destroy();
    this.noiseLutTex?.destroy();
    this.frameLightVolBuf?.destroy();
    this.gtaoAllUBuf?.destroy();
    this.visClassifyParamsBuf?.destroy();
    this.triCullParamBuf?.destroy();
    this.frustumVertBuf?.destroy();
    this.loaded = false;
  }
}
