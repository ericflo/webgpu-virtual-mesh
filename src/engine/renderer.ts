import type { PreparedSceneSource } from './scene-source.ts';
import { requestVirtualMeshDevice, type VirtualMeshDevice } from './device.ts';
import cullSelectWgsl from './shaders/cull_select.wgsl?raw';
import hizBuildWgsl from './shaders/hiz_build.wgsl?raw';
import renderMeshWgsl from './shaders/render_mesh.wgsl?raw';

import { GpuFeedbackRing, type GpuFrameStats } from './feedback.ts';
import { GpuPagePool } from './gpu-pool.ts';
import { OrbitCamera, type CameraPose, type Vec3 } from './math.ts';
import {
  StreamingManager,
  type NetworkSimulationConfig,
  type StreamingLookaheadOptions,
  type StreamingStats,
} from './streaming-manager.ts';
import type { VgmMetadata } from './vgm-format.ts';
import { VirtualMeshSceneRenderer, type FreeFlyInputs } from './scene-renderer.ts';
import type { SceneOverlayHooks, VirtualMeshSceneDefinition } from './scene-types.ts';
import { getSharedDecodePool } from './decode-pool.ts';
import { HdrPostProcessor, selectHdrRenderFormat } from './postprocess.ts';
import { fetchStaticAssetMeta, planVgsRangesForAsset } from './static-range-source.ts';
import type { VgsAssetIndex } from './vgs-codec.ts';

export type VisMode =
  | 0 // Lit Studio PBR
  | 1 // Micro-LOD Clusters
  | 2 // LOD Depth Heatmap
  | 3 // Analytical Wireframe & Density
  | 4 // Streaming & Residency Pulse
  | 5; // World Normals

export interface EngineSettings {
  errorThresholdPx: number;
  memoryBudgetMB: number;
  visMode: VisMode;
  enableFrustumCulling: boolean;
  enableBackfaceCulling: boolean;
  enableOcclusionCulling: boolean;
  enablePrefetchFrustum: boolean;
  freezeLodCamera: boolean;
  netSim: NetworkSimulationConfig;
}

export interface GpuTimingStats {
  supported: boolean;
  cullMs: number;
  hizMs: number;
  renderMs: number;
  shadowMs?: number;
  prezMs?: number;
  volMs?: number;
  postMs?: number;
  totalGpuMs: number;
}

export interface TelemetrySnapshot {
  assetId: string;
  sourceTriangles: number;
  totalDagClusters: number;
  totalPages: number;
  maxLodLevel: number;
  frameIndex: number;
  fps: number;
  frameTimeMs: number;
  cpuEncodeMs: number;
  cpuToGpuBytesThisFrame: number;
  steadyStateBytesPerFrame: number;
  drawCalls: number;
  computeDispatches: number;
  gpuStats: GpuFrameStats;
  gpuTiming: GpuTimingStats;
  pool: ReturnType<GpuPagePool['getStats']>;
  streaming: StreamingStats;
  validationErrorCount: number;
  adapterVendor: string;
  adapterArch: string;
}

const UNIFORM_BUFFER_SIZE = 560; // 140 floats (exact 16-byte multiple; includes 4-bucket draw offsets/caps)

interface HizPyramidResources {
  width: number; // full-res depth width
  height: number; // full-res depth height
  hizW0: number;
  hizH0: number;
  mipCount: number;
  depthTex: GPUTexture;
  depthView: GPUTextureView;
  hizTex: GPUTexture;
  hizFullView: GPUTextureView;
  mipParamBuffers: GPUBuffer[];
  mip0Pipeline: GPUComputePipeline;
  mip0BindGroup: GPUBindGroup;
  hizSteps: Array<{ is4Mip: boolean; bg: GPUBindGroup; wgX: number; wgY: number }>;
}

export class VirtualMeshRenderer {
  readonly canvas: HTMLCanvasElement;
  readonly camera = new OrbitCamera();

  device!: GPUDevice;
  context!: GPUCanvasContext;
  canvasFormat!: GPUTextureFormat;
  hdrFormat: GPUTextureFormat = 'rgba16float';
  hasTimestampQuery = false;
  adapterVendor = 'unknown';
  adapterArch = 'unknown';

  settings: EngineSettings = {
    errorThresholdPx: 1.0,
    memoryBudgetMB: 24,
    visMode: 0,
    enableFrustumCulling: true,
    enableBackfaceCulling: true,
    enableOcclusionCulling: true,
    enablePrefetchFrustum: true,
    freezeLodCamera: false,
    netSim: { delayMs: 0, kbps: 0 },
  };

  meta: VgmMetadata | null = null;
  pool: GpuPagePool | null = null;
  streaming: StreamingManager | null = null;
  feedback: GpuFeedbackRing | null = null;

  // Core persistent GPU resources
  private uniformBuffer!: GPUBuffer;
  private uniformArrayBuf = new ArrayBuffer(UNIFORM_BUFFER_SIZE);
  private uniformF32 = new Float32Array(this.uniformArrayBuf);
  private uniformU32 = new Uint32Array(this.uniformArrayBuf);
  private selectionUniformsMatch = false;
  private steadyCutPool: GpuPagePool | null = null;
  private steadyCutRevision = -1;
  private uploadedUniforms = new Uint32Array(UNIFORM_BUFFER_SIZE / 4);

  private clusterMetaBuffer: GPUBuffer | null = null;
  private visibleClustersBuffer: GPUBuffer | null = null;
  private occludedCandidatesBuffer: GPUBuffer | null = null;

  // Single 176-byte packed ControlBlock buffer:
  //    0.. 63: Phase 1 4-bucket DrawIndirectArgs (<=48, <=84, <=112, <=128 tris)
  //   64..127: Phase 2 4-bucket DrawIndirectArgs
  //  128..143: Phase 2 DispatchIndirectArgs + occludedCount
  //  144..175: FrameStats (32 bytes)
  private controlBuffer!: GPUBuffer;
  private phase2DispatchBuffer!: GPUBuffer; // 16-byte INDIRECT|COPY_DST mirror (avoids same-scope Indirect+Storage hazard)
  private pageRequestBuffer: GPUBuffer | null = null;
  private pageLastUsedBuffer: GPUBuffer | null = null;
  private bucketOffsets = new Uint32Array(4);
  private bucketCaps = new Uint32Array(4);
  private activeBucketIndices: number[] = [];

  // Compute & Render Pipelines
  private resetPipeline!: GPUComputePipeline;
  private cullPhase1Pipeline!: GPUComputePipeline;
  private preparePhase2Pipeline!: GPUComputePipeline;
  private cullPhase2Pipeline!: GPUComputePipeline;
  private cullWarmupRequestsPipeline!: GPUComputePipeline;
  private hizMip0FourPipeline!: GPUComputePipeline;
  private hizMip0Pipeline!: GPUComputePipeline;
  private hizReducePipeline!: GPUComputePipeline;
  private hizReduce4Pipeline!: GPUComputePipeline;

  private renderPipelineShadedCanvas!: GPURenderPipeline;
  private renderPipelineDebugCanvas!: GPURenderPipeline;
  private skyPipelineCanvas!: GPURenderPipeline;
  private renderPipelineShadedRgba8!: GPURenderPipeline;
  private renderPipelineDebugRgba8!: GPURenderPipeline;
  private skyPipelineRgba8!: GPURenderPipeline;

  private postProcessor!: HdrPostProcessor;
  private studioPipelinesReady?: Promise<void>;

  private computeBGL0!: GPUBindGroupLayout;
  private computeBGL1!: GPUBindGroupLayout;
  private hizMip0BGL!: GPUBindGroupLayout;
  private hizReduceBGL!: GPUBindGroupLayout;
  private hizReduce4BGL!: GPUBindGroupLayout;
  private renderBGL!: GPUBindGroupLayout;

  private computeBG0: GPUBindGroup | null = null;
  private computeBG1: GPUBindGroup | null = null;
  private renderBG: GPUBindGroup | null = null;

  // Depth + Hi-Z pyramid (recreated only on viewport resize)
  private hizRes: HizPyramidResources | null = null;
  private prevHizValid = false;
  private prevCullView = new Float32Array(16);
  private prevCullProj = new Float32Array(16);
  private stationarySteadyFrames = 0;
  private lastSteadyW = 0;
  private lastSteadyH = 0;
  private lastSteadyThresh = -1;
  private lastSteadyVisMode = -1;
  private lastSteadyResPages = -1;
  private lastSteadyBypassCount = -1;

  // Optional GPU timestamp query ring (8 timestamps: 0-1 p1 cull, 2-3 p1 draw, 4-5 hiz+p2 cull, 6-7 p2 draw+hiz)
  private gpuTimingEnabled = true;
  private querySet: GPUQuerySet | null = null;
  private queryResolveBuf: GPUBuffer | null = null;
  private queryReadSlots: Array<{ buf: GPUBuffer; busy: boolean }> = [];
  private nextQuerySlot = 0;
  private gpuTiming: GpuTimingStats = { supported: false, cullMs: 0, hizMs: 0, renderMs: 0, totalGpuMs: 0 };
  lastRawGpuTiming: GpuTimingStats = { supported: false, cullMs: 0, hizMs: 0, renderMs: 0, shadowMs: 0, prezMs: 0, volMs: 0, postMs: 0, totalGpuMs: 0 };
  lastCpuEncodeMs = 0;

  // Frozen LOD camera state (for Inspect Frustum / Freeze LOD mode)
  private frozenCullViewProj = new Float32Array(16);
  private frozenCullView = new Float32Array(16);
  private frozenCullProj = new Float32Array(16);
  private frozenFrustumPlanes = new Float32Array(24);
  private frozenCullEye: [number, number, number] = [0, 0, 8];
  private frozenProjScale = 800;

  // Timing & telemetry counters
  private frameIndex = 0;
  private startTimeSec = performance.now() * 0.001;
  private lastFrameTimestamp = performance.now();
  private smoothFps = 60;
  private smoothFrameMs = 16.6;
  private smoothCpuMs = 0.2;
  private lastCpuToGpuBytes = UNIFORM_BUFFER_SIZE;
  private steadyStateBytesWindow: number[] = [];
  private cameraMovingFrames = 10;
  readonly validationErrors: string[] = [];

  // Dedicated full-fidelity reference pool (allocated ONLY when explicitly requested!)
  private vgsIndex: VgsAssetIndex | null = null;
  private referencePool: GpuPagePool | null = null;
  private referenceComputeBG0: GPUBindGroup | null = null;
  private referenceRenderBG: GPUBindGroup | null = null;

  // Generic Multi-Asset Virtualized Scene Renderer & host-registered scene factories
  isSceneMode = false;
  sceneRenderer: VirtualMeshSceneRenderer | null = null;
  private sceneFactories = new Map<string, () => VirtualMeshSceneDefinition>();
  private freeFlyInputs: FreeFlyInputs = {
    fwd: false,
    back: false,
    left: false,
    right: false,
    up: false,
    down: false,
    fast: false,
  };

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
  }

  async init(preparedDevice?: Promise<VirtualMeshDevice>): Promise<void> {
    const deviceReady = preparedDevice ?? requestVirtualMeshDevice();
    getSharedDecodePool().warmUp();
    const { adapter, device } = await deviceReady;
    this.device = device;
    this.hasTimestampQuery = device.features.has('timestamp-query');
    this.adapterVendor = adapter.info?.vendor || 'unknown';
    this.adapterArch = adapter.info?.architecture || 'unknown';
    this.hdrFormat = selectHdrRenderFormat(this.device);

    this.device.addEventListener('uncapturederror', (ev) => {
      const msg = (ev as GPUUncapturedErrorEvent).error?.message ?? 'Unknown WebGPU error';
      this.validationErrors.push(msg);
      console.error('[WebGPU Validation Error]', msg);
    });

    const ctx = this.canvas.getContext('webgpu');
    if (!ctx) {
      throw new Error('Failed to acquire WebGPU canvas context.');
    }
    this.context = ctx;
    this.canvasFormat = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({
      device: this.device,
      format: this.canvasFormat,
      alphaMode: 'opaque',
    });

    if (this.hasTimestampQuery) {
      this.querySet = this.device.createQuerySet({
        label: 'vgm-timestamps',
        type: 'timestamp',
        count: 16,
      });
      this.queryResolveBuf = this.device.createBuffer({
        label: 'vgm-timestamp-resolve',
        size: 16 * 8,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      this.queryReadSlots = [0, 1, 2].map((i) => ({
        buf: this.device.createBuffer({
          label: `vgm-timestamp-read-${i}`,
          size: 16 * 8,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        }),
        busy: false,
      }));
      this.gpuTiming.supported = true;
    }
  }

  private async createStudioBuffersAndPipelines(): Promise<void> {
    const pending: Promise<void>[] = [];
    this.uploadedUniforms.fill(0);
    this.uniformBuffer = this.device.createBuffer({
      label: 'vgm-uniforms',
      size: UNIFORM_BUFFER_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.controlBuffer = this.device.createBuffer({
      label: 'vgm-control-block',
      size: 176,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });
    this.phase2DispatchBuffer = this.device.createBuffer({
      label: 'vgm-p2-dispatch-indirect',
      size: 16,
      usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
    });

    const cullModule = this.device.createShaderModule({
      label: 'vgm-cull-select-shader',
      code: cullSelectWgsl,
    });
    const hizModule = this.device.createShaderModule({
      label: 'vgm-hiz-build-shader',
      code: hizBuildWgsl,
    });
    const renderModule = this.device.createShaderModule({
      label: 'vgm-render-mesh-shader',
      code: renderMeshWgsl,
    });

    // Compute BGL 0 (8 storage buffers total -> 100% portable within universal WebGPU 1.0 Core limit of 8!) & BGL 1 (Hi-Z tex)
    this.computeBGL0 = this.device.createBindGroupLayout({
      label: 'vgm-compute-bgl0',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.computeBGL1 = this.device.createBindGroupLayout({
      label: 'vgm-compute-bgl1',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
      ],
    });

    const computeLayout = this.device.createPipelineLayout({
      bindGroupLayouts: [this.computeBGL0, this.computeBGL1],
    });

    pending.push(this.device.createComputePipelineAsync({
      label: 'vgm-reset-indirect',
      layout: computeLayout,
      compute: { module: cullModule, entryPoint: 'reset_indirect' },
    }).then(pipeline => { this.resetPipeline = pipeline; }));
    pending.push(this.device.createComputePipelineAsync({
      label: 'vgm-cull-phase1',
      layout: computeLayout,
      compute: { module: cullModule, entryPoint: 'cull_phase1' },
    }).then(pipeline => { this.cullPhase1Pipeline = pipeline; }));
    pending.push(this.device.createComputePipelineAsync({
      label: 'vgm-prepare-phase2',
      layout: computeLayout,
      compute: { module: cullModule, entryPoint: 'prepare_phase2_dispatch' },
    }).then(pipeline => { this.preparePhase2Pipeline = pipeline; }));
    pending.push(this.device.createComputePipelineAsync({
      label: 'vgm-cull-phase2',
      layout: computeLayout,
      compute: { module: cullModule, entryPoint: 'cull_phase2' },
    }).then(pipeline => { this.cullPhase2Pipeline = pipeline; }));
    pending.push(this.device.createComputePipelineAsync({
      label: 'vgm-cull-warmup-requests',
      layout: computeLayout,
      compute: { module: cullModule, entryPoint: 'cull_warmup_requests' },
    }).then(pipeline => { this.cullWarmupRequestsPipeline = pipeline; }));

    // Hi-Z Build Pipelines
    this.hizMip0BGL = this.device.createBindGroupLayout({
      label: 'vgm-hiz-mip0-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'depth', viewDimension: '2d' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' },
        },
      ],
    });
    this.hizReduceBGL = this.device.createBindGroupLayout({
      label: 'vgm-hiz-reduce-bgl',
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
    this.hizReduce4BGL = this.device.createBindGroupLayout({
      label: 'vgm-hiz-reduce4-bgl',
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

    pending.push(this.device.createComputePipelineAsync({
      label: 'vgm-hiz-mip0',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.hizMip0BGL] }),
      compute: { module: hizModule, entryPoint: 'build_mip0' },
    }).then(pipeline => { this.hizMip0Pipeline = pipeline; }));
    pending.push(this.device.createComputePipelineAsync({
      label: 'vgm-hiz-mip0-four',
      layout: 'auto',
      compute: { module: hizModule, entryPoint: 'build_mip0_4' },
    }).then(pipeline => { this.hizMip0FourPipeline = pipeline; }));
    pending.push(this.device.createComputePipelineAsync({
      label: 'vgm-hiz-reduce',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.hizReduceBGL] }),
      compute: { module: hizModule, entryPoint: 'reduce_mip' },
    }).then(pipeline => { this.hizReducePipeline = pipeline; }));
    pending.push(this.device.createComputePipelineAsync({
      label: 'vgm-hiz-reduce4',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.hizReduce4BGL] }),
      compute: { module: hizModule, entryPoint: 'reduce_mip4' },
    }).then(pipeline => { this.hizReduce4Pipeline = pipeline; }));

    this.renderBGL = this.device.createBindGroupLayout({
      label: 'vgm-render-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    });

    const renderLayout = this.device.createPipelineLayout({
      bindGroupLayouts: [this.renderBGL],
    });

    const makeRenderPipelines = async (colorFormat: GPUTextureFormat) => {
      const shadedPipe = this.device.createRenderPipelineAsync({
        label: `vgm-mesh-shaded-${colorFormat}`,
        layout: renderLayout,
        vertex: { module: renderModule, entryPoint: 'vs_main_shaded' },
        fragment: {
          module: renderModule,
          entryPoint: 'fs_main_shaded',
          targets: [{ format: colorFormat }],
        },
        primitive: {
          topology: 'triangle-list',
          cullMode: 'back',
          frontFace: 'ccw',
        },
        depthStencil: {
          format: 'depth32float',
          depthWriteEnabled: true,
          depthCompare: 'less',
        },
      });

      const debugPipe = this.device.createRenderPipelineAsync({
        label: `vgm-mesh-debug-${colorFormat}`,
        layout: renderLayout,
        vertex: { module: renderModule, entryPoint: 'vs_main' },
        fragment: {
          module: renderModule,
          entryPoint: 'fs_main',
          targets: [{ format: colorFormat }],
        },
        primitive: {
          topology: 'triangle-list',
          cullMode: 'back',
          frontFace: 'ccw',
        },
        depthStencil: {
          format: 'depth32float',
          depthWriteEnabled: true,
          depthCompare: 'less',
        },
      });

      const skyPipe = this.device.createRenderPipelineAsync({
        label: `vgm-sky-${colorFormat}`,
        layout: renderLayout,
        vertex: { module: renderModule, entryPoint: 'vs_sky' },
        fragment: {
          module: renderModule,
          entryPoint: 'fs_sky',
          targets: [{ format: colorFormat }],
        },
        primitive: {
          topology: 'triangle-list',
          cullMode: 'none',
        },
        depthStencil: {
          format: 'depth32float',
          depthWriteEnabled: false,
          depthCompare: 'less-equal',
        },
      });
      return Promise.all([shadedPipe, debugPipe, skyPipe]);
    };

    const canvas = makeRenderPipelines(this.canvasFormat);
    const offscreen = this.canvasFormat === 'rgba8unorm' ? canvas : makeRenderPipelines('rgba8unorm');
    const [canvasPipelines, offscreenPipelines] = await Promise.all([canvas, offscreen, ...pending]);
    [this.renderPipelineShadedCanvas, this.renderPipelineDebugCanvas, this.skyPipelineCanvas] = canvasPipelines;
    [this.renderPipelineShadedRgba8, this.renderPipelineDebugRgba8, this.skyPipelineRgba8] = offscreenPipelines;
  }

  private ensureDepthAndHiZ(width: number, height: number): HizPyramidResources {
    if (this.hizRes && this.hizRes.width === width && this.hizRes.height === height) {
      return this.hizRes;
    }
    this.destroyHizResources();

    const prevPow2 = (v: number) => {
      let p = 1;
      while ((p << 1) <= v) p <<= 1;
      return p;
    };
    // Exact power-of-two Hi-Z dimensions guarantee zero odd-mip UV drift across all mip levels!
    const hizW0 = Math.max(1, prevPow2(Math.max(1, Math.min(width, 1024))));
    const hizH0 = Math.max(1, prevPow2(Math.max(1, Math.min(height, 1024))));
    const mipCount = Math.floor(Math.log2(Math.max(hizW0, hizH0))) + 1;

    const depthTex = this.device.createTexture({
      label: 'vgm-depth',
      size: { width, height },
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const depthView = depthTex.createView();

    const hizTex = this.device.createTexture({
      label: 'vgm-hiz-pyramid',
      size: { width: hizW0, height: hizH0 },
      mipLevelCount: mipCount,
      format: 'r32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    const hizFullView = hizTex.createView({ baseMipLevel: 0, mipLevelCount: mipCount });

    const mipViews: GPUTextureView[] = [];
    const mipSizes: Array<{ w: number; h: number }> = [];
    for (let m = 0; m < mipCount; m++) {
      mipViews.push(hizTex.createView({ baseMipLevel: m, mipLevelCount: 1 }));
      mipSizes.push({
        w: Math.max(1, hizW0 >>> m),
        h: Math.max(1, hizH0 >>> m),
      });
    }

    const mipParamBuffers: GPUBuffer[] = [];
    const makeParamBuf = (srcW: number, srcH: number, dstW: number, dstH: number) => {
      const b = this.device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(b, 0, new Uint32Array([srcW, srcH, dstW, dstH]));
      mipParamBuffers.push(b);
      return b;
    };

    const p0 = makeParamBuf(width, height, hizW0, hizH0);
    // The fused kernel writes four complete mips per 8x8 workgroup.
    // Both base dimensions are powers of two, so 8 or larger is exactly divisible.
    const fourMips = hizW0 >= 8 && hizH0 >= 8;
    const mip0Pipeline = fourMips ? this.hizMip0FourPipeline : this.hizMip0Pipeline;
    const entries: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: p0 } },
      { binding: 1, resource: depthView },
      { binding: 2, resource: mipViews[0] },
    ];
    if (fourMips) {
      entries.push(
        { binding: 4, resource: mipViews[1] },
        { binding: 5, resource: mipViews[2] },
        { binding: 6, resource: mipViews[3] }
      );
    }
    const mip0BindGroup = this.device.createBindGroup({
      label: 'vgm-hiz-mip0-bg',
      layout: mip0Pipeline.getBindGroupLayout(0),
      entries,
    });

    const hizSteps: Array<{ is4Mip: boolean; bg: GPUBindGroup; wgX: number; wgY: number }> = [];
    for (let m = fourMips ? 4 : 1; m < mipCount; ) {
      const dst1 = mipSizes[m];
      if (m + 3 < mipCount && dst1.w >= 8 && dst1.h >= 8 && (dst1.w & 7) === 0 && (dst1.h & 7) === 0) {
        hizSteps.push({
          is4Mip: true,
          bg: this.device.createBindGroup({
            label: `vgm-hiz-reduce4-${m}`,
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
        const pm = makeParamBuf(mipSizes[m - 1].w, mipSizes[m - 1].h, dst1.w, dst1.h);
        hizSteps.push({
          is4Mip: false,
          bg: this.device.createBindGroup({
            label: `vgm-hiz-reduce-${m}`,
            layout: this.hizReduceBGL,
            entries: [
              { binding: 0, resource: { buffer: pm } },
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

    this.hizRes = {
      width,
      height,
      hizW0,
      hizH0,
      mipCount,
      depthTex,
      depthView,
      hizTex,
      hizFullView,
      mipParamBuffers,
      mip0Pipeline,
      mip0BindGroup,
      hizSteps,
    };
    this.prevHizValid = false;
    this.rebindComputeGroup1();
    return this.hizRes;
  }

  private destroyHizResources(): void {
    this.steadyCutPool = null;
    if (!this.hizRes) return;
    this.hizRes.depthTex.destroy();
    this.hizRes.hizTex.destroy();
    for (const b of this.hizRes.mipParamBuffers) b.destroy();
    this.hizRes = null;
    this.prevHizValid = false;
  }

  private encodeBuildHiZ(pass: GPUComputePassEncoder, hiz: HizPyramidResources): void {
    pass.setPipeline(hiz.mip0Pipeline);
    pass.setBindGroup(0, hiz.mip0BindGroup);
    pass.dispatchWorkgroups(Math.ceil(hiz.hizW0 / 8), Math.ceil(hiz.hizH0 / 8));

    let curPipe4: boolean | null = null;
    for (let i = 0; i < hiz.hizSteps.length; i++) {
      const st = hiz.hizSteps[i];
      if (curPipe4 !== st.is4Mip) {
        pass.setPipeline(st.is4Mip ? this.hizReduce4Pipeline : this.hizReducePipeline);
        curPipe4 = st.is4Mip;
      }
      pass.setBindGroup(0, st.bg);
      pass.dispatchWorkgroups(st.wgX, st.wgY);
    }
  }

  setFreeFlyInputs(inputs: Partial<FreeFlyInputs>): void {
    Object.assign(this.freeFlyInputs, inputs);
  }

  /**
   * Signature layperson "AHA!" action:
   * Freezes GPU LOD selection & culling from the current camera view, renders the glowing
   * electric-cyan 3D camera frustum pyramid, and smoothly pulls back into an overview
   * so visitors literally SEE that ~98-99% of the world was culled live on the GPU!
   */
  triggerFreezeAndFlyUp(enable: boolean): void {
    if (this.isSceneMode && this.sceneRenderer) {
      if (enable) {
        this.setFreezeLodCamera(true);
        this.sceneRenderer.flyUpForFreezeInspect(this.camera);
      } else {
        this.setFreezeLodCamera(false);
        this.sceneRenderer.restorePreFreezeCamera(this.camera);
      }
      return;
    }
    this.setFreezeLodCamera(enable);
  }

  /**
   * Register a named multi-asset virtualized scene factory so host apps can load
   * custom worlds cleanly without coupling scene definitions into the engine library.
   */
  registerSceneFactory(id: string, factory: () => VirtualMeshSceneDefinition): void {
    this.sceneFactories.set(id, factory);
  }

  getDevice(): GPUDevice {
    return this.device;
  }

  getSceneRenderer(): VirtualMeshSceneRenderer | null {
    return this.sceneRenderer;
  }

  setSceneOverlayHooks(hooks: SceneOverlayHooks | null): void {
    if (this.sceneRenderer) {
      this.sceneRenderer.overlayHooks = hooks;
    }
  }

  setDirectCameraLookAt(
    eye: Vec3,
    target: Vec3,
    up: Vec3 = [0, 1, 0],
    fovYDeg = 48
  ): void {
    if (this.isSceneMode && this.sceneRenderer) {
      this.sceneRenderer.setDirectLookAtCamera(this.camera, eye, target, up, fovYDeg);
    } else {
      this.camera.setDirectLookAt(eye, target, up, fovYDeg);
    }
  }

  updateSceneInstanceTransform(
    assetId: string,
    instanceIndex: number,
    pos: Vec3,
    rot: Vec3,
    scale: Vec3
  ): boolean {
    return this.sceneRenderer?.updateInstanceTransform(assetId, instanceIndex, pos, rot, scale) ?? false;
  }

  setSceneDynamicParams(
    p0?: [number, number, number, number],
    p1?: [number, number, number, number],
    p2?: [number, number, number]
  ): void {
    this.sceneRenderer?.setDynamicParams(p0, p1, p2);
  }

  setStreamingLookaheadPos(pos: Vec3 | null, options?: StreamingLookaheadOptions): void {
    this.sceneRenderer?.setStreamingLookaheadPos(pos, options);
  }

  async loadScene(input: VirtualMeshSceneDefinition | PreparedSceneSource, initialCamera?: CameraPose): Promise<void> {
    const [scene, source] = 'scene' in input ? [input.scene, input] : [input, undefined];
    this.unloadAsset();
    this.isSceneMode = true;
    const renderer = new VirtualMeshSceneRenderer(this.device, scene);
    this.sceneRenderer = renderer;
    const loading = renderer.load(this.settings.memoryBudgetMB, source);
    this.postProcessor ??= new HdrPostProcessor(this.device, this.canvasFormat);
    await loading;
    if (this.sceneRenderer !== renderer) return;
    this.camera.near = scene.cameraNear ?? 0.25;
    this.camera.far = scene.cameraFar ?? 950.0;
    this.camera.minDistance = 0.85;
    this.camera.maxDistance = Math.max(380.0, (scene.cameraFar ?? 950.0) * 0.4);
    this.camera.fovYDeg = scene.bookmarks[0]?.fovYDeg ?? 46.0;
    this.camera.clearDirectLookAt();
    if (initialCamera) {
      this.camera.setPoseImmediate(initialCamera);
    } else if (scene.bookmarks[0]) {
      this.sceneRenderer.applyBookmark(scene.bookmarks[0].id, this.camera, true);
    }
    this.settings.freezeLodCamera = false;
    this.frameIndex = 0;
  }

  async loadAsset(assetId: string, initialCamera?: CameraPose): Promise<VgmMetadata | null> {
    const factory = this.sceneFactories.get(assetId);
    if (factory) {
      await this.loadScene(factory(), initialCamera);
      return null;
    }
    this.unloadAsset();

    const [loaded] = await Promise.all([
      fetchStaticAssetMeta(assetId),
      this.studioPipelinesReady ??= this.createStudioBuffersAndPipelines(),
    ]);
    const meta = loaded.meta;
    this.vgsIndex = loaded.vgsIndex;
    this.meta = meta;

    this.camera.near = 0.05;
    this.camera.far = 160.0;
    this.camera.minDistance = 0.55;
    this.camera.maxDistance = 35.0;
    this.camera.fovYDeg = 48.0;
    this.camera.clearDirectLookAt();

    // Hot/Cold split ClusterMeta (24B hot + 56B cold) + exact 4-bucket triangle-count capacities!
    const totalCl = meta.header.totalClusters;
    const srcMetaU32 = new Uint32Array(
      meta.clusterMetaBytes.buffer,
      meta.clusterMetaBytes.byteOffset,
      totalCl * 20
    );
    const splitMetaU32 = new Uint32Array(totalCl * 20);
    const coldBaseOff = totalCl * 6;
    let cnt48 = 0;
    let cnt84 = 0;
    let cnt112 = 0;
    let cnt128 = 0;
    for (let ci = 0; ci < totalCl; ci++) {
      const s = ci * 20;
      const h = ci * 6;
      const c = coldBaseOff + ci * 14;
      // Hot 24B: parentSphere (8..11), parentError (13), lodAndGroup (19)
      splitMetaU32[h + 0] = srcMetaU32[s + 8];
      splitMetaU32[h + 1] = srcMetaU32[s + 9];
      splitMetaU32[h + 2] = srcMetaU32[s + 10];
      splitMetaU32[h + 3] = srcMetaU32[s + 11];
      splitMetaU32[h + 4] = srcMetaU32[s + 13];
      splitMetaU32[h + 5] = srcMetaU32[s + 19];
      // Cold 56B: cullSphere (0..3), ownSphere (4..7), ownError (12), cone..vertCountTriCnt (14..18)
      splitMetaU32[c + 0] = srcMetaU32[s + 0];
      splitMetaU32[c + 1] = srcMetaU32[s + 1];
      splitMetaU32[c + 2] = srcMetaU32[s + 2];
      splitMetaU32[c + 3] = srcMetaU32[s + 3];
      splitMetaU32[c + 4] = srcMetaU32[s + 4];
      splitMetaU32[c + 5] = srcMetaU32[s + 5];
      splitMetaU32[c + 6] = srcMetaU32[s + 6];
      splitMetaU32[c + 7] = srcMetaU32[s + 7];
      splitMetaU32[c + 8] = srcMetaU32[s + 12];
      splitMetaU32[c + 9] = srcMetaU32[s + 14];
      splitMetaU32[c + 10] = srcMetaU32[s + 15];
      splitMetaU32[c + 11] = srcMetaU32[s + 16];
      splitMetaU32[c + 12] = srcMetaU32[s + 17];
      const vtc = srcMetaU32[s + 18];
      splitMetaU32[c + 13] = vtc;
      const tc = (vtc >>> 16) & 0x7fff;
      if (tc <= 48) cnt48++;
      else if (tc <= 84) cnt84++;
      else if (tc <= 112) cnt112++;
      else cnt128++;
    }
    this.bucketOffsets[0] = 0;
    this.bucketOffsets[1] = cnt48;
    this.bucketOffsets[2] = cnt48 + cnt84;
    this.bucketOffsets[3] = cnt48 + cnt84 + cnt112;
    this.bucketCaps[0] = cnt48;
    this.bucketCaps[1] = cnt84;
    this.bucketCaps[2] = cnt112;
    this.bucketCaps[3] = cnt128;
    this.activeBucketIndices = [];
    for (let b = 0; b < 4; b++) {
      if (this.bucketCaps[b] > 0) this.activeBucketIndices.push(b);
    }

    this.clusterMetaBuffer = this.device.createBuffer({
      label: 'vgm-cluster-meta',
      size: splitMetaU32.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.clusterMetaBuffer, 0, splitMetaU32);

    const maxVis = Math.max(1024, meta.header.totalClusters);
    this.visibleClustersBuffer = this.device.createBuffer({
      label: 'vgm-visible-clusters',
      size: maxVis * 24,
      usage: GPUBufferUsage.STORAGE,
    });
    this.occludedCandidatesBuffer = this.device.createBuffer({
      label: 'vgm-occluded-candidates',
      size: maxVis * 16,
      usage: GPUBufferUsage.STORAGE,
    });

    const groupReqBufBytes = Math.max(4, meta.header.totalGroups * 4);
    const pageUseBufBytes = Math.max(4, meta.header.totalPages * 4);
    this.pageRequestBuffer = this.device.createBuffer({
      label: 'vgm-group-requests',
      size: groupReqBufBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.pageLastUsedBuffer = this.device.createBuffer({
      label: 'vgm-page-last-used',
      size: pageUseBufBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });

    this.rebuildPool(this.settings.memoryBudgetMB);
    this.feedback = new GpuFeedbackRing(this.device, meta.header.totalPages, meta.header.totalGroups);

    if (initialCamera) {
      this.camera.setPoseImmediate(initialCamera);
    }
    this.settings.freezeLodCamera = false;
    this.frameIndex = 0;
    this.prevHizValid = false;
    this.stationarySteadyFrames = 0;
    this.steadyStateBytesWindow = [];
    this.cameraMovingFrames = 20;
    return meta;
  }

  rebuildPool(memoryBudgetMB: number): void {
    this.settings.memoryBudgetMB = memoryBudgetMB;
    if (this.isSceneMode && this.sceneRenderer) {
      this.sceneRenderer.rebuildPools(memoryBudgetMB);
      return;
    }
    if (!this.meta) return;

    this.steadyCutPool = null;
    this.streaming?.destroy();
    this.pool?.destroy();

    const budgetBytes = Math.max(2, memoryBudgetMB) * 1024 * 1024;
    this.pool = new GpuPagePool(this.device, this.meta, budgetBytes);
    this.streaming = new StreamingManager(this.meta, this.pool);
    this.streaming.vgsIndex = this.vgsIndex;
    this.streaming.netSim = { ...this.settings.netSim };

    this.prevHizValid = false;
    this.stationarySteadyFrames = 0;
    this.rebindMainPool();
  }

  private rebindComputeGroup1(): void {
    if (!this.hizRes) {
      this.computeBG1 = null;
      return;
    }
    this.computeBG1 = this.device.createBindGroup({
      label: 'vgm-compute-bg1',
      layout: this.computeBGL1,
      entries: [{ binding: 0, resource: this.hizRes.hizFullView }],
    });
  }

  private rebindMainPool(): void {
    if (
      !this.pool ||
      !this.clusterMetaBuffer ||
      !this.visibleClustersBuffer ||
      !this.occludedCandidatesBuffer ||
      !this.pageRequestBuffer ||
      !this.pageLastUsedBuffer
    ) {
      return;
    }

    this.computeBG0 = this.device.createBindGroup({
      label: 'vgm-compute-bg0',
      layout: this.computeBGL0,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.clusterMetaBuffer } },
        { binding: 2, resource: { buffer: this.pool.pageTableBuffer } },
        { binding: 3, resource: { buffer: this.visibleClustersBuffer } },
        { binding: 4, resource: { buffer: this.controlBuffer } },
        { binding: 5, resource: { buffer: this.pageRequestBuffer } },
        { binding: 6, resource: { buffer: this.pageLastUsedBuffer } },
        { binding: 7, resource: { buffer: this.occludedCandidatesBuffer } },
        { binding: 8, resource: { buffer: this.pool.pagePoolBuffer } },
      ],
    });

    this.renderBG = this.device.createBindGroup({
      label: 'vgm-render-bg',
      layout: this.renderBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.visibleClustersBuffer } },
        { binding: 2, resource: { buffer: this.pool.pagePoolBuffer } },
        { binding: 3, resource: { buffer: this.pool.pageLoadFramesBuffer } },
      ],
    });

    this.rebindComputeGroup1();
  }

  setFreezeLodCamera(freeze: boolean): void {
    if (this.isSceneMode && this.sceneRenderer) {
      if (freeze && !this.settings.freezeLodCamera) {
        const w = Math.max(1, this.canvas.width);
        const h = Math.max(1, this.canvas.height);
        this.sceneRenderer.captureFrozenSnapshot(this.camera, w, h);
      }
      this.settings.freezeLodCamera = freeze;
      return;
    }
    if (freeze && !this.settings.freezeLodCamera) {
      const w = Math.max(1, this.canvas.width);
      const h = Math.max(1, this.canvas.height);
      this.camera.update(0, w / h, true);
      this.frozenCullViewProj.set(this.camera.viewProjMatrix);
      this.frozenCullView.set(this.camera.viewMatrix);
      this.frozenCullProj.set(this.camera.projMatrix);
      this.frozenFrustumPlanes.set(this.camera.frustumPlanes);
      this.frozenCullEye = [this.camera.eyePos[0], this.camera.eyePos[1], this.camera.eyePos[2]];
      this.frozenProjScale = this.camera.getProjScale(h);
    }
    this.settings.freezeLodCamera = freeze;
  }

  setGpuTimingEnabled(enabled: boolean): void {
    this.gpuTimingEnabled = Boolean(enabled);
  }

  invalidateHiZ(): void {
    this.steadyCutPool = null;
    this.prevHizValid = false;
    this.stationarySteadyFrames = 0;
    this.cameraMovingFrames = 24;
    this.pool?.notifyCameraOrLodChanged(this.frameIndex, true);
  }

  private writeUniforms(
    width: number,
    height: number,
    referenceMode: boolean,
    pool: GpuPagePool,
    hiz: HizPyramidResources,
    usePrevHiZ: boolean,
    skipPhase2 = false
  ): number {
    const meta = this.meta!;
    const f32 = this.uniformF32;
    const u32 = this.uniformU32;

    const useFrozen = this.settings.freezeLodCamera && !referenceMode;
    const activeCullView = useFrozen ? this.frozenCullView : this.camera.viewMatrix;
    const activeCullProj = useFrozen ? this.frozenCullProj : this.camera.projMatrix;
    const activePlanes = useFrozen ? this.frozenFrustumPlanes : this.camera.frustumPlanes;

    f32.set(this.camera.viewProjMatrix, 0);                        //   0..15:  viewProj
    f32.set(activeCullView, 16);                                   //  16..31:  cullView
    f32.set(activeCullProj, 32);                                   //  32..47:  cullProj
    f32.set(usePrevHiZ ? this.prevCullView : activeCullView, 48);  //  48..63:  prevCullView
    f32.set(usePrevHiZ ? this.prevCullProj : activeCullProj, 64);  //  64..79:  prevCullProj
    f32.set(activePlanes, 80);                                     //  80..103: frustumPlanes[6]

    // 104..107: camPosAndProjScale
    const projScale = useFrozen ? this.frozenProjScale : this.camera.getProjScale(height);
    f32[104] = this.camera.eyePos[0];
    f32[105] = this.camera.eyePos[1];
    f32[106] = this.camera.eyePos[2];
    f32[107] = projScale;

    // 108..111: cullCamPosAndThresh
    const cullEye = useFrozen ? this.frozenCullEye : this.camera.eyePos;
    f32[108] = cullEye[0];
    f32[109] = cullEye[1];
    f32[110] = cullEye[2];
    f32[111] = this.settings.errorThresholdPx;

    // 112..115: aabbMinAndPageStride
    f32[112] = meta.header.aabbMin[0];
    f32[113] = meta.header.aabbMin[1];
    f32[114] = meta.header.aabbMin[2];
    u32[115] = pool.pageStrideWords;

    // 116..119: aabbExtentAndTotalClusters
    f32[116] = meta.header.aabbExtent[0];
    f32[117] = meta.header.aabbExtent[1];
    f32[118] = meta.header.aabbExtent[2];
    u32[119] = meta.header.totalClusters;

    // 120..123: params0
    let flags = 0;
    if (this.settings.enableFrustumCulling) flags |= 1;
    if (this.settings.enableBackfaceCulling) flags |= 2;
    if (referenceMode) flags |= 4;
    if (this.settings.enablePrefetchFrustum) flags |= 8;
    if (this.settings.enableOcclusionCulling && !referenceMode && !useFrozen) flags |= 16;
    if (usePrevHiZ && (flags & 16) !== 0) flags |= 32;
    if (!referenceMode && pool.hasBypassGroups()) flags |= 64;
    if (skipPhase2 && usePrevHiZ && (flags & 16) !== 0) flags |= 128;

    u32[120] = this.frameIndex;
    u32[121] = this.settings.visMode;
    u32[122] = flags;
    u32[123] = meta.header.totalClusters;

    // 124..127: params1
    f32[124] = performance.now() * 0.001 - this.startTimeSec;
    f32[125] = this.camera.near;
    f32[126] = width;
    f32[127] = height;

    // 128..131: hizInfo (w = groupBitsWordOffset inside pageTableBuffer!)
    u32[128] = hiz.hizW0;
    u32[129] = hiz.hizH0;
    u32[130] = Math.max(0, hiz.mipCount - 1);
    u32[131] = pool.groupBitsWordOffset;

    // 132..135: bucketOffsets, 136..139: bucketCaps
    u32[132] = this.bucketOffsets[0];
    u32[133] = this.bucketOffsets[1];
    u32[134] = this.bucketOffsets[2];
    u32[135] = this.bucketOffsets[3];
    u32[136] = this.bucketCaps[0];
    u32[137] = this.bucketCaps[1];
    u32[138] = this.bucketCaps[2];
    u32[139] = this.bucketCaps[3];

    // A stationary frame usually changes only the frame counter and time.
    // Compare bits so matrix, pool and reference-capture changes are included.
    const previous = this.uploadedUniforms;
    let first = 0;
    let end = u32.length;
    while (first < end && u32[first] === previous[first]) first++;
    if (first === end) {
      this.selectionUniformsMatch = true;
      return 0;
    }
    while (u32[end - 1] === previous[end - 1]) end--;
    // Only the frame counter and elapsed time may vary for an identical cut.
    this.selectionUniformsMatch =
      first >= 120 && end <= 125 &&
      u32[121] === previous[121] && u32[122] === previous[122] && u32[123] === previous[123];
    const offset = first * 4;
    const size = (end - first) * 4;
    this.device.queue.writeBuffer(this.uniformBuffer, offset, this.uniformArrayBuf, offset, size);
    previous.set(u32);
    return size;
  }

  private canReuseStudioCut(pool: GpuPagePool): boolean {
    return this.selectionUniformsMatch && this.steadyCutPool === pool && this.steadyCutRevision === pool.tableRevision;
  }

  private readonly sceneEncoderDesc: GPUCommandEncoderDescriptor = { label: 'vgm-scene-frame' };
  private readonly submitSingleCmd: [GPUCommandBuffer] = [null as unknown as GPUCommandBuffer];

  renderFrame(snapCamera = false): void {
    if (this.isSceneMode && this.sceneRenderer) {
      const now = performance.now();
      const dtSec = Math.max(0.0001, (now - this.lastFrameTimestamp) * 0.001);
      this.lastFrameTimestamp = now;
      const cpuStart = now;

      const width = Math.max(1, this.canvas.width);
      const height = Math.max(1, this.canvas.height);
      if (!snapCamera && !this.settings.freezeLodCamera) {
        this.sceneRenderer.stepFreeFly(this.camera, dtSec, this.freeFlyInputs);
      }

      const canvasView = this.context.getCurrentTexture().createView();
      const timeSec = now * 0.001 - this.startTimeSec;
      const useTimestamps = this.gpuTimingEnabled && this.hasTimestampQuery && this.querySet !== null;
      const querySlotIdx = useTimestamps ? this.acquireTimestampSlot() : -1;
      const recordTs = querySlotIdx >= 0;

      const encoder = this.device.createCommandEncoder(this.sceneEncoderDesc);
      const res = this.sceneRenderer.renderFrame(
        encoder,
        this.camera,
        width,
        height,
        dtSec,
        snapCamera,
        this.settings,
        this.postProcessor,
        canvasView,
        timeSec,
        this.querySet,
        recordTs
      );

      if (recordTs && res.tsMask !== 0) {
        encoder.resolveQuerySet(this.querySet!, 0, 14, this.queryResolveBuf!, 0);
        encoder.copyBufferToBuffer(
          this.queryResolveBuf!,
          0,
          this.queryReadSlots[querySlotIdx].buf,
          0,
          14 * 8
        );
      }

      this.submitSingleCmd[0] = encoder.finish();
      this.device.queue.submit(this.submitSingleCmd);
      this.submitSingleCmd[0] = null as unknown as GPUCommandBuffer;
      this.frameIndex = res.frameIndex;

      this.sceneRenderer.beginFeedbackReadbacks(res.pendingFeedbackSlot, res.frameIndex);
      if (recordTs && res.tsMask !== 0) {
        this.readTimestampSlotAsync(querySlotIdx, false, true, res.tsMask);
      }

      const cpuMs = performance.now() - cpuStart;
      this.lastCpuEncodeMs = cpuMs;
      this.smoothCpuMs = this.smoothCpuMs * 0.9 + cpuMs * 0.1;
      this.smoothFrameMs = this.smoothFrameMs * 0.9 + dtSec * 1000 * 0.1;
      this.smoothFps = 1000 / Math.max(this.smoothFrameMs, 0.01);
      return;
    }

    if (!this.meta || !this.pool || !this.streaming || !this.feedback) return;
    if (!this.computeBG0 || !this.renderBG) return;

    const now = performance.now();
    const dtSec = Math.max(0.0001, (now - this.lastFrameTimestamp) * 0.001);
    this.lastFrameTimestamp = now;
    const cpuStart = performance.now();

    const width = Math.max(1, this.canvas.width);
    const height = Math.max(1, this.canvas.height);
    const hiz = this.ensureDepthAndHiZ(width, height);
    if (!this.computeBG1) return;

    const moved = this.camera.update(dtSec, width / height, snapCamera);
    if (moved) {
      this.cameraMovingFrames = 20;
      this.pool.notifyCameraOrLodChanged(this.frameIndex, !this.prevHizValid);
    } else if (this.cameraMovingFrames > 0) {
      this.cameraMovingFrames--;
    }

    this.streaming.netSim = this.settings.netSim;

    this.frameIndex++;

    const uploadStats = this.streaming.flushReadyInstalls(this.frameIndex);

    const doTwoPhaseHiZ =
      this.settings.enableOcclusionCulling && !this.settings.freezeLodCamera;
    const usePrevHiZ = doTwoPhaseHiZ && this.prevHizValid;

    // Stationary-steady idempotent Hi-Z cache: once camera, viewport, settings, and page residency
    // have been 100% bit-for-bit identical across >= 2 full Two-Phase Hi-Z frames, prevHiz is
    // mathematically identical to current-frame depth (Phase 2 rescues 0 clusters) -> skip redundant
    // Phase-2 compute, Phase-2 load/store render pass, and duplicate Hi-Z pyramid rebuilds!
    const curResPages = this.pool.residentPageCount;
    const curBypassCount = this.pool.dag.activeBypassCount;
    const steadyChanged =
      moved ||
      !usePrevHiZ ||
      uploadStats.pagesInstalled > 0 ||
      uploadStats.pagesEvicted > 0 ||
      width !== this.lastSteadyW ||
      height !== this.lastSteadyH ||
      this.settings.errorThresholdPx !== this.lastSteadyThresh ||
      this.settings.visMode !== this.lastSteadyVisMode ||
      curResPages !== this.lastSteadyResPages ||
      curBypassCount !== this.lastSteadyBypassCount;
    if (steadyChanged) {
      this.stationarySteadyFrames = 0;
      this.lastSteadyW = width;
      this.lastSteadyH = height;
      this.lastSteadyThresh = this.settings.errorThresholdPx;
      this.lastSteadyVisMode = this.settings.visMode;
      this.lastSteadyResPages = curResPages;
      this.lastSteadyBypassCount = curBypassCount;
    } else {
      this.stationarySteadyFrames++;
    }
    const runPhase2 = doTwoPhaseHiZ && this.stationarySteadyFrames < 2;

    const uniformBytes = this.writeUniforms(width, height, false, this.pool, hiz, usePrevHiZ, doTwoPhaseHiZ && !runPhase2);
    this.lastCpuToGpuBytes = uniformBytes + uploadStats.bytesUploaded;
    this.steadyStateBytesWindow.push(this.lastCpuToGpuBytes);
    if (this.steadyStateBytesWindow.length > 12) this.steadyStateBytesWindow.shift();

    const activeStreaming =
      this.cameraMovingFrames > 0 || !this.streaming.isConverged() || uploadStats.pagesInstalled > 0;
    const feedbackInterval = activeStreaming ? 1 : 16;
    const stats = this.feedback.getLatest()?.stats;
    const steadyCut = usePrevHiZ && !runPhase2 && !activeStreaming &&
      stats?.fallbackClusters === 0 && stats.requestedPages === 0;
    // Reuse the indirect draws between feedback samples. On a readback frame,
    // run the cull to refresh the visible pages' LRU stamps for the streamer.
    const reuseCut = steadyCut && this.canReuseStudioCut(this.pool) &&
      !this.feedback.canEncode(this.frameIndex, feedbackInterval);
    this.steadyCutPool = steadyCut ? this.pool : null;
    this.steadyCutRevision = this.pool.tableRevision;

    const canvasView = this.context.getCurrentTexture().createView();
    const colorView = canvasView;
    const activeRenderPipe =
      this.settings.visMode === 0 ? this.renderPipelineShadedCanvas : this.renderPipelineDebugCanvas;
    const activeSkyPipe = this.skyPipelineCanvas;

    const encoder = this.device.createCommandEncoder({ label: 'vgm-frame' });

    const useTimestamps = this.gpuTimingEnabled && this.hasTimestampQuery && this.querySet !== null;
    const querySlotIdx = useTimestamps ? this.acquireTimestampSlot() : -1;
    const recordTs = querySlotIdx >= 0;
    const totalWg = Math.ceil(this.meta.header.totalClusters / 64);

    // Clear per-frame group requests BEFORE Phase 1 culling so stats.requestedPages is 100% exact every frame!
    if (!reuseCut && this.pageRequestBuffer) {
      encoder.clearBuffer(this.pageRequestBuffer);
    }

    // 1. Phase 1 Compute: Reset + Cull/Select + Prepare Phase 2 Indirect Dispatch
    const p1Compute = encoder.beginComputePass({
      label: 'vgm-p1-cull',
      ...(recordTs
        ? {
            timestampWrites: {
              querySet: this.querySet!,
              beginningOfPassWriteIndex: 0,
              endOfPassWriteIndex: 1,
            },
          }
        : {}),
    });
    if (!reuseCut) {
      p1Compute.setBindGroup(0, this.computeBG0);
      p1Compute.setBindGroup(1, this.computeBG1);
      p1Compute.setPipeline(this.resetPipeline);
      p1Compute.dispatchWorkgroups(1);
      p1Compute.setPipeline(this.cullPhase1Pipeline);
      p1Compute.dispatchWorkgroups(totalWg);
      if (runPhase2 && usePrevHiZ) {
        p1Compute.setPipeline(this.preparePhase2Pipeline);
        p1Compute.dispatchWorkgroups(1);
      }
    }
    p1Compute.end();

    // 2. Phase 1 Render: Draw visible clusters (4 variable-vertex buckets, 0 pipeline switches)
    const p1Render = encoder.beginRenderPass({
      label: 'vgm-p1-render',
      colorAttachments: [
        {
          view: colorView,
          clearValue: { r: 0.02, g: 0.025, b: 0.038, a: 0.0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: hiz.depthView,
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
      ...(recordTs
        ? {
            timestampWrites: {
              querySet: this.querySet!,
              beginningOfPassWriteIndex: 2,
              endOfPassWriteIndex: 3,
            },
          }
        : {}),
    });
    p1Render.setBindGroup(0, this.renderBG);
    p1Render.setPipeline(activeRenderPipe);
    for (let i = 0; i < this.activeBucketIndices.length; i++) {
      p1Render.drawIndirect(this.controlBuffer, this.activeBucketIndices[i] * 16);
    }
    if (!runPhase2) {
      p1Render.setPipeline(activeSkyPipe);
      p1Render.draw(3);
    }
    p1Render.end();

    if (runPhase2) {
      if (usePrevHiZ) {
        encoder.copyBufferToBuffer(this.controlBuffer, 128, this.phase2DispatchBuffer, 0, 12);
      }

      // 3. Build current-frame Hi-Z pyramid from Phase 1 depth + run Phase 2 indirect re-test
      const p2Compute = encoder.beginComputePass({
        label: 'vgm-hiz-and-p2-cull',
        ...(recordTs
          ? {
              timestampWrites: {
                querySet: this.querySet!,
                beginningOfPassWriteIndex: 4,
                endOfPassWriteIndex: 5,
              },
            }
          : {}),
      });
      this.encodeBuildHiZ(p2Compute, hiz);
      if (usePrevHiZ) {
        p2Compute.setBindGroup(0, this.computeBG0);
        p2Compute.setBindGroup(1, this.computeBG1);
        p2Compute.setPipeline(this.cullPhase2Pipeline);
        p2Compute.dispatchWorkgroupsIndirect(this.phase2DispatchBuffer, 0);
      } else if (doTwoPhaseHiZ) {
        p2Compute.setBindGroup(0, this.computeBG0);
        p2Compute.setBindGroup(1, this.computeBG1);
        p2Compute.setPipeline(this.cullWarmupRequestsPipeline);
        p2Compute.dispatchWorkgroups(totalWg);
      }
      p2Compute.end();

      // 4. Phase 2 Render (rescues any disoccluded clusters with ZERO holes) + Sky backdrop
      const p2Render = encoder.beginRenderPass({
        label: 'vgm-p2-render',
        colorAttachments: [
          {
            view: colorView,
            loadOp: 'load',
            storeOp: 'store',
          },
        ],
        depthStencilAttachment: {
          view: hiz.depthView,
          depthLoadOp: 'load',
          depthStoreOp: 'store',
        },
        ...(recordTs
          ? {
              timestampWrites: {
                querySet: this.querySet!,
                beginningOfPassWriteIndex: 6,
                endOfPassWriteIndex: 7,
              },
            }
          : {}),
      });
      p2Render.setBindGroup(0, this.renderBG);
      if (usePrevHiZ) {
        p2Render.setPipeline(activeRenderPipe);
        for (let i = 0; i < this.activeBucketIndices.length; i++) {
          p2Render.drawIndirect(this.controlBuffer, 64 + this.activeBucketIndices[i] * 16);
        }
      }
      p2Render.setPipeline(activeSkyPipe);
      p2Render.draw(3);
      p2Render.end();

      // 5. Refresh Hi-Z with complete depth (including any rescued Phase-2 disocclusions)
      if (usePrevHiZ) {
        const hizRefresh = encoder.beginComputePass({ label: 'vgm-hiz-refresh' });
        this.encodeBuildHiZ(hizRefresh, hiz);
        hizRefresh.end();
      }

      this.prevCullView.set(this.camera.viewMatrix);
      this.prevCullProj.set(this.camera.projMatrix);
      this.prevHizValid = true;
    } else if (!doTwoPhaseHiZ) {
      this.prevHizValid = false;
    }

    // 6. Throttled non-blocking GPU->CPU residency feedback copy
    //    Poll every frame during active streaming/motion for minimal convergence latency,
    //    then throttle to every 16 frames once converged & stationary!
    const fbSlot = this.feedback.encodeIfReady(
      encoder,
      this.controlBuffer,
      144,
      this.pageRequestBuffer!,
      this.pageLastUsedBuffer!,
      this.frameIndex,
      feedbackInterval
    );

    if (recordTs) {
      const qCount = runPhase2 ? 8 : 4;
      encoder.resolveQuerySet(this.querySet!, 0, qCount, this.queryResolveBuf!, 0);
      encoder.copyBufferToBuffer(
        this.queryResolveBuf!,
        0,
        this.queryReadSlots[querySlotIdx].buf,
        0,
        qCount * 8
      );
    }

    this.device.queue.submit([encoder.finish()]);

    if (fbSlot >= 0) {
      const submittedFrame = this.frameIndex;
      this.feedback.beginAsyncReadback(fbSlot, (snap) => {
        this.streaming?.onGpuFeedback(
          snap.groupRequests,
          snap.pageLastUsed,
          submittedFrame,
          snap.stats.requestedPages
        );
      });
    }
    if (recordTs) {
      this.readTimestampSlotAsync(querySlotIdx, runPhase2);
    }

    const cpuEnd = performance.now();
    const cpuMs = cpuEnd - cpuStart;
    this.lastCpuEncodeMs = cpuMs;
    this.smoothCpuMs = this.smoothCpuMs * 0.9 + cpuMs * 0.1;
    this.smoothFrameMs = this.smoothFrameMs * 0.9 + dtSec * 1000 * 0.1;
    this.smoothFps = 1000 / Math.max(this.smoothFrameMs, 0.01);
  }

  private acquireTimestampSlot(): number {
    for (let k = 0; k < this.queryReadSlots.length; k++) {
      const idx = (this.nextQuerySlot + k) % this.queryReadSlots.length;
      if (!this.queryReadSlots[idx].busy) {
        this.nextQuerySlot = (idx + 1) % this.queryReadSlots.length;
        return idx;
      }
    }
    return -1;
  }

  private static tsDeltaMs(ts: BigUint64Array, a: number, b: number): number {
    const t0 = ts[a];
    const t1 = ts[b];
    return t1 > t0 ? Number(t1 - t0) * 1e-6 : 0;
  }

  private static smoothTimingMs(prev: number | undefined, cur: number): number {
    return prev === undefined || prev === 0 ? cur : prev * 0.8 + cur * 0.2;
  }

  private readTimestampSlotAsync(
    slotIdx: number,
    twoPhase: boolean,
    hasGtaoSlot = false,
    sceneTsMask = 0
  ): void {
    const slot = this.queryReadSlots[slotIdx];
    slot.busy = true;
    slot.buf
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        const ts = new BigUint64Array(slot.buf.getMappedRange());
        const cullMs = sceneTsMask === 0 || (sceneTsMask & 1) !== 0 ? VirtualMeshRenderer.tsDeltaMs(ts, 0, 1) : 0;
        const p1RenderMs = sceneTsMask === 0 || (sceneTsMask & 2) !== 0 ? VirtualMeshRenderer.tsDeltaMs(ts, 2, 3) : 0;
        const hizMs =
          (twoPhase || hasGtaoSlot) && (sceneTsMask === 0 || (sceneTsMask & 4) !== 0)
            ? VirtualMeshRenderer.tsDeltaMs(ts, 4, 5)
            : 0;
        const p2RenderMs = twoPhase ? VirtualMeshRenderer.tsDeltaMs(ts, 6, 7) : 0;
        const shadowMs = (sceneTsMask & 8) !== 0 ? VirtualMeshRenderer.tsDeltaMs(ts, 6, 7) : 0;
        const prezMs = (sceneTsMask & 16) !== 0 ? VirtualMeshRenderer.tsDeltaMs(ts, 8, 9) : 0;
        const volMs = (sceneTsMask & 32) !== 0 ? VirtualMeshRenderer.tsDeltaMs(ts, 10, 11) : 0;
        const postMs = (sceneTsMask & 64) !== 0 ? VirtualMeshRenderer.tsDeltaMs(ts, 12, 13) : 0;
        slot.buf.unmap();
        slot.busy = false;

        const renderMs = p1RenderMs + p2RenderMs;
        if (cullMs < 500 && renderMs < 500 && hizMs < 500 && shadowMs < 500 && prezMs < 500 && volMs < 500 && postMs < 500) {
          const gt = this.gpuTiming;
          const raw = this.lastRawGpuTiming;
          gt.cullMs = VirtualMeshRenderer.smoothTimingMs(gt.cullMs, cullMs);
          gt.hizMs = VirtualMeshRenderer.smoothTimingMs(gt.hizMs, hizMs);
          gt.renderMs = VirtualMeshRenderer.smoothTimingMs(gt.renderMs, renderMs);
          raw.supported = true;
          raw.cullMs = cullMs;
          raw.hizMs = hizMs;
          raw.renderMs = renderMs;
          if (sceneTsMask !== 0) {
            const rawShadow = (sceneTsMask & 8) !== 0 ? shadowMs : 0;
            const rawVol = (sceneTsMask & 32) !== 0 ? volMs : 0;
            raw.shadowMs = rawShadow;
            raw.prezMs = prezMs;
            raw.volMs = rawVol;
            raw.postMs = postMs;
            raw.totalGpuMs = cullMs + rawShadow + prezMs + hizMs + renderMs + rawVol + postMs;
            gt.shadowMs = (sceneTsMask & 8) !== 0 ? VirtualMeshRenderer.smoothTimingMs(gt.shadowMs, shadowMs) : (gt.shadowMs ?? 0) * 0.8;
            gt.prezMs = VirtualMeshRenderer.smoothTimingMs(gt.prezMs, prezMs);
            gt.volMs = (sceneTsMask & 32) !== 0 ? VirtualMeshRenderer.smoothTimingMs(gt.volMs, volMs) : 0;
            gt.postMs = VirtualMeshRenderer.smoothTimingMs(gt.postMs, postMs);
            gt.totalGpuMs =
              gt.cullMs +
              (gt.shadowMs ?? 0) +
              (gt.prezMs ?? 0) +
              gt.hizMs +
              gt.renderMs +
              (gt.volMs ?? 0) +
              (gt.postMs ?? 0);
          } else {
            raw.shadowMs = 0;
            raw.prezMs = 0;
            raw.volMs = 0;
            raw.postMs = 0;
            raw.totalGpuMs = cullMs + hizMs + renderMs;
            gt.shadowMs = 0;
            gt.prezMs = 0;
            gt.volMs = 0;
            gt.postMs = 0;
            gt.totalGpuMs = gt.cullMs + gt.hizMs + gt.renderMs;
          }
        }
      })
      .catch(() => {
        slot.busy = false;
      });
  }

  async prepareGroundTruthReference(): Promise<void> {
    if (!this.meta) throw new Error('No asset loaded');
    if (this.referencePool) return;

    const lod0Pages = this.meta.lod0PageIds;
    const neededBytes = lod0Pages.length * this.meta.header.maxPageBytes + 64 * 1024;
    const refPool = new GpuPagePool(this.device, this.meta, neededBytes);

    if (!this.vgsIndex) throw new Error('VGS1 index not loaded for reference build');
    const decodePool = getSharedDecodePool();
    const nonRootLod0 = lod0Pages.filter((pid) => pid >= this.meta!.header.rootPageCount);
    const ranks = nonRootLod0.map((_, idx) => idx);
    const plans = planVgsRangesForAsset(
      this.meta,
      this.vgsIndex,
      null,
      nonRootLod0,
      ranks,
      64 * 1024,
      2 * 1024 * 1024
    );
    for (const pl of plans) {
      const res = await decodePool.fetchAndDecodeVgsRange(pl.spec);
      refPool.installPagesBatch(res.pages, 0, true);
    }

    this.referencePool = refPool;
    this.referenceComputeBG0 = this.device.createBindGroup({
      label: 'vgm-ref-compute-bg0',
      layout: this.computeBGL0,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.clusterMetaBuffer! } },
        { binding: 2, resource: { buffer: refPool.pageTableBuffer } },
        { binding: 3, resource: { buffer: this.visibleClustersBuffer! } },
        { binding: 4, resource: { buffer: this.controlBuffer } },
        { binding: 5, resource: { buffer: this.pageRequestBuffer! } },
        { binding: 6, resource: { buffer: this.pageLastUsedBuffer! } },
        { binding: 7, resource: { buffer: this.occludedCandidatesBuffer! } },
        { binding: 8, resource: { buffer: refPool.pagePoolBuffer } },
      ],
    });
    this.referenceRenderBG = this.device.createBindGroup({
      label: 'vgm-ref-render-bg',
      layout: this.renderBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.visibleClustersBuffer! } },
        { binding: 2, resource: { buffer: refPool.pagePoolBuffer } },
        { binding: 3, resource: { buffer: refPool.pageLoadFramesBuffer } },
      ],
    });
  }

  releaseGroundTruthReference(): void {
    this.referencePool?.destroy();
    this.referencePool = null;
    this.referenceComputeBG0 = null;
    this.referenceRenderBG = null;
  }

  async captureOffscreenFrame(
    width: number,
    height: number,
    referenceMode = false
  ): Promise<{
    rgba: Uint8Array;
    gpuStats: GpuFrameStats;
    cullMs: number;
    hizMs: number;
    renderMs: number;
  }> {
    if (!this.meta || !this.pool) throw new Error('No asset loaded');
    if (referenceMode && !this.referencePool) {
      await this.prepareGroundTruthReference();
    }

    const hiz = this.ensureDepthAndHiZ(width, height);
    if (!this.computeBG1) throw new Error('Compute BG1 unavailable');

    const activePool = referenceMode ? this.referencePool! : this.pool;
    const computeBG0 = referenceMode ? this.referenceComputeBG0! : this.computeBG0!;
    const renderBG = referenceMode ? this.referenceRenderBG! : this.renderBG!;
    const doTwoPhaseHiZ =
      !referenceMode && this.settings.enableOcclusionCulling && !this.settings.freezeLodCamera;
    const usePrevHiZ = doTwoPhaseHiZ && this.prevHizValid;

    this.camera.update(0, width / height, true);

    // Check if prevHiz is already exact for this exact stationary converged frame (matches live renderFrame!)
    let capCameraMatches = false;
    if (
      !referenceMode &&
      usePrevHiZ &&
      this.stationarySteadyFrames >= 2 &&
      width === this.lastSteadyW &&
      height === this.lastSteadyH &&
      this.settings.errorThresholdPx === this.lastSteadyThresh &&
      activePool.residentPageCount === this.lastSteadyResPages &&
      activePool.dag.activeBypassCount === this.lastSteadyBypassCount
    ) {
      capCameraMatches = true;
      const vm = this.camera.viewMatrix;
      const pm = this.camera.projMatrix;
      for (let i = 0; i < 16; i++) {
        if (Math.abs(vm[i] - this.prevCullView[i]) > 1e-6 || Math.abs(pm[i] - this.prevCullProj[i]) > 1e-6) {
          capCameraMatches = false;
          break;
        }
      }
    }
    const runPhase2 = doTwoPhaseHiZ && !capCameraMatches;

    this.writeUniforms(width, height, referenceMode, activePool, hiz, usePrevHiZ, doTwoPhaseHiZ && !runPhase2);
    const stableCut = referenceMode || capCameraMatches;
    const reuseCut = stableCut && this.canReuseStudioCut(activePool);
    // Captures share the live renderer's indirect and visible-cluster buffers.
    if (!reuseCut) this.steadyCutPool = null;

    const colorTex = this.device.createTexture({
      label: 'vgm-capture-color',
      size: { width, height },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });

    const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
    const readPixelsBuf = this.device.createBuffer({
      label: 'vgm-capture-readback',
      size: bytesPerRow * height,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const readStatsBuf = this.device.createBuffer({
      label: 'vgm-capture-stats',
      size: 32,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    let capQuerySet: GPUQuerySet | null = null;
    let capQueryResolve: GPUBuffer | null = null;
    let capQueryRead: GPUBuffer | null = null;
    const qCount = runPhase2 ? 8 : 4;
    if (this.hasTimestampQuery) {
      capQuerySet = this.device.createQuerySet({ type: 'timestamp', count: qCount });
      capQueryResolve = this.device.createBuffer({
        size: qCount * 8,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      capQueryRead = this.device.createBuffer({
        size: qCount * 8,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
    }

    const activeRenderPipeRgba8 =
      referenceMode || this.settings.visMode === 0
        ? this.renderPipelineShadedRgba8
        : this.renderPipelineDebugRgba8;

    const encoder = this.device.createCommandEncoder({ label: 'vgm-capture' });
    const totalWg = Math.ceil(this.meta.header.totalClusters / 64);

    // Phase 1 Compute
    const p1Compute = encoder.beginComputePass({
      ...(capQuerySet
        ? {
            timestampWrites: {
              querySet: capQuerySet,
              beginningOfPassWriteIndex: 0,
              endOfPassWriteIndex: 1,
            },
          }
        : {}),
    });
    if (!reuseCut) {
      p1Compute.setBindGroup(0, computeBG0);
      p1Compute.setBindGroup(1, this.computeBG1);
      p1Compute.setPipeline(this.resetPipeline);
      p1Compute.dispatchWorkgroups(1);
      p1Compute.setPipeline(this.cullPhase1Pipeline);
      p1Compute.dispatchWorkgroups(totalWg);
      if (runPhase2 && usePrevHiZ) {
        p1Compute.setPipeline(this.preparePhase2Pipeline);
        p1Compute.dispatchWorkgroups(1);
      }
    }
    p1Compute.end();

    // Phase 1 Render
    const p1Render = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: colorTex.createView(),
          clearValue: { r: 0.02, g: 0.025, b: 0.038, a: 0.0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: hiz.depthView,
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
      ...(capQuerySet
        ? {
            timestampWrites: {
              querySet: capQuerySet,
              beginningOfPassWriteIndex: 2,
              endOfPassWriteIndex: 3,
            },
          }
        : {}),
    });
    p1Render.setBindGroup(0, renderBG);
    p1Render.setPipeline(activeRenderPipeRgba8);
    for (let i = 0; i < this.activeBucketIndices.length; i++) {
      p1Render.drawIndirect(this.controlBuffer, this.activeBucketIndices[i] * 16);
    }
    if (!runPhase2) {
      p1Render.setPipeline(this.skyPipelineRgba8);
      p1Render.draw(3);
    }
    p1Render.end();

    if (runPhase2) {
      if (usePrevHiZ) {
        encoder.copyBufferToBuffer(this.controlBuffer, 128, this.phase2DispatchBuffer, 0, 12);
      }
      const p2Compute = encoder.beginComputePass({
        ...(capQuerySet
          ? {
              timestampWrites: {
                querySet: capQuerySet,
                beginningOfPassWriteIndex: 4,
                endOfPassWriteIndex: 5,
              },
            }
          : {}),
      });
      this.encodeBuildHiZ(p2Compute, hiz);
      if (usePrevHiZ) {
        p2Compute.setBindGroup(0, computeBG0);
        p2Compute.setBindGroup(1, this.computeBG1);
        p2Compute.setPipeline(this.cullPhase2Pipeline);
        p2Compute.dispatchWorkgroupsIndirect(this.phase2DispatchBuffer, 0);
      }
      p2Compute.end();

      const p2Render = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: colorTex.createView(),
            loadOp: 'load',
            storeOp: 'store',
          },
        ],
        depthStencilAttachment: {
          view: hiz.depthView,
          depthLoadOp: 'load',
          depthStoreOp: 'store',
        },
        ...(capQuerySet
          ? {
              timestampWrites: {
                querySet: capQuerySet,
                beginningOfPassWriteIndex: 6,
                endOfPassWriteIndex: 7,
              },
            }
          : {}),
      });
      p2Render.setBindGroup(0, renderBG);
      if (usePrevHiZ) {
        p2Render.setPipeline(activeRenderPipeRgba8);
        for (let i = 0; i < this.activeBucketIndices.length; i++) {
          p2Render.drawIndirect(this.controlBuffer, 64 + this.activeBucketIndices[i] * 16);
        }
      }
      p2Render.setPipeline(this.skyPipelineRgba8);
      p2Render.draw(3);
      p2Render.end();

      this.prevCullView.set(this.camera.viewMatrix);
      this.prevCullProj.set(this.camera.projMatrix);
      this.prevHizValid = true;
    }

    encoder.copyTextureToBuffer(
      { texture: colorTex },
      { buffer: readPixelsBuf, bytesPerRow },
      { width, height }
    );
    encoder.copyBufferToBuffer(this.controlBuffer, 144, readStatsBuf, 0, 32);
    if (capQuerySet && capQueryResolve && capQueryRead) {
      encoder.resolveQuerySet(capQuerySet, 0, qCount, capQueryResolve, 0);
      encoder.copyBufferToBuffer(capQueryResolve, 0, capQueryRead, 0, qCount * 8);
    }

    this.device.queue.submit([encoder.finish()]);
    if (stableCut) {
      this.steadyCutPool = activePool;
      this.steadyCutRevision = activePool.tableRevision;
    }

    await Promise.all([
      readPixelsBuf.mapAsync(GPUMapMode.READ),
      readStatsBuf.mapAsync(GPUMapMode.READ),
      ...(capQueryRead ? [capQueryRead.mapAsync(GPUMapMode.READ)] : []),
    ]);

    const padded = new Uint8Array(readPixelsBuf.getMappedRange());
    const rgba = new Uint8Array(width * height * 4);
    for (let y = 0; y < height; y++) {
      rgba.set(padded.subarray(y * bytesPerRow, y * bytesPerRow + width * 4), y * width * 4);
    }
    readPixelsBuf.unmap();

    const s = new Uint32Array(readStatsBuf.getMappedRange());
    const gpuStats: GpuFrameStats = {
      visibleClusters: s[0],
      visibleTriangles: s[1],
      frustumCulled: s[2],
      backfaceCulled: s[3],
      fallbackClusters: s[4],
      requestedPages: s[5],
      occludedCulled: s[6],
    };
    readStatsBuf.unmap();

    let cullMs = 0;
    let hizMs = 0;
    let renderMs = 0;
    if (capQueryRead) {
      const ts = new BigUint64Array(capQueryRead.getMappedRange());
      cullMs = ts[1] > ts[0] ? Number(ts[1] - ts[0]) * 1e-6 : 0;
      const p1R = ts[3] > ts[2] ? Number(ts[3] - ts[2]) * 1e-6 : 0;
      hizMs = runPhase2 && ts[5] > ts[4] ? Number(ts[5] - ts[4]) * 1e-6 : 0;
      const p2R = runPhase2 && ts[7] > ts[6] ? Number(ts[7] - ts[6]) * 1e-6 : 0;
      renderMs = p1R + p2R;
      capQueryRead.unmap();
    }

    colorTex.destroy();
    readPixelsBuf.destroy();
    readStatsBuf.destroy();
    capQuerySet?.destroy();
    capQueryResolve?.destroy();
    capQueryRead?.destroy();

    return { rgba, gpuStats, cullMs, hizMs, renderMs };
  }

  getTelemetry(): TelemetrySnapshot | null {
    if (this.isSceneMode && this.sceneRenderer) {
      return this.sceneRenderer.getTelemetrySnapshot(
        this.smoothFps,
        this.smoothFrameMs,
        this.smoothCpuMs,
        this.gpuTiming,
        this.validationErrors.length,
        this.adapterVendor,
        this.adapterArch
      );
    }
    if (!this.meta || !this.pool || !this.streaming) return null;
    const latestFb = this.feedback?.getLatest();
    const avgBytes =
      this.steadyStateBytesWindow.length > 0
        ? this.steadyStateBytesWindow.reduce((a, b) => a + b, 0) /
          this.steadyStateBytesWindow.length
        : this.lastCpuToGpuBytes;

    const basePool = this.pool.getStats();
    const baseStream = this.streaming.getStats();
    const baseGpu = latestFb?.stats ?? {
      visibleClusters: 0,
      visibleTriangles: 0,
      frustumCulled: 0,
      backfaceCulled: 0,
      fallbackClusters: 0,
      requestedPages: 0,
      occludedCulled: 0,
    };

    return {
      assetId: this.meta.assetId,
      sourceTriangles: this.meta.header.sourceTriangleCount,
      totalDagClusters: this.meta.header.totalClusters,
      totalPages: this.meta.header.totalPages,
      maxLodLevel: this.meta.header.maxLodLevel,
      frameIndex: this.frameIndex,
      fps: this.smoothFps,
      frameTimeMs: this.smoothFrameMs,
      cpuEncodeMs: this.smoothCpuMs,
      cpuToGpuBytesThisFrame: this.lastCpuToGpuBytes,
      steadyStateBytesPerFrame: avgBytes,
      drawCalls: this.settings.enableOcclusionCulling ? 2 : 1,
      computeDispatches: this.settings.enableOcclusionCulling ? 4 : 2,
      gpuStats: { ...baseGpu },
      gpuTiming: { ...this.gpuTiming },
      pool: { ...basePool },
      streaming: { ...baseStream },
      validationErrorCount: this.validationErrors.length,
      adapterVendor: this.adapterVendor,
      adapterArch: this.adapterArch,
    };
  }

  private unloadAsset(): void {
    this.steadyCutPool = null;
    this.sceneRenderer?.destroy();
    this.sceneRenderer = null;
    this.isSceneMode = false;
    this.releaseGroundTruthReference();
    this.streaming?.destroy();
    this.pool?.destroy();
    this.feedback?.destroy();
    this.clusterMetaBuffer?.destroy();
    this.visibleClustersBuffer?.destroy();
    this.occludedCandidatesBuffer?.destroy();
    this.pageRequestBuffer?.destroy();
    this.pageLastUsedBuffer?.destroy();

    this.streaming = null;
    this.pool = null;
    this.feedback = null;
    this.clusterMetaBuffer = null;
    this.visibleClustersBuffer = null;
    this.occludedCandidatesBuffer = null;
    this.pageRequestBuffer = null;
    this.pageLastUsedBuffer = null;
    this.computeBG0 = null;
    this.computeBG1 = null;
    this.renderBG = null;
    this.prevHizValid = false;
    this.meta = null;
  }

  destroy(): void {
    this.unloadAsset();
    this.destroyHizResources();
    this.uniformBuffer?.destroy();
    this.controlBuffer?.destroy();
    this.phase2DispatchBuffer?.destroy();
    this.querySet?.destroy();
    this.queryResolveBuf?.destroy();
    this.postProcessor?.destroy();
    for (const s of this.queryReadSlots) s.buf.destroy();
  }
}
