import postprocessWgsl from './shaders/postprocess.wgsl?raw';

const POST_PARAM_BYTES = 64; // 16 floats exact (includes volColorStrength RGB for narrow r16float volTex!)
const POST_PARAM_STRIDE = 256; // 256-byte aligned slice stride in coalesced uniform buffer!
const CLEAR_BLACK: GPUColorDict = { r: 0, g: 0, b: 0, a: 1 };

interface PostTargets {
  width: number;
  height: number;
  halfW: number;
  halfH: number;
  qtrW: number;
  qtrH: number;
  hdrTex: GPUTexture;
  hdrView: GPUTextureView;
  bloomQtrATex: GPUTexture;
  bloomQtrAView: GPUTextureView;
  bloomQtrBTex: GPUTexture;
  bloomQtrBView: GPUTextureView;
  boundVolView: GPUTextureView;
  extractBG: GPUBindGroup;
  blurHBG: GPUBindGroup;
  blurVBG: GPUBindGroup;
  compositeBG: GPUBindGroup;
}

/**
 * Picks the narrowest hardware-renderable HDR color target format supported by the device:
 * - `rg11b10ufloat` (4 B/px, 2x less VRAM, 2x smaller mobile TBDR tile footprint & 2x less DRAM bandwidth)
 *   whenever `rg11b10ufloat-renderable` is enabled on the device (Apple Silicon, Mali, Adreno, RTX/Vulkan).
 * - Falls back cleanly to `rgba16float` (8 B/px) on WebGPU devices without the optional feature.
 */
export function selectHdrRenderFormat(device: GPUDevice): GPUTextureFormat {
  return device.features.has('rg11b10ufloat-renderable') ? 'rg11b10ufloat' : 'rgba16float';
}

/**
 * Lightweight 4-pass HDR Bloom + Folded Volumetric Upsample + Filmic ACES Post-Process Renderer (~0.07 ms GPU).
 */
export class HdrPostProcessor {
  readonly hdrFormat: GPUTextureFormat;
  private readonly device: GPUDevice;
  private readonly bgl: GPUBindGroupLayout;
  private readonly sampler: GPUSampler;
  private readonly dummyVolTex: GPUTexture;
  private readonly dummyVolView: GPUTextureView;
  private readonly extractPipe: GPURenderPipeline;
  private readonly blurPipe: GPURenderPipeline;
  private readonly compositePipe: GPURenderPipeline;

  // Coalesced single-IPC uniform buffer covering all 4 post-process passes (dirty-checked: 0 IPC on static frames!)
  private readonly allU: GPUBuffer;
  private readonly allF32 = new Float32Array((POST_PARAM_STRIDE * 4) / 4);
  private uniformsValid = false;
  private lastW = 0;
  private lastH = 0;
  private lastVisFlag = -1;
  private lastExposure = Number.NaN;
  private lastBloomIntensity = Number.NaN;
  private lastVolStrength = Number.NaN;
  private lastVolBeamR = Number.NaN;
  private lastVolBeamG = Number.NaN;
  private lastVolBeamB = Number.NaN;

  // Reusable zero-GC render-pass descriptors & attachments
  private readonly extColorAtt: GPURenderPassColorAttachment = {
    view: null as unknown as GPUTextureView,
    loadOp: 'clear',
    storeOp: 'store',
    clearValue: CLEAR_BLACK,
  };
  private readonly bhColorAtt: GPURenderPassColorAttachment = {
    view: null as unknown as GPUTextureView,
    loadOp: 'clear',
    storeOp: 'store',
    clearValue: CLEAR_BLACK,
  };
  private readonly bvColorAtt: GPURenderPassColorAttachment = {
    view: null as unknown as GPUTextureView,
    loadOp: 'clear',
    storeOp: 'store',
    clearValue: CLEAR_BLACK,
  };
  private readonly compColorAtt: GPURenderPassColorAttachment = {
    view: null as unknown as GPUTextureView,
    loadOp: 'clear',
    storeOp: 'store',
    clearValue: CLEAR_BLACK,
  };
  private readonly extTs: GPURenderPassTimestampWrites = {
    querySet: null as unknown as GPUQuerySet,
    beginningOfPassWriteIndex: 0,
  };
  private readonly compEndTs: GPURenderPassTimestampWrites = {
    querySet: null as unknown as GPUQuerySet,
    endOfPassWriteIndex: 0,
  };
  private readonly compBothTs: GPURenderPassTimestampWrites = {
    querySet: null as unknown as GPUQuerySet,
    beginningOfPassWriteIndex: 0,
    endOfPassWriteIndex: 0,
  };
  private readonly extPassDesc: GPURenderPassDescriptor;
  private readonly bhPassDesc: GPURenderPassDescriptor;
  private readonly bvPassDesc: GPURenderPassDescriptor;
  private readonly compPassDesc: GPURenderPassDescriptor;

  private targets: PostTargets | null = null;

  constructor(device: GPUDevice, canvasFormat: GPUTextureFormat) {
    this.device = device;
    this.hdrFormat = selectHdrRenderFormat(device);
    const module = device.createShaderModule({
      label: 'vgm-postprocess-shader',
      code: postprocessWgsl,
    });

    this.sampler = device.createSampler({
      label: 'vgm-post-lin-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.dummyVolTex = device.createTexture({
      label: 'vgm-post-dummy-vol',
      size: { width: 1, height: 1 },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: this.dummyVolTex },
      new Uint8Array([0, 0, 0, 255]),
      { bytesPerRow: 4 },
      { width: 1, height: 1 }
    );
    this.dummyVolView = this.dummyVolTex.createView();

    this.bgl = device.createBindGroupLayout({
      label: 'vgm-post-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.bgl] });

    this.extractPipe = device.createRenderPipeline({
      label: 'vgm-bloom-extract',
      layout,
      vertex: { module, entryPoint: 'vs_full' },
      fragment: { module, entryPoint: 'fs_bloom_extract', targets: [{ format: this.hdrFormat }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    this.blurPipe = device.createRenderPipeline({
      label: 'vgm-bloom-blur',
      layout,
      vertex: { module, entryPoint: 'vs_full' },
      fragment: { module, entryPoint: 'fs_bloom_blur', targets: [{ format: this.hdrFormat }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    this.compositePipe = device.createRenderPipeline({
      label: 'vgm-tonemap-composite',
      layout,
      vertex: { module, entryPoint: 'vs_full' },
      fragment: { module, entryPoint: 'fs_tonemap_composite', targets: [{ format: canvasFormat }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    this.allU = device.createBuffer({
      label: 'vgm-post-all-u',
      size: POST_PARAM_STRIDE * 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.extPassDesc = {
      label: 'vgm-bloom-extract-pass',
      colorAttachments: [this.extColorAtt],
    };
    this.bhPassDesc = {
      label: 'vgm-bloom-blurh-pass',
      colorAttachments: [this.bhColorAtt],
    };
    this.bvPassDesc = {
      label: 'vgm-bloom-blurv-pass',
      colorAttachments: [this.bvColorAtt],
    };
    this.compPassDesc = {
      label: 'vgm-tonemap-composite-pass',
      colorAttachments: [this.compColorAtt],
    };
  }

  private buildVolBindGroups(t: PostTargets, volView: GPUTextureView): void {
    const mkBG = (label: string, slot: number, texA: GPUTextureView, texB: GPUTextureView, vol: GPUTextureView) =>
      this.device.createBindGroup({
        label,
        layout: this.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.allU, offset: slot * POST_PARAM_STRIDE, size: POST_PARAM_BYTES } },
          { binding: 1, resource: texA },
          { binding: 2, resource: texB },
          { binding: 3, resource: this.sampler },
          { binding: 4, resource: vol },
        ],
      });
    t.boundVolView = volView;
    t.extractBG = mkBG('vgm-post-ext-bg', 0, t.hdrView, t.hdrView, volView);
    t.compositeBG = mkBG('vgm-post-comp-bg', 3, t.hdrView, t.bloomQtrBView, volView);
  }

  ensureHdrTarget(width: number, height: number, volView?: GPUTextureView | null): GPUTextureView {
    const activeVol = volView ?? this.dummyVolView;
    if (this.targets && this.targets.width === width && this.targets.height === height) {
      if (this.targets.boundVolView !== activeVol) {
        this.buildVolBindGroups(this.targets, activeVol);
      }
      return this.targets.hdrView;
    }
    this.destroyTargets();

    const halfW = Math.max(1, Math.ceil(width / 2));
    const halfH = Math.max(1, Math.ceil(height / 2));
    const qtrW = Math.max(1, Math.ceil(width / 4));
    const qtrH = Math.max(1, Math.ceil(height / 4));

    const mkTex = (label: string, w: number, h: number) =>
      this.device.createTexture({
        label,
        size: { width: w, height: h },
        format: this.hdrFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });

    const hdrTex = mkTex('vgm-hdr-color', width, height);
    const bloomQtrATex = mkTex('vgm-bloom-qtr-a', qtrW, qtrH);
    const bloomQtrBTex = mkTex('vgm-bloom-qtr-b', qtrW, qtrH);

    const hdrView = hdrTex.createView();
    const bloomQtrAView = bloomQtrATex.createView();
    const bloomQtrBView = bloomQtrBTex.createView();

    const mkBG = (label: string, slot: number, texA: GPUTextureView, texB: GPUTextureView, vol: GPUTextureView) =>
      this.device.createBindGroup({
        label,
        layout: this.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.allU, offset: slot * POST_PARAM_STRIDE, size: POST_PARAM_BYTES } },
          { binding: 1, resource: texA },
          { binding: 2, resource: texB },
          { binding: 3, resource: this.sampler },
          { binding: 4, resource: vol },
        ],
      });

    this.targets = {
      width,
      height,
      halfW,
      halfH,
      qtrW,
      qtrH,
      hdrTex,
      hdrView,
      bloomQtrATex,
      bloomQtrAView,
      bloomQtrBTex,
      bloomQtrBView,
      boundVolView: activeVol,
      extractBG: mkBG('vgm-post-ext-bg', 0, hdrView, hdrView, activeVol),
      blurHBG: mkBG('vgm-post-bh-bg', 1, bloomQtrBView, bloomQtrBView, this.dummyVolView),
      blurVBG: mkBG('vgm-post-bv-bg', 2, bloomQtrAView, bloomQtrAView, this.dummyVolView),
      compositeBG: mkBG('vgm-post-comp-bg', 3, hdrView, bloomQtrBView, activeVol),
    };

    this.extColorAtt.view = bloomQtrBView;
    this.bhColorAtt.view = bloomQtrAView;
    this.bvColorAtt.view = bloomQtrBView;
    this.uniformsValid = false;

    return hdrView;
  }

  private writeUniformSlot(
    slot: number,
    ix: number,
    iy: number,
    thresh: number,
    inten: number,
    exp: number,
    vis: number,
    dx: number,
    dy: number,
    invHalfW: number,
    invHalfH: number,
    vStr: number,
    vR = 1,
    vG = 1,
    vB = 1
  ): void {
    const f = this.allF32;
    const o = slot * (POST_PARAM_STRIDE >>> 2);
    f[o + 0] = ix;
    f[o + 1] = iy;
    f[o + 2] = thresh;
    f[o + 3] = inten;
    f[o + 4] = exp;
    f[o + 5] = vis;
    f[o + 6] = dx;
    f[o + 7] = dy;
    f[o + 8] = invHalfW;
    f[o + 9] = invHalfH;
    f[o + 10] = vStr;
    f[o + 11] = 0;
    f[o + 12] = vR * vStr;
    f[o + 13] = vG * vStr;
    f[o + 14] = vB * vStr;
    f[o + 15] = 0;
  }

  encodePostProcess(
    encoder: GPUCommandEncoder,
    outputCanvasView: GPUTextureView,
    visMode: number,
    exposure = 1.08,
    bloomIntensity = 0.24,
    querySet: GPUQuerySet | null = null,
    tsBeginIdx = -1,
    tsEndIdx = -1,
    volStrength = 0.0,
    volBeamColor?: readonly [number, number, number]
  ): void {
    const t = this.targets;
    if (!t) return;
    const recordTs = querySet !== null && tsBeginIdx >= 0 && tsEndIdx >= 0;
    const visFlag = visMode > 0 ? 1 : 0;
    const effVol = visFlag === 0 ? volStrength : 0.0;
    const vR = volBeamColor ? volBeamColor[0] : 1.0;
    const vG = volBeamColor ? volBeamColor[1] : 1.0;
    const vB = volBeamColor ? volBeamColor[2] : 1.0;

    if (
      !this.uniformsValid ||
      this.lastW !== t.width ||
      this.lastH !== t.height ||
      this.lastVisFlag !== visFlag ||
      this.lastExposure !== exposure ||
      this.lastBloomIntensity !== bloomIntensity ||
      this.lastVolStrength !== effVol ||
      this.lastVolBeamR !== vR ||
      this.lastVolBeamG !== vG ||
      this.lastVolBeamB !== vB
    ) {
      const invW = 1 / t.width;
      const invH = 1 / t.height;
      const invHalfW = 1 / t.halfW;
      const invHalfH = 1 / t.halfH;
      const invQtrW = 1 / t.qtrW;
      const invQtrH = 1 / t.qtrH;
      this.writeUniformSlot(0, invW, invH, 1.05, bloomIntensity, exposure, 0, 0, 0, invHalfW, invHalfH, effVol, vR, vG, vB);
      this.writeUniformSlot(1, invHalfW, invHalfH, 1.05, bloomIntensity, exposure, 0, 1.0, 0.0, invHalfW, invHalfH, 0);
      this.writeUniformSlot(2, invQtrW, invQtrH, 1.05, bloomIntensity, exposure, 0, 0.0, 1.0, invHalfW, invHalfH, 0);
      this.writeUniformSlot(3, invW, invH, 1.05, bloomIntensity, exposure, visFlag, 0, 0, invHalfW, invHalfH, effVol, vR, vG, vB);
      this.device.queue.writeBuffer(this.allU, 0, this.allF32);
      this.uniformsValid = true;
      this.lastW = t.width;
      this.lastH = t.height;
      this.lastVisFlag = visFlag;
      this.lastExposure = exposure;
      this.lastBloomIntensity = bloomIntensity;
      this.lastVolStrength = effVol;
      this.lastVolBeamR = vR;
      this.lastVolBeamG = vG;
      this.lastVolBeamB = vB;
    }

    if (visFlag === 0) {
      // Pass 1: HDR bright-pass extract -> quarter-res B directly (4x fewer pixels & zero half-res RT!)
      if (recordTs) {
        this.extTs.querySet = querySet!;
        this.extTs.beginningOfPassWriteIndex = tsBeginIdx;
        this.extPassDesc.timestampWrites = this.extTs;
      } else {
        this.extPassDesc.timestampWrites = undefined;
      }
      const p1 = encoder.beginRenderPass(this.extPassDesc);
      p1.setPipeline(this.extractPipe);
      p1.setBindGroup(0, t.extractBG);
      p1.draw(3);
      p1.end();

      // Pass 2: Horizontal wide Gaussian blur (quarter-res B -> quarter-res A)
      const p2 = encoder.beginRenderPass(this.bhPassDesc);
      p2.setPipeline(this.blurPipe);
      p2.setBindGroup(0, t.blurHBG);
      p2.draw(3);
      p2.end();

      // Pass 3: Vertical wide Gaussian blur (quarter-res A -> quarter-res B)
      const p3 = encoder.beginRenderPass(this.bvPassDesc);
      p3.setPipeline(this.blurPipe);
      p3.setBindGroup(0, t.blurVBG);
      p3.draw(3);
      p3.end();
    }

    // Pass 4: Folded Volumetric Upsample + Bloom Composite + Filmic ACES Tone Map -> Canvas!
    this.compColorAtt.view = outputCanvasView;
    if (recordTs) {
      if (visFlag === 0) {
        this.compEndTs.querySet = querySet!;
        this.compEndTs.endOfPassWriteIndex = tsEndIdx;
        this.compPassDesc.timestampWrites = this.compEndTs;
      } else {
        this.compBothTs.querySet = querySet!;
        this.compBothTs.beginningOfPassWriteIndex = tsBeginIdx;
        this.compBothTs.endOfPassWriteIndex = tsEndIdx;
        this.compPassDesc.timestampWrites = this.compBothTs;
      }
    } else {
      this.compPassDesc.timestampWrites = undefined;
    }
    const p4 = encoder.beginRenderPass(this.compPassDesc);
    p4.setPipeline(this.compositePipe);
    p4.setBindGroup(0, t.compositeBG);
    p4.draw(3);
    p4.end();
  }

  private destroyTargets(): void {
    if (!this.targets) return;
    this.targets.hdrTex.destroy();
    this.targets.bloomQtrATex.destroy();
    this.targets.bloomQtrBTex.destroy();
    this.targets = null;
    this.uniformsValid = false;
  }

  destroy(): void {
    this.destroyTargets();
    this.dummyVolTex.destroy();
    this.allU.destroy();
  }
}
