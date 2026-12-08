import postprocessWgsl from './shaders/postprocess.wgsl?raw';

const POST_PARAM_BYTES = 64; // 16 floats exact (includes vec4 volBeamColor)
const POST_PARAM_STRIDE = 256; // 256-byte aligned slice stride in coalesced uniform buffer!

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

  // Coalesced single-IPC uniform buffer covering all 4 post-process passes (1 writeBuffer/frame vs 4!)
  private readonly allU: GPUBuffer;
  private readonly allF32 = new Float32Array((POST_PARAM_STRIDE * 4) / 4);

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

    return hdrView;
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
    volBeamColor: readonly [number, number, number] = [1, 1, 1]
  ): void {
    const t = this.targets;
    if (!t) return;
    const recordTs = querySet !== null && tsBeginIdx >= 0 && tsEndIdx >= 0;
    const invHalfW = 1 / t.halfW;
    const invHalfH = 1 / t.halfH;
    const effVol = visMode === 0 ? volStrength : 0.0;
    const vr = volBeamColor[0] * effVol;
    const vg = volBeamColor[1] * effVol;
    const vb = volBeamColor[2] * effVol;

    const f = this.allF32;
    const stride = POST_PARAM_STRIDE >>> 2;
    const fill = (
      slot: number,
      ix: number,
      iy: number,
      thresh: number,
      inten: number,
      exp: number,
      vis: number,
      dx: number,
      dy: number,
      vStr: number
    ) => {
      const o = slot * stride;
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
      f[o + 12] = vStr > 0 ? vr : 0;
      f[o + 13] = vStr > 0 ? vg : 0;
      f[o + 14] = vStr > 0 ? vb : 0;
      f[o + 15] = 0;
    };

    fill(0, 1 / t.width, 1 / t.height, 1.05, bloomIntensity, exposure, 0, 0, 0, effVol);
    fill(1, invHalfW, invHalfH, 1.05, bloomIntensity, exposure, 0, 1.0, 0.0, 0);
    fill(2, 1 / t.qtrW, 1 / t.qtrH, 1.05, bloomIntensity, exposure, 0, 0.0, 1.0, 0);
    fill(3, 1 / t.width, 1 / t.height, 1.05, bloomIntensity, exposure, visMode > 0 ? 1.0 : 0.0, 0, 0, effVol);
    this.device.queue.writeBuffer(this.allU, 0, f);

    if (visMode === 0) {
      // Pass 1: HDR bright-pass extract -> quarter-res B directly (4x fewer pixels & zero half-res RT!)
      const p1 = encoder.beginRenderPass({
        label: 'vgm-bloom-extract-pass',
        colorAttachments: [{ view: t.bloomQtrBView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
        ...(recordTs
          ? { timestampWrites: { querySet: querySet!, beginningOfPassWriteIndex: tsBeginIdx } }
          : {}),
      });
      p1.setPipeline(this.extractPipe);
      p1.setBindGroup(0, t.extractBG);
      p1.draw(3);
      p1.end();

      // Pass 2: Horizontal wide Gaussian blur (quarter-res B -> quarter-res A)
      const p2 = encoder.beginRenderPass({
        label: 'vgm-bloom-blurh-pass',
        colorAttachments: [{ view: t.bloomQtrAView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      });
      p2.setPipeline(this.blurPipe);
      p2.setBindGroup(0, t.blurHBG);
      p2.draw(3);
      p2.end();

      // Pass 3: Vertical wide Gaussian blur (quarter-res A -> quarter-res B)
      const p3 = encoder.beginRenderPass({
        label: 'vgm-bloom-blurv-pass',
        colorAttachments: [{ view: t.bloomQtrBView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      });
      p3.setPipeline(this.blurPipe);
      p3.setBindGroup(0, t.blurVBG);
      p3.draw(3);
      p3.end();
    }

    // Pass 4: Folded Volumetric Upsample + Bloom Composite + Filmic ACES Tone Map -> Canvas!
    const p4 = encoder.beginRenderPass({
      label: 'vgm-tonemap-composite-pass',
      colorAttachments: [{ view: outputCanvasView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      ...(recordTs
        ? {
            timestampWrites:
              visMode === 0
                ? { querySet: querySet!, endOfPassWriteIndex: tsEndIdx }
                : {
                    querySet: querySet!,
                    beginningOfPassWriteIndex: tsBeginIdx,
                    endOfPassWriteIndex: tsEndIdx,
                  },
          }
        : {}),
    });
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
  }

  destroy(): void {
    this.destroyTargets();
    this.dummyVolTex.destroy();
    this.allU.destroy();
  }
}
