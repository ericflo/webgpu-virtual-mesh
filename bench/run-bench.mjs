import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { createStaticServer } from '../tools/static-server.mjs';
import {
  computeImageMetrics,
  mean,
  percentile,
  saveComparisonTriptychPng,
  saveRgbaPng,
  summarizePsnr,
} from './metrics.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, '..');
const RESULTS_DIR = path.join(__dirname, 'results');
fs.mkdirSync(RESULTS_DIR, { recursive: true });

function findChromiumExecutable() {
  const candidates = [
    process.env.CHROMIUM_PATH,
    '/home/ericflo/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',
    '/home/ericflo/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
    '/home/ericflo/.cache/ms-playwright/chromium-1234/chrome-linux64/chrome',
  ].filter(Boolean);
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  return undefined;
}

const BENCH_WIDTH = 1280;
const BENCH_HEIGHT = 720;
const DEFAULT_THRESH_PX = Number(process.env.BENCH_THRESH || '1.0');
const DEFAULT_BUDGET_MB = Number(process.env.BENCH_BUDGET_MB || '24');
const EXP_LABEL = process.env.EXP_LABEL || 'run';
const SAVE_IMAGES = process.env.SAVE_IMAGES !== '0';

const VIEWPOINTS = [
  {
    id: 'citadel_overview',
    asset: 'basalt_citadel',
    pose: { distance: 11.8, azimuth: 0.72, elevation: 0.26, target: [0, 1.45, 0] },
  },
  {
    id: 'citadel_spire_closeup',
    asset: 'basalt_citadel',
    pose: { distance: 4.5, azimuth: 0.58, elevation: 0.22, target: [0.0, 3.85, 0.0] },
  },
  {
    id: 'citadel_terrace_grazing',
    asset: 'basalt_citadel',
    pose: { distance: 6.2, azimuth: 2.15, elevation: 0.16, target: [-0.6, 1.4, 0.4] },
  },
  {
    id: 'citadel_micro_relief',
    asset: 'basalt_citadel',
    pose: { distance: 2.5, azimuth: -0.78, elevation: 0.24, target: [-2.2, 1.05, 2.1] },
  },
  {
    id: 'reliquary_overview',
    asset: 'obsidian_reliquary',
    pose: { distance: 10.6, azimuth: 0.65, elevation: 0.50, target: [0, 0.0, 0] },
  },
  {
    id: 'reliquary_archway_occlusion',
    asset: 'obsidian_reliquary',
    pose: { distance: 7.4, azimuth: 1.45, elevation: 0.12, target: [0.0, 0.0, 0.0] },
  },
];

function decodeBase64Rgba(b64) {
  return new Uint8Array(Buffer.from(b64, 'base64'));
}

async function run() {
  const server = createStaticServer(path.join(ROOT_DIR, 'dist-static'));
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;
  const baseUrl = `http://127.0.0.1:${port}`;
  console.log(`[bench] Static Range Server (VGS1) ready at ${baseUrl}`);

  const execPath = findChromiumExecutable();
  const browser = await chromium.launch({
    executablePath: execPath,
    headless: true,
    args: [
      '--headless=new',
      '--enable-unsafe-webgpu',
      '--enable-features=Vulkan',
      '--use-gl=angle',
      '--use-angle=gl',
      '--ignore-gpu-blocklist',
      '--no-sandbox',
    ],
    ignoreDefaultArgs: ['--use-gl=angle', '--use-angle=swiftshader', '--disable-gpu'],
  });

  const page = await browser.newPage({ viewport: { width: BENCH_WIDTH, height: BENCH_HEIGHT } });
  const consoleErrors = [];
  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
  });
  page.on('pageerror', (err) => consoleErrors.push(err.message));

  await page.goto(`${baseUrl}/?bench=1`, { waitUntil: 'networkidle' });
  await page.waitForFunction(() => Boolean(window.__vgmBench), { timeout: 15000 });

  const adapterInfo = await page.evaluate(() => {
    const r = window.__vgmBench.renderer;
    return {
      vendor: r.adapterVendor,
      arch: r.adapterArch,
      hasTimestampQuery: r.hasTimestampQuery,
    };
  });
  console.log(
    `[bench] GPU Adapter: ${adapterInfo.vendor.toUpperCase()} (${adapterInfo.arch}), timestamp-query=${adapterInfo.hasTimestampQuery}`
  );

  // Group viewpoints by asset so each asset's full-fidelity reference is prepared once per run
  const byAsset = new Map();
  for (const vp of VIEWPOINTS) {
    if (!byAsset.has(vp.asset)) byAsset.set(vp.asset, []);
    byAsset.get(vp.asset).push(vp);
  }

  const results = [];

  for (const [assetId, vps] of byAsset.entries()) {
    console.log(`\n[bench] === Asset: ${assetId} (thresh=${DEFAULT_THRESH_PX}px, budget=${DEFAULT_BUDGET_MB}MB) ===`);
    await page.evaluate(
      async ({ assetId, thresh, budget }) => {
        window.__vgmBench.setSettings({
          errorThresholdPx: thresh,
          memoryBudgetMB: budget,
          visMode: 0,
          enableFrustumCulling: true,
          enableBackfaceCulling: true,
          enablePrefetchFrustum: true,
          freezeLodCamera: false,
          netSim: { delayMs: 0, kbps: 0 },
        });
        await window.__vgmBench.loadAsset(assetId);
      },
      { assetId, thresh: DEFAULT_THRESH_PX, budget: DEFAULT_BUDGET_MB }
    );

    for (const vp of vps) {
      // Cold-start each viewpoint from root page to honestly measure localized streaming & VRAM!
      const vpRes = await page.evaluate(
        async ({ pose, w, h }) => {
          window.__vgmBench.resetPoolToRoot();
          window.__vgmBench.setCamera(pose);
          const conv = await window.__vgmBench.streamUntilConverged(260, 15000);
          const steady = await window.__vgmBench.measureSteadyState(40);
          const virtCap = await window.__vgmBench.captureFrame(w, h, false);
          const refCap = await window.__vgmBench.captureFrame(w, h, true);
          const afterRef = await window.__vgmBench.captureFrame(w, h, false);
          if (afterRef.rgbaBase64 !== virtCap.rgbaBase64) {
            throw new Error('Rendering the reference changed the settled virtual image.');
          }

          // Measure completed live frames as well as the single offscreen GPU sample.
          // A queue fence per batch includes submission and execution without a per-frame readback stall.
          const batchFrameMs = [];
          const framesPerBatch = 24;
          for (let batch = 0; batch < 7; batch++) {
            const start = performance.now();
            for (let i = 0; i < framesPerBatch; i++) window.__vgmBench.stepFrame();
            await window.__vgmBench.renderer.device.queue.onSubmittedWorkDone();
            if (batch > 0) batchFrameMs.push((performance.now() - start) / framesPerBatch);
          }
          return {
            conv,
            steady,
            virtCap,
            refCap,
            batchFrameMs,
            validationErrors: window.__vgmBench.getValidationErrors(),
          };
        },
        { pose: vp.pose, w: BENCH_WIDTH, h: BENCH_HEIGHT }
      );

      const virtRgba = decodeBase64Rgba(vpRes.virtCap.rgbaBase64);
      const refRgba = decodeBase64Rgba(vpRes.refCap.rgbaBase64);
      const imgMetrics = computeImageMetrics(virtRgba, refRgba, BENCH_WIDTH, BENCH_HEIGHT);

      if (SAVE_IMAGES) {
        saveComparisonTriptychPng(
          virtRgba,
          refRgba,
          BENCH_WIDTH,
          BENCH_HEIGHT,
          path.join(RESULTS_DIR, `diff_${vp.id}.png`)
        );
        saveRgbaPng(
          virtRgba,
          BENCH_WIDTH,
          BENCH_HEIGHT,
          path.join(RESULTS_DIR, `virt_${vp.id}.png`)
        );
      }

      const tel = vpRes.steady.telemetry;
      const srcTris = tel.sourceTriangles;
      const activeTris = vpRes.virtCap.gpuStats.visibleTriangles;
      const activePct = (activeTris / Math.max(1, srcTris)) * 100;
      const residentMB = tel.pool.residentGeometryBytes / (1024 * 1024);
      const fullUncompMB = (srcTris * 36) / (1024 * 1024); // standard float32 pos+norm+idx baseline
      const wireMB = tel.streaming.totalWireBytes / (1024 * 1024);

      const row = {
        id: vp.id,
        asset: assetId,
        sourceTriangles: srcTris,
        activeTriangles: activeTris,
        activeTriPct: Number(activePct.toFixed(2)),
        activeClusters: vpRes.virtCap.gpuStats.visibleClusters,
        frustumCulled: vpRes.virtCap.gpuStats.frustumCulled,
        backfaceCulled: vpRes.virtCap.gpuStats.backfaceCulled,
        occludedCulled: vpRes.virtCap.gpuStats.occludedCulled,
        fallbackClusters: vpRes.virtCap.gpuStats.fallbackClusters,
        residentPages: tel.pool.residentPages,
        totalPages: tel.pool.totalPages,
        residentMB: Number(residentMB.toFixed(2)),
        residentVsFullPct: Number(((residentMB / fullUncompMB) * 100).toFixed(2)),
        wireStreamedMB: Number(wireMB.toFixed(2)),
        converged: vpRes.conv.converged,
        convergeMs: Number(vpRes.conv.elapsedMs.toFixed(1)),
        convergeFrames: vpRes.conv.frames,
        gpuCullMs: Number(vpRes.virtCap.cullMs.toFixed(3)),
        gpuHizMs: Number((vpRes.virtCap.hizMs || 0).toFixed(3)),
        gpuRenderMs: Number(vpRes.virtCap.renderMs.toFixed(3)),
        gpuTotalMs: Number(
          (vpRes.virtCap.cullMs + (vpRes.virtCap.hizMs || 0) + vpRes.virtCap.renderMs).toFixed(3)
        ),
        refGpuTotalMs: Number((vpRes.refCap.cullMs + vpRes.refCap.renderMs).toFixed(3)),
        frameP50Ms: Number(percentile(vpRes.steady.frameTimes, 50).toFixed(2)),
        steadyBatchFrameMs: Number(percentile(vpRes.batchFrameMs, 50).toFixed(3)),
        frameP95Ms: Number(percentile(vpRes.steady.frameTimes, 95).toFixed(2)),
        frameP99Ms: Number(percentile(vpRes.steady.frameTimes, 99).toFixed(2)),
        cpuP50Ms: Number(percentile(vpRes.steady.cpuTimes, 50).toFixed(3)),
        steadyUploadBytesPerFrame: Math.round(mean(vpRes.steady.uploadBytes)),
        drawCalls: tel.drawCalls,
        validationErrors: vpRes.validationErrors.length,
        ...imgMetrics,
      };
      results.push(row);

      const psnrStr = row.bitIdentical
        ? 'exact (MSE=0)'
        : `${row.psnrFull.toFixed(2)} dB (mask ${row.psnrMasked === null ? 'exact' : row.psnrMasked.toFixed(2)})`;
      console.log(
        `  ${vp.id.padEnd(28)} | PSNR ${psnrStr} | SSIM ${row.ssim.toFixed(4)} | cracks=${row.interiorCrackPx} | ` +
          `tris ${row.activeTriPct.toFixed(1)}% (${(row.activeTriangles / 1e3).toFixed(0)}K, occ=${row.occludedCulled}) | VRAM ${row.residentMB.toFixed(1)}MB | ` +
          `GPU ${row.gpuTotalMs.toFixed(2)}ms (ref ${row.refGpuTotalMs.toFixed(2)}ms) | bus ${row.steadyUploadBytesPerFrame}B/f | conv ${row.convergeMs}ms`
      );
    }

    await page.evaluate(() => window.__vgmBench.releaseReference());
  }

  // Stress test: Ultra-tight 4 MB VRAM pool (only ~7% of .vgm!) + 4G latency teleportation + eviction proof!
  console.log('\n[bench] === Streaming, Eviction & Zero-Hole Mid-Flight Stress Test (4 MB Pool, 4G Sim) ===');
  const stressRes = await page.evaluate(async () => {
    window.__vgmBench.setSettings({
      errorThresholdPx: 1.0,
      memoryBudgetMB: 4,
      visMode: 0,
      netSim: { delayMs: 35, kbps: 25000 },
    });
    await window.__vgmBench.loadAsset('basalt_citadel');
    window.__vgmBench.resetPoolToRoot();

    const poses = [
      { distance: 11.8, azimuth: 0.72, elevation: 0.26, target: [0, 1.45, 0] },
      { distance: 4.5, azimuth: 0.58, elevation: 0.22, target: [0.0, 3.85, 0.0] },
      { distance: 6.2, azimuth: 2.15, elevation: 0.16, target: [-0.6, 1.4, 0.4] },
      { distance: 2.5, azimuth: -0.78, elevation: 0.24, target: [-2.2, 1.05, 2.1] },
    ];

    let maxResidentBytes = 0;
    let maxPoolAllocated = 0;
    let midFlightFallbackSeen = 0;
    let totalEvictions = 0;

    // Teleport across poses, stepping 40 frames per pose so pool fills to 8 MB and triggers LRU eviction!
    for (const pose of poses) {
      window.__vgmBench.setCamera(pose);
      for (let f = 0; f < 40; f++) {
        window.__vgmBench.stepFrame();
        await new Promise((r) => setTimeout(r, 10));
        const t = window.__vgmBench.getTelemetry();
        if (t) {
          maxResidentBytes = Math.max(maxResidentBytes, t.pool.residentGeometryBytes);
          maxPoolAllocated = Math.max(maxPoolAllocated, t.pool.poolAllocatedBytes);
          midFlightFallbackSeen = Math.max(midFlightFallbackSeen, t.gpuStats.fallbackClusters);
          totalEvictions = t.pool.totalEvictions;
        }
      }
    }

    // Capture a mid-stream frame vs ground-truth right after teleporting to an uncached exterior viewpoint!
    window.__vgmBench.setCamera({ distance: 5.4, azimuth: -2.4, elevation: 0.28, target: [1.1, 1.6, -0.9] });
    window.__vgmBench.stepFrame();
    const midVirt = await window.__vgmBench.captureFrame(640, 360, false);
    const midRef = await window.__vgmBench.captureFrame(640, 360, true);
    window.__vgmBench.releaseReference();

    const finalTel = window.__vgmBench.getTelemetry();
    return {
      maxResidentMB: Number((maxResidentBytes / (1024 * 1024)).toFixed(2)),
      poolBudgetMB: Number((maxPoolAllocated / (1024 * 1024)).toFixed(2)),
      totalEvictions,
      midFlightFallbackSeen,
      batchesAborted: finalTel?.streaming.batchesAborted ?? 0,
      validationErrors: window.__vgmBench.getValidationErrors().length,
      midVirtB64: midVirt.rgbaBase64,
      midRefB64: midRef.rgbaBase64,
      midFallbackClusters: midVirt.gpuStats.fallbackClusters,
    };
  });

  const midMetrics = computeImageMetrics(
    decodeBase64Rgba(stressRes.midVirtB64),
    decodeBase64Rgba(stressRes.midRefB64),
    640,
    360
  );
  const stressSummary = {
    maxResidentMB: stressRes.maxResidentMB,
    poolBudgetMB: stressRes.poolBudgetMB,
    budgetRespected: stressRes.maxResidentMB <= stressRes.poolBudgetMB,
    totalEvictions: stressRes.totalEvictions,
    midFlightFallbackClusters: stressRes.midFallbackClusters,
    midFlightInteriorCrackPx: midMetrics.interiorCrackPx,
    midFlightPsnr: midMetrics.psnrFull,
    batchesAborted: stressRes.batchesAborted,
    validationErrors: stressRes.validationErrors,
  };
  console.log(
    `  Peak VRAM: ${stressSummary.maxResidentMB}/${stressSummary.poolBudgetMB} MB (respected=${stressSummary.budgetRespected}) | ` +
      `Evictions=${stressSummary.totalEvictions} | Mid-stream fallbacks=${stressSummary.midFlightFallbackClusters} | ` +
      `Mid-stream interior cracks=${stressSummary.midFlightInteriorCrackPx} px | GPU errs=${stressSummary.validationErrors}`
  );

  // Aggregate summary (no 99 dB sentinel: report finite-view mean, exact bit-identical count, AND pooled-MSE PSNR)
  const fullPsnrStats = summarizePsnr(results, 'psnrFull', 'mseFull');
  const maskPsnrStats = summarizePsnr(results, 'psnrMasked', 'mseMasked');
  const summary = {
    label: EXP_LABEL,
    timestamp: new Date().toISOString(),
    adapter: adapterInfo,
    config: {
      resolution: `${BENCH_WIDTH}x${BENCH_HEIGHT}`,
      errorThresholdPx: DEFAULT_THRESH_PX,
      memoryBudgetMB: DEFAULT_BUDGET_MB,
    },
    aggregates: {
      bitIdenticalViews: fullPsnrStats.bitIdenticalCount,
      totalViews: fullPsnrStats.totalCount,
      avgFinitePsnrFull: fullPsnrStats.finiteMean,
      avgFinitePsnrMasked: maskPsnrStats.finiteMean,
      pooledPsnrFull: fullPsnrStats.pooledPsnr,
      pooledPsnrMasked: maskPsnrStats.pooledPsnr,
      avgSsim: Number(mean(results.map((r) => r.ssim)).toFixed(5)),
      totalInteriorCracks: results.reduce((s, r) => s + r.interiorCrackPx, 0),
      avgActiveTriPct: Number(mean(results.map((r) => r.activeTriPct)).toFixed(2)),
      avgResidentMB: Number(mean(results.map((r) => r.residentMB)).toFixed(2)),
      avgWireStreamedMB: Number(mean(results.map((r) => r.wireStreamedMB)).toFixed(2)),
      avgGpuTotalMs: Number(mean(results.map((r) => r.gpuTotalMs)).toFixed(3)),
      avgSteadyBatchFrameMs: Number(mean(results.map((r) => r.steadyBatchFrameMs)).toFixed(3)),
      avgRefGpuTotalMs: Number(mean(results.map((r) => r.refGpuTotalMs)).toFixed(3)),
      gpuSpeedupVsRef: Number(
        (mean(results.map((r) => r.refGpuTotalMs)) / Math.max(0.001, mean(results.map((r) => r.gpuTotalMs)))).toFixed(2)
      ),
      avgCpuP50Ms: Number(mean(results.map((r) => r.cpuP50Ms)).toFixed(3)),
      avgSteadyUploadBytes: Math.round(mean(results.map((r) => r.steadyUploadBytesPerFrame))),
      avgConvergeMs: Number(mean(results.map((r) => r.convergeMs)).toFixed(1)),
      totalValidationErrors:
        results.reduce((s, r) => s + r.validationErrors, 0) + stressSummary.validationErrors,
      consoleErrorCount: consoleErrors.length,
    },
    stressTest: stressSummary,
    viewpoints: results,
    consoleErrors,
  };

  fs.writeFileSync(path.join(RESULTS_DIR, 'latest.json'), JSON.stringify(summary, null, 2));
  const historyPath = path.join(RESULTS_DIR, 'history.json');
  let history = [];
  if (fs.existsSync(historyPath)) {
    try {
      history = JSON.parse(fs.readFileSync(historyPath, 'utf8'));
    } catch {
      history = [];
    }
  }
  history.push({
    label: summary.label,
    timestamp: summary.timestamp,
    config: summary.config,
    aggregates: summary.aggregates,
    stressTest: summary.stressTest,
  });
  fs.writeFileSync(historyPath, JSON.stringify(history, null, 2));

  console.log('\n[bench] === AGGREGATE SUMMARY ===');
  console.log(JSON.stringify(summary.aggregates, null, 2));

  await browser.close();
  server.close();

  if (summary.aggregates.totalValidationErrors > 0 || consoleErrors.length > 0) {
    console.error('[bench] WARNING: Errors detected!', consoleErrors);
    process.exitCode = 1;
  }
}

run().catch((err) => {
  console.error('[bench] FATAL:', err);
  process.exit(1);
});
