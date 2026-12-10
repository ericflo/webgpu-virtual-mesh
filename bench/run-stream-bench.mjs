import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { PNG } from 'pngjs';
import { createStaticServer } from '../tools/static-server.mjs';
import { mean, mseToPsnr, percentile, summarizePsnr } from './metrics.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, '..');
const RESULTS_DIR = path.join(__dirname, 'results');
fs.mkdirSync(RESULTS_DIR, { recursive: true });

const EXP_LABEL = process.env.EXP_LABEL || 'stream-run';
const VIEW_W = 1280;
const VIEW_H = 720;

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

function comparePngBuffers(bufA, bufB) {
  const pngA = PNG.sync.read(bufA);
  const pngB = PNG.sync.read(bufB);
  const n = Math.min(pngA.width * pngA.height, pngB.width * pngB.height);
  let mseSum = 0;
  let absSum = 0;
  let changedPx = 0;
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const dr = pngA.data[o] - pngB.data[o];
    const dg = pngA.data[o + 1] - pngB.data[o + 1];
    const db = pngA.data[o + 2] - pngB.data[o + 2];
    mseSum += dr * dr + dg * dg + db * db;
    const ab = Math.abs(dr) + Math.abs(dg) + Math.abs(db);
    absSum += ab;
    if (ab > 18) changedPx++; // > 6/255 mean channel delta
  }
  const mse = mseSum / Math.max(1, n * 3);
  const psnr = mseToPsnr(mse);
  const mae = absSum / Math.max(1, n * 3);
  const changedPct = (changedPx / Math.max(1, n)) * 100;
  return {
    psnr,
    mse: Number(mse.toFixed(6)),
    bitIdentical: mse <= 1e-9,
    mae: Number(mae.toFixed(3)),
    changedPct: Number(changedPct.toFixed(2)),
  };
}

// 6 fixed Canyon viewpoints spanning the entire 260m world (including revisit!)
const CANYON_STOPS = [
  { id: 'sanctum_entry', eye: [1.4, 3.6, 14.0], target: [0.0, 5.0, -5.0], fov: 47 },
  { id: 'statue_macro', eye: [2.5, 7.6, 1.7], target: [-0.15, 7.0, -4.5], fov: 38 },
  { id: 'canyon_gate', eye: [-0.5, 4.7, -15.6], target: [0.0, 10.5, -88.0], fov: 52 },
  { id: 'deep_sanctuary', eye: [8.0, 18.0, -118.0], target: [0.0, 18.0, -168.0], fov: 46 },
  { id: 'valley_aerial', eye: [13.5, 22.0, -32.0], target: [-1.0, 12.0, -156.0], fov: 48 },
  { id: 'revisit_sanctum', eye: [1.4, 3.6, 14.0], target: [0.0, 5.0, -5.0], fov: 47 },
];

// Deterministic high-speed canyon flight spline (2 full rapid sweeps across Sanctum -> Statue -> Gate -> Sanctuary -> Valley -> Revisit!)
function evalFlightPose(u01) {
  const pts = [
    { u: 0.0, eye: [1.4, 3.6, 14.0], target: [0.0, 5.0, -5.0], fov: 47 },
    { u: 0.09, eye: [2.4, 7.2, 2.2], target: [-0.1, 6.8, -4.5], fov: 40 },
    { u: 0.17, eye: [-2.8, 6.2, -1.5], target: [0.0, 5.8, -4.5], fov: 42 },
    { u: 0.26, eye: [-0.5, 4.8, -15.5], target: [0.0, 9.8, -82.0], fov: 52 },
    { u: 0.37, eye: [14.0, 16.0, -68.0], target: [0.0, 14.0, -155.0], fov: 50 },
    { u: 0.48, eye: [-10.0, 20.0, -126.0], target: [0.0, 19.0, -168.0], fov: 44 },
    { u: 0.58, eye: [13.5, 22.0, -32.0], target: [-1.0, 12.0, -156.0], fov: 48 },
    { u: 0.68, eye: [1.4, 3.6, 14.0], target: [0.0, 5.0, -5.0], fov: 47 },
    { u: 0.78, eye: [2.5, 7.6, 1.7], target: [-0.15, 7.0, -4.5], fov: 38 },
    { u: 0.89, eye: [-0.5, 4.7, -15.6], target: [0.0, 10.5, -88.0], fov: 52 },
    { u: 1.0, eye: [8.0, 18.0, -118.0], target: [0.0, 18.0, -168.0], fov: 46 },
  ];
  const u = Math.max(0, Math.min(1, u01));
  let seg = 0;
  for (let i = 0; i < pts.length - 1; i++) {
    if (u >= pts[i].u && u <= pts[i + 1].u) {
      seg = i;
      break;
    }
  }
  const a = pts[seg];
  const b = pts[seg + 1];
  const t = (u - a.u) / Math.max(1e-5, b.u - a.u);
  const s = t * t * (3 - 2 * t);
  const lerp = (x, y) => x + (y - x) * s;
  return {
    eye: [lerp(a.eye[0], b.eye[0]), lerp(a.eye[1], b.eye[1]), lerp(a.eye[2], b.eye[2])],
    target: [lerp(a.target[0], b.target[0]), lerp(a.target[1], b.target[1]), lerp(a.target[2], b.target[2])],
    fov: lerp(a.fov, b.fov),
  };
}

async function getCanyonDetailedStats(page, baseline = null) {
  const raw = await page.evaluate(() => {
    const r = window.__vgmBench.renderer;
    const t = window.__vgmBench.getTelemetry();
    let totalInstalls = 0;
    let totalStreamed = 0;
    let totalEvictions = 0;
    let totalWireBytes = 0;
    let totalNetworkBytes = 0;
    let totalAssetFileBytes = 0;
    let totalRawVgmBytes = 0;
    const perAsset = [];
    if (r.isSceneMode && r.sceneRenderer) {
      const worldId = r.sceneRenderer.scene?.id ?? 'sanctum_canyon';
      const cat = window.__vgmBench.catalog.find((c) => c.id === worldId);
      // Hosted static geometry pack size (VGS1 + WMT1 meta.gz) — apples-to-apples with totalWireBytes!
      totalAssetFileBytes = cat?.fileSizeBytes ?? 30 * 1024 * 1024;
      totalRawVgmBytes = cat?.rawVgmBytes ?? totalAssetFileBytes;
      for (const g of r.sceneRenderer.groups) {
        const ps = g.pool.getStats();
        const ss = g.streaming.getStats();
        totalInstalls += ps.totalInstalls;
        totalStreamed += ss.pagesStreamed;
        totalEvictions += ps.totalEvictions;
        totalWireBytes += ss.totalWireBytes;
        totalNetworkBytes += ss.totalNetworkBytes;
        perAsset.push({
          id: g.spec.id,
          res: ps.residentPages,
          slots: ps.maxSlots,
          total: ps.totalPages,
          inst: ps.totalInstalls,
          streamed: ss.pagesStreamed,
          evict: ps.totalEvictions,
          wireMB: Number((ss.totalWireBytes / 1048576).toFixed(2)),
        });
      }
    } else if (r.pool && r.streaming && r.meta) {
      const cat = window.__vgmBench.catalog.find((c) => c.id === r.meta.assetId);
      totalAssetFileBytes = cat?.fileSizeBytes ?? 16 * 1024 * 1024;
      totalRawVgmBytes = cat?.rawVgmBytes ?? totalAssetFileBytes;
      const ps = r.pool.getStats();
      const ss = r.streaming.getStats();
      totalInstalls = ps.totalInstalls;
      totalStreamed = ss.pagesStreamed;
      totalEvictions = ps.totalEvictions;
      totalWireBytes = ss.totalWireBytes;
      totalNetworkBytes = ss.totalNetworkBytes;
    }
    return {
      rawInstalls: totalInstalls,
      rawEvictions: totalEvictions,
      rawStreamed: totalStreamed,
      wireMB: Number((totalWireBytes / 1048576).toFixed(2)),
      netMB: Number((totalNetworkBytes / 1048576).toFixed(2)),
      assetMB: Number((totalAssetFileBytes / 1048576).toFixed(2)),
      rawVgmMB: Number((totalRawVgmBytes / 1048576).toFixed(2)),
      wireVsAssetPct: Number(((totalWireBytes / Math.max(1, totalAssetFileBytes)) * 100).toFixed(1)),
      vramMB: Number(((t?.pool?.residentGeometryBytes ?? 0) / 1048576).toFixed(2)),
      budgetMB: Number(((t?.pool?.poolAllocatedBytes ?? 0) / 1048576).toFixed(2)),
      fallbackClusters: t?.gpuStats?.fallbackClusters ?? 0,
      visibleTriangles: t?.gpuStats?.visibleTriangles ?? 0,
      gpuTotalMs: Number((t?.gpuTiming?.totalGpuMs ?? 0).toFixed(2)),
      cpuEncodeMs: Number((t?.cpuEncodeMs ?? 0).toFixed(3)),
      validationErrors: window.__vgmBench.getValidationErrors().length,
      perAsset,
    };
  });
  const baseInst = baseline ? baseline.rawInstalls : 0;
  const baseEvict = baseline ? baseline.rawEvictions : 0;
  const pagesInstalled = Math.max(0, raw.rawInstalls - baseInst);
  const evictions = Math.max(0, raw.rawEvictions - baseEvict);
  const pagesStreamed = raw.rawStreamed;
  const droppedPages = Math.max(0, pagesStreamed - pagesInstalled);
  const wasteRatio = Number((pagesStreamed / Math.max(1, pagesInstalled)).toFixed(2));
  return {
    ...raw,
    pagesStreamed,
    pagesInstalled,
    droppedPages,
    wasteRatio,
    evictions,
  };
}

async function run() {
  const server = createStaticServer(path.join(ROOT_DIR, 'dist-static'));
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const port = server.address().port;
  const baseUrl = `http://127.0.0.1:${port}`;
  console.log(`[stream-bench] Static Range Server (VGS1) ready at ${baseUrl}`);

  const browser = await chromium.launch({
    executablePath: findChromiumExecutable(),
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

  const page = await browser.newPage({ viewport: { width: VIEW_W, height: VIEW_H } });
  const consoleErrors = [];
  page.on('console', (m) => {
    if (m.type() === 'error') consoleErrors.push(m.text());
  });
  page.on('pageerror', (e) => consoleErrors.push(e.message));

  await page.goto(`${baseUrl}/?bench=1`, { waitUntil: 'networkidle' });
  await page.waitForFunction(() => Boolean(window.__vgmBench), { timeout: 30000 });

  // Hide HUD overlays during visual pop-in PSNR measurements so HUD telemetry text doesn't distort pixel diffs!
  await page.addStyleTag({
    content: '#hud-top-left, #hud-bottom-left, #canyon-hud, #racing-hud, #control-panel, #freeze-banner { opacity: 0 !important; pointer-events: none !important; }',
  });

  // =========================================================================
  // SCENARIO 1: Canyon Multi-Stop Teleport Convergence + Pop-In Stability
  // =========================================================================
  console.log('\n[stream-bench] === Scenario 1: Canyon 6-Stop Teleport Convergence & Pop-In (56 MB, Unthrottled) ===');
  await page.evaluate(async () => {
    window.__vgmBench.setSettings({
      errorThresholdPx: 1.0,
      memoryBudgetMB: 56,
      visMode: 0,
      enableFrustumCulling: true,
      enableBackfaceCulling: true,
      enableOcclusionCulling: true,
      freezeLodCamera: false,
      netSim: { delayMs: 0, kbps: 0 },
    });
    await window.__vgmBench.loadAsset('sanctum_canyon');
    window.__vgmBench.renderer.sceneRenderer.resetPoolsToRoot();
  });

  // Helper: step frames inside the page and record the exact `performance.now()` when fresh
  // post-jump GPU feedback first confirms convergence (zero artificial `frames > 8` or CDP floor!).
  // Optionally pauses at snapshot checkpoints (e.g. [120, 300] ms) to capture Playwright screenshots
  // without charging screenshot PNG encoding time against `convergeMs`.
  async function runStopWithInPageTiming(page, { maxWaitMs = 4500, maxFrames = 600, checkpointsMs = [], isSingleAsset = false }) {
    await page.evaluate(() => {
      const r = window.__vgmBench.renderer;
      const startFrame = r.isSceneMode && r.sceneRenderer
        ? (r.sceneRenderer.getTelemetrySnapshot ? (window.__vgmBench.getTelemetry()?.frameIndex ?? 0) : 0)
        : (window.__vgmBench.getTelemetry()?.frameIndex ?? 0);
      window.__vgmConvState = {
        startFrame,
        t0: performance.now(),
        pausedMs: 0,
        frames: 0,
        steadyStreak: 0,
        firstConvergedAtMs: null,
        converged: false,
      };
    });

    const shots = new Map();
    const sortedCps = [...checkpointsMs].sort((a, b) => a - b);

    for (let cpIdx = 0; cpIdx <= sortedCps.length; cpIdx++) {
      const targetElapsedMs = cpIdx < sortedCps.length ? sortedCps[cpIdx] : maxWaitMs;
      const res = await page.evaluate(
        async ({ targetMs, maxMs, maxF, singleAsset }) => {
          const st = window.__vgmConvState;
          const r = window.__vgmBench.renderer;
          const nowElapsed = () => performance.now() - st.t0 - st.pausedMs;

          const checkConverged = () => {
            if (singleAsset) {
              const t = window.__vgmBench.getTelemetry();
              const fb = r.feedback?.getLatest();
              if (!t || !fb || fb.frameIndex < st.startFrame + 2) return false;
              const atCap = t.pool.residentPages >= t.pool.maxSlots - 2;
              return t.streaming.isConverged && (atCap || (fb.stats.fallbackClusters === 0 && fb.stats.requestedPages === 0));
            }
            const c = r.sceneRenderer;
            if (!c) return false;
            for (const g of c.groups) {
              const fb = g.feedback.getLatest();
              if (!fb || fb.frameIndex < st.startFrame + 2) return false;
            }
            return c.isAllConverged();
          };

          while (nowElapsed() < targetMs && nowElapsed() < maxMs && st.frames < maxF) {
            window.__vgmBench.stepFrame();
            st.frames++;
            // Realistic ~120 Hz frame cadence (~8ms yield) while letting async WebGPU mapAsync, fetch & Workers run
            await new Promise((resolve) => setTimeout(resolve, 8));
            const convNow = checkConverged();
            if (convNow) {
              if (st.firstConvergedAtMs === null) {
                st.firstConvergedAtMs = nowElapsed();
              }
              st.steadyStreak++;
              if (st.steadyStreak >= 3) {
                st.converged = true;
                break;
              }
            } else {
              st.firstConvergedAtMs = null;
              st.steadyStreak = 0;
            }
          }
          return {
            converged: st.converged,
            elapsedMs: nowElapsed(),
            firstConvergedAtMs: st.firstConvergedAtMs,
            frames: st.frames,
          };
        },
        { targetMs: targetElapsedMs, maxMs: maxWaitMs, maxF: maxFrames, singleAsset: isSingleAsset }
      );

      if (res.converged) break;

      if (cpIdx < sortedCps.length) {
        const cp = sortedCps[cpIdx];
        const tPause = await page.evaluate(() => performance.now());
        shots.set(cp, await page.screenshot({ type: 'png' }));
        await page.evaluate((tp) => {
          window.__vgmConvState.pausedMs += performance.now() - tp;
        }, tPause);
      }
    }

    const finalState = await page.evaluate(() => {
      const st = window.__vgmConvState;
      const elapsed = performance.now() - st.t0 - st.pausedMs;
      return {
        converged: st.converged,
        convergeMs: st.converged && st.firstConvergedAtMs !== null ? st.firstConvergedAtMs : elapsed,
        frames: st.frames,
      };
    });
    return { ...finalState, shots };
  }

  const s1Base = await getCanyonDetailedStats(page);
  const stopResults = [];
  for (const stop of CANYON_STOPS) {
    await page.evaluate(({ eye, target, fov }) => {
      window.__vgmBench.setCanyonLookAt(eye, target, fov);
    }, stop);

    const runRes = await runStopWithInPageTiming(page, {
      maxWaitMs: 4500,
      maxFrames: 600,
      checkpointsMs: [120, 300],
      isSingleAsset: false,
    });

    // Ensure shots taken if converged very quickly (<120ms or <300ms!)
    const shotConv = await page.screenshot({ type: 'png' });
    const shot120 = runRes.shots.get(120) ?? shotConv;
    const shot300 = runRes.shots.get(300) ?? shotConv;

    // Step 20 stationary frames and check temporal stability (flicker / ping-pong!)
    const wireBeforeStay = (await getCanyonDetailedStats(page, s1Base)).wireMB;
    for (let k = 0; k < 20; k++) {
      await page.evaluate(() => window.__vgmBench.stepFrame());
      await new Promise((r) => setTimeout(r, 4));
    }
    const shotStay = await page.screenshot({ type: 'png' });
    const statsAfter = await getCanyonDetailedStats(page, s1Base);
    const stayWireDeltaMB = Number((statsAfter.wireMB - wireBeforeStay).toFixed(3));

    const m120 = comparePngBuffers(shot120, shotConv);
    const m300 = comparePngBuffers(shot300, shotConv);
    const mFlicker = comparePngBuffers(shotConv, shotStay);

    const row = {
      id: stop.id,
      converged: runRes.converged,
      convergeMs: Number(runRes.convergeMs.toFixed(1)),
      frames: runRes.frames,
      psnr120ms: m120.psnr,
      mse120ms: m120.mse,
      exact120ms: m120.bitIdentical,
      psnr300ms: m300.psnr,
      mse300ms: m300.mse,
      exact300ms: m300.bitIdentical,
      changed300Pct: m300.changedPct,
      flickerMae: mFlicker.mae,
      stayWireDeltaMB,
      wireMB: statsAfter.wireMB,
      vramMB: statsAfter.vramMB,
      droppedPages: statsAfter.droppedPages,
      evictions: statsAfter.evictions,
      fallbackClusters: statsAfter.fallbackClusters,
    };
    stopResults.push(row);
    const p120s = row.exact120ms ? 'exact' : `${row.psnr120ms.toFixed(1)}dB`;
    const p300s = row.exact300ms ? 'exact' : `${row.psnr300ms.toFixed(1)}dB`;
    console.log(
      `  ${row.id.padEnd(16)} | conv=${String(row.convergeMs).padStart(4)}ms (${row.converged ? 'OK' : 'TMO'}) | ` +
        `PSNR@120ms=${p120s} @300ms=${p300s} | ` +
        `flicker=${row.flickerMae.toFixed(3)} stayWire=+${row.stayWireDeltaMB}MB | ` +
        `wire=${row.wireMB}MB vram=${row.vramMB}MB evict=${row.evictions} drop=${row.droppedPages} fb=${row.fallbackClusters}`
    );
  }
  const s1Stats = await getCanyonDetailedStats(page, s1Base);

  // =========================================================================
  // SCENARIO 2: Canyon High-Speed Continuous Flight (Fast 4G: 35ms, 25 Mbps)
  // =========================================================================
  console.log('\n[stream-bench] === Scenario 2: Canyon Fast Continuous Flight (56 MB, Fast 4G 35ms/25Mbps) ===');
  await page.evaluate(() => {
    window.__vgmBench.setSettings({
      errorThresholdPx: 1.0,
      memoryBudgetMB: 56,
      netSim: { delayMs: 35, kbps: 25000 },
    });
    window.__vgmBench.renderer.sceneRenderer.resetPoolsToRoot();
  });
  const s2Base = await getCanyonDetailedStats(page);

  const flightFallbacks = [];
  const flightGpuMs = [];
  const flightCpuMs = [];
  const flightEncodeMs = [];
  const flightFrames = 260;
  for (let i = 0; i < flightFrames; i++) {
    const pose = evalFlightPose(i / (flightFrames - 1));
    const encodeMs = await page.evaluate(({ eye, target, fov }) => {
      window.__vgmBench.setCanyonLookAt(eye, target, fov);
      const start = performance.now();
      window.__vgmBench.stepFrame();
      return performance.now() - start;
    }, pose);
    flightEncodeMs.push(encodeMs);
    await new Promise((r) => setTimeout(r, 25)); // ~40 Hz wall-clock flight (~6.5s high-speed 2-lap sweep!)
    const t = await page.evaluate(() => window.__vgmBench.getTelemetry());
    if (t) {
      flightFallbacks.push(t.gpuStats.fallbackClusters);
      flightGpuMs.push(t.gpuTiming.totalGpuMs);
      flightCpuMs.push(t.cpuEncodeMs);
    }
  }
  const s2Stats = await getCanyonDetailedStats(page, s2Base);
  console.log(
    `  Wire=${s2Stats.wireMB}/${s2Stats.assetMB}MB (${s2Stats.wireVsAssetPct}%) | ` +
      `Streamed=${s2Stats.pagesStreamed} Inst=${s2Stats.pagesInstalled} Drop=${s2Stats.droppedPages} Waste=${s2Stats.wasteRatio}x | ` +
      `Evict=${s2Stats.evictions} | AvgFB=${mean(flightFallbacks).toFixed(0)} P95FB=${percentile(flightFallbacks, 95).toFixed(0)} | ` +
      `VRAM=${s2Stats.vramMB}/${s2Stats.budgetMB}MB | GPU=${mean(flightGpuMs).toFixed(2)}ms`
  );

  // =========================================================================
  // SCENARIO 3: Canyon Tight-Budget Rapid Revisit Thrash Test (32 MB, 4G Sim)
  // =========================================================================
  console.log('\n[stream-bench] === Scenario 3: Canyon Tight-Budget Thrash Test (32 MB, Fast 4G 35ms/25Mbps) ===');
  await page.evaluate(() => {
    window.__vgmBench.setSettings({
      errorThresholdPx: 1.0,
      memoryBudgetMB: 32,
      netSim: { delayMs: 35, kbps: 25000 },
    });
    window.__vgmBench.renderer.sceneRenderer.resetPoolsToRoot();
  });
  const s3Base = await getCanyonDetailedStats(page);

  const thrashSeq = [
    CANYON_STOPS[0],
    CANYON_STOPS[1],
    CANYON_STOPS[2],
    CANYON_STOPS[3],
    CANYON_STOPS[0],
    CANYON_STOPS[1],
    CANYON_STOPS[2],
    CANYON_STOPS[3],
  ];
  const s3Fallbacks = [];
  for (const stop of thrashSeq) {
    await page.evaluate(({ eye, target, fov }) => {
      window.__vgmBench.setCanyonLookAt(eye, target, fov);
    }, stop);
    for (let f = 0; f < 30; f++) {
      await page.evaluate(() => window.__vgmBench.stepFrame());
      await new Promise((r) => setTimeout(r, 18));
    }
    const t = await page.evaluate(() => window.__vgmBench.getTelemetry());
    if (t) s3Fallbacks.push(t.gpuStats.fallbackClusters);
  }
  const s3Stats = await getCanyonDetailedStats(page, s3Base);
  console.log(
    `  Wire=${s3Stats.wireMB}/${s3Stats.assetMB}MB (${s3Stats.wireVsAssetPct}%) | ` +
      `Streamed=${s3Stats.pagesStreamed} Inst=${s3Stats.pagesInstalled} Drop=${s3Stats.droppedPages} Waste=${s3Stats.wasteRatio}x | ` +
      `Evict=${s3Stats.evictions} | AvgEndFB=${mean(s3Fallbacks).toFixed(0)} | VRAM=${s3Stats.vramMB}/${s3Stats.budgetMB}MB`
  );

  // =========================================================================
  // SCENARIO 4: Single-Asset Basalt Citadel Fast 4G Multi-Jump + Revisit (16 MB)
  // =========================================================================
  console.log('\n[stream-bench] === Scenario 4: Basalt Citadel 4G Multi-Jump + Revisit (16 MB, Fast 4G) ===');
  await page.evaluate(async () => {
    window.__vgmBench.setSettings({
      errorThresholdPx: 1.0,
      memoryBudgetMB: 16,
      visMode: 0,
      netSim: { delayMs: 35, kbps: 25000 },
    });
    await window.__vgmBench.loadAsset('basalt_citadel');
    window.__vgmBench.resetPoolToRoot();
  });
  const s4Base = await getCanyonDetailedStats(page);

  const citadelPoses = [
    { id: 'overview', distance: 11.8, azimuth: 0.72, elevation: 0.26, target: [0, 1.45, 0] },
    { id: 'spire', distance: 4.5, azimuth: 0.58, elevation: 0.22, target: [0.0, 3.85, 0.0] },
    { id: 'grazing', distance: 6.2, azimuth: 2.15, elevation: 0.16, target: [-0.6, 1.4, 0.4] },
    { id: 'micro', distance: 2.5, azimuth: -0.78, elevation: 0.24, target: [-2.2, 1.05, 2.1] },
    { id: 'revisit_spire', distance: 4.5, azimuth: 0.58, elevation: 0.22, target: [0.0, 3.85, 0.0] },
  ];
  const s4ConvMs = [];
  const s4Psnr250 = [];
  for (const p of citadelPoses) {
    await page.evaluate((pose) => {
      window.__vgmBench.setCamera(pose);
    }, p);
    const runRes = await runStopWithInPageTiming(page, {
      maxWaitMs: 3500,
      maxFrames: 600,
      checkpointsMs: [250],
      isSingleAsset: true,
    });
    const shotEnd = await page.screenshot({ type: 'png' });
    const shot250 = runRes.shots.get(250) ?? shotEnd;
    s4ConvMs.push(runRes.convergeMs);
    s4Psnr250.push(comparePngBuffers(shot250, shotEnd));
  }
  const s4Stats = await getCanyonDetailedStats(page, s4Base);
  const s4P250Stats = summarizePsnr(s4Psnr250, 'psnr', 'mse');
  const s4P250Str = s4P250Stats.pooledPsnr === null
    ? `exact (${s4P250Stats.bitIdenticalCount}/${s4P250Stats.totalCount})`
    : `${s4P250Stats.pooledPsnr.toFixed(1)}dB pooled (${s4P250Stats.bitIdenticalCount}/${s4P250Stats.totalCount} exact)`;
  console.log(
    `  Wire=${s4Stats.wireMB}/${s4Stats.assetMB}MB hosted static (${s4Stats.wireVsAssetPct}%) | ` +
      `AvgConv=${mean(s4ConvMs).toFixed(0)}ms | PSNR@250ms=${s4P250Str} | ` +
      `Drop=${s4Stats.droppedPages} Waste=${s4Stats.wasteRatio}x Evict=${s4Stats.evictions}`
  );

  // =========================================================================
  // SCENARIO 5: Rimefrost Fjord Sanctuary 4-Stop Fast-4G Teleport + Revisit (56 MB)
  // =========================================================================
  console.log('\n[stream-bench] === Scenario 5: Rimefrost Fjord 4-Stop Fast-4G Teleport + Revisit (56 MB) ===');
  await page.evaluate(async () => {
    window.__vgmBench.setSettings({ memoryBudgetMB: 56, netSim: { delayMs: 35, kbps: 25000 } });
    await window.__vgmBench.loadAsset('rimefrost_fjord');
  });
  const s5Base = await getCanyonDetailedStats(page);
  const s5Stops = ['fjord_sanctum', 'neptune_macro', 'titan_channel', 'eagle_crag', 'fjord_sanctum'];
  const s5ConvMs = [];
  const s5Fallbacks = [];
  for (const bm of s5Stops) {
    await page.evaluate((b) => window.__vgmBench.setCanyonBookmark(b), bm);
    const runRes = await runStopWithInPageTiming(page, {
      maxWaitMs: 5500,
      maxFrames: 900,
      checkpointsMs: [],
      isSingleAsset: false,
    });
    const tel = await page.evaluate(() => window.__vgmBench.getTelemetry());
    s5ConvMs.push(runRes.convergeMs);
    s5Fallbacks.push(tel?.gpuStats?.fallbackClusters ?? 0);
  }
  const s5Stats = await getCanyonDetailedStats(page, s5Base);
  console.log(
    `  Wire=${s5Stats.wireMB}/${s5Stats.assetMB}MB (${s5Stats.wireVsAssetPct}%) | ` +
      `AvgConv=${mean(s5ConvMs).toFixed(0)}ms | AvgEndFB=${mean(s5Fallbacks).toFixed(0)} | ` +
      `Drop=${s5Stats.droppedPages} Waste=${s5Stats.wasteRatio}x Evict=${s5Stats.evictions} | VRAM=${s5Stats.vramMB}/${s5Stats.budgetMB}MB`
  );

  // =========================================================================
  // SCENARIO 6: Emerald Canopy Cloister 4-Stop Tight-36MB Fast-4G Revisit
  // =========================================================================
  console.log('\n[stream-bench] === Scenario 6: Emerald Cloister 4-Stop Tight-36MB Fast-4G Revisit ===');
  await page.evaluate(async () => {
    window.__vgmBench.setSettings({ memoryBudgetMB: 36, netSim: { delayMs: 35, kbps: 25000 } });
    await window.__vgmBench.loadAsset('emerald_cloister');
  });
  const s6Base = await getCanyonDetailedStats(page);
  const s6Stops = ['cloister_pool', 'ta_prohm_macro', 'panther_lair', 'root_archway', 'cloister_pool'];
  const s6ConvMs = [];
  const s6Fallbacks = [];
  for (const bm of s6Stops) {
    await page.evaluate((b) => window.__vgmBench.setCanyonBookmark(b), bm);
    const runRes = await runStopWithInPageTiming(page, {
      maxWaitMs: 5500,
      maxFrames: 900,
      checkpointsMs: [],
      isSingleAsset: false,
    });
    const tel = await page.evaluate(() => window.__vgmBench.getTelemetry());
    s6ConvMs.push(runRes.convergeMs);
    s6Fallbacks.push(tel?.gpuStats?.fallbackClusters ?? 0);
  }
  const s6Stats = await getCanyonDetailedStats(page, s6Base);
  console.log(
    `  Wire=${s6Stats.wireMB}/${s6Stats.assetMB}MB (${s6Stats.wireVsAssetPct}%) | ` +
      `AvgConv=${mean(s6ConvMs).toFixed(0)}ms | AvgEndFB=${mean(s6Fallbacks).toFixed(0)} | ` +
      `Drop=${s6Stats.droppedPages} Waste=${s6Stats.wasteRatio}x Evict=${s6Stats.evictions} | VRAM=${s6Stats.vramMB}/${s6Stats.budgetMB}MB`
  );

  const s1P120Stats = summarizePsnr(stopResults, 'psnr120ms', 'mse120ms');
  const s1P300Stats = summarizePsnr(stopResults, 'psnr300ms', 'mse300ms');

  const summary = {
    label: EXP_LABEL,
    timestamp: new Date().toISOString(),
    scenario1_canyonTeleports: {
      avgConvergeMs: Number(mean(stopResults.map((r) => r.convergeMs)).toFixed(0)),
      pooledPsnr120ms: s1P120Stats.pooledPsnr,
      exactAt120ms: s1P120Stats.bitIdenticalCount,
      pooledPsnr300ms: s1P300Stats.pooledPsnr,
      exactAt300ms: s1P300Stats.bitIdenticalCount,
      maxFlickerMae: Number(Math.max(...stopResults.map((r) => r.flickerMae)).toFixed(3)),
      maxStayWireDeltaMB: Number(Math.max(...stopResults.map((r) => r.stayWireDeltaMB)).toFixed(3)),
      totalWireMB: s1Stats.wireMB,
      hostedStaticMB: s1Stats.assetMB,
      wireVsAssetPct: s1Stats.wireVsAssetPct,
      droppedPages: s1Stats.droppedPages,
      wasteRatio: s1Stats.wasteRatio,
      evictions: s1Stats.evictions,
      stops: stopResults,
    },
    scenario2_canyonFlight4G: {
      wireMB: s2Stats.wireMB,
      hostedStaticMB: s2Stats.assetMB,
      wireVsAssetPct: s2Stats.wireVsAssetPct,
      pagesStreamed: s2Stats.pagesStreamed,
      pagesInstalled: s2Stats.pagesInstalled,
      droppedPages: s2Stats.droppedPages,
      wasteRatio: s2Stats.wasteRatio,
      evictions: s2Stats.evictions,
      avgFallbacks: Number(mean(flightFallbacks).toFixed(1)),
      p95Fallbacks: Number(percentile(flightFallbacks, 95).toFixed(0)),
      avgGpuMs: Number(mean(flightGpuMs).toFixed(2)),
      p95CpuMs: Number(percentile(flightCpuMs, 95).toFixed(3)),
      // The HUD's cpuEncodeMs above is exponentially smoothed. This sample times each frame directly.
      p95FrameEncodeMs: Number(percentile(flightEncodeMs, 95).toFixed(3)),
      vramMB: s2Stats.vramMB,
      budgetMB: s2Stats.budgetMB,
    },
    scenario3_canyonTightThrash4G: {
      wireMB: s3Stats.wireMB,
      hostedStaticMB: s3Stats.assetMB,
      wireVsAssetPct: s3Stats.wireVsAssetPct,
      pagesStreamed: s3Stats.pagesStreamed,
      pagesInstalled: s3Stats.pagesInstalled,
      droppedPages: s3Stats.droppedPages,
      wasteRatio: s3Stats.wasteRatio,
      evictions: s3Stats.evictions,
      avgEndFallbacks: Number(mean(s3Fallbacks).toFixed(1)),
      vramMB: s3Stats.vramMB,
      budgetMB: s3Stats.budgetMB,
    },
    scenario4_citadel4G: {
      wireMB: s4Stats.wireMB,
      hostedStaticMB: s4Stats.assetMB,
      wireVsAssetPct: s4Stats.wireVsAssetPct,
      avgConvergeMs: Number(mean(s4ConvMs).toFixed(0)),
      pooledPsnr250ms: s4P250Stats.pooledPsnr,
      avgFinitePsnr250ms: s4P250Stats.finiteMean,
      exactAt250ms: s4P250Stats.bitIdenticalCount,
      droppedPages: s4Stats.droppedPages,
      wasteRatio: s4Stats.wasteRatio,
      evictions: s4Stats.evictions,
    },
    scenario5_fjord4G: {
      wireMB: s5Stats.wireMB,
      hostedStaticMB: s5Stats.assetMB,
      wireVsAssetPct: s5Stats.wireVsAssetPct,
      avgConvergeMs: Number(mean(s5ConvMs).toFixed(0)),
      avgEndFallbacks: Number(mean(s5Fallbacks).toFixed(1)),
      droppedPages: s5Stats.droppedPages,
      wasteRatio: s5Stats.wasteRatio,
      evictions: s5Stats.evictions,
      vramMB: s5Stats.vramMB,
      budgetMB: s5Stats.budgetMB,
    },
    scenario6_cloisterTight36_4G: {
      wireMB: s6Stats.wireMB,
      hostedStaticMB: s6Stats.assetMB,
      wireVsAssetPct: s6Stats.wireVsAssetPct,
      avgConvergeMs: Number(mean(s6ConvMs).toFixed(0)),
      avgEndFallbacks: Number(mean(s6Fallbacks).toFixed(1)),
      droppedPages: s6Stats.droppedPages,
      wasteRatio: s6Stats.wasteRatio,
      evictions: s6Stats.evictions,
      vramMB: s6Stats.vramMB,
      budgetMB: s6Stats.budgetMB,
    },
    validationErrors:
      s1Stats.validationErrors +
      s2Stats.validationErrors +
      s3Stats.validationErrors +
      s4Stats.validationErrors +
      s5Stats.validationErrors +
      s6Stats.validationErrors,
    consoleErrors,
  };

  fs.writeFileSync(path.join(RESULTS_DIR, 'stream_latest.json'), JSON.stringify(summary, null, 2));
  const histPath = path.join(RESULTS_DIR, 'stream_history.json');
  let hist = [];
  if (fs.existsSync(histPath)) {
    try { hist = JSON.parse(fs.readFileSync(histPath, 'utf8')); } catch {}
  }
  hist.push(summary);
  fs.writeFileSync(histPath, JSON.stringify(hist, null, 2));

  console.log('\n[stream-bench] === STREAMING STABILITY & BANDWIDTH SUMMARY ===');
  console.log(JSON.stringify({
    label: summary.label,
    s1_convMs: summary.scenario1_canyonTeleports.avgConvergeMs,
    s1_psnr120_pooled: summary.scenario1_canyonTeleports.pooledPsnr120ms,
    s1_exact300: `${summary.scenario1_canyonTeleports.exactAt300ms}/6`,
    s1_flicker: summary.scenario1_canyonTeleports.maxFlickerMae,
    s1_wireMB: summary.scenario1_canyonTeleports.totalWireMB,
    s1_pctHosted: summary.scenario1_canyonTeleports.wireVsAssetPct,
    s1_drop: summary.scenario1_canyonTeleports.droppedPages,
    s2_flight4G_wireMB: summary.scenario2_canyonFlight4G.wireMB,
    s2_flight4G_pctHosted: summary.scenario2_canyonFlight4G.wireVsAssetPct,
    s2_flight4G_drop: summary.scenario2_canyonFlight4G.droppedPages,
    s2_flight4G_avgFB: summary.scenario2_canyonFlight4G.avgFallbacks,
    s3_tight32_wireMB: summary.scenario3_canyonTightThrash4G.wireMB,
    s3_tight32_pctHosted: summary.scenario3_canyonTightThrash4G.wireVsAssetPct,
    s3_tight32_drop: summary.scenario3_canyonTightThrash4G.droppedPages,
    s3_tight32_waste: summary.scenario3_canyonTightThrash4G.wasteRatio,
    s4_citadel4G_wireMB: summary.scenario4_citadel4G.wireMB,
    s4_citadel4G_pctHosted: summary.scenario4_citadel4G.wireVsAssetPct,
    s4_citadel4G_convMs: summary.scenario4_citadel4G.avgConvergeMs,
    s4_citadel4G_p250_pooled: summary.scenario4_citadel4G.pooledPsnr250ms,
    s5_fjord4G_wireMB: summary.scenario5_fjord4G.wireMB,
    s5_fjord4G_pctHosted: summary.scenario5_fjord4G.wireVsAssetPct,
    s5_fjord4G_convMs: summary.scenario5_fjord4G.avgConvergeMs,
    s5_fjord4G_drop: summary.scenario5_fjord4G.droppedPages,
    s6_cloister36_wireMB: summary.scenario6_cloisterTight36_4G.wireMB,
    s6_cloister36_pctHosted: summary.scenario6_cloisterTight36_4G.wireVsAssetPct,
    s6_cloister36_convMs: summary.scenario6_cloisterTight36_4G.avgConvergeMs,
    s6_cloister36_drop: summary.scenario6_cloisterTight36_4G.droppedPages,
    valErrs: summary.validationErrors,
    consoleErrs: summary.consoleErrors.length,
  }, null, 2));

  await browser.close();
  server.close();
  if (summary.validationErrors > 0 || summary.consoleErrors.length > 0) {
    process.exitCode = 1;
  }
}

run().catch((err) => {
  console.error('[stream-bench] FATAL:', err);
  process.exit(1);
});
