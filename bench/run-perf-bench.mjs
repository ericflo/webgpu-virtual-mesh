import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { createStaticServer } from '../tools/static-server.mjs';
import { mean, percentile } from './metrics.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, '..');
const RESULTS_DIR = path.join(__dirname, 'results');

function findChromiumExecutable() {
  const candidates = [
    process.env.CHROMIUM_PATH,
    '/home/ericflo/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',
    '/home/ericflo/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
    '/home/ericflo/.cache/ms-playwright/chromium-1234/chrome-linux64/chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
    '/usr/bin/google-chrome',
  ].filter(Boolean);
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  return undefined;
}

const STEADY_VIEWS = [
  { world: 'sanctum_canyon', bookmark: 'sanctum', label: 'canyon_sanctum' },
  { world: 'sanctum_canyon', bookmark: 'valley_aerial', label: 'canyon_aerial' },
  { world: 'rimefrost_fjord', bookmark: 'fjord_sanctum', label: 'fjord_hero' },
  { world: 'rimefrost_fjord', bookmark: 'neptune_macro', label: 'fjord_neptune' },
  { world: 'emerald_cloister', bookmark: 'cloister_pool', label: 'cloister_hero' },
  { world: 'emerald_cloister', bookmark: 'canopy_aerial', label: 'cloister_aerial' },
];

const FLIGHT_WORLDS = [
  {
    world: 'sanctum_canyon',
    budgetMB: 56,
    waypoints: [
      { eye: [0.0, 2.5, 16.5], target: [0.0, 3.0, -4.5], fov: 48 },
      { eye: [-4.2, 4.2, 2.0], target: [0.0, 3.6, -5.0], fov: 46 },
      { eye: [0.0, 4.8, -16.0], target: [0.0, 6.0, -68.0], fov: 50 },
      { eye: [22.0, 18.0, -48.0], target: [0.0, 5.0, -85.0], fov: 52 },
      { eye: [-26.0, 26.0, -110.0], target: [0.0, 6.0, -24.0], fov: 54 },
      { eye: [0.0, 2.5, 16.5], target: [0.0, 3.0, -4.5], fov: 48 },
    ],
  },
  {
    world: 'rimefrost_fjord',
    budgetMB: 56,
    waypoints: [
      { eye: [0.0, 4.6, 20.0], target: [0.0, 5.8, -22.0], fov: 50 },
      { eye: [5.5, 6.2, -4.0], target: [0.0, 7.0, -18.5], fov: 44 },
      { eye: [-8.0, 9.0, -30.0], target: [0.0, 7.5, -72.0], fov: 50 },
      { eye: [24.0, 20.0, -42.0], target: [-6.0, 8.0, -56.0], fov: 52 },
      { eye: [0.0, 4.6, 20.0], target: [0.0, 5.8, -22.0], fov: 50 },
    ],
  },
  {
    world: 'emerald_cloister',
    budgetMB: 48,
    waypoints: [
      { eye: [0.0, 3.2, 16.5], target: [0.0, 4.4, -22.0], fov: 50 },
      { eye: [-2.8, 4.2, -5.0], target: [0.0, 5.2, -23.0], fov: 44 },
      { eye: [0.0, 5.2, -38.0], target: [0.0, 7.0, -56.0], fov: 48 },
      { eye: [18.0, 16.0, -28.0], target: [0.0, 4.5, -80.0], fov: 52 },
      { eye: [0.0, 3.2, 16.5], target: [0.0, 4.4, -22.0], fov: 50 },
    ],
  },
];

async function run() {
  const label = process.env.EXP_LABEL || 'perf-check';
  const server = createStaticServer(path.join(ROOT_DIR, 'dist-static'));
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const port = server.address().port;
  const baseUrl = `http://127.0.0.1:${port}`;
  console.log(`[perf-bench] Static Range Server (VGS1) ready at ${baseUrl}`);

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

  const page = await browser.newPage({ viewport: { width: 1440, height: 840 } });
  const consoleErrors = [];
  page.on('pageerror', (e) => consoleErrors.push(e.message));
  page.on('console', (m) => {
    if (m.type() === 'error') consoleErrors.push(m.text());
  });

  // Load real live interactive app (real requestAnimationFrame + real GPU pacing!)
  await page.goto(`${baseUrl}/`, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => Boolean(window.__vgmBench?.getTelemetry?.()), undefined, { timeout: 30000 });
  if (!await page.evaluate(() => window.__vgmBench.renderer.hasTimestampQuery)) {
    throw new Error('The GPU performance benchmark requires timestamp-query support.');
  }

  // =========================================================================
  // PHASE A: Full 7-Pass GPU Breakdown & Steady-State Capacity (1440x840)
  // =========================================================================
  console.log('\n[perf-bench] === Phase A: Steady-State 7-Pass GPU Breakdown (1440x840) ===');
  let loadedWorld = 'sanctum_canyon';
  const steadyResults = [];

  for (const v of STEADY_VIEWS) {
    if (loadedWorld !== v.world) {
      await page.evaluate(async (w) => {
        window.__vgmBench.setSettings({
          memoryBudgetMB: 56,
          errorThresholdPx: 1.0,
          visMode: 0,
          netSim: { delayMs: 0, kbps: 0 },
        });
        await window.__vgmBench.loadAsset(w);
      }, v.world);
      loadedWorld = v.world;
    }

    await page.evaluate((bm) => window.__vgmBench.setCanyonBookmark(bm), v.bookmark);

    // Wait up to 3.5s for real rAF loop to converge + stabilize Hi-Z & timestamps
    await page.evaluate(async () => {
      const r = window.__vgmBench.renderer;
      const t0 = performance.now();
      let stable = 0;
      while (performance.now() - t0 < 3500) {
        await new Promise((res) => requestAnimationFrame(() => res()));
        if (performance.now() - t0 > 400 && r.sceneRenderer?.isAllConverged?.()) {
          if (++stable >= 10) break;
        } else {
          stable = 0;
        }
      }
    });

    // Sample 30 consecutive real rAF frames!
    const sample = await page.evaluate(async () => {
      const r = window.__vgmBench.renderer;
      const cpu = [];
      const cull = [], shadow = [], prez = [], gtao = [], main = [], vol = [], post = [], totGpu = [];
      for (let i = 0; i < 30; i++) {
        await new Promise((res) => requestAnimationFrame(() => res()));
        cpu.push(r.lastCpuEncodeMs);
        const g = r.lastRawGpuTiming;
        if (g && g.totalGpuMs > 0) {
          cull.push(g.cullMs);
          shadow.push(g.shadowMs ?? 0);
          prez.push(g.prezMs ?? 0);
          gtao.push(g.hizMs);
          main.push(g.renderMs);
          vol.push(g.volMs ?? 0);
          post.push(g.postMs ?? 0);
          totGpu.push(g.totalGpuMs);
        }
      }
      const tel = r.getTelemetry();
      return {
        cpu,
        cull,
        shadow,
        prez,
        gtao,
        main,
        vol,
        post,
        totGpu,
        visTris: tel?.gpuStats?.visibleTriangles ?? 0,
        visClusters: tel?.gpuStats?.visibleClusters ?? 0,
      };
    });

    if (!sample.totGpu.length || !sample.visTris) {
      throw new Error(`No GPU timings or visible geometry for ${v.label}.`);
    }
    const gpuMed = percentile(sample.totGpu, 50);
    const row = {
      label: v.label,
      world: v.world,
      visTris: sample.visTris,
      visClusters: sample.visClusters,
      gpuTotalMs: Number(gpuMed.toFixed(3)),
      cullMs: Number(percentile(sample.cull, 50).toFixed(3)),
      shadowMs: Number(percentile(sample.shadow, 50).toFixed(3)),
      prezMs: Number(percentile(sample.prez, 50).toFixed(3)),
      gtaoMs: Number(percentile(sample.gtao, 50).toFixed(3)),
      mainMs: Number(percentile(sample.main, 50).toFixed(3)),
      volMs: Number(percentile(sample.vol, 50).toFixed(3)),
      postMs: Number(percentile(sample.post, 50).toFixed(3)),
      cpuP50Ms: Number(percentile(sample.cpu, 50).toFixed(3)),
      estGpuFps: Number((1000 / Math.max(0.1, gpuMed)).toFixed(1)),
    };
    steadyResults.push(row);
    console.log(
      `  ${row.label.padEnd(16)} | GPU=${row.gpuTotalMs.toFixed(2)}ms (${String(row.estGpuFps).padStart(5)} FPS) | ` +
        `cull=${row.cullMs.toFixed(2)} shd=${row.shadowMs.toFixed(2)} prez=${row.prezMs.toFixed(2)} ` +
        `gtao=${row.gtaoMs.toFixed(2)} main=${row.mainMs.toFixed(2)} vol=${row.volMs.toFixed(2)} post=${row.postMs.toFixed(2)} | ` +
        `CPU=${row.cpuP50Ms.toFixed(2)}ms | tris=${(row.visTris / 1e6).toFixed(2)}M`
    );
  }

  // =========================================================================
  // PHASE B: Active Zoom/Flight + Live Burst-Streaming Hitch Stress (Real rAF)
  // =========================================================================
  console.log('\n[perf-bench] === Phase B: Active Zoom/Flight + Live Streaming Hitch Stress (120 real rAF frames/world) ===');
  const flightResults = [];

  for (const fw of FLIGHT_WORLDS) {
    await page.evaluate(async ({ world, budgetMB }) => {
      // Loading a world in the live demo selects its default pool budget.
      await window.__vgmBench.loadAsset(world);
      window.__vgmBench.setSettings({
        memoryBudgetMB: budgetMB,
        errorThresholdPx: 1.0,
        visMode: 0,
        netSim: { delayMs: 0, kbps: 0 },
      });
      window.__vgmBench.renderer.sceneRenderer?.resetPoolsToRoot();
      const poolBytes = window.__vgmBench.getTelemetry()?.pool.poolAllocatedBytes;
      if (poolBytes !== budgetMB * 1024 * 1024) {
        throw new Error(`Unexpected pool allocation for ${world}: ${poolBytes} bytes`);
      }
    }, fw);

    const res = await page.evaluate(async ({ waypoints }) => {
      const r = window.__vgmBench.renderer;
      const totalFrames = 120;
      const segs = waypoints.length - 1;
      const rafDeltaMs = [];
      const cpuMs = [];
      const gpuMs = [];
      const startTel = r.getTelemetry();
      const baseWire = startTel?.streaming?.totalWireBytes ?? 0;
      const baseDrop = startTel?.streaming?.droppedPages ?? 0;

      // Measure real browser rAF-to-rAF intervals + renderFrame CPU + hardware GPU timing
      // while flying smoothly across the world with live burst streaming & eviction!
      let prevT = 0;
      for (let f = 0; f < totalFrames; f++) {
        const u = (f / (totalFrames - 1)) * segs;
        const si = Math.min(segs - 1, Math.floor(u));
        const t = u - si;
        const a = waypoints[si];
        const b = waypoints[si + 1];
        const eye = [
          a.eye[0] + (b.eye[0] - a.eye[0]) * t,
          a.eye[1] + (b.eye[1] - a.eye[1]) * t,
          a.eye[2] + (b.eye[2] - a.eye[2]) * t,
        ];
        const target = [
          a.target[0] + (b.target[0] - a.target[0]) * t,
          a.target[1] + (b.target[1] - a.target[1]) * t,
          a.target[2] + (b.target[2] - a.target[2]) * t,
        ];
        const fov = a.fov + (b.fov - a.fov) * t;
        r.camera.setDirectLookAt(eye, target, [0, 1, 0], fov);

        await new Promise((res) => requestAnimationFrame(() => res()));
        const now = performance.now();
        if (f > 1) rafDeltaMs.push(now - prevT);
        prevT = now;

        cpuMs.push(r.lastCpuEncodeMs);
        const g = r.lastRawGpuTiming?.totalGpuMs ?? 0;
        if (g > 0) gpuMs.push(g);
      }

      const endTel = r.getTelemetry();
      return {
        rafDeltaMs,
        cpuMs,
        gpuMs,
        wireMB: ((endTel?.streaming?.totalWireBytes ?? 0) - baseWire) / (1024 * 1024),
        drops: (endTel?.streaming?.droppedPages ?? 0) - baseDrop,
        evictions: endTel?.pool?.totalEvictions ?? 0,
      };
    }, fw);

    const hitch25 = res.rafDeltaMs.filter((x) => x > 25.0).length;
    const hitch40 = res.rafDeltaMs.filter((x) => x > 40.0).length;
    const hitch60 = res.rafDeltaMs.filter((x) => x > 60.0).length;
    if (!res.gpuMs.length) throw new Error(`No GPU timings for the ${fw.world} flight.`);
    const gpuP50 = percentile(res.gpuMs, 50);
    const gpuP95 = percentile(res.gpuMs, 95);
    const gpuMax = res.gpuMs.length ? Math.max(...res.gpuMs) : 0;
    const row = {
      world: fw.world,
      budgetMB: fw.budgetMB,
      rafP50Ms: Number(percentile(res.rafDeltaMs, 50).toFixed(2)),
      rafP95Ms: Number(percentile(res.rafDeltaMs, 95).toFixed(2)),
      rafP99Ms: Number(percentile(res.rafDeltaMs, 99).toFixed(2)),
      rafMaxMs: Number(Math.max(...res.rafDeltaMs).toFixed(2)),
      avgRafFps: Number((1000 / Math.max(0.1, mean(res.rafDeltaMs))).toFixed(1)),
      gpuP50Ms: Number(gpuP50.toFixed(2)),
      gpuP95Ms: Number(gpuP95.toFixed(2)),
      gpuMaxMs: Number(gpuMax.toFixed(2)),
      estGpuFps: Number((1000 / Math.max(0.1, mean(res.gpuMs))).toFixed(1)),
      cpuP50Ms: Number(percentile(res.cpuMs, 50).toFixed(2)),
      cpuP95Ms: Number(percentile(res.cpuMs, 95).toFixed(2)),
      cpuMaxMs: Number(Math.max(...res.cpuMs).toFixed(2)),
      hitch25,
      hitch40,
      hitch60,
      wireMB: Number(res.wireMB.toFixed(2)),
      drops: res.drops,
      evictions: res.evictions,
    };
    flightResults.push(row);
    console.log(
      `  ${row.world.padEnd(18)} | GPU p50/p95/max=${row.gpuP50Ms}/${row.gpuP95Ms}/${row.gpuMaxMs}ms (${String(row.estGpuFps).padStart(5)} GPU-FPS) | ` +
        `rAF p50/p95/max=${row.rafP50Ms}/${row.rafP95Ms}/${row.rafMaxMs}ms | ` +
        `CPU p50/p95/max=${row.cpuP50Ms}/${row.cpuP95Ms}/${row.cpuMaxMs}ms | ` +
        `hitch>40/60=${row.hitch40}/${row.hitch60} | wire=${row.wireMB}MB drop=${row.drops}`
    );
  }

  const valErrs = await page.evaluate(() => window.__vgmBench.getValidationErrors().length);

  const summary = {
    label,
    timestamp: new Date().toISOString(),
    steadyAvgGpuMs: Number(mean(steadyResults.map((r) => r.gpuTotalMs)).toFixed(3)),
    steadyAvgFps: Number((1000 / Math.max(0.1, mean(steadyResults.map((r) => r.gpuTotalMs)))).toFixed(1)),
    steadyPassAvg: {
      cullMs: Number(mean(steadyResults.map((r) => r.cullMs)).toFixed(3)),
      shadowMs: Number(mean(steadyResults.map((r) => r.shadowMs)).toFixed(3)),
      prezMs: Number(mean(steadyResults.map((r) => r.prezMs)).toFixed(3)),
      gtaoMs: Number(mean(steadyResults.map((r) => r.gtaoMs)).toFixed(3)),
      mainMs: Number(mean(steadyResults.map((r) => r.mainMs)).toFixed(3)),
      volMs: Number(mean(steadyResults.map((r) => r.volMs)).toFixed(3)),
      postMs: Number(mean(steadyResults.map((r) => r.postMs)).toFixed(3)),
    },
    flightAvgGpuP50Ms: Number(mean(flightResults.map((r) => r.gpuP50Ms)).toFixed(2)),
    flightAvgGpuP95Ms: Number(mean(flightResults.map((r) => r.gpuP95Ms)).toFixed(2)),
    flightAvgGpuFps: Number(mean(flightResults.map((r) => r.estGpuFps)).toFixed(1)),
    flightAvgRafP50Ms: Number(mean(flightResults.map((r) => r.rafP50Ms)).toFixed(2)),
    flightAvgRafP95Ms: Number(mean(flightResults.map((r) => r.rafP95Ms)).toFixed(2)),
    flightMaxRafMs: Number(Math.max(...flightResults.map((r) => r.rafMaxMs)).toFixed(2)),
    flightAvgCpuP50Ms: Number(mean(flightResults.map((r) => r.cpuP50Ms)).toFixed(2)),
    flightAvgCpuP95Ms: Number(mean(flightResults.map((r) => r.cpuP95Ms)).toFixed(2)),
    flightMaxCpuMs: Number(Math.max(...flightResults.map((r) => r.cpuMaxMs)).toFixed(2)),
    flightTotalHitch40: flightResults.reduce((s, r) => s + r.hitch40, 0),
    flightTotalHitch60: flightResults.reduce((s, r) => s + r.hitch60, 0),
    flightTotalWireMB: Number(flightResults.reduce((s, r) => s + r.wireMB, 0).toFixed(2)),
    flightTotalDrops: flightResults.reduce((s, r) => s + r.drops, 0),
    valErrs,
    consoleErrs: consoleErrors.length,
  };

  console.log('\n[perf-bench] === RENDERING FPS, CPU & HITCHING SUMMARY ===');
  console.log(JSON.stringify(summary, null, 2));

  fs.mkdirSync(RESULTS_DIR, { recursive: true });
  const payload = { summary, steadyResults, flightResults };
  fs.writeFileSync(path.join(RESULTS_DIR, 'perf_latest.json'), JSON.stringify(payload, null, 2));
  const histPath = path.join(RESULTS_DIR, 'perf_history.json');
  const hist = fs.existsSync(histPath) ? JSON.parse(fs.readFileSync(histPath, 'utf8')) : [];
  hist.push(summary);
  fs.writeFileSync(histPath, JSON.stringify(hist, null, 2));

  await browser.close();
  server.close();
  if (valErrs > 0 || consoleErrors.length > 0) {
    console.error('[perf-bench] ERRORS:', { valErrs, consoleErrors });
    process.exit(1);
  }
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
