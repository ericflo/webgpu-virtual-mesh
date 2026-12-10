import assert from 'node:assert/strict';
import { once } from 'node:events';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { createStaticServer } from '../tools/static-server.mjs';

const root = fileURLToPath(new URL('../dist-static/', import.meta.url));
const server = createStaticServer(root);
server.listen(0, '127.0.0.1');
await once(server, 'listening');
let browser;
try {
  browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH || chromium.executablePath(),
    args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-gl=angle', '--use-angle=gl', '--ignore-gpu-blocklist'],
    ignoreDefaultArgs: ['--use-gl=angle', '--use-angle=swiftshader', '--disable-gpu'],
  });
  const page = await browser.newPage({ viewport: { width: 907, height: 581 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
  await page.goto(`http://127.0.0.1:${server.address().port}/?bench=1&asset=sanctum_canyon`);
  await page.waitForFunction(() => window.__vgmBench?.renderer.sceneRenderer?.loaded);

  const feedback = await page.evaluate(async () => {
    const bench = window.__vgmBench;
    const { sceneRenderer: scene, device } = bench.renderer;
    const ring = scene.feedbackRing;
    async function drain() {
      await device.queue.onSubmittedWorkDone();
      const deadline = performance.now() + 5000;
      while (ring.slots.some(slot => slot.state !== 'idle')) {
        if (performance.now() > deadline) throw new Error('GPU feedback did not finish mapping');
        await new Promise(resolve => setTimeout(resolve, 1));
      }
    }

    bench.setSceneBookmark('sanctum');
    await bench.streamUntilConverged();
    await drain();
    bench.setSettings({ enableOcclusionCulling: false });
    scene.notifyCameraChanged();
    // Submit without yielding to fill the readback ring. The GPU still stamps
    // visible pages on the extra frames, even though none can copy feedback.
    for (let i = 0; i < ring.slots.length + 2; i++) bench.stepFrame();
    const usedFrame = scene.frameIndex;
    const lastCopyBeforeCut = ring.lastCopyFrame;
    await drain();
    bench.setSceneLookAt([10000, 10000, 10000], [10001, 10000, 10000]);
    bench.stepFrame();
    await drain();

    const source = scene.sceneAllFeedbackBuf;
    const read = device.createBuffer({ size: source.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, 0, read, 0, source.size);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const gpu = new Uint32Array(read.getMappedRange());
    let usedPages = 0;
    let stalePages = 0;
    for (const [i, group] of scene.groups.entries()) {
      const offset = scene.feedbackSources[i].pageUseSrcOffset / 4;
      for (let p = 0; p < group.meta.header.totalPages; p++) {
        if (gpu[offset + p] !== usedFrame) continue;
        usedPages++;
        if (group.pool.pageLastUsedFrame[p] < usedFrame) stalePages++;
      }
    }
    read.unmap();
    read.destroy();
    return { usedFrame, lastCopyBeforeCut, nextCopy: ring.lastCopyFrame, usedPages, stalePages };
  });
  assert.ok(feedback.lastCopyBeforeCut < feedback.usedFrame && feedback.nextCopy > feedback.usedFrame);
  assert.ok(feedback.usedPages > 0);
  assert.equal(feedback.stalePages, 0, 'Page-use timestamps were lost across a camera cut');
  console.log('Verified GPU page-use timestamps for', feedback.usedPages, 'pages.');

  const lookahead = await page.evaluate(async () => {
    const bench = window.__vgmBench;
    const { device } = bench.renderer;
    const label = 'vgm-scene-cull-lookahead-all';
    const compile = device.createComputePipelineAsync.bind(device);
    const bind = GPUComputePassEncoder.prototype.setPipeline;
    let failures = 0;
    let passes = 0;
    device.createComputePipelineAsync = descriptor => {
      if (descriptor.label === label && failures === 0) {
        failures++;
        return Promise.reject(new GPUPipelineError('Injected compiler failure', { reason: 'internal' }));
      }
      return compile(descriptor);
    };
    GPUComputePassEncoder.prototype.setPipeline = function (pipeline) {
      if (pipeline.label === label) passes++;
      return bind.call(this, pipeline);
    };
    try {
      bench.renderer.setStreamingLookaheadPos([0, 4, 0]);
      const deadline = performance.now() + 3000;
      while (!passes && performance.now() < deadline) {
        bench.stepFrame();
        await device.queue.onSubmittedWorkDone();
        await new Promise(resolve => setTimeout(resolve, 1));
      }
      return { failures, passes };
    } finally {
      GPUComputePassEncoder.prototype.setPipeline = bind;
      delete device.createComputePipelineAsync;
      bench.renderer.setStreamingLookaheadPos(null);
    }
  });
  assert.equal(lookahead.failures, 1);
  assert.ok(lookahead.passes > 0, 'Stationary lookahead never dispatched after a transient compile failure');
  assert.deepEqual(await page.evaluate(() => window.__vgmBench.getValidationErrors()), []);
  assert.deepEqual(errors, []);
  console.log('Verified lookahead recovery with a stationary target.');
} finally {
  try { await browser?.close(); } finally { server.close(); }
}
