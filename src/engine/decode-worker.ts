import { parseVgmMetaPrefix, type VgmMetadata } from './vgm-format.ts';
import type { Vec3 } from './math.ts';
import { decodeVmz8FromVgsStreamsInto, warmUpVmz8Decoder } from './meshlet-decoder.ts';
import {
  decodeVgs1PageStreams,
  parseVgsCodebooks,
  type VgsCodebookSet,
} from './vgs-codec.ts';

export interface WorkerCodebooks {
  vgsFlags: number;
  numCodebooks: number;
  codebookBlob: Uint8Array;
  aabbExtent: Vec3;
}

export type DecodeWorkerRequest =
  | { type: 'metadata'; jobId: number; assetId: string; buffer: ArrayBuffer; wireBytes: number }
  | {
      type: 'vgs_init';
      jobId: number;
      assetId: string;
      codebooks: WorkerCodebooks;
    }
  | {
      type: 'vgs_range';
      codebooks?: WorkerCodebooks;
      jobId: number;
      assetId: string;
      url: string;
      rangeStart: number;
      rangeEnd: number;
      wantPageIds: Uint32Array;
      wantRelOffsets: Uint32Array;
      wantDecodedBytes: Uint32Array;
      wantClusterCounts: Uint32Array;
      gapPageIds?: Uint32Array;
      gapRelOffsets?: Uint32Array;
      gapByteLengths?: Uint32Array;
      preloadedBuf?: ArrayBuffer;
      retainFetchedRange?: boolean;
      simDelayMs?: number;
      simKbps?: number;
    }
  | {
      type: 'abort';
      jobId: number;
    }
  | {
      type: 'ping';
      jobId: number;
    };

export interface VgsRangeWorkerResult {
  type: 'vgs_range_ok';
  jobId: number;
  wireBytes: number;
  rawBytes: number;
  pageIds: Uint32Array;
  byteOffsets: Uint32Array;
  byteLengths: Uint32Array;
  packedBuffer: ArrayBuffer;
  fetchedRange?: ArrayBuffer;
  gapPageIds?: Uint32Array;
  gapOffsets?: Uint32Array;
  gapLengths?: Uint32Array;
  gapBuffer?: ArrayBuffer;
}

export type DecodeWorkerResponse =
  | VgsRangeWorkerResult
  | { type: 'metadata_ok'; jobId: number; meta: VgmMetadata }
  | { type: 'fetched'; jobId: number }
  | { type: 'pong'; jobId: number }
  | { type: 'err'; jobId: number; aborted: boolean; message: string };

const activeControllers = new Map<number, AbortController>();
const vgsAssetCache = new Map<string, { cbSet: VgsCodebookSet; aabbExtent: Vec3 }>();

self.onmessage = async (ev: MessageEvent<DecodeWorkerRequest>) => {
  const msg = ev.data;
  if (msg.type === 'ping') {
    warmUpVmz8Decoder();
    self.postMessage({ type: 'pong', jobId: msg.jobId } satisfies DecodeWorkerResponse);
    return;
  }
  if (msg.type === 'abort') {
    const ctrl = activeControllers.get(msg.jobId);
    if (ctrl) {
      ctrl.abort();
      activeControllers.delete(msg.jobId);
    }
    return;
  }

  const controller = new AbortController();
  activeControllers.set(msg.jobId, controller);

  try {
    if (msg.type === 'metadata') {
      const meta = parseVgmMetaPrefix(msg.assetId, msg.buffer, msg.wireBytes);
      const transfers: Transferable[] = [meta.clusterMetaBytes.buffer, meta.groupCanBypass.buffer];
      for (const page of meta.rootPagesData.values()) transfers.push(page.buffer);
      (self as unknown as Worker).postMessage({ type: 'metadata_ok', jobId: msg.jobId, meta } satisfies DecodeWorkerResponse, transfers);
      return;
    }
    if (msg.codebooks) {
      const { codebookBlob, numCodebooks, vgsFlags, aabbExtent } = msg.codebooks;
      vgsAssetCache.set(msg.assetId, { cbSet: parseVgsCodebooks(codebookBlob, numCodebooks, vgsFlags), aabbExtent });
    }
    if (msg.type === 'vgs_init') {
      self.postMessage({ type: 'pong', jobId: msg.jobId } satisfies DecodeWorkerResponse);
      return;
    }
    const cached = vgsAssetCache.get(msg.assetId);
    if (!cached) {
      throw new Error(`VGS1 codebooks not initialized for asset ${msg.assetId}`);
    }

    let buf: ArrayBuffer;
    let wireBytes = 0;
    if (msg.preloadedBuf) {
      buf = msg.preloadedBuf;
      wireBytes = 0;
      self.postMessage({ type: 'fetched', jobId: msg.jobId } satisfies DecodeWorkerResponse);
    } else {
      // Deterministic `?r=start-end` gives every byte-range its own browser HTTP cache entry,
      // eliminating Chromium's exclusive per-URL sparse cache lock while keeping immutable reload caching!
      const sep = msg.url.includes('?') ? '&' : '?';
      const rangeUrl = `${msg.url}${sep}r=${msg.rangeStart}-${msg.rangeEnd}`;
      const resp = await fetch(rangeUrl, {
        headers: { Range: `bytes=${msg.rangeStart}-${msg.rangeEnd}` },
        signal: controller.signal,
      });
      if (!resp.ok && resp.status !== 206) {
        throw new Error(`HTTP ${resp.status} for Range ${msg.rangeStart}-${msg.rangeEnd}`);
      }
      buf = await resp.arrayBuffer();
      if (controller.signal.aborted) {
        throw new DOMException('Aborted', 'AbortError');
      }
      wireBytes = buf.byteLength;
      if ((msg.simDelayMs && msg.simDelayMs > 0) || (msg.simKbps && msg.simKbps > 0)) {
        const xferMs = msg.simKbps && msg.simKbps > 0 ? (wireBytes * 8) / msg.simKbps : 0;
        const waitMs = Math.max(0, (msg.simDelayMs || 0) + xferMs);
        if (waitMs > 0) {
          await new Promise<void>((resolve, reject) => {
            const t = setTimeout(resolve, waitMs);
            controller.signal.addEventListener(
              'abort',
              () => {
                clearTimeout(t);
                reject(new DOMException('Aborted', 'AbortError'));
              },
              { once: true }
            );
          });
        }
      }
      self.postMessage({ type: 'fetched', jobId: msg.jobId } satisfies DecodeWorkerResponse);
    }

    const src = new Uint8Array(buf);
    const wantCount = msg.wantPageIds.length;
    const byteOffsets = new Uint32Array(wantCount);
    const byteLengths = new Uint32Array(wantCount);
    let totalDecoded = 0;
    for (let i = 0; i < wantCount; i++) {
      byteOffsets[i] = totalDecoded;
      const decLen = msg.wantDecodedBytes[i];
      byteLengths[i] = decLen;
      totalDecoded += decLen;
    }

    const packedBuffer = new ArrayBuffer(totalDecoded);
    const { cbSet, aabbExtent } = cached;
    for (let i = 0; i < wantCount; i++) {
      const relOff = msg.wantRelOffsets[i];
      const streams = decodeVgs1PageStreams(src, relOff, cbSet);
      decodeVmz8FromVgsStreamsInto(
        streams.clHdr,
        msg.wantClusterCounts[i],
        byteLengths[i],
        cbSet.vgsFlags,
        aabbExtent,
        streams.cursors,
        streams.rb,
        packedBuffer,
        byteOffsets[i]
      );
    }

    const transfers: Transferable[] = [
      packedBuffer,
      msg.wantPageIds.buffer,
      byteOffsets.buffer,
      byteLengths.buffer,
    ];
    let gapPageIds: Uint32Array | undefined;
    let gapOffsets: Uint32Array | undefined;
    let gapLengths: Uint32Array | undefined;
    let gapBuffer: ArrayBuffer | undefined;
    const fetchedRange = msg.retainFetchedRange && wireBytes > 0 ? buf : undefined;
    if (fetchedRange) {
      transfers.push(fetchedRange);
    } else if (msg.gapPageIds && msg.gapPageIds.length > 0 && msg.gapRelOffsets && msg.gapByteLengths) {
      const gc = msg.gapPageIds.length;
      let gTot = 0;
      for (let i = 0; i < gc; i++) gTot += msg.gapByteLengths[i];
      gapBuffer = new ArrayBuffer(gTot);
      const gapU8 = new Uint8Array(gapBuffer);
      gapPageIds = msg.gapPageIds;
      gapOffsets = new Uint32Array(gc);
      gapLengths = msg.gapByteLengths;
      let gPos = 0;
      for (let i = 0; i < gc; i++) {
        const ro = msg.gapRelOffsets[i];
        const gl = msg.gapByteLengths[i];
        gapOffsets[i] = gPos;
        gapU8.set(src.subarray(ro, ro + gl), gPos);
        gPos += gl;
      }
      transfers.push(gapBuffer, gapPageIds.buffer, gapOffsets.buffer, gapLengths.buffer);
    }

    const res: VgsRangeWorkerResult = {
      type: 'vgs_range_ok',
      jobId: msg.jobId,
      wireBytes,
      rawBytes: totalDecoded,
      pageIds: msg.wantPageIds,
      byteOffsets,
      byteLengths,
      packedBuffer,
      fetchedRange,
      gapPageIds,
      gapOffsets,
      gapLengths,
      gapBuffer,
    };
    (self as unknown as Worker).postMessage(res, transfers);
  } catch (err: unknown) {
    const aborted =
      controller.signal.aborted ||
      (err as { name?: string })?.name === 'AbortError';
    const message = err instanceof Error ? err.message : String(err);
    self.postMessage({
      type: 'err',
      jobId: msg.jobId,
      aborted,
      message,
    } satisfies DecodeWorkerResponse);
  } finally {
    activeControllers.delete(msg.jobId);
  }
};
