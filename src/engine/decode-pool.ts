import type { Vec3 } from './math.ts';
import type { DecodedVgmPage } from './meshlet-decoder.ts';
import type {
  DecodeWorkerRequest,
  DecodeWorkerResponse,
  VgsRangeWorkerResult,
} from './decode-worker.ts';

interface WorkerSlot {
  worker: Worker;
  inFlight: number;
  fetchingPages: number;
  decodingPages: number;
}

interface PendingJob {
  slot: WorkerSlot;
  pageWeight: number;
  fetched: boolean;
  resolve: (res: DecodeWorkerResponse) => void;
  reject: (err: unknown) => void;
  onFetched?: () => void;
  cleanupAbort?: () => void;
  aborted?: boolean;
}

export interface DecodedVgsRangeFetch {
  pages: DecodedVgmPage[];
  wireBytes: number;
  rawBytes: number;
  gapPages?: Array<{ pageId: number; raw: Uint8Array }>;
}

export interface VgsRangeFetchSpec {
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
  simDelayMs?: number;
  simKbps?: number;
}

/**
 * Persistent Multi-Core Web Worker Fetch + Decode Pool:
 * Offloads static HTTP/2 Range fetches + VGS1 static-codebook rANS4/Order-1 + VMZ8 seam-zippered
 * Edgebreaker decoding across parallel worker threads with zero-copy single-ArrayBuffer handoff.
 */
export class DecodeWorkerPool {
  private slots: WorkerSlot[] = [];
  private jobs = new Map<number, PendingJob>();
  private nextJobId = 1;
  private initialized = false;
  private vgsRegistered = new Set<string>();
  private resolvedUrlBase = '';
  private resolvedUrlCache = new Map<string, string>();
  readonly available: boolean;

  constructor(private readonly maxWorkers = 12) {
    this.available = typeof Worker !== 'undefined' && typeof window !== 'undefined';
  }

  private ensureWorkers(): void {
    if (this.initialized || !this.available) return;
    this.initialized = true;
    const hw = typeof navigator !== 'undefined' && navigator.hardwareConcurrency ? navigator.hardwareConcurrency : 4;
    const count = Math.min(this.maxWorkers, Math.max(2, hw));
    for (let i = 0; i < count; i++) {
      const worker = new Worker(new URL('./decode-worker.ts', import.meta.url), {
        type: 'module',
      });
      const slot: WorkerSlot = { worker, inFlight: 0, fetchingPages: 0, decodingPages: 0 };
      worker.onmessage = (ev: MessageEvent<DecodeWorkerResponse>) => {
        const res = ev.data;
        const job = this.jobs.get(res.jobId);
        if (!job) return;
        if (res.type === 'fetched') {
          if (!job.fetched) {
            job.fetched = true;
            job.slot.fetchingPages = Math.max(0, job.slot.fetchingPages - job.pageWeight);
            job.slot.decodingPages += job.pageWeight;
          }
          if (!job.aborted) {
            job.onFetched?.();
          }
          return;
        }
        this.jobs.delete(res.jobId);
        job.slot.inFlight = Math.max(0, job.slot.inFlight - 1);
        if (job.fetched) {
          job.slot.decodingPages = Math.max(0, job.slot.decodingPages - job.pageWeight);
        } else {
          job.slot.fetchingPages = Math.max(0, job.slot.fetchingPages - job.pageWeight);
        }
        job.cleanupAbort?.();
        if (job.aborted) return;
        if (res.type === 'err') {
          if (res.aborted) {
            job.reject(new DOMException('Aborted', 'AbortError'));
          } else {
            job.reject(new Error(res.message));
          }
        } else {
          job.resolve(res);
        }
      };
      worker.onerror = (ev) => {
        console.warn('[decode-pool] Worker error:', ev.message || ev);
      };
      this.slots.push(slot);
    }
  }

  /** Eagerly spawn & warm up all worker threads during engine init (zero cold-start latency on Wave 1). */
  warmUp(): void {
    if (!this.available) return;
    this.ensureWorkers();
    for (const slot of this.slots) {
      const jobId = this.nextJobId++;
      slot.inFlight++;
      const promise = new Promise<DecodeWorkerResponse>((resolve, reject) => {
        this.jobs.set(jobId, { slot, pageWeight: 0, fetched: false, resolve, reject });
      });
      slot.worker.postMessage({ type: 'ping', jobId } satisfies DecodeWorkerRequest);
      void promise.catch(() => {});
    }
  }

  private pickLeastBusySlot(): WorkerSlot {
    this.ensureWorkers();
    let best = this.slots[0];
    let bestScore = best.decodingPages * 4 + best.fetchingPages;
    for (let i = 1; i < this.slots.length; i++) {
      const s = this.slots[i];
      const score = s.decodingPages * 4 + s.fetchingPages;
      if (score < bestScore || (score === bestScore && s.inFlight < best.inFlight)) {
        best = s;
        bestScore = score;
      }
    }
    return best;
  }

  private resolveUrl(url: string): string {
    if (typeof globalThis.location !== 'undefined' && globalThis.location.href) {
      const base = globalThis.location.href;
      if (base !== this.resolvedUrlBase) {
        this.resolvedUrlBase = base;
        this.resolvedUrlCache.clear();
      }
      const cached = this.resolvedUrlCache.get(url);
      if (cached !== undefined) return cached;
      const resolved = new URL(url, base).href;
      if (this.resolvedUrlCache.size < 256) {
        this.resolvedUrlCache.set(url, resolved);
      }
      return resolved;
    }
    return url;
  }

  private runJob(
    req: DecodeWorkerRequest,
    pageWeight: number,
    signal?: AbortSignal,
    onFetched?: () => void,
    transfers?: Transferable[]
  ): Promise<DecodeWorkerResponse> {
    if (signal?.aborted) {
      return Promise.reject(new DOMException('Aborted', 'AbortError'));
    }
    const slot = this.pickLeastBusySlot();
    const jobId = req.jobId;
    slot.inFlight++;
    slot.fetchingPages += pageWeight;

    return new Promise<DecodeWorkerResponse>((resolve, reject) => {
      const job: PendingJob = { slot, pageWeight, fetched: false, resolve, reject, onFetched };
      if (signal) {
        const onAbort = () => {
          if (job.aborted) return;
          job.aborted = true;
          job.cleanupAbort?.();
          slot.worker.postMessage({ type: 'abort', jobId } satisfies DecodeWorkerRequest);
          job.reject(new DOMException('Aborted', 'AbortError'));
        };
        signal.addEventListener('abort', onAbort, { once: true });
        job.cleanupAbort = () => signal.removeEventListener('abort', onAbort);
      }
      this.jobs.set(jobId, job);
      if (transfers && transfers.length > 0) {
        slot.worker.postMessage(req, transfers);
      } else {
        slot.worker.postMessage(req);
      }
    });
  }

  /**
   * Broadcast an asset's K static VGS1 rANS codebooks ONCE to all worker threads so every subsequent
   * HTTP Range fetch decodes directly through pre-built L1 LUTs with zero table rebuilds.
   */
  async registerVgsAsset(
    assetId: string,
    vgsFlags: number,
    numCodebooks: number,
    codebookBlob: Uint8Array,
    aabbExtent: Vec3
  ): Promise<void> {
    if (!this.available || this.vgsRegistered.has(assetId)) return;
    this.ensureWorkers();
    this.vgsRegistered.add(assetId);
    const promises: Array<Promise<DecodeWorkerResponse>> = [];
    for (const slot of this.slots) {
      const jobId = this.nextJobId++;
      slot.inFlight++;
      const copy = new Uint8Array(codebookBlob);
      const p = new Promise<DecodeWorkerResponse>((resolve, reject) => {
        this.jobs.set(jobId, { slot, pageWeight: 0, fetched: false, resolve, reject });
      });
      slot.worker.postMessage(
        {
          type: 'vgs_init',
          jobId,
          assetId,
          vgsFlags,
          numCodebooks,
          codebookBlob: copy,
          aabbExtent,
        } satisfies DecodeWorkerRequest,
        [copy.buffer]
      );
      promises.push(p);
    }
    await Promise.all(promises);
  }

  async fetchAndDecodeVgsRange(
    spec: VgsRangeFetchSpec,
    signal?: AbortSignal,
    onFetched?: () => void
  ): Promise<DecodedVgsRangeFetch> {
    const jobId = this.nextJobId++;
    const transfers: Transferable[] = [
      spec.wantPageIds.buffer,
      spec.wantRelOffsets.buffer,
      spec.wantDecodedBytes.buffer,
      spec.wantClusterCounts.buffer,
    ];
    if (spec.gapPageIds) transfers.push(spec.gapPageIds.buffer);
    if (spec.gapRelOffsets) transfers.push(spec.gapRelOffsets.buffer);
    if (spec.gapByteLengths) transfers.push(spec.gapByteLengths.buffer);
    if (spec.preloadedBuf) transfers.push(spec.preloadedBuf);

    const res = (await this.runJob(
      {
        type: 'vgs_range',
        jobId,
        assetId: spec.assetId,
        url: spec.preloadedBuf ? '' : this.resolveUrl(spec.url),
        rangeStart: spec.rangeStart,
        rangeEnd: spec.rangeEnd,
        wantPageIds: spec.wantPageIds,
        wantRelOffsets: spec.wantRelOffsets,
        wantDecodedBytes: spec.wantDecodedBytes,
        wantClusterCounts: spec.wantClusterCounts,
        gapPageIds: spec.gapPageIds,
        gapRelOffsets: spec.gapRelOffsets,
        gapByteLengths: spec.gapByteLengths,
        preloadedBuf: spec.preloadedBuf,
        simDelayMs: spec.simDelayMs,
        simKbps: spec.simKbps,
      },
      spec.wantPageIds.length,
      signal,
      onFetched,
      transfers
    )) as VgsRangeWorkerResult;

    const count = res.pageIds.length;
    const pages: DecodedVgmPage[] = new Array(count);
    for (let i = 0; i < count; i++) {
      pages[i] = {
        pageId: res.pageIds[i],
        payload: new Uint8Array(res.packedBuffer, res.byteOffsets[i], res.byteLengths[i]),
      };
    }
    let gapPages: Array<{ pageId: number; raw: Uint8Array }> | undefined;
    if (res.gapPageIds && res.gapOffsets && res.gapLengths && res.gapBuffer) {
      const gc = res.gapPageIds.length;
      gapPages = new Array(gc);
      for (let i = 0; i < gc; i++) {
        gapPages[i] = {
          pageId: res.gapPageIds[i],
          raw: new Uint8Array(res.gapBuffer, res.gapOffsets[i], res.gapLengths[i]),
        };
      }
    }
    return {
      pages,
      wireBytes: res.wireBytes,
      rawBytes: res.rawBytes,
      gapPages,
    };
  }
}

let sharedPool: DecodeWorkerPool | null = null;

export function getSharedDecodePool(): DecodeWorkerPool {
  if (!sharedPool) {
    sharedPool = new DecodeWorkerPool(12);
  }
  return sharedPool;
}
