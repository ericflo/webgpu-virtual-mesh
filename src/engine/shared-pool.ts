import { DagResidencyState } from './dag-residency.ts';
import type { IPagePool, PoolUploadStats } from './gpu-pool.ts';
import { PAGE_NOT_RESIDENT, type VgmMetadata } from './vgm-format.ts';

export const SHARED_BLOCK_BYTES = 4096; // 4 KB virtual-memory block granularity (zero 16KB->32KB waste!)
export const SHARED_BLOCK_WORDS = SHARED_BLOCK_BYTES >>> 2; // 1024 u32 words per block

interface ResidentEntry {
  id: number;
  slice: SharedGpuPagePoolSlice;
  pageId: number;
  startBlock: number;
  numBlocks: number;
  byteSize: number;
  pinned: boolean;
  // Embedded zero-GC batch-victim scratch fields (eliminates 150K+ VictimCand allocations/flight!)
  candStale: boolean;
  candPrevCam: boolean;
  candAge: number;
  candPrio: number;
}

/**
 * Unified 4 KB-Granular Cross-Asset Virtual Memory GPU Page Arena:
 * Allocates ONE single bounded GPUBuffer (`memoryBudgetMB`) shared dynamically across ALL assets
 * in a multi-asset virtualized scene.
 *
 * Benefits over static per-asset split pools:
 *  - ZERO wasted VRAM sitting idle in off-screen assets: 100% of budget flows to what's in view!
 *  - 4 KB block granularity eliminates 16 KB -> 32 KB internal slot padding waste (+15-25% capacity!).
 *  - Global Cross-Asset LRU + Priority Eviction evicts the globally coldest off-screen page across
 *    ALL assets with neighbor coalescing for zero external fragmentation.
 *  - Shared frame reservation eliminates multi-asset double-booking and dropped pages.
 */
export interface UnifiedPageTableBacking {
  buffer: GPUBuffer;
  wordOffset: number;
}

export class SharedGpuPageArena {
  readonly device: GPUDevice;
  readonly totalBlocks: number;
  readonly budgetBytes: number;
  readonly sharedPoolBuffer: GPUBuffer;

  readonly blockOwner: Int32Array; // entryId or -1 if free
  private entries: Array<ResidentEntry | null> = [];
  private freeEntryIds: number[] = [];
  private scanCursor = 0;

  freeBlocks: number;
  residentGeometryBytes = 0;
  residentPages = 0;
  totalEvictions = 0;
  totalInstalls = 0;

  cameraEpoch = 1;
  cameraCutEpoch = 0;
  lastCameraChangeFrame = 0;
  lastObservedFrame = 0;
  lastHasCooldownVictims = false;

  private slices: SharedGpuPagePoolSlice[] = [];
  private mutationVersion = 1;

  // Write pages into mapped transfer memory. Use queue writes while the GPU owns that memory.
  private readonly stagingCapacityBytes = 4 * 1024 * 1024;
  private readonly mappedStaging: GPUBuffer;
  private mappedView: Uint8Array | null;
  private batchView: Uint8Array | null = null;
  private fallbackStaging: GPUBuffer | null = null;
  private fallbackView: Uint8Array | null = null;
  private needsRemap = false;
  private stagingOffset = 0;
  private pendingCopySrc = new Int32Array(256);
  private pendingCopyDst = new Int32Array(256);
  private pendingCopySize = new Int32Array(256);
  private pendingCopyCount = 0;
  private inInstallBatch = false;

  // Zero-GC O(1)-amortized lazy-sorted BatchVictimContext (dense size arrays + native Float64Array C++ sort!)
  private batchBuilt = false;
  private batchCurrentFrame = 0;
  private evictionsSinceBatchBuild = 0;
  private batchInstallSettled = false;
  private victimMark = new Uint32Array(4096);
  private victimGen = 1;
  private staleBuckets: Array<ResidentEntry[] | undefined> = [];
  private staleBucketCursors = new Int32Array(64);
  private staleBucketSorted = new Uint8Array(64);
  private staleSizesSorted: number[] = [];
  private staleAll: ResidentEntry[] = [];
  private staleAllSorted = false;
  private staleAllCursor = 0;
  private activeBuckets: Array<ResidentEntry[] | undefined> = [];
  private activeSizesSorted: number[] = [];
  private activeAll: ResidentEntry[] = [];
  private activeSorted = false;
  private activePopulated = false;
  private evictPlanScratch: ResidentEntry[] = [];
  private sortKeysScratch = new Float64Array(4096);

  // Cached exact-span admission state shared across all slices within the same frame!
  private staleMark = new Uint8Array(4096);
  private admitPeelQueue: ResidentEntry[] = [];
  private admitPeelGen = 1;
  private admitCacheVersion = -1;
  private admitCacheFrame = -1;
  private admitCacheSettled = false;
  private admitBaseExact4 = 0;
  private admitBaseLargeSpans: number[] = [];
  private admitActivePacked = new Float64Array(4096);
  private admitActiveCount = 0;
  private admitActiveSorted = false;
  private admitWorkLargeSpans: number[] = [];
  private admitActiveUsedBits = new Uint8Array(1024);

  constructor(device: GPUDevice, totalBudgetBytes: number) {
    this.device = device;
    const maxAllowed = Math.min(
      device.limits.maxStorageBufferBindingSize,
      device.limits.maxBufferSize
    );
    const clampedBytes = Math.max(
      4 * 1024 * 1024,
      Math.min(totalBudgetBytes, maxAllowed - SHARED_BLOCK_BYTES)
    );
    this.totalBlocks = Math.floor(clampedBytes / SHARED_BLOCK_BYTES);
    this.budgetBytes = this.totalBlocks * SHARED_BLOCK_BYTES;
    this.freeBlocks = this.totalBlocks;
    this.blockOwner = new Int32Array(this.totalBlocks).fill(-1);

    // +16B tail guard guarantees unconditional (wIdx, wIdx+1) 64-bit coalesced vector loads stay 100% in-bounds!
    this.sharedPoolBuffer = device.createBuffer({
      label: 'vgm-shared-page-arena',
      size: this.budgetBytes + 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.mappedStaging = device.createBuffer({
      label: 'vgm-shared-page-staging',
      size: this.stagingCapacityBytes,
      usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.MAP_WRITE,
      mappedAtCreation: true,
    });
    this.mappedView = new Uint8Array(this.mappedStaging.getMappedRange());
  }

  isInInstallBatch(): boolean {
    return this.inInstallBatch;
  }

  getStagedBytes(): number {
    return this.stagingOffset;
  }

  beginInstallBatch(currentFrame: number): void {
    this.observeFrame(currentFrame);
    this.inInstallBatch = true;
    this.batchView = this.mappedView ?? (this.fallbackView ??= new Uint8Array(this.stagingCapacityBytes));
    this.batchBuilt = false;
    this.evictionsSinceBatchBuild = 0;
    this.stagingOffset = 0;
    this.pendingCopyCount = 0;
  }

  stagePageUpload(dstByteOff: number, payload: Uint8Array, alignedBytes: number): void {
    if (this.inInstallBatch && this.stagingOffset + alignedBytes <= this.stagingCapacityBytes) {
      const srcOff = this.stagingOffset;
      const staging = this.batchView!;
      staging.set(payload, srcOff);
      for (let pad = payload.byteLength; pad < alignedBytes; pad++) {
        staging[srcOff + pad] = 0;
      }
      const n = this.pendingCopyCount;
      if (n > 0) {
        const last = n - 1;
        const prevSize = this.pendingCopySize[last];
        if (this.pendingCopySrc[last] + prevSize === srcOff && this.pendingCopyDst[last] + prevSize === dstByteOff) {
          this.pendingCopySize[last] = prevSize + alignedBytes;
          this.stagingOffset += alignedBytes;
          return;
        }
      }
      if (n >= this.pendingCopySrc.length) {
        const newCap = this.pendingCopySrc.length * 2;
        const nSrc = new Int32Array(newCap); nSrc.set(this.pendingCopySrc); this.pendingCopySrc = nSrc;
        const nDst = new Int32Array(newCap); nDst.set(this.pendingCopyDst); this.pendingCopyDst = nDst;
        const nSz = new Int32Array(newCap); nSz.set(this.pendingCopySize); this.pendingCopySize = nSz;
      }
      this.pendingCopySrc[n] = srcOff;
      this.pendingCopyDst[n] = dstByteOff;
      this.pendingCopySize[n] = alignedBytes;
      this.pendingCopyCount = n + 1;
      this.stagingOffset += alignedBytes;
      return;
    }
    this.device.queue.writeBuffer(
      this.sharedPoolBuffer,
      dstByteOff,
      payload.buffer as ArrayBuffer,
      payload.byteOffset,
      alignedBytes
    );
  }

  endInstallBatch(encoder: GPUCommandEncoder, uploadLoadFrames = true): number {
    this.inInstallBatch = false;
    this.batchBuilt = false;
    const n = this.pendingCopyCount;
    if (n > 0) {
      let source: GPUBuffer;
      if (this.batchView === this.mappedView) {
        source = this.mappedStaging;
        source.unmap();
        this.mappedView = null;
        this.needsRemap = true;
      } else {
        source = this.fallbackStaging ??= this.device.createBuffer({
          label: 'vgm-busy-page-staging',
          size: this.stagingCapacityBytes,
          usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(source, 0, this.batchView!.buffer as ArrayBuffer, 0, this.stagingOffset);
      }
      const srcs = this.pendingCopySrc;
      const dsts = this.pendingCopyDst;
      const sizes = this.pendingCopySize;
      for (let i = 0; i < n; i++) {
        encoder.copyBufferToBuffer(source, srcs[i], this.sharedPoolBuffer, dsts[i], sizes[i]);
      }
      this.pendingCopyCount = 0;
      this.stagingOffset = 0;
    }
    this.batchView = null;
    return this.flushAllDirtyTables(uploadLoadFrames);
  }

  /** Recycle the transfer buffer once the encoder that reads it has been submitted. */
  recycleSubmittedUploads(): void {
    if (!this.needsRemap) return;
    this.needsRemap = false;
    this.mappedStaging.mapAsync(GPUMapMode.WRITE).then(() => {
      if (this.mappedStaging.mapState === 'mapped') {
        this.mappedView = new Uint8Array(this.mappedStaging.getMappedRange());
      }
    }).catch(() => {
      // Pool rebuilds and device loss invalidate pending maps. Queue writes remain available.
    });
  }

  createSlice(meta: VgmMetadata, ptBacking?: UnifiedPageTableBacking): SharedGpuPagePoolSlice {
    const slice = new SharedGpuPagePoolSlice(this, meta, ptBacking);
    this.slices.push(slice);
    return slice;
  }

  notifyCameraOrLodChanged(isCameraCut = false): void {
    this.cameraEpoch++;
    if (isCameraCut) {
      this.cameraCutEpoch = this.cameraEpoch;
    }
    this.lastCameraChangeFrame = this.lastObservedFrame;
  }

  observeFrame(frame: number): void {
    if (frame > this.lastObservedFrame) {
      this.lastObservedFrame = frame;
    }
  }

  private findFreeRun(needBlocks: number): number {
    if (this.freeBlocks < needBlocks) return -1;
    const total = this.totalBlocks;
    const owners = this.blockOwner;

    if (needBlocks === 4) {
      // Pass 1: Fast 4-block (16 KB) aligned scan from LOW end -> keeps 16 KB region 100% aligned!
      const alignedTotal = total & ~3;
      const startAligned = this.scanCursor & ~3;
      for (let i = startAligned; i < alignedTotal; i += 4) {
        if (owners[i] === -1 && owners[i + 1] === -1 && owners[i + 2] === -1 && owners[i + 3] === -1) {
          this.scanCursor = (i + 4) % alignedTotal;
          return i;
        }
      }
      for (let i = 0; i < startAligned; i += 4) {
        if (owners[i] === -1 && owners[i + 1] === -1 && owners[i + 2] === -1 && owners[i + 3] === -1) {
          this.scanCursor = (i + 4) % alignedTotal;
          return i;
        }
      }
      // Pass 2: Reclaim unaligned holes from HIGH end downward, preferring exact 4-block (or >=8) holes
      // before carving into 5-7 block holes (avoids creating 1-3 block dead crumbs!)
      let fallbackPos = -1;
      let i = total - 1;
      while (i >= 0) {
        if (owners[i] !== -1) {
          i--;
          continue;
        }
        const hi = i + 1;
        while (i >= 0 && owners[i] === -1) i--;
        const lo = i + 1;
        const len = hi - lo;
        if (len === 4 || len >= 8) {
          return hi - 4;
        }
        if (len > 4 && fallbackPos < 0) {
          fallbackPos = hi - 4;
        }
      }
      return fallbackPos;
    }

    // Large (>16 KB) pages allocate from HIGH end downward -> segregated from 16 KB region!
    let run = 0;
    for (let i = total - 1; i >= 0; i--) {
      if (owners[i] === -1) {
        if (++run === needBlocks) {
          return i;
        }
      } else {
        run = 0;
      }
    }
    return -1;
  }

  private claimBlocks(
    slice: SharedGpuPagePoolSlice,
    pageId: number,
    startBlock: number,
    numBlocks: number,
    byteSize: number,
    pinned: boolean
  ): ResidentEntry {
    const id = this.freeEntryIds.length > 0 ? this.freeEntryIds.pop()! : this.entries.length;
    const entry: ResidentEntry = {
      id,
      slice,
      pageId,
      startBlock,
      numBlocks,
      byteSize,
      pinned,
      candStale: false,
      candPrevCam: false,
      candAge: 0,
      candPrio: 0,
    };
    this.entries[id] = entry;
    for (let b = startBlock; b < startBlock + numBlocks; b++) {
      this.blockOwner[b] = id;
    }
    this.freeBlocks -= numBlocks;
    this.residentGeometryBytes += byteSize;
    this.residentPages++;
    this.totalInstalls++;
    this.mutationVersion++;
    return entry;
  }

  releaseEntry(entry: ResidentEntry, isEviction: boolean): void {
    for (let b = entry.startBlock; b < entry.startBlock + entry.numBlocks; b++) {
      this.blockOwner[b] = -1;
    }
    this.freeBlocks += entry.numBlocks;
    this.residentGeometryBytes -= entry.byteSize;
    this.residentPages--;
    if (isEviction) this.totalEvictions++;
    this.entries[entry.id] = null;
    this.freeEntryIds.push(entry.id);
    if (entry.startBlock < this.scanCursor) {
      this.scanCursor = entry.startBlock;
    }
    this.mutationVersion++;
  }

  private static cmpStaleEntry(a: ResidentEntry, b: ResidentEntry): number {
    const ta = Math.min(7, a.slice.pageLod[a.pageId] + (a.candPrevCam ? 0 : 2));
    const tb = Math.min(7, b.slice.pageLod[b.pageId] + (b.candPrevCam ? 0 : 2));
    if (ta !== tb) return ta - tb;
    if (b.candAge !== a.candAge) return b.candAge - a.candAge;
    return a.candPrio - b.candPrio;
  }

  private static cmpActiveEntry(a: ResidentEntry, b: ResidentEntry): number {
    return a.candPrio - b.candPrio;
  }

  private ensureBucketCap(nb: number): void {
    if (nb >= this.staleBucketCursors.length) {
      const nextLen = Math.max(nb + 16, this.staleBucketCursors.length * 2);
      const nextCur = new Int32Array(nextLen);
      nextCur.set(this.staleBucketCursors);
      this.staleBucketCursors = nextCur;
      const nextSort = new Uint8Array(nextLen);
      nextSort.set(this.staleBucketSorted);
      this.staleBucketSorted = nextSort;
    }
  }

  private sortEntriesNative(arr: ResidentEntry[], isStale: boolean): void {
    const n = arr.length;
    if (n <= 1) return;
    if (this.entries.length >= 65536) {
      arr.sort(isStale ? SharedGpuPageArena.cmpStaleEntry : SharedGpuPageArena.cmpActiveEntry);
      return;
    }
    if (this.sortKeysScratch.length < n) {
      this.sortKeysScratch = new Float64Array(Math.max(n * 2, 4096));
    }
    const keys = this.sortKeysScratch;
    if (isStale) {
      for (let i = 0; i < n; i++) {
        const e = arr[i];
        // Camera- & LOD-Tiered Stale LRU in exact 51-bit Float64 key:
        // tier(3) * 2^48 + invAge(16) * 2^32 + prioHi(16) * 2^16 + id(16)
        // Evicts prev-cam fine leaves (LOD 0 -> LOD 1) FIRST, before same-cam occluded LOD 0 or shared LOD 2+ pyramid!
        const tierRaw = e.slice.pageLod[e.pageId] + (e.candPrevCam ? 0 : 2);
        const tier = tierRaw > 7 ? 7 : tierRaw;
        const invAge = 65535 - (e.candAge > 65535 ? 65535 : e.candAge);
        const prioHi = e.candPrio >>> 12;
        keys[i] =
          tier * 281474976710656 +
          invAge * 4294967296 +
          (prioHi > 65535 ? 65535 : prioHi) * 65536 +
          e.id;
      }
    } else {
      for (let i = 0; i < n; i++) {
        const e = arr[i];
        keys[i] = e.candPrio * 65536 + e.id;
      }
    }
    keys.subarray(0, n).sort();
    const ents = this.entries;
    for (let i = 0; i < n; i++) {
      const kv = keys[i];
      const hi = Math.floor(kv * (1 / 65536));
      const id = kv - hi * 65536;
      arr[i] = ents[id]!;
    }
  }

  private buildVictimBatch(currentFrame: number): void {
    this.batchBuilt = true;
    this.batchCurrentFrame = currentFrame;
    this.evictionsSinceBatchBuild = 0;
    this.batchInstallSettled = currentFrame - this.lastCameraChangeFrame > 150;

    const entryLen = this.entries.length;
    if (this.victimMark.length < entryLen) {
      this.victimMark = new Uint32Array(Math.max(entryLen * 2, 4096));
    }
    const gen = ++this.victimGen;
    if (gen >= 0x7fffffff) {
      this.victimMark.fill(0);
      this.victimGen = 1;
    }
    const vGen = this.victimGen;
    const vMark = this.victimMark;

    for (let i = 0; i < this.staleSizesSorted.length; i++) {
      const nb = this.staleSizesSorted[i];
      const b = this.staleBuckets[nb];
      if (b) b.length = 0;
      this.staleBucketCursors[nb] = 0;
      this.staleBucketSorted[nb] = 0;
    }
    this.staleSizesSorted.length = 0;
    this.staleAll.length = 0;
    this.staleAllSorted = false;
    this.staleAllCursor = 0;

    for (let i = 0; i < this.activeSizesSorted.length; i++) {
      const b = this.activeBuckets[this.activeSizesSorted[i]];
      if (b) b.length = 0;
    }
    this.activeSizesSorted.length = 0;
    this.activeAll.length = 0;
    this.activeSorted = false;
    this.activePopulated = false;

    // Fast skip hot-bypass marking when arena has ample free blocks (>= 4 MB free -> 0 CPU overhead during normal flight!)
    let anyBypassActive = false;
    if (this.freeBlocks < 1024) {
      for (let si = 0; si < this.slices.length; si++) {
        const sl = this.slices[si];
        if (sl.dag.activeBypassCount > 0) {
          anyBypassActive = true;
          sl.dag.beginHotBypassMark();
        }
      }
    }
    const isCut = this.cameraCutEpoch === this.cameraEpoch;
    const prevLastUsedMax = isCut ? this.lastCameraChangeFrame : this.lastCameraChangeFrame + 1;
    const prevEvictAge = isCut ? 1 : 2;
    const prevEvictLoad = isCut ? 1 : 3;
    const curEvictAge = isCut ? 2 : 3;
    const curEvictLoad = isCut ? 3 : 4;
    if (anyBypassActive) {
      for (let i = 0; i < entryLen; i++) {
        const e = this.entries[i];
        if (!e) continue;
        const s = e.slice;
        const dag = s.dag;
        if (dag.activeBypassCount === 0 || dag.pageBypassedParents[e.pageId] === 0) continue;
        if (e.pinned || s.isProtected(e.pageId)) {
          dag.markHotPageBypassAncestors(e.pageId);
          continue;
        }
        const loadFrame = s.pageLoadFrame[e.pageId];
        const loadAge = currentFrame > loadFrame ? currentFrame - loadFrame : 0;
        const refFrame = s.lastFeedbackGpuFrame;
        const lastUsed = s.pageLastUsedFrame[e.pageId];
        const age = refFrame > lastUsed ? refFrame - lastUsed : 0;
        const fromPrevCam =
          this.lastCameraChangeFrame > 0 &&
          loadFrame <= this.lastCameraChangeFrame &&
          lastUsed <= prevLastUsedMax;
        if ((currentFrame > 16 && loadAge < (fromPrevCam ? prevEvictLoad : curEvictLoad)) || age < (fromPrevCam ? prevEvictAge : curEvictAge)) {
          dag.markHotPageBypassAncestors(e.pageId);
        }
      }
    }

    for (let i = 0; i < entryLen; i++) {
      const e = this.entries[i];
      if (!e || e.pinned) continue;
      const s = e.slice;
      if (s.isProtected(e.pageId)) continue;
      if (!s.isPageEvictable(e.pageId)) continue;

      const loadFrame = s.pageLoadFrame[e.pageId];
      const loadAge = currentFrame > loadFrame ? currentFrame - loadFrame : 0;

      const refFrame = s.lastFeedbackGpuFrame;
      const lastUsed = s.pageLastUsedFrame[e.pageId];
      const age = refFrame > lastUsed ? refFrame - lastUsed : 0;
      const fromPrevCam =
        this.lastCameraChangeFrame > 0 &&
        loadFrame <= this.lastCameraChangeFrame &&
        lastUsed <= prevLastUsedMax;
      const stale = fromPrevCam ? age >= prevEvictAge : age >= curEvictAge;

      if (stale) {
        if (currentFrame > 16 && loadAge < (fromPrevCam ? prevEvictLoad : curEvictLoad)) continue;
        if (!fromPrevCam && !s.dag.hasAnyReadyGroup(e.pageId)) continue;
        if (anyBypassActive && s.dag.isProtectingHotBypass(e.pageId)) continue;
        const prio = s.pagePriority[e.pageId];
        e.candStale = true;
        e.candPrevCam = fromPrevCam;
        e.candAge = age;
        e.candPrio = prio;
        vMark[e.id] = vGen;
        this.staleAll.push(e);
        const nb = e.numBlocks;
        this.ensureBucketCap(nb);
        let bucket = this.staleBuckets[nb];
        if (!bucket) {
          bucket = [];
          this.staleBuckets[nb] = bucket;
        }
        if (bucket.length === 0) {
          this.staleBucketCursors[nb] = 0;
          this.staleBucketSorted[nb] = 0;
          this.staleSizesSorted.push(nb);
        }
        bucket.push(e);
      } else if (!this.batchInstallSettled && loadAge >= 8) {
        if (anyBypassActive && s.dag.isProtectingHotBypass(e.pageId)) continue;
        const prio = s.pagePriority[e.pageId];
        e.candStale = false;
        e.candPrevCam = fromPrevCam;
        e.candAge = age;
        e.candPrio = prio;
        vMark[e.id] = vGen;
        this.activeAll.push(e);
      }
    }

    if (this.staleSizesSorted.length > 1) {
      this.staleSizesSorted.sort((a, b) => a - b);
    }
  }

  /**
   * Bottom-up DAG cascade: when evicting a stale child page drops a stale parent page's
   * active children to 0 inside the current install batch, immediately unlock that parent
   * onto the tail of the live victim pool so whole off-screen subtrees evict in 1 frame!
   */
  onParentBecameEvictable(e: ResidentEntry): void {
    if (!this.batchBuilt || e.pinned) return;
    const vGen = this.victimGen;
    if (e.id >= this.victimMark.length || this.victimMark[e.id] === vGen) return;
    const s = e.slice;
    if (s.isProtected(e.pageId)) return;

    const currentFrame = this.batchCurrentFrame;
    const loadFrame = s.pageLoadFrame[e.pageId];
    const loadAge = currentFrame > loadFrame ? currentFrame - loadFrame : 0;
    const refFrame = s.lastFeedbackGpuFrame;
    const lastUsed = s.pageLastUsedFrame[e.pageId];
    const age = refFrame > lastUsed ? refFrame - lastUsed : 0;
    const isCut = this.cameraCutEpoch === this.cameraEpoch;
    const prevLastUsedMax = isCut ? this.lastCameraChangeFrame : this.lastCameraChangeFrame + 1;
    const fromPrevCam =
      this.lastCameraChangeFrame > 0 &&
      loadFrame <= this.lastCameraChangeFrame &&
      lastUsed <= prevLastUsedMax;
    const minAge = fromPrevCam ? (isCut ? 1 : 2) : (isCut ? 2 : 3);
    const minLoadAge = fromPrevCam ? (isCut ? 1 : 3) : (isCut ? 3 : 4);
    if (age < minAge || (currentFrame > 16 && loadAge < minLoadAge)) return;

    e.candStale = true;
    e.candPrevCam = fromPrevCam;
    e.candAge = age;
    e.candPrio = s.pagePriority[e.pageId];
    this.victimMark[e.id] = vGen;
    this.staleAll.push(e);

    const nb = e.numBlocks;
    this.ensureBucketCap(nb);
    let bucket = this.staleBuckets[nb];
    if (!bucket) {
      bucket = [];
      this.staleBuckets[nb] = bucket;
    }
    if (bucket.length === 0) {
      this.staleBucketCursors[nb] = 0;
      this.staleBucketSorted[nb] = 0;
      this.staleSizesSorted.push(nb);
      if (this.staleSizesSorted.length > 1) {
        this.staleSizesSorted.sort((a, b) => a - b);
      }
    }
    bucket.push(e);
  }

  private ensureStaleBucketSorted(nb: number, bucket: ResidentEntry[]): void {
    if (this.staleBucketSorted[nb] === 0) {
      this.sortEntriesNative(bucket, true);
      this.staleBucketSorted[nb] = 1;
    }
  }

  private ensureActiveBucketsSorted(): void {
    if (this.activeSorted) return;
    this.activeSorted = true;
    if (!this.activePopulated) {
      this.activePopulated = true;
      for (let i = 0; i < this.activeAll.length; i++) {
        const e = this.activeAll[i];
        const nb = e.numBlocks;
        let bucket = this.activeBuckets[nb];
        if (!bucket) {
          bucket = [];
          this.activeBuckets[nb] = bucket;
        }
        if (bucket.length === 0) {
          this.activeSizesSorted.push(nb);
        }
        bucket.push(e);
      }
    }
    if (this.activeSizesSorted.length > 1) {
      this.activeSizesSorted.sort((a, b) => a - b);
    }
    for (let i = 0; i < this.activeSizesSorted.length; i++) {
      const b = this.activeBuckets[this.activeSizesSorted[i]]!;
      this.sortEntriesNative(b, false);
    }
    this.sortEntriesNative(this.activeAll, false);
  }

  private tryEvictFromCandidate(
    v: ResidentEntry,
    slice: SharedGpuPagePoolSlice,
    pageId: number,
    needBlocks: number,
    byteSize: number,
    incomingPriority: number,
    pin: boolean,
    protectedResidentPages?: Set<number>
  ): { entry: ResidentEntry | null; evictedCount: number } {
    const owners = this.blockOwner;
    const total = this.totalBlocks;
    const vMark = this.victimMark;
    const vGen = this.victimGen;

    const isEligible = (e: ResidentEntry | null | undefined): e is ResidentEntry => {
      if (!e) return false;
      if (vMark[e.id] !== vGen) return false;
      if (e.slice === slice && (slice.isProtected(e.pageId) || protectedResidentPages?.has(e.pageId))) return false;
      if (!e.candStale && (incomingPriority <= 0 || incomingPriority <= e.candPrio * 3.0)) return false;
      return true;
    };

    if (!isEligible(v)) return { entry: null, evictedCount: 0 };

    let lo = v.startBlock;
    let hi = v.startBlock + v.numBlocks;
    while (lo > 0 && owners[lo - 1] === -1) lo--;
    while (hi < total && owners[hi] === -1) hi++;

    const plan = this.evictPlanScratch;
    plan.length = 1;
    plan[0] = v;
    while (hi - lo < needBlocks) {
      const rightId = hi < total ? owners[hi] : -1;
      const leftId = lo > 0 ? owners[lo - 1] : -1;
      const rightRaw = rightId >= 0 ? this.entries[rightId] : null;
      const leftRaw = leftId >= 0 ? this.entries[leftId] : null;
      const rightCand = isEligible(rightRaw) ? rightRaw : null;
      const leftCand = isEligible(leftRaw) ? leftRaw : null;
      if (!rightCand && !leftCand) break;
      const pick =
        rightCand && leftCand
          ? rightCand.candStale !== leftCand.candStale
            ? rightCand.candStale
              ? rightCand
              : leftCand
            : rightCand.candPrio <= leftCand.candPrio
            ? rightCand
            : leftCand
          : (rightCand ?? leftCand)!;
      plan.push(pick);
      if (pick === rightCand) {
        hi = pick.startBlock + pick.numBlocks;
        while (hi < total && owners[hi] === -1) hi++;
      } else {
        lo = pick.startBlock;
        while (lo > 0 && owners[lo - 1] === -1) lo--;
      }
    }

    if (hi - lo < needBlocks) {
      return { entry: null, evictedCount: 0 };
    }

    let evictedCount = 0;
    for (let pi = 0; pi < plan.length; pi++) {
      const e = plan[pi];
      vMark[e.id] = 0;
      e.slice.onGlobalEvict(e, this.cameraEpoch);
      this.releaseEntry(e, true);
      evictedCount++;
    }
    this.evictionsSinceBatchBuild += evictedCount;

    let claimStart = lo;
    if (needBlocks === 4) {
      const alignedLo = (lo + 3) & ~3;
      if (alignedLo + 4 <= hi) claimStart = alignedLo;
    } else {
      claimStart = hi - needBlocks;
    }
    return {
      entry: this.claimBlocks(slice, pageId, claimStart, needBlocks, byteSize, pin),
      evictedCount,
    };
  }

  private tryAllocateFromVictimBatch(
    slice: SharedGpuPagePoolSlice,
    pageId: number,
    needBlocks: number,
    byteSize: number,
    incomingPriority: number,
    pin: boolean,
    protectedResidentPages?: Set<number>
  ): { entry: ResidentEntry | null; evictedCount: number } {
    const vMark = this.victimMark;
    const vGen = this.victimGen;

    // 1. Exact size-class STALE victim first (O(1) cursor pop -> 0 crumb waste!)
    const exactStale = this.staleBuckets[needBlocks];
    if (exactStale && exactStale.length > 0) {
      this.ensureStaleBucketSorted(needBlocks, exactStale);
      let c = this.staleBucketCursors[needBlocks];
      while (c < exactStale.length && vMark[exactStale[c].id] !== vGen) {
        c++;
      }
      this.staleBucketCursors[needBlocks] = c;
      for (let i = c; i < exactStale.length; i++) {
        const v = exactStale[i];
        if (vMark[v.id] !== vGen) continue;
        if (v.slice === slice && (slice.isProtected(v.pageId) || protectedResidentPages?.has(v.pageId))) continue;
        const res = this.tryEvictFromCandidate(v, slice, pageId, needBlocks, byteSize, incomingPriority, pin, protectedResidentPages);
        if (res.entry) return res;
      }
    }

    // 2. For >4-block pages: smallest single STALE victim with nb > needBlocks (no coalescing!)
    if (needBlocks > 4) {
      for (let si = 0; si < this.staleSizesSorted.length; si++) {
        const nb = this.staleSizesSorted[si];
        if (nb <= needBlocks) continue;
        const bucket = this.staleBuckets[nb]!;
        if (bucket.length === 0) continue;
        this.ensureStaleBucketSorted(nb, bucket);
        let c = this.staleBucketCursors[nb];
        while (c < bucket.length && vMark[bucket[c].id] !== vGen) {
          c++;
        }
        this.staleBucketCursors[nb] = c;
        for (let i = c; i < bucket.length; i++) {
          const v = bucket[i];
          if (vMark[v.id] !== vGen) continue;
          if (v.slice === slice && (slice.isProtected(v.pageId) || protectedResidentPages?.has(v.pageId))) continue;
          const res = this.tryEvictFromCandidate(v, slice, pageId, needBlocks, byteSize, incomingPriority, pin, protectedResidentPages);
          if (res.entry) return res;
        }
      }
    }

    // 3. Coalescable STALE victims (lazily sorted via native C++ Float64Array sort ONLY when Steps 1-2 miss!)
    if (this.staleAll.length > 0) {
      if (!this.staleAllSorted) {
        this.staleAllSorted = true;
        this.sortEntriesNative(this.staleAll, true);
      }
      while (this.staleAllCursor < this.staleAll.length && vMark[this.staleAll[this.staleAllCursor].id] !== vGen) {
        this.staleAllCursor++;
      }
      for (let i = this.staleAllCursor; i < this.staleAll.length; i++) {
        const v = this.staleAll[i];
        if (vMark[v.id] !== vGen) continue;
        if (v.slice === slice && (slice.isProtected(v.pageId) || protectedResidentPages?.has(v.pageId))) continue;
        const res = this.tryEvictFromCandidate(v, slice, pageId, needBlocks, byteSize, incomingPriority, pin, protectedResidentPages);
        if (res.entry) return res;
      }
    }

    // 4. Active priority swap (lazily bucketed & sorted ONLY when stale victims are exhausted!)
    if (incomingPriority > 0 && !this.batchInstallSettled && this.activeAll.length > 0) {
      this.ensureActiveBucketsSorted();
      // 4a. Exact-size active bucket first
      const exactAct = this.activeBuckets[needBlocks];
      if (exactAct && exactAct.length > 0) {
        for (let i = 0; i < exactAct.length; i++) {
          const v = exactAct[i];
          if (incomingPriority <= v.candPrio * 3.0) break;
          if (vMark[v.id] !== vGen) continue;
          if (v.slice === slice && (slice.isProtected(v.pageId) || protectedResidentPages?.has(v.pageId))) continue;
          const res = this.tryEvictFromCandidate(v, slice, pageId, needBlocks, byteSize, incomingPriority, pin, protectedResidentPages);
          if (res.entry) return res;
        }
      }
      // 4b. Single larger active victim for >4-block pages
      if (needBlocks > 4) {
        for (let si = 0; si < this.activeSizesSorted.length; si++) {
          const nb = this.activeSizesSorted[si];
          if (nb <= needBlocks) continue;
          const bucket = this.activeBuckets[nb]!;
          for (let i = 0; i < bucket.length; i++) {
            const v = bucket[i];
            if (incomingPriority <= v.candPrio * 3.0) break;
            if (vMark[v.id] !== vGen) continue;
            if (v.slice === slice && (slice.isProtected(v.pageId) || protectedResidentPages?.has(v.pageId))) continue;
            const res = this.tryEvictFromCandidate(v, slice, pageId, needBlocks, byteSize, incomingPriority, pin, protectedResidentPages);
            if (res.entry) return res;
          }
        }
      }
      // 4c. Coalescable active victims
      for (let i = 0; i < this.activeAll.length; i++) {
        const v = this.activeAll[i];
        if (incomingPriority <= v.candPrio * 3.0) break;
        if (vMark[v.id] !== vGen) continue;
        if (v.slice === slice && (slice.isProtected(v.pageId) || protectedResidentPages?.has(v.pageId))) continue;
        const res = this.tryEvictFromCandidate(v, slice, pageId, needBlocks, byteSize, incomingPriority, pin, protectedResidentPages);
        if (res.entry) return res;
      }
    }

    return { entry: null, evictedCount: 0 };
  }

  /**
   * Allocate `needBlocks` contiguous 4 KB blocks, evicting the globally coldest cross-asset victim(s)
   * with O(1) amortized size-class victim caching and adjacent-neighbor coalescing!
   */
  allocateBlocksFor(
    slice: SharedGpuPagePoolSlice,
    pageId: number,
    byteSize: number,
    incomingPriority: number,
    currentFrame: number,
    pin: boolean,
    protectedResidentPages?: Set<number>
  ): { entry: ResidentEntry | null; evictedCount: number } {
    this.observeFrame(currentFrame);
    const rawBlocks = Math.max(1, Math.ceil(byteSize / SHARED_BLOCK_BYTES));
    const needBlocks = rawBlocks <= 4 ? 4 : rawBlocks;

    const start = this.findFreeRun(needBlocks);
    if (start >= 0) {
      return {
        entry: this.claimBlocks(slice, pageId, start, needBlocks, byteSize, pin),
        evictedCount: 0,
      };
    }

    if (protectedResidentPages) {
      slice.lastProtectedPages = protectedResidentPages;
    }

    if (!this.batchBuilt) {
      this.buildVictimBatch(currentFrame);
    }

    let res = this.tryAllocateFromVictimBatch(
      slice,
      pageId,
      needBlocks,
      byteSize,
      incomingPriority,
      pin,
      protectedResidentPages
    );

    // Stale parents already unlock live via onParentBecameEvictable(); only refresh batch if
    // coalescing >4-block spans or active-swap parents could unlock additional capacity!
    if (
      !res.entry &&
      this.inInstallBatch &&
      this.evictionsSinceBatchBuild > 0 &&
      (needBlocks > 4 || (!this.batchInstallSettled && incomingPriority > 0))
    ) {
      this.buildVictimBatch(currentFrame);
      res = this.tryAllocateFromVictimBatch(
        slice,
        pageId,
        needBlocks,
        byteSize,
        incomingPriority,
        pin,
        protectedResidentPages
      );
    }

    if (!this.inInstallBatch) {
      this.batchBuilt = false;
    }
    return res;
  }

  invalidateAdmissionCache(): void {
    this.admitCacheVersion = -1;
  }

  private ensureAdmissionCache(
    slice: SharedGpuPagePoolSlice,
    currentFrame: number,
    admitSettled: boolean,
    protectedResidentPages?: Set<number>
  ): void {
    let cacheValid =
      this.admitCacheVersion === this.mutationVersion &&
      this.admitCacheFrame === currentFrame &&
      this.admitCacheSettled === admitSettled;
    if (cacheValid && protectedResidentPages && protectedResidentPages.size > 0) {
      for (const pid of protectedResidentPages) {
        const e = slice.pageToEntry[pid];
        if (e && e.id < this.staleMark.length && this.staleMark[e.id] === 1) {
          cacheValid = false;
          break;
        }
      }
    }
    if (cacheValid) return;

    const entryLen = this.entries.length;
    if (this.staleMark.length < entryLen) {
      this.staleMark = new Uint8Array(Math.max(entryLen * 2, 4096));
    } else {
      this.staleMark.fill(0, 0, entryLen);
    }

    this.admitBaseExact4 = 0;
    this.admitBaseLargeSpans.length = 0;
    let activeCount = 0;
    if (this.admitActivePacked.length < entryLen) {
      this.admitActivePacked = new Float64Array(Math.max(entryLen * 2, 4096));
    }
    const activePacked = this.admitActivePacked;

    const peelQueue = this.admitPeelQueue;
    peelQueue.length = 0;
    let hasStaleParent = false;

    // Fast skip hot-bypass marking when arena has ample free blocks (>= 4 MB free -> 0 CPU overhead during normal flight!)
    let anyBypassActive = false;
    if (this.freeBlocks < 1024) {
      for (let si = 0; si < this.slices.length; si++) {
        const sl = this.slices[si];
        if (sl.dag.activeBypassCount > 0) {
          anyBypassActive = true;
          sl.dag.beginHotBypassMark();
        }
      }
    }
    const isCut = this.cameraCutEpoch === this.cameraEpoch;
    const prevLastUsedMax = isCut ? this.lastCameraChangeFrame : this.lastCameraChangeFrame + 1;
    const prevAdmitAge = isCut ? 1 : 3;
    const prevAdmitLoad = isCut ? 1 : 4;
    const curAdmitAge = isCut ? 3 : 4;
    const curAdmitLoad = isCut ? 4 : 5;
    let hasCooldown = false;
    if (anyBypassActive) {
      for (let i = 0; i < entryLen; i++) {
        const e = this.entries[i];
        if (!e) continue;
        const s = e.slice;
        const dag = s.dag;
        if (dag.activeBypassCount === 0 || dag.pageBypassedParents[e.pageId] === 0) continue;
        if (e.pinned || s.isProtected(e.pageId)) {
          dag.markHotPageBypassAncestors(e.pageId);
          continue;
        }
        const loadFrame = s.pageLoadFrame[e.pageId];
        const loadAge = currentFrame > loadFrame ? currentFrame - loadFrame : 0;
        const refFrame = s.lastFeedbackGpuFrame;
        const lastUsed = s.pageLastUsedFrame[e.pageId];
        const age = refFrame > lastUsed ? refFrame - lastUsed : 0;
        const fromPrevCam =
          this.lastCameraChangeFrame > 0 &&
          loadFrame <= this.lastCameraChangeFrame &&
          lastUsed <= prevLastUsedMax;
        if ((currentFrame > 16 && loadAge < (fromPrevCam ? prevAdmitLoad : curAdmitLoad)) || age < (fromPrevCam ? prevAdmitAge : curAdmitAge)) {
          dag.markHotPageBypassAncestors(e.pageId);
        }
      }
    }

    for (let i = 0; i < entryLen; i++) {
      const e = this.entries[i];
      if (!e || e.pinned) continue;
      const s = e.slice;
      if (s.isProtected(e.pageId)) continue;

      const loadFrame = s.pageLoadFrame[e.pageId];
      const loadAge = currentFrame > loadFrame ? currentFrame - loadFrame : 0;

      const refFrame = s.lastFeedbackGpuFrame;
      const lastUsed = s.pageLastUsedFrame[e.pageId];
      const age = refFrame > lastUsed ? refFrame - lastUsed : 0;
      const evictNow = s.pageReadyChildren[e.pageId] === 0;
      const fromPrevCam =
        this.lastCameraChangeFrame > 0 &&
        loadFrame <= this.lastCameraChangeFrame &&
        lastUsed <= prevLastUsedMax;
      const minStaleAge = fromPrevCam ? prevAdmitAge : curAdmitAge;
      const minLoadAge = fromPrevCam ? prevAdmitLoad : curAdmitLoad;
      // Camera-cut teleports unlock off-screen previous-viewpoint pages on Frame 1 (age>=1, loadAge>=1),
      // while smooth flight retains conservative +1 hysteresis for 0 drops!
      if (age >= minStaleAge) {
        if (currentFrame > 16 && loadAge < minLoadAge) {
          if ((fromPrevCam || (lastUsed > 0 && age > 0)) && (evictNow || s.pageLod[e.pageId] <= 2)) {
            hasCooldown = true;
          }
          continue;
        }
        if (!fromPrevCam && !s.dag.hasAnyReadyGroup(e.pageId)) continue;
        if (evictNow) {
          if (anyBypassActive && s.dag.isProtectingHotBypass(e.pageId)) continue;
          this.staleMark[e.id] = 1;
          peelQueue.push(e);
        } else if (fromPrevCam && s.pageLod[e.pageId] <= 2) {
          if (anyBypassActive && s.dag.isProtectingHotBypass(e.pageId)) continue;
          // Peel localized stale parent subtrees (LOD 1..2) left over from a PREVIOUS camera viewpoint
          // in 1 wave while preserving coarse LOD >= 3 revisit cache & guaranteeing 0 drops!
          this.staleMark[e.id] = 2;
          hasStaleParent = true;
        }
      } else if (evictNow && !admitSettled && loadAge >= 10 && s.pageLod[e.pageId] === 0) {
        if (anyBypassActive && s.dag.isProtectingHotBypass(e.pageId)) continue;
        // Zero-GC packed Float64 key: prio(28) * 256 + blocks(8) -> native V8 C++ sort!
        activePacked[activeCount++] = s.pagePriority[e.pageId] * 256 + (e.numBlocks & 255);
      } else if ((fromPrevCam || (lastUsed > 0 && age > 0)) && (evictNow || s.pageLod[e.pageId] <= 2)) {
        hasCooldown = true;
      }
    }
    this.lastHasCooldownVictims = hasCooldown;

    // Zero-GC bottom-up topological peel over stale off-screen DAG subtrees so tight-pool
    // teleports admit the full evictable subtree in 1 wave instead of peeling 1 LOD/RTT!
    if (hasStaleParent && peelQueue.length > 0) {
      let pGen = ++this.admitPeelGen;
      if (pGen >= 0x7fffffff) {
        for (let si = 0; si < this.slices.length; si++) {
          this.slices[si].peelPageGen.fill(0);
        }
        this.admitPeelGen = 1;
        pGen = 1;
      }
      const mark = this.staleMark;
      let head = 0;
      while (head < peelQueue.length) {
        const e = peelQueue[head++];
        const s = e.slice;
        const dag = s.dag;
        const pRem = s.peelPageRem;
        const pPGen = s.peelPageGen;
        const gReady = s.groupReady;
        const pReadyCh = s.pageReadyChildren;
        const gPageIds = s.groupPageIds;
        const pgOff = dag.pageGroupOff;
        const pgFlat = dag.pageGroupFlat;
        const pOff = dag.parentOff;
        const pFlat = dag.parentFlat;
        const pToE = s.pageToEntry;
        const gs = pgOff[e.pageId];
        const ge = pgOff[e.pageId + 1];
        for (let i = gs; i < ge; i++) {
          const gid = pgFlat[i];
          if (gReady[gid] !== 1) continue;
          const ps = pOff[gid];
          const peEnd = pOff[gid + 1];
          for (let k = ps; k < peEnd; k++) {
            const ppid = gPageIds[pFlat[k]];
            const pe = pToE[ppid];
            if (!pe || mark[pe.id] !== 2) continue;
            let rem = pPGen[ppid] === pGen ? pRem[ppid] : pReadyCh[ppid];
            if (rem > 0) {
              rem--;
              pPGen[ppid] = pGen;
              pRem[ppid] = rem;
              if (rem === 0) {
                mark[pe.id] = 1;
                peelQueue.push(pe);
              }
            }
          }
        }
      }
    }
    peelQueue.length = 0;

    // Exact Contiguous Span Admission splitting O(1) exact-4-block holes from >4-block spans!
    // Jumps by entry.numBlocks (~4x fewer iterations than 1-block scan!)
    const owners = this.blockOwner;
    const total = this.totalBlocks;
    const mark = this.staleMark;
    const entries = this.entries;
    let run = 0;
    for (let i = 0; i < total; ) {
      const o = owners[i];
      if (o === -1) {
        run++;
        i++;
      } else {
        const nb = entries[o]!.numBlocks;
        if (mark[o] === 1) {
          run += nb;
        } else if (run > 0) {
          if (run === 4) this.admitBaseExact4++;
          else if (run > 4) this.admitBaseLargeSpans.push(run);
          run = 0;
        }
        i += nb;
      }
    }
    if (run === 4) this.admitBaseExact4++;
    else if (run > 4) this.admitBaseLargeSpans.push(run);
    this.admitActiveCount = activeCount;
    this.admitActiveSorted = activeCount <= 1;

    this.admitCacheVersion = this.mutationVersion;
    this.admitCacheFrame = currentFrame;
    this.admitCacheSettled = admitSettled;
  }

  private ensureAdmitActiveSorted(): void {
    if (!this.admitActiveSorted) {
      this.admitActiveSorted = true;
      if (this.admitActiveCount > 1) {
        this.admitActivePacked.subarray(0, this.admitActiveCount).sort();
      }
    }
  }

  private computeGlobalCommittedBlocks(slice: SharedGpuPagePoolSlice, alreadyCommittedPages: number): number {
    let globalCommittedBlocks = slice.inFlightReadyBlocksProvider
      ? slice.inFlightReadyBlocksProvider()
      : alreadyCommittedPages * slice.avgBlocksPerPage;
    for (let i = 0; i < this.slices.length; i++) {
      const s = this.slices[i];
      if (s === slice) continue;
      globalCommittedBlocks += s.committedBlocksProvider
        ? s.committedBlocksProvider()
        : s.lastCommittedPages * s.avgBlocksPerPage;
    }
    return globalCommittedBlocks;
  }

  /**
   * Zero-GC packed Float64Array admission filter (keys sorted ascending; iterated descending!):
   * Avoids per-candidate objects, JS sort comparators, and Set allocations on every feedback frame!
   */
  filterAdmissiblePackedForSlice(
    slice: SharedGpuPagePoolSlice,
    packedKeysAsc: Float64Array,
    count: number,
    alreadyCommittedPages: number,
    currentFrame: number,
    outAdmitStamp: Uint32Array,
    outAdmitGen: number
  ): void {
    this.observeFrame(currentFrame);
    slice.lastCommittedPages = alreadyCommittedPages;
    if (count === 0) return;

    const admitSettled = currentFrame - this.lastCameraChangeFrame > 52;
    const globalCommittedBlocks = this.computeGlobalCommittedBlocks(slice, alreadyCommittedPages);
    const pBlocks = slice.pageBlocks;

    if (this.totalEvictions === 0) {
      let totalCandBlocks = 0;
      for (let i = count - 1; i >= 0; i--) {
        const k = packedKeysAsc[i];
        const prio = Math.floor(k * (1 / 1048576));
        const pid = 65535 - ((k - prio * 1048576) & 0xffff);
        totalCandBlocks += pBlocks[pid];
      }
      if (this.freeBlocks >= Math.round(globalCommittedBlocks) + totalCandBlocks + 512) {
        const ep = this.cameraEpoch;
        const evEp = slice.evictedAtCameraEpoch;
        for (let i = count - 1; i >= 0; i--) {
          const k = packedKeysAsc[i];
          const prio = Math.floor(k * (1 / 1048576));
          const pid = 65535 - ((k - prio * 1048576) & 0xffff);
          if (evEp[pid] !== ep) {
            outAdmitStamp[pid] = outAdmitGen;
          }
        }
        return;
      }
    }

    this.ensureAdmissionCache(slice, currentFrame, admitSettled);

    let exact4 = this.admitBaseExact4;
    const largeSpans = this.admitWorkLargeSpans;
    const baseLarge = this.admitBaseLargeSpans;
    largeSpans.length = baseLarge.length;
    for (let i = 0; i < baseLarge.length; i++) {
      largeSpans[i] = baseLarge[i];
    }

    const effectiveFree = this.freeBlocks - globalCommittedBlocks;
    const safetyMargin = effectiveFree < 128 ? 64 : 16;
    let remCommit = Math.round(globalCommittedBlocks) + safetyMargin;

    // Consume exact-4 blocks first (O(1) arithmetic), then >4-block spans
    if (exact4 > 0 && remCommit > 0) {
      const take4 = Math.min(exact4, Math.ceil(remCommit / 4));
      exact4 -= take4;
      remCommit = Math.max(0, remCommit - take4 * 4);
    }
    for (let i = 0; i < largeSpans.length && remCommit > 0; i++) {
      const take = Math.min(largeSpans[i], remCommit);
      largeSpans[i] -= take;
      remCommit -= take;
      if (largeSpans[i] === 4) {
        exact4++;
        largeSpans[i] = 0;
      } else if (largeSpans[i] < 4) {
        largeSpans[i] = 0;
      }
    }

    const activePacked = this.admitActivePacked;
    const activeCount = this.admitActiveCount;
    let activeStart = 0;
    if (remCommit > 0 && activeCount > 0) {
      this.ensureAdmitActiveSorted();
      while (remCommit > 0 && activeStart < activeCount) {
        const pk = activePacked[activeStart];
        const avPrio = Math.floor(pk * (1 / 256));
        remCommit -= pk - avPrio * 256;
        activeStart++;
      }
    }
    const useActive = !admitSettled && activeStart < activeCount;
    let activeBitsReady = false;
    let activeCursor = activeStart;

    const takeSpan = (needB: number): boolean => {
      if (needB === 4 && exact4 > 0) {
        exact4--;
        return true;
      }
      let bestIdx = -1;
      let bestLen = 0x7fffffff;
      for (let j = 0; j < largeSpans.length; j++) {
        const len = largeSpans[j];
        if (len >= needB && len < bestLen) {
          bestLen = len;
          bestIdx = j;
          if (len === needB) break;
        }
      }
      if (bestIdx < 0) return false;
      const rem = largeSpans[bestIdx] - needB;
      if (rem === 4) {
        exact4++;
        largeSpans[bestIdx] = 0;
      } else {
        largeSpans[bestIdx] = rem < 4 ? 0 : rem;
      }
      return true;
    };

    const ep = this.cameraEpoch;
    const evEp = slice.evictedAtCameraEpoch;
    for (let i = count - 1; i >= 0; i--) {
      const k = packedKeysAsc[i];
      const prio = Math.floor(k * (1 / 1048576));
      const pid = 65535 - ((k - prio * 1048576) & 0xffff);
      if (evEp[pid] === ep) continue;
      const needB = pBlocks[pid];
      if (takeSpan(needB)) {
        outAdmitStamp[pid] = outAdmitGen;
      } else if (useActive) {
        if (!activeBitsReady) {
          this.ensureAdmitActiveSorted();
          if (this.admitActiveUsedBits.length < activeCount) {
            this.admitActiveUsedBits = new Uint8Array(Math.max(activeCount * 2, 1024));
          } else {
            this.admitActiveUsedBits.fill(0, activeStart, activeCount);
          }
          activeBitsReady = true;
        }
        const activeUsedBits = this.admitActiveUsedBits;
        while (activeCursor < activeCount && activeUsedBits[activeCursor]) activeCursor++;
        for (let a = activeCursor; a < activeCount; a++) {
          if (activeUsedBits[a]) continue;
          const pk = activePacked[a];
          const avPrio = Math.floor(pk * (1 / 256));
          if (prio <= avPrio * 3.5) break;
          const avBlocks = pk - avPrio * 256;
          if (avBlocks >= needB) {
            activeUsedBits[a] = 1;
            outAdmitStamp[pid] = outAdmitGen;
            break;
          }
        }
      }
    }
  }

  /**
   * Global cross-asset exact-capacity admission filter so 14 slices share ONE pool budget
   * without double-booking or prematurely starving hero assets while siblings sit empty!
   */
  filterAdmissibleForSlice(
    slice: SharedGpuPagePoolSlice,
    candidates: Array<{ pageId: number; lod: number; prio: number }>,
    alreadyCommittedPages: number,
    currentFrame: number,
    protectedResidentPages?: Set<number>
  ): Set<number> {
    this.observeFrame(currentFrame);
    slice.lastProtectedPages = protectedResidentPages;
    slice.lastCommittedPages = alreadyCommittedPages;

    const allowed = new Set<number>();
    if (candidates.length === 0) return allowed;

    const admitSettled = currentFrame - this.lastCameraChangeFrame > 52;
    const globalCommittedBlocks = this.computeGlobalCommittedBlocks(slice, alreadyCommittedPages);

    if (this.totalEvictions === 0) {
      let totalCandBlocks = 0;
      const pBlocks = slice.pageBlocks;
      for (let i = 0; i < candidates.length; i++) {
        totalCandBlocks += pBlocks[candidates[i].pageId];
      }
      if (this.freeBlocks >= Math.round(globalCommittedBlocks) + totalCandBlocks + 512) {
        for (let i = 0; i < candidates.length; i++) {
          const pid = candidates[i].pageId;
          if (slice.evictedAtCameraEpoch[pid] !== this.cameraEpoch) {
            allowed.add(pid);
          }
        }
        return allowed;
      }
    }

    this.ensureAdmissionCache(slice, currentFrame, admitSettled, protectedResidentPages);

    let exact4 = this.admitBaseExact4;
    const largeSpans = this.admitWorkLargeSpans;
    const baseLarge = this.admitBaseLargeSpans;
    largeSpans.length = baseLarge.length;
    for (let i = 0; i < baseLarge.length; i++) {
      largeSpans[i] = baseLarge[i];
    }

    const effectiveFree = this.freeBlocks - globalCommittedBlocks;
    const safetyMargin = effectiveFree < 128 ? 64 : 16;
    let remCommit = Math.round(globalCommittedBlocks) + safetyMargin;
    if (exact4 > 0 && remCommit > 0) {
      const take4 = Math.min(exact4, Math.ceil(remCommit / 4));
      exact4 -= take4;
      remCommit = Math.max(0, remCommit - take4 * 4);
    }
    for (let i = 0; i < largeSpans.length && remCommit > 0; i++) {
      const take = Math.min(largeSpans[i], remCommit);
      largeSpans[i] -= take;
      remCommit -= take;
      if (largeSpans[i] === 4) {
        exact4++;
        largeSpans[i] = 0;
      } else if (largeSpans[i] < 4) {
        largeSpans[i] = 0;
      }
    }

    const activePacked = this.admitActivePacked;
    const activeCount = this.admitActiveCount;
    let activeStart = 0;
    if (remCommit > 0 && activeCount > 0) {
      this.ensureAdmitActiveSorted();
      while (remCommit > 0 && activeStart < activeCount) {
        const pk = activePacked[activeStart];
        const avPrio = Math.floor(pk * (1 / 256));
        remCommit -= pk - avPrio * 256;
        activeStart++;
      }
    }
    const useActive = !admitSettled && activeStart < activeCount;
    let activeBitsReady = false;
    let activeCursor = activeStart;

    const takeSpan = (needB: number): boolean => {
      if (needB === 4 && exact4 > 0) {
        exact4--;
        return true;
      }
      let bestIdx = -1;
      let bestLen = 0x7fffffff;
      for (let j = 0; j < largeSpans.length; j++) {
        const len = largeSpans[j];
        if (len >= needB && len < bestLen) {
          bestLen = len;
          bestIdx = j;
          if (len === needB) break;
        }
      }
      if (bestIdx < 0) return false;
      const rem = largeSpans[bestIdx] - needB;
      if (rem === 4) {
        exact4++;
        largeSpans[bestIdx] = 0;
      } else {
        largeSpans[bestIdx] = rem < 4 ? 0 : rem;
      }
      return true;
    };

    const pBlocks = slice.pageBlocks;
    for (let i = 0; i < candidates.length; i++) {
      const c = candidates[i];
      if (slice.evictedAtCameraEpoch[c.pageId] === this.cameraEpoch) {
        continue;
      }
      const needB = pBlocks[c.pageId];
      if (takeSpan(needB)) {
        allowed.add(c.pageId);
      } else if (useActive) {
        if (!activeBitsReady) {
          this.ensureAdmitActiveSorted();
          if (this.admitActiveUsedBits.length < activeCount) {
            this.admitActiveUsedBits = new Uint8Array(Math.max(activeCount * 2, 1024));
          } else {
            this.admitActiveUsedBits.fill(0, activeStart, activeCount);
          }
          activeBitsReady = true;
        }
        const activeUsedBits = this.admitActiveUsedBits;
        while (activeCursor < activeCount && activeUsedBits[activeCursor]) activeCursor++;
        for (let k = activeCursor; k < activeCount; k++) {
          if (activeUsedBits[k]) continue;
          const pk = activePacked[k];
          const avPrio = Math.floor(pk * (1 / 256));
          if (c.prio <= avPrio * 3.5) break;
          const avBlocks = pk - avPrio * 256;
          if (avBlocks >= needB) {
            activeUsedBits[k] = 1;
            allowed.add(c.pageId);
            break;
          }
        }
      }
    }

    return allowed;
  }

  hasEvictableCapacity(needBlocks: number, incomingPrio: number): boolean {
    let avail = this.freeBlocks;
    for (let i = 0; i < this.entries.length; i++) {
      const e = this.entries[i];
      if (!e || e.pinned) continue;
      const s = e.slice;
      if (!s.isPageEvictable(e.pageId)) continue;
      const refFrame = s.lastFeedbackGpuFrame;
      const lastUsed = s.pageLastUsedFrame[e.pageId];
      const age = refFrame > lastUsed ? refFrame - lastUsed : 0;
      if (age >= 3 || incomingPrio > s.pagePriority[e.pageId] * 3.0) {
        avail += e.numBlocks;
        if (avail >= needBlocks) return true;
      }
    }
    return false;
  }

  flushAllDirtyTables(uploadLoadFrames = true): number {
    let bytes = 0;
    for (let i = 0; i < this.slices.length; i++) {
      bytes += this.slices[i].flushDirtyTables(uploadLoadFrames);
    }
    return bytes;
  }

  resetAllToRootOnly(): void {
    this.cameraEpoch++;
    this.lastCameraChangeFrame = 0;
    this.lastObservedFrame = 0;
    this.mutationVersion++;
    for (let i = 0; i < this.slices.length; i++) {
      this.slices[i].resetToRootOnly();
    }
    this.totalEvictions = 0;
  }

  getArenaStats() {
    return {
      residentPages: this.residentPages,
      maxSlots: Math.floor(this.totalBlocks / 4), // equivalent 16 KB slot count for HUD bar
      residentGeometryBytes: this.residentGeometryBytes,
      poolAllocatedBytes: this.budgetBytes,
      totalEvictions: this.totalEvictions,
      totalInstalls: this.totalInstalls,
      freeBlocks: this.freeBlocks,
      totalBlocks: this.totalBlocks,
    };
  }

  destroy(): void {
    for (let i = 0; i < this.slices.length; i++) {
      this.slices[i].destroySliceBuffers();
    }
    this.slices.length = 0;
    this.sharedPoolBuffer.destroy();
    this.mappedStaging.destroy();
    this.fallbackStaging?.destroy();
    this.mappedView = null;
  }
}

/**
 * Per-asset virtual page table & watertight group DAG backed by a SharedGpuPageArena!
 * Implements `IPagePool` so `StreamingManager` and `VirtualMeshSceneRenderer` work identically.
 */
export class SharedGpuPagePoolSlice implements IPagePool {
  readonly arena: SharedGpuPageArena;
  readonly device: GPUDevice;
  readonly meta: VgmMetadata;
  readonly maxPageBytes: number;
  readonly pageStrideWords = SHARED_BLOCK_WORDS;
  readonly maxSlots: number;
  readonly budgetBytes: number;
  readonly groupBitsWordOffset: number;
  readonly groupBitWordsCount: number;
  readonly avgBlocksPerPage: number;
  readonly pageBlocks: Uint16Array;

  readonly pagePoolBuffer: GPUBuffer;
  readonly pageTableBuffer: GPUBuffer;
  readonly pageTableWordOffset: number;
  readonly pageTableByteSize: number;
  private readonly ownsPageTableBuffer: boolean;
  readonly pageLoadFramesBuffer: GPUBuffer;

  readonly pageToEntry: Array<ResidentEntry | null>;
  readonly pageLastUsedFrame: Uint32Array;
  readonly pageLoadFrame: Uint32Array;
  readonly pagePriority: Uint32Array;
  readonly pinned: Uint8Array;
  readonly evictedAtCameraEpoch: Uint32Array;
  readonly pageLod: Uint8Array;
  readonly pageReadyChildren: Uint32Array;
  readonly peelPageRem: Uint32Array;
  readonly peelPageGen: Uint32Array;
  readonly groupPageIds: Uint32Array;

  readonly dag: DagResidencyState;
  readonly groupReady: Uint8Array;
  readonly groupReadyChildren: Uint32Array;
  readonly tightPoolSettleFrames = 4;
  readonly pageTableCombinedCpu: Uint32Array;
  readonly groupBitWords: Uint32Array;

  lastFeedbackGpuFrame = 0;
  lastProtectedPages?: Set<number>;
  protectedStampArr: Uint32Array | null = null;
  protectedStampGen = 0;
  lastCommittedPages = 0;
  committedBlocksProvider: (() => number) | null = null;
  inFlightReadyBlocksProvider: (() => number) | null = null;

  private residentPageCount = 0;
  private residentGeometryBytes = 0;
  private totalEvictions = 0;
  private totalInstalls = 0;

  // O(1) dirty range tracking -> 1 single writeBuffer IPC per dirty slice instead of 30+ scattered runs!
  private dirtyTableMinWord = 0x7fffffff;
  private dirtyTableMaxWord = -1;
  private dirtyLoadMin = 0x7fffffff;
  private dirtyLoadMax = -1;
  private newlyInstalledPagesScratch: number[] = [];

  constructor(arena: SharedGpuPageArena, meta: VgmMetadata, ptBacking?: UnifiedPageTableBacking) {
    this.arena = arena;
    this.device = arena.device;
    this.meta = meta;
    this.maxPageBytes = meta.header.maxPageBytes;
    this.maxSlots = meta.header.totalPages;
    this.budgetBytes = arena.budgetBytes;
    this.pagePoolBuffer = arena.sharedPoolBuffer;

    const totalPages = meta.header.totalPages;
    const totalGroups = meta.header.totalGroups;
    this.groupBitsWordOffset = totalPages;
    this.groupBitWordsCount = Math.max(1, Math.ceil(totalGroups / 16));

    this.pageBlocks = new Uint16Array(totalPages);
    this.pageLod = new Uint8Array(totalPages);
    let sumBlocks = 0;
    for (let p = 0; p < totalPages; p++) {
      const rb = Math.max(1, Math.ceil(meta.pages[p].decodedByteSize / SHARED_BLOCK_BYTES));
      const b = rb <= 4 ? 4 : rb;
      this.pageBlocks[p] = b;
      this.pageLod[p] = meta.pages[p].lodLevel & 0xff;
      sumBlocks += b;
    }
    this.avgBlocksPerPage = totalPages > 0 ? sumBlocks / totalPages : 4;

    this.pageToEntry = new Array<ResidentEntry | null>(totalPages).fill(null);
    this.pageLastUsedFrame = new Uint32Array(totalPages);
    this.pageLoadFrame = new Uint32Array(totalPages);
    this.pagePriority = new Uint32Array(totalPages);
    this.pinned = new Uint8Array(totalPages);
    this.evictedAtCameraEpoch = new Uint32Array(totalPages);
    this.peelPageRem = new Uint32Array(totalPages);
    this.peelPageGen = new Uint32Array(totalPages);

    const combinedTableWords = totalPages + this.groupBitWordsCount;
    this.pageTableCombinedCpu = new Uint32Array(combinedTableWords);
    this.pageTableCombinedCpu.fill(PAGE_NOT_RESIDENT, 0, totalPages);
    this.groupBitWords = this.pageTableCombinedCpu.subarray(this.groupBitsWordOffset);

    this.dag = new DagResidencyState(meta, this.groupBitWords, (wordIdx) => {
      const combinedIdx = this.groupBitsWordOffset + wordIdx;
      if (combinedIdx < this.dirtyTableMinWord) this.dirtyTableMinWord = combinedIdx;
      if (combinedIdx > this.dirtyTableMaxWord) this.dirtyTableMaxWord = combinedIdx;
    });
    this.groupReady = this.dag.groupReady;
    this.groupReadyChildren = this.dag.groupReadyChildren;
    this.pageReadyChildren = this.dag.pageReadyChildren;
    this.groupPageIds = this.dag.groupPageIds;

    this.pageTableByteSize = combinedTableWords * 4;
    if (ptBacking) {
      this.pageTableBuffer = ptBacking.buffer;
      this.pageTableWordOffset = ptBacking.wordOffset;
      this.ownsPageTableBuffer = false;
    } else {
      this.pageTableBuffer = this.device.createBuffer({
        label: `vgm-shared-pt-${meta.assetId}`,
        size: this.pageTableByteSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.pageTableWordOffset = 0;
      this.ownsPageTableBuffer = true;
    }
    this.pageLoadFramesBuffer = this.device.createBuffer({
      label: `vgm-shared-plf-${meta.assetId}`,
      size: Math.max(4, totalPages * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.device.queue.writeBuffer(
      this.pageTableBuffer,
      this.pageTableWordOffset * 4,
      this.pageTableCombinedCpu.buffer as ArrayBuffer
    );

    // Pin & install root page(s) immediately
    const rootBatch: Array<{ pageId: number; payload: Uint8Array; priority: number }> = [];
    for (let r = 0; r < meta.header.rootPageCount; r++) {
      const payload = meta.rootPagesData.get(r);
      if (payload) {
        rootBatch.push({ pageId: r, payload, priority: 0xffffffff });
      }
    }
    if (rootBatch.length > 0) {
      this.installPagesBatch(rootBatch, 0, true);
    }
  }

  isResident(pageId: number): boolean {
    return pageId >= 0 && pageId < this.pageToEntry.length && this.pageToEntry[pageId] !== null;
  }

  isGroupReady(groupId: number): boolean {
    return groupId >= 0 && groupId < this.groupReady.length && this.groupReady[groupId] === 1;
  }

  hasBypassGroups(): boolean {
    return this.dag.activeBypassCount > 0;
  }

  wasEvictedInCurrentEpoch(pageId: number): boolean {
    return this.evictedAtCameraEpoch[pageId] === this.arena.cameraEpoch;
  }

  isPageEvictable(pid: number): boolean {
    return this.pinned[pid] === 0 && this.pageReadyChildren[pid] === 0;
  }

  notifyCameraOrLodChanged(currentFrame?: number, isCameraCut = false): void {
    if (currentFrame !== undefined) this.arena.observeFrame(currentFrame);
    this.arena.notifyCameraOrLodChanged(isCameraCut);
  }

  hasFreeSlots(): boolean {
    return this.arena.freeBlocks >= 4;
  }

  hasPendingCooldownVictims(): boolean {
    return this.arena.lastHasCooldownVictims;
  }

  private markPageDirty(pid: number, blockWord: number): void {
    this.pageTableCombinedCpu[pid] = blockWord;
    if (pid < this.dirtyTableMinWord) this.dirtyTableMinWord = pid;
    if (pid > this.dirtyTableMaxWord) this.dirtyTableMaxWord = pid;
    if (pid < this.dirtyLoadMin) this.dirtyLoadMin = pid;
    if (pid > this.dirtyLoadMax) this.dirtyLoadMax = pid;
  }

  onGlobalEvict(entry: ResidentEntry, cameraEpoch: number): void {
    const pid = entry.pageId;
    this.pageToEntry[pid] = null;
    this.dag.onPageEvicted(
      pid,
      (p) => this.pageToEntry[p] !== null,
      (ppid) => {
        if (this.pinned[ppid] === 0) {
          const pe = this.pageToEntry[ppid];
          if (pe && !pe.pinned) {
            this.arena.onParentBecameEvictable(pe);
          }
        }
      }
    );
    this.pageLastUsedFrame[pid] = 0;
    this.pageLoadFrame[pid] = 0;
    this.pagePriority[pid] = 0;
    this.evictedAtCameraEpoch[pid] = cameraEpoch;
    this.residentPageCount--;
    this.residentGeometryBytes -= entry.byteSize;
    this.totalEvictions++;
    this.markPageDirty(pid, PAGE_NOT_RESIDENT);
  }

  observeFeedbackFrameOnly(feedbackFrame: number): void {
    this.arena.observeFrame(feedbackFrame);
    if (feedbackFrame > this.lastFeedbackGpuFrame) {
      this.lastFeedbackGpuFrame = feedbackFrame;
      this.arena.invalidateAdmissionCache();
    }
  }

  updateLastUsedFromGpu(gpuLastUsed: Uint32Array, feedbackFrame: number): void {
    this.arena.observeFrame(feedbackFrame);
    let changed = feedbackFrame > this.lastFeedbackGpuFrame;
    this.lastFeedbackGpuFrame = Math.max(this.lastFeedbackGpuFrame, feedbackFrame);
    const n = Math.min(gpuLastUsed.length, this.pageLastUsedFrame.length);
    for (let i = 0; i < n; i++) {
      const f = gpuLastUsed[i];
      if (f > this.pageLastUsedFrame[i]) {
        this.pageLastUsedFrame[i] = f;
        changed = true;
      }
    }
    if (changed) {
      this.arena.invalidateAdmissionCache();
    }
  }

  canAccommodate(incomingPageId: number, incomingPrio: number): boolean {
    const rawB = Math.max(1, Math.ceil(this.meta.pages[incomingPageId].decodedByteSize / SHARED_BLOCK_BYTES));
    const needB = rawB <= 4 ? 4 : rawB;
    if (this.evictedAtCameraEpoch[incomingPageId] === this.arena.cameraEpoch) return false;
    if (this.arena.freeBlocks >= needB) return true;
    return this.arena.hasEvictableCapacity(needB, incomingPrio);
  }

  setProtectedStamp(stamp: Uint32Array | null, gen: number): void {
    if (stamp === null && this.protectedStampArr === null && this.lastProtectedPages === undefined) {
      return;
    }
    this.protectedStampArr = stamp;
    this.protectedStampGen = gen;
    this.lastProtectedPages = undefined;
    this.arena.invalidateAdmissionCache();
  }

  isProtected(pid: number): boolean {
    if (this.protectedStampArr !== null) {
      return this.protectedStampArr[pid] === this.protectedStampGen;
    }
    return this.lastProtectedPages?.has(pid) ?? false;
  }

  filterAdmissiblePacked(
    packedKeysAsc: Float64Array,
    count: number,
    alreadyCommittedCount: number,
    currentFrame: number,
    outAdmitStamp: Uint32Array,
    outAdmitGen: number
  ): void {
    this.arena.filterAdmissiblePackedForSlice(
      this,
      packedKeysAsc,
      count,
      alreadyCommittedCount,
      currentFrame,
      outAdmitStamp,
      outAdmitGen
    );
  }

  filterAdmissibleCandidates(
    candidates: Array<{ pageId: number; lod: number; prio: number }>,
    alreadyCommittedCount: number,
    currentFrame: number,
    protectedResidentPages?: Set<number>
  ): Set<number> {
    return this.arena.filterAdmissibleForSlice(
      this,
      candidates,
      alreadyCommittedCount,
      currentFrame,
      protectedResidentPages
    );
  }

  stampRejectedEpoch(pageId: number): void {
    if (pageId >= 0 && pageId < this.evictedAtCameraEpoch.length) {
      this.evictedAtCameraEpoch[pageId] = this.arena.cameraEpoch;
    }
  }

  installPagesBatch(
    batch: Array<{ pageId: number; payload: Uint8Array; priority: number }>,
    currentFrame: number,
    pin = false,
    protectedResidentPages?: Set<number>,
    stampRejectedEpoch = true
  ): PoolUploadStats {
    this.arena.observeFrame(currentFrame);
    if (protectedResidentPages) {
      this.lastProtectedPages = protectedResidentPages;
    }
    if (batch.length === 0) {
      return { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0, pagesRejected: 0 };
    }

    let bytesUploaded = 0;
    let pagesInstalled = 0;
    let pagesEvicted = 0;
    let pagesRejected = 0;
    let rejectedPageIds: number[] | undefined;
    const newlyInstalledPages = this.newlyInstalledPagesScratch;
    newlyInstalledPages.length = 0;
    // Exact per-block-size failure memo so a failed 5-block alloc NEVER falsely rejects a 4-block page!
    let failedPrioByBlocks: Map<number, number> | null = null;

    for (let i = 0; i < batch.length; i++) {
      const item = batch[i];
      const pid = item.pageId;
      if (this.isResident(pid)) {
        if (pin) {
          this.pinned[pid] = 1;
          const ex = this.pageToEntry[pid];
          if (ex) ex.pinned = true;
        }
        continue;
      }

      const byteLen = item.payload.byteLength;
      const rawBlocks = Math.max(1, Math.ceil(byteLen / SHARED_BLOCK_BYTES));
      const needBlocks = rawBlocks <= 4 ? 4 : rawBlocks;

      let alloc: { entry: ResidentEntry | null; evictedCount: number };
      const prevFailPrio = failedPrioByBlocks?.get(needBlocks) ?? -1;
      if (prevFailPrio >= 0 && item.priority <= prevFailPrio) {
        alloc = { entry: null, evictedCount: 0 };
      } else {
        alloc = this.arena.allocateBlocksFor(
          this,
          pid,
          byteLen,
          item.priority,
          currentFrame,
          pin,
          protectedResidentPages
        );
      }
      pagesEvicted += alloc.evictedCount;

      if (!alloc.entry) {
        if (!failedPrioByBlocks) failedPrioByBlocks = new Map();
        const curMax = failedPrioByBlocks.get(needBlocks) ?? 0;
        if (item.priority > curMax) failedPrioByBlocks.set(needBlocks, item.priority);
        if (stampRejectedEpoch) {
          this.evictedAtCameraEpoch[pid] = this.arena.cameraEpoch;
        }
        pagesRejected++;
        if (!rejectedPageIds) rejectedPageIds = [];
        rejectedPageIds.push(pid);
        continue;
      }

      const entry = alloc.entry;
      const opportunistic = !pin && item.priority <= 0;
      this.pageToEntry[pid] = entry;
      this.pinned[pid] = pin ? 1 : 0;
      this.pageLastUsedFrame[pid] = opportunistic ? 0 : Math.max(currentFrame, this.lastFeedbackGpuFrame);
      this.pageLoadFrame[pid] = opportunistic ? 0 : currentFrame;
      this.pagePriority[pid] = opportunistic ? 0 : Math.min(0x7fffffff, Math.max(1, item.priority));
      this.residentPageCount++;
      this.residentGeometryBytes += byteLen;
      this.totalInstalls++;
      this.markPageDirty(pid, entry.startBlock);

      // Adjacent pages can share a GPU copy when the arena finishes the batch.
      const dstByteOff = entry.startBlock * SHARED_BLOCK_BYTES;
      const alignedBytes = (byteLen + 3) & ~3;
      this.arena.stagePageUpload(dstByteOff, item.payload, alignedBytes);
      bytesUploaded += alignedBytes;
      pagesInstalled++;
      newlyInstalledPages.push(pid);
    }

    if (newlyInstalledPages.length > 0) {
      this.dag.onPagesInstalled(newlyInstalledPages, (p) => this.pageToEntry[p] !== null);
      newlyInstalledPages.length = 0;
    }

    // When inside a multi-asset frame batch, defer dirty table flushing to ONE endInstallBatch() call!
    if (!this.arena.isInInstallBatch()) {
      bytesUploaded += this.arena.flushAllDirtyTables();
    }

    return { bytesUploaded, pagesInstalled, pagesEvicted, pagesRejected, rejectedPageIds };
  }

  flushDirtyTables(uploadLoadFrames = true): number {
    let bytesUploaded = 0;
    if (this.dirtyTableMinWord <= this.dirtyTableMaxWord) {
      const startW = this.dirtyTableMinWord;
      const countW = this.dirtyTableMaxWord - startW + 1;
      this.device.queue.writeBuffer(
        this.pageTableBuffer,
        (this.pageTableWordOffset + startW) * 4,
        this.pageTableCombinedCpu.buffer as ArrayBuffer,
        startW * 4,
        countW * 4
      );
      bytesUploaded += countW * 4;
      this.dirtyTableMinWord = 0x7fffffff;
      this.dirtyTableMaxWord = -1;
    }
    if (uploadLoadFrames && this.dirtyLoadMin <= this.dirtyLoadMax) {
      const startP = this.dirtyLoadMin;
      const countP = this.dirtyLoadMax - startP + 1;
      this.device.queue.writeBuffer(
        this.pageLoadFramesBuffer,
        startP * 4,
        this.pageLoadFrame.buffer as ArrayBuffer,
        startP * 4,
        countP * 4
      );
      bytesUploaded += countP * 4;
      this.dirtyLoadMin = 0x7fffffff;
      this.dirtyLoadMax = -1;
    }
    return bytesUploaded;
  }

  resetToRootOnly(): void {
    const totalPages = this.meta.header.totalPages;
    this.lastFeedbackGpuFrame = 0;
    this.lastCommittedPages = 0;
    this.evictedAtCameraEpoch.fill(0);

    for (let pid = 0; pid < totalPages; pid++) {
      if (this.pinned[pid]) continue;
      const e = this.pageToEntry[pid];
      if (e) {
        this.pageToEntry[pid] = null;
        this.arena.releaseEntry(e, false);
        this.residentPageCount--;
        this.residentGeometryBytes -= e.byteSize;
      }
      this.pageLastUsedFrame[pid] = 0;
      this.pageLoadFrame[pid] = 0;
      this.pagePriority[pid] = 0;
    }
    this.totalEvictions = 0;
    this.totalInstalls = this.residentPageCount;

    const rootPageIds: number[] = [];
    for (let r = 0; r < this.meta.header.rootPageCount; r++) rootPageIds.push(r);
    this.dag.reset(rootPageIds, (p) => this.pageToEntry[p] !== null);

    for (let pid = 0; pid < totalPages; pid++) {
      const e = this.pageToEntry[pid];
      this.pageTableCombinedCpu[pid] = e ? e.startBlock : PAGE_NOT_RESIDENT;
    }
    this.dirtyTableMinWord = 0x7fffffff;
    this.dirtyTableMaxWord = -1;
    this.dirtyLoadMin = 0x7fffffff;
    this.dirtyLoadMax = -1;
    this.device.queue.writeBuffer(
      this.pageTableBuffer,
      this.pageTableWordOffset * 4,
      this.pageTableCombinedCpu.buffer as ArrayBuffer
    );
  }

  getStats() {
    return {
      residentPages: this.residentPageCount,
      maxSlots: this.maxSlots,
      totalPages: this.meta.header.totalPages,
      residentGeometryBytes: this.residentGeometryBytes,
      poolAllocatedBytes: this.budgetBytes,
      totalEvictions: this.totalEvictions,
      totalInstalls: this.totalInstalls,
    };
  }

  destroySliceBuffers(): void {
    if (this.ownsPageTableBuffer) {
      this.pageTableBuffer.destroy();
    }
    this.pageLoadFramesBuffer.destroy();
  }

  destroy(): void {
    this.destroySliceBuffers();
  }
}
