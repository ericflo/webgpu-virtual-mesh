import { DagResidencyState } from './dag-residency.ts';
import { PAGE_NOT_RESIDENT, type VgmMetadata } from './vgm-format.ts';

export interface PoolUploadStats {
  bytesUploaded: number;
  pagesInstalled: number;
  pagesEvicted: number;
  pagesRejected?: number;
  rejectedPageIds?: number[];
}

export interface IPagePool {
  readonly meta: VgmMetadata;
  readonly maxPageBytes: number;
  readonly pageStrideWords: number;
  readonly maxSlots: number;
  readonly tightPoolSettleFrames?: number;
  readonly budgetBytes: number;
  readonly groupBitsWordOffset: number;
  readonly groupBitWordsCount: number;
  readonly pagePoolBuffer: GPUBuffer;
  readonly pageTableBuffer: GPUBuffer;
  readonly pageLoadFramesBuffer: GPUBuffer;

  isResident(pageId: number): boolean;
  isGroupReady(groupId: number): boolean;
  hasBypassGroups(): boolean;
  wasEvictedInCurrentEpoch?(pageId: number): boolean;
  notifyCameraOrLodChanged(currentFrame?: number, isCameraCut?: boolean): void;
  hasFreeSlots(): boolean;
  hasPendingCooldownVictims?(): boolean;
  updateLastUsedFromGpu(gpuLastUsed: Uint32Array, feedbackFrame: number): void;
  canAccommodate(incomingPageId: number, incomingPrio: number): boolean;
  filterAdmissibleCandidates(
    candidates: Array<{ pageId: number; lod: number; prio: number }>,
    alreadyCommittedCount: number,
    currentFrame: number,
    protectedResidentPages?: Set<number>
  ): Set<number>;
  installPagesBatch(
    batch: Array<{ pageId: number; payload: Uint8Array; priority: number }>,
    currentFrame: number,
    pin?: boolean,
    protectedResidentPages?: Set<number>
  ): PoolUploadStats;
  resetToRootOnly(): void;
  getStats(): {
    residentPages: number;
    maxSlots: number;
    totalPages: number;
    residentGeometryBytes: number;
    poolAllocatedBytes: number;
    totalEvictions: number;
    totalInstalls: number;
  };
  destroy(): void;
}

/**
 * Fixed-budget persistent GPU resident page pool with Per-Group Watertight Residency DAG
 * and async-lag-safe priority LRU eviction.
 *
 * `pageTableBuffer` packs both:
 *   [0 .. totalPages-1]: pageToSlot (u32 slot index or PAGE_NOT_RESIDENT)
 *   [totalPages .. totalPages+groupBitWords-1]: 1-bit per-group groupReady bitmask
 * keeping compute storage buffer count at 7 (100% portable within universal limit of 8).
 */
export class GpuPagePool implements IPagePool {
  readonly device: GPUDevice;
  readonly meta: VgmMetadata;
  readonly maxPageBytes: number;
  readonly pageStrideWords: number;
  readonly maxSlots: number;
  readonly budgetBytes: number;
  readonly groupBitsWordOffset: number;
  readonly groupBitWordsCount: number;

  readonly pagePoolBuffer: GPUBuffer;
  readonly pageTableBuffer: GPUBuffer;
  readonly pageLoadFramesBuffer: GPUBuffer;

  // CPU residency mirrors (compact typed arrays, zero per-frame allocations)
  readonly pageToSlot: Int32Array;
  readonly slotToPage: Int32Array;
  readonly pageLastUsedFrame: Uint32Array;
  readonly pageLoadFrame: Uint32Array;
  readonly pagePriority: Uint32Array;
  readonly pinned: Uint8Array;
  // Stationary-camera eviction epoch prevents Hi-Z parent/child ping-pong thrashing!
  readonly evictedAtCameraEpoch: Uint32Array;
  private cameraEpoch = 1;
  private cameraCutEpoch = 0;
  private lastCameraChangeFrame = 0;
  private lastObservedFrame = 0;

  // Per-group watertight residency state (2-bit Ghost-Ancestor DAG!)
  readonly dag: DagResidencyState;
  readonly groupReady: Uint8Array;
  readonly groupReadyChildren: Uint32Array;
  readonly groupBitWords: Uint32Array;

  private freeSlots: number[] = [];
  residentPageCount = 0;
  /** Changes whenever the GPU page table or DAG readiness bits are updated. */
  tableRevision = 0;
  private residentGeometryBytes = 0;
  private totalEvictions = 0;
  private totalInstalls = 0;
  private lastFeedbackGpuFrame = 0;

  private dirtyPageIds: number[] = [];
  private dirtyPageMark: Uint8Array;
  private scratchU32 = new Uint32Array(1);

  // Zero-GC scratch buffers for bottom-up multi-level stale DAG subtree admission peel
  private peelPageState: Uint8Array;
  private peelRemChildren: Uint32Array;
  private peelGroupGen: Uint32Array;
  private peelGen = 1;
  private peelQueue: number[] = [];
  private lastHasCooldownVictims = false;
  readonly tightPoolSettleFrames = 3;

  private stagingBuffer: GPUBuffer;
  private readonly stagingCapacityBytes: number;

  constructor(device: GPUDevice, meta: VgmMetadata, memoryBudgetBytes: number) {
    this.device = device;
    this.meta = meta;
    this.maxPageBytes = meta.header.maxPageBytes;
    this.pageStrideWords = this.maxPageBytes >>> 2;

    const maxAllowedByDevice = Math.min(
      device.limits.maxStorageBufferBindingSize,
      device.limits.maxBufferSize
    );
    const clampedBudget = Math.max(
      this.maxPageBytes * Math.max(meta.header.rootPageCount + 4, 16),
      Math.min(memoryBudgetBytes, maxAllowedByDevice - 4096)
    );
    this.maxSlots = Math.min(
      meta.header.totalPages,
      Math.floor(clampedBudget / this.maxPageBytes)
    );
    this.budgetBytes = this.maxSlots * this.maxPageBytes;

    const totalPages = meta.header.totalPages;
    const totalGroups = meta.header.totalGroups;
    this.dag = new DagResidencyState(meta);
    this.groupBitsWordOffset = totalPages;
    this.groupBitWordsCount = this.dag.groupBitWordsCount;

    this.pageToSlot = new Int32Array(totalPages).fill(-1);
    this.slotToPage = new Int32Array(this.maxSlots).fill(-1);
    this.pageLastUsedFrame = new Uint32Array(totalPages);
    this.pageLoadFrame = new Uint32Array(totalPages);
    this.pagePriority = new Uint32Array(totalPages);
    this.pinned = new Uint8Array(totalPages);
    this.evictedAtCameraEpoch = new Uint32Array(totalPages);

    this.groupReady = this.dag.groupReady;
    this.groupReadyChildren = this.dag.groupReadyChildren;
    this.groupBitWords = this.dag.groupBitWords;

    this.dirtyPageMark = new Uint8Array(totalPages);
    this.peelPageState = new Uint8Array(totalPages);
    this.peelRemChildren = new Uint32Array(totalGroups);
    this.peelGroupGen = new Uint32Array(totalGroups);

    for (let s = this.maxSlots - 1; s >= 0; s--) {
      this.freeSlots.push(s);
    }

    // +16B tail guard guarantees unconditional (wIdx, wIdx+1) 64-bit coalesced vector loads stay 100% in-bounds!
    this.pagePoolBuffer = device.createBuffer({
      label: 'vgm-page-pool',
      size: this.budgetBytes + 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    const combinedTableWords = totalPages + this.groupBitWordsCount;
    this.pageTableBuffer = device.createBuffer({
      label: 'vgm-page-and-group-table',
      size: combinedTableWords * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.pageLoadFramesBuffer = device.createBuffer({
      label: 'vgm-page-load-frames',
      size: Math.max(4, totalPages * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // Initialize page slots to PAGE_NOT_RESIDENT and groupReady bits to 0
    const initCombined = new Uint32Array(combinedTableWords);
    initCombined.fill(PAGE_NOT_RESIDENT, 0, totalPages);
    device.queue.writeBuffer(this.pageTableBuffer, 0, initCombined);

    this.stagingCapacityBytes = Math.min(
      4 * 1024 * 1024,
      Math.max(this.maxPageBytes * 64, 512 * 1024)
    );
    this.stagingBuffer = device.createBuffer({
      label: 'vgm-page-upload-staging',
      size: this.stagingCapacityBytes,
      usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });

    // Install & pin always-resident root page(s) and activate root groups
    for (let r = 0; r < meta.header.rootPageCount; r++) {
      this.pinned[r] = 1;
      const data = meta.rootPagesData.get(r);
      if (data) {
        this.installPagesBatch([{ pageId: r, payload: data, priority: 0x0fffffff }], 0);
      }
    }
  }

  isResident(pageId: number): boolean {
    return pageId >= 0 && pageId < this.pageToSlot.length && this.pageToSlot[pageId] >= 0;
  }

  isGroupReady(groupId: number): boolean {
    return groupId >= 0 && groupId < this.groupReady.length && this.groupReady[groupId] !== 0;
  }

  hasBypassGroups(): boolean {
    return this.dag.activeBypassCount > 0;
  }

  wasEvictedInCurrentEpoch(pageId: number): boolean {
    return pageId >= 0 && pageId < this.evictedAtCameraEpoch.length && this.evictedAtCameraEpoch[pageId] === this.cameraEpoch;
  }

  updateLastUsedFromGpu(gpuLastUsed: Uint32Array, feedbackFrame: number): void {
    this.lastObservedFrame = Math.max(this.lastObservedFrame, feedbackFrame);
    this.lastFeedbackGpuFrame = Math.max(this.lastFeedbackGpuFrame, feedbackFrame);
    const n = Math.min(gpuLastUsed.length, this.pageLastUsedFrame.length);
    for (let i = 0; i < n; i++) {
      const f = gpuLastUsed[i];
      if (f > this.pageLastUsedFrame[i]) {
        this.pageLastUsedFrame[i] = f;
      }
    }
  }

  private markPageDirty(pageId: number): void {
    if (!this.dirtyPageMark[pageId]) {
      this.dirtyPageMark[pageId] = 1;
      this.dirtyPageIds.push(pageId);
    }
  }

  /**
   * Check whether a page has zero active child groups depending on any of its groups.
   */
  private isPageEvictable(pid: number): boolean {
    if (this.pinned[pid]) return false;
    return this.dag.pageReadyChildren[pid] === 0;
  }

  notifyCameraOrLodChanged(currentFrame?: number, isCameraCut = false): void {
    this.cameraEpoch++;
    if (isCameraCut) {
      this.cameraCutEpoch = this.cameraEpoch;
    }
    if (currentFrame !== undefined && currentFrame > this.lastObservedFrame) {
      this.lastObservedFrame = currentFrame;
    }
    this.lastCameraChangeFrame = Math.max(this.lastObservedFrame, this.lastFeedbackGpuFrame);
  }

  hasFreeSlots(): boolean {
    return this.freeSlots.length > 0;
  }

  hasPendingCooldownVictims(): boolean {
    return this.lastHasCooldownVictims;
  }

  /**
   * Exact-capacity slot admission planner:
   * Given prioritized missing candidate pages (already sorted highest priority / ancestors first)
   * and the number of pages already in-flight / ready-to-install for this pool, returns ONLY the
   * exact subset of page IDs that have a verified free or legitimately evictable slot.
   * Eliminates the "1 free slot approves 128 pages -> 127 dropped on floor -> infinite re-fetch" bug!
   */
  filterAdmissibleCandidates(
    candidates: Array<{ pageId: number; lod: number; prio: number }>,
    alreadyCommittedCount: number,
    currentFrame: number,
    protectedResidentPages?: Set<number>
  ): Set<number> {
    this.lastObservedFrame = Math.max(this.lastObservedFrame, currentFrame);
    this.lastHasCooldownVictims = false;
    const allowed = new Set<number>();
    if (candidates.length === 0) return allowed;

    let freeBudget = this.freeSlots.length;
    // Compare GPU pageLastUsedFrame strictly against lastFeedbackGpuFrame (ZERO async readback lag bias!)
    const refFrame = this.lastFeedbackGpuFrame;
    const admitSettled = currentFrame - this.lastCameraChangeFrame > 24;

    // Count genuinely evictable stale slots (including multi-level dead off-screen DAG subtrees
    // via zero-GC bottom-up topological peel!) + sorted active evictable priorities!
    // Admission stays slightly stricter (+1 age / +2 loadAge / 3.5x prio) than evictOneLru so
    // every admitted 4G batch is guaranteed to land with 0 drops!
    let staleEvictable = 0;
    let hasCooldown = false;
    const activeEvictablePrios: number[] = [];
    const peelState = this.peelPageState;
    const peelQueue = this.peelQueue;
    peelQueue.length = 0;
    let hasStaleParent = false;
    const touchedStalePages: number[] = [];

    // Pre-mark any ghost-bypassed ancestors that currently cover HOT/protected pages so
    // evicting an occluded sibling never collapses a hot bypassed subtree!
    const isCut = this.cameraCutEpoch === this.cameraEpoch;
    const prevAdmitAge = isCut ? 1 : 3;
    const prevAdmitLoad = isCut ? 1 : 3;
    const curAdmitAge = isCut ? 2 : 5;
    const curAdmitLoad = isCut ? 2 : 5;
    const checkHotBypass = this.dag.activeBypassCount > 0;
    if (checkHotBypass) {
      this.dag.beginHotBypassMark();
      for (let slot = 0; slot < this.maxSlots; slot++) {
        const pid = this.slotToPage[slot];
        if (pid < 0) continue;
        if (this.pinned[pid] || protectedResidentPages?.has(pid)) {
          this.dag.markHotPageBypassAncestors(pid);
          continue;
        }
        const loadAge = currentFrame > this.pageLoadFrame[pid] ? currentFrame - this.pageLoadFrame[pid] : 0;
        const lastUsed = this.pageLastUsedFrame[pid];
        const age = refFrame > lastUsed ? refFrame - lastUsed : 0;
        const fromPrevCam =
          this.lastCameraChangeFrame > 0 &&
          this.pageLoadFrame[pid] <= this.lastCameraChangeFrame &&
          lastUsed <= this.lastCameraChangeFrame;
        if ((currentFrame > 16 && loadAge < (fromPrevCam ? prevAdmitLoad : curAdmitLoad - 1)) || age < (fromPrevCam ? prevAdmitAge : curAdmitAge - 1)) {
          this.dag.markHotPageBypassAncestors(pid);
        }
      }
    }

    for (let slot = 0; slot < this.maxSlots; slot++) {
      const pid = this.slotToPage[slot];
      if (pid < 0) continue;
      if (this.pinned[pid]) continue;
      if (protectedResidentPages?.has(pid)) continue;

      const loadAge = currentFrame > this.pageLoadFrame[pid] ? currentFrame - this.pageLoadFrame[pid] : 0;
      const lastUsed = this.pageLastUsedFrame[pid];
      const age = refFrame > lastUsed ? refFrame - lastUsed : 0;
      const evictNow = this.isPageEvictable(pid);
      const fromPrevCam =
        this.lastCameraChangeFrame > 0 &&
        this.pageLoadFrame[pid] <= this.lastCameraChangeFrame &&
        lastUsed <= this.lastCameraChangeFrame;
      const minLoadAge = fromPrevCam ? prevAdmitLoad : curAdmitLoad;
      const minStaleAge = fromPrevCam ? prevAdmitAge : curAdmitAge;
      if (currentFrame > 16 && loadAge < minLoadAge) {
        if ((fromPrevCam || (lastUsed > 0 && age > 0)) && (evictNow || this.meta.pages[pid].lodLevel <= 2)) {
          hasCooldown = true;
        }
        continue;
      }
      // Never treat a newly downloaded same-camera page that hasn't activated yet (waiting for siblings
      // to complete a ghost-bypassed ancestor!) as stale-evictable during admission -> 0 drops!
      if (!fromPrevCam && !this.dag.hasAnyReadyGroup(pid)) continue;
      if (age >= minStaleAge) {
        if (evictNow) {
          if (checkHotBypass && this.dag.isProtectingHotBypass(pid)) continue;
          // StreamingManager already protects direct parent pages of all in-flight/ready pages,
          // so any non-protected evictNow stale page is 100% safe to reclaim in parallel (eliminates 9-hop tail trickles!)
          staleEvictable++;
          peelState[pid] = 1;
          peelQueue.push(pid);
          touchedStalePages.push(pid);
        } else if (this.meta.pages[pid].lodLevel <= 2) {
          if (checkHotBypass && this.dag.isProtectingHotBypass(pid)) continue;
          // Peel localized stale parent subtrees (LOD 1..2) in 1 wave (both prev-cam and occluded same-cam)
          // while preserving coarse LOD >= 3 revisit cache & guaranteeing 0 drops!
          peelState[pid] = 2;
          hasStaleParent = true;
          touchedStalePages.push(pid);
        }
      } else if (evictNow && !admitSettled && loadAge >= 9 && this.meta.pages[pid].lodLevel === 0) {
        if (checkHotBypass && this.dag.isProtectingHotBypass(pid)) continue;
        activeEvictablePrios.push(this.pagePriority[pid]);
      } else if ((fromPrevCam || (lastUsed > 0 && age > 0)) && (evictNow || this.meta.pages[pid].lodLevel <= 2)) {
        hasCooldown = true;
      }
    }
    this.lastHasCooldownVictims = hasCooldown;

    // Bottom-up peel: when evicting stale leaf pages frees their stale off-screen parent pages
    // in the same install batch, count the entire dead subtree in 1 wave instead of 1 LOD/RTT!
    if (hasStaleParent && peelQueue.length > 0) {
      let pGen = ++this.peelGen;
      if (pGen >= 0x7fffffff) {
        this.peelGroupGen.fill(0);
        this.peelGen = 1;
        pGen = 1;
      }
      const pRem = this.peelRemChildren;
      const pGGen = this.peelGroupGen;
      const gReady = this.groupReady;
      const gReadyCh = this.groupReadyChildren;
      const pagesMeta = this.meta.pages;
      const groupsMeta = this.meta.groups;
      let head = 0;
      while (head < peelQueue.length) {
        const pid = peelQueue[head++];
        const grps = pagesMeta[pid].groups;
        for (let i = 0; i < grps.length; i++) {
          const gid = grps[i];
          if (gReady[gid] === 0) continue;
          const pGroups = groupsMeta[gid].parentGroups;
          for (let k = 0; k < pGroups.length; k++) {
            const pg = pGroups[k];
            let rem = pGGen[pg] === pGen ? pRem[pg] : gReadyCh[pg];
            if (rem > 0) {
              rem--;
              pGGen[pg] = pGen;
              pRem[pg] = rem;
              if (rem === 0) {
                const ppid = groupsMeta[pg].pageId;
                if (peelState[ppid] === 2) {
                  const pGrps = pagesMeta[ppid].groups;
                  let allZero = true;
                  for (let j = 0; j < pGrps.length; j++) {
                    const og = pGrps[j];
                    const oRem = pGGen[og] === pGen ? pRem[og] : gReadyCh[og];
                    if (oRem > 0) {
                      allZero = false;
                      break;
                    }
                  }
                  if (allZero) {
                    peelState[ppid] = 1;
                    staleEvictable++;
                    peelQueue.push(ppid);
                  }
                }
              }
            }
          }
        }
      }
    }
    for (let i = 0; i < touchedStalePages.length; i++) {
      peelState[touchedStalePages[i]] = 0;
    }
    peelQueue.length = 0;

    // Reserve capacity already spoken for by in-flight / ready-to-install pages
    // (plus safety cushion at full cap so mid-flight disocclusions never drop & 1-4pg micro-trickles settle cleanly!)
    const capMargin = freeBudget === 0 ? (isCut ? 2 : staleEvictable > 24 ? 4 : 2) : 0;
    let remCommitted = alreadyCommittedCount + capMargin;
    const usedFree = Math.min(freeBudget, remCommitted);
    freeBudget -= usedFree;
    remCommitted -= usedFree;

    const usedStale = Math.min(staleEvictable, remCommitted);
    staleEvictable -= usedStale;
    remCommitted -= usedStale;

    activeEvictablePrios.sort((a, b) => a - b);
    let activeCursor = Math.min(activeEvictablePrios.length, remCommitted);

    for (let i = 0; i < candidates.length; i++) {
      const { pageId, prio } = candidates[i];
      if (this.pageToSlot[pageId] >= 0) continue;
      if (freeBudget > 0) {
        freeBudget--;
        allowed.add(pageId);
        continue;
      }
      // Stationary anti-ping-pong guard: never re-fetch a page evicted during this camera epoch
      if (this.evictedAtCameraEpoch[pageId] === this.cameraEpoch) {
        continue;
      }
      if (staleEvictable > 0) {
        staleEvictable--;
        allowed.add(pageId);
        continue;
      }
      if (activeCursor < activeEvictablePrios.length && prio > activeEvictablePrios[activeCursor] * 3.5) {
        activeCursor++;
        allowed.add(pageId);
        continue;
      }
      break;
    }

    return allowed;
  }

  canAccommodate(incomingPageId: number, incomingPrio: number): boolean {
    if (this.freeSlots.length > 0) return true;
    // If this page was already evicted while the camera stayed stationary, do NOT ping-pong refetch it!
    if (this.evictedAtCameraEpoch[incomingPageId] === this.cameraEpoch) {
      return false;
    }
    const refFrame = this.lastFeedbackGpuFrame;
    for (let slot = 0; slot < this.maxSlots; slot++) {
      const pid = this.slotToPage[slot];
      if (pid < 0 || !this.isPageEvictable(pid)) continue;
      const lastUsed = this.pageLastUsedFrame[pid];
      const age = refFrame > lastUsed ? refFrame - lastUsed : 0;
      if (age >= 3) return true;
      if (incomingPrio > this.pagePriority[pid] * 3.0) return true;
    }
    return false;
  }

  private evictOneLru(protectedPages: Set<number>, incomingPrio: number, currentFrame: number): number {
    let bestPage = -1;
    let bestScore = Infinity;
    const refFrame = this.lastFeedbackGpuFrame;
    // Allow already-admitted 4G waves to complete active priority swaps cleanly even after admitSettled (> 24f)!
    const installSettled = currentFrame - this.lastCameraChangeFrame > 120;

    // Protect siblings under any ghost-bypassed ancestor that still covers a HOT page (strict subset of admission hot set!)
    const isCut = this.cameraCutEpoch === this.cameraEpoch;
    const prevEvictAge = isCut ? 1 : 2;
    const prevEvictLoad = isCut ? 1 : 2;
    const curEvictAge = isCut ? 2 : 3;
    const curEvictLoad = isCut ? 2 : 3;
    const checkHotBypass = this.dag.activeBypassCount > 0;
    if (checkHotBypass) {
      this.dag.beginHotBypassMark();
      for (let slot = 0; slot < this.maxSlots; slot++) {
        const pid = this.slotToPage[slot];
        if (pid < 0) continue;
        if (this.pinned[pid] || protectedPages.has(pid)) {
          this.dag.markHotPageBypassAncestors(pid);
          continue;
        }
        const loadAge = currentFrame > this.pageLoadFrame[pid] ? currentFrame - this.pageLoadFrame[pid] : 0;
        const lastUsed = this.pageLastUsedFrame[pid];
        const age = refFrame > lastUsed ? refFrame - lastUsed : 0;
        const fromPrevCam =
          this.lastCameraChangeFrame > 0 &&
          this.pageLoadFrame[pid] <= this.lastCameraChangeFrame &&
          lastUsed <= this.lastCameraChangeFrame;
        if ((currentFrame > 16 && loadAge < (fromPrevCam ? prevEvictLoad : curEvictLoad)) || age < (fromPrevCam ? prevEvictAge : curEvictAge)) {
          this.dag.markHotPageBypassAncestors(pid);
        }
      }
    }

    for (let slot = 0; slot < this.maxSlots; slot++) {
      const pid = this.slotToPage[slot];
      if (pid < 0) continue;
      if (protectedPages.has(pid)) continue;
      if (!this.isPageEvictable(pid)) continue;
      if (checkHotBypass && this.dag.isProtectingHotBypass(pid)) continue;

      const loadAge = currentFrame > this.pageLoadFrame[pid] ? currentFrame - this.pageLoadFrame[pid] : 0;
      const lastUsed = this.pageLastUsedFrame[pid];
      const age = refFrame > lastUsed ? refFrame - lastUsed : 0;
      const fromPrevCam =
        this.lastCameraChangeFrame > 0 &&
        this.pageLoadFrame[pid] <= this.lastCameraChangeFrame &&
        lastUsed <= this.lastCameraChangeFrame;

      // Never evict a page before async GPU feedback has observed it (strictly looser than admission -> 0 drops!)
      if (currentFrame > 16 && loadAge < (fromPrevCam ? prevEvictLoad : curEvictLoad)) {
        continue;
      }
      // Same-camera page still waiting for siblings to activate a ghost-bypassed parent (never rendered yet!)
      if (!fromPrevCam && !this.dag.hasAnyReadyGroup(pid)) {
        continue;
      }
      const staleAge = fromPrevCam ? prevEvictAge : curEvictAge;
      if (age < staleAge && (installSettled || loadAge < 7 || incomingPrio <= 0 || incomingPrio <= this.pagePriority[pid] * 3.0)) {
        continue;
      }

      // LOD-Tiered Stale LRU: fixed-slot pool has zero fragmentation, so always evicting fine
      // off-screen leaves (LOD 0 -> 1 -> 2 -> 3+) before shared coarse ancestors maximizes revisit
      // hit rate, PSNR@250ms & convergence speed across tight-budget multi-stop teleports!
      const activePenalty = age < staleAge ? 1e11 + this.pagePriority[pid] : 0;
      const tier = Math.min(7, this.meta.pages[pid].lodLevel);
      const score = tier * 1e7 + lastUsed + activePenalty;
      if (score < bestScore) {
        bestScore = score;
        bestPage = pid;
      }
    }

    if (bestPage < 0) return -1;

    const slot = this.pageToSlot[bestPage];
    this.pageToSlot[bestPage] = -1;
    this.slotToPage[slot] = -1;
    this.pagePriority[bestPage] = 0;
    this.evictedAtCameraEpoch[bestPage] = this.cameraEpoch;
    this.residentPageCount--;
    this.residentGeometryBytes -= this.meta.pages[bestPage].decodedByteSize;
    this.totalEvictions++;
    this.markPageDirty(bestPage);

    // Deactivate all ready groups residing in `bestPage` (+ any bypassed ancestors that depended on them!)
    this.dag.onPageEvicted(bestPage, (p) => this.pageToSlot[p] >= 0);

    return slot;
  }

  stampRejectedEpoch(pageId: number): void {
    if (pageId >= 0 && pageId < this.evictedAtCameraEpoch.length) {
      this.evictedAtCameraEpoch[pageId] = this.cameraEpoch;
    }
  }

  /**
   * Install a batch of downloaded pages into the fixed GPU pool, activate ready groups,
   * and flush ONLY the dirty page table entries & groupReady bitwords!
   */
  installPagesBatch(
    items: Array<{ pageId: number; payload: Uint8Array; priority?: number }>,
    currentFrame: number,
    skipGroupActivation = false,
    extraProtectedPages?: Set<number>,
    stampRejected = true
  ): PoolUploadStats {
    if (items.length === 0) {
      return { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0, pagesRejected: 0 };
    }

    const sorted = [...items].sort((a, b) => {
      const da = (a.priority ?? 1) > 0 ? 1 : 0;
      const db = (b.priority ?? 1) > 0 ? 1 : 0;
      if (db !== da) return db - da;
      return a.pageId - b.pageId;
    });
    const protectedSet = new Set<number>();
    for (const it of sorted) protectedSet.add(it.pageId);
    if (extraProtectedPages) {
      for (const p of extraProtectedPages) protectedSet.add(p);
    }

    const uploads: Array<{ pageId: number; slot: number; payload: Uint8Array }> = [];
    const newlyInstalledPages: number[] = [];
    let pagesEvicted = 0;
    let pagesRejected = 0;
    let rejectedPageIds: number[] | undefined;

    for (const it of sorted) {
      const pid = it.pageId;
      if (this.pageToSlot[pid] >= 0) continue;

      const prio = it.priority ?? 1;
      const opportunistic = prio <= 0;
      let slot: number;
      if (this.freeSlots.length > 0) {
        slot = this.freeSlots.pop()!;
      } else {
        slot = this.evictOneLru(protectedSet, prio, currentFrame);
        if (slot < 0) {
          if (stampRejected && !opportunistic) {
            this.evictedAtCameraEpoch[pid] = this.cameraEpoch;
          }
          pagesRejected++;
          if (!rejectedPageIds) rejectedPageIds = [];
          rejectedPageIds.push(pid);
          continue;
        }
        pagesEvicted++;
      }

      this.pageToSlot[pid] = slot;
      this.slotToPage[slot] = pid;
      this.pageLastUsedFrame[pid] = opportunistic ? 0 : Math.max(currentFrame, this.lastFeedbackGpuFrame);
      this.pageLoadFrame[pid] = opportunistic ? 0 : currentFrame;
      this.pagePriority[pid] = opportunistic ? 0 : prio;
      this.residentPageCount++;
      this.residentGeometryBytes += it.payload.byteLength;
      this.totalInstalls++;
      this.markPageDirty(pid);

      uploads.push({ pageId: pid, slot, payload: it.payload });
      newlyInstalledPages.push(pid);
    }

    // Activate any groups inside newly installed pages (+ ghost-bypassed ancestors whose children are now covered!)
    if (!skipGroupActivation && newlyInstalledPages.length > 0) {
      this.dag.onPagesInstalled(newlyInstalledPages, (p) => this.pageToSlot[p] >= 0);
    }

    let bytesUploaded = 0;

    // 1. Batched page geometry copies via reusable staging buffer
    if (uploads.length > 0) {
      let stagingOffset = 0;
      const pendingCopies: Array<{ srcOff: number; dstOff: number; size: number }> = [];

      const flushStaging = () => {
        if (pendingCopies.length === 0) return;
        const enc = this.device.createCommandEncoder({ label: 'vgm-page-upload' });
        for (const c of pendingCopies) {
          enc.copyBufferToBuffer(this.stagingBuffer, c.srcOff, this.pagePoolBuffer, c.dstOff, c.size);
        }
        this.device.queue.submit([enc.finish()]);
        pendingCopies.length = 0;
        stagingOffset = 0;
      };

      for (const u of uploads) {
        const alignedSize = (u.payload.byteLength + 3) & ~3;
        if (stagingOffset + alignedSize > this.stagingCapacityBytes) {
          flushStaging();
        }
        this.device.queue.writeBuffer(
          this.stagingBuffer,
          stagingOffset,
          u.payload.buffer,
          u.payload.byteOffset,
          u.payload.byteLength
        );
        pendingCopies.push({
          srcOff: stagingOffset,
          dstOff: u.slot * this.maxPageBytes,
          size: alignedSize,
        });
        stagingOffset += alignedSize;
        bytesUploaded += alignedSize;
      }
      flushStaging();
    }

    // 2. Upload ONLY dirty pageTable entries (coalesced contiguous runs)
    if (this.dirtyPageIds.length > 0) {
      this.tableRevision++;
      this.dirtyPageIds.sort((a, b) => a - b);
      let i = 0;
      while (i < this.dirtyPageIds.length) {
        const startId = this.dirtyPageIds[i];
        let endId = startId;
        while (i + 1 < this.dirtyPageIds.length && this.dirtyPageIds[i + 1] === endId + 1) {
          i++;
          endId = this.dirtyPageIds[i];
        }
        const count = endId - startId + 1;
        if (count === 1) {
          const slot = this.pageToSlot[startId];
          this.scratchU32[0] = slot >= 0 ? slot : PAGE_NOT_RESIDENT;
          this.device.queue.writeBuffer(this.pageTableBuffer, startId * 4, this.scratchU32);
          this.scratchU32[0] = this.pageLoadFrame[startId];
          this.device.queue.writeBuffer(this.pageLoadFramesBuffer, startId * 4, this.scratchU32);
        } else {
          const tableRun = new Uint32Array(count);
          const frameRun = new Uint32Array(count);
          for (let k = 0; k < count; k++) {
            const pid = startId + k;
            const slot = this.pageToSlot[pid];
            tableRun[k] = slot >= 0 ? slot : PAGE_NOT_RESIDENT;
            frameRun[k] = this.pageLoadFrame[pid];
          }
          this.device.queue.writeBuffer(this.pageTableBuffer, startId * 4, tableRun);
          this.device.queue.writeBuffer(this.pageLoadFramesBuffer, startId * 4, frameRun);
        }
        bytesUploaded += count * 8;
        i++;
      }
      for (const pid of this.dirtyPageIds) this.dirtyPageMark[pid] = 0;
      this.dirtyPageIds.length = 0;
    }

    // 3. Upload ONLY dirty 2-bit groupReady/groupForceRefine bitfield words (typically 4-64 bytes!)
    const dirtyBits = this.dag.dirtyBitWordIds;
    if (dirtyBits.length > 0) {
      this.tableRevision++;
      dirtyBits.sort((a, b) => a - b);
      let i = 0;
      while (i < dirtyBits.length) {
        const startW = dirtyBits[i];
        let endW = startW;
        while (i + 1 < dirtyBits.length && dirtyBits[i + 1] === endW + 1) {
          i++;
          endW = dirtyBits[i];
        }
        const count = endW - startW + 1;
        const dstByteOff = (this.groupBitsWordOffset + startW) * 4;
        this.device.queue.writeBuffer(
          this.pageTableBuffer,
          dstByteOff,
          this.groupBitWords.buffer as ArrayBuffer,
          startW * 4,
          count * 4
        );
        bytesUploaded += count * 4;
        i++;
      }
      this.dag.clearDirtyBitWords();
    }

    return { bytesUploaded, pagesInstalled: uploads.length, pagesEvicted, pagesRejected, rejectedPageIds };
  }

  resetToRootOnly(): void {
    const totalPages = this.meta.header.totalPages;
    this.lastFeedbackGpuFrame = 0;
    this.cameraEpoch++;
    this.lastCameraChangeFrame = 0;
    this.lastObservedFrame = 0;
    this.evictedAtCameraEpoch.fill(0);

    for (let pid = 0; pid < totalPages; pid++) {
      if (this.pinned[pid]) continue;
      const slot = this.pageToSlot[pid];
      if (slot >= 0) {
        this.pageToSlot[pid] = -1;
        this.slotToPage[slot] = -1;
        this.freeSlots.push(slot);
        this.residentPageCount--;
        this.residentGeometryBytes -= this.meta.pages[pid].decodedByteSize;
      }
      this.pageLastUsedFrame[pid] = 0;
      this.pageLoadFrame[pid] = 0;
      this.pagePriority[pid] = 0;
    }
    this.totalEvictions = 0;
    this.totalInstalls = this.residentPageCount;

    // Rebuild 2-bit DAG residency cleanly from pinned root page(s)
    this.dirtyPageMark.fill(0);
    this.dirtyPageIds.length = 0;
    const rootPageIds: number[] = [];
    for (let r = 0; r < this.meta.header.rootPageCount; r++) rootPageIds.push(r);
    this.dag.reset(rootPageIds, (p) => this.pageToSlot[p] >= 0);

    // Upload clean combined table once
    const combined = new Uint32Array(totalPages + this.groupBitWordsCount);
    for (let pid = 0; pid < totalPages; pid++) {
      combined[pid] = this.pageToSlot[pid] >= 0 ? this.pageToSlot[pid] : PAGE_NOT_RESIDENT;
    }
    combined.set(this.groupBitWords, this.groupBitsWordOffset);
    this.device.queue.writeBuffer(this.pageTableBuffer, 0, combined);
    this.tableRevision++;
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

  destroy(): void {
    this.pagePoolBuffer.destroy();
    this.pageTableBuffer.destroy();
    this.pageLoadFramesBuffer.destroy();
    this.stagingBuffer.destroy();
  }
}
