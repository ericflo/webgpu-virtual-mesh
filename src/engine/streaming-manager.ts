import type { IPagePool, PoolUploadStats } from './gpu-pool.ts';
import { getSharedDecodePool } from './decode-pool.ts';
import type { VgmMetadata } from './vgm-format.ts';
import type { VgsAssetIndex } from './vgs-codec.ts';
import {
  isRemoteHttpOrigin,
  planVgsRangesForAsset,
  VgsGapPageCache,
  type PlannedVgsRange,
} from './static-range-source.ts';

export interface NetworkSimulationConfig {
  delayMs: number;
  kbps: number;
}

export interface StreamingLookaheadOptions {
  /** Max world-space distance (m) from the lookahead point to consider instances (default 260; <= 0 = unlimited). */
  maxRadius?: number;
  /** Multiplier on renderer errorThresholdPx for lookahead LOD selection (default 1.5; 1.0 = full render LOD). */
  errorThresholdScale?: number;
  /** Relative priority scale in (0, 1) strictly below on-screen GPU demand (default 0.25). */
  priorityScale?: number;
}

export interface StreamingStats {
  totalNetworkBytes: number;
  totalWireBytes: number;
  pagesStreamed: number;
  droppedPages: number;
  batchesCompleted: number;
  batchesAborted: number;
  inFlightPages: number;
  queuedPages: number;
  pendingInstallPages: number;
  isConverged: boolean;
  lastUploadStats: PoolUploadStats;
}

interface ActiveBatch {
  id: number;
  pageIds: number[];
  controller: AbortController;
  startedAt: number;
  estEndAt: number;
  rawBytes: number;
  networkActive: boolean;
}

/**
 * Per-group watertight streaming manager:
 * Resolves ONLY the 1-2 ancestor groups directly above each visible missing group
 * (zero off-screen sibling flooding!), fetches coalesced or HTTP byte-range pages,
 * and installs in strict topological order.
 */
export class StreamingManager {
  readonly meta: VgmMetadata;
  readonly pool: IPagePool;

  netSim: NetworkSimulationConfig = { delayMs: 0, kbps: 0 };
  /** Static VGS1 Hilbert index & EM codebook metadata for zero-server HTTP/2 Range streaming. */
  vgsIndex: VgsAssetIndex | null = null;
  readonly vgsGapCache = new VgsGapPageCache(16 * 1024 * 1024);
  private estVgsRttMs = isRemoteHttpOrigin() ? 100 : 2;
  maxInstallsPerFrame = 512;
  private lastNetSimKey = '0:0';

  private inFlightPages = new Set<number>();
  private activeBatches = new Map<number, ActiveBatch>();
  private activeNetBatches = 0;
  private completedWaveBatches = 0;
  private nextBatchId = 1;

  // Page-level demand derived strictly from visible missing groups + their narrow 1-2 ancestor cones!
  private pageDemandPriorities = new Map<number, number>();
  private lastKnownPriorities: Uint32Array;
  private readyToInstall = new Map<number, Uint8Array>();
  private readyDeferCounts = new Map<number, number>();
  private protectedAncestors = new Set<number>();

  // Zero-GC flat-array scratch buffers for main-thread onGpuFeedback() (replaces per-frame Set/Map/Object hashing!)
  private visitedGroupPrio: Uint32Array;
  private visitedGroupList: number[] = [];
  private groupPageIds: Uint32Array;
  private groupParentOff: Uint32Array;
  private groupParentFlat: Uint32Array;
  private groupChildOff: Uint32Array;
  private groupChildFlat: Uint32Array;
  private dagTopoOrder: 0 | 1 | -1 = 0; // 1 = all pg < g (reverse scan), -1 = all pg > g (forward scan), 0 = fallback
  private rawPageDemandArr: Uint32Array;
  private rawPageDemandList: number[] = [];
  private newMissingScratch: Array<{ pageId: number; lod: number; prio: number }> = [];
  private missingKeysScratch: Float64Array;
  private missingKeysCount = 0;
  private readyKeyScratch: Uint32Array;
  private toInstallScratch: Array<{ pageId: number; payload: Uint8Array; priority: number }> = [];
  private pendingAlreadyCommitted = 0;
  private pendingHasDemand = false;
  private protectedStampArr: Uint32Array;
  private protectedStampGen = 1;
  private admittedStampArr: Uint32Array;
  private admittedStampGen = 1;
  private demandCovStamp: Uint32Array;
  private demandBypassStamp: Uint32Array;
  private demandCovGen = 1;
  private busyPageStamp: Uint32Array;
  private busyPageGen = 1;
  private prevDemandStamp: Uint32Array;
  private prevDemandGen = 1;
  private groupLodArr: Uint8Array;
  readonly pageLodArr: Uint8Array;
  readonly pageByteSizeArr: Uint32Array;
  private pageSubtreeId: Uint32Array;
  private subtreeMaxPrio: Uint32Array;
  private subtreePrioStamp: Uint32Array;
  private subtreePrioGen = 1;
  private pendingIdsScratch: Uint32Array;
  private pendingPriosScratch: Uint32Array;
  private lookaheadGroupPrio: Uint32Array;
  private lookaheadGroupStamp: Uint32Array;
  private lookaheadGroupGen = 1;
  private lookaheadGroupList: number[] = [];
  private lookaheadVisitStamp: Uint32Array;
  private lookaheadVisitGen = 1;
  private lookaheadQueue: Int32Array;
  private rootGroupIds: number[] = [];
  private zeroGroupRequests: Uint32Array;
  private lastAdmissionClipped = false;
  private readonly poolGroupReady: Uint8Array | null;
  private readonly poolPageToSlot: Int32Array | null;
  private readonly poolPageToEntry: unknown[] | null;
  /** Maximum LOD level eligible for ghost-ancestor bypass (keeps top 2 non-root coarse LODs as tiny Wave-1 Hi-Z checkpoints!). */
  ghostBypassMaxLod = 99;
  private cachedInFlightReadyBlocks = 0;
  private cachedCommittedBlocks = 0;
  private blocksCacheDirty = true;
  private poolPageBlocks: Uint16Array | null = null;

  private totalNetworkBytes = 0;
  private totalWireBytes = 0;
  private pagesStreamed = 0;
  private droppedPages = 0;
  private batchesCompleted = 0;
  private batchesAborted = 0;
  private lastUploadStats: PoolUploadStats = { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0 };
  private lastDemandCount = 0;
  private lastRawRequestedGroups = 0;
  private lastFeedbackFrame = 0;
  private lastInstallFrame = -100;
  private externalCoordinatorWake: (() => void) | null = null;
  private destroyed = false;

  constructor(meta: VgmMetadata, pool: IPagePool, instanceCount = 1) {
    this.meta = meta;
    this.pool = pool;
    this.totalNetworkBytes = meta.initialBytesDownloaded;
    this.totalWireBytes = meta.initialWireBytes;
    this.lastKnownPriorities = new Uint32Array(meta.header.totalPages);
    this.visitedGroupPrio = new Uint32Array(meta.header.totalGroups);
    const totalG = meta.header.totalGroups;
    this.groupPageIds = new Uint32Array(totalG);
    this.groupParentOff = new Uint32Array(totalG + 1);
    let totalDeps = 0;
    for (let g = 0; g < totalG; g++) {
      this.groupPageIds[g] = meta.groups[g].pageId;
      totalDeps += meta.groups[g].parentGroups.length;
    }
    this.groupParentFlat = new Uint32Array(totalDeps);
    let allEarlier = true;
    let allLater = true;
    let dOff = 0;
    for (let g = 0; g < totalG; g++) {
      this.groupParentOff[g] = dOff;
      const pg = meta.groups[g].parentGroups;
      for (let k = 0; k < pg.length; k++) {
        const p = pg[k];
        this.groupParentFlat[dOff++] = p;
        if (p >= g) allEarlier = false;
        if (p <= g) allLater = false;
      }
    }
    this.groupParentOff[totalG] = dOff;
    this.dagTopoOrder = allEarlier ? 1 : allLater ? -1 : 0;
    const poolAny = pool as unknown as {
      dag?: { childOff?: Uint32Array; childFlat?: Uint32Array };
      groupReady?: Uint8Array;
      pageToSlot?: Int32Array;
      pageToEntry?: unknown[];
    };
    if (poolAny.dag?.childOff && poolAny.dag?.childFlat) {
      this.groupChildOff = poolAny.dag.childOff;
      this.groupChildFlat = poolAny.dag.childFlat;
    } else {
      let totalCh = 0;
      for (let g = 0; g < totalG; g++) totalCh += meta.groups[g].childGroups.length;
      this.groupChildOff = new Uint32Array(totalG + 1);
      this.groupChildFlat = new Uint32Array(totalCh);
      let cOff = 0;
      for (let g = 0; g < totalG; g++) {
        this.groupChildOff[g] = cOff;
        const ch = meta.groups[g].childGroups;
        for (let k = 0; k < ch.length; k++) this.groupChildFlat[cOff++] = ch[k];
      }
      this.groupChildOff[totalG] = cOff;
    }
    this.poolGroupReady = poolAny.groupReady ?? null;
    this.poolPageToSlot = poolAny.pageToSlot ?? null;
    this.poolPageToEntry = poolAny.pageToEntry ?? null;
    const totalP = meta.header.totalPages;
    this.rawPageDemandArr = new Uint32Array(totalP);
    this.missingKeysScratch = new Float64Array(totalP);
    this.readyKeyScratch = new Uint32Array(totalP);
    this.protectedStampArr = new Uint32Array(totalP);
    this.admittedStampArr = new Uint32Array(totalP);
    this.demandCovStamp = new Uint32Array(totalG);
    this.demandBypassStamp = new Uint32Array(totalG);
    this.busyPageStamp = new Uint32Array(totalP);
    this.prevDemandStamp = new Uint32Array(totalP);
    this.pendingIdsScratch = new Uint32Array(totalP);
    this.pendingPriosScratch = new Uint32Array(totalP);
    this.lookaheadGroupPrio = new Uint32Array(totalG);
    this.lookaheadGroupStamp = new Uint32Array(totalG);
    this.lookaheadVisitStamp = new Uint32Array(totalG);
    this.lookaheadQueue = new Int32Array(totalG);
    this.zeroGroupRequests = new Uint32Array(totalG);
    for (let g = 0; g < totalG; g++) {
      if (meta.groups[g].parentGroups.length === 0) {
        this.rootGroupIds.push(g);
      }
    }
    if (this.rootGroupIds.length === 0 && totalG > 0) {
      this.rootGroupIds.push(meta.header.rootGroupId);
    }
    this.pageLodArr = new Uint8Array(totalP);
    this.pageByteSizeArr = new Uint32Array(totalP);
    for (let pid = 0; pid < totalP; pid++) {
      this.pageLodArr[pid] = meta.pages[pid].lodLevel & 0xff;
      this.pageByteSizeArr[pid] = meta.pages[pid].byteSize;
    }
    this.groupLodArr = new Uint8Array(totalG);
    for (let g = 0; g < totalG; g++) {
      this.groupLodArr[g] = meta.groups[g].lodLevel & 0xff;
    }
    // Keep ONLY the top 2 non-root coarse LOD tiers as tiny Wave-1 silhouette/Hi-Z checkpoints &
    // eviction firebreaks (~4-15 pages/asset on multi-asset worlds -> -26% to -29% wire & 4G convergence!)
    let maxNonRootLod = 0;
    for (let pid = meta.header.rootPageCount; pid < totalP; pid++) {
      const l = this.pageLodArr[pid];
      if (l > maxNonRootLod) maxNonRootLod = l;
    }
    this.ghostBypassMaxLod = Math.max(0, maxNonRootLod - 2);
    void instanceCount;
    // Align spatial subtree patch ID directly with the ghost-bypass activation root (`ghostBypassMaxLod`):
    // finishing all pages of the highest-error foreground patch first activates full LOD 0 in early waves!
    this.pageSubtreeId = new Uint32Array(totalP);
    this.subtreeMaxPrio = new Uint32Array(totalG);
    this.subtreePrioStamp = new Uint32Array(totalG);
    const targetSubtreeLod = Math.max(1, this.ghostBypassMaxLod);
    for (let pid = 0; pid < totalP; pid++) {
      const grps = meta.pages[pid].groups;
      if (grps.length === 0) continue;
      let cur = grps[0];
      for (let steps = 0; steps < 10; steps++) {
        if (meta.groups[cur].lodLevel >= targetSubtreeLod) break;
        const pars = meta.groups[cur].parentGroups;
        if (pars.length === 0) break;
        cur = pars[0];
      }
      this.pageSubtreeId[pid] = cur;
    }
    if ('committedBlocksProvider' in pool && 'pageBlocks' in pool) {
      const p = pool as unknown as {
        pageBlocks: Uint16Array;
        committedBlocksProvider: (() => number) | null;
        inFlightReadyBlocksProvider: (() => number) | null;
      };
      this.poolPageBlocks = p.pageBlocks;
      const refreshBlocks = () => {
        if (!this.blocksCacheDirty) return;
        const pb = this.poolPageBlocks!;
        let inFlReady = 0;
        for (const pid of this.inFlightPages) inFlReady += pb[pid];
        for (const pid of this.readyToInstall.keys()) {
          if (!this.inFlightPages.has(pid) && this.pageDemandPriorities.has(pid)) inFlReady += pb[pid];
        }
        let queued = 0;
        for (const pid of this.pageDemandPriorities.keys()) {
          if (!this.inFlightPages.has(pid) && !this.readyToInstall.has(pid) && !this.pool.isResident(pid)) {
            queued += pb[pid];
          }
        }
        this.cachedInFlightReadyBlocks = inFlReady;
        this.cachedCommittedBlocks = inFlReady + queued;
        this.blocksCacheDirty = false;
      };
      p.inFlightReadyBlocksProvider = () => {
        refreshBlocks();
        return this.cachedInFlightReadyBlocks;
      };
      p.committedBlocksProvider = () => {
        refreshBlocks();
        return this.cachedCommittedBlocks;
      };
    }
  }

  setExternalCoordinator(wakeFn: (() => void) | null): void {
    this.externalCoordinatorWake = wakeFn;
  }

  getPendingDemandHint(): number {
    return this.pageDemandPriorities.size;
  }

  /**
   * Zero-GC packed candidate collector for MultiAssetStreamCoordinator:
   * writes unboxed 53-bit integer Float64 sort keys directly into caller's Tier-0 (coarse lod >= 3) &
   * Tier-1 (subtree-coherent lod <= 2) Float64Arrays (0 temporary objects, 0 BigInt allocs!).
   */
  collectPendingPacked(
    memberIdx: number,
    tier0Keys: Float64Array,
    t0Pos: number,
    tier1Keys: Float64Array,
    t1Pos: number
  ): { t0: number; t1: number; remBytes: number } {
    const demand = this.pageDemandPriorities;
    if (demand.size === 0) return { t0: t0Pos, t1: t1Pos, remBytes: 0 };

    const inFl = this.inFlightPages;
    const rdy = this.readyToInstall;
    const pSlot = this.poolPageToSlot;
    const pEntry = this.poolPageToEntry;
    const pool = this.pool;
    const pLod = this.pageLodArr;
    const pBytes = this.pageByteSizeArr;
    const stIds = this.pageSubtreeId;
    const stMax = this.subtreeMaxPrio;
    const stStamp = this.subtreePrioStamp;
    let sGen = ++this.subtreePrioGen;
    if (sGen >= 0x7fffffff) {
      stStamp.fill(0);
      this.subtreePrioGen = 1;
      sGen = 1;
    }

    const pIds = this.pendingIdsScratch;
    const pPrios = this.pendingPriosScratch;
    let n = 0;
    let remBytes = 0;
    for (const [pid, prio] of demand.entries()) {
      if (pEntry !== null) {
        if (pEntry[pid] !== null) continue;
      } else if (pSlot !== null) {
        if (pSlot[pid] >= 0) continue;
      } else if (pool.isResident(pid)) {
        continue;
      }
      if (inFl.has(pid) || rdy.has(pid)) continue;
      const lod = pLod[pid];
      if (lod <= 2) {
        const sid = stIds[pid];
        if (stStamp[sid] !== sGen || prio > stMax[sid]) {
          stStamp[sid] = sGen;
          stMax[sid] = prio;
        }
      }
      pIds[n] = pid;
      pPrios[n] = prio;
      remBytes += pBytes[pid];
      n++;
    }
    if (n === 0) return { t0: t0Pos, t1: t1Pos, remBytes: 0 };

    const m0 = memberIdx & 255;
    const m1 = (memberIdx & 63) * 8589934592; // * 2^33
    for (let i = 0; i < n; i++) {
      const pid = pIds[i];
      const prio = pPrios[i] & 0x0fffffff;
      const lod = pLod[pid];
      if (lod >= 3) {
        // Tier 0 (53 bits): invLod(5) * 2^48 + invPrioTop24(24) * 2^24 + pageId(16) * 256 + memberIdx(8)
        const invLod = (31 - lod) & 31;
        const invPrioTop24 = (0x0fffffff - prio) >>> 4;
        tier0Keys[t0Pos++] =
          invLod * 281474976710656 +
          invPrioTop24 * 16777216 +
          (pid & 0xffff) * 256 +
          m0;
      } else {
        // Tier 1 (53 bits): invSubTop14(14) * 2^39 + memberIdx(6) * 2^33 + subtreeId(15) * 2^18 + (3-lod)(2) * 2^16 + pageId(16)
        const sid = stIds[pid];
        const subPrio = stMax[sid] & 0x0fffffff;
        const invSubTop14 = (0x0fffffff - subPrio) >>> 14;
        tier1Keys[t1Pos++] =
          invSubTop14 * 549755813888 +
          m1 +
          (sid & 0x7fff) * 262144 +
          ((3 - lod) & 3) * 65536 +
          (pid & 0xffff);
      }
    }
    return { t0: t0Pos, t1: t1Pos, remBytes };
  }

  collectPendingCandidates(): Array<{ pageId: number; lod: number; prio: number; subtreeId: number; subtreePrio: number }> {
    const out: Array<{ pageId: number; lod: number; prio: number; subtreeId: number; subtreePrio: number }> = [];
    let sGen = ++this.subtreePrioGen;
    if (sGen >= 0x7fffffff) {
      this.subtreePrioStamp.fill(0);
      this.subtreePrioGen = 1;
      sGen = 1;
    }
    const stIds = this.pageSubtreeId;
    const stMax = this.subtreeMaxPrio;
    const stStamp = this.subtreePrioStamp;
    for (const [pid, prio] of this.pageDemandPriorities.entries()) {
      if (this.pool.isResident(pid)) continue;
      if (this.inFlightPages.has(pid)) continue;
      if (this.readyToInstall.has(pid)) continue;
      const lod = this.meta.pages[pid].lodLevel;
      const sid = stIds[pid];
      if (lod <= 2) {
        if (stStamp[sid] !== sGen || prio > stMax[sid]) {
          stStamp[sid] = sGen;
          stMax[sid] = prio;
        }
      }
      out.push({ pageId: pid, lod, prio, subtreeId: sid, subtreePrio: prio });
    }
    for (let i = 0; i < out.length; i++) {
      const c = out[i];
      if (c.lod <= 2) {
        c.subtreePrio = stMax[c.subtreeId];
      }
    }
    return out;
  }

  hasAnyDemanded(pageIds: number[]): boolean {
    for (let i = 0; i < pageIds.length; i++) {
      if (this.pageDemandPriorities.has(pageIds[i])) return true;
    }
    return false;
  }

  markExternalInFlight(pageIds: number[]): void {
    for (let i = 0; i < pageIds.length; i++) {
      this.inFlightPages.add(pageIds[i]);
    }
    this.blocksCacheDirty = true;
  }

  clearExternalInFlight(pageIds: number[], aborted = false): void {
    for (let i = 0; i < pageIds.length; i++) {
      this.inFlightPages.delete(pageIds[i]);
    }
    if (aborted) this.batchesAborted++;
    this.blocksCacheDirty = true;
  }

  onExternalBatchDecoded(
    decoded: Array<{ pageId: number; payload: Uint8Array }>,
    wireBytesShare: number,
    rawBytesShare: number
  ): void {
    if (this.destroyed) return;
    this.totalWireBytes += wireBytesShare;
    this.totalNetworkBytes += rawBytesShare;
    for (let i = 0; i < decoded.length; i++) {
      this.readyToInstall.set(decoded[i].pageId, decoded[i].payload);
      this.pagesStreamed++;
    }
    this.batchesCompleted++;
    this.blocksCacheDirty = true;
  }

  putVgsGapPages(gapPages: Array<{ pageId: number; raw: Uint8Array }>): void {
    for (let i = 0; i < gapPages.length; i++) {
      const gp = gapPages[i];
      if (!this.pool.isResident(gp.pageId)) {
        this.vgsGapCache.put(gp.pageId, gp.raw);
      }
    }
  }

  getPendingInstallCount(): number {
    return this.readyToInstall.size;
  }

  clearLookaheadDemand(): void {
    this.lookaheadGroupList.length = 0;
    this.lookaheadGroupGen++;
    if (this.lookaheadGroupGen >= 0x7fffffff) {
      this.lookaheadGroupStamp.fill(0);
      this.lookaheadGroupGen = 1;
    }
  }

  /**
   * Pure CPU top-down Group-DAG BFS from a lookahead world position.
   * Records lower-priority prefetch group hints (strictly capped below on-screen GPU demand)
   * with zero allocations and bounded per-instance visit budget.
   */
  addLookaheadDemandForInstance(
    lookPosX: number,
    lookPosY: number,
    lookPosZ: number,
    projScale: number,
    effThreshPx: number,
    prioScale: number,
    maxLookaheadPrio: number,
    modelMat: Float32Array | null = null,
    modelOffset = 0,
    maxScale = 1.0,
    visitBudget = 1536
  ): void {
    if (this.destroyed || projScale <= 0 || effThreshPx <= 0) return;
    const bounds = this.meta.groupBounds;
    const cOff = this.groupChildOff;
    const cFlat = this.groupChildFlat;
    const rootGid = this.meta.header.rootGroupId;

    let vGen = ++this.lookaheadVisitGen;
    if (vGen >= 0x7fffffff) {
      this.lookaheadVisitStamp.fill(0);
      this.lookaheadVisitGen = 1;
      vGen = 1;
    }
    const vStamp = this.lookaheadVisitStamp;
    const queue = this.lookaheadQueue;
    const laStamp = this.lookaheadGroupStamp;
    const laPrio = this.lookaheadGroupPrio;
    const laGen = this.lookaheadGroupGen;
    const laList = this.lookaheadGroupList;

    const m0 = modelMat ? modelMat[modelOffset + 0] : 1;
    const m1 = modelMat ? modelMat[modelOffset + 1] : 0;
    const m2 = modelMat ? modelMat[modelOffset + 2] : 0;
    const m4 = modelMat ? modelMat[modelOffset + 4] : 0;
    const m5 = modelMat ? modelMat[modelOffset + 5] : 1;
    const m6 = modelMat ? modelMat[modelOffset + 6] : 0;
    const m8 = modelMat ? modelMat[modelOffset + 8] : 0;
    const m9 = modelMat ? modelMat[modelOffset + 9] : 0;
    const m10 = modelMat ? modelMat[modelOffset + 10] : 1;
    const m12 = modelMat ? modelMat[modelOffset + 12] : 0;
    const m13 = modelMat ? modelMat[modelOffset + 13] : 0;
    const m14 = modelMat ? modelMat[modelOffset + 14] : 0;

    let qHead = 0;
    let qTail = 0;
    for (let i = 0; i < this.rootGroupIds.length; i++) {
      const rg = this.rootGroupIds[i];
      vStamp[rg] = vGen;
      queue[qTail++] = rg;
    }

    let visits = 0;
    while (qHead < qTail && visits < visitBudget) {
      const g = queue[qHead++];
      visits++;

      const bOff = g * 5;
      const lx = bounds[bOff + 0];
      const ly = bounds[bOff + 1];
      const lz = bounds[bOff + 2];
      const lr = bounds[bOff + 3];
      const le = bounds[bOff + 4];

      let wx: number, wy: number, wz: number;
      if (modelMat) {
        wx = m0 * lx + m4 * ly + m8 * lz + m12;
        wy = m1 * lx + m5 * ly + m9 * lz + m13;
        wz = m2 * lx + m6 * ly + m10 * lz + m14;
      } else {
        wx = lx;
        wy = ly;
        wz = lz;
      }
      const dx = wx - lookPosX;
      const dy = wy - lookPosY;
      const dz = wz - lookPosZ;
      const dist = Math.hypot(dx, dy, dz);
      const worldR = lr * maxScale;
      const denom = dist - worldR > 0.08 ? dist - worldR : 0.08;
      const isRoot = g === rootGid || le >= 1e20;
      const errPx = isRoot ? 1e20 : (le * maxScale * projScale) / denom;

      if (!isRoot && errPx <= effThreshPx) {
        continue;
      }

      const cs = cOff[g];
      const ce = cOff[g + 1];
      let anyChildQualifies = false;
      for (let ci = cs; ci < ce; ci++) {
        const cg = cFlat[ci];
        const cb = cg * 5;
        const ceErr = bounds[cb + 4];
        const clx = bounds[cb + 0];
        const cly = bounds[cb + 1];
        const clz = bounds[cb + 2];
        const cwr = bounds[cb + 3] * maxScale;
        let cwx: number, cwy: number, cwz: number;
        if (modelMat) {
          cwx = m0 * clx + m4 * cly + m8 * clz + m12;
          cwy = m1 * clx + m5 * cly + m9 * clz + m13;
          cwz = m2 * clx + m6 * cly + m10 * clz + m14;
        } else {
          cwx = clx;
          cwy = cly;
          cwz = clz;
        }
        const cd = Math.hypot(cwx - lookPosX, cwy - lookPosY, cwz - lookPosZ);
        const cDenom = cd - cwr > 0.08 ? cd - cwr : 0.08;
        const cErrPx = (ceErr * maxScale * projScale) / cDenom;
        if (cErrPx > effThreshPx) {
          anyChildQualifies = true;
          if (vStamp[cg] !== vGen) {
            vStamp[cg] = vGen;
            queue[qTail++] = cg;
          }
        }
      }

      // Record non-root target-cut / frontier groups for prefetch!
      if (!isRoot && !anyChildQualifies) {
        const rawP = Math.floor(errPx * 1024.0 * prioScale);
        const p = rawP < 1 ? 1 : rawP > maxLookaheadPrio ? maxLookaheadPrio : rawP;
        if (laStamp[g] !== laGen) {
          laStamp[g] = laGen;
          laPrio[g] = p;
          laList.push(g);
        } else if (p > laPrio[g]) {
          laPrio[g] = p;
        }
      }
    }
  }

  /**
   * Phase 1 of zero-GC GPU feedback: scans missing groups, walks ancestor cones, stamps protected resident
   * pages directly into a flat Uint32Array (zero Set allocs), and sorts missing candidates with native V8
   * TypedArray.sort(). Calling Phase 1 on ALL slices before Phase 2 lets SharedGpuPageArena build its
   * exact-span admission cache ONCE per frame across all assets!
   */
  collectFeedbackDemand(
    groupRequests: Uint32Array,
    pageLastUsed: Uint32Array,
    currentFrame = 0,
    reportedRequestedGroups = -1,
    skipUpdateLastUsed = false
  ): void {
    if (this.destroyed) return;
    this.lastFeedbackFrame = Math.max(this.lastFeedbackFrame, currentFrame);
    this.pendingHasDemand = false;
    this.missingKeysCount = 0;
    this.pendingAlreadyCommitted = 0;

    if (!skipUpdateLastUsed) {
      this.pool.updateLastUsedFromGpu(pageLastUsed, currentFrame);
    }

    const useStampPool = 'setProtectedStamp' in this.pool && 'filterAdmissiblePacked' in this.pool;
    const pGen = ++this.protectedStampGen;
    if (pGen >= 0x7fffffff) {
      this.protectedStampArr.fill(0);
      this.protectedStampGen = 1;
    }
    const curPGen = this.protectedStampGen;

    // Zero-scan fast-path when GPU reported 0 missing groups AND no lookahead prefetch hints exist!
    const hasLookahead = this.lookaheadGroupList.length > 0;
    if (reportedRequestedGroups === 0 && !hasLookahead) {
      if (useStampPool) {
        (this.pool as unknown as { setProtectedStamp: (s: Uint32Array | null, g: number) => void }).setProtectedStamp(
          this.protectedStampArr,
          curPGen
        );
      } else {
        this.protectedAncestors.clear();
      }
      this.lastDemandCount = 0;
      this.lastRawRequestedGroups = 0;
      if (this.pageDemandPriorities.size > 0) {
        this.pageDemandPriorities.clear();
        this.blocksCacheDirty = true;
      }
      return;
    }

    // Avoid reading stale cpuGroupRequests when feedback ring skipped copying it on 0 GPU requests!
    const reqArr = reportedRequestedGroups === 0 ? this.zeroGroupRequests : groupRequests;

    // 1. Collect missing visible groups & walk ONLY their narrow 1-2 parent group cone!
    // When DAG groups are topologically ordered (pg < g or pg > g), a single non-recursive linear pass
    // visits every group at most ONCE with its final max priority (exact O(V + E), zero re-walks!).
    const visitedPrio = this.visitedGroupPrio;
    const visitedList = this.visitedGroupList;
    const rawDemand = this.rawPageDemandArr;
    const rawList = this.rawPageDemandList;
    visitedList.length = 0;
    rawList.length = 0;
    const protectedRes = useStampPool ? null : this.protectedAncestors;
    if (protectedRes) protectedRes.clear();
    const protStamp = this.protectedStampArr;
    const totalGroups = this.meta.header.totalGroups;

    // Expand demanded groups into minimal watertight ghost-bypassed ancestor cones (zero-GC linear scan!):
    // Bit 31 (0x80000000) in groupRequests[g] marks direct target-cut draw requests (never bypassed!);
    // bit 31 == 0 marks fallback-child hints (bypassed whenever all childGroups are covered!).
    let cGen = ++this.demandCovGen;
    if (cGen >= 0x7fffffff) {
      this.demandCovStamp.fill(0);
      this.demandBypassStamp.fill(0);
      this.demandCovGen = 1;
      cGen = 1;
    }
    const covStamp = this.demandCovStamp;
    const bypStamp = this.demandBypassStamp;
    const canBypass = this.meta.groupCanBypass;
    const gLod = this.groupLodArr;
    // On an ultra-tight single-asset pool (< 45% of asset pages), multi-viewpoint sessions churn
    // continuously and benefit from a solid resident coarse pyramid (avoiding bypass-collapse on
    // eviction while keeping instant 31+ dB PSNR@250ms & minimal revisit wire!).
    const poolHasFree = this.pool.hasFreeSlots();
    const tightSingleAsset = this.pool.maxSlots < this.meta.header.totalPages * 0.45;
    const maxBypassLod = tightSingleAsset ? -1 : this.ghostBypassMaxLod;
    const enforceAdmittedBypass = !poolHasFree && this.lastAdmissionClipped;

    // Stamp inFlight + readyToInstall pages ONCE (~100 entries) so the 60,000-group DAG loop
    // uses O(1) Uint32Array reads instead of Set.has / Map.has hashes!
    let bGen = ++this.busyPageGen;
    if (bGen >= 0x7fffffff) {
      this.busyPageStamp.fill(0);
      this.busyPageGen = 1;
      bGen = 1;
    }
    const busyStamp = this.busyPageStamp;
    if (this.inFlightPages.size > 0) {
      for (const pid of this.inFlightPages) busyStamp[pid] = bGen;
    }
    if (this.readyToInstall.size > 0) {
      for (const pid of this.readyToInstall.keys()) busyStamp[pid] = bGen;
    }

    let pdGen = 0;
    const prevDemStamp = this.prevDemandStamp;
    if (enforceAdmittedBypass) {
      pdGen = ++this.prevDemandGen;
      if (pdGen >= 0x7fffffff) {
        prevDemStamp.fill(0);
        this.prevDemandGen = 1;
        pdGen = 1;
      }
      for (const pid of this.pageDemandPriorities.keys()) prevDemStamp[pid] = pdGen;
    }

    if (this.dagTopoOrder !== 0) {
      // Seed CPU lookahead prefetch groups directly into visitedPrio (bit 31 = 0 -> ghost-bypass friendly!).
      if (hasLookahead) {
        const laList = this.lookaheadGroupList;
        const laPrio = this.lookaheadGroupPrio;
        for (let i = 0; i < laList.length; i++) {
          const lg = laList[i];
          const lp = laPrio[lg];
          if (lp > visitedPrio[lg]) visitedPrio[lg] = lp;
        }
      }
      // Zero-closure, zero-virtual-call, zero-Map/Set flat CSR topological sweep!
      const gPages = this.groupPageIds;
      const pOff = this.groupParentOff;
      const pFlat = this.groupParentFlat;
      const cOff = this.groupChildOff;
      const cFlat = this.groupChildFlat;
      const pool = this.pool;
      const gReadyArr = this.poolGroupReady;
      const pToSlot = this.poolPageToSlot;
      const pToEntry = this.poolPageToEntry;
      const hasEvictEpoch = typeof pool.wasEvictedInCurrentEpoch === 'function';
      const reverse = this.dagTopoOrder === 1;
      const end4 = totalGroups - 3;

      for (let g = reverse ? totalGroups - 1 : 0; reverse ? g >= 0 : g < totalGroups; g += reverse ? -1 : 1) {
        if (reverse) {
          while (
            g >= 3 &&
            (reqArr[g] |
              visitedPrio[g] |
              reqArr[g - 1] |
              visitedPrio[g - 1] |
              reqArr[g - 2] |
              visitedPrio[g - 2] |
              reqArr[g - 3] |
              visitedPrio[g - 3]) === 0
          ) {
            g -= 4;
          }
          if (g < 0) break;
        } else {
          while (
            g < end4 &&
            (reqArr[g] |
              visitedPrio[g] |
              reqArr[g + 1] |
              visitedPrio[g + 1] |
              reqArr[g + 2] |
              visitedPrio[g + 2] |
              reqArr[g + 3] |
              visitedPrio[g + 3]) === 0
          ) {
            g += 4;
          }
          if (g >= totalGroups) break;
        }

        const rawReq = reqArr[g];
        const propP = visitedPrio[g];
        if (propP !== 0) visitedPrio[g] = 0;
        const reqP = rawReq & 0x0fffffff;
        const prio = reqP > propP ? reqP : propP;
        if (prio === 0) continue;

        const pid = gPages[g];
        const isReady = gReadyArr !== null ? gReadyArr[g] === 1 : pool.isGroupReady(g);
        const isRes =
          pToEntry !== null
            ? pToEntry[pid] !== null
            : pToSlot !== null
            ? pToSlot[pid] >= 0
            : pool.isResident(pid);

        if (isReady) {
          if (isRes) {
            if (protectedRes) protectedRes.add(pid);
            else protStamp[pid] = curPGen;
          }
          covStamp[g] = cGen;
          continue;
        }

        let bypassed = false;
        if (
          (rawReq & 0x80000000) === 0 &&
          propP > 0 &&
          canBypass[g] === 1 &&
          gLod[g] <= maxBypassLod &&
          !isRes &&
          busyStamp[pid] !== bGen
        ) {
          const cs = cOff[g];
          const ce = cOff[g + 1];
          let allChCovered = ce > cs;
          for (let ci = cs; ci < ce; ci++) {
            const cg = cFlat[ci];
            const cgCov = covStamp[cg] === cGen;
            const cgReady = gReadyArr !== null ? gReadyArr[cg] === 1 : pool.isGroupReady(cg);
            // STRICTLY require cgCov || cgReady (never resident-but-not-ready without demand!)
            if (!cgCov && !cgReady) {
              allChCovered = false;
              break;
            }
            if (!cgReady && bypStamp[cg] !== cGen) {
              const cgPid = gPages[cg];
              const cgRes =
                pToEntry !== null
                  ? pToEntry[cgPid] !== null
                  : pToSlot !== null
                  ? pToSlot[cgPid] >= 0
                  : pool.isResident(cgPid);
              if (!cgRes) {
                if (hasEvictEpoch && pool.wasEvictedInCurrentEpoch!(cgPid)) {
                  allChCovered = false;
                  break;
                }
                if (enforceAdmittedBypass && prevDemStamp[cgPid] !== pdGen && busyStamp[cgPid] !== bGen) {
                  allChCovered = false;
                  break;
                }
              }
            }
          }
          if (allChCovered) {
            bypassed = true;
            bypStamp[g] = cGen;
            for (let ci = cs; ci < ce; ci++) {
              const cgPid = gPages[cFlat[ci]];
              const cgRes =
                pToEntry !== null
                  ? pToEntry[cgPid] !== null
                  : pToSlot !== null
                  ? pToSlot[cgPid] >= 0
                  : pool.isResident(cgPid);
              if (cgRes) {
                if (protectedRes) protectedRes.add(cgPid);
                else protStamp[cgPid] = curPGen;
              }
            }
          }
        }

        if (!bypassed) {
          if (!isRes) {
            const existingP = rawDemand[pid];
            if (prio > existingP) {
              if (existingP === 0) rawList.push(pid);
              rawDemand[pid] = prio;
            }
          } else if (protectedRes) {
            protectedRes.add(pid);
          } else {
            protStamp[pid] = curPGen;
          }
        }
        covStamp[g] = cGen;

        const pStart = pOff[g];
        const pEnd = pOff[g + 1];
        const parentPrio = prio < 0x0fffffff ? prio + 1 : 0x0fffffff;
        for (let k = pStart; k < pEnd; k++) {
          const pg = pFlat[k];
          const pgReady = gReadyArr !== null ? gReadyArr[pg] === 1 : pool.isGroupReady(pg);
          if (pgReady) {
            const ppid = gPages[pg];
            const pRes =
              pToEntry !== null
                ? pToEntry[ppid] !== null
                : pToSlot !== null
                ? pToSlot[ppid] >= 0
                : pool.isResident(ppid);
            if (pRes) {
              if (protectedRes) protectedRes.add(ppid);
              else protStamp[ppid] = curPGen;
            }
          } else if (parentPrio > visitedPrio[pg]) {
            visitedPrio[pg] = parentPrio;
          }
        }
      }
    } else {
      // General fallback: 4-way unrolled sparse scan with exact early-exit + memoized DAG walk
      if (reportedRequestedGroups !== 0) {
        const targetNonZero = reportedRequestedGroups > 0 ? reportedRequestedGroups : 0x7fffffff;
        let foundNonZero = 0;
        let gid = 0;
        const end4 = totalGroups & ~3;
        for (; gid < end4; gid += 4) {
          const p0 = reqArr[gid] & 0x0fffffff;
          const p1 = reqArr[gid + 1] & 0x0fffffff;
          const p2 = reqArr[gid + 2] & 0x0fffffff;
          const p3 = reqArr[gid + 3] & 0x0fffffff;
          if ((p0 | p1 | p2 | p3) === 0) continue;
          if (p0 !== 0) {
            foundNonZero++;
            if (!this.pool.isGroupReady(gid)) {
              this.addGroupDemandWithAncestors(gid, p0, visitedPrio, visitedList, rawDemand, rawList, protectedRes, protStamp, curPGen);
            }
          }
          if (p1 !== 0) {
            foundNonZero++;
            if (!this.pool.isGroupReady(gid + 1)) {
              this.addGroupDemandWithAncestors(gid + 1, p1, visitedPrio, visitedList, rawDemand, rawList, protectedRes, protStamp, curPGen);
            }
          }
          if (p2 !== 0) {
            foundNonZero++;
            if (!this.pool.isGroupReady(gid + 2)) {
              this.addGroupDemandWithAncestors(gid + 2, p2, visitedPrio, visitedList, rawDemand, rawList, protectedRes, protStamp, curPGen);
            }
          }
          if (p3 !== 0) {
            foundNonZero++;
            if (!this.pool.isGroupReady(gid + 3)) {
              this.addGroupDemandWithAncestors(gid + 3, p3, visitedPrio, visitedList, rawDemand, rawList, protectedRes, protStamp, curPGen);
            }
          }
          if (foundNonZero >= targetNonZero) break;
        }
        if (foundNonZero < targetNonZero) {
          for (; gid < totalGroups; gid++) {
            const prio = reqArr[gid] & 0x0fffffff;
            if (prio === 0) continue;
            foundNonZero++;
            if (!this.pool.isGroupReady(gid)) {
              this.addGroupDemandWithAncestors(gid, prio, visitedPrio, visitedList, rawDemand, rawList, protectedRes, protStamp, curPGen);
            }
            if (foundNonZero >= targetNonZero) break;
          }
        }
      }
      if (hasLookahead) {
        const laList = this.lookaheadGroupList;
        const laPrio = this.lookaheadGroupPrio;
        for (let i = 0; i < laList.length; i++) {
          const lg = laList[i];
          if (!this.pool.isGroupReady(lg)) {
            this.addGroupDemandWithAncestors(lg, laPrio[lg], visitedPrio, visitedList, rawDemand, rawList, protectedRes, protStamp, curPGen);
          }
        }
      }
    }

    // Protect direct resident ancestor pages of currently in-flight / ready-to-install pages so
    // tight-pool admission can safely reclaim non-ancestor stale LOD>0 pages in parallel (0 drops, 0 serial trickles!)
    const pagesM = this.meta.pages;
    const pOffArr = this.groupParentOff;
    const pFlatArr = this.groupParentFlat;
    const gPagesArr = this.groupPageIds;
    const protectDirectParents = (pid: number) => {
      const grps = pagesM[pid].groups;
      for (let i = 0; i < grps.length; i++) {
        const g = grps[i];
        const pStart = pOffArr[g];
        const pEnd = pOffArr[g + 1];
        for (let k = pStart; k < pEnd; k++) {
          const ppid = gPagesArr[pFlatArr[k]];
          if (this.pool.isResident(ppid)) {
            if (protectedRes) protectedRes.add(ppid);
            else protStamp[ppid] = curPGen;
          }
        }
      }
    };
    if (this.inFlightPages.size > 0) {
      for (const pid of this.inFlightPages) protectDirectParents(pid);
    }
    if (this.readyToInstall.size > 0) {
      for (const pid of this.readyToInstall.keys()) protectDirectParents(pid);
    }

    if (useStampPool) {
      (this.pool as unknown as { setProtectedStamp: (s: Uint32Array | null, g: number) => void }).setProtectedStamp(
        protStamp,
        curPGen
      );
    }

    // 2. Cancel completely stale in-flight batches FIRST so they don't eat capacity budget!
    this.lastRawRequestedGroups = rawList.length;
    if (this.activeBatches.size > 0 && rawList.length > 0) {
      for (const batch of this.activeBatches.values()) {
        let stillWanted = false;
        for (let i = 0; i < batch.pageIds.length; i++) {
          if (rawDemand[batch.pageIds[i]] !== 0) {
            stillWanted = true;
            break;
          }
        }
        if (!stillWanted) {
          this.releaseNetworkSlot(batch);
          batch.controller.abort();
          this.activeBatches.delete(batch.id);
          for (const pid of batch.pageIds) this.inFlightPages.delete(pid);
          this.batchesAborted++;
          this.blocksCacheDirty = true;
        }
      }
    }

    // 3. Collect & sort missing candidates in zero-GC packed Float64Array (native V8 TypedArray.sort!)
    // Count ALL currently committed (in-flight + readyToInstall) pages — NOT only those still in
    // rawList — so pages occluded mid-flight still reserve their pool slot and never over-admit!
    let alreadyCommitted = this.inFlightPages.size;
    for (const pid of this.readyToInstall.keys()) {
      if (!this.inFlightPages.has(pid)) alreadyCommitted++;
    }
    const lastKnown = this.lastKnownPriorities;
    const pagesMeta = this.meta.pages;
    if (useStampPool) {
      const keys = this.missingKeysScratch;
      let mCount = 0;
      for (let i = 0; i < rawList.length; i++) {
        const pid = rawList[i];
        const prio = rawDemand[pid];
        lastKnown[pid] = prio;
        if (this.pool.isResident(pid)) continue;
        if (this.inFlightPages.has(pid) || this.readyToInstall.has(pid)) continue;
        // Exact 48-bit key inside 53-bit Float64: prio(28) | lod(4) | (65535 - pageId)(16)
        keys[mCount++] = prio * 1048576 + (pagesMeta[pid].lodLevel & 15) * 65536 + (65535 - pid);
      }
      if (mCount > 1) {
        keys.subarray(0, mCount).sort();
      }
      this.missingKeysCount = mCount;
    } else {
      const newMissing = this.newMissingScratch;
      newMissing.length = 0;
      for (let i = 0; i < rawList.length; i++) {
        const pid = rawList[i];
        const prio = rawDemand[pid];
        lastKnown[pid] = prio;
        if (this.pool.isResident(pid)) continue;
        if (this.inFlightPages.has(pid) || this.readyToInstall.has(pid)) continue;
        newMissing.push({ pageId: pid, lod: pagesMeta[pid].lodLevel, prio });
      }
      newMissing.sort((a, b) => {
        if (b.prio !== a.prio) return b.prio - a.prio;
        if (b.lod !== a.lod) return b.lod - a.lod;
        return a.pageId - b.pageId;
      });
    }

    for (let i = 0; i < visitedList.length; i++) {
      visitedPrio[visitedList[i]] = 0;
    }
    visitedList.length = 0;
    this.pendingAlreadyCommitted = alreadyCommitted;
    this.pendingHasDemand = true;
  }

  /**
   * Phase 2 of zero-GC GPU feedback: runs exact-capacity admission against the shared arena cache,
   * updates demandMap & O(1) block counters, and wakes the network queue!
   */
  finishFeedbackAdmission(currentFrame = 0): void {
    if (this.destroyed || !this.pendingHasDemand) return;
    this.pendingHasDemand = false;

    const rawDemand = this.rawPageDemandArr;
    const rawList = this.rawPageDemandList;
    const demandMap = this.pageDemandPriorities;
    const useStampPool = 'setProtectedStamp' in this.pool && 'filterAdmissiblePacked' in this.pool;

    if (useStampPool) {
      const aGen = ++this.admittedStampGen;
      if (aGen >= 0x7fffffff) {
        this.admittedStampArr.fill(0);
        this.admittedStampGen = 1;
      }
      const curAGen = this.admittedStampGen;
      const admitArr = this.admittedStampArr;
      (
        this.pool as unknown as {
          filterAdmissiblePacked: (
            keys: Float64Array,
            count: number,
            committed: number,
            frame: number,
            outStamp: Uint32Array,
            outGen: number
          ) => void;
        }
      ).filterAdmissiblePacked(
        this.missingKeysScratch,
        this.missingKeysCount,
        this.pendingAlreadyCommitted,
        currentFrame,
        admitArr,
        curAGen
      );

      demandMap.clear();
      let admittedNew = 0;
      for (let i = 0; i < rawList.length; i++) {
        const pid = rawList[i];
        const prio = rawDemand[pid];
        if (admitArr[pid] === curAGen) {
          demandMap.set(pid, prio);
          admittedNew++;
        } else if (this.inFlightPages.has(pid) || this.readyToInstall.has(pid)) {
          demandMap.set(pid, prio);
        }
        rawDemand[pid] = 0;
      }
      this.lastAdmissionClipped = this.missingKeysCount > 0 && admittedNew < this.missingKeysCount;
    } else {
      const newMissing = this.newMissingScratch;
      const missingCount = newMissing.length;
      const admitted = this.pool.filterAdmissibleCandidates(
        newMissing,
        this.pendingAlreadyCommitted,
        currentFrame,
        this.protectedAncestors
      );
      demandMap.clear();
      for (let i = 0; i < rawList.length; i++) {
        const pid = rawList[i];
        const prio = rawDemand[pid];
        if (admitted.has(pid) || this.inFlightPages.has(pid) || this.readyToInstall.has(pid)) {
          demandMap.set(pid, prio);
        }
        rawDemand[pid] = 0;
      }
      this.lastAdmissionClipped = missingCount > 0 && admitted.size < missingCount;
      newMissing.length = 0;
    }

    rawList.length = 0;
    this.missingKeysCount = 0;
    this.lastDemandCount = demandMap.size;
    this.blocksCacheDirty = true;

    this.pumpNetworkQueue();
  }

  onGpuFeedback(
    groupRequests: Uint32Array,
    pageLastUsed: Uint32Array,
    currentFrame = 0,
    reportedRequestedGroups = -1,
    skipUpdateLastUsed = false
  ): void {
    this.collectFeedbackDemand(groupRequests, pageLastUsed, currentFrame, reportedRequestedGroups, skipUpdateLastUsed);
    this.finishFeedbackAdmission(currentFrame);
  }

  private addGroupDemandWithAncestors(
    gid: number,
    prio: number,
    visitedGroupPrio: Uint32Array,
    visitedGroupList: number[],
    rawPageDemand: Uint32Array,
    rawPageDemandList: number[],
    protectedResident: Set<number> | null,
    protectedStamp: Uint32Array,
    protectedGen: number
  ): void {
    const prev = visitedGroupPrio[gid];
    if (prio <= prev) return; // O(V + E) memoization!
    if (prev === 0) visitedGroupList.push(gid);
    visitedGroupPrio[gid] = prio;

    const g = this.meta.groups[gid];
    if (!this.pool.isResident(g.pageId)) {
      const existingP = rawPageDemand[g.pageId];
      if (prio > existingP) {
        if (existingP === 0) rawPageDemandList.push(g.pageId);
        rawPageDemand[g.pageId] = prio;
      }
    } else if (protectedResident) {
      protectedResident.add(g.pageId);
    } else {
      protectedStamp[g.pageId] = protectedGen;
    }

    // Walk ONLY this visible group's own 1-2 parent groups (NEVER off-screen sibling groups!)
    for (let i = 0; i < g.parentGroups.length; i++) {
      const pg = g.parentGroups[i];
      if (!this.pool.isGroupReady(pg)) {
        // Keep pure pixel-error priority (tiny +1 tie-breaker so ancestor fetches ahead without LOD inversion!)
        this.addGroupDemandWithAncestors(
          pg,
          Math.min(0x0fffffff, prio + 1),
          visitedGroupPrio,
          visitedGroupList,
          rawPageDemand,
          rawPageDemandList,
          protectedResident,
          protectedStamp,
          protectedGen
        );
      } else if (protectedResident) {
        protectedResident.add(this.meta.groups[pg].pageId);
      } else {
        protectedStamp[this.meta.groups[pg].pageId] = protectedGen;
      }
    }
  }

  flushReadyInstalls(currentFrame: number, maxPagesOverride?: number): PoolUploadStats {
    if (this.readyToInstall.size === 0) {
      this.lastUploadStats = { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0, pagesRejected: 0 };
      return this.lastUploadStats;
    }

    const limit = maxPagesOverride ?? this.maxInstallsPerFrame;
    if (limit <= 0) {
      this.lastUploadStats = { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0, pagesRejected: 0 };
      return this.lastUploadStats;
    }

    // Zero-GC native Uint32Array sort: demanded pages FIRST (bit 16 = 0), then opportunistic (bit 16 = 1),
    // ordered by ascending pageId (coarse top-down). Eliminates Array.from + JS comparator Map.has() overhead!
    const readyKeys = this.readyKeyScratch;
    const demandMap = this.pageDemandPriorities;
    const pool = this.pool;
    let rCount = 0;
    let prevKey = -1;
    let sorted = true;
    for (const pid of this.readyToInstall.keys()) {
      if (pool.isResident(pid)) {
        this.readyToInstall.delete(pid);
        this.readyDeferCounts.delete(pid);
        continue;
      }
      const key = (demandMap.has(pid) ? 0 : 0x10000) | (pid & 0xffff);
      readyKeys[rCount++] = key;
      if (key < prevKey) sorted = false;
      prevKey = key;
    }
    if (rCount === 0) {
      this.lastUploadStats = { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0, pagesRejected: 0 };
      return this.lastUploadStats;
    }
    if (!sorted && rCount > 1) {
      readyKeys.subarray(0, rCount).sort();
    }

    const toInstall = this.toInstallScratch;
    toInstall.length = 0;
    const take = Math.min(limit, rCount);
    for (let i = 0; i < take; i++) {
      const pid = readyKeys[i] & 0xffff;
      const payload = this.readyToInstall.get(pid)!;
      const demandedPrio = demandMap.get(pid);
      const prio = demandedPrio !== undefined ? Math.max(1, demandedPrio) : 0;
      toInstall.push({ pageId: pid, payload, priority: prio });
    }

    if (toInstall.length === 0) {
      this.lastUploadStats = { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0, pagesRejected: 0 };
      return this.lastUploadStats;
    }

    const useStampPool = 'setProtectedStamp' in this.pool;
    const protArg = useStampPool ? undefined : this.protectedAncestors;
    const hasEpochStamp = 'stampRejectedEpoch' in this.pool;
    const stats = hasEpochStamp
      ? (
          this.pool as IPagePool & {
            stampRejectedEpoch: (pid: number) => void;
            installPagesBatch: (
              batch: Array<{ pageId: number; payload: Uint8Array; priority: number }>,
              currentFrame: number,
              pin?: boolean,
              protectedResidentPages?: Set<number>,
              stampRejectedEpoch?: boolean
            ) => PoolUploadStats;
          }
        ).installPagesBatch(toInstall, currentFrame, false, protArg, false)
      : this.pool.installPagesBatch(toInstall, currentFrame, false, protArg);

    if (hasEpochStamp && stats.rejectedPageIds && stats.rejectedPageIds.length > 0) {
      const rejSet = new Set(stats.rejectedPageIds);
      const stamper = this.pool as IPagePool & { stampRejectedEpoch: (pid: number) => void };
      let finalDrops = 0;
      for (const item of toInstall) {
        const pid = item.pageId;
        if (!rejSet.has(pid)) {
          this.readyToInstall.delete(pid);
          this.readyDeferCounts.delete(pid);
          continue;
        }
        const defers = this.readyDeferCounts.get(pid) ?? 0;
        const stillDemanded = this.pageDemandPriorities.has(pid);
        // Defer still-demanded pages past the 12-frame loadAge + 4G wave feedback grace window!
        if (stillDemanded && defers < 24) {
          this.readyDeferCounts.set(pid, defers + 1);
        } else {
          this.readyToInstall.delete(pid);
          this.readyDeferCounts.delete(pid);
          if (stillDemanded) {
            stamper.stampRejectedEpoch(pid);
          }
          finalDrops++;
        }
      }
      this.droppedPages += finalDrops;
    } else {
      this.droppedPages += stats.pagesRejected ?? 0;
      const hasDefers = this.readyDeferCounts.size > 0;
      for (let i = 0; i < toInstall.length; i++) {
        const pid = toInstall[i].pageId;
        this.readyToInstall.delete(pid);
        if (hasDefers) this.readyDeferCounts.delete(pid);
      }
    }

    this.lastUploadStats = stats;
    if (stats.pagesInstalled > 0 || (stats.pagesRejected ?? 0) > 0) {
      this.blocksCacheDirty = true;
    }
    if (stats.pagesInstalled > 0) {
      this.lastInstallFrame = currentFrame;
    }

    if (stats.pagesInstalled > 0 && this.pageDemandPriorities.size > 0) {
      this.pumpNetworkQueue();
    }
    return stats;
  }

  private releaseNetworkSlot(batch: ActiveBatch): void {
    if (batch.networkActive) {
      batch.networkActive = false;
      this.activeNetBatches = Math.max(0, this.activeNetBatches - 1);
    }
  }

  private pumpNetworkQueue(): void {
    if (this.destroyed) return;
    if (this.externalCoordinatorWake) {
      this.externalCoordinatorWake();
      return;
    }
    if (!this.vgsIndex) return;

    const simKey = `${this.netSim.delayMs}:${this.netSim.kbps}`;
    if (simKey !== this.lastNetSimKey) {
      this.lastNetSimKey = simKey;
      this.estVgsRttMs = this.netSim.delayMs > 0 ? this.netSim.delayMs : isRemoteHttpOrigin() ? 100 : 2;
    }
    const isRemoteWan = isRemoteHttpOrigin() && this.netSim.delayMs === 0;
    const maxNetPipe = isRemoteWan ? 20 : 12;
    const maxTotalActive = isRemoteWan ? 28 : 18;
    if (this.activeNetBatches >= maxNetPipe || this.activeBatches.size >= maxTotalActive) return;

    const candidates: Array<{ pageId: number; lod: number; prio: number; subtreeId: number; subtreePrio: number }> = [];
    let sGen = ++this.subtreePrioGen;
    if (sGen >= 0x7fffffff) {
      this.subtreePrioStamp.fill(0);
      this.subtreePrioGen = 1;
      sGen = 1;
    }
    const stIds = this.pageSubtreeId;
    const stMax = this.subtreeMaxPrio;
    const stStamp = this.subtreePrioStamp;
    for (const [pid, prio] of this.pageDemandPriorities.entries()) {
      if (this.pool.isResident(pid)) continue;
      if (this.inFlightPages.has(pid)) continue;
      if (this.readyToInstall.has(pid)) continue;
      const lod = this.meta.pages[pid].lodLevel;
      const sid = stIds[pid];
      if (lod <= 2) {
        if (stStamp[sid] !== sGen || prio > stMax[sid]) {
          stStamp[sid] = sGen;
          stMax[sid] = prio;
        }
      }
      candidates.push({ pageId: pid, lod, prio, subtreeId: sid, subtreePrio: prio });
    }

    if (candidates.length === 0) return;
    for (let i = 0; i < candidates.length; i++) {
      const c = candidates[i];
      if (c.lod <= 2) c.subtreePrio = stMax[c.subtreeId];
    }

    candidates.sort((a, b) => {
      const ca = a.lod >= 3 ? 0 : 1;
      const cb = b.lod >= 3 ? 0 : 1;
      if (ca !== cb) return ca - cb;
      if (ca === 0) {
        if (b.lod !== a.lod) return b.lod - a.lod;
        if (b.prio !== a.prio) return b.prio - a.prio;
        return a.pageId - b.pageId;
      }
      if (b.subtreePrio !== a.subtreePrio) return b.subtreePrio - a.subtreePrio;
      if (a.subtreeId !== b.subtreeId) return a.subtreeId - b.subtreeId;
      if (b.lod !== a.lod) return b.lod - a.lod;
      if (b.prio !== a.prio) return b.prio - a.prio;
      return a.pageId - b.pageId;
    });

    this.pumpStaticVgsQueue(candidates, maxNetPipe, maxTotalActive);
  }

  private pumpStaticVgsQueue(
    candidates: Array<{ pageId: number; lod: number; prio: number }>,
    maxNetPipe: number,
    maxTotalActive: number
  ): void {
    const vgsIndex = this.vgsIndex!;
    const wantedPids: number[] = new Array(candidates.length);
    const wantedRanks: number[] = new Array(candidates.length);
    for (let i = 0; i < candidates.length; i++) {
      wantedPids[i] = candidates[i].pageId;
      wantedRanks[i] = i;
    }

    // Strict 0-byte gap (1.000x waste) on fast/local links; adaptive RTT-proportional gap-bridging (+ 16 MB
    // compressed RAM cache for bridged 3D-Hilbert neighbors!) on 4G / high-RTT cloud CDN links!
    const maxGapBytes =
      this.netSim.delayMs > 0
        ? 8192
        : this.estVgsRttMs >= 95
        ? 24576
        : this.estVgsRttMs >= 28
        ? 8192
        : 0;
    const maxSpanBytes = maxGapBytes > 0 ? 384 * 1024 : 256 * 1024;

    const plans = planVgsRangesForAsset(
      this.meta,
      vgsIndex,
      this.vgsGapCache,
      wantedPids,
      wantedRanks,
      maxGapBytes,
      maxSpanBytes,
      this.netSim.delayMs,
      this.netSim.kbps
    );
    plans.sort((a, b) => {
      const la = a.wireSpanBytes === 0 ? 0 : 1;
      const lb = b.wireSpanBytes === 0 ? 0 : 1;
      if (la !== lb) return la - lb;
      const ca = a.hasCoarse ? 0 : 1;
      const cb = b.hasCoarse ? 0 : 1;
      if (ca !== cb) return ca - cb;
      return a.bestCandRank - b.bestCandRank;
    });

    for (let i = 0; i < plans.length; i++) {
      const pl = plans[i];
      const isLocal = pl.wireSpanBytes === 0;
      if (!isLocal && this.activeNetBatches >= maxNetPipe) break;
      if (this.activeBatches.size >= maxTotalActive) break;
      for (let j = 0; j < pl.pageIds.length; j++) {
        this.inFlightPages.add(pl.pageIds[j]);
      }
      void this.dispatchStaticVgsPlan(pl);
    }
  }

  private async dispatchStaticVgsPlan(plan: PlannedVgsRange): Promise<void> {
    const batchId = this.nextBatchId++;
    const controller = new AbortController();
    const isLocal = plan.wireSpanBytes === 0;
    const now = performance.now();
    const batch: ActiveBatch = {
      id: batchId,
      pageIds: plan.pageIds,
      controller,
      startedAt: now,
      estEndAt: now + (isLocal ? 2 : 35),
      rawBytes: plan.rawDecodedBytes,
      networkActive: !isLocal,
    };
    this.activeBatches.set(batchId, batch);
    if (!isLocal) this.activeNetBatches++;

    try {
      const decodePool = getSharedDecodePool();
      const res = await decodePool.fetchAndDecodeVgsRange(
        plan.spec,
        controller.signal,
        () => {
          if (!isLocal) {
            const fetchDurMs = performance.now() - batch.startedAt;
            this.estVgsRttMs =
              this.completedWaveBatches === 0
                ? fetchDurMs
                : this.estVgsRttMs * 0.65 + fetchDurMs * 0.35;
            this.completedWaveBatches++;
          }
          this.releaseNetworkSlot(batch);
          if (!this.destroyed && this.pageDemandPriorities.size > 0) {
            this.pumpNetworkQueue();
          }
        }
      );
      if (this.destroyed || controller.signal.aborted) return;
      this.totalWireBytes += res.wireBytes;
      this.totalNetworkBytes += res.rawBytes;
      if (res.gapPages && res.gapPages.length > 0) {
        this.putVgsGapPages(res.gapPages);
      }
      for (let i = 0; i < res.pages.length; i++) {
        this.readyToInstall.set(res.pages[i].pageId, res.pages[i].payload);
        this.pagesStreamed++;
      }
      this.batchesCompleted++;
    } catch (err: unknown) {
      if ((err as { name?: string })?.name !== 'AbortError') {
        console.warn('[streaming] Static VGS1 Range error:', err);
      }
    } finally {
      this.releaseNetworkSlot(batch);
      if (this.activeBatches.delete(batch.id)) {
        for (const pid of batch.pageIds) this.inFlightPages.delete(pid);
      }
      if (!this.destroyed && this.pageDemandPriorities.size > 0) {
        this.pumpNetworkQueue();
      }
    }
  }

  resetCountersAndAbort(): void {
    for (const b of this.activeBatches.values()) {
      this.releaseNetworkSlot(b);
      b.controller.abort();
    }
    this.activeBatches.clear();
    this.activeNetBatches = 0;
    this.completedWaveBatches = 0;
    this.estVgsRttMs = this.netSim.delayMs > 0 ? this.netSim.delayMs : isRemoteHttpOrigin() ? 100 : 2;
    this.inFlightPages.clear();
    this.pageDemandPriorities.clear();
    this.lastKnownPriorities.fill(0);
    this.readyToInstall.clear();
    this.readyDeferCounts.clear();
    this.protectedAncestors.clear();
    this.vgsGapCache.clear();
    this.blocksCacheDirty = true;
    this.pendingHasDemand = false;
    this.missingKeysCount = 0;
    this.totalNetworkBytes = this.meta.initialBytesDownloaded;
    this.totalWireBytes = this.meta.initialWireBytes;
    this.pagesStreamed = 0;
    this.droppedPages = 0;
    this.batchesCompleted = 0;
    this.batchesAborted = 0;
    this.lastDemandCount = 0;
    this.lastRawRequestedGroups = 0;
    this.lastInstallFrame = -100;
  }

  isConverged(): boolean {
    if (
      this.activeBatches.size > 0 ||
      this.inFlightPages.size > 0 ||
      this.readyToInstall.size > 0 ||
      this.pageDemandPriorities.size > 0 ||
      this.lastDemandCount > 0
    ) {
      return false;
    }
    // When the GPU pool is full, wait for fresh GPU feedback after the last install;
    // only wait through the eviction grace window if the GPU is still requesting missing groups!
    if (!this.pool.hasFreeSlots() && this.lastInstallFrame >= 0) {
      if (this.lastFeedbackFrame <= this.lastInstallFrame) {
        return false;
      }
      if (this.lastRawRequestedGroups > 0) {
        const hasCooldown =
          'hasPendingCooldownVictims' in this.pool
            ? (this.pool as unknown as { hasPendingCooldownVictims: () => boolean }).hasPendingCooldownVictims()
            : true;
        if (hasCooldown) {
          const settleFrames =
            'tightPoolSettleFrames' in this.pool
              ? (this.pool as unknown as { tightPoolSettleFrames: number }).tightPoolSettleFrames
              : 8;
          if (this.lastFeedbackFrame - this.lastInstallFrame < settleFrames) {
            return false;
          }
        }
      }
    }
    return true;
  }

  getStats(): StreamingStats {
    return {
      totalNetworkBytes: this.totalNetworkBytes,
      totalWireBytes: this.totalWireBytes,
      pagesStreamed: this.pagesStreamed,
      droppedPages: this.droppedPages,
      batchesCompleted: this.batchesCompleted,
      batchesAborted: this.batchesAborted,
      inFlightPages: this.inFlightPages.size,
      queuedPages: this.pageDemandPriorities.size,
      pendingInstallPages: this.readyToInstall.size,
      isConverged: this.isConverged(),
      lastUploadStats: this.lastUploadStats,
    };
  }

  destroy(): void {
    this.destroyed = true;
    for (const b of this.activeBatches.values()) {
      this.releaseNetworkSlot(b);
      b.controller.abort();
    }
    this.activeBatches.clear();
    this.activeNetBatches = 0;
    this.completedWaveBatches = 0;
    this.estVgsRttMs = this.netSim.delayMs > 0 ? this.netSim.delayMs : isRemoteHttpOrigin() ? 100 : 2;
    this.inFlightPages.clear();
    this.readyToInstall.clear();
  }
}
