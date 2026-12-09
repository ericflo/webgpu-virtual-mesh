import { getSharedDecodePool } from './decode-pool.ts';
import type { NetworkSimulationConfig, StreamingManager } from './streaming-manager.ts';
import {
  isRemoteHttpOrigin,
  planVgsRangesForAsset,
  type PlannedVgsRange,
} from './static-range-source.ts';

interface CoordinatedMember {
  assetId: string;
  streaming: StreamingManager;
}

interface ActiveGlobalBatch {
  id: number;
  items: Array<{ member: CoordinatedMember; pageIds: number[] }>;
  controller: AbortController;
  startedAt: number;
  rawBytes: number;
  pageCount: number;
  networkActive: boolean;
}

interface GlobalPlanEntry {
  member: CoordinatedMember;
  plan: PlannedVgsRange;
}

function compareGlobalPlans(a: GlobalPlanEntry, b: GlobalPlanEntry): number {
  const la = a.plan.wireSpanBytes === 0 ? 0 : 1;
  const lb = b.plan.wireSpanBytes === 0 ? 0 : 1;
  if (la !== lb) return la - lb;
  const ca = a.plan.hasCoarse ? 0 : 1;
  const cb = b.plan.hasCoarse ? 0 : 1;
  if (ca !== cb) return ca - cb;
  return a.plan.bestCandRank - b.plan.bestCandRank;
}

/**
 * Global Cross-Asset Static HTTP/2 Range Streaming Coordinator:
 * Merges all missing demanded pages across all assets in a multi-asset virtualized scene into ONE
 * global screen-space pixel-error priority queue (zero-GC 53-bit native TypedArray sort), then plans
 * optimal 3D-Hilbert coalesced `VGS1` HTTP/2 Range requests with RTT-adaptive gap bridging and
 * opportunistic 16 MB compressed gap-page RAM caching.
 */
export class MultiAssetStreamCoordinator {
  private members = new Map<string, CoordinatedMember>();
  private memberList: CoordinatedMember[] = [];
  private activeBatches = new Map<number, ActiveGlobalBatch>();
  private activeNetBatches = 0;
  private completedWaveBatches = 0;
  private estVgsRttMs = isRemoteHttpOrigin() ? 100 : 2;
  private nextBatchId = 1;
  private pumpScheduled = false;
  private destroyed = false;
  // Zero-GC reusable unboxed Float64Array sort buffers (53-bit exact int keys -> 0 objects, 0 BigInt allocs!)
  private tier0Keys = new Float64Array(4096);
  private tier1Keys = new Float64Array(16384);
  private perMemberPids: number[][] = [];
  private perMemberRanks: number[][] = [];
  private allPlans: GlobalPlanEntry[] = [];
  private nextPlan = 0;

  private lastSimDelayMs = 0;
  private lastSimKbps = 0;
  netSim: NetworkSimulationConfig = { delayMs: 0, kbps: 0 };

  register(assetId: string, streaming: StreamingManager): void {
    const member: CoordinatedMember = { assetId, streaming };
    this.members.set(assetId, member);
    this.memberList = Array.from(this.members.values()).sort((a, b) =>
      a.assetId < b.assetId ? -1 : a.assetId > b.assetId ? 1 : 0
    );
    streaming.setExternalCoordinator(() => this.schedulePump());
    this.invalidatePlans();
  }

  clear(): void {
    this.abortAll();
    this.members.clear();
    this.memberList.length = 0;
    this.perMemberPids.length = 0;
    this.perMemberRanks.length = 0;
    this.allPlans.length = 0;
  }

  private releaseNetworkSlot(batch: ActiveGlobalBatch): void {
    if (batch.networkActive) {
      batch.networkActive = false;
      this.activeNetBatches = Math.max(0, this.activeNetBatches - 1);
    }
  }

  abortAll(): void {
    this.invalidatePlans();
    for (const b of this.activeBatches.values()) {
      this.releaseNetworkSlot(b);
      b.controller.abort();
      for (const it of b.items) {
        it.member.streaming.clearExternalInFlight(it.pageIds);
      }
    }
    this.activeBatches.clear();
    this.activeNetBatches = 0;
    this.completedWaveBatches = 0;
    this.estVgsRttMs = this.netSim.delayMs > 0 ? this.netSim.delayMs : isRemoteHttpOrigin() ? 100 : 2;
  }

  /** Cancel any in-flight batch where ZERO pages across all assets are still demanded. */
  pruneStaleBatches(): void {
    if (this.activeBatches.size === 0) return;
    for (const batch of this.activeBatches.values()) {
      let anyWanted = false;
      for (const it of batch.items) {
        if (it.member.streaming.hasAnyDemanded(it.pageIds)) {
          anyWanted = true;
          break;
        }
      }
      if (!anyWanted) {
        this.releaseNetworkSlot(batch);
        batch.controller.abort();
        this.activeBatches.delete(batch.id);
        for (const it of batch.items) {
          it.member.streaming.clearExternalInFlight(it.pageIds, true);
        }
      }
    }
  }

  private invalidatePlans(): void {
    this.allPlans.length = 0;
    this.nextPlan = 0;
  }

  schedulePump(): void {
    // A new demand snapshot can reprioritize or cancel queued ranges.
    this.invalidatePlans();
    if (this.destroyed || this.pumpScheduled) return;
    this.pumpScheduled = true;
    queueMicrotask(() => {
      this.pumpScheduled = false;
      if (!this.destroyed) {
        this.pruneStaleBatches();
        this.pump();
      }
    });
  }

  private pump(): void {
    if (this.destroyed) return;
    if (this.netSim.delayMs !== this.lastSimDelayMs || this.netSim.kbps !== this.lastSimKbps) {
      this.invalidatePlans();
      this.lastSimDelayMs = this.netSim.delayMs;
      this.lastSimKbps = this.netSim.kbps;
      this.estVgsRttMs = this.netSim.delayMs > 0 ? this.netSim.delayMs : isRemoteHttpOrigin() ? 100 : 2;
    }
    const mList = this.memberList;
    if (mList.length === 0) return;

    const isRemoteWan = isRemoteHttpOrigin() && this.netSim.delayMs === 0;
    const maxNetPipe = isRemoteWan ? 24 : 16;
    const maxTotalActive = isRemoteWan ? 32 : 24;
    if (this.activeNetBatches >= maxNetPipe || this.activeBatches.size >= maxTotalActive) return;

    if (this.nextPlan === this.allPlans.length) {
      this.nextPlan = 0;
      this.allPlans.length = 0;
      this.planPendingRanges(mList);
    }
    // The ranges in one plan are disjoint. Refill free slots from it as workers
    // finish, without sorting and rebuilding all remaining ranges per callback.
    while (this.nextPlan < this.allPlans.length && this.activeBatches.size < maxTotalActive) {
      const { member, plan } = this.allPlans[this.nextPlan];
      if (plan.wireSpanBytes > 0 && this.activeNetBatches >= maxNetPipe) break;
      this.nextPlan++;
      member.streaming.markExternalInFlight(plan.pageIds);
      void this.dispatchStaticVgsPlan(member, plan);
    }
  }

  private planPendingRanges(mList: CoordinatedMember[]): void {
    const mCount = mList.length;
    let totalDemandHint = 0;
    for (let mi = 0; mi < mCount; mi++) {
      totalDemandHint += mList[mi].streaming.getPendingDemandHint();
    }
    if (totalDemandHint === 0) return;

    if (this.tier0Keys.length < totalDemandHint) {
      this.tier0Keys = new Float64Array(Math.max(totalDemandHint * 2, 4096));
    }
    if (this.tier1Keys.length < totalDemandHint) {
      this.tier1Keys = new Float64Array(Math.max(totalDemandHint * 2, 16384));
    }
    const t0Keys = this.tier0Keys;
    const t1Keys = this.tier1Keys;
    let t0Count = 0;
    let t1Count = 0;

    for (let mi = 0; mi < mCount; mi++) {
      const r = mList[mi].streaming.collectPendingPacked(mi, t0Keys, t0Count, t1Keys, t1Count);
      t0Count = r.t0;
      t1Count = r.t1;
    }
    const totalCands = t0Count + t1Count;
    if (totalCands === 0) return;

    if (t0Count > 1) t0Keys.subarray(0, t0Count).sort();
    if (t1Count > 1) t1Keys.subarray(0, t1Count).sort();

    const perMemberPids = this.perMemberPids;
    const perMemberRanks = this.perMemberRanks;
    while (perMemberPids.length < mCount) {
      perMemberPids.push([]);
      perMemberRanks.push([]);
    }
    for (let mi = 0; mi < mCount; mi++) {
      perMemberPids[mi].length = 0;
      perMemberRanks[mi].length = 0;
    }
    const cap = Math.min(totalCands, 1024);

    for (let idx = 0; idx < cap; idx++) {
      let mIdx: number;
      let pid: number;
      if (idx < t0Count) {
        const k = t0Keys[idx];
        const lo24 = k - Math.floor(k * (1 / 16777216)) * 16777216;
        mIdx = lo24 & 255;
        pid = (lo24 >>> 8) & 0xffff;
      } else {
        const k = t1Keys[idx - t0Count];
        const hi20 = Math.floor(k * (1 / 8589934592));
        mIdx = hi20 & 63;
        pid = (k - hi20 * 8589934592) & 0xffff;
      }
      perMemberPids[mIdx].push(pid);
      perMemberRanks[mIdx].push(idx);
    }

    const maxGapBytes =
      this.netSim.delayMs > 0
        ? 8192
        : this.estVgsRttMs >= 95
        ? 24576
        : this.estVgsRttMs >= 28
        ? 8192
        : 0;
    const maxSpanBytes =
      this.netSim.delayMs > 0
        ? 320 * 1024
        : maxGapBytes >= 24576
        ? 384 * 1024
        : maxGapBytes > 0
        ? 320 * 1024
        : 64 * 1024;

    const allPlans = this.allPlans;
    for (let mi = 0; mi < mCount; mi++) {
      const pids = perMemberPids[mi];
      if (pids.length === 0) continue;
      const member = mList[mi];
      const vgsIndex = member.streaming.vgsIndex;
      if (!vgsIndex) continue;
      const plans = planVgsRangesForAsset(
        member.streaming.meta,
        vgsIndex,
        member.streaming.vgsGapCache,
        pids,
        perMemberRanks[mi],
        maxGapBytes,
        maxSpanBytes,
        this.netSim.delayMs,
        this.netSim.kbps
      );
      for (let j = 0; j < plans.length; j++) {
        allPlans.push({ member, plan: plans[j] });
      }
    }

    // Prioritize instant 0 ms local/inline/gap-cache decodes first, then coarse-LOD spans, then global pixel-error priority!
    if (allPlans.length > 1) {
      allPlans.sort(compareGlobalPlans);
    }
  }

  private async dispatchStaticVgsPlan(
    member: CoordinatedMember,
    plan: PlannedVgsRange
  ): Promise<void> {
    const batchId = this.nextBatchId++;
    const controller = new AbortController();
    const isLocal = plan.wireSpanBytes === 0;
    const now = performance.now();
    const batch: ActiveGlobalBatch = {
      id: batchId,
      items: [{ member, pageIds: plan.pageIds }],
      controller,
      startedAt: now,
      rawBytes: plan.rawDecodedBytes,
      pageCount: plan.pageIds.length,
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
          if (!this.destroyed) {
            this.pump();
          }
        }
      );
      if (this.destroyed || controller.signal.aborted) return;
      if (res.gapPages && res.gapPages.length > 0) {
        member.streaming.putVgsGapPages(res.gapPages);
      }
      member.streaming.onExternalBatchDecoded(res.pages, res.wireBytes, res.rawBytes);
    } catch (err: unknown) {
      if ((err as { name?: string })?.name !== 'AbortError') {
        console.warn('[multi-stream] Static VGS1 Range error:', err);
      }
    } finally {
      this.releaseNetworkSlot(batch);
      if (this.activeBatches.delete(batch.id)) {
        member.streaming.clearExternalInFlight(plan.pageIds, controller.signal.aborted);
      }
      if (!this.destroyed) {
        this.pump();
      }
    }
  }

  destroy(): void {
    this.destroyed = true;
    this.abortAll();
    this.members.clear();
    this.memberList.length = 0;
    this.perMemberPids.length = 0;
    this.perMemberRanks.length = 0;
    this.allPlans.length = 0;
  }
}
