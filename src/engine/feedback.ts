export interface GpuFrameStats {
  visibleClusters: number;
  visibleTriangles: number;
  frustumCulled: number;
  backfaceCulled: number;
  fallbackClusters: number;
  requestedPages: number; // requested missing groups count
  occludedCulled: number;
}

export interface FeedbackSnapshot {
  frameIndex: number;
  stats: GpuFrameStats;
  groupRequests: Uint32Array;
  pageLastUsed: Uint32Array;
  bytesReadBack: number;
}

interface ReadbackSlot {
  buffer: GPUBuffer;
  state: 'idle' | 'mapping';
  frameIndex: number;
}

/**
 * Compact, throttled, double-buffered async GPU->CPU residency feedback reader.
 * Never blocks or awaits inside the render loop.
 */
export class GpuFeedbackRing {
  readonly totalPages: number;
  readonly totalGroups: number;
  readonly statsOffset = 0;
  readonly statsBytes = 32; // 8 x u32
  readonly reqOffset: number;
  readonly reqBytes: number;
  readonly useOffset: number;
  readonly useBytes: number;
  readonly totalSlotBytes: number;

  private slots: ReadbackSlot[];
  private nextSlotIdx = 0;
  private lastCopyFrame = -100;
  private epoch = 0;
  private latestSnapshot: FeedbackSnapshot | null = null;
  private destroyed = false;

  private cpuGroupRequests: Uint32Array;
  private cpuPageLastUsed: Uint32Array;

  constructor(device: GPUDevice, totalPages: number, totalGroups: number) {
    this.totalPages = totalPages;
    this.totalGroups = totalGroups;
    this.reqOffset = this.statsBytes;
    this.reqBytes = Math.max(4, totalGroups * 4);
    this.useOffset = this.reqOffset + this.reqBytes;
    this.useBytes = Math.max(4, totalPages * 4);
    this.totalSlotBytes = this.useOffset + this.useBytes;

    this.cpuGroupRequests = new Uint32Array(totalGroups);
    this.cpuPageLastUsed = new Uint32Array(totalPages);

    this.slots = [0, 1, 2].map((i) => ({
      buffer: device.createBuffer({
        label: `vgm-feedback-readback-${i}`,
        size: this.totalSlotBytes,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      }),
      state: 'idle',
      frameIndex: 0,
    }));
  }

  canEncode(frameIndex: number, minIntervalFrames: number): boolean {
    if (this.destroyed) return false;
    if (frameIndex - this.lastCopyFrame < minIntervalFrames) return false;
    for (let k = 0; k < this.slots.length; k++) {
      if (this.slots[(this.nextSlotIdx + k) % this.slots.length].state === 'idle') {
        return true;
      }
    }
    return false;
  }

  encodeIfReady(
    encoder: GPUCommandEncoder,
    statsBuffer: GPUBuffer,
    statsSrcOffset: number,
    groupRequestBuffer: GPUBuffer,
    pageLastUsedBuffer: GPUBuffer,
    frameIndex: number,
    minIntervalFrames: number
  ): number {
    if (this.destroyed) return -1;
    if (frameIndex - this.lastCopyFrame < minIntervalFrames) return -1;

    let slotIdx = -1;
    for (let k = 0; k < this.slots.length; k++) {
      const idx = (this.nextSlotIdx + k) % this.slots.length;
      if (this.slots[idx].state === 'idle') {
        slotIdx = idx;
        break;
      }
    }
    if (slotIdx < 0) return -1;

    const slot = this.slots[slotIdx];
    this.nextSlotIdx = (slotIdx + 1) % this.slots.length;
    this.lastCopyFrame = frameIndex;
    slot.frameIndex = frameIndex;

    encoder.copyBufferToBuffer(statsBuffer, statsSrcOffset, slot.buffer, this.statsOffset, this.statsBytes);
    encoder.copyBufferToBuffer(groupRequestBuffer, 0, slot.buffer, this.reqOffset, this.reqBytes);
    encoder.copyBufferToBuffer(pageLastUsedBuffer, 0, slot.buffer, this.useOffset, this.useBytes);

    return slotIdx;
  }

  beginAsyncReadback(
    slotIdx: number,
    onComplete?: (snap: FeedbackSnapshot) => void,
    onDropped?: () => void
  ): void {
    if (slotIdx < 0 || this.destroyed) {
      if (onDropped) onDropped();
      return;
    }
    const slot = this.slots[slotIdx];
    const myEpoch = this.epoch;
    slot.state = 'mapping';

    slot.buffer
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        if (this.destroyed || myEpoch !== this.epoch) {
          slot.buffer.unmap();
          slot.state = 'idle';
          if (onDropped) onDropped();
          return;
        }
        const mapped = slot.buffer.getMappedRange();
        const u32 = new Uint32Array(mapped);

        const stats: GpuFrameStats = {
          visibleClusters: u32[0],
          visibleTriangles: u32[1],
          frustumCulled: u32[2],
          backfaceCulled: u32[3],
          fallbackClusters: u32[4],
          requestedPages: u32[5],
          occludedCulled: u32[6],
        };

        const reqStart = this.reqOffset >>> 2;
        const useStart = this.useOffset >>> 2;
        // Skip dead zero-array copy (~40KB/asset) whenever GPU reported 0 missing groups!
        if (stats.requestedPages > 0) {
          this.cpuGroupRequests.set(u32.subarray(reqStart, reqStart + this.totalGroups));
        }
        this.cpuPageLastUsed.set(u32.subarray(useStart, useStart + this.totalPages));

        slot.buffer.unmap();
        slot.state = 'idle';

        const snap: FeedbackSnapshot = {
          frameIndex: slot.frameIndex,
          stats,
          groupRequests: this.cpuGroupRequests,
          pageLastUsed: this.cpuPageLastUsed,
          bytesReadBack: this.totalSlotBytes,
        };
        this.latestSnapshot = snap;
        if (onComplete) onComplete(snap);
      })
      .catch(() => {
        slot.state = 'idle';
        if (onDropped) onDropped();
      });
  }

  getLatest(): FeedbackSnapshot | null {
    return this.latestSnapshot;
  }

  clearLatest(): void {
    this.epoch++;
    this.latestSnapshot = null;
    this.lastCopyFrame = -100;
  }

  destroy(): void {
    this.destroyed = true;
    for (const s of this.slots) s.buffer.destroy();
  }
}

export interface CoalescedGroupLayout {
  totalPages: number;
  totalGroups: number;
}

export interface CoalescedGroupSource {
  statsBuffer: GPUBuffer;
  statsSrcOffset: number;
  groupRequestBuffer: GPUBuffer;
  groupReqSrcOffset?: number;
  pageLastUsedBuffer: GPUBuffer;
  pageUseSrcOffset?: number;
}

interface CoalescedGroupSlice {
  totalPages: number;
  totalGroups: number;
  statsOffset: number;
  reqOffset: number;
  reqBytes: number;
  useOffset: number;
  useBytes: number;
  totalBytes: number;
  cpuGroupRequests: Uint32Array;
  cpuPageLastUsed: Uint32Array;
}

/**
 * Single-IPC triple-buffered GPU->CPU feedback ring coalescing ALL asset groups in a multi-asset world
 * into ONE MAP_READ buffer & ONE mapAsync/unmap roundtrip per frame (15x fewer Chromium WebGPU IPCs!).
 */
export class CoalescedFeedbackRing {
  private readonly slices: CoalescedGroupSlice[];
  private readonly totalSlotBytes: number;
  private readonly slots: ReadbackSlot[];
  private nextSlotIdx = 0;
  private lastCopyFrame = -100;
  private epoch = 0;
  private latestSnapshots: Array<FeedbackSnapshot | null>;
  private destroyed = false;

  constructor(device: GPUDevice, layouts: CoalescedGroupLayout[]) {
    this.slices = [];
    this.latestSnapshots = new Array<FeedbackSnapshot | null>(layouts.length).fill(null);

    let off = 0;
    for (let i = 0; i < layouts.length; i++) {
      const totalPages = layouts[i].totalPages;
      const totalGroups = layouts[i].totalGroups;
      const statsOffset = off;
      const reqOffset = statsOffset + 32;
      const reqBytes = Math.max(4, totalGroups * 4);
      const useOffset = reqOffset + reqBytes;
      const useBytes = Math.max(4, totalPages * 4);
      const totalBytes = 32 + reqBytes + useBytes;
      off += totalBytes;

      this.slices.push({
        totalPages,
        totalGroups,
        statsOffset,
        reqOffset,
        reqBytes,
        useOffset,
        useBytes,
        totalBytes,
        cpuGroupRequests: new Uint32Array(totalGroups),
        cpuPageLastUsed: new Uint32Array(totalPages),
      });
    }

    this.totalSlotBytes = Math.max(32, off);
    this.slots = [0, 1, 2].map((i) => ({
      buffer: device.createBuffer({
        label: `vgm-coalesced-feedback-${i}`,
        size: this.totalSlotBytes,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      }),
      state: 'idle',
      frameIndex: 0,
    }));
  }

  canEncode(frameIndex: number, minIntervalFrames: number): boolean {
    if (this.destroyed || this.slices.length === 0) return false;
    if (frameIndex - this.lastCopyFrame < minIntervalFrames) return false;
    for (let k = 0; k < this.slots.length; k++) {
      if (this.slots[(this.nextSlotIdx + k) % this.slots.length].state === 'idle') {
        return true;
      }
    }
    return false;
  }

  encodeIfReady(
    encoder: GPUCommandEncoder,
    sources: CoalescedGroupSource[],
    frameIndex: number,
    minIntervalFrames: number
  ): number {
    if (this.destroyed || this.slices.length === 0) return -1;
    if (frameIndex - this.lastCopyFrame < minIntervalFrames) return -1;

    let slotIdx = -1;
    for (let k = 0; k < this.slots.length; k++) {
      const idx = (this.nextSlotIdx + k) % this.slots.length;
      if (this.slots[idx].state === 'idle') {
        slotIdx = idx;
        break;
      }
    }
    if (slotIdx < 0) return -1;

    const slot = this.slots[slotIdx];
    this.nextSlotIdx = (slotIdx + 1) % this.slots.length;
    this.lastCopyFrame = frameIndex;
    slot.frameIndex = frameIndex;

    const n = Math.min(this.slices.length, sources.length);
    for (let i = 0; i < n; i++) {
      const sl = this.slices[i];
      const src = sources[i];
      encoder.copyBufferToBuffer(src.statsBuffer, src.statsSrcOffset, slot.buffer, sl.statsOffset, 32);
      encoder.copyBufferToBuffer(src.groupRequestBuffer, src.groupReqSrcOffset ?? 0, slot.buffer, sl.reqOffset, sl.reqBytes);
      encoder.copyBufferToBuffer(src.pageLastUsedBuffer, src.pageUseSrcOffset ?? 0, slot.buffer, sl.useOffset, sl.useBytes);
    }
    return slotIdx;
  }

  beginAsyncReadback(
    slotIdx: number,
    onComplete?: (snaps: FeedbackSnapshot[]) => void
  ): void {
    if (slotIdx < 0 || this.destroyed) return;
    const slot = this.slots[slotIdx];
    const myEpoch = this.epoch;
    slot.state = 'mapping';

    slot.buffer
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        if (this.destroyed || myEpoch !== this.epoch) {
          slot.buffer.unmap();
          slot.state = 'idle';
          return;
        }
        const mapped = slot.buffer.getMappedRange();
        const u32 = new Uint32Array(mapped);
        const n = this.slices.length;
        const snaps = new Array<FeedbackSnapshot>(n);

        for (let i = 0; i < n; i++) {
          const sl = this.slices[i];
          const sOff = sl.statsOffset >>> 2;
          const stats: GpuFrameStats = {
            visibleClusters: u32[sOff + 0],
            visibleTriangles: u32[sOff + 1],
            frustumCulled: u32[sOff + 2],
            backfaceCulled: u32[sOff + 3],
            fallbackClusters: u32[sOff + 4],
            requestedPages: u32[sOff + 5],
            occludedCulled: u32[sOff + 6],
          };

          const reqStart = sl.reqOffset >>> 2;
          const useStart = sl.useOffset >>> 2;
          if (stats.requestedPages > 0) {
            sl.cpuGroupRequests.set(u32.subarray(reqStart, reqStart + sl.totalGroups));
          }
          sl.cpuPageLastUsed.set(u32.subarray(useStart, useStart + sl.totalPages));

          const snap: FeedbackSnapshot = {
            frameIndex: slot.frameIndex,
            stats,
            groupRequests: sl.cpuGroupRequests,
            pageLastUsed: sl.cpuPageLastUsed,
            bytesReadBack: sl.totalBytes,
          };
          this.latestSnapshots[i] = snap;
          snaps[i] = snap;
        }

        slot.buffer.unmap();
        slot.state = 'idle';

        if (onComplete) onComplete(snaps);
      })
      .catch(() => {
        slot.state = 'idle';
      });
  }

  getLatest(groupIdx: number): FeedbackSnapshot | null {
    return groupIdx >= 0 && groupIdx < this.latestSnapshots.length
      ? this.latestSnapshots[groupIdx]
      : null;
  }

  clearLatest(): void {
    this.epoch++;
    this.latestSnapshots.fill(null);
    this.lastCopyFrame = -100;
  }

  destroy(): void {
    this.destroyed = true;
    for (const s of this.slots) s.buffer.destroy();
  }
}
