import { getSharedDecodePool, type VgsRangeFetchSpec } from './decode-pool.ts';
import {
  gunzipArrayBuffer,
  parseVms1Meta,
  parseWmt1Bundle,
  type VgsAssetIndex,
} from './vgs-codec.ts';
import { parseVgmMetaPrefix, type VgmMetadata } from './vgm-format.ts';

let _staticBasePath = '/static-assets';

export function setStaticBasePath(basePath = '/static-assets'): void {
  _staticBasePath = basePath.replace(/\/+$/, '');
}

export function getStaticBasePath(): string {
  return _staticBasePath;
}

export function getStaticVgsUrl(assetId: string): string {
  return `${_staticBasePath}/vgs/${encodeURIComponent(assetId)}.vgs`;
}

/** True when running from a remote internet/CDN origin (HTTPS / HTTP/2 WAN) rather than localhost/loopback. */
export function isRemoteHttpOrigin(): boolean {
  if (typeof globalThis.location === 'undefined') return false;
  const host = globalThis.location.hostname;
  return Boolean(host && host !== '127.0.0.1' && host !== 'localhost' && host !== '::1' && host !== '[::1]');
}

export interface LoadedStaticAssetMeta {
  meta: VgmMetadata;
  vgsIndex: VgsAssetIndex;
}

/**
 * Fetch & decompress a single asset's `VMS1` gzipped metadata (`<base>/meta/<id>.vmt3.gz`)
 * and register its static rANS codebooks with the decode pool.
 */
export async function fetchStaticAssetMeta(assetId: string): Promise<LoadedStaticAssetMeta> {
  const url = `${_staticBasePath}/meta/${encodeURIComponent(assetId)}.vmt3.gz`;
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch static metadata ${url}: HTTP ${resp.status}`);
  }
  const gzBuf = await resp.arrayBuffer();
  const wireLen = gzBuf.byteLength;
  const rawBuf = await gunzipArrayBuffer(gzBuf);
  const parsed = parseVms1Meta(rawBuf, assetId);
  const meta = parseVgmMetaPrefix(assetId, parsed.vmt3Buf, wireLen);

  const pool = getSharedDecodePool();
  if (pool.available) {
    await pool.registerVgsAsset(
      assetId,
      parsed.vgsIndex.vgsFlags,
      parsed.vgsIndex.numCodebooks,
      parsed.vgsIndex.codebookBlob,
      meta.header.aabbExtent
    );
  }
  return { meta, vgsIndex: parsed.vgsIndex };
}

/**
 * Fetch an ENTIRE multi-asset world's metadata + root pages + Hilbert indexes + K static rANS codebooks
 * + inlined tiny assets (< 64 KB) in ONE SINGLE HTTP request (`<base>/meta/world_<worldId>.wmeta.gz`)!
 * Falls back cleanly to per-asset `.vmt3.gz` fetches if no world bundle exists.
 */
export async function fetchStaticWorldMetas(
  worldId: string,
  assetIds: string[],
  extraBundleIds?: string[]
): Promise<Map<string, LoadedStaticAssetMeta>> {
  const bundleIds =
    extraBundleIds && extraBundleIds.length > 0
      ? Array.from(new Set(extraBundleIds))
      : [worldId];
  const out = new Map<string, LoadedStaticAssetMeta>();
  const pool = getSharedDecodePool();
  const decoding = new Map<string, Promise<void>>();

  await Promise.all(
    bundleIds.map(async (bid) => {
      const bundleUrl = `${_staticBasePath}/meta/world_${encodeURIComponent(bid)}.wmeta.gz`;
      try {
        const resp = await fetch(bundleUrl);
        if (!resp.ok) return;
        const gzBuf = await resp.arrayBuffer();
        const totalWire = gzBuf.byteLength;
        const rawBuf = await gunzipArrayBuffer(gzBuf);
        const parsedMap = parseWmt1Bundle(rawBuf);

        let sumVmtBytes = 0;
        let matchCount = 0;
        for (const id of assetIds) {
          if (decoding.has(id)) continue;
          const p = parsedMap.get(id);
          if (p) {
            sumVmtBytes += p.vmt3Buf.byteLength;
            matchCount++;
          }
        }
        for (const id of assetIds) {
          if (decoding.has(id)) continue;
          const p = parsedMap.get(id);
          if (!p) continue;
          const share =
            sumVmtBytes > 0
              ? Math.round((totalWire * p.vmt3Buf.byteLength) / sumVmtBytes)
              : Math.round(totalWire / Math.max(1, matchCount));
          const decode = async () => {
            const meta = pool.available
              ? await pool.decodeMetadata(id, p.vmt3Buf, share)
              : parseVgmMetaPrefix(id, p.vmt3Buf, share);
            await pool.registerVgsAsset(
              id, p.vgsIndex.vgsFlags, p.vgsIndex.numCodebooks,
              p.vgsIndex.codebookBlob, meta.header.aabbExtent
            );
            out.set(id, { meta, vgsIndex: p.vgsIndex });
          };
          // Invalid bundled records use the same per-asset fallback as missing records.
          decoding.set(id, decode().catch(() => {}));
        }
      } catch {
        // Ignore missing/unreadable bundle and fall back to per-asset fetches below.
      }
    })
  );

  await Promise.all(decoding.values());
  const missing = assetIds.filter((id) => !out.has(id));
  if (missing.length > 0) {
    const extras = await Promise.all(missing.map((id) => fetchStaticAssetMeta(id)));
    for (let i = 0; i < missing.length; i++) {
      out.set(missing[i], extras[i]);
    }
  }
  return new Map(assetIds.map(id => [id, out.get(id)!]));
}

const WTX1_MAGIC = 0x31585457; // "WTX1" 1-request world PBR texture pack
const WTX1_MIMES = ['image/avif', 'image/webp', 'image/jpeg', 'image/png'] as const;
const _wtxDecoder = new TextDecoder();

/**
 * Parse a `WTX1` 1-request world texture pack into a map of original URL -> zero-copy encoded Blob.
 * Format: Header(12B: magic, count, reserved) + repeated [u16 urlLen, u16 mimeCode, u32 dataLen, urlUtf8, rawImgBytes].
 */
export function parseWtx1Bundle(buf: ArrayBuffer): Map<string, Blob> {
  const dv = new DataView(buf);
  const u8 = new Uint8Array(buf);
  if (buf.byteLength < 12 || dv.getUint32(0, true) !== WTX1_MAGIC) {
    throw new Error('Invalid WTX1 world texture pack magic');
  }
  const count = dv.getUint32(4, true);
  const out = new Map<string, Blob>();
  let off = 12;
  for (let i = 0; i < count; i++) {
    const urlLen = dv.getUint16(off, true);
    const mimeCode = dv.getUint16(off + 2, true);
    const dataLen = dv.getUint32(off + 4, true);
    off += 8;
    const url = _wtxDecoder.decode(u8.subarray(off, off + urlLen));
    off += urlLen;
    const mime = WTX1_MIMES[mimeCode] ?? 'image/avif';
    out.set(url, new Blob([u8.subarray(off, off + dataLen)], { type: mime }));
    off += dataLen;
  }
  return out;
}

/**
 * Fetch an ENTIRE multi-asset world's AVIF 4:4:4 PBR textures in ONE SINGLE immutable HTTP/2 request
 * (`<base>/tex/world_<worldId>.wtex`), eliminating 30-40 per-file WAN TTFB stalls!
 * Returns null cleanly if no pack exists so the caller falls back to individual URL fetches.
 */
export async function fetchStaticWorldTextures(
  worldId: string,
  extraBundleIds?: string[]
): Promise<Map<string, Blob> | null> {
  const bundleIds =
    extraBundleIds && extraBundleIds.length > 0
      ? Array.from(new Set(extraBundleIds))
      : [worldId];
  const merged = new Map<string, Blob>();
  await Promise.all(
    bundleIds.map(async (bid) => {
      const url = `${_staticBasePath}/tex/world_${encodeURIComponent(bid)}.wtex`;
      try {
        const resp = await fetch(url);
        if (!resp.ok) return;
        const buf = await resp.arrayBuffer();
        const parsed = parseWtx1Bundle(buf);
        for (const [k, v] of parsed) {
          if (!merged.has(k)) merged.set(k, v);
        }
      } catch {
        // Ignore missing bundle
      }
    })
  );
  return merged.size > 0 ? merged : null;
}

/**
 * Bounded LRU of compressed VGS1 records. It stores bridged neighbors and, for
 * single assets larger than their GPU pool, downloaded pages that may be evicted.
 */
export class VgsGapPageCache {
  private entries = new Map<number, Uint8Array>();
  private totalBytes = 0;
  private readonly maxBytes: number;

  constructor(maxBytes = 8 * 1024 * 1024) {
    this.maxBytes = maxBytes;
  }

  get(pageId: number): Uint8Array | undefined {
    const v = this.entries.get(pageId);
    if (v) {
      // Refresh LRU position
      this.entries.delete(pageId);
      this.entries.set(pageId, v);
    }
    return v;
  }

  take(pageId: number): Uint8Array | undefined {
    const v = this.entries.get(pageId);
    if (v) {
      this.entries.delete(pageId);
      this.totalBytes -= v.byteLength;
    }
    return v;
  }

  put(pageId: number, raw: Uint8Array): void {
    const existing = this.entries.get(pageId);
    if (existing) {
      this.totalBytes -= existing.byteLength;
      this.entries.delete(pageId);
    }
    while (this.totalBytes + raw.byteLength > this.maxBytes && this.entries.size > 0) {
      const oldestKey = this.entries.keys().next().value!;
      const oldestVal = this.entries.get(oldestKey)!;
      this.entries.delete(oldestKey);
      this.totalBytes -= oldestVal.byteLength;
    }
    if (raw.byteLength <= this.maxBytes) {
      this.entries.set(pageId, raw);
      this.totalBytes += raw.byteLength;
    }
  }

  clear(): void {
    this.entries.clear();
    this.totalBytes = 0;
  }
}

export interface PlannedVgsRange {
  /** Priority rank (smaller = higher priority, based on earliest wanted candidate in this span). */
  bestCandRank: number;
  /** Coarse-tier flag (true if any wanted page in this span has LOD >= 3). */
  hasCoarse: boolean;
  /** Total decoded bytes of wanted pages in this span. */
  rawDecodedBytes: number;
  /** Total wire bytes to be fetched over HTTP (0 for inline / gap-cache hits!). */
  wireSpanBytes: number;
  /** Wanted page IDs included in this Range / preloaded job. */
  pageIds: number[];
  /** Ready-to-dispatch worker fetch spec. */
  spec: VgsRangeFetchSpec;
}

/**
 * Plan optimal 3D-Hilbert coalesced HTTP Range requests (plus instant 0 ms inline / gap-cache hits!)
 * for a prioritized list of wanted `pageIds` belonging to ONE asset.
 */
export function planVgsRangesForAsset(
  meta: VgmMetadata,
  vgsIndex: VgsAssetIndex,
  gapCache: VgsGapPageCache | null,
  wantedPageIds: number[],
  wantedRanks: number[],
  maxGapBytes: number,
  maxSpanBytes: number,
  simDelayMs = 0,
  simKbps = 0,
  retainFetchedRange = false
): PlannedVgsRange[] {
  const plans: PlannedVgsRange[] = [];
  if (wantedPageIds.length === 0) return plans;

  // 1. Separate instant local hits (inlined tiny asset OR opportunistic gap-page RAM cache) -> 0 HTTP requests!
  const localPids: number[] = [];
  const localSlices: Uint8Array[] = [];
  const localRanks: number[] = [];

  const netItems: Array<{ pid: number; phys: number; rank: number }> = [];

  for (let i = 0; i < wantedPageIds.length; i++) {
    const pid = wantedPageIds[i];
    const rank = wantedRanks[i];
    const phys = vgsIndex.pidToPhys[pid];
    if (phys < 0) continue; // root page or invalid

    if (vgsIndex.inlineVgs) {
      const off = vgsIndex.physOffsets[phys];
      const len = vgsIndex.physBytes[phys];
      localPids.push(pid);
      localSlices.push(vgsIndex.inlineVgs.subarray(off, off + len));
      localRanks.push(rank);
      continue;
    }

    const cachedRaw = gapCache?.get(pid);
    if (cachedRaw) {
      localPids.push(pid);
      localSlices.push(cachedRaw);
      localRanks.push(rank);
      continue;
    }

    netItems.push({ pid, phys, rank });
  }

  // A whole cached view can contain hundreds of pages. Bound each worker job
  // by decoded size so the first pages reach the renderer while others decode.
  for (let first = 0; first < localPids.length;) {
    let end = first;
    let totalRaw = 0;
    let rawDecodedBytes = 0;
    let localBestRank = Infinity;
    let localHasCoarse = false;
    do {
      const pg = meta.pages[localPids[end]];
      rawDecodedBytes += pg.decodedByteSize;
      totalRaw += localSlices[end].byteLength;
      localBestRank = Math.min(localBestRank, localRanks[end]);
      localHasCoarse ||= pg.lodLevel >= 3;
      end++;
    } while (end < localPids.length && rawDecodedBytes < 128 * 1024);
    const pageIds = localPids.slice(first, end);
    const preloadedBuf = new ArrayBuffer(totalRaw);
    const preU8 = new Uint8Array(preloadedBuf);
    const wantPageIds = new Uint32Array(pageIds.length);
    const wantRelOffsets = new Uint32Array(pageIds.length);
    const wantDecodedBytes = new Uint32Array(pageIds.length);
    const wantClusterCounts = new Uint32Array(pageIds.length);
    let pos = 0;
    for (let i = 0; i < pageIds.length; i++) {
      const pid = pageIds[i];
      const sl = localSlices[first + i];
      const pg = meta.pages[pid];
      wantPageIds[i] = pid;
      wantRelOffsets[i] = pos;
      wantDecodedBytes[i] = pg.decodedByteSize;
      wantClusterCounts[i] = pg.clusterCount;
      preU8.set(sl, pos);
      pos += sl.byteLength;
    }
    plans.push({
      bestCandRank: localBestRank - 100000, // always decode instant 0 ms local hits first!
      hasCoarse: localHasCoarse,
      rawDecodedBytes,
      wireSpanBytes: 0,
      pageIds,
      spec: {
        assetId: meta.assetId,
        url: '',
        rangeStart: 0,
        rangeEnd: totalRaw - 1,
        wantPageIds,
        wantRelOffsets,
        wantDecodedBytes,
        wantClusterCounts,
        preloadedBuf,
      },
    });
    first = end;
  }

  if (netItems.length === 0) return plans;

  // 2. Sort network pages by physical 3D-Hilbert order (ascending byte offset in .vgs!)
  netItems.sort((a, b) => a.phys - b.phys);

  const url = getStaticVgsUrl(meta.assetId);
  const physOffsets = vgsIndex.physOffsets;
  const physBytes = vgsIndex.physBytes;
  const physToPid = vgsIndex.physToPid;

  let i = 0;
  while (i < netItems.length) {
    const first = netItems[i];
    const startOff = physOffsets[first.phys];
    let endOff = startOff + physBytes[first.phys];
    let runEndIdx = i;
    let bestRank = first.rank;
    let hasCoarse = meta.pages[first.pid].lodLevel >= 3;

    while (runEndIdx + 1 < netItems.length) {
      const next = netItems[runEndIdx + 1];
      const nextStart = physOffsets[next.phys];
      const nextEnd = nextStart + physBytes[next.phys];
      const gap = nextStart - endOff;
      if (gap > maxGapBytes) break;
      if (nextEnd - startOff > maxSpanBytes) break;
      endOff = nextEnd;
      runEndIdx++;
      if (next.rank < bestRank) bestRank = next.rank;
      if (meta.pages[next.pid].lodLevel >= 3) hasCoarse = true;
    }

    const wantCnt = runEndIdx - i + 1;
    const pageIds: number[] = new Array(wantCnt);
    const wantPageIds = new Uint32Array(wantCnt);
    const wantRelOffsets = new Uint32Array(wantCnt);
    const wantDecodedBytes = new Uint32Array(wantCnt);
    const wantClusterCounts = new Uint32Array(wantCnt);
    let rawDecodedBytes = 0;

    // Also identify any bridged intermediate gap pages so the worker slices them into our RAM cache!
    const gapPidsArr: number[] = [];
    const gapRelArr: number[] = [];
    const gapLenArr: number[] = [];

    for (let k = 0; k < wantCnt; k++) {
      const it = netItems[i + k];
      const pg = meta.pages[it.pid];
      pageIds[k] = it.pid;
      wantPageIds[k] = it.pid;
      wantRelOffsets[k] = physOffsets[it.phys] - startOff;
      wantDecodedBytes[k] = pg.decodedByteSize;
      wantClusterCounts[k] = pg.clusterCount;
      rawDecodedBytes += pg.decodedByteSize;

      if (gapCache && !retainFetchedRange && k + 1 < wantCnt) {
        const nextPhys = netItems[i + k + 1].phys;
        for (let gp = it.phys + 1; gp < nextPhys; gp++) {
          const gPid = physToPid[gp];
          if (!gapCache.get(gPid)) {
            gapPidsArr.push(gPid);
            gapRelArr.push(physOffsets[gp] - startOff);
            gapLenArr.push(physBytes[gp]);
          }
        }
      }
    }

    const spec: VgsRangeFetchSpec = {
      assetId: meta.assetId,
      url,
      rangeStart: startOff,
      rangeEnd: endOff - 1,
      retainFetchedRange,
      wantPageIds,
      wantRelOffsets,
      wantDecodedBytes,
      wantClusterCounts,
      simDelayMs,
      simKbps,
    };
    if (gapPidsArr.length > 0) {
      spec.gapPageIds = new Uint32Array(gapPidsArr);
      spec.gapRelOffsets = new Uint32Array(gapRelArr);
      spec.gapByteLengths = new Uint32Array(gapLenArr);
    }

    plans.push({
      bestCandRank: bestRank,
      hasCoarse,
      rawDecodedBytes,
      wireSpanBytes: endOff - startOff,
      pageIds,
      spec,
    });

    i = runEndIdx + 1;
  }

  return plans;
}
