import type { CameraPose, Vec3 } from './math.ts';
import { decodeVmz8SinglePage } from './meshlet-decoder.ts';

export const VMT3_MAGIC = 0x33544d56; // "VMT3" watertight uf16 GroupBounds + group-rel 8-bit cullSpheres + varint + transpose
export const VGM_FLAG_PHOTOGRAMMETRY = 3;
export const VGM_FLAG_HAS_UVS = 8;
export const VGM_FLAG_BITPACKED = 16;
export const INVALID_PAGE = 0xffff;
export const INVALID_GROUP = 0xffffffff;
export const PAGE_NOT_RESIDENT = 0xffffffff;
export const CLUSTER_META_BYTES = 80;
export const MAX_CLUSTER_TRIS = 128;

export interface VgmCatalogEntry {
  id: string;
  title: string;
  subtitle: string;
  defaultCamera: CameraPose;
  fileSizeBytes: number;
  vgsPackBytes?: number;
  metaPackBytes?: number;
  rawVgmBytes?: number;
  sourceTriangleCount: number;
  sourceVertexCount: number;
  totalDagTriangles: number;
  totalClusters: number;
  totalPages: number;
  maxLodLevel: number;
  maxPageBytes: number;
  aabbMin: Vec3;
  aabbMax: Vec3;
  metaPrefixBytes: number;
}

export interface VgmHeader {
  version: number;
  flags: number;
  totalClusters: number;
  totalPages: number;
  rootPageCount: number;
  maxLodLevel: number;
  sourceTriangleCount: number;
  sourceVertexCount: number;
  totalDagTriangles: number;
  maxPageBytes: number;
  totalGroups: number;
  aabbMin: Vec3;
  aabbMax: Vec3;
  aabbExtent: Vec3;
  clusterMetaOffset: number;
  pageTableOffset: number;
  groupDirOffset: number;
  groupDepsOffset: number;
  pageDataOffset: number;
  totalGroupDeps: number;
  rootGroupId: number;
}

export interface PageDirEntry {
  pageId: number;
  byteOffset: number;
  byteSize: number;        // on-disk VMZ3 compressed wire blob size
  decodedByteSize: number; // exact O(1) GPU bit-packed payload size in pagePoolBuffer
  clusterStart: number;
  clusterCount: number;
  lodLevel: number;
  groups: number[]; // groups whose clusters live in this page
}

export interface GroupDirEntry {
  groupId: number;
  pageId: number;
  parentGroups: number[]; // typically 1-2 parent groups!
  childGroups: number[]; // reverse adjacency for instant O(1) activation propagation
  lodLevel: number;
}

export interface VgmMetadata {
  assetId: string;
  header: VgmHeader;
  clusterMetaBytes: Uint8Array;
  pages: PageDirEntry[];
  groups: GroupDirEntry[];
  /** 1 iff every cluster in group g refines to a child group (non-root, non-leaf -> safe for ghost bypass!). */
  groupCanBypass: Uint8Array;
  /** Packed per-group watertight bounds: G * 5 floats [x, y, z, radius, error] in local asset space. */
  readonly groupBounds: Float32Array;
  /** Maximum finite error across non-root groups (enables O(1) distance culling for lookahead prefetch). */
  readonly maxNonRootGroupError: number;
  rootPagesData: Map<number, Uint8Array>;
  lod0PageIds: number[];
  initialBytesDownloaded: number;
  initialWireBytes: number;
}

function computeGroupCanBypass(
  header: VgmHeader,
  clusterMetaBytes: Uint8Array,
  groups: GroupDirEntry[]
): Uint8Array {
  const G = header.totalGroups;
  const N = header.totalClusters;
  const rootP = header.rootPageCount;
  const cmU32 = new Uint32Array(
    clusterMetaBytes.buffer,
    clusterMetaBytes.byteOffset,
    clusterMetaBytes.byteLength >>> 2
  );
  const hasLeaf = new Uint8Array(G);
  const hasChild = new Uint8Array(G);
  for (let c = 0; c < N; c++) {
    const base = c * 20;
    const chG = cmU32[base + 16];
    const ownG = cmU32[base + 19] >>> 8;
    if (ownG < G) {
      if (chG === INVALID_GROUP) hasLeaf[ownG] = 1;
      else hasChild[ownG] = 1;
    }
  }
  const canBypass = new Uint8Array(G);
  for (let g = 0; g < G; g++) {
    if (
      hasChild[g] &&
      !hasLeaf[g] &&
      groups[g].pageId >= rootP &&
      groups[g].childGroups.length > 0 &&
      groups[g].parentGroups.length > 0
    ) {
      canBypass[g] = 1;
    }
  }
  return canBypass;
}

function parseHeaderAt(dv: DataView, base: number): VgmHeader {
  const aabbMin: Vec3 = [
    dv.getFloat32(base + 48, true),
    dv.getFloat32(base + 52, true),
    dv.getFloat32(base + 56, true),
  ];
  const aabbMax: Vec3 = [
    dv.getFloat32(base + 64, true),
    dv.getFloat32(base + 68, true),
    dv.getFloat32(base + 72, true),
  ];
  return {
    version: dv.getUint32(base + 4, true),
    flags: dv.getUint32(base + 8, true),
    totalClusters: dv.getUint32(base + 12, true),
    totalPages: dv.getUint32(base + 16, true),
    rootPageCount: dv.getUint32(base + 20, true),
    maxLodLevel: dv.getUint32(base + 24, true),
    sourceTriangleCount: dv.getUint32(base + 28, true),
    sourceVertexCount: dv.getUint32(base + 32, true),
    totalDagTriangles: dv.getUint32(base + 36, true),
    maxPageBytes: dv.getUint32(base + 40, true),
    totalGroups: dv.getUint32(base + 44, true),
    aabbMin,
    aabbMax,
    aabbExtent: [
      Math.max(Math.fround(aabbMax[0] - aabbMin[0]), Math.fround(1e-5)),
      Math.max(Math.fround(aabbMax[1] - aabbMin[1]), Math.fround(1e-5)),
      Math.max(Math.fround(aabbMax[2] - aabbMin[2]), Math.fround(1e-5)),
    ],
    clusterMetaOffset: Number(dv.getBigUint64(base + 80, true)),
    pageTableOffset: Number(dv.getBigUint64(base + 88, true)),
    groupDirOffset: Number(dv.getBigUint64(base + 96, true)),
    groupDepsOffset: Number(dv.getBigUint64(base + 104, true)),
    pageDataOffset: Number(dv.getBigUint64(base + 112, true)),
    totalGroupDeps: dv.getUint32(base + 120, true),
    rootGroupId: dv.getUint32(base + 124, true),
  };
}

const _vmtF32 = new Float32Array(1);
const _vmtU32 = new Uint32Array(_vmtF32.buffer);

function uf16ToF32(h: number): number {
  if (h === 0) return 0.0;
  if (h === 0xfffe) return 1e30;
  if (h === 0xffff) return -1.0;
  const e = ((h >>> 10) & 63) - 31 + 127;
  const m = (h & 0x3ff) << 13;
  _vmtU32[0] = ((e << 23) | m) >>> 0;
  return _vmtF32[0];
}

function untransposeU32(src: Uint8Array, off: number, n: number): Uint32Array {
  const out = new Uint32Array(n);
  const o1 = off + n;
  const o2 = off + n * 2;
  const o3 = off + n * 3;
  for (let i = 0; i < n; i++) {
    out[i] = (src[off + i] | (src[o1 + i] << 8) | (src[o2 + i] << 16) | (src[o3 + i] << 24)) >>> 0;
  }
  return out;
}

function untransposeU16(src: Uint8Array, off: number, n: number): Uint16Array {
  const out = new Uint16Array(n);
  const o1 = off + n;
  for (let i = 0; i < n; i++) {
    out[i] = src[off + i] | (src[o1 + i] << 8);
  }
  return out;
}

function untransposeUndeltaU16(src: Uint8Array, off: number, n: number): Uint16Array {
  const out = new Uint16Array(n);
  const o1 = off + n;
  let acc = 0;
  for (let i = 0; i < n; i++) {
    acc = (acc + (src[off + i] | (src[o1 + i] << 8))) & 0xffff;
    out[i] = acc;
  }
  return out;
}

function decodeVarintZigzag(src: Uint8Array, cur: { pos: number }, n: number): Int32Array {
  const out = new Int32Array(n);
  let p = cur.pos;
  for (let i = 0; i < n; i++) {
    let b = src[p++];
    let zz = b & 0x7f;
    if (b >= 0x80) {
      let shift = 7;
      do {
        b = src[p++];
        zz |= (b & 0x7f) << shift;
        shift += 7;
      } while (b >= 0x80);
    }
    out[i] = (zz >>> 1) ^ -(zz & 1);
  }
  cur.pos = p;
  return out;
}

function parseVmt3MetaPrefix(
  assetId: string,
  buffer: ArrayBuffer,
  wireByteLength?: number
): VgmMetadata {
  const dv = new DataView(buffer);
  const u8 = new Uint8Array(buffer);
  const rootTotalBytes = dv.getUint32(4, true);
  const chRealCount = dv.getUint32(8, true);
  const header = parseHeaderAt(dv, 16);

  const N = header.totalClusters;
  const P = header.totalPages;
  const G = header.totalGroups;
  const D = header.totalGroupDeps;
  const rootGroupId = header.rootGroupId;

  let off = 144;
  const pageWireBytes = untransposeU32(u8, off, P); off += P * 4;
  const qx = untransposeUndeltaU16(u8, off, G); off += G * 2;
  const qy = untransposeUndeltaU16(u8, off, G); off += G * 2;
  const qz = untransposeUndeltaU16(u8, off, G); off += G * 2;
  const qr = untransposeUndeltaU16(u8, off, G); off += G * 2;
  const qe = untransposeUndeltaU16(u8, off, G); off += G * 2;
  const pageDecWords = untransposeU16(u8, off, P); off += P * 2;
  const pageClCount = untransposeU16(u8, off, P); off += P * 2;
  const offDelta = untransposeU16(u8, off, N); off += N * 2;

  const c8x = new Int8Array(buffer, off, N); off += N;
  const c8y = new Int8Array(buffer, off, N); off += N;
  const c8z = new Int8Array(buffer, off, N); off += N;
  const c8r = new Uint8Array(buffer, off, N); off += N;
  const pageLod = new Uint8Array(buffer, off, P); off += P;
  const grpDepCount = new Uint8Array(buffer, off, G); off += G;
  const grpLod = new Uint8Array(buffer, off, G); off += G;
  const coneX = new Uint8Array(buffer, off, N); off += N;
  const coneY = new Uint8Array(buffer, off, N); off += N;
  const coneZ = new Uint8Array(buffer, off, N); off += N;
  const coneC = new Uint8Array(buffer, off, N); off += N;
  const nvArr = new Uint8Array(buffer, off, N); off += N;
  const ntArr = new Uint8Array(buffer, off, N); off += N;
  const chHasLen = (N + 7) >>> 3;
  const chHas = new Uint8Array(buffer, off, chHasLen); off += chHasLen;

  const cur = { pos: off };
  const grpPageDelta = decodeVarintZigzag(u8, cur, G);
  const flatDepsDelta = decodeVarintZigzag(u8, cur, D);
  const ownGDelta = decodeVarintZigzag(u8, cur, N);
  const chReal = decodeVarintZigzag(u8, cur, chRealCount);
  const rootBaseOff = cur.pos;

  // Dequantize watertight GroupBounds ONCE per group (identical f32 shared by parent & child!)
  const aMin = header.aabbMin;
  const ext = header.aabbExtent;
  const inv65535 = 1.0 / 65535.0;
  const groupBounds = new Float32Array(G * 5);
  const gx = new Float32Array(G);
  const gy = new Float32Array(G);
  const gz = new Float32Array(G);
  const gr = new Float32Array(G);
  const ge = new Float32Array(G);
  let maxNonRootGroupError = 0;
  for (let g = 0; g < G; g++) {
    const x = aMin[0] + qx[g] * inv65535 * ext[0];
    const y = aMin[1] + qy[g] * inv65535 * ext[1];
    const z = aMin[2] + qz[g] * inv65535 * ext[2];
    const r = uf16ToF32(qr[g]);
    const e = uf16ToF32(qe[g]);
    gx[g] = x;
    gy[g] = y;
    gz[g] = z;
    gr[g] = r;
    ge[g] = e;
    const bOff = g * 5;
    groupBounds[bOff + 0] = x;
    groupBounds[bOff + 1] = y;
    groupBounds[bOff + 2] = z;
    groupBounds[bOff + 3] = r;
    groupBounds[bOff + 4] = e;
    if (g !== header.rootGroupId && e < 1e20 && e > maxNonRootGroupError) {
      maxNonRootGroupError = e;
    }
  }

  // 1. Reconstruct PageDirectory + per-cluster pageId lookup
  const pages: PageDirEntry[] = new Array(P);
  const lod0PageIds: number[] = [];
  const clusterPageId = new Uint16Array(N);
  let curByteOff = header.pageDataOffset;
  let curClStart = 0;
  for (let p = 0; p < P; p++) {
    const bSz = pageWireBytes[p];
    const cCnt = pageClCount[p];
    const lodLevel = pageLod[p];
    pages[p] = {
      pageId: p,
      byteOffset: curByteOff,
      byteSize: bSz,
      decodedByteSize: pageDecWords[p] * 4,
      clusterStart: curClStart,
      clusterCount: cCnt,
      lodLevel,
      groups: [],
    };
    if (lodLevel === 0) lod0PageIds.push(p);
    for (let k = 0; k < cCnt; k++) {
      clusterPageId[curClStart + k] = p;
    }
    curByteOff += bSz;
    curClStart += cCnt;
  }

  // 2. Reconstruct GroupDirectory + reverse adjacency
  const groups: GroupDirEntry[] = new Array(G);
  const groupPageId = new Uint32Array(G);
  let curGrpPage = 0;
  let curDep = 0;
  let depIdx = 0;
  for (let g = 0; g < G; g++) {
    curGrpPage += grpPageDelta[g];
    groupPageId[g] = curGrpPage;
    const depCnt = grpDepCount[g];
    const parentGroups: number[] = new Array(depCnt);
    for (let k = 0; k < depCnt; k++) {
      curDep += flatDepsDelta[depIdx++];
      parentGroups[k] = curDep;
    }
    groups[g] = {
      groupId: g,
      pageId: curGrpPage,
      parentGroups,
      childGroups: [],
      lodLevel: grpLod[g],
    };
    if (curGrpPage < P) {
      pages[curGrpPage].groups.push(g);
    }
  }
  for (let g = 0; g < G; g++) {
    for (const pg of groups[g].parentGroups) {
      groups[pg].childGroups.push(g);
    }
  }

  // 3. Reconstruct GPU ClusterMeta buffer (80 bytes / cluster)
  const clusterMetaBuf = new ArrayBuffer(N * CLUSTER_META_BYTES);
  const cmF32 = new Float32Array(clusterMetaBuf);
  const cmU32 = new Uint32Array(clusterMetaBuf);
  const aabbCtrX = (header.aabbMin[0] + header.aabbMax[0]) * 0.5;
  const aabbCtrY = (header.aabbMin[1] + header.aabbMax[1]) * 0.5;
  const aabbCtrZ = (header.aabbMin[2] + header.aabbMax[2]) * 0.5;
  const maxExt = Math.max(ext[0], ext[1], ext[2], 1e-5);
  const inv127 = 1.0 / 127.0;
  const inv255 = 1.0 / 255.0;

  let curOwnG = 0;
  let curChG = 0;
  let chIdx = 0;
  let curOff = 0;
  let prevPage = 0xffff;
  for (let c = 0; c < N; c++) {
    curOwnG += ownGDelta[c];
    const ownG = curOwnG;
    let chG = INVALID_GROUP;
    if ((chHas[c >>> 3] & (1 << (c & 7))) !== 0) {
      curChG += chReal[chIdx++];
      chG = curChG >>> 0;
    }
    const pageId = clusterPageId[c];
    if (pageId !== prevPage) {
      curOff = 0;
      prevPage = pageId;
    }
    curOff += offDelta[c];

    const isRoot = ownG === rootGroupId;
    const refX = isRoot ? aabbCtrX : gx[ownG];
    const refY = isRoot ? aabbCtrY : gy[ownG];
    const refZ = isRoot ? aabbCtrZ : gz[ownG];
    const sc = Math.max(isRoot ? maxExt * 0.87 : gr[ownG], 1e-5);
    const cx = refX + c8x[c] * inv127 * sc;
    const cy = refY + c8y[c] * inv127 * sc;
    const cz = refZ + c8z[c] * inv127 * sc;
    const cr = c8r[c] * inv255 * sc;

    const w = c * 20;
    cmF32[w + 0] = cx;
    cmF32[w + 1] = cy;
    cmF32[w + 2] = cz;
    cmF32[w + 3] = cr;
    if (chG !== INVALID_GROUP) {
      cmF32[w + 4] = gx[chG];
      cmF32[w + 5] = gy[chG];
      cmF32[w + 6] = gz[chG];
      cmF32[w + 7] = gr[chG];
      cmF32[w + 12] = ge[chG];
    } else {
      cmF32[w + 4] = cx;
      cmF32[w + 5] = cy;
      cmF32[w + 6] = cz;
      cmF32[w + 7] = cr;
      cmF32[w + 12] = -1.0;
    }
    if (!isRoot) {
      cmF32[w + 8] = gx[ownG];
      cmF32[w + 9] = gy[ownG];
      cmF32[w + 10] = gz[ownG];
      cmF32[w + 11] = gr[ownG];
      cmF32[w + 13] = ge[ownG];
    } else {
      cmF32[w + 8] = cx;
      cmF32[w + 9] = cy;
      cmF32[w + 10] = cz;
      cmF32[w + 11] = cr;
      cmF32[w + 13] = 1e30;
    }

    const childPageId = chG !== INVALID_GROUP ? groupPageId[chG] : INVALID_PAGE;
    cmU32[w + 14] = (coneX[c] | (coneY[c] << 8) | (coneZ[c] << 16) | (coneC[c] << 24)) >>> 0;
    cmU32[w + 15] = ((pageId & 0xffff) | ((childPageId & 0xffff) << 16)) >>> 0;
    cmU32[w + 16] = chG;
    cmU32[w + 17] = curOff;
    cmU32[w + 18] = ((nvArr[c] & 0xffff) | ((ntArr[c] & 0xffff) << 16)) >>> 0;
    cmU32[w + 19] = ((grpLod[ownG] & 0xff) | ((ownG & 0xffffff) << 8)) >>> 0;
  }

  // 4. Decode embedded VMZ8 root page(s)
  const rootPagesData = new Map<number, Uint8Array>();
  let rOff = rootBaseOff;
  if (rootBaseOff + rootTotalBytes <= buffer.byteLength) {
    for (let r = 0; r < header.rootPageCount; r++) {
      const sz = pageWireBytes[r];
      const vmz8Slice = new Uint8Array(buffer, rOff, sz);
      rootPagesData.set(r, decodeVmz8SinglePage(vmz8Slice, header.aabbExtent));
      rOff += sz;
    }
  }

  const clusterMetaBytes = new Uint8Array(clusterMetaBuf);
  const groupCanBypass = computeGroupCanBypass(header, clusterMetaBytes, groups);

  return {
    assetId,
    header,
    clusterMetaBytes,
    pages,
    groups,
    groupCanBypass,
    groupBounds,
    maxNonRootGroupError,
    rootPagesData,
    lod0PageIds,
    initialBytesDownloaded: buffer.byteLength,
    initialWireBytes:
      wireByteLength !== undefined && Number.isFinite(wireByteLength) && wireByteLength > 0
        ? wireByteLength
        : buffer.byteLength,
  };
}

export function parseVgmMetaPrefix(
  assetId: string,
  buffer: ArrayBuffer,
  wireByteLength?: number
): VgmMetadata {
  const dv = new DataView(buffer);
  const magic = dv.getUint32(0, true);
  if (magic !== VMT3_MAGIC) {
    throw new Error(`Invalid VMT3 metadata magic: 0x${magic.toString(16)}`);
  }
  return parseVmt3MetaPrefix(assetId, buffer, wireByteLength);
}
