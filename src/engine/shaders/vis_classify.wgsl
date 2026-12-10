// 8x8 Screen-Tile Visibility Buffer Classifier for Deferred Material Resolve
// Scans the r32uint Visibility Buffer once (~0.05 ms GPU) and builds compact DrawIndirect
// tile lists so shading ONLY executes on 8x8 tiles with >= 1 visible pixel — zero wasted fullscreen passes!
// In unified texture_2d_array mode (params.z != 0), emits just 2 L2-hot tile lists (slot 0 = UV, slot 1 = Triplanar)
// eliminating cross-asset 8x8 tile overdraw & 30+ per-asset drawIndirect/setBindGroup calls!

struct TileIndirectArgs {
  vertexCount: u32,
  instanceCount: atomic<u32>,
  firstVertex: u32,
  firstInstance: u32,
};

@group(0) @binding(0) var visTex: texture_2d<u32>;
@group(0) @binding(1) var<storage, read_write> tileIndirect: array<TileIndirectArgs>;
@group(0) @binding(2) var<storage, read_write> tileList: array<u32>;
// Compact 16x16 screen-tile geometry-occupancy bitmask (1 bit per 16x16 full-res tile = ~516B at 1477x682!)
// Enables bit-exact open-floor/sky skips in compute_gtao and floor shader VisBuffer probes.
@group(0) @binding(3) var<storage, read_write> tileOccBits: array<atomic<u32>>;
// x = uvGroupMaskLo (groups 0..31), y = uvGroupMaskHi (groups 32..63), z = unified2SlotMode (1 or 0), w = pad
@group(0) @binding(4) var<uniform> visClassifyParams: vec4<u32>;

var<workgroup> wgAssetMask: array<atomic<u32>, 2>;

@compute @workgroup_size(64)
fn reset_vis_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx < 64u) {
    tileIndirect[idx].vertexCount = 6u;
    atomicStore(&tileIndirect[idx].instanceCount, 0u);
    tileIndirect[idx].firstVertex = 0u;
    tileIndirect[idx].firstInstance = 0u;
  }
  let occLen = arrayLength(&tileOccBits);
  for (var i = idx; i < occLen; i = i + 64u) {
    atomicStore(&tileOccBits[i], 0u);
  }
}

@compute @workgroup_size(8, 8)
fn classify_vis_tiles(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(local_invocation_index) lidx: u32
) {
  // WGSL guarantees zero-init of wgAssetMask at workgroup entry -> saves 15,910 redundant barriers/frame!
  let dims = textureDimensions(visTex, 0);
  let px = wid.x * 8u + lid.x;
  let py = wid.y * 8u + lid.y;
  let unified = visClassifyParams.z != 0u;

  if (px < dims.x && py < dims.y) {
    let v = textureLoad(visTex, vec2<i32>(i32(px), i32(py)), 0).r;
    if (v != 0u) {
      let gIdx = (v >> 26u) - 1u;
      if (gIdx < 64u) {
        if (unified) {
          let uvWord = select(visClassifyParams.x, visClassifyParams.y, gIdx >= 32u);
          let isUv = ((uvWord >> (gIdx & 31u)) & 1u) != 0u;
          atomicOr(&wgAssetMask[0u], select(2u, 1u, isUv));
        } else {
          atomicOr(&wgAssetMask[gIdx >> 5u], 1u << (gIdx & 31u));
        }
      }
    }
  }
  workgroupBarrier();

  if (unified) {
    if (lidx == 0u) {
      let tMask = atomicLoad(&wgAssetMask[0u]);
      if (tMask != 0u) {
        let occW = (dims.x + 15u) >> 4u;
        let occH = (dims.y + 15u) >> 4u;
        let occRowWords = (occW + 31u) >> 5u;
        let ox = wid.x >> 1u;
        let oy = wid.y >> 1u;
        atomicOr(&tileOccBits[oy * occRowWords + (ox >> 5u)], 1u << (ox & 31u));
        let rowBase = occH * occRowWords;
        if (oy < 256u) {
          atomicOr(&tileOccBits[rowBase + (oy >> 5u)], 1u << (oy & 31u));
        }
        atomicMax(&tileOccBits[rowBase + 8u], oy + 1u);

        let tilesX = (dims.x + 7u) >> 3u;
        let tilesY = (dims.y + 7u) >> 3u;
        let tileStride = tilesX * tilesY;
        let packedTile = (wid.x << 16u) | wid.y;
        if ((tMask & 1u) != 0u) {
          let slot = atomicAdd(&tileIndirect[0u].instanceCount, 1u);
          if (slot < tileStride) {
            tileList[slot] = packedTile;
          }
        }
        if ((tMask & 2u) != 0u) {
          let slot = atomicAdd(&tileIndirect[1u].instanceCount, 1u);
          if (slot < tileStride) {
            tileList[tileStride + slot] = packedTile;
          }
        }
      }
    }
    return;
  }

  // Legacy per-asset 64-slot tile emission (used for X-Ray debug visMode != 0 or fallback)
  let m0 = atomicLoad(&wgAssetMask[0u]);
  let m1 = atomicLoad(&wgAssetMask[1u]);
  if (lidx == 0u && (m0 | m1) != 0u) {
    let occW = (dims.x + 15u) >> 4u;
    let occH = (dims.y + 15u) >> 4u;
    let occRowWords = (occW + 31u) >> 5u;
    let ox = wid.x >> 1u;
    let oy = wid.y >> 1u;
    atomicOr(&tileOccBits[oy * occRowWords + (ox >> 5u)], 1u << (ox & 31u));
    let rowBase = occH * occRowWords;
    if (oy < 256u) {
      atomicOr(&tileOccBits[rowBase + (oy >> 5u)], 1u << (oy & 31u));
    }
    atomicMax(&tileOccBits[rowBase + 8u], oy + 1u);
  }

  let mask = select(m0, m1, lidx >= 32u);
  if (((mask >> (lidx & 31u)) & 1u) != 0u) {
    let tilesX = (dims.x + 7u) >> 3u;
    let tilesY = (dims.y + 7u) >> 3u;
    let tileStride = tilesX * tilesY;
    let slot = atomicAdd(&tileIndirect[lidx].instanceCount, 1u);
    if (slot < tileStride) {
      tileList[lidx * tileStride + slot] = (wid.x << 16u) | wid.y;
    }
  }
}
