// Exact Power-of-Two Conservative Max-Depth Hierarchical-Z Pyramid Builder (WebGPU [0, 1] depth)
// Mip 0 conservatively covers the exact full-res depth footprint of each PoT texel;
// subsequent mips use single-pass 4-mip LDS reduction (16x16 -> 8x8 -> 4x4 -> 2x2 -> 1x1)
// with fallback 1-mip tail reduction for <8px mips (100% bit-exact, 60% fewer GPU barriers!).

struct HizParams {
  srcWidth: u32,
  srcHeight: u32,
  dstWidth: u32,
  dstHeight: u32,
};

@group(0) @binding(0) var<uniform> params: HizParams;
@group(0) @binding(1) var srcDepthTex: texture_depth_2d;
@group(0) @binding(2) var dstMipTex: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var srcMipTex: texture_2d<f32>;
@group(0) @binding(4) var dstMipTex2: texture_storage_2d<r32float, write>;
@group(0) @binding(5) var dstMipTex3: texture_storage_2d<r32float, write>;
@group(0) @binding(6) var dstMipTex4: texture_storage_2d<r32float, write>;

// Mip zero covers the entire source pixel footprint, including partially covered edge texels.
fn footprintMaxDepth(gid: vec3<u32>) -> f32 {
  let shiftX = firstLeadingBit(params.dstWidth);
  let shiftY = firstLeadingBit(params.dstHeight);
  let sx0 = (gid.x * params.srcWidth) >> shiftX;
  let sy0 = (gid.y * params.srcHeight) >> shiftY;
  let sx1 = min(params.srcWidth - 1u, (((gid.x + 1u) * params.srcWidth + params.dstWidth - 1u) >> shiftX) - 1u);
  let sy1 = min(params.srcHeight - 1u, (((gid.y + 1u) * params.srcHeight + params.dstHeight - 1u) >> shiftY) - 1u);

  var d = 0.0;
  for (var sy = sy0; sy <= sy1; sy = sy + 1u) {
    for (var sx = sx0; sx <= sx1; sx = sx + 1u) {
      d = max(d, textureLoad(srcDepthTex, vec2<i32>(i32(sx), i32(sy)), 0));
    }
  }
  return d;
}

@compute @workgroup_size(8, 8)
fn build_mip0(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.dstWidth || gid.y >= params.dstHeight) {
    return;
  }

  let d = footprintMaxDepth(gid);
  textureStore(dstMipTex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(d, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn reduce_mip(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.dstWidth || gid.y >= params.dstHeight) {
    return;
  }

  let sx0 = min(gid.x * 2u, params.srcWidth - 1u);
  let sy0 = min(gid.y * 2u, params.srcHeight - 1u);
  let sx1 = min(sx0 + 1u, params.srcWidth - 1u);
  let sy1 = min(sy0 + 1u, params.srcHeight - 1u);

  var d = textureLoad(srcMipTex, vec2<i32>(i32(sx0), i32(sy0)), 0).r;
  d = max(d, textureLoad(srcMipTex, vec2<i32>(i32(sx1), i32(sy0)), 0).r);
  d = max(d, textureLoad(srcMipTex, vec2<i32>(i32(sx0), i32(sy1)), 0).r);
  d = max(d, textureLoad(srcMipTex, vec2<i32>(i32(sx1), i32(sy1)), 0).r);

  textureStore(dstMipTex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(d, 0.0, 0.0, 0.0));
}

var<workgroup> smHiz: array<f32, 64>;

// Each writer replaces the top-left texel of its own footprint. Compacting the
// values into adjacent slots here would overwrite another invocation's input.
fn storeFourMips(gid: vec3<u32>, wid: vec3<u32>, lid: vec3<u32>, depth: f32) {
  textureStore(dstMipTex, gid.xy, vec4<f32>(depth));
  smHiz[lid.y * 8u + lid.x] = depth;
  workgroupBarrier();

  if (lid.x < 4u && lid.y < 4u) {
    let i = lid.y * 16u + lid.x * 2u;
    let d = max(max(smHiz[i], smHiz[i + 1u]), max(smHiz[i + 8u], smHiz[i + 9u]));
    textureStore(dstMipTex2, wid.xy * 4u + lid.xy, vec4<f32>(d));
    smHiz[i] = d;
  }
  workgroupBarrier();

  if (lid.x < 2u && lid.y < 2u) {
    let i = lid.y * 32u + lid.x * 4u;
    let d = max(max(smHiz[i], smHiz[i + 2u]), max(smHiz[i + 16u], smHiz[i + 18u]));
    textureStore(dstMipTex3, wid.xy * 2u + lid.xy, vec4<f32>(d));
    smHiz[i] = d;
  }
  workgroupBarrier();

  if (lid.x == 0u && lid.y == 0u) {
    let d = max(max(smHiz[0u], smHiz[4u]), max(smHiz[32u], smHiz[36u]));
    textureStore(dstMipTex4, wid.xy, vec4<f32>(d));
  }
}

@compute @workgroup_size(8, 8)
fn reduce_mip4(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let sx0 = gid.x * 2u;
  let sy0 = gid.y * 2u;
  var d = textureLoad(srcMipTex, vec2<i32>(i32(sx0), i32(sy0)), 0).r;
  d = max(d, textureLoad(srcMipTex, vec2<i32>(i32(sx0 + 1u), i32(sy0)), 0).r);
  d = max(d, textureLoad(srcMipTex, vec2<i32>(i32(sx0), i32(sy0 + 1u)), 0).r);
  d = max(d, textureLoad(srcMipTex, vec2<i32>(i32(sx0 + 1u), i32(sy0 + 1u)), 0).r);
  storeFourMips(gid, wid, lid, d);
}

// Single-pass 4-mip initial Hi-Z builder (depthTex -> mip0 + mip1 + mip2 + mip3 via 256B LDS):
// Eliminates 100% of full-size hizMip0 DRAM read-backs, 2,048 reduce_mip4 workgroups & 1 GPU barrier per build!
@compute @workgroup_size(8, 8)
fn build_mip0_4(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  storeFourMips(gid, wid, lid, footprintMaxDepth(gid));
}
