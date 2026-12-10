# System Architecture: `webgpu-virtual-mesh`

This document specifies the complete end-to-end architecture of `webgpu-virtual-mesh`, designed around two core principles:

1. **Zero-Server Static Hosting:** The entire multi-world virtualized geometry & PBR texture streaming pipeline runs on **any plain static HTTP/2 file host or CDN** using standard RFC 7233 HTTP `Range` (`206 Partial Content`) requests — no backend process, no custom API endpoints, and no dynamic server-side compression.
2. **Clean Library vs. Demo Separation:** `src/engine/` contains **zero** demo or scene-specific code, zero imports from `src/world/` or `src/demo/`, and zero hardcoded biome/theme branching.

---

## 0. Clean Library vs. Demo Separation

- **Public Library Entry Point (`src/engine/index.ts`):** Exports `VirtualMeshRenderer`, `VirtualMeshSceneRenderer`, `SharedGpuPageArena`, `GpuPagePool`, `StreamingManager`, `MultiAssetStreamCoordinator`, `CoalescedFeedbackRing`, `HdrPostProcessor`, `OrbitCamera`, `parseVgmMetaPrefix`, `decodeVmz8SinglePage`, `setStaticBasePath`, `getStaticBasePath`, and all public scene/hook TypeScript interfaces (`VirtualMeshSceneDefinition`, `VirtualMeshShaderHooks`).
- **Compile-Time Pluggable Shader Hooks (`VirtualMeshShaderHooks`):** `virtual_mesh_scene.wgsl` and `volumetric_light.wgsl` delegate material tinting, direct/ambient lighting, procedural/textured floor shading, sky dome rendering, and atmospheric scattering density to compile-time WGSL hooks (`default_scene_hooks.wgsl` by default, or scene-provided hooks such as `src/world/shaders/{canyon,fjord,cloister,archipelago,amberwood}_hooks.wgsl`). Because hooks are stitched at shader module compile time, there is **zero runtime biome branching** on the GPU.
- **Pluggable Scene Registration (`renderer.registerSceneFactory()` / `loadScene()`):** Games and engines register their own `VirtualMeshSceneDefinition` factories without modifying any file inside `src/engine/`.
- The demo starts device acquisition, metadata decoding, and texture decoding together. `prepareSceneSource(scene)` starts the CPU-side work for a world and `renderer.loadScene(source)` consumes it. Load completion includes compilation of the active render and compute pipelines.

---

## 1. End-to-End Zero-Server Pipeline Overview

```
┌────────────────────────────────────────────────────────────────────────────┐
│ 1. OFFLINE GEOMETRY COMPILER (tools/vgm-builder, C++20 + OpenMP)           │
│                                                                            │
│  Multi-Million-Tri Mesh (.vmesh2 / .obj / procedural high-detail sculpt)   │
│    → Spatial Meshlet Partitioning (~128 tris/cluster)                      │
│    → Iterative Cluster DAG Construction:                                   │
│        Group adjacent clusters (G=8) → Lock exterior group boundary        │
│        → Perceptual Crease/Cavity Boundary-Constrained QEM (~50% collapse) │
│        → Exact 3-Point Degree-2 Hammer-Stroud FEM L² Normal/Cavity Proj    │
│        → Re-partition into parent clusters → Propagate monotonic error     │
│        → Exact Chebyshev Minimum-Enclosing Normal Cones on S²              │
│    → Global 14/15-bit Fixed-Point Lattice + 8-bit Octahedral Normals       │
│    → 3D Morton + Nearest-Centroid + Parent-Affinity 16 KB Page Packing     │
│    → Pre-Baked `VMZ8` Seam-Zippered Edgebreaker Meshlet Blobs              │
│    → Output: intermediate `.vgm` v3 asset files                            │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │ offline static pack (`npm run pack:static`)
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 2. OFFLINE STATIC PACKER (tools/pack-static.mjs + compress-textures.py)    │
│                                                                            │
│  • Reorders every asset's non-root pages along a 3D-Hilbert spatial curve  │
│    per LOD band so camera-visible pages lie contiguously on disk           │
│  • Groups pages into adaptive ~4-page `VMS1` slices compressed with        │
│    per-stream 4-way 11-bit `rANS4` + 6-context Order-1 Edgebreaker `rANS`  │
│    into a single immutable `<asset>.vgs` file (`VGS1` container)           │
│  • Bundles all assets' `VMT3` metadata + pinned roots + `VGS1` page tables │
│    per world into ONE `world_<id>.wmeta.gz` file (`WMT1` container)        │
│  • Encodes PBR textures to artifact-minimized BT.709 AVIF 4:4:4            │
│    (Cb-nulled 2-channel mesh normals/ARM, -51.2% size) and packs each      │
│    world's textures into ONE `world_<id>.wtex` file (`WTX1` container)     │
│  • Output: self-contained `dist-static/` ready for any static host / CDN   │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │ HTTP/2 GET (WMT1 + WTX1) + 206 Range (VGS1)
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 3. ZERO-GC CLIENT STREAMING, 12-WORKER DECODE POOL & 4 KB GPU ARENA        │
│                                                                            │
│  • Cold world load: 2 parallel HTTP/2 GETs (`wmeta.gz` + `wtex`) +         │
│    single-pass WebGPU compute mipmap generation for decoded AVIF textures  │
│  • On-demand streaming: client-side `planVgsRangesForAsset()` coalesces    │
│    adjacent 3D-Hilbert `VMS1` slices across RTT-adaptive gaps (`4–24 KB`), │
│    keying each `206 Range` with deterministic `?r=start-end` to eliminate  │
│    Chromium's per-URL sparse HTTP cache lock (full 20–24× HTTP/2 parallel) │
│  • 12 Pre-Warmed Web Workers (`decode-worker.ts` / `decode-pool.ts`)       │
│    decode `VMS1` rANS4 + `VMZ8` off-thread (zero-copy Transferable handoff)│
│  • Unified 4 KB-Granular Cross-Asset `SharedGpuPageArena` (`shared-pool.ts`)│
│    shares ONE bounded GPUBuffer dynamically across all assets in a scene   │
│  • Single-Pass Topological DAG Demand + O(1) 4-Block Span Admission +      │
│    Zero-GC Lazy-Sorted Size-Class LRU Eviction + 4 MB Coalesced Uploads    │
│  • Single-IPC 3-Slot Coalesced Async Feedback Ring (`feedback.ts`)         │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │ resident pages + page table on GPU
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 4. GPU-DRIVEN WEBGPU RENDERER (100% WebGPU 1.0 Core, <=8 storage buffers)  │
│                                                                            │
│  Pass 1 (Compute): `reset_scene_indirect` + `cull_scene`                   │
│    • Compact front-to-back per-instance frustum list + exact conservative  │
│      per-instance LOD-prefix workgroup cutoffs (`shadowStopLod` cap)       │
│    • 128-bit GPU Instance Hi-Z visibility mask in `SceneControlBlock`      │
│    • Monotonic SSE cut + direct target-cut requesting (Hi-Z warmup gated)  │
│    • Exact local-space spherical normal-cone backface + <=4×4 Hi-Z cull    │
│    • Pre-caches cluster bitstream header (`h0,h1,h2Packed,dataBaseWord`)   │
│      into 32B `VisibleInstCluster` across 4 `firstVertex` indirect buckets │
│                                                                            │
│  Pass 2 (Render, Cached): Texel-Snapped 2048×2048 Virtualized Shadow Map   │
│    • Unified `vs_scene_depth` (0 switches), skipped on stationary frames   │
│                                                                            │
│  Pass 3 (Render): Single-Pass Hardware Visibility Buffer (`r32uint`+D32F)  │
│    • Unified `vs_scene_vis` (`firstVertex` 0/512/1024/1536, 0 switches)    │
│    • 3-hop position-only bit-packed vertex pulling (0 header loads in VS!) │
│    • Strict front-to-back asset + per-instance draw order for Early-Z      │
│                                                                            │
│  Pass 4 (Compute): Half-Res GTAO + 4-Mip LDS Hi-Z + 8×8 Tile Classifier    │
│    • 3-slice opposite-pair GTAO + LDS bilateral blur (`gtao.wgsl`)         │
│    • Exact PoT 4-mip LDS conservative max-depth Hi-Z (`hiz_build.wgsl`)    │
│    • Parallel 32-lane `8×8` screen-tile classifier (`vis_classify.wgsl`)   │
│                                                                            │
│  Pass 5 (Render): 8×8 Deferred Tile HDR PBR + Early-Z Floor + Sky          │
│    • Contiguous 3-word bitstream vertex decode (0 FP divs, 3 loads/vert!)  │
│    • Analytical homogeneous barycentrics + cotangent TBN / triplanar prune │
│    • Pluggable `VirtualMeshShaderHooks` + 5-tap ortho PCF shadows          │
│    • C² 2D simplex gradient water waves & PCG sky noise (zero grid bands)  │
│                                                                            │
│  Pass 6-7 (Render): Half-Res Volumetrics Folded into Bloom + Filmic ACES   │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Mathematical Guarantee: Watertight Cluster DAG & Partial-Streaming Safety

A naive cluster tree (simplifying each cluster independently with locked borders) fails because border edges accumulate and can never simplify at higher LOD levels. Conversely, unlocking border edges naively causes severe cracks whenever adjacent clusters are rendered at different LOD levels.

### 2.1 Alternating-Boundary Cluster DAG Construction

We construct a bottom-up **Directed Acyclic Graph (DAG)** of clusters:

1. **Level 0 (Finest Detail):** Partition the source mesh into spatially compact, connected clusters of at most `MAX_CLUSTER_TRIS = 128` triangles and `MAX_CLUSTER_VERTS = 255` vertices.
2. **Group Formation:** Build the cluster adjacency graph (edge weight = shared boundary vertices/edges). Partition clusters at level $L$ into **Cluster Groups** of target size $G = 8$ maximizing internal shared edges and minimizing cut boundary edges.
3. **Perceptual Boundary-Locked Simplification & FEM Projection:** For each group $g$:
   - Merge all triangles of the child clusters $C(g)$ into a local sub-mesh.
   - Lock every vertex/edge on the *exterior* boundary of group $g$ (shared with outside clusters or open borders); unlock *interior* edges shared between clusters inside $g$.
   - Run perceptual crease/cavity-weighted Quadric Error Metric (QEM) edge-collapse simplification targeting 50% triangle reduction with UV-seam preservation, normal-inversion rejection, and exact 3-point degree-2 Hammer-Stroud consistent FEM $L^2$ normal/cavity projection.
   - Propagate strict monotonic geometric error and enclosing spheres upward:
     $$e(g) = \max\left(\max_{c \in C(g)} e_{\text{own}}(c) + e_{\text{local}}(g),\; \max_{c \in C(g)} e_{\text{own}}(c) \cdot (1 + \epsilon)\right)$$
     $$\forall c \in C(g):\quad \|\mathbf{c}_g - \mathbf{c}_c\| + r_c \le r_g$$
4. **Chebyshev Minimum-Enclosing Normal Cones on $S^2$:** Each cluster fits the exact minimal enclosing cone around its triangle face normals on the unit sphere $S^2$ for conservative local-space backface culling under arbitrary non-uniform instance scales: $(Mp - ME) \cdot ((M^{-1})^T n) = (p - M^{-1}E) \cdot n$.
5. **Monotonic Coarse-to-Fine Ordering:** Clusters are ordered strictly coarse-to-fine (root first, LOD-0 leaves last), allowing the CPU to precompute exact conservative suffix `maxParentError` workgroup cutoffs (`lodCutoffsWgX`) and watertight shadow caps (`shadowStopLod = maxBypassedLod + 1`) so distant instances and shadow passes skip 60–95% of unreachable fine-LOD workgroups with zero false culls.

### 2.2 Monotonic Screen-Space Error Cut & Watertight Per-Group Residency DAG

Given camera position $\mathbf{p}_{\text{cam}}$ and projection scale $K = \frac{\text{viewportHeight}}{2 \tan(\text{fovY}/2)}$:

$$E(e, (\mathbf{c}, r)) = \begin{cases} 0 & \text{if } e < 0 \\ +\infty & \text{if } e = +\infty \\ \dfrac{e \cdot K}{\max(\|\mathbf{c} - \mathbf{p}_{\text{cam}}\| - r,\; d_{\min})} & \text{otherwise} \end{cases}$$

A cluster $c$ renders iff:
- `isGroupReady(c.groupId)` is true (its page is resident AND all parent groups in `parentGroups(g)` are ready via the compact `groupReady` bitfield appended to `pageTableBuffer`), AND
- $E(c.\text{parentError}, c.\text{parentSphere}) > \tau$, AND
- $E(c.\text{ownError}, c.\text{ownSphere}) \le \tau \;\lor\; \neg\text{isGroupReady}(c.\text{childGroupId})$.

Non-resident clusters on the ideal target cut (`!isReady && !wantsFiner`) emit direct `groupRequests[ownGroupId]` (gated on `!waitingHizWarmup` so frame-1 un-occluded teleports never flood occluded pages over 4G), enabling 1-RTT convergence while resident ancestors render seamlessly as crack-free fallbacks.

---

## 3. Binary Formats (`.vgm` v3, `VMZ8`, `VMT3`, `VGS1`/`VMS1`, `WMT1`, `WTX1`)

- **`.vgm` v3 Intermediate Compiled Asset:** 128-byte header, 80 B/cluster metadata, 32 B/page directory, 16 B/group dependency DAG, and uniform **16 KB** pre-baked **`VMZ8`** predictive meshlet pages (`VMZ8_MAGIC = 0x385A4D56`).
- **`VMZ8` Seam-Zippered Predictive Meshlet Codec:**
  - Active-Frontier Edgebreaker (`CLRESB` ~2.0 bits/tri) + **inter-cluster seam-edge zippering** copying ~19% of boundary vertices and their exact normals/cavities/UVs across cluster seams in `<1 bit`.
  - **Page-wide 360° geometric normal accumulation** + multi-parallelogram with in-place Wiener-3/4 integer plane-lifting + interior/boundary normal residual split + multi-neighbor midpoint cavity OR exact integer 3D-guided affine UV prediction + `K=192` `Exp+RawBits`.
- **`VGS1` / `VMS1` Static Byte-Range Geometry Streams (`<asset>.vgs`):**
  - Reorders all non-root pages along a **3D-Hilbert curve per LOD band** and groups every ~4 spatially adjacent pages into an independently decodable **`VMS1` slice** compressed with per-stream 11-bit 4-way `rANS4` + 8-bit 6-context Order-1 Edgebreaker `rANS` (`src/engine/vgs-codec.ts`).
  - Fetches via HTTP `Range: bytes=start-end` with deterministic `?r=start-end` URL keys (bypassing Chromium's per-URL sparse cache lock for full 20–24× HTTP/2 parallelism) and client-side RTT-adaptive gap coalescing (`VgsGapPageCache` caches bridged neighbor pages in RAM so future panning hits memory in `0 ms` with zero wasted bytes).
- Single assets that exceed their GPU pool retain compressed VGS1 records in the existing 16 MiB CPU cache. On a revisit, the streamer splits cached records across decode workers in batches of up to roughly 128 KiB of decoded geometry.
- **`WMT1` World Metadata Pack (`world_<id>.wmeta.gz`):**
  - Bundles every asset's `VMT3` group-deduplicated metadata (`uf16`/8-bit cull spheres), pinned root pages, and `VGS1` slice directory into a single gzip-compressed static request per world (`1.38–2.45 MB`).
- **`WTX1` World AVIF 4:4:4 Texture Pack (`world_<id>.wtex`):**
  - Encodes PBR maps to artifact-minimized BT.709 AVIF 4:4:4 (`tools/compress-textures.py`, applying $C_b$-nulling on 2-channel mesh `_nor`/`_arm` maps for `-51.2%` size at `37.5–40.0 dB` PSNR / `1.91°` mean normal error) and bundles all of a world's textures into ONE static file fetched in parallel with `wmeta.gz`, generating mip chains in a single WebGPU compute pass after `createImageBitmap`.
- **O(1) Bit-Packed GPU Pool (`pagePoolBuffer`):** Stores each cluster's vertices and min-rotated CCW delta triangles at per-cluster minimal bit widths (`bx, by, bz, idxBits, triDeltaBits`, fixed `norBits=8`, `cavBits=select(6,0,hasUvs)`), with a `+16 B` buffer tail guard so unconditional 64/96-bit coalesced vector loads stay 100% in-bounds.

---

## 4. Universal WebGPU 1.0 Core Compatibility & Zero-GC Runtime

- **Strict Universal Limits:** Every compute and render bind group stays strictly within WebGPU 1.0 Core limits (`<= 8` storage buffers, `<= 4` storage textures, `firstInstance = 0` everywhere — encoding the 4 draw buckets cleanly in core `firstVertex = 0 / 512 / 1024 / 1536`).
- **4 KB Cross-Asset `SharedGpuPageArena` (`src/engine/shared-pool.ts`):**
  - The allocator places 16 KB pages at the low end and larger pages at the high end. Adjacent uploads share a copy command. Decoded pages go directly into a 4 MiB mapped transfer buffer. If it is still in use, a separate 4 MiB buffer accepts queue writes.
  - Direct scene-renderer callers can call `beginFeedbackReadbacks(slotIdx, frameIndex)` after submitting each frame, including when `slotIdx` is −1, to recycle mapped transfer memory. `VirtualMeshRenderer` does this automatically.
  - O(1) exact-4-block contiguous span admission cache built **once per frame** across all slices (via two-phase feedback in `VirtualMeshSceneRenderer.beginFeedbackReadbacks`).
  - Zero-GC lazy-sorted size-class LRU eviction + opportunistic `priority=0` stale-only installs (`pageLoadFrame=0, pageLastUsedFrame=0`) that never evict active pages and eliminate tight-pool drops (`0` drops / `1.00×` waste).
- **Single-Pass Topological DAG Demand (`src/engine/streaming-manager.ts`):**
  - Verifies topological parent ordering once at load and propagates GPU group requests in one non-recursive O(V+E) flat-array pass, stamping protected ancestors into a `Uint32Array` generation stamp and sorting missing candidates via native V8 `Float64Array.sort()` on exact 48-bit packed `(prio, lod, pageId)` keys.
- **Smooth-Flight Hi-Z Preservation:** `setDirectCamera()` invalidates previous-frame Hi-Z only on genuine camera cuts (`eyeDelta > 6 m` or `dirDot < 0.85`), preserving conservative `1.14×` motion-padded Hi-Z occlusion culling across continuous programmatic camera flight and smooth orbit/touch movement.
