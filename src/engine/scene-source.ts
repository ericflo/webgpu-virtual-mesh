import type { VirtualMeshSceneDefinition } from './scene-types.ts';
import { fetchStaticWorldMetas, fetchStaticWorldTextures } from './static-range-source.ts';

/** HTTP and CPU-side work that can start before a WebGPU device is available. */
export function prepareSceneSource(scene: VirtualMeshSceneDefinition) {
  const byAsset = new Map<string, typeof scene.instances>();
  for (const inst of scene.instances) {
    let instances = byAsset.get(inst.assetId);
    if (!instances) {
      instances = [];
      byAsset.set(inst.assetId, instances);
    }
    instances.push(inst);
  }
  const activeSpecs = scene.assets.filter(spec => byAsset.has(spec.id));
  const uniqueUrls = new Set<string>([
    scene.floorDiffUrl,
    scene.floorNorUrl,
  ]);
  const keepRawUrls = new Set<string>([
    scene.floorDiffUrl,
    scene.floorNorUrl,
  ]);
  const norArmPairs = new Map<string, { norUrl: string; armUrl: string }>();
  for (const spec of activeSpecs) {
    uniqueUrls.add(spec.diffUrl);
    keepRawUrls.add(spec.diffUrl);
    uniqueUrls.add(spec.norUrl);
    if (spec.hasUvs) {
      uniqueUrls.add(spec.armUrl);
      norArmPairs.set(`norArm|${spec.norUrl}|${spec.armUrl}`, {
        norUrl: spec.norUrl,
        armUrl: spec.armUrl,
      });
    } else {
      keepRawUrls.add(spec.norUrl);
    }
  }

  // Start decoding packed images on arrival, even if the GPU is still initializing.
  const bitmaps = new Map<string, Promise<ImageBitmap>>();
  let released = false;
  const textures = fetchStaticWorldTextures(scene.id, scene.metaBundleIds).then(pack => {
    if (pack && !released) {
      for (const url of uniqueUrls) {
        const blob = pack.get(url);
        if (!blob) continue;
        const bitmap = createImageBitmap(blob, { colorSpaceConversion: 'none' });
        // decodeTexture propagates the error when the renderer consumes this image.
        void bitmap.catch(() => {});
        bitmaps.set(url, bitmap);
      }
    }
    return pack;
  });

  async function decodeTexture(url: string): Promise<ImageBitmap> {
    const pack = await textures;
    const bitmap = bitmaps.get(url);
    if (bitmap) {
      bitmaps.delete(url);
      return bitmap;
    }
    let blob = pack?.get(url);
    if (!blob) {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`Failed to fetch texture ${url}: HTTP ${response.status}`);
      blob = await response.blob();
    }
    return createImageBitmap(blob, { colorSpaceConversion: 'none' });
  }

  function releaseBitmaps(): void {
    released = true;
    for (const bitmap of bitmaps.values()) void bitmap.then(image => image.close(), () => {});
    bitmaps.clear();
  }

  return {
    scene, byAsset, activeSpecs, uniqueUrls, keepRawUrls, norArmPairs,
    textures, decodeTexture, releaseBitmaps,
    metadata: fetchStaticWorldMetas(scene.id, activeSpecs.map(spec => spec.id), scene.metaBundleIds),
  };
}

export type PreparedSceneSource = ReturnType<typeof prepareSceneSource>;
