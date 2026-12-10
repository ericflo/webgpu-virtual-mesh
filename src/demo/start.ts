import { getStaticBasePath } from '../engine/static-range-source.ts';
import { getSharedDecodePool } from '../engine/decode-pool.ts';
import { prepareSceneSource } from '../engine/scene-source.ts';
import { requestVirtualMeshDevice } from '../engine/device.ts';
import { SHOWCASE_WORLDS } from './showcase-worlds.ts';
import type { VgmCatalogEntry } from '../engine/vgm-format.ts';

// Begin device setup and catalog I/O while the renderer module downloads.
const deviceReady = requestVirtualMeshDevice();
const catalogReady = fetch(`${getStaticBasePath()}/catalog.json`)
  .then(async (response): Promise<VgmCatalogEntry[]> => response.ok ? await response.json() : [])
  .catch((): VgmCatalogEntry[] => []);
const demo = import('./main.ts');
if (navigator.gpu) getSharedDecodePool().warmUp();
// Errors are reported by bootstrap once the UI is available.
void deviceReady.catch(() => {});
void catalogReady.then(async catalog => {
  const id = new URLSearchParams(location.search).get('asset');
  const initial = catalog.find(asset => asset.id === id) ?? catalog[0];
  const factory = navigator.gpu && initial && SHOWCASE_WORLDS.get(initial.id);
  const source = factory ? prepareSceneSource(factory()) : undefined;
  if (source) void Promise.allSettled([source.metadata, source.textures]);
  const { bootstrap } = await demo;
  try {
    await bootstrap(deviceReady, catalog, source);
  } finally {
    source?.releaseBitmaps();
  }
});
