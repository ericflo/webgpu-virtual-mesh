import type { PreparedSceneSource } from '../engine/scene-source.ts';
import { SHOWCASE_WORLDS } from './showcase-worlds.ts';
import type { VirtualMeshDevice } from '../engine/device.ts';
import {
  VirtualMeshRenderer,
  type CameraPose,
  type VgmCatalogEntry,
  type VisMode,
} from '../engine/index.ts';
interface CameraPreset {
  name: string;
  pose?: CameraPose;
  canyonBookmarkId?: string;
}

const ASSET_PRESETS: Record<string, CameraPreset[]> = {
  sanctum_canyon: [
    { name: 'Sunlit Sanctum', canyonBookmarkId: 'sanctum' },
    { name: 'Statue Macro', canyonBookmarkId: 'statue_closeup' },
    { name: 'Canyon Gate', canyonBookmarkId: 'canyon_gate' },
    { name: 'Colonnade Walk', canyonBookmarkId: 'sentinel_colonnade' },
    { name: 'Cliff Sanctuary', canyonBookmarkId: 'cliff_sanctuary' },
    { name: 'Sun Valley', canyonBookmarkId: 'valley_aerial' },
  ],
  rimefrost_fjord: [
    { name: 'Aurora Fjord', canyonBookmarkId: 'fjord_sanctum' },
    { name: 'Neptune Macro', canyonBookmarkId: 'neptune_macro' },
    { name: 'Titans Strait', canyonBookmarkId: 'titan_channel' },
    { name: 'Storm Eagle', canyonBookmarkId: 'eagle_crag' },
    { name: 'Glacial Arch', canyonBookmarkId: 'sea_arch' },
    { name: 'Polar Vista', canyonBookmarkId: 'arctic_aerial' },
  ],
  emerald_cloister: [
    { name: 'Mirror Cloister', canyonBookmarkId: 'cloister_pool' },
    { name: 'Ta Prohm Macro', canyonBookmarkId: 'ta_prohm_macro' },
    { name: 'Panther Lair', canyonBookmarkId: 'panther_lair' },
    { name: 'Strangler Gate', canyonBookmarkId: 'root_archway' },
    { name: 'Inner Sanctum', canyonBookmarkId: 'inner_sanctum' },
    { name: 'Canopy Vista', canyonBookmarkId: 'canopy_aerial' },
  ],
  spire_archipelago: [
    { name: 'Aurelian Bay', canyonBookmarkId: 'archipelago_harbor' },
    { name: 'Athena Macro', canyonBookmarkId: 'athena_macro' },
    { name: 'Triton Strait', canyonBookmarkId: 'triton_strait' },
    { name: 'Sphinx Jetty', canyonBookmarkId: 'sphinx_pier' },
    { name: 'Mercury Arch', canyonBookmarkId: 'mercury_arch' },
    { name: 'Aegean Vista', canyonBookmarkId: 'aegean_aerial' },
  ],
  amberwood_forest: [
    { name: 'Cathedral Nave', canyonBookmarkId: 'amberwood_nave' },
    { name: 'Retable Macro', canyonBookmarkId: 'retable_macro' },
    { name: 'Hounds Glade', canyonBookmarkId: 'greyhounds_glade' },
    { name: 'Abbey Portal', canyonBookmarkId: 'abbey_portal' },
    { name: 'High Sanctuary', canyonBookmarkId: 'high_sanctuary' },
    { name: 'Alpine Vista', canyonBookmarkId: 'alpine_aerial' },
  ],
  basalt_citadel: [
    {
      name: 'Hero Overview',
      pose: { distance: 11.8, azimuth: 0.72, elevation: 0.26, target: [0, 1.45, 0] },
    },
    {
      name: 'Spire Close-Up',
      pose: { distance: 4.5, azimuth: 0.58, elevation: 0.22, target: [0.0, 3.85, 0.0] },
    },
    {
      name: 'Terrace Grazing',
      pose: { distance: 6.2, azimuth: 2.15, elevation: 0.16, target: [-0.6, 1.4, 0.4] },
    },
    {
      name: 'Micro-Relief',
      pose: { distance: 2.5, azimuth: -0.78, elevation: 0.24, target: [-2.2, 1.05, 2.1] },
    },
  ],
  obsidian_reliquary: [
    {
      name: 'Hero Overview',
      pose: { distance: 10.6, azimuth: 0.65, elevation: 0.50, target: [0, 0.0, 0] },
    },
    {
      name: 'Filigree Macro',
      pose: { distance: 2.6, azimuth: 0.65, elevation: 0.24, target: [2.45, 0.05, 2.2] },
    },
    {
      name: 'Archway Occlusion',
      pose: { distance: 7.4, azimuth: 1.45, elevation: 0.12, target: [0.0, 0.0, 0.0] },
    },
    {
      name: 'Braided Crest',
      pose: { distance: 4.4, azimuth: -1.15, elevation: 0.58, target: [-2.1, 0.15, 1.6] },
    },
  ],
};

function fmtCount(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(Math.round(n));
}

function fmtBytes(b: number): string {
  if (b >= 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(1)} MB`;
  if (b >= 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${Math.round(b)} B`;
}

// Accurate PSNR + MAE + Interior Crack calculation for live interactive Full-Fidelity Comparison
function computeQuickDiffMetrics(
  virt: Uint8Array,
  ref: Uint8Array,
  width: number,
  height: number
): { psnr: number; mae: number; interiorCrackPx: number } {
  let mseSum = 0;
  let absSum = 0;
  let interiorCrackPx = 0;
  const nPx = width * height;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const dr = virt[i] - ref[i];
      const dg = virt[i + 1] - ref[i + 1];
      const db = virt[i + 2] - ref[i + 2];
      mseSum += dr * dr + dg * dg + db * db;
      absSum += Math.abs(dr) + Math.abs(dg) + Math.abs(db);
      if (ref[i + 3] > 127 && virt[i + 3] <= 127 && x > 0 && x + 1 < width && y > 0 && y + 1 < height) {
        let allNbrInRef = true;
        for (let dy = -1; dy <= 1 && allNbrInRef; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (ref[((y + dy) * width + (x + dx)) * 4 + 3] <= 127) {
              allNbrInRef = false;
              break;
            }
          }
        }
        if (allNbrInRef) interiorCrackPx++;
      }
    }
  }
  const mse = mseSum / Math.max(1, nPx * 3);
  const psnr = mse <= 1e-9 ? 99.0 : 10 * Math.log10((255 * 255) / mse);
  const mae = absSum / Math.max(1, nPx * 3);
  return { psnr, mae, interiorCrackPx };
}

export async function bootstrap(
  deviceReady: Promise<VirtualMeshDevice>,
  catalog: VgmCatalogEntry[],
  initialScene?: PreparedSceneSource
) {
  const canvas = document.getElementById('gpu-canvas') as HTMLCanvasElement;
  const errorBanner = document.getElementById('error-banner') as HTMLDivElement;

  const renderer = new VirtualMeshRenderer(canvas);

  // Layout marker for CSS: `desk` whenever the phone layout's media query does not match (styles.css scopes the
  // desktop collapse controls to it, because the phone sheets reuse the same panels).
  const phoneLayout = window.matchMedia('(max-width: 860px), ((max-height: 540px) and (pointer: coarse))');
  const syncLayoutClass = () => document.body.classList.toggle('desk', !phoneLayout.matches);
  syncLayoutClass();
  phoneLayout.addEventListener('change', syncLayoutClass);

  // Desktop collapse toggles: one per panel, each remembered across visits (benchmark runs always start expanded).
  type HudPanel = 'telemetry' | 'film' | 'lenses' | 'views';
  const HUD_PREFS_KEY = 'vgm-hud-collapsed';
  const hudCollapsed: Partial<Record<HudPanel, boolean>> = {};
  if (new URLSearchParams(window.location.search).get('bench') !== '1') {
    try {
      Object.assign(hudCollapsed, JSON.parse(window.localStorage.getItem(HUD_PREFS_KEY) ?? '{}'));
    } catch {
      // no storage, or not ours: start expanded
    }
  }
  const wireHudCollapse = (panel: HudPanel, btnId: string, hostId: string, what: string) => {
    const btn = document.getElementById(btnId) as HTMLButtonElement;
    const host = document.getElementById(hostId) as HTMLElement;
    const apply = (collapsed: boolean) => {
      host.classList.toggle('hud-collapsed', collapsed);
      btn.textContent = collapsed ? '+' : '−';
      btn.title = `${collapsed ? 'Expand' : 'Collapse'} ${what}`;
      btn.setAttribute('aria-label', btn.title);
      btn.setAttribute('aria-expanded', String(!collapsed));
    };
    apply(hudCollapsed[panel] === true);
    btn.addEventListener('click', () => {
      const collapsed = !host.classList.contains('hud-collapsed');
      apply(collapsed);
      hudCollapsed[panel] = collapsed;
      try {
        window.localStorage.setItem(HUD_PREFS_KEY, JSON.stringify(hudCollapsed));
      } catch {
        // the choice still holds for this visit
      }
      btn.blur(); // keep Space (auto-orbit) and the fly keys away from the button
    });
  };
  wireHudCollapse('telemetry', 'btn-hud-collapse', 'hud-top-left', 'telemetry');
  wireHudCollapse('film', 'btn-film-collapse', 'film-card', 'film link');
  wireHudCollapse('lenses', 'btn-vis-collapse', 'hud-bottom-left', 'X-Ray lenses');
  wireHudCollapse('views', 'btn-views-collapse', 'canyon-hud', 'views');

  const showError = (msg: string) => {
    errorBanner.textContent = msg;
    // The demo cannot run here, so offer the film, which shows it running.
    const film = document.createElement('a');
    film.href = 'https://webgpu-virtual-mesh-explainer.neuralcolumn.com/';
    film.target = '_blank';
    film.rel = 'noopener';
    film.className = 'error-film-link';
    film.textContent = 'Watch the 23-minute explainer film instead\u00a0↗';
    errorBanner.append(film);
    errorBanner.classList.remove('hidden');
  };

  try {
    await renderer.init(deviceReady);
  } catch (err) {
    showError(`WebGPU initialization failed: ${err instanceof Error ? err.message : String(err)}`);
    return;
  }

  // Register demo showcase multi-asset scenes with the generic virtualized mesh engine
  for (const [id, factory] of SHOWCASE_WORLDS) renderer.registerSceneFactory(id, factory);

  const gpuBadge = document.getElementById('gpu-badge') as HTMLSpanElement;
  gpuBadge.textContent =
    renderer.adapterVendor !== 'unknown'
      ? `WebGPU · ${renderer.adapterVendor.toUpperCase()} ${renderer.adapterArch} · Static VGS1`
      : 'WebGPU · Static VGS1';

  const urlParams = new URLSearchParams(window.location.search);
  const benchMode = urlParams.get('bench') === '1';

  const resizeCanvas = () => {
    const dpr = benchMode ? 1 : Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(window.innerWidth * dpr));
    const h = Math.max(1, Math.floor(window.innerHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
  };
  resizeCanvas();
  window.addEventListener('resize', resizeCanvas);

  if (catalog.length === 0) {
    showError('No packed static VGS1 assets found. Run `npm run pack:static` first.');
    return;
  }

  // UI elements
  const selAsset = document.getElementById('sel-asset') as HTMLSelectElement;
  const assetSubtitle = document.getElementById('asset-subtitle') as HTMLParagraphElement;
  const presetsWrap = document.getElementById('camera-presets') as HTMLDivElement;
  const orbitBtnWrap = document.getElementById('orbit-btn-wrap') as HTMLDivElement;
  const visPills = document.getElementById('vis-pills') as HTMLDivElement;
  const btnVis0 = document.getElementById('btn-vis-0') as HTMLButtonElement;
  const lodLegend = document.getElementById('lod-legend') as HTMLDivElement;
  const hintLine = document.getElementById('hint-line') as HTMLDivElement;
  const rngThresh = document.getElementById('rng-thresh') as HTMLInputElement;
  const valThresh = document.getElementById('val-thresh') as HTMLSpanElement;
  const rngBudget = document.getElementById('rng-budget') as HTMLInputElement;
  const valBudget = document.getElementById('val-budget') as HTMLSpanElement;
  const chkFreeze = document.getElementById('chk-freeze') as HTMLInputElement;
  const chkFrustum = document.getElementById('chk-frustum') as HTMLInputElement;
  const chkBackface = document.getElementById('chk-backface') as HTMLInputElement;
  const chkHiz = document.getElementById('chk-hiz') as HTMLInputElement;
  const selThrottle = document.getElementById('sel-throttle') as HTMLSelectElement;
  const btnOrbit = document.getElementById('btn-orbit') as HTMLButtonElement;
  const btnFlush = document.getElementById('btn-flush') as HTMLButtonElement;
  const btnCompare = document.getElementById('btn-compare') as HTMLButtonElement;
  const btnCollapse = document.getElementById('btn-collapse') as HTMLButtonElement;
  const controlPanel = document.getElementById('control-panel') as HTMLElement;
  const panelHeader = controlPanel.querySelector('.panel-header') as HTMLDivElement;
  const panelBody = document.getElementById('panel-body') as HTMLDivElement;

  // Showcase World Cinema HUD & Freeze Banner elements
  const canyonHud = document.getElementById('canyon-hud') as HTMLDivElement;
  const canyonBadge = document.getElementById('canyon-badge') as HTMLSpanElement;
  const canyonBookmarks = document.getElementById('canyon-bookmarks') as HTMLDivElement;
  const btnCanyonTour = document.getElementById('btn-canyon-tour') as HTMLButtonElement;
  const btnCanyonFreeze = document.getElementById('btn-canyon-freeze') as HTMLButtonElement;
  const freezeBanner = document.getElementById('freeze-banner') as HTMLDivElement;
  const freezeCopy = document.getElementById('freeze-copy') as HTMLDivElement;
  const btnResumeDrive = document.getElementById('btn-resume-drive') as HTMLButtonElement;

  // Comparison overlay elements
  const compareOverlay = document.getElementById('compare-overlay') as HTMLDivElement;
  const compareRefCanvas = document.getElementById('compare-ref-canvas') as HTMLCanvasElement;
  const compareDivider = document.getElementById('compare-divider') as HTMLDivElement;
  const compareMetricsPill = document.getElementById('compare-metrics-pill') as HTMLDivElement;

  // Mobile compact HUD & single-sheet drawer controls (active <= 860px / coarse landscape)
  const mBtnStats = document.getElementById('m-btn-stats') as HTMLButtonElement;
  const mCompactStats = document.getElementById('m-compact-stats') as HTMLSpanElement;
  const hudCompactStats = document.getElementById('hud-compact-stats') as HTMLSpanElement;
  const btnHudClean = document.getElementById('btn-hud-clean') as HTMLButtonElement;
  const mBtnClean = document.getElementById('m-btn-clean') as HTMLButtonElement;
  const mBtnWorlds = document.getElementById('m-btn-worlds') as HTMLButtonElement;
  const mBtnRestore = document.getElementById('m-btn-restore') as HTMLButtonElement;
  const mBtnTour = document.getElementById('m-btn-tour') as HTMLButtonElement;
  const mBtnViews = document.getElementById('m-btn-views') as HTMLButtonElement;
  const mBtnXray = document.getElementById('m-btn-xray') as HTMLButtonElement;
  const mBtnCut = document.getElementById('m-btn-cut') as HTMLButtonElement;

  type MobileSheet = 'none' | 'stats' | 'views' | 'xray' | 'worlds';
  let activeMobileSheet: MobileSheet = 'none';
  let cleanHud = false;

  const isMobileLayout = () => phoneLayout.matches;

  const setMobileSheet = (sheet: MobileSheet) => {
    activeMobileSheet = sheet;
    document.body.classList.toggle('m-sheet-stats', sheet === 'stats');
    document.body.classList.toggle('m-sheet-views', sheet === 'views');
    document.body.classList.toggle('m-sheet-xray', sheet === 'xray');
    document.body.classList.toggle('m-sheet-worlds', sheet === 'worlds');
    mBtnStats.classList.toggle('active', sheet === 'stats');
    mBtnViews.classList.toggle('active', sheet === 'views');
    mBtnXray.classList.toggle('active', sheet === 'xray' || renderer.settings.visMode !== 0);
    mBtnWorlds.classList.toggle('active', sheet === 'worlds');
    if (sheet === 'worlds') {
      panelBody.classList.remove('hidden');
      btnCollapse.textContent = '×';
    } else if (isMobileLayout()) {
      btnCollapse.textContent = '+';
    }
  };

  // Every overlay hidden, on either layout: the phone's eye button, the desktop's eye button, or H
  const setCleanHud = (clean: boolean) => {
    cleanHud = clean;
    if (clean) setMobileSheet('none');
    document.body.classList.toggle('m-clean-hud', clean);
    mBtnRestore.classList.toggle('hidden', !clean);
  };

  const VIS_SHORT_LABELS = ['X-Ray', 'Mosaic', 'LOD', 'Wire', 'Radar', 'Normals'];

  let compareActive = false;
  let splitRatio = 0.5;
  let autoOrbit = false;
  let currentAssetEntry: VgmCatalogEntry = catalog[0];
  let preFreezeVisMode: VisMode = 0;

  const setPanelCollapsed = (collapsed: boolean) => {
    panelBody.classList.toggle('hidden', collapsed);
    btnCollapse.textContent = collapsed ? '+' : '−';
  };

  const setVisMode = (mode: VisMode) => {
    renderer.settings.visMode = mode;
    for (const btn of visPills.querySelectorAll('button')) {
      btn.classList.toggle('active', Number(btn.dataset.vis) === mode);
    }
    lodLegend.classList.toggle('hidden', mode !== 2);
    mBtnXray.textContent = `${VIS_SHORT_LABELS[mode] ?? 'X-Ray'} ▴`;
    mBtnXray.classList.toggle('active', activeMobileSheet === 'xray' || mode !== 0);
  };

  const populateCanyonBookmarks = () => {
    canyonBookmarks.innerHTML = '';
    const scene = renderer.sceneRenderer?.scene;
    if (!scene) return;
    canyonBadge.textContent = scene.badgeTitle;
    for (const bm of scene.bookmarks) {
      const b = document.createElement('button');
      b.dataset.bm = bm.id;
      b.textContent = bm.label;
      canyonBookmarks.appendChild(b);
    }
  };

  const syncCanyonBookmarkButtons = () => {
    const activeBm = renderer.sceneRenderer?.activeBookmarkId ?? '';
    const tourOn = Boolean(renderer.sceneRenderer?.tourActive);
    for (const btn of canyonBookmarks.querySelectorAll('button[data-bm]')) {
      btn.classList.toggle('active', !tourOn && (btn as HTMLButtonElement).dataset.bm === activeBm);
    }
    btnCanyonTour.classList.toggle('active', tourOn);
    btnCanyonTour.textContent = tourOn ? '❚❚ Pause Tour' : '▶ Guided Tour';
    if (renderer.isSceneMode) {
      mBtnTour.classList.toggle('active', tourOn);
      mBtnTour.textContent = tourOn ? '❚❚ Tour' : '▶ Tour';
    } else {
      mBtnTour.classList.toggle('active', autoOrbit);
      mBtnTour.textContent = autoOrbit ? '❚❚ Orbit' : '⟳ Orbit';
    }
  };

  const syncFreezeUi = (frozen: boolean) => {
    chkFreeze.checked = frozen;
    btnCanyonFreeze.classList.toggle('active', frozen);
    btnCanyonFreeze.textContent = frozen
      ? '▶ Return to World View (F)'
      : '⚡ Freeze Camera & Inspect Cut (F)';
    mBtnCut.classList.toggle('active', frozen);
    mBtnCut.textContent = frozen ? '▶ Live' : '⚡ Cut';
    const worldTitle = renderer.sceneRenderer?.scene.badgeTitle ?? 'VIRTUALIZED WORLD';
    freezeCopy.innerHTML = `<strong>FROZEN ${worldTitle} CUT</strong> — Everything outside the cyan cone was <b>culled live on the GPU</b> from 100M+ virtualized triangles. Drag to orbit!`;
    btnResumeDrive.textContent = 'Resume View (F)';
    freezeBanner.classList.toggle('hidden', !(frozen && renderer.isSceneMode));
    syncCanyonBookmarkButtons();
  };

  const toggleFreezeAndFlyUp = (forceState?: boolean) => {
    const next = forceState !== undefined ? forceState : !renderer.settings.freezeLodCamera;
    if (renderer.isSceneMode) {
      if (next) {
        preFreezeVisMode = renderer.settings.visMode;
        renderer.triggerFreezeAndFlyUp(true);
        if (preFreezeVisMode === 0) {
          setVisMode(1);
        }
      } else {
        renderer.triggerFreezeAndFlyUp(false);
        setVisMode(preFreezeVisMode);
      }
    } else {
      renderer.setFreezeLodCamera(next);
    }
    syncFreezeUi(renderer.settings.freezeLodCamera);
  };

  const closeCompare = () => {
    compareActive = false;
    compareOverlay.classList.add('hidden');
    btnCompare.classList.remove('active');
    btnCompare.textContent = 'Compare vs Full-Fidelity Ref';
    renderer.releaseGroundTruthReference();
  };

  for (const item of catalog) {
    const opt = document.createElement('option');
    opt.value = item.id;
    opt.textContent = `${item.title} (${fmtCount(item.sourceTriangleCount)} tris)`;
    selAsset.appendChild(opt);
  }

  const populatePresets = (assetId: string, entry: VgmCatalogEntry) => {
    presetsWrap.innerHTML = '';
    const presets = ASSET_PRESETS[assetId] ?? [{ name: 'Overview', pose: entry.defaultCamera }];
    for (const p of presets) {
      const b = document.createElement('button');
      b.textContent = p.name;
      b.addEventListener('click', () => {
        if (compareActive) closeCompare();
        if (renderer.settings.freezeLodCamera) toggleFreezeAndFlyUp(false);
        autoOrbit = false;
        btnOrbit.classList.remove('active');
        if (p.canyonBookmarkId && renderer.sceneRenderer) {
          renderer.sceneRenderer.applyBookmark(p.canyonBookmarkId, renderer.camera, false);
          syncCanyonBookmarkButtons();
        } else if (p.pose) {
          renderer.camera.animateToPose(p.pose);
        }
        if (isMobileLayout()) setMobileSheet('none');
      });
      presetsWrap.appendChild(b);
    }
  };

  const selectAsset = async (assetId: string, explicitPose?: CameraPose, source?: PreparedSceneSource) => {
    if (compareActive) closeCompare();
    const entry = catalog.find((c) => c.id === assetId) ?? catalog[0];
    currentAssetEntry = entry;
    selAsset.value = entry.id;
    assetSubtitle.textContent = entry.subtitle;
    populatePresets(entry.id, entry);

    // Choose balanced pool budgets per showcase (56 MB for 100M+ tri multi-asset worlds, 24 MB studio)
    const isShowcaseWorld = SHOWCASE_WORLDS.has(entry.id);
    if (!benchMode) {
      const targetMB = isShowcaseWorld ? 56 : 24;
      renderer.settings.memoryBudgetMB = targetMB;
      rngBudget.value = String(targetMB);
      valBudget.textContent = `${targetMB} MB`;
    }

    const defaultPose =
      explicitPose ??
      (isShowcaseWorld
        ? undefined
        : ASSET_PRESETS[entry.id]?.[0]?.pose ?? entry.defaultCamera);
    if (source) await renderer.loadScene(source, defaultPose);
    else await renderer.loadAsset(entry.id, defaultPose);

    const isScene = renderer.isSceneMode;
    if (isScene) {
      populateCanyonBookmarks();
    }
    canyonHud.classList.toggle('hidden', !isScene);
    orbitBtnWrap.classList.toggle('hidden', isScene);
    btnCompare.classList.toggle('hidden', isScene);
    controlPanel.classList.toggle('full-height', !isScene);
    btnVis0.textContent = isScene
      ? (renderer.sceneRenderer?.scene.vis0Label ?? '1 · Virtual World')
      : '1 · Studio PBR';
    hintLine.innerHTML = isScene
      ? 'Drag: Orbit · <code>W A S D</code> + <code>Q E</code>: Fast Fly · <code>Shift</code> 3× Turbo · <code>F</code> Freeze Cut · <code>1–6</code> X-Ray · <code>H</code> Hide HUD'
      : 'Drag: Orbit · Shift+Drag / Right-Drag: Pan · Scroll: Zoom · <code>F</code> Freeze LOD · <code>Space</code> Auto-Orbit · <code>H</code> Hide HUD';

    // Keep hero showcases clean and full-bleed on load; open Inspector automatically on studio sculpts (desktop only)
    if (!benchMode) {
      setPanelCollapsed(isScene || isMobileLayout());
    }
    mBtnViews.classList.toggle('hidden', !isScene);
    if (isMobileLayout()) setMobileSheet('none');
    syncFreezeUi(false);
    syncCanyonBookmarkButtons();
  };

  const initialAsset = urlParams.get('asset') || catalog[0].id;
  await selectAsset(initialAsset, undefined, initialScene);

  // Wire UI controls
  selAsset.addEventListener('change', () => {
    if (isMobileLayout()) setMobileSheet('none');
    void selectAsset(selAsset.value);
  });

  visPills.addEventListener('click', (ev) => {
    const target = (ev.target as HTMLElement).closest('button');
    if (!target) return;
    setVisMode(Number(target.dataset.vis) as VisMode);
    if (isMobileLayout()) setMobileSheet('none');
  });

  canyonBookmarks.addEventListener('click', (ev) => {
    const btn = (ev.target as HTMLElement).closest('button[data-bm]') as HTMLButtonElement | null;
    if (!btn || !renderer.sceneRenderer) return;
    if (renderer.settings.freezeLodCamera) toggleFreezeAndFlyUp(false);
    renderer.sceneRenderer.applyBookmark(btn.dataset.bm!, renderer.camera, false);
    syncCanyonBookmarkButtons();
    if (isMobileLayout()) setMobileSheet('none');
  });

  // Wire mobile compact top & bottom dock buttons
  mBtnStats.addEventListener('click', () => {
    setMobileSheet(activeMobileSheet === 'stats' ? 'none' : 'stats');
  });
  mBtnWorlds.addEventListener('click', () => {
    setMobileSheet(activeMobileSheet === 'worlds' ? 'none' : 'worlds');
  });
  mBtnClean.addEventListener('click', () => {
    setCleanHud(!cleanHud);
  });
  mBtnRestore.addEventListener('click', () => {
    setCleanHud(false);
  });
  btnHudClean.addEventListener('click', (ev) => {
    ev.stopPropagation(); // it sits in the inspector's header, which toggles the inspector on click
    setCleanHud(true);
  });
  mBtnTour.addEventListener('click', () => {
    if (renderer.isSceneMode && renderer.sceneRenderer) {
      if (renderer.settings.freezeLodCamera) toggleFreezeAndFlyUp(false);
      renderer.sceneRenderer.tourActive = !renderer.sceneRenderer.tourActive;
      if (!renderer.sceneRenderer.tourActive) renderer.camera.clearDirectLookAt();
      syncCanyonBookmarkButtons();
    } else {
      autoOrbit = !autoOrbit;
      btnOrbit.classList.toggle('active', autoOrbit);
      if (autoOrbit && compareActive) closeCompare();
      syncCanyonBookmarkButtons();
    }
  });
  mBtnViews.addEventListener('click', () => {
    setMobileSheet(activeMobileSheet === 'views' ? 'none' : 'views');
  });
  mBtnXray.addEventListener('click', () => {
    setMobileSheet(activeMobileSheet === 'xray' ? 'none' : 'xray');
  });
  mBtnCut.addEventListener('click', () => {
    if (isMobileLayout()) setMobileSheet('none');
    toggleFreezeAndFlyUp();
  });

  btnCanyonTour.addEventListener('click', () => {
    if (!renderer.sceneRenderer) return;
    if (renderer.settings.freezeLodCamera) toggleFreezeAndFlyUp(false);
    renderer.sceneRenderer.tourActive = !renderer.sceneRenderer.tourActive;
    if (!renderer.sceneRenderer.tourActive) {
      renderer.camera.clearDirectLookAt();
    }
    syncCanyonBookmarkButtons();
  });

  btnCanyonFreeze.addEventListener('click', () => {
    toggleFreezeAndFlyUp();
  });

  btnResumeDrive.addEventListener('click', () => {
    toggleFreezeAndFlyUp(false);
  });

  rngThresh.addEventListener('input', () => {
    const v = Number(rngThresh.value);
    renderer.settings.errorThresholdPx = v;
    valThresh.textContent = `${v.toFixed(2)} px`;
  });

  rngBudget.addEventListener('input', () => {
    valBudget.textContent = `${Number(rngBudget.value)} MB`;
  });
  rngBudget.addEventListener('change', () => {
    renderer.rebuildPool(Number(rngBudget.value));
  });

  chkFreeze.addEventListener('change', () => {
    toggleFreezeAndFlyUp(chkFreeze.checked);
  });
  chkFrustum.addEventListener('change', () => {
    renderer.settings.enableFrustumCulling = chkFrustum.checked;
  });
  chkBackface.addEventListener('change', () => {
    renderer.settings.enableBackfaceCulling = chkBackface.checked;
  });
  chkHiz.addEventListener('change', () => {
    renderer.settings.enableOcclusionCulling = chkHiz.checked;
    renderer.invalidateHiZ();
  });

  selThrottle.addEventListener('change', () => {
    if (selThrottle.value === '4g') {
      renderer.settings.netSim = { delayMs: 35, kbps: 25000 };
    } else if (selThrottle.value === '3g') {
      renderer.settings.netSim = { delayMs: 120, kbps: 3000 };
    } else {
      renderer.settings.netSim = { delayMs: 0, kbps: 0 };
    }
  });

  btnOrbit.addEventListener('click', () => {
    autoOrbit = !autoOrbit;
    btnOrbit.classList.toggle('active', autoOrbit);
    if (autoOrbit && compareActive) closeCompare();
  });

  btnFlush.addEventListener('click', () => {
    if (renderer.isSceneMode && renderer.sceneRenderer) {
      renderer.sceneRenderer.resetPoolsToRoot();
    } else {
      renderer.streaming?.resetCountersAndAbort();
      renderer.pool?.resetToRootOnly();
    }
  });

  panelHeader.addEventListener('click', () => {
    if (isMobileLayout()) {
      setMobileSheet('none');
    } else {
      setPanelCollapsed(!panelBody.classList.contains('hidden'));
    }
  });

  btnCompare.addEventListener('click', async () => {
    if (compareActive) {
      closeCompare();
      return;
    }
    autoOrbit = false;
    btnOrbit.classList.remove('active');
    btnCompare.textContent = 'Rendering Full-Fidelity Ref...';
    btnCompare.disabled = true;
    try {
      const w = canvas.width;
      const h = canvas.height;
      const virt = await renderer.captureOffscreenFrame(w, h, false);
      const ref = await renderer.captureOffscreenFrame(w, h, true);
      const diff = computeQuickDiffMetrics(virt.rgba, ref.rgba, w, h);

      compareRefCanvas.width = w;
      compareRefCanvas.height = h;
      const ctx2d = compareRefCanvas.getContext('2d')!;
      const rgbaCopy = new Uint8ClampedArray(ref.rgba.byteLength);
      rgbaCopy.set(ref.rgba);
      const imgData = new ImageData(rgbaCopy, w, h);
      ctx2d.putImageData(imgData, 0, 0);

      splitRatio = 0.5;
      compareRefCanvas.style.clipPath = `inset(0 0 0 ${splitRatio * 100}%)`;
      compareDivider.style.left = `${splitRatio * 100}%`;
      compareMetricsPill.textContent =
        `PSNR ${diff.psnr.toFixed(2)} dB · MAE ${diff.mae.toFixed(2)}/255 · Interior Cracks ${diff.interiorCrackPx} px · ` +
        `Virt ${fmtCount(virt.gpuStats.visibleTriangles)} vs Ref ${fmtCount(ref.gpuStats.visibleTriangles)} tris`;

      compareOverlay.classList.remove('hidden');
      compareActive = true;
      btnCompare.classList.add('active');
      btnCompare.textContent = 'Exit Reference Compare';
    } catch (err) {
      console.error('Compare error:', err);
      btnCompare.textContent = 'Compare Failed (Retry)';
    } finally {
      btnCompare.disabled = false;
    }
  });

  // Draggable split-screen divider
  let draggingDivider = false;
  compareDivider.addEventListener('pointerdown', (ev) => {
    draggingDivider = true;
    compareDivider.setPointerCapture(ev.pointerId);
    ev.stopPropagation();
  });
  window.addEventListener('pointermove', (ev) => {
    if (!draggingDivider) return;
    splitRatio = Math.max(0.05, Math.min(0.95, ev.clientX / window.innerWidth));
    compareRefCanvas.style.clipPath = `inset(0 0 0 ${splitRatio * 100}%)`;
    compareDivider.style.left = `${splitRatio * 100}%`;
  });
  window.addEventListener('pointerup', () => {
    draggingDivider = false;
  });

  // Mouse, Wheel & Multi-Touch Orbit / Pan / Pinch-to-Zoom interactions
  // (1-finger drag = orbit, 2-finger pinch = zoom + pan; tapping canvas auto-closes open mobile sheets!)
  let dragMode: 'none' | 'orbit' | 'pan' = 'none';
  let lastX = 0;
  let lastY = 0;
  const activePointers = new Map<number, { x: number; y: number }>();
  let lastPinchDist = 0;
  let lastPinchMidX = 0;
  let lastPinchMidY = 0;

  const stopAutoMotion = () => {
    if (compareActive) closeCompare();
    autoOrbit = false;
    btnOrbit.classList.remove('active');
    if (renderer.isSceneMode && renderer.sceneRenderer && renderer.sceneRenderer.tourActive) {
      renderer.sceneRenderer.tourActive = false;
      renderer.camera.clearDirectLookAt();
    }
    syncCanyonBookmarkButtons();
  };

  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', (ev) => {
    if (activeMobileSheet !== 'none') {
      setMobileSheet('none');
    }
    stopAutoMotion();
    activePointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
    canvas.setPointerCapture(ev.pointerId);

    if (activePointers.size === 1) {
      dragMode = ev.button === 2 || ev.shiftKey ? 'pan' : 'orbit';
      lastX = ev.clientX;
      lastY = ev.clientY;
    } else if (activePointers.size === 2) {
      dragMode = 'none';
      const [p1, p2] = Array.from(activePointers.values());
      lastPinchDist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
      lastPinchMidX = (p1.x + p2.x) * 0.5;
      lastPinchMidY = (p1.y + p2.y) * 0.5;
    }
  });
  canvas.addEventListener('pointermove', (ev) => {
    if (!activePointers.has(ev.pointerId)) return;
    activePointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });

    if (activePointers.size === 2) {
      const [p1, p2] = Array.from(activePointers.values());
      const dist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
      const midX = (p1.x + p2.x) * 0.5;
      const midY = (p1.y + p2.y) * 0.5;
      if (lastPinchDist > 8 && dist > 8) {
        const ratio = Math.max(0.75, Math.min(1.33, lastPinchDist / dist));
        renderer.camera.zoomFactor(ratio);
      }
      renderer.camera.panDelta(midX - lastPinchMidX, midY - lastPinchMidY);
      lastPinchDist = dist;
      lastPinchMidX = midX;
      lastPinchMidY = midY;
      return;
    }

    if (dragMode === 'none') return;
    const dx = ev.clientX - lastX;
    const dy = ev.clientY - lastY;
    lastX = ev.clientX;
    lastY = ev.clientY;
    if (dragMode === 'orbit') {
      renderer.camera.orbitDelta(-dx * 0.0062, dy * 0.0052);
    } else {
      renderer.camera.panDelta(dx, dy);
    }
  });
  const releasePointer = (ev: PointerEvent) => {
    activePointers.delete(ev.pointerId);
    if (activePointers.size === 1) {
      const [rem] = Array.from(activePointers.values());
      lastX = rem.x;
      lastY = rem.y;
      dragMode = 'orbit';
    } else if (activePointers.size === 0) {
      dragMode = 'none';
    }
  };
  canvas.addEventListener('pointerup', releasePointer);
  canvas.addEventListener('pointercancel', releasePointer);
  canvas.addEventListener(
    'wheel',
    (ev) => {
      ev.preventDefault();
      if (compareActive) closeCompare();
      if (renderer.isSceneMode && renderer.sceneRenderer && renderer.sceneRenderer.tourActive) {
        renderer.sceneRenderer.tourActive = false;
        renderer.camera.clearDirectLookAt();
        syncCanyonBookmarkButtons();
      }
      const factor = Math.exp(ev.deltaY * 0.0012);
      renderer.camera.zoomFactor(factor);
    },
    { passive: false }
  );

  // Keyboard controls: Fast WASD/QE free-fly + Shift turbo + X-Ray lenses 1-6 + F Freeze Cut!
  const updateFreeFlyInput = (code: string, down: boolean): boolean => {
    switch (code) {
      case 'KeyW':
      case 'ArrowUp':
        renderer.setFreeFlyInputs({ fwd: down });
        return true;
      case 'KeyS':
      case 'ArrowDown':
        renderer.setFreeFlyInputs({ back: down });
        return true;
      case 'KeyA':
      case 'ArrowLeft':
        renderer.setFreeFlyInputs({ left: down });
        return true;
      case 'KeyD':
      case 'ArrowRight':
        renderer.setFreeFlyInputs({ right: down });
        return true;
      case 'KeyE':
        renderer.setFreeFlyInputs({ up: down });
        return true;
      case 'KeyQ':
        renderer.setFreeFlyInputs({ down: down });
        return true;
      case 'ShiftLeft':
      case 'ShiftRight':
        renderer.setFreeFlyInputs({ fast: down });
        return true;
      default:
        return false;
    }
  };

  window.addEventListener('keydown', (ev) => {
    if (ev.target instanceof HTMLInputElement || ev.target instanceof HTMLSelectElement) return;

    if (renderer.isSceneMode && updateFreeFlyInput(ev.code, true)) {
      ev.preventDefault();
      if (renderer.sceneRenderer?.tourActive) {
        renderer.sceneRenderer.tourActive = false;
        renderer.camera.clearDirectLookAt();
        syncCanyonBookmarkButtons();
      }
      return;
    }

    if (ev.key >= '1' && ev.key <= '6') {
      setVisMode((Number(ev.key) - 1) as VisMode);
    } else if (ev.key === 'f' || ev.key === 'F') {
      toggleFreezeAndFlyUp();
    } else if ((ev.key === 'h' || ev.key === 'H') && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
      setCleanHud(!cleanHud);
    } else if (ev.key === ' ') {
      ev.preventDefault();
      autoOrbit = !autoOrbit;
      btnOrbit.classList.toggle('active', autoOrbit);
    } else if (ev.key === 'r' || ev.key === 'R') {
      if (renderer.isSceneMode && renderer.sceneRenderer) {
        const firstBm = renderer.sceneRenderer.scene.bookmarks[0]?.id;
        if (firstBm) {
          renderer.sceneRenderer.applyBookmark(firstBm, renderer.camera, false);
          syncCanyonBookmarkButtons();
        }
      } else {
        const pose = ASSET_PRESETS[currentAssetEntry.id]?.[0]?.pose ?? currentAssetEntry.defaultCamera;
        renderer.camera.animateToPose(pose);
      }
    }
  });

  window.addEventListener('keyup', (ev) => {
    if (renderer.isSceneMode) {
      updateFreeFlyInput(ev.code, false);
    }
  });

  window.addEventListener('blur', () => {
    renderer.setFreeFlyInputs({
      fwd: false,
      back: false,
      left: false,
      right: false,
      up: false,
      down: false,
      fast: false,
    });
  });

  // Live HUD update loop (throttled DOM updates to ~15 Hz so DOM never impacts frame time!)
  const elTris = document.getElementById('m-tris') as HTMLDivElement;
  const elTrisSub = document.getElementById('m-tris-sub') as HTMLDivElement;
  const barTris = document.getElementById('bar-tris') as HTMLDivElement;
  const elVram = document.getElementById('m-vram') as HTMLDivElement;
  const elVramSub = document.getElementById('m-vram-sub') as HTMLDivElement;
  const barVram = document.getElementById('bar-vram') as HTMLDivElement;
  const elGpu = document.getElementById('m-gpu') as HTMLDivElement;
  const elGpuSub = document.getElementById('m-gpu-sub') as HTMLDivElement;
  const elStream = document.getElementById('m-stream') as HTMLDivElement;
  const elStreamSub = document.getElementById('m-stream-sub') as HTMLDivElement;

  let lastHudUpdate = 0;
  let lastRafTime = performance.now();

  const tick = (now: number) => {
    const dt = (now - lastRafTime) * 0.001;
    lastRafTime = now;

    if (autoOrbit && !benchMode) {
      renderer.camera.orbitDelta(dt * 0.28, 0);
    }

    if (!benchMode) {
      renderer.renderFrame(false);
    }

    if (now - lastHudUpdate > 75) {
      lastHudUpdate = now;
      const t = renderer.getTelemetry();
      if (t) {
        const triPct = (t.gpuStats.visibleTriangles / Math.max(1, t.sourceTriangles)) * 100;
        const skippedPct = Math.max(0, 100 - triPct);
        elTris.textContent = `${fmtCount(t.gpuStats.visibleTriangles)} / ${fmtCount(t.sourceTriangles)}`;
        elTrisSub.textContent = renderer.isSceneMode
          ? `${skippedPct.toFixed(2)}% culled live · ${fmtCount(t.gpuStats.visibleClusters)} meshlets`
          : `${triPct.toFixed(1)}% · ${fmtCount(t.gpuStats.visibleClusters)} cl · ${fmtCount(t.gpuStats.occludedCulled)} Hi-Z`;
        barTris.style.width = `${Math.min(100, triPct * (renderer.isSceneMode ? 40 : 3))}%`;

        const poolPct = (t.pool.residentPages / Math.max(1, t.pool.maxSlots)) * 100;
        const fullUncompMB = (t.sourceTriangles * 36) / (1024 * 1024);
        elVram.textContent = `${fmtBytes(t.pool.residentGeometryBytes)} / ${fmtBytes(t.pool.poolAllocatedBytes)}`;
        elVramSub.textContent = renderer.isSceneMode
          ? `vs ~${(fullUncompMB / 1024).toFixed(1)} GB uncompressed · ${t.pool.totalEvictions} evicted`
          : `${t.pool.residentPages}/${t.pool.totalPages} pages · ${t.pool.totalEvictions} evicted`;
        barVram.style.width = `${Math.min(100, poolPct)}%`;

        const gpuStr = t.gpuTiming.supported
          ? `${t.gpuTiming.totalGpuMs.toFixed(2)} ms GPU`
          : `${t.frameTimeMs.toFixed(1)} ms`;
        elGpu.textContent = `${gpuStr} · ${Math.round(t.fps)} FPS`;
        elGpuSub.textContent = t.gpuTiming.supported
          ? renderer.isSceneMode
            ? `cull ${t.gpuTiming.cullMs.toFixed(2)}ms · GTAO ${t.gpuTiming.hizMs.toFixed(2)}ms · draw ${t.gpuTiming.renderMs.toFixed(2)}ms`
            : `cull ${t.gpuTiming.cullMs.toFixed(2)}ms · draw ${t.gpuTiming.renderMs.toFixed(2)}ms · CPU ${t.cpuEncodeMs.toFixed(2)}ms`
          : `CPU encode ${t.cpuEncodeMs.toFixed(2)}ms · ${t.validationErrorCount} errs`;

        const status = t.streaming.isConverged
          ? 'Converged'
          : `${t.streaming.inFlightPages} in-flight`;
        const wireRatio =
          t.streaming.totalWireBytes > 0
            ? Math.max(1.0, t.streaming.totalNetworkBytes / t.streaming.totalWireBytes)
            : 1.0;
        elStream.textContent = `${fmtBytes(t.streaming.totalWireBytes)} · ${status}`;
        elStreamSub.textContent = renderer.isSceneMode
          ? `of ${fmtBytes(currentAssetEntry.fileSizeBytes)} static · ${wireRatio.toFixed(1)}× wire · ${t.streaming.droppedPages} drop · ${t.validationErrorCount} errs`
          : `of ${fmtBytes(currentAssetEntry.fileSizeBytes)} static · CPU→GPU ${fmtBytes(t.steadyStateBytesPerFrame)}/f · ${t.validationErrorCount} errs`;
        mCompactStats.textContent = `${fmtCount(t.gpuStats.visibleTriangles)}/${fmtCount(t.sourceTriangles)} · ${Math.round(t.fps)} FPS`;
        hudCompactStats.textContent = mCompactStats.textContent;
      }
    }

    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);

  // Expose deterministic automation API for Playwright benchmark & visual QA harness
  (window as unknown as Record<string, unknown>).__vgmBench = {
    renderer,
    catalog,
    presets: ASSET_PRESETS,
    async loadAsset(assetId: string, pose?: CameraPose) {
      await selectAsset(assetId, pose);
      if (pose) renderer.camera.setPoseImmediate(pose);
    },
    setCamera(pose: CameraPose) {
      renderer.camera.setPoseImmediate(pose);
      renderer.invalidateHiZ();
    },
    setCanyonBookmark(bookmarkId: string) {
      if (renderer.sceneRenderer) {
        if (renderer.settings.freezeLodCamera) toggleFreezeAndFlyUp(false);
        renderer.sceneRenderer.applyBookmark(bookmarkId, renderer.camera, true);
        syncCanyonBookmarkButtons();
      }
    },
    setSceneBookmark(bookmarkId: string) {
      if (renderer.sceneRenderer) {
        if (renderer.settings.freezeLodCamera) toggleFreezeAndFlyUp(false);
        renderer.sceneRenderer.applyBookmark(bookmarkId, renderer.camera, true);
        syncCanyonBookmarkButtons();
      }
    },
    setCanyonLookAt(eye: [number, number, number], target: [number, number, number], fovYDeg = 48) {
      if (renderer.sceneRenderer) {
        renderer.sceneRenderer.setDirectCamera(renderer.camera, eye, target, fovYDeg);
        syncCanyonBookmarkButtons();
      }
    },
    setSceneLookAt(eye: [number, number, number], target: [number, number, number], fovYDeg = 48) {
      if (renderer.sceneRenderer) {
        renderer.sceneRenderer.setDirectCamera(renderer.camera, eye, target, fovYDeg);
        syncCanyonBookmarkButtons();
      }
    },
    triggerFreezeAndFlyUp(enable: boolean) {
      toggleFreezeAndFlyUp(enable);
    },
    setVisMode(mode: VisMode) {
      setVisMode(mode);
    },
    setSettings(partial: Partial<typeof renderer.settings>) {
      if (partial.memoryBudgetMB !== undefined && partial.memoryBudgetMB !== renderer.settings.memoryBudgetMB) {
        renderer.rebuildPool(partial.memoryBudgetMB);
      }
      Object.assign(renderer.settings, partial);
    },
    resetPoolToRoot() {
      renderer.streaming?.resetCountersAndAbort();
      renderer.pool?.resetToRootOnly();
      renderer.feedback?.clearLatest();
      renderer.invalidateHiZ();
    },
    stepFrame() {
      renderer.renderFrame(true);
    },
    async streamUntilConverged(maxFrames = 260, maxWaitMs = 15000) {
      const start = performance.now();
      const startFrameIdx = renderer.getTelemetry()?.frameIndex ?? 0;
      let frames = 0;
      let steadyZeroReqStreak = 0;
      while (frames < maxFrames && performance.now() - start < maxWaitMs) {
        renderer.renderFrame(true);
        frames++;
        await new Promise((r) => setTimeout(r, 8));
        if (renderer.isSceneMode && renderer.sceneRenderer) {
          if (frames > 14 && renderer.sceneRenderer.isAllConverged()) {
            steadyZeroReqStreak++;
            if (steadyZeroReqStreak >= 4) break;
          } else {
            steadyZeroReqStreak = 0;
          }
          continue;
        }
        const fb = renderer.feedback?.getLatest();
        const t = renderer.getTelemetry();
        const idealConverged =
          fb &&
          fb.frameIndex > startFrameIdx + 2 &&
          t &&
          t.streaming.isConverged &&
          fb.stats.fallbackClusters === 0 &&
          fb.stats.requestedPages === 0;
        const budgetConverged =
          fb &&
          fb.frameIndex > startFrameIdx + 6 &&
          t &&
          t.streaming.isConverged &&
          t.pool.residentPages >= t.pool.maxSlots - 2;
        if (idealConverged || budgetConverged) {
          steadyZeroReqStreak++;
          if (steadyZeroReqStreak >= 4) break;
        } else {
          steadyZeroReqStreak = 0;
        }
      }
      return {
        elapsedMs: performance.now() - start,
        frames,
        converged: steadyZeroReqStreak >= 4,
        telemetry: renderer.getTelemetry(),
      };
    },
    async measureSteadyState(numFrames = 45) {
      const frameTimes: number[] = [];
      const cpuTimes: number[] = [];
      const uploadBytes: number[] = [];
      for (let i = 0; i < numFrames; i++) {
        const t0 = performance.now();
        renderer.renderFrame(true);
        const tCpu = performance.now() - t0;
        cpuTimes.push(tCpu);
        const tel = renderer.getTelemetry();
        if (tel) uploadBytes.push(tel.cpuToGpuBytesThisFrame);
        await renderer.device.queue.onSubmittedWorkDone();
        frameTimes.push(performance.now() - t0);
      }
      return {
        frameTimes,
        cpuTimes,
        uploadBytes,
        telemetry: renderer.getTelemetry(),
      };
    },
    async captureFrame(width: number, height: number, referenceMode: boolean) {
      const res = await renderer.captureOffscreenFrame(width, height, referenceMode);
      let bin = '';
      const chunk = 0x8000;
      for (let i = 0; i < res.rgba.length; i += chunk) {
        bin += String.fromCharCode(...res.rgba.subarray(i, i + chunk));
      }
      return {
        width,
        height,
        rgbaBase64: btoa(bin),
        gpuStats: res.gpuStats,
        cullMs: res.cullMs,
        hizMs: res.hizMs,
        renderMs: res.renderMs,
      };
    },
    releaseReference() {
      renderer.releaseGroundTruthReference();
    },
    getTelemetry() {
      return renderer.getTelemetry();
    },
    getValidationErrors() {
      return [...renderer.validationErrors];
    },
  };
}
