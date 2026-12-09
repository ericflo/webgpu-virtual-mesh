import { buildAmberwoodScene } from '../world/amberwood-scene.ts';
import { buildArchipelagoScene } from '../world/archipelago-scene.ts';
import { buildSanctumOfTheSunCanyonScene } from '../world/canyon-scene.ts';
import { buildEmeraldCloisterScene } from '../world/cloister-scene.ts';
import { buildRimefrostFjordScene } from '../world/fjord-scene.ts';

export const SHOWCASE_WORLDS = new Map([
  ['sanctum_canyon', buildSanctumOfTheSunCanyonScene],
  ['rimefrost_fjord', buildRimefrostFjordScene],
  ['emerald_cloister', buildEmeraldCloisterScene],
  ['spire_archipelago', buildArchipelagoScene],
  ['amberwood_forest', buildAmberwoodScene],
]);
