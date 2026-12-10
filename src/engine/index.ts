export { prepareSceneSource, type PreparedSceneSource } from './scene-source.ts';
export { requestVirtualMeshDevice, type VirtualMeshDevice } from './device.ts';
// Public reusable WebGPU Virtualized Geometry Library API
// Zero demo/scene coupling — any WebGPU game or engine can import directly from this entry point.

export {
  VirtualMeshRenderer,
  type EngineSettings,
  type GpuTimingStats,
  type TelemetrySnapshot,
  type VisMode,
} from './renderer.ts';
export {
  VirtualMeshSceneRenderer,
  type FreeFlyInputs,
} from './scene-renderer.ts';
export {
  buildInstanceMat4,
  buildNormalMat4,
  evaluateKeyframedTour,
  type SceneCameraBookmark,
  type SceneHdrOverlayContext,
  type SceneMainPassOverlayContext,
  type SceneOverlayHooks,
  type SceneShadowBounds,
  type SceneShadowOverlayContext,
  type SceneTourKeyframe,
  type SceneVolumetricConfig,
  type VirtualMeshAssetSpec,
  type VirtualMeshInstanceSpec,
  type VirtualMeshSceneDefinition,
  type VirtualMeshShaderHooks,
} from './scene-types.ts';
export { SharedGpuPageArena, SharedGpuPagePoolSlice } from './shared-pool.ts';
export { GpuPagePool, type IPagePool, type PoolUploadStats } from './gpu-pool.ts';
export {
  StreamingManager,
  type NetworkSimulationConfig,
  type StreamingLookaheadOptions,
  type StreamingStats,
} from './streaming-manager.ts';
export { MultiAssetStreamCoordinator } from './multi-stream.ts';
export {
  CoalescedFeedbackRing,
  GpuFeedbackRing,
  type CoalescedGroupSource,
  type FeedbackSnapshot,
  type GpuFrameStats,
} from './feedback.ts';
export { HdrPostProcessor, selectHdrRenderFormat } from './postprocess.ts';
export {
  OrbitCamera,
  extractFrustumPlanesWebGPU,
  mat4Invert,
  type CameraPose,
  type Mat4,
  type Vec3,
} from './math.ts';
export { parseVgmMetaPrefix, type VgmCatalogEntry, type VgmMetadata } from './vgm-format.ts';
export {
  decodeVmz8SinglePage,
  VMZ8_MAGIC,
  type DecodedVgmPage,
} from './meshlet-decoder.ts';
export { getSharedDecodePool } from './decode-pool.ts';
export { computeSunShadowViewProj, SHADOW_MAP_SIZE } from './world-lighting.ts';
export {
  getStaticBasePath,
  setStaticBasePath,
} from './static-range-source.ts';
export type { VgsAssetIndex } from './vgs-codec.ts';
