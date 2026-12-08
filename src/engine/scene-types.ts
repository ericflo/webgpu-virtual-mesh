import type { Mat4, OrbitCamera, Vec3 } from './math.ts';

/**
 * Context passed to optional host-application shadow-caster callbacks during the directional shadow pass.
 */
export interface SceneShadowOverlayContext {
  device: GPUDevice;
  pass: GPURenderPassEncoder;
  shadowViewProj: Mat4;
  sunDir: Vec3;
  timeSec: number;
}

/**
 * Context passed to optional host-application opaque rigid overlay callbacks INSIDE the main HDR
 * render pass (after VisBuffer resolve, BEFORE floor and sky so rigid depth gives hardware Early-Z
 * rejection for floor/sky AND avoids an extra fullscreen rgba16float + depth32float render pass!).
 */
export interface SceneMainPassOverlayContext {
  device: GPUDevice;
  pass: GPURenderPassEncoder;
  shadowMapView: GPUTextureView;
  shadowCmpSampler: GPUSampler;
  /** Optional L2-hot 256x256 periodic C2 gradient-noise LUT (.r=val, .gb=grad, .a=2x octave, period=32). */
  noiseLutView?: GPUTextureView;
  camera: OrbitCamera;
  shadowViewProj: Mat4;
  sunDir: Vec3;
  width: number;
  height: number;
  timeSec: number;
}

/**
 * Context passed to optional host-application HDR overlay callbacks after scene VisBuffer/floor/sky
 * and BEFORE volumetric scattering, HDR bloom extraction, and ACES filmic tone mapping.
 */
export interface SceneHdrOverlayContext {
  device: GPUDevice;
  encoder: GPUCommandEncoder;
  hdrView: GPUTextureView;
  depthView: GPUTextureView;
  shadowMapView: GPUTextureView;
  shadowCmpSampler: GPUSampler;
  /** Optional L2-hot 256x256 periodic C2 gradient-noise LUT (.r=val, .gb=grad, .a=2x octave, period=32). */
  noiseLutView?: GPUTextureView;
  camera: OrbitCamera;
  shadowViewProj: Mat4;
  sunDir: Vec3;
  width: number;
  height: number;
  timeSec: number;
}

/**
 * Optional host-application render hooks for drawing rigid dynamic meshes (shadow-casting & depth-tested)
 * and additive HDR glow overlays seamlessly integrated with the virtualized geometry pipeline.
 */
export interface SceneOverlayHooks {
  renderShadowPass?: (ctx: SceneShadowOverlayContext) => void;
  renderMainPassOpaque?: (ctx: SceneMainPassOverlayContext) => void;
  renderHdrPass?: (ctx: SceneHdrOverlayContext) => void;
}

/**
 * Specification for a single virtualized mesh asset within a multi-asset scene.
 */
export interface VirtualMeshAssetSpec {
  id: string;
  diffUrl: string;
  norUrl: string;
  armUrl: string;
  hasUvs: boolean;
  poolBudgetMB: number;
  albedoTint: [number, number, number];
  roughnessScale: number;
  triScale: number;
  materialClass: number;
}

/**
 * Full 3D TRS instance placement for a virtualized mesh asset.
 */
export interface VirtualMeshInstanceSpec {
  assetId: string;
  pos: [number, number, number];
  rot: [number, number, number]; // Euler XYZ radians
  scale: [number, number, number];
}

export interface SceneCameraBookmark {
  id: string;
  label: string;
  eye: Vec3;
  target: Vec3;
  fovYDeg: number;
}

export interface SceneTourKeyframe {
  t: number;
  eye: Vec3;
  target: Vec3;
  fov: number;
}

export interface SceneShadowBounds {
  focus: Vec3;
  halfExtent: number;
  depthRange: number;
}

export interface SceneVolumetricConfig {
  beamColor: [number, number, number];
  strength: number;
  maxRayDist: number;
  /** Optional dynamic intensity attenuation multiplier based on camera pose (defaults to 1.0). */
  computeAttenuation?: (eye: Vec3, target: Vec3) => number;
}

/**
 * Compile-time WGSL shader hooks for customizing surface shading, sky dome, ground plane,
 * and volumetric fog density without modifying the generic virtualized geometry engine.
 * Composed once at pipeline creation for zero runtime branching overhead.
 */
export interface VirtualMeshShaderHooks {
  /**
   * Optional WGSL module defining:
   *  - evalSceneSky(dir: vec3<f32>, sunDir: vec3<f32>, timeSec: f32) -> vec3<f32>
   *  - evalSceneHorizonHaze(dir: vec3<f32>, sunDir: vec3<f32>) -> vec3<f32>
   *  - modifySceneUvSurface(surf: SceneSurface, worldPos: vec3<f32>) -> SceneSurface
   *  - buildSceneTriplanarSurface(baseN: vec3<f32>, triDiffLinear: vec3<f32>, triPerturb: vec3<f32>, cavity: f32, cavPow: f32, matTint: vec3<f32>, roughScale: f32) -> SceneSurface
   *  - shadeSceneSurfaceCore(worldPos: vec3<f32>, N: vec3<f32>, albedo: vec3<f32>, roughnessIn: f32, aoCombined: f32, sunVis: f32, normalVariance: f32) -> vec3<f32>
   *  - shadeSceneFloor(worldPos: vec3<f32>, clipXY: vec2<f32>, diffSrgb: vec3<f32>, norRaw: vec3<f32>, gtao: f32, sunDir: vec3<f32>, timeSec: f32) -> vec3<f32>
   * When omitted, the engine uses its built-in neutral physical PBR + Rayleigh sky + ground defaults.
   */
  materialAndEnvWgsl?: string;
  /**
   * Optional WGSL snippet defining:
   *  - evalVolumetricZoneDensity(wp: vec3<f32>) -> f32
   * When omitted, the engine uses clean exponential height-based atmospheric density.
   */
  volumetricDensityWgsl?: string;
  /** Skip sampling floor diffuse/normal textures in fs_scene_floor (e.g., for procedural water floors). */
  proceduralFloor?: boolean;
}

/**
 * Generic multi-asset virtualized geometry scene description consumed by VirtualMeshSceneRenderer.
 */
export interface VirtualMeshSceneDefinition {
  id: string;
  title: string;
  badgeTitle: string;
  vis0Label: string;
  subtitle: string;
  floorY: number;
  floorDiffUrl: string;
  floorNorUrl: string;
  sunDir: Vec3;
  volumetric: SceneVolumetricConfig;
  /** Optional scene-specific directional shadow frustum bounds callback (defaults to camera-centered box). */
  computeShadowBounds?: (eye: Vec3, target: Vec3) => SceneShadowBounds;
  /** Optional compile-time WGSL hooks for custom lighting, materials, sky, floor, and volumetrics. */
  shaderHooks?: VirtualMeshShaderHooks;
  /** Optional 4 generic floats forwarded in `clight.sceneParams` for custom shader hooks. */
  sceneParams?: [number, number, number, number];
  /** Optional near clip plane distance in meters (defaults to 0.25). */
  cameraNear?: number;
  /** Optional far clip plane distance in meters (defaults to 950.0). */
  cameraFar?: number;
  /** Optional half-extent in meters for the camera-centered ground/water floor plane (defaults to 420.0). */
  floorExtent?: number;
  /** Optional list of packed static world bundle IDs to load metadata and textures from. */
  metaBundleIds?: string[];
  assets: VirtualMeshAssetSpec[];
  instances: VirtualMeshInstanceSpec[];
  bookmarks: SceneCameraBookmark[];
  tourKeyframes: SceneTourKeyframe[];
}

/**
 * Build a column-major 4x4 TRS matrix (Ry * Rx * Rz * Scale + Translate).
 */
export function buildInstanceMat4(
  pos: [number, number, number],
  rot: [number, number, number],
  scale: [number, number, number]
): Mat4 {
  const [rx, ry, rz] = rot;
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);

  const m00 = (cy * cz + sy * sx * sz) * scale[0];
  const m10 = cx * sz * scale[0];
  const m20 = (-sy * cz + cy * sx * sz) * scale[0];

  const m01 = (-cy * sz + sy * sx * cz) * scale[1];
  const m11 = cx * cz * scale[1];
  const m21 = (sy * sz + cy * sx * cz) * scale[1];

  const m02 = sy * cx * scale[2];
  const m12 = -sx * scale[2];
  const m22 = cy * cx * scale[2];

  const out = new Float32Array(16);
  out[0] = m00; out[1] = m10; out[2] = m20; out[3] = 0;
  out[4] = m01; out[5] = m11; out[6] = m21; out[7] = 0;
  out[8] = m02; out[9] = m12; out[10] = m22; out[11] = 0;
  out[12] = pos[0]; out[13] = pos[1]; out[14] = pos[2]; out[15] = 1;
  return out;
}

/**
 * Build inverse-transpose 3x3 normal matrix packed into upper 3x3 of a 4x4 (handles non-uniform scaling).
 */
export function buildNormalMat4(
  rot: [number, number, number],
  scale: [number, number, number]
): Mat4 {
  return buildInstanceMat4(
    [0, 0, 0],
    rot,
    [
      1 / Math.max(Math.abs(scale[0]), 1e-4),
      1 / Math.max(Math.abs(scale[1]), 1e-4),
      1 / Math.max(Math.abs(scale[2]), 1e-4),
    ]
  );
}

/**
 * Evaluate a closed-loop Catmull-Rom keyframed camera tour spline.
 */
export function evaluateKeyframedTour(
  keyframes: SceneTourKeyframe[],
  timeSec: number
): { eye: Vec3; target: Vec3; fovYDeg: number } {
  const period = keyframes[keyframes.length - 1].t;
  const u = ((timeSec % period) + period) % period;
  let seg = 0;
  for (let i = 0; i < keyframes.length - 1; i++) {
    if (u >= keyframes[i].t && u <= keyframes[i + 1].t) {
      seg = i;
      break;
    }
  }
  const nLast = keyframes.length - 1;
  const k0 = keyframes[seg === 0 ? nLast - 1 : seg - 1];
  const k1 = keyframes[seg];
  const k2 = keyframes[seg + 1];
  const k3 = keyframes[seg + 1 === nLast ? 1 : seg + 2];
  const t = (u - k1.t) / Math.max(k2.t - k1.t, 0.001);
  const t2 = t * t;
  const t3 = t2 * t;
  const cr = (p0: number, p1: number, p2: number, p3: number) =>
    0.5 *
    (2 * p1 +
      (-p0 + p2) * t +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * t3);

  return {
    eye: [
      cr(k0.eye[0], k1.eye[0], k2.eye[0], k3.eye[0]),
      cr(k0.eye[1], k1.eye[1], k2.eye[1], k3.eye[1]),
      cr(k0.eye[2], k1.eye[2], k2.eye[2], k3.eye[2]),
    ],
    target: [
      cr(k0.target[0], k1.target[0], k2.target[0], k3.target[0]),
      cr(k0.target[1], k1.target[1], k2.target[1], k3.target[1]),
      cr(k0.target[2], k1.target[2], k2.target[2], k3.target[2]),
    ],
    fovYDeg: cr(k0.fov, k1.fov, k2.fov, k3.fov),
  };
}
