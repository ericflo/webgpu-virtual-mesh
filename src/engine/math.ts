export type Vec3 = [number, number, number];
export type Mat4 = Float32Array; // 16 floats, column-major

export function vec3Sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function vec3Add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function vec3Scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function vec3Cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function vec3Dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function vec3Normalize(v: Vec3): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len > 1e-12) return [v[0] / len, v[1] / len, v[2] / len];
  return [0, 1, 0];
}

// Right-handed WebGPU perspective matrix (NDC depth z in [0, 1])
export function mat4PerspectiveWebGPU(
  out: Mat4,
  fovYRad: number,
  aspect: number,
  near: number,
  far: number
): Mat4 {
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  const nf = 1.0 / (near - far);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = far * nf;
  out[11] = -1;
  out[14] = far * near * nf;
  return out;
}

export function mat4LookAt(out: Mat4, eye: Vec3, target: Vec3, up: Vec3): Mat4 {
  const zAxis = vec3Normalize(vec3Sub(eye, target));
  const xAxis = vec3Normalize(vec3Cross(up, zAxis));
  const yAxis = vec3Cross(zAxis, xAxis);

  out[0] = xAxis[0];
  out[1] = yAxis[0];
  out[2] = zAxis[0];
  out[3] = 0;

  out[4] = xAxis[1];
  out[5] = yAxis[1];
  out[6] = zAxis[1];
  out[7] = 0;

  out[8] = xAxis[2];
  out[9] = yAxis[2];
  out[10] = zAxis[2];
  out[11] = 0;

  out[12] = -vec3Dot(xAxis, eye);
  out[13] = -vec3Dot(yAxis, eye);
  out[14] = -vec3Dot(zAxis, eye);
  out[15] = 1;
  return out;
}

export function mat4Multiply(out: Mat4, a: Mat4, b: Mat4): Mat4 {
  const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3];
  const a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
  const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11];
  const a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];

  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4 + 0];
    const b1 = b[col * 4 + 1];
    const b2 = b[col * 4 + 2];
    const b3 = b[col * 4 + 3];
    out[col * 4 + 0] = a00 * b0 + a10 * b1 + a20 * b2 + a30 * b3;
    out[col * 4 + 1] = a01 * b0 + a11 * b1 + a21 * b2 + a31 * b3;
    out[col * 4 + 2] = a02 * b0 + a12 * b1 + a22 * b2 + a32 * b3;
    out[col * 4 + 3] = a03 * b0 + a13 * b1 + a23 * b2 + a33 * b3;
  }
  return out;
}

export function mat4Invert(out: Mat4, a: Mat4): Mat4 {
  const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3];
  const a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
  const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11];
  const a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];

  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-12) {
    out.fill(0);
    out[0] = out[5] = out[10] = out[15] = 1;
    return out;
  }
  det = 1.0 / det;

  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return out;
}

// Extract 6 normalized inward-facing frustum planes from column-major WebGPU VP matrix (z in [0, 1])
// outPlanes has length 24 floats (6 x vec4)
export function extractFrustumPlanesWebGPU(outPlanes: Float32Array, m: Mat4): void {
  const setPlane = (idx: number, a: number, b: number, c: number, d: number) => {
    const len = Math.hypot(a, b, c);
    const inv = len > 1e-12 ? 1.0 / len : 1.0;
    outPlanes[idx * 4 + 0] = a * inv;
    outPlanes[idx * 4 + 1] = b * inv;
    outPlanes[idx * 4 + 2] = c * inv;
    outPlanes[idx * 4 + 3] = d * inv;
  };

  // Row i = (m[i], m[i+4], m[i+8], m[i+12])
  // Left:   row3 + row0 >= 0
  setPlane(0, m[3] + m[0], m[7] + m[4], m[11] + m[8], m[15] + m[12]);
  // Right:  row3 - row0 >= 0
  setPlane(1, m[3] - m[0], m[7] - m[4], m[11] - m[8], m[15] - m[12]);
  // Bottom: row3 + row1 >= 0
  setPlane(2, m[3] + m[1], m[7] + m[5], m[11] + m[9], m[15] + m[13]);
  // Top:    row3 - row1 >= 0
  setPlane(3, m[3] - m[1], m[7] - m[5], m[11] - m[9], m[15] - m[13]);
  // Near:   row2 >= 0 (WebGPU NDC z >= 0)
  setPlane(4, m[2], m[6], m[10], m[14]);
  // Far:    row3 - row2 >= 0 (WebGPU NDC z <= w)
  setPlane(5, m[3] - m[2], m[7] - m[6], m[11] - m[10], m[15] - m[14]);
}

export interface CameraPose {
  distance: number;
  azimuth: number;
  elevation: number;
  target: Vec3;
  fovYDeg?: number;
}

const DEFAULT_UP: Vec3 = [0, 1, 0];

export class OrbitCamera {
  distance = 7.4;
  azimuth = 0.72;
  elevation = 0.36;
  target: Vec3 = [0, 0.45, 0];
  fovYDeg = 48;
  near = 0.05;
  far = 160.0;
  minDistance = 0.55;
  maxDistance = 35.0;

  // Optional direct LookAt override (used by racing Chase / Hood / Helicopter cameras)
  private directActive = false;
  private directEye: Vec3 = [0, 10, 10];
  private directTarget: Vec3 = [0, 0, 0];
  private directUp: Vec3 = [0, 1, 0];

  // Smooth inertia targets
  private targetDistance = 7.4;
  private targetAzimuth = 0.72;
  private targetElevation = 0.36;
  private targetCenter: Vec3 = [0, 0.45, 0];

  readonly viewMatrix = new Float32Array(16);
  readonly projMatrix = new Float32Array(16);
  readonly viewProjMatrix = new Float32Array(16);
  readonly invViewProjMatrix = new Float32Array(16);
  readonly frustumPlanes = new Float32Array(24);
  readonly eyePos: Vec3 = [0, 0, 8];

  setDirectLookAt(eye: Vec3, target: Vec3, up: Vec3 = DEFAULT_UP, fovYDeg?: number): void {
    this.directActive = true;
    this.directEye[0] = eye[0]; this.directEye[1] = eye[1]; this.directEye[2] = eye[2];
    this.directTarget[0] = target[0]; this.directTarget[1] = target[1]; this.directTarget[2] = target[2];
    this.directUp[0] = up[0]; this.directUp[1] = up[1]; this.directUp[2] = up[2];
    if (fovYDeg !== undefined) this.fovYDeg = fovYDeg;
  }

  clearDirectLookAt(): void {
    if (!this.directActive) return;
    this.directActive = false;
    // Sync orbit coordinates smoothly from the last direct LookAt pose!
    const dx = this.directEye[0] - this.directTarget[0];
    const dy = this.directEye[1] - this.directTarget[1];
    const dz = this.directEye[2] - this.directTarget[2];
    const dist = Math.max(this.minDistance, Math.hypot(dx, dy, dz));
    const el = Math.asin(Math.max(-0.99, Math.min(0.99, dy / dist)));
    const az = Math.atan2(dx, dz);
    this.setPoseImmediate({
      distance: dist,
      azimuth: az,
      elevation: el,
      target: [this.directTarget[0], this.directTarget[1], this.directTarget[2]],
      fovYDeg: this.fovYDeg,
    });
  }

  isDirectLookAt(): boolean {
    return this.directActive;
  }

  setPoseImmediate(pose: CameraPose): void {
    this.directActive = false;
    this.distance = this.targetDistance = pose.distance;
    this.azimuth = this.targetAzimuth = pose.azimuth;
    this.elevation = this.targetElevation = Math.max(-1.48, Math.min(1.48, pose.elevation));
    this.target = [pose.target[0], pose.target[1], pose.target[2]];
    this.targetCenter = [pose.target[0], pose.target[1], pose.target[2]];
    if (pose.fovYDeg !== undefined) this.fovYDeg = pose.fovYDeg;
  }

  animateToPose(pose: CameraPose): void {
    this.directActive = false;
    this.targetDistance = pose.distance;
    this.targetAzimuth = pose.azimuth;
    this.targetElevation = Math.max(-1.48, Math.min(1.48, pose.elevation));
    this.targetCenter = [pose.target[0], pose.target[1], pose.target[2]];
    if (pose.fovYDeg !== undefined) this.fovYDeg = pose.fovYDeg;
  }

  orbitDelta(dAzimuth: number, dElevation: number): void {
    this.directActive = false;
    this.targetAzimuth += dAzimuth;
    this.targetElevation = Math.max(-1.48, Math.min(1.48, this.targetElevation + dElevation));
  }

  zoomFactor(factor: number): void {
    this.directActive = false;
    this.targetDistance = Math.max(this.minDistance, Math.min(this.maxDistance, this.targetDistance * factor));
  }

  panDelta(dx: number, dy: number): void {
    this.directActive = false;
    const scale = this.distance * 0.0014;
    const right: Vec3 = [Math.cos(this.azimuth), 0, -Math.sin(this.azimuth)];
    const cosEl = Math.cos(this.elevation);
    const sinEl = Math.sin(this.elevation);
    const camUp: Vec3 = [
      -Math.sin(this.azimuth) * sinEl,
      cosEl,
      -Math.cos(this.azimuth) * sinEl,
    ];
    this.targetCenter[0] += (-right[0] * dx + camUp[0] * dy) * scale;
    this.targetCenter[1] += (-right[1] * dx + camUp[1] * dy) * scale;
    this.targetCenter[2] += (-right[2] * dx + camUp[2] * dy) * scale;
  }

  /**
   * Direct world-space translation for responsive WASD free-fly (updates targetCenter directly
   * without reading back lagging damped target, preserving buttery inertia at full speed!).
   */
  translateTarget(dx: number, dy: number, dz: number): void {
    this.directActive = false;
    this.targetCenter[0] += dx;
    this.targetCenter[1] += dy;
    this.targetCenter[2] += dz;
  }

  update(dtSec: number, aspect: number, snap = false): boolean {
    const prevEx = this.eyePos[0], prevEy = this.eyePos[1], prevEz = this.eyePos[2];
    const prevTx = this.target[0], prevTy = this.target[1], prevTz = this.target[2];

    let upVec: Vec3 = DEFAULT_UP;

    if (this.directActive) {
      this.eyePos[0] = this.directEye[0];
      this.eyePos[1] = this.directEye[1];
      this.eyePos[2] = this.directEye[2];
      this.target[0] = this.directTarget[0];
      this.target[1] = this.directTarget[1];
      this.target[2] = this.directTarget[2];
      upVec = this.directUp;
    } else {
      const alpha = snap ? 1.0 : 1.0 - Math.exp(-Math.min(dtSec, 0.1) * 14.0);
      this.distance += (this.targetDistance - this.distance) * alpha;
      this.azimuth += (this.targetAzimuth - this.azimuth) * alpha;
      this.elevation += (this.targetElevation - this.elevation) * alpha;
      this.target[0] += (this.targetCenter[0] - this.target[0]) * alpha;
      this.target[1] += (this.targetCenter[1] - this.target[1]) * alpha;
      this.target[2] += (this.targetCenter[2] - this.target[2]) * alpha;

      const cosEl = Math.cos(this.elevation);
      this.eyePos[0] = this.target[0] + this.distance * cosEl * Math.sin(this.azimuth);
      this.eyePos[1] = this.target[1] + this.distance * Math.sin(this.elevation);
      this.eyePos[2] = this.target[2] + this.distance * cosEl * Math.cos(this.azimuth);
    }

    const fovRad = (this.fovYDeg * Math.PI) / 180.0;
    mat4LookAt(this.viewMatrix, this.eyePos, this.target, upVec);
    mat4PerspectiveWebGPU(this.projMatrix, fovRad, Math.max(aspect, 0.1), this.near, this.far);
    mat4Multiply(this.viewProjMatrix, this.projMatrix, this.viewMatrix);
    mat4Invert(this.invViewProjMatrix, this.viewProjMatrix);
    extractFrustumPlanesWebGPU(this.frustumPlanes, this.viewProjMatrix);

    const moved =
      Math.abs(this.eyePos[0] - prevEx) > 1e-4 ||
      Math.abs(this.eyePos[1] - prevEy) > 1e-4 ||
      Math.abs(this.eyePos[2] - prevEz) > 1e-4 ||
      Math.abs(this.target[0] - prevTx) > 1e-4 ||
      Math.abs(this.target[1] - prevTy) > 1e-4 ||
      Math.abs(this.target[2] - prevTz) > 1e-4;
    return moved;
  }

  getProjScale(viewportHeight: number): number {
    const fovRad = (this.fovYDeg * Math.PI) / 180.0;
    return viewportHeight / (2.0 * Math.tan(fovRad * 0.5));
  }

  getPose(): CameraPose {
    return {
      distance: this.distance,
      azimuth: this.azimuth,
      elevation: this.elevation,
      target: [this.target[0], this.target[1], this.target[2]],
      fovYDeg: this.fovYDeg,
    };
  }
}
