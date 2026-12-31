import * as THREE from "three";
import {
  SITE_PLAN,
  TOUR_DURATION_SEC,
  type CameraDirectorHandle,
  type CameraSample,
} from "../contracts/tourContract.ts";

/* --------------------------------------------------------------------------
 * Continuous single-take choreography
 * --------------------------------------------------------------------------
 * Every animated camera channel is a clamped cubic spline in REAL seconds.
 * The spline system is solved once, so playback never blends one easing curve
 * into the next at a waypoint: C1 velocity and C2 acceleration are continuous,
 * while the start and finish have zero endpoint velocity by construction.
 * ------------------------------------------------------------------------ */

const UP = new THREE.Vector3(0, 1, 0);
const DURATION = TOUR_DURATION_SEC;
const STUDY_ORIGIN = SITE_PLAN.atticStudyOrigin;
const STUDY_YAW = SITE_PLAN.atticStudyYaw;

const clamp = (value: number, min: number, max: number): number =>
  Math.max(min, Math.min(max, value));

const clamp01 = (value: number): number => clamp(value, 0, 1);

function smoothstep(edge0: number, edge1: number, value: number): number {
  const t = clamp01((value - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

const vec = (x: number, y: number, z: number): THREE.Vector3 => new THREE.Vector3(x, y, z);

/** Transform attic-local metres into the shared neighborhood plan. */
function studyWorld(local: THREE.Vector3): THREE.Vector3 {
  return local.applyAxisAngle(UP, STUDY_YAW).add(STUDY_ORIGIN);
}

class ScalarSpline {
  private readonly times: readonly number[];
  private readonly values: readonly number[];
  private readonly moments: Float64Array;

  constructor(times: readonly number[], values: readonly number[]) {
    if (times.length !== values.length || times.length < 2) {
      throw new Error("A camera spline needs at least two matching keys.");
    }
    for (let i = 1; i < times.length; i++) {
      if (!(times[i] > times[i - 1])) {
        throw new Error("Camera spline times must be strictly increasing.");
      }
    }

    this.times = times;
    this.values = values;
    this.moments = solveClampedCubicSpline(times, values);
  }

  evaluate(timeSec: number): number {
    const last = this.times.length - 1;
    if (timeSec <= this.times[0]) return this.values[0];
    if (timeSec >= this.times[last]) return this.values[last];

    let lo = 0;
    let hi = last;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (this.times[mid] <= timeSec) lo = mid;
      else hi = mid;
    }

    const i = lo;
    const span = this.times[i + 1] - this.times[i];
    const s = (timeSec - this.times[i]) / span;
    const a = 1 - s;
    const h2 = span * span;
    return (
      a * this.values[i] +
      s * this.values[i + 1] +
      (h2 / 6) *
        ((a * a * a - a) * this.moments[i] +
          (s * s * s - s) * this.moments[i + 1])
    );
  }
}

/**
 * Solve S''(t_i) with two tridiagonal passes. The first and last rows impose
 * zero first derivative, giving the long take a quiet entrance and settle.
 */
function solveClampedCubicSpline(
  times: readonly number[],
  values: readonly number[]
): Float64Array {
  const n = times.length - 1;
  const lower = new Float64Array(n + 1);
  const diagonal = new Float64Array(n + 1);
  const upper = new Float64Array(n + 1);
  const rhs = new Float64Array(n + 1);
  const moments = new Float64Array(n + 1);

  const firstSpan = times[1] - times[0];
  diagonal[0] = 2 * firstSpan;
  upper[0] = firstSpan;
  rhs[0] = 6 * ((values[1] - values[0]) / firstSpan);

  for (let i = 1; i < n; i++) {
    const left = times[i] - times[i - 1];
    const right = times[i + 1] - times[i];
    lower[i] = left;
    diagonal[i] = 2 * (left + right);
    upper[i] = right;
    rhs[i] =
      6 *
      ((values[i + 1] - values[i]) / right -
        (values[i] - values[i - 1]) / left);
  }

  const lastSpan = times[n] - times[n - 1];
  lower[n] = lastSpan;
  diagonal[n] = 2 * lastSpan;
  rhs[n] = 6 * ((values[n] - values[n - 1]) / lastSpan);

  // Thomas elimination, followed by back substitution.
  for (let i = 1; i <= n; i++) {
    const factor = lower[i] / diagonal[i - 1];
    diagonal[i] -= factor * upper[i - 1];
    rhs[i] -= factor * rhs[i - 1];
  }
  moments[n] = rhs[n] / diagonal[n];
  for (let i = n - 1; i >= 0; i--) {
    moments[i] = (rhs[i] - upper[i] * moments[i + 1]) / diagonal[i];
  }
  return moments;
}

class VectorSpline {
  private readonly x: ScalarSpline;
  private readonly y: ScalarSpline;
  private readonly z: ScalarSpline;

  constructor(times: readonly number[], values: readonly THREE.Vector3[]) {
    this.x = new ScalarSpline(
      times,
      values.map((value) => value.x)
    );
    this.y = new ScalarSpline(
      times,
      values.map((value) => value.y)
    );
    this.z = new ScalarSpline(
      times,
      values.map((value) => value.z)
    );
  }

  evaluate(timeSec: number, out: THREE.Vector3): THREE.Vector3 {
    return out.set(this.x.evaluate(timeSec), this.y.evaluate(timeSec), this.z.evaluate(timeSec));
  }
}

interface CameraKey {
  time: number;
  position: THREE.Vector3;
  lookAt: THREE.Vector3;
  fov: number;
  near: number;
  roll: number;
}

interface GuideKey {
  time: number;
  position: THREE.Vector3;
}

interface SnowCorridor {
  points: THREE.Points;
  material: THREE.ShaderMaterial;
}

interface OrbRig {
  root: THREE.Group;
  halo: THREE.Sprite;
  star: THREE.Sprite;
  core: THREE.Mesh;
  haloMaterial: THREE.SpriteMaterial;
  starMaterial: THREE.SpriteMaterial;
  coreMaterial: THREE.MeshBasicMaterial;
  ribbon: THREE.Mesh;
  ribbonMaterial: THREE.ShaderMaterial;
  ribbonPositions: Float32Array;
  ribbonVertexCount: number;
}

function addStudyKey(
  keys: CameraKey[],
  time: number,
  localPosition: [number, number, number],
  localLook: [number, number, number],
  fov: number,
  near: number,
  roll = 0
): void {
  keys.push({
    time,
    position: studyWorld(vec(...localPosition)),
    lookAt: studyWorld(vec(...localLook)),
    fov,
    near,
    roll,
  });
}

function addKey(
  keys: CameraKey[],
  time: number,
  position: THREE.Vector3,
  lookAt: THREE.Vector3,
  fov: number,
  near = 0.12,
  roll = 0
): void {
  keys.push({ time, position, lookAt, fov, near, roll });
}

function buildCameraKeys(): CameraKey[] {
  const keys: CameraKey[] = [];

  // ACT I — candlelit desktop, with the actual window beyond the 2026 plaque.
  // Rotated wall AABBs over-approximate the diagonal room footprint. This
  // rear-right pocket clears every proxy while remaining above the desk.
  addStudyKey(keys, 0.0, [1.10, 1.72, 0.65], [0, 1.25, -1.05], 42, 0.035);
  addStudyKey(keys, 2.4, [1.50, 1.78, 0.00], [-0.04, 1.30, -1.05], 42.5, 0.035);
  addStudyKey(keys, 4.2, [0.80, 2.00, 0.25], [0, 1.85, -3.80], 46, 0.04, -0.003);

  // ACT II — a straight, centered glide through the unobstructed wall void.
  addStudyKey(keys, 5.6, [0.15, 2.35, -1.30], [0, 2.30, -6.50], 50, 0.045);
  addStudyKey(keys, 6.8, [0.00, 2.55, -5.30], [0, 2.45, -12.0], 54, 0.055);
  addKey(
    keys,
    7.8,
    studyWorld(vec(0.30, 2.80, -12.50)),
    vec(SITE_PLAN.clockTowerCenter.x, 20, SITE_PLAN.clockTowerCenter.z),
    55,
    0.075,
    0.004
  );

  // ACT III — the winter street, clock-tower reveal, and golden bell layby.
  addKey(keys, 8.8, vec(-103, 22, 99), vec(-82, 20, 74), 55, 0.1, 0.007);
  addKey(keys, 10.2, vec(-93, 23, 108), vec(-75, 15, 105), 55, 0.12, 0.010);
  addKey(keys, 12.0, vec(-78, 22, 113), vec(-52.4, 15.5, 106), 54, 0.12, 0.014);
  addKey(keys, 14.0, vec(-61, 19, 102), vec(-52.4, 15.5, 106), 53, 0.12, 0.018);
  addKey(keys, 15.8, vec(-41, 16.5, 116), vec(-23, 10, 118), 52, 0.12, 0.010);
  addKey(keys, 17.4, vec(-24, 12.5, 121), vec(-6, 7, 114), 52, 0.12, -0.006);
  addKey(keys, 18.8, vec(-8, 9.5, 108), vec(14, 6, 103), 52, 0.12, -0.012);

  // ACT IVa — cross above the conservative bridge proxy, then arc around the
  // pagoda's eastern and northern sides without ever reversing course.
  addKey(keys, 20.0, vec(0, 9, 87), vec(46, 4, 96), 50, 0.12, -0.014);
  addKey(keys, 21.5, vec(38, 11, 81), vec(46, 4, 98), 51, 0.12, -0.010);
  addKey(keys, 23.0, vec(46, 12, 96), vec(43, 4, 117), 52, 0.12, 0);
  addKey(keys, 24.5, vec(43, 11, 113), vec(64, 12, 80), 53, 0.12, 0.010);
  addKey(keys, 25.8, vec(64, 13, 105), vec(64, 20, 66), 54, 0.12, 0.016);
  addKey(keys, 27.0, vec(86, 15, 86), vec(64, 20, 66), 54, 0.12, 0.022);
  addKey(keys, 28.2, vec(93, 16, 60), vec(64, 20, 66), 54, 0.12, 0.025);
  addKey(keys, 29.6, vec(82, 18, 39), vec(-20, 28, -55), 55, 0.12, 0.012);

  // Moon and its water reflection share a single uninterrupted composition.
  addKey(keys, 30.8, vec(68, 21, 22), vec(-35, 30, -80), 55, 0.12, -0.008);

  // ACT V — aerial three-quarter train pursuit beneath the oblique brand logo.
  addKey(keys, 32.0, vec(58, 24, 12), vec(15, 30, -96), 50, 0.12, -0.014);
  addKey(keys, 33.6, vec(68, 28, 1), vec(35, 32, -102), 46, 0.12, -0.018);
  addKey(keys, 35.2, vec(66, 31, -8), vec(42, 32, -100), 47, 0.12, -0.010);
  addKey(keys, 36.6, vec(44, 37, 9), vec(30, 34, -100), 49, 0.12, 0.004);

  // ACT VI — an evenly staged wide pullback to the south-lake 2027 tableau.
  addKey(keys, 38.0, vec(24, 52, 58), vec(0, 27, -25), 51, 0.14, 0);
  addKey(keys, 39.7, vec(7, 65, 105), vec(0, 24, 0), 52, 0.16, 0);
  addKey(keys, 41.5, vec(-10, 82, 180), vec(0, 23, 5), 52, 0.18, 0);
  addKey(keys, 43.5, vec(-3, 92, 235), vec(0, 22, 7), 52, 0.20, 0);
  addKey(keys, 46.0, vec(0, 96, 255), vec(0, 22, 8), 52, 0.20, 0);

  return keys;
}

function addGuide(
  keys: GuideKey[],
  time: number,
  position: THREE.Vector3
): void {
  keys.push({ time, position });
}

function buildGuideKeys(): GuideKey[] {
  const keys: GuideKey[] = [];
  const studyGuide = (time: number, p: [number, number, number]): void => {
    addGuide(keys, time, studyWorld(vec(...p)));
  };

  // The orb leaves via the lower-right window corner, below the tower dial.
  studyGuide(0.0, [-1.20, 1.50, -1.35]);
  studyGuide(1.2, [-1.15, 1.52, -1.20]);
  studyGuide(2.5, [-1.00, 1.55, -1.10]);
  studyGuide(4.3, [1.65, 1.80, -2.20]);
  studyGuide(5.8, [1.85, 2.00, -4.00]);
  studyGuide(6.8, [1.90, 1.85, -6.80]);
  addGuide(keys, 7.8, vec(-101, 18, 84));
  addGuide(keys, 8.8, vec(-96, 18.5, 91));
  addGuide(keys, 10.2, vec(-83, 19, 108));
  addGuide(keys, 12.0, vec(-66, 18, 114));
  addGuide(keys, 14.0, vec(-49, 16, 112));
  addGuide(keys, 15.8, vec(-29, 12, 119));
  addGuide(keys, 17.4, vec(-13, 8, 116));
  addGuide(keys, 18.8, vec(4, 6.5, 108));
  addGuide(keys, 20.0, vec(20, 6, 89));
  addGuide(keys, 21.5, vec(45, 6, 91));
  addGuide(keys, 23.0, vec(44, 7, 108));
  addGuide(keys, 24.5, vec(54, 7, 101));
  addGuide(keys, 25.8, vec(77, 13, 87));
  addGuide(keys, 27.0, vec(79, 15, 72));
  addGuide(keys, 28.2, vec(77, 16, 54));
  addGuide(keys, 29.6, vec(60, 20, 12));
  addGuide(keys, 30.8, vec(40, 23, -12));
  addGuide(keys, 32.0, vec(30, 28, -52));
  addGuide(keys, 33.6, vec(28, 37, -64));
  addGuide(keys, 35.2, vec(35, 34, -65));
  addGuide(keys, 36.6, vec(20, 30, -45));
  addGuide(keys, 38.0, vec(5, 28, 0));
  addGuide(keys, 39.7, vec(0, 25, 45));
  addGuide(keys, 41.5, vec(0, 22, 65));
  addGuide(keys, 43.5, vec(0, 20, 70));
  addGuide(keys, 46.0, vec(0, 20, 70));
  return keys;
}

function makeGlowTexture(starShape: boolean): THREE.CanvasTexture {
  const size = 128;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;
  const center = size / 2;

  const glow = ctx.createRadialGradient(center, center, 0, center, center, center);
  glow.addColorStop(0, "rgba(255,255,244,1)");
  glow.addColorStop(0.08, "rgba(255,239,184,0.95)");
  glow.addColorStop(0.25, "rgba(151,213,255,0.42)");
  glow.addColorStop(0.58, "rgba(104,157,255,0.09)");
  glow.addColorStop(1, "rgba(80,120,255,0)");
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, size, size);

  if (starShape) {
    const ray = ctx.createLinearGradient(0, center, size, center);
    ray.addColorStop(0, "rgba(255,255,255,0)");
    ray.addColorStop(0.46, "rgba(255,250,225,0.18)");
    ray.addColorStop(0.5, "rgba(255,255,255,0.95)");
    ray.addColorStop(0.54, "rgba(255,250,225,0.18)");
    ray.addColorStop(1, "rgba(255,255,255,0)");
    ctx.fillStyle = ray;
    ctx.fillRect(0, center - 0.7, size, 1.4);
    ctx.save();
    ctx.translate(center, center);
    ctx.rotate(Math.PI / 2);
    ctx.translate(-center, -center);
    ctx.fillRect(0, center - 0.7, size, 1.4);
    ctx.restore();
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  return texture;
}

function createOrb(): OrbRig {
  const root = new THREE.Group();
  root.name = "abstract_starlight_guide_and_ribbon";

  const haloMaterial = new THREE.SpriteMaterial({
    map: makeGlowTexture(false),
    color: 0xbfe4ff,
    transparent: true,
    opacity: 0.28,
    depthWrite: false,
    depthTest: true,
    blending: THREE.AdditiveBlending,
    toneMapped: false,
  });
  const halo = new THREE.Sprite(haloMaterial);
  halo.name = "soft_starlight_halo";
  halo.scale.setScalar(1.25);
  halo.renderOrder = 7;
  root.add(halo);

  const starMaterial = new THREE.SpriteMaterial({
    map: makeGlowTexture(true),
    color: 0xfff1c7,
    transparent: true,
    opacity: 0.78,
    depthWrite: false,
    depthTest: true,
    blending: THREE.AdditiveBlending,
    toneMapped: false,
  });
  const star = new THREE.Sprite(starMaterial);
  star.name = "compact_four_point_starlight";
  star.scale.setScalar(0.46);
  star.renderOrder = 8;
  root.add(star);

  const coreMaterial = new THREE.MeshBasicMaterial({
    color: 0xfff8df,
    transparent: true,
    opacity: 1,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    toneMapped: false,
  });
  const core = new THREE.Mesh(new THREE.SphereGeometry(0.07, 12, 8), coreMaterial);
  core.name = "starlight_core";
  root.add(core);

  const count = 44;
  const ribbonPositions = new Float32Array(count * 2 * 3);
  const ribbonAlpha = new Float32Array(count * 2);
  const indices: number[] = [];
  for (let i = 0; i < count; i++) {
    const fade = Math.pow(i / (count - 1), 1.55);
    ribbonAlpha[i * 2] = fade * 0.32;
    ribbonAlpha[i * 2 + 1] = fade * 0.32;
  }
  for (let i = 0; i < count - 1; i++) {
    const a = i * 2;
    const b = a + 1;
    const c = a + 2;
    const d = a + 3;
    indices.push(a, b, c, b, d, c);
  }
  const ribbonGeometry = new THREE.BufferGeometry();
  ribbonGeometry.setAttribute(
    "position",
    new THREE.BufferAttribute(ribbonPositions, 3).setUsage(THREE.DynamicDrawUsage)
  );
  ribbonGeometry.setAttribute("aAlpha", new THREE.BufferAttribute(ribbonAlpha, 1));
  ribbonGeometry.setIndex(indices);

  const ribbonMaterial = new THREE.ShaderMaterial({
    uniforms: { uOpacity: { value: 0.7 } },
    vertexShader: /* glsl */ `
      attribute float aAlpha;
      varying float vAlpha;
      void main() {
        vAlpha = aAlpha;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uOpacity;
      varying float vAlpha;
      void main() {
        vec3 color = mix(vec3(0.24, 0.56, 1.0), vec3(1.0, 0.85, 0.50), vAlpha);
        gl_FragColor = vec4(color, vAlpha * uOpacity);
      }
    `,
    transparent: true,
    depthWrite: false,
    depthTest: true,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
  });
  const ribbon = new THREE.Mesh(ribbonGeometry, ribbonMaterial);
  ribbon.name = "camera_facing_starlight_trail";
  ribbon.frustumCulled = false;
  ribbon.renderOrder = 6;

  // The ribbon lives beside, not inside, the orb root: its vertices are already
  // world-space and are evaluated analytically for deterministic time scrubbing.
  return {
    root,
    halo,
    star,
    core,
    haloMaterial,
    starMaterial,
    coreMaterial,
    ribbon,
    ribbonMaterial,
    ribbonPositions,
    ribbonVertexCount: count,
  };
}

function updateRibbon(
  rig: OrbRig,
  timeSec: number,
  cameraPos: THREE.Vector3,
  guideTrack: VectorSpline
): void {
  const count = rig.ribbonVertexCount;
  const point = new THREE.Vector3();
  const previous = new THREE.Vector3();
  const next = new THREE.Vector3();
  const tangent = new THREE.Vector3();
  const toCamera = new THREE.Vector3();
  const side = new THREE.Vector3();
  const trailDuration = 1.35;

  for (let i = 0; i < count; i++) {
    const along = i / (count - 1);
    const trailTime = Math.max(0, timeSec - (1 - along) * trailDuration);
    guideTrack.evaluate(trailTime, point);
    guideTrack.evaluate(Math.max(0, trailTime - 0.025), previous);
    guideTrack.evaluate(Math.min(DURATION, trailTime + 0.025), next);
    tangent.subVectors(next, previous);
    toCamera.subVectors(cameraPos, point);
    side.crossVectors(tangent, toCamera);
    if (side.lengthSq() < 1e-8) side.set(1, 0, 0);
    else side.normalize();

    const width =
      clamp(toCamera.length() * 0.002, 0.018, 0.42) *
      (0.2 + 0.8 * along);
    const offset = i * 6;
    rig.ribbonPositions[offset] = point.x - side.x * width;
    rig.ribbonPositions[offset + 1] = point.y - side.y * width;
    rig.ribbonPositions[offset + 2] = point.z - side.z * width;
    rig.ribbonPositions[offset + 3] = point.x + side.x * width;
    rig.ribbonPositions[offset + 4] = point.y + side.y * width;
    rig.ribbonPositions[offset + 5] = point.z + side.z * width;
  }

  const attribute = rig.ribbon.geometry.getAttribute("position") as THREE.BufferAttribute;
  attribute.needsUpdate = true;
}

function seededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function createSnowCorridor(positionTrack: VectorSpline): SnowCorridor {
  const rng = seededRandom(0x51a2f1);
  const count = 1450;
  const positions = new Float32Array(count * 3);
  const sizes = new Float32Array(count);
  const phases = new Float32Array(count);
  const center = new THREE.Vector3();
  const before = new THREE.Vector3();
  const after = new THREE.Vector3();
  const forward = new THREE.Vector3();
  const side = new THREE.Vector3();
  const vertical = new THREE.Vector3();
  const offset = new THREE.Vector3();

  // A world-space tubular corridor gives genuine velocity parallax. Unlike a
  // camera-parented snowfall box, flakes remain where the long take left them.
  for (let i = 0; i < count; i++) {
    const time = 6.5 + rng() * 32.0;
    positionTrack.evaluate(time, center);
    positionTrack.evaluate(Math.max(0, time - 0.04), before);
    positionTrack.evaluate(Math.min(DURATION, time + 0.04), after);
    forward.subVectors(after, before);
    if (forward.lengthSq() < 1e-7) forward.set(0, 0, -1);
    else forward.normalize();
    side.crossVectors(forward, UP);
    if (side.lengthSq() < 1e-6) side.set(1, 0, 0);
    else side.normalize();
    vertical.crossVectors(side, forward).normalize();

    const angle = rng() * Math.PI * 2;
    const radius = 2.8 + Math.pow(rng(), 1.35) * 12.0;
    offset
      .copy(side)
      .multiplyScalar(Math.cos(angle) * radius)
      .addScaledVector(vertical, Math.sin(angle) * radius * 0.68);
    center.add(offset);
    center.addScaledVector(forward, (rng() - 0.5) * 2.2);

    positions[i * 3] = center.x;
    positions[i * 3 + 1] = center.y;
    positions[i * 3 + 2] = center.z;
    sizes[i] = 0.035 + Math.pow(rng(), 1.8) * 0.095;
    phases[i] = rng() * Math.PI * 2;
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("aSize", new THREE.BufferAttribute(sizes, 1));
  geometry.setAttribute("aPhase", new THREE.BufferAttribute(phases, 1));
  geometry.boundingSphere = new THREE.Sphere(vec(0, 35, 40), 430);

  const material = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uPointScale: { value: 760 },
      uOpacity: { value: 0 },
    },
    vertexShader: /* glsl */ `
      uniform float uTime;
      uniform float uPointScale;
      uniform float uOpacity;
      attribute float aSize;
      attribute float aPhase;
      varying float vAlpha;
      void main() {
        vec3 drifted = position;
        drifted.x += sin(uTime * 0.47 + aPhase) * 0.34;
        drifted.z += cos(uTime * 0.31 + aPhase * 1.37) * 0.27;
        drifted.y += sin(uTime * 0.39 + aPhase * 1.71) * 0.46;
        vec4 mv = modelViewMatrix * vec4(drifted, 1.0);
        float depth = max(0.5, -mv.z);
        gl_Position = projectionMatrix * mv;
        gl_PointSize = clamp(aSize * uPointScale / depth, 1.0, 24.0);
        float nearFade = smoothstep(0.8, 2.4, depth);
        float farFade = 1.0 - smoothstep(36.0, 145.0, depth);
        float twinkle = 0.78 + 0.22 * sin(aPhase * 4.0 + uTime * 0.7);
        vAlpha = uOpacity * nearFade * farFade * twinkle;
      }
    `,
    fragmentShader: /* glsl */ `
      varying float vAlpha;
      void main() {
        vec2 p = gl_PointCoord - 0.5;
        float r = length(p) * 2.0;
        if (r > 1.0 || vAlpha < 0.002) discard;
        float soft = pow(max(0.0, 1.0 - r * r), 1.7);
        gl_FragColor = vec4(vec3(0.82, 0.91, 1.0), soft * vAlpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    depthTest: true,
    blending: THREE.NormalBlending,
  });

  const points = new THREE.Points(geometry, material);
  points.name = "foreground_world_space_parallax_snow";
  points.frustumCulled = false;
  points.renderOrder = 5;
  return { points, material };
}

function makeTracks(): {
  positionTrack: VectorSpline;
  lookTrack: VectorSpline;
  fovTrack: ScalarSpline;
  nearTrack: ScalarSpline;
  rollTrack: ScalarSpline;
  guideTrack: VectorSpline;
} {
  const cameraKeys = buildCameraKeys();
  const times = cameraKeys.map((key) => key.time);
  const positionTrack = new VectorSpline(
    times,
    cameraKeys.map((key) => key.position)
  );
  const lookTrack = new VectorSpline(
    times,
    cameraKeys.map((key) => key.lookAt)
  );
  const fovTrack = new ScalarSpline(
    times,
    cameraKeys.map((key) => key.fov)
  );
  const nearTrack = new ScalarSpline(
    times,
    cameraKeys.map((key) => key.near)
  );
  const rollTrack = new ScalarSpline(
    times,
    cameraKeys.map((key) => key.roll)
  );

  const guideKeys = buildGuideKeys();
  const guideTimes = guideKeys.map((key) => key.time);
  const guideTrack = new VectorSpline(
    guideTimes,
    guideKeys.map((key) => key.position)
  );
  return {
    positionTrack,
    lookTrack,
    fovTrack,
    nearTrack,
    rollTrack,
    guideTrack,
  };
}

export function createCameraChoreography(): CameraDirectorHandle {
  const {
    positionTrack,
    lookTrack,
    fovTrack,
    nearTrack,
    rollTrack,
    guideTrack,
  } = makeTracks();

  const group = new THREE.Group();
  group.name = "continuous_46_second_cinematic_camera_director";
  group.userData.acts = [
    "00–04.2  Candlelit 2026 study",
    "04.2–09  Open-window glide",
    "09–18.8  Aurora winter street and golden bell",
    "18.8–30.8  Canal, hollow arch, pagoda orbit, moon reflection",
    "30.8–37  Viaduct train and brand firework",
    "37–46  Ascent to the 2027 south-lake panorama",
  ];
  group.userData.motion = "Clamped C2 cubic splines in real seconds; zero endpoint velocity";

  const orb = createOrb();
  group.add(orb.ribbon, orb.root);
  const snow = createSnowCorridor(positionTrack);
  group.add(snow.points);

  const guidePos = new THREE.Vector3();
  const samplePosition = new THREE.Vector3();
  const sampleLook = new THREE.Vector3();

  function sample(timeSec: number): CameraSample {
    const t = clamp(timeSec, 0, DURATION);
    positionTrack.evaluate(t, samplePosition);
    lookTrack.evaluate(t, sampleLook);
    guideTrack.evaluate(t, guidePos);
    return {
      timeSec: t,
      cameraPos: samplePosition.clone(),
      lookAt: sampleLook.clone(),
      guidePos: guidePos.clone(),
      fov: fovTrack.evaluate(t),
      near: Math.max(0.025, nearTrack.evaluate(t)),
      rollRad: rollTrack.evaluate(t),
      midnightBlend: smoothstep(24, 36, t),
    };
  }

  function update(timeSec: number, cameraPos: THREE.Vector3): void {
    const t = clamp(timeSec, 0, DURATION);
    guideTrack.evaluate(t, guidePos);
    orb.root.position.copy(guidePos);

    const distance = Math.max(0.5, cameraPos.distanceTo(guidePos));
    const distanceScale = clamp(distance * 0.014, 0.65, 2.6);
    const pulse = 1 + Math.sin(t * 2.1) * 0.035;
    orb.root.scale.setScalar(distanceScale * pulse);
    const visibility = 1 - smoothstep(37, 43.5, t);
    orb.root.visible = visibility > 0.002;
    orb.ribbon.visible = orb.root.visible;

    orb.haloMaterial.opacity = 0.28 * visibility;
    orb.starMaterial.opacity = 0.78 * visibility;
    orb.starMaterial.rotation = Math.sin(t * 0.32) * 0.07;
    orb.coreMaterial.opacity = visibility;
    orb.ribbonMaterial.uniforms.uOpacity.value = 0.24 * visibility;
    updateRibbon(orb, t, cameraPos, guideTrack);

    // Approximate the host's point-size projection factor without owning the
    // renderer. This also keeps the corridor stable at other viewport sizes.
    const viewportHeight =
      typeof window !== "undefined" ? window.innerHeight || 720 : 720;
    const pointScale =
      viewportHeight / (2 * Math.tan(THREE.MathUtils.degToRad(fovTrack.evaluate(t) * 0.5)));
    snow.material.uniforms.uTime.value = t;
    snow.material.uniforms.uPointScale.value = pointScale;
    snow.material.uniforms.uOpacity.value =
      0.34 * smoothstep(5.8, 8.5, t) * (1 - smoothstep(37, 43, t));
  }

  // Establish a complete deterministic pose for the host's initial render.
  update(0, positionTrack.evaluate(0, samplePosition));
  return { group, sample, update };
}
