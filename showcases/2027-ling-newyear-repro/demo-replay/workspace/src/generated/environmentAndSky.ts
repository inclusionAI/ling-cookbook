/* ============================================================================
   World Environment, Water & Pyrotechnics
   ----------------------------------------------------------------------------
   A continuous snow-mountain lake valley under a seamless aurora starfield,
   with a softly rippled planar-reflection lake, snow-kissed shore boulders,
   nocturnal shadow + ambient-occlusion + selective-bloom post processing, the
   oblique 3D brand-emblem firework and the layered 2026 -> 2027 finale.

   Every time-varying system is a pure function of the tour clock so the whole
   scene stays deterministic and scrubbable.
   ========================================================================== */

import * as THREE from "three";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { GTAOPass } from "three/examples/jsm/postprocessing/GTAOPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { ShaderPass } from "three/examples/jsm/postprocessing/ShaderPass.js";
import {
  SITE_PLAN,
  TOUR_DURATION_SEC,
  WATER_LEVEL_Y,
  type AssetBundle,
  type EnvironmentHandle,
} from "../contracts/tourContract.ts";
import { LING_LOGO_POINTS, LING_LOGO_POINT_COUNT } from "../contracts/lingLogoPoints.ts";

/* ========================================================================== */
/* 1. Deterministic math helpers                                              */
/* ========================================================================== */

const LAKE_CX = SITE_PLAN.lakeCenter.x;
const LAKE_CZ = SITE_PLAN.lakeCenter.z;
const LAKE_R = SITE_PLAN.lakeNominalRadius;
const MOUNTAIN_INNER = SITE_PLAN.mountainRingInnerRadius;
const VIADUCT_RADIUS = SITE_PLAN.viaductArc.radius;
const VIADUCT_ANGLE_EAST = SITE_PLAN.viaductArc.angleEast;
const VIADUCT_ANGLE_WEST = SITE_PLAN.viaductArc.angleWest;

const clamp = (v: number, lo: number, hi: number): number => (v < lo ? lo : v > hi ? hi : v);
const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash2i(ix: number, iz: number): number {
  let h = Math.imul(ix, 374761393) + Math.imul(iz, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

function valueNoise2(x: number, z: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10);
  const uz = fz * fz * fz * (fz * (fz * 6 - 15) + 10);
  const a = hash2i(ix, iz);
  const b = hash2i(ix + 1, iz);
  const c = hash2i(ix, iz + 1);
  const d = hash2i(ix + 1, iz + 1);
  return lerp(lerp(a, b, ux), lerp(c, d, ux), uz);
}

function fbm2(x: number, z: number, octaves = 4, lac = 2, gain = 0.5): number {
  let amp = 0.5;
  let sum = 0;
  let norm = 0;
  let px = x;
  let pz = z;
  for (let i = 0; i < octaves; i++) {
    sum += amp * valueNoise2(px, pz);
    norm += amp;
    amp *= gain;
    px *= lac;
    pz *= lac;
  }
  return sum / norm;
}

function ridged2(x: number, z: number, octaves = 5): number {
  let amp = 0.5;
  let sum = 0;
  let norm = 0;
  let px = x;
  let pz = z;
  for (let i = 0; i < octaves; i++) {
    const n = 1 - Math.abs(valueNoise2(px, pz) * 2 - 1);
    sum += amp * n * n;
    norm += amp;
    amp *= 0.5;
    px *= 2.03;
    pz *= 2.01;
  }
  return sum / norm;
}

function distToSegment(
  px: number,
  pz: number,
  ax: number,
  az: number,
  bx: number,
  bz: number
): number {
  const vx = bx - ax;
  const vz = bz - az;
  const wx = px - ax;
  const wz = pz - az;
  const len2 = vx * vx + vz * vz;
  const t = len2 > 1e-9 ? clamp((wx * vx + wz * vz) / len2, 0, 1) : 0;
  return Math.hypot(px - (ax + vx * t), pz - (az + vz * t));
}

/* ========================================================================== */
/* 2. Valley height field (single source of truth for mesh + grounding)       */
/* ========================================================================== */

/** Irregular shoreline radius of the central lake for a given azimuth. */
export function shorelineRadius(ang: number): number {
  const c = Math.cos(ang);
  const s = Math.sin(ang);
  return (
    LAKE_R +
    19 * (fbm2(c * 2.15 + 11.7, s * 2.15 + 4.3, 3) - 0.5) * 2 +
    10 * (fbm2(c * 5.7 + 3.1, s * 5.7 + 9.2, 2) - 0.5) * 2
  );
}

/** Rolling meadow, foothills and the alpine snow-peak ring. */
function baseLand(x: number, z: number): number {
  const ld = Math.hypot(x - LAKE_CX, z - LAKE_CZ);
  const n1 = fbm2(x * 0.018 + 3.7, z * 0.018 + 8.1, 4);
  let h = 0.7 + 2.8 * n1;
  h +=
    10.5 *
    smoothstep(112, 178, ld) *
    (0.3 + 0.95 * fbm2(x * 0.011 + 21, z * 0.011 + 5, 3));
  const ring = smoothstep(MOUNTAIN_INNER, MOUNTAIN_INNER + 132, ld);
  const peak = ridged2(x * 0.0068 + 13.1, z * 0.0068 + 2.3, 5);
  const macro = fbm2(x * 0.0035 + 40, z * 0.0035 + 17, 3);
  h += ring * (24 + 66 * peak * peak) * (0.6 + 0.78 * macro);
  h *= 1 - 0.38 * smoothstep(392, 470, ld);
  return h;
}

/**
 * Deterministic terrain height in world metres. The rendered mesh samples this
 * exact function so village / water-town builders can ground every prop on the
 * same landscape.
 */
export function queryTerrainHeight(x: number, z: number): number {
  const dx = x - LAKE_CX;
  const dz = z - LAKE_CZ;
  const ld = Math.hypot(dx, dz);
  const ang = Math.atan2(dz, dx);

  // 1. Land with meadow, foothills and alpine ring.
  let h = baseLand(x, z);

  // 2. Central lake basin, deep enough for viaduct and stone-bridge piers.
  const shoreR = shorelineRadius(ang);
  const inner = 1 - smoothstep(0, shoreR, ld);
  const basin = -9.6 * Math.pow(inner, 1.2);
  const shoreT = smoothstep(shoreR - 7, shoreR + 16, ld);
  h = lerp(basin, h, shoreT);

  // 3. East bay guarantees water at both canal bridge centres and the pagoda.
  const ebD = Math.hypot(x - 58, z - 78);
  const ebMask = 1 - smoothstep(22, 50, ebD);
  const ebDepth = -5.4 + 1.6 * fbm2(x * 0.07 + 5, z * 0.07 + 9, 2);
  h = lerp(h, ebDepth, ebMask * 0.92);

  // 4. Pagoda island + curving sand spit back to the south-east shore.
  const islD = Math.hypot(x - 64, z - 66);
  const isl = 1 - smoothstep(0, 11.5, islD);
  const islH =
    1.45 + 0.5 * fbm2(x * 0.16 + 2, z * 0.16 + 7, 2) + 0.85 * Math.pow(isl, 2);
  h = lerp(h, Math.max(h, islH), isl * 0.96);
  const spitD = Math.min(
    distToSegment(x, z, 64, 66, 90, 82),
    distToSegment(x, z, 90, 82, 114, 106)
  );
  const spitMask = 1 - smoothstep(2.5, 8.5, spitD);
  const spitH = 1.15 + 0.6 * fbm2(x * 0.1 + 31, z * 0.1 + 12, 2);
  h = lerp(h, Math.max(h, spitH), spitMask * 0.9);

  // 5. South-west bluff (attic study) with the winter road descending south.
  const bx = -116;
  const bz = 96;
  const tx = -8;
  const tz = 116;
  const vx = tx - bx;
  const vz = tz - bz;
  const len2 = vx * vx + vz * vz;
  const tt = clamp(((x - bx) * vx + (z - bz) * vz) / len2, 0, 1);
  const roadD = Math.hypot(x - (bx + vx * tt), z - (bz + vz * tt));
  const roadMask = 1 - smoothstep(9, 36, roadD);
  const roadH = lerp(18.2, 4.8, smoothstep(0.35, 1.05, tt));
  h = lerp(h, Math.max(h, roadH), roadMask * 0.9);

  // 6. Clock-tower knoll on the west slope.
  const clockD = Math.hypot(x + 82, z - 74);
  const clockMask = 1 - smoothstep(0, 26, clockD);
  const clockH = 12.6 + 0.8 * fbm2(x * 0.08 + 4, z * 0.08 + 13, 2);
  h = lerp(h, Math.max(h, clockH), clockMask * 0.86);

  // 7. Viaduct corridor: keep the deck (y = 15) well clear of the ground.
  const arcA = Math.atan2(z - 16, x);
  const angMask =
    smoothstep(-3.28, -2.88, arcA) * (1 - smoothstep(-0.3, -0.02, arcA));
  const arcDist = Math.abs(Math.hypot(x, z - 16) - VIADUCT_RADIUS);
  const corridor = angMask * (1 - smoothstep(7, 22, arcDist));
  h = lerp(
    h,
    Math.min(h, 6.2 + 0.8 * fbm2(x * 0.05 + 9, z * 0.05 + 3, 2)),
    corridor * 0.92
  );

  // 8. Fine detail, suppressed under water so the lake bed stays smooth.
  const detail =
    (fbm2(x * 0.09 + 71, z * 0.09 + 33, 3) - 0.5) * 1.7 +
    (fbm2(x * 0.32 + 5, z * 0.32 + 41, 2) - 0.5) * 0.45;
  h += detail * smoothstep(-0.6, 2.2, h);

  return h;
}

/* ========================================================================== */
/* 3. Procedural textures                                                     */
/* ========================================================================== */

function makeMoonTexture(): THREE.CanvasTexture {
  const w = 512;
  const h = 256;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const g = canvas.getContext("2d")!;
  g.fillStyle = "#d3d3cc";
  g.fillRect(0, 0, w, h);
  const rng = mulberry32(0x51a7e);
  for (let i = 0; i < 18; i++) {
    const x = rng() * w;
    const y = rng() * h;
    const r = 16 + rng() * 54;
    const grad = g.createRadialGradient(x, y, r * 0.2, x, y, r);
    const a = 0.06 + rng() * 0.12;
    grad.addColorStop(0, `rgba(118,122,132,${a.toFixed(3)})`);
    grad.addColorStop(1, "rgba(118,122,132,0)");
    g.fillStyle = grad;
    g.beginPath();
    g.arc(x, y, r, 0, Math.PI * 2);
    g.fill();
  }
  for (let i = 0; i < 240; i++) {
    const x = rng() * w;
    const y = rng() * h;
    const r = 0.8 + rng() * 8.5;
    const grad = g.createRadialGradient(x - r * 0.3, y - r * 0.3, r * 0.1, x, y, r);
    grad.addColorStop(0, "rgba(244,244,238,0.34)");
    grad.addColorStop(0.72, "rgba(158,160,166,0.22)");
    grad.addColorStop(1, "rgba(150,152,158,0)");
    g.fillStyle = grad;
    g.beginPath();
    g.arc(x, y, r, 0, Math.PI * 2);
    g.fill();
  }
  const limb = g.createLinearGradient(0, 0, w, 0);
  limb.addColorStop(0, "rgba(88,92,104,0.32)");
  limb.addColorStop(0.5, "rgba(255,255,255,0)");
  limb.addColorStop(1, "rgba(88,92,104,0.32)");
  g.fillStyle = limb;
  g.fillRect(0, 0, w, h);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

function makeGlowTexture(inner: string, mid: string): THREE.CanvasTexture {
  const s = 256;
  const canvas = document.createElement("canvas");
  canvas.width = s;
  canvas.height = s;
  const g = canvas.getContext("2d")!;
  const grad = g.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
  grad.addColorStop(0, inner);
  grad.addColorStop(0.18, mid);
  grad.addColorStop(0.5, "rgba(120,170,255,0.055)");
  grad.addColorStop(1, "rgba(90,140,255,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, s, s);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/* ========================================================================== */
/* 4. Triplanar PBR terrain                                                   */
/* ========================================================================== */

const TERRAIN_FRAG_PARS = /* glsl */ `
varying vec3 vTWorldPos;
varying vec3 vTWorldNormal;
uniform sampler2D uSnowDiff;
uniform sampler2D uSnowNor;
uniform sampler2D uSnowRough;
uniform sampler2D uRockDiff;
uniform sampler2D uRockNor;
uniform sampler2D uRockRough;

float thash(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
float tnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float a = thash(i);
  float b = thash(i + vec2(1.0, 0.0));
  float c = thash(i + vec2(0.0, 1.0));
  float d = thash(i + vec2(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
vec3 tplanar(sampler2D tex, vec3 p, vec3 n, float scale, float sharp) {
  vec3 w = pow(abs(n), vec3(sharp));
  w /= max(w.x + w.y + w.z, 1e-4);
  vec3 cx = texture2D(tex, p.zy * scale).rgb;
  vec3 cy = texture2D(tex, p.xz * scale).rgb;
  vec3 cz = texture2D(tex, p.xy * scale).rgb;
  return cx * w.x + cy * w.y + cz * w.z;
}
vec3 tplanarNormal(sampler2D tex, vec3 p, vec3 n, float scale) {
  vec3 w = pow(abs(n), vec3(6.0));
  w /= max(w.x + w.y + w.z, 1e-4);
  vec3 nx = texture2D(tex, p.zy * scale).xyz * 2.0 - 1.0;
  vec3 ny = texture2D(tex, p.xz * scale).xyz * 2.0 - 1.0;
  vec3 nz = texture2D(tex, p.xy * scale).xyz * 2.0 - 1.0;
  vec3 wx = normalize(vec3(nx.z, nx.y, nx.x));
  vec3 wy = normalize(vec3(ny.x, abs(ny.z), ny.y));
  vec3 wz = normalize(vec3(nz.x, nz.y, abs(nz.z)));
  return wx * w.x + wy * w.y + wz * w.z;
}
`;

const TERRAIN_MAP_CHUNK = /* glsl */ `
vec3 tWorldN = normalize(vTWorldNormal);
float tSlope = 1.0 - clamp(abs(tWorldN.y), 0.0, 1.0);
float tRock = smoothstep(0.18, 0.44, tSlope);
float tMacro = tnoise(vTWorldPos.xz * 0.035 + vTWorldPos.y * 0.012);
float tMacro2 = tnoise(vTWorldPos.xz * 0.14 + 7.0);
tRock = clamp(tRock + smoothstep(0.52, 0.86, tMacro) * 0.45 * smoothstep(0.05, 0.2, tSlope), 0.0, 1.0);
tRock *= 1.0 - 0.3 * smoothstep(24.0, 54.0, vTWorldPos.y);
tRock = mix(tRock, tRock * 0.85, smoothstep(0.45, 0.75, tMacro2));
vec3 tSnow = texture2D(uSnowDiff, vTWorldPos.xz * 0.042).rgb;
vec3 tRockC = tplanar(uRockDiff, vTWorldPos, tWorldN, 0.026, 5.0);
vec3 tAlbedo = mix(tSnow * vec3(0.94, 0.97, 1.05), tRockC * vec3(1.02, 1.0, 0.99), tRock);
tAlbedo *= mix(0.82, 1.06, smoothstep(0.2, 0.75, tMacro));
diffuseColor.rgb *= tAlbedo;
float gRock = tRock;
vec3 gWorldN = tWorldN;
`;

const TERRAIN_ROUGH_CHUNK = /* glsl */ `
float tSnowR = texture2D(uSnowRough, vTWorldPos.xz * 0.042).g;
float tRockR = tplanar(uRockRough, vTWorldPos, gWorldN, 0.026, 5.0).g;
float roughnessFactor = mix(tSnowR * 0.62 + 0.26, tRockR * 0.5 + 0.42, gRock);
roughnessFactor = clamp(roughnessFactor, 0.08, 1.0);
`;

const TERRAIN_NORMAL_CHUNK = /* glsl */ `
vec3 tSnowP = tplanarNormal(uSnowNor, vTWorldPos, gWorldN, 0.042);
vec3 tRockP = tplanarNormal(uRockNor, vTWorldPos, gWorldN, 0.026);
vec3 tPert = normalize(mix(tSnowP, tRockP, gRock));
vec3 tWN = normalize(mix(gWorldN, tPert, mix(0.5, 0.82, gRock)));
normal = normalize((viewMatrix * vec4(tWN, 0.0)).xyz);
`;

function buildTerrain(assets: AssetBundle): THREE.Mesh {
  const SIZE = 960;
  const SEG = 380;
  const geo = new THREE.PlaneGeometry(SIZE, SIZE, SEG, SEG);
  geo.rotateX(-Math.PI / 2);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    pos.setY(i, queryTerrainHeight(x, z + LAKE_CZ));
  }
  pos.needsUpdate = true;
  geo.computeVertexNormals();
  geo.computeBoundingSphere();

  const snowDiff = assets.loadTexture("./assets/textures/snow_02_diff_1k.jpg", { srgb: true });
  const snowNor = assets.loadTexture("./assets/textures/snow_02_nor_gl_1k.jpg", { srgb: false });
  const snowRough = assets.loadTexture("./assets/textures/snow_02_rough_1k.jpg", { srgb: false });
  const rockDiff = assets.loadTexture("./assets/textures/rock_face_03_diff_1k.jpg", { srgb: true });
  const rockNor = assets.loadTexture("./assets/textures/rock_face_03_nor_gl_1k.jpg", { srgb: false });
  const rockRough = assets.loadTexture("./assets/textures/rock_face_03_rough_1k.jpg", { srgb: false });

  const mat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.9,
    metalness: 0.0,
    envMapIntensity: 0.78,
  });
  mat.customProgramCacheKey = () => "envTriplanarTerrain";
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uSnowDiff = { value: snowDiff };
    shader.uniforms.uSnowNor = { value: snowNor };
    shader.uniforms.uSnowRough = { value: snowRough };
    shader.uniforms.uRockDiff = { value: rockDiff };
    shader.uniforms.uRockNor = { value: rockNor };
    shader.uniforms.uRockRough = { value: rockRough };

    shader.vertexShader = shader.vertexShader
      .replace(
        "#include <common>",
        `#include <common>
varying vec3 vTWorldPos;
varying vec3 vTWorldNormal;`
      )
      .replace(
        "#include <beginnormal_vertex>",
        `#include <beginnormal_vertex>
vTWorldNormal = normalize(mat3(modelMatrix) * objectNormal);`
      )
      .replace(
        "#include <begin_vertex>",
        `#include <begin_vertex>
vTWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>\n${TERRAIN_FRAG_PARS}`)
      .replace("#include <map_fragment>", TERRAIN_MAP_CHUNK)
      .replace("#include <roughnessmap_fragment>", TERRAIN_ROUGH_CHUNK)
      .replace("#include <normal_fragment_maps>", TERRAIN_NORMAL_CHUNK);
  };

  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = "terrain";
  mesh.position.set(LAKE_CX, 0, LAKE_CZ);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

/* ========================================================================== */
/* 5. Seamless night sky, full moon and moonlight                             */
/* ========================================================================== */

const SKY_VERT = /* glsl */ `
varying vec3 vDir;
void main() {
  // Direction from the *current camera* to the sky vertex. Using the raw
  // vertex position would introduce parallax and pull the moon glow away
  // from the moon mesh whenever the camera is off-centre.
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vDir = wp.xyz - cameraPosition;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const SKY_FRAG = /* glsl */ `
varying vec3 vDir;
uniform float uTime;
uniform vec3 uMoonDir;
uniform vec3 uZenith;
uniform vec3 uHorizon;
uniform vec3 uMoonGlow;
uniform float uMidnight;

float hash31(vec3 p3) {
  p3 = fract(p3 * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
vec3 hash33(vec3 p3) {
  p3 = fract(p3 * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yxz + 33.33);
  return fract((p3.xxy + p3.yxx) * p3.zyx);
}
float noise3(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  vec3 u = f * f * (3.0 - 2.0 * f);
  float n000 = hash31(i);
  float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
  float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
  float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
  float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
  float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
  float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
  float n111 = hash31(i + vec3(1.0, 1.0, 1.0));
  float nx00 = mix(n000, n100, u.x);
  float nx10 = mix(n010, n110, u.x);
  float nx01 = mix(n001, n101, u.x);
  float nx11 = mix(n011, n111, u.x);
  return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}
float fbm3(vec3 p) {
  float a = 0.5;
  float s = 0.0;
  for (int i = 0; i < 4; i++) {
    s += a * noise3(p);
    p *= 2.03;
    a *= 0.5;
  }
  return s;
}
float starField(vec3 d, float cells, float density, float sizeK, float brightness) {
  vec3 p = d * cells;
  vec3 id = floor(p);
  vec3 f = fract(p) - 0.5;
  float rnd = hash31(id);
  if (rnd > density) return 0.0;
  vec3 sp = (hash33(id) - 0.5) * 0.78;
  float dist = length(f - sp);
  float s = smoothstep(sizeK, 0.0, dist);
  float tw = 0.62 + 0.38 * sin(uTime * (0.5 + rnd * 2.6) + rnd * 51.0);
  return s * s * tw * brightness * (0.3 + 0.7 * (rnd / density));
}

void main() {
  vec3 d = normalize(vDir);
  float h = clamp(d.y, -1.0, 1.0);

  vec3 col = mix(uHorizon, uZenith, smoothstep(-0.06, 0.62, h));
  col += uHorizon * 0.45 * exp(-abs(h) * 8.0);

  // subtle aurora curtains over the northern ridge
  float az = atan(d.x, -d.z);
  float el = asin(clamp(h, -1.0, 1.0));
  float band = smoothstep(0.02, 0.16, el) * (1.0 - smoothstep(0.4, 0.72, el));
  float an = fbm3(vec3(az * 2.2 + uTime * 0.014, el * 6.5 - uTime * 0.018, uTime * 0.008));
  float curtain = smoothstep(0.46, 0.82, an);
  float rays = 0.6 + 0.4 * sin(az * 44.0 + an * 22.0);
  vec3 auroraCol = mix(vec3(0.10, 0.72, 0.40), vec3(0.16, 0.42, 0.86), smoothstep(0.18, 0.62, el));
  col += auroraCol * curtain * band * rays * 0.16 * smoothstep(-0.35, 0.35, -d.z);

  // milky way band
  float mw = exp(-pow((h - 0.36 - 0.24 * d.x) / 0.26, 2.0));
  col += vec3(0.032, 0.042, 0.072) * mw * (0.45 + 0.8 * fbm3(d * 7.0));

  // stars (two layers, direction based -> no UV seams)
  float stars = starField(d, 150.0, 0.17, 0.15, 2.4) + starField(d * 1.73, 235.0, 0.13, 0.11, 1.15);
  stars *= smoothstep(-0.02, 0.1, h) * (0.5 + 0.5 * smoothstep(0.05, 0.5, h));
  col += vec3(0.86, 0.91, 1.0) * stars;

  // moon halo
  float md = max(dot(d, uMoonDir), 0.0);
  col += uMoonGlow * (pow(md, 240.0) * 1.3 + pow(md, 16.0) * 0.07 + pow(md, 3.0) * 0.016);

  col *= mix(1.0, 0.86, uMidnight);
  gl_FragColor = vec4(col, 1.0);
}
`;

/* ========================================================================== */
/* 6. Softly rippled moonlit lake (planar reflection + wave normals)          */
/* ========================================================================== */

const WATER_VERT = /* glsl */ `
uniform mat4 uTextureMatrix;
varying vec4 vReflectCoord;
varying vec3 vWorldPos;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  vReflectCoord = uTextureMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const WATER_FRAG = /* glsl */ `
uniform sampler2D tDiffuse;
uniform sampler2D tNormal;
uniform float uTime;
uniform vec3 uMoonDir;
uniform vec3 uMoonColor;
uniform vec3 uDeepColor;
uniform vec3 uShallowColor;
uniform vec3 uReflTint;
uniform vec3 uFogColor;
uniform float uFogDensity;
uniform float uDistort;
uniform float uWaveStrength;
varying vec4 vReflectCoord;
varying vec3 vWorldPos;

void main() {
  vec3 V = normalize(cameraPosition - vWorldPos);
  vec2 p = vWorldPos.xz;

  vec3 n1 = texture2D(tNormal, p * 0.020 + vec2(uTime * 0.0060, uTime * 0.0045)).xyz * 2.0 - 1.0;
  vec3 n2 = texture2D(tNormal, p * 0.047 + vec2(-uTime * 0.0080, uTime * 0.0070)).xyz * 2.0 - 1.0;
  vec3 n3 = texture2D(tNormal, p * 0.091 + vec2(uTime * 0.0120, -uTime * 0.0100)).xyz * 2.0 - 1.0;
  vec2 nxy = n1.xy * 0.5 + n2.xy * 0.33 + n3.xy * 0.17;
  vec3 N = normalize(vec3(nxy.x * uWaveStrength, 1.0, nxy.y * uWaveStrength));

  float fres = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 4.0);
  fres = clamp(0.025 + 0.975 * fres, 0.0, 1.0);

  // Fade the planar reflection out near the render-target border so no hard
  // straight seam can ever read across the lake.
  vec2 ruv = vReflectCoord.xy / max(vReflectCoord.w, 1e-4) + N.xz * uDistort;
  vec2 edge = smoothstep(0.0, 0.09, ruv) * (1.0 - smoothstep(0.91, 1.0, ruv));
  float edgeFade = edge.x * edge.y;
  vec3 refl = texture2D(tDiffuse, clamp(ruv, vec2(0.002), vec2(0.998))).rgb;

  // roll off harsh particle / moon highlights so the lake shimmers, never blotches
  float lum = dot(refl, vec3(0.299, 0.587, 0.114));
  float over = smoothstep(0.7, 2.6, lum);
  refl = mix(refl, refl / (1.0 + refl * 0.85), over);

  float reflAmt = mix(0.46, 0.95, fres) * mix(0.35, 1.0, edgeFade);
  vec3 body = mix(uDeepColor, uShallowColor, smoothstep(0.0, 0.9, dot(N, V) * 0.5 + 0.5));

  vec3 H = normalize(V + uMoonDir);
  float ndh = max(dot(N, H), 0.0);
  float spec = pow(ndh, 340.0) * 2.3 + pow(ndh, 36.0) * 0.09;

  vec3 col = mix(body, refl * uReflTint, reflAmt) + uMoonColor * spec;

  float dist = length(cameraPosition - vWorldPos);
  float fogF = 1.0 - exp(-uFogDensity * uFogDensity * dist * dist);
  col = mix(col, uFogColor, fogF);

  gl_FragColor = vec4(col, 1.0);
}
`;

interface WaterOptions {
  geometry: THREE.BufferGeometry;
  normalMap: THREE.Texture;
  fogColor: THREE.Color;
  fogDensity: number;
}

class LakeWater {
  readonly mesh: THREE.Mesh;
  readonly material: THREE.ShaderMaterial;
  readonly renderTarget: THREE.WebGLRenderTarget;
  private virtualCamera = new THREE.PerspectiveCamera();
  private reflectorPlane = new THREE.Plane();
  private normal = new THREE.Vector3();
  private worldPos = new THREE.Vector3();
  private cameraWorldPos = new THREE.Vector3();
  private rotationMatrix = new THREE.Matrix4();
  private lookAtPosition = new THREE.Vector3(0, 0, -1);
  private clipPlane = new THREE.Vector4();
  private view = new THREE.Vector3();
  private target = new THREE.Vector3();
  private q = new THREE.Vector4();
  private textureMatrix = new THREE.Matrix4();

  constructor(opts: WaterOptions) {
    this.renderTarget = new THREE.WebGLRenderTarget(512, 320, {
      type: THREE.HalfFloatType,
      depthBuffer: true,
    });
    this.renderTarget.texture.name = "lakeReflection";
    this.material = new THREE.ShaderMaterial({
      uniforms: {
        tDiffuse: { value: this.renderTarget.texture },
        tNormal: { value: opts.normalMap },
        uTextureMatrix: { value: this.textureMatrix },
        uTime: { value: 0 },
        uMoonDir: { value: new THREE.Vector3(-98, 76, -142).normalize() },
        uMoonColor: { value: new THREE.Color(0.75, 0.86, 1.15) },
        uDeepColor: { value: new THREE.Color(0.022, 0.055, 0.085) },
        uShallowColor: { value: new THREE.Color(0.042, 0.095, 0.135) },
        uReflTint: { value: new THREE.Color(0.88, 0.94, 1.05) },
        uFogColor: { value: opts.fogColor },
        uFogDensity: { value: opts.fogDensity },
        uDistort: { value: 0.019 },
        uWaveStrength: { value: 0.26 },
      },
      vertexShader: WATER_VERT,
      fragmentShader: WATER_FRAG,
    });
    this.mesh = new THREE.Mesh(opts.geometry, this.material);
    this.mesh.name = "lakeWater";
    this.mesh.position.set(LAKE_CX, WATER_LEVEL_Y, LAKE_CZ);
    this.mesh.matrixAutoUpdate = true;
    this.mesh.onBeforeRender = (
      renderer: THREE.WebGLRenderer,
      scene: THREE.Scene,
      camera: THREE.Camera
    ) => this.updateReflection(renderer, scene, camera);
  }

  setSize(w: number, h: number): void {
    const rw = Math.max(2, Math.floor(w));
    const rh = Math.max(2, Math.floor(h));
    this.renderTarget.setSize(rw, rh);
  }

  private updateReflection(
    renderer: THREE.WebGLRenderer,
    scene: THREE.Scene,
    camera: THREE.Camera
  ): void {
    const cam = camera as THREE.PerspectiveCamera;
    this.worldPos.setFromMatrixPosition(this.mesh.matrixWorld);
    this.cameraWorldPos.setFromMatrixPosition(cam.matrixWorld);
    this.rotationMatrix.extractRotation(this.mesh.matrixWorld);
    this.normal.set(0, 0, 1).applyMatrix4(this.rotationMatrix);
    this.view.subVectors(this.worldPos, this.cameraWorldPos);
    if (this.view.dot(this.normal) > 0) return; // camera below the water plane

    this.view.reflect(this.normal).negate().add(this.worldPos);
    this.rotationMatrix.extractRotation(cam.matrixWorld);
    this.lookAtPosition.set(0, 0, -1).applyMatrix4(this.rotationMatrix).add(this.cameraWorldPos);
    this.target.subVectors(this.worldPos, this.lookAtPosition);
    this.target.reflect(this.normal).negate().add(this.worldPos);

    this.virtualCamera.position.copy(this.view);
    this.virtualCamera.up.set(0, 1, 0).applyMatrix4(this.rotationMatrix).reflect(this.normal);
    this.virtualCamera.lookAt(this.target);
    this.virtualCamera.far = cam.far;
    this.virtualCamera.updateMatrixWorld();
    this.virtualCamera.projectionMatrix.copy(cam.projectionMatrix);

    this.textureMatrix.set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1);
    this.textureMatrix.multiply(this.virtualCamera.projectionMatrix);
    this.textureMatrix.multiply(this.virtualCamera.matrixWorldInverse);
    this.textureMatrix.multiply(this.mesh.matrixWorld);

    // oblique near clip plane at the water surface
    this.reflectorPlane.setFromNormalAndCoplanarPoint(this.normal, this.worldPos);
    this.reflectorPlane.applyMatrix4(this.virtualCamera.matrixWorldInverse);
    this.clipPlane.set(
      this.reflectorPlane.normal.x,
      this.reflectorPlane.normal.y,
      this.reflectorPlane.normal.z,
      this.reflectorPlane.constant
    );
    const pm = this.virtualCamera.projectionMatrix;
    const q = this.q;
    q.x = (Math.sign(this.clipPlane.x) + pm.elements[8]) / pm.elements[0];
    q.y = (Math.sign(this.clipPlane.y) + pm.elements[9]) / pm.elements[5];
    q.z = -1;
    q.w = (1 + pm.elements[10]) / pm.elements[14];
    this.clipPlane.multiplyScalar(2 / this.clipPlane.dot(q));
    pm.elements[2] = this.clipPlane.x;
    pm.elements[6] = this.clipPlane.y;
    pm.elements[10] = this.clipPlane.z + 1 - 0.003;
    pm.elements[14] = this.clipPlane.w;

    this.mesh.visible = false;
    const currentRT = renderer.getRenderTarget();
    const prevShadow = renderer.shadowMap.autoUpdate;
    renderer.shadowMap.autoUpdate = false;
    renderer.setRenderTarget(this.renderTarget);
    renderer.state.buffers.depth.setMask(true);
    if (renderer.autoClear === false) renderer.clear();
    renderer.render(scene, this.virtualCamera);
    renderer.shadowMap.autoUpdate = prevShadow;
    renderer.setRenderTarget(currentRT);
    this.mesh.visible = true;
  }
}

/* ========================================================================== */
/* 7. Snow-kissed shoreline boulders and far-bank pines                       */
/* ========================================================================== */

interface Placement {
  pos: THREE.Vector3;
  rotY: number;
  scale: number;
}

function addInstancedFromModel(
  proto: THREE.Object3D,
  placements: Placement[],
  parent: THREE.Object3D,
  adjust?: (mat: THREE.MeshStandardMaterial) => void
): void {
  if (placements.length === 0) return;
  proto.updateMatrixWorld(true);
  const buckets: Array<{ geo: THREE.BufferGeometry; mat: THREE.Material; local: THREE.Matrix4 }> = [];
  proto.traverse((o) => {
    const m = o as THREE.Mesh;
    if (!m.isMesh || !m.geometry) return;
    const mat = m.material as THREE.Material;
    buckets.push({ geo: m.geometry, mat, local: m.matrixWorld.clone() });
  });
  if (buckets.length === 0) return;
  const mtx = new THREE.Matrix4();
  const quat = new THREE.Quaternion();
  const scaleV = new THREE.Vector3();
  const euler = new THREE.Euler();
  for (const bucket of buckets) {
    const mat = bucket.mat;
    if (adjust && mat instanceof THREE.MeshStandardMaterial) {
      const clone = mat.clone();
      adjust(clone);
      bucket.mat = clone;
    }
    const inst = new THREE.InstancedMesh(bucket.geo, bucket.mat, placements.length);
    inst.name = "instancedProp";
    inst.castShadow = true;
    inst.receiveShadow = true;
    for (let i = 0; i < placements.length; i++) {
      const p = placements[i];
      euler.set(0, p.rotY, 0);
      quat.setFromEuler(euler);
      scaleV.setScalar(p.scale);
      mtx.compose(p.pos, quat, scaleV);
      const world = new THREE.Matrix4().multiplyMatrices(mtx, bucket.local);
      inst.setMatrixAt(i, world);
    }
    inst.instanceMatrix.needsUpdate = true;
    parent.add(inst);
  }
}

function buildShoreline(assets: AssetBundle, parent: THREE.Group): void {
  const rng = mulberry32(0x5a0a11);
  const rockProto = assets.spawnProp("boulder_01");
  const pebbleProto = assets.spawnProp("rock_07");
  const pineProto = assets.spawnProp("snow_pine_tree_01");

  const boulderSpots: Placement[] = [];
  const pebbleSpots: Placement[] = [];
  const capSpots: Placement[] = [];
  for (let i = 0; i < 46; i++) {
    const ang = (i / 46) * Math.PI * 2 + (rng() - 0.5) * 0.16;
    const shoreR = shorelineRadius(ang);
    const r = shoreR + (rng() - 0.5) * 9;
    const x = LAKE_CX + Math.cos(ang) * r;
    const z = LAKE_CZ + Math.sin(ang) * r;
    const y = queryTerrainHeight(x, z);
    if (y < -2.2 || y > 3.4) continue;
    const scale = 0.8 + rng() * 1.35;
    const p: Placement = {
      pos: new THREE.Vector3(x, y - 0.28 * scale, z),
      rotY: rng() * Math.PI * 2,
      scale,
    };
    if (rng() < 0.58) {
      boulderSpots.push(p);
      capSpots.push({
        pos: new THREE.Vector3(x, y - 0.28 * scale + 0.95 * scale, z),
        rotY: rng() * Math.PI * 2,
        scale: scale * (0.62 + rng() * 0.3),
      });
    } else {
      pebbleSpots.push(p);
    }
  }

  const frost = (m: THREE.MeshStandardMaterial): void => {
    m.color.lerp(new THREE.Color(0.78, 0.86, 0.98), 0.42);
    m.roughness = 0.88;
    m.envMapIntensity = 0.8;
  };
  if (rockProto) addInstancedFromModel(rockProto, boulderSpots, parent, frost);
  if (pebbleProto) addInstancedFromModel(pebbleProto, pebbleSpots, parent, frost);

  // Snow caps: flattened low-poly mounds sitting on the boulders.
  if (capSpots.length > 0) {
    const capGeo = new THREE.IcosahedronGeometry(1, 1);
    const capMat = new THREE.MeshStandardMaterial({
      color: 0xdfe9f6,
      roughness: 0.94,
      metalness: 0,
      envMapIntensity: 0.5,
      flatShading: true,
    });
    const caps = new THREE.InstancedMesh(capGeo, capMat, capSpots.length);
    caps.name = "shoreSnowCaps";
    caps.castShadow = true;
    caps.receiveShadow = true;
    const mtx = new THREE.Matrix4();
    const quat = new THREE.Quaternion();
    const eul = new THREE.Euler();
    const scl = new THREE.Vector3();
    capSpots.forEach((p, i) => {
      eul.set(0, p.rotY, 0);
      quat.setFromEuler(eul);
      scl.set(p.scale, p.scale * 0.34, p.scale);
      mtx.compose(p.pos, quat, scl);
      caps.setMatrixAt(i, mtx);
    });
    caps.instanceMatrix.needsUpdate = true;
    parent.add(caps);
  }

  // A handful of snow pines on the far banks and the bluff slopes.
  const pineSpots: Placement[] = [];
  let attempts = 0;
  while (pineSpots.length < 20 && attempts < 400) {
    attempts++;
    const ang = rng() * Math.PI * 2;
    const r = 118 + rng() * 42;
    const x = LAKE_CX + Math.cos(ang) * r;
    const z = LAKE_CZ + Math.sin(ang) * r;
    const y = queryTerrainHeight(x, z);
    if (y < 2.4 || y > 26) continue;
    // keep the viaduct deck corridor clear
    const arcDist = Math.abs(Math.hypot(x, z - 16) - VIADUCT_RADIUS);
    if (arcDist < 12) continue;
    pineSpots.push({
      pos: new THREE.Vector3(x, y - 0.25, z),
      rotY: rng() * Math.PI * 2,
      scale: 0.75 + rng() * 0.7,
    });
  }
  if (pineProto) addInstancedFromModel(pineProto, pineSpots, parent);
}

/* ========================================================================== */
/* 8. Fireworks: deterministic burst particles + formation morphs            */
/* ========================================================================== */

const BURST_VERT = /* glsl */ `
uniform float uTime;
uniform float uPointScale;
attribute vec3 aLaunch;
attribute vec3 aCenter;
attribute vec3 aVel;
attribute vec3 aColor;
attribute float aT0;
attribute float aRise;
attribute float aLife;
attribute float aSize;
attribute float aSeed;
attribute float aStyle;
attribute float aGravity;
attribute float aDrag;
varying vec3 vColor;
varying float vAlpha;

void main() {
  float age = uTime - aT0;
  vec3 p = aLaunch;
  float alpha = 0.0;
  float size = aSize;
  vec3 col = aColor;

  if (age > 0.0 && age < aRise) {
    float k = age / aRise;
    float e = k * k * (3.0 - 2.0 * k);
    p = mix(aLaunch, aCenter, e);
    p.x += sin(k * 18.0 + aSeed) * 0.25;
    p.z += cos(k * 15.0 + aSeed) * 0.25;
    // Only a small subset of particles forms the visible rocket; otherwise the
    // whole burst stack coincides during ascent and blooms into a white ball.
    float rocketMask = step(aSeed, 4.5);
    alpha = (1.0 - k * 0.5) * rocketMask * 0.9;
    size = aSize * 0.55 * (0.6 + 0.4 * rocketMask);
    col = vec3(1.0, 0.94, 0.82) * 1.35;
  } else if (age >= aRise) {
    float ba = age - aRise;
    float lk = ba / aLife;
    if (lk < 1.0) {
      float e = exp(-aDrag * ba);
      p = aCenter + aVel * (1.0 - e) / aDrag;
      p.y -= aGravity * ba * ba * 0.5;
      float fade = pow(1.0 - lk, 1.35);
      float flick = 0.72 + 0.28 * sin(ba * 44.0 + aSeed * 61.0);
      float crackle = (aStyle > 2.5) ? (0.45 + 0.55 * step(0.45, sin(ba * 61.0 + aSeed * 97.0))) : 1.0;
      alpha = fade * flick * crackle * 0.7;
      size = aSize * (0.85 + 0.55 * lk);
      col = aColor * mix(0.85, 0.32, lk);
    }
  }

  vColor = col;
  vAlpha = alpha;
  if (alpha <= 0.001) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    return;
  }
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  gl_PointSize = size * uPointScale / max(1.0, -mv.z);
  gl_Position = projectionMatrix * mv;
}
`;

const POINT_FRAG = /* glsl */ `
varying vec3 vColor;
varying float vAlpha;
void main() {
  vec2 d = gl_PointCoord - 0.5;
  float r2 = dot(d, d) * 4.0;
  if (r2 > 1.0 || vAlpha <= 0.001) discard;
  float core = exp(-r2 * 10.0);
  float halo = exp(-r2 * 3.0) * 0.22;
  float a = (core + halo) * vAlpha;
  gl_FragColor = vec4(vColor * (0.82 + 1.35 * core), a);
}
`;

const BURST_FRAG = /* glsl */ `
varying vec3 vColor;
varying float vAlpha;
void main() {
  vec2 d = gl_PointCoord - 0.5;
  float r2 = dot(d, d) * 4.0;
  if (r2 > 1.0 || vAlpha <= 0.001) discard;
  float core = exp(-r2 * 16.0);
  float halo = exp(-r2 * 4.0) * 0.08;
  float a = (core + halo) * vAlpha;
  gl_FragColor = vec4(vColor * (0.65 + 1.0 * core), a);
}
`;

const FORMATION_VERT = /* glsl */ `
uniform float uTime;
uniform float uPointScale;
uniform float uShowStart;
uniform float uShowEnd;
uniform float uMorphStart;
uniform float uMorphEnd;
uniform float uFlyIn;
uniform float uSpin;
uniform float uBrightness;
uniform vec3 uCenter;
uniform vec3 uFormFrom;
attribute vec3 aPosA;
attribute vec3 aPosB;
attribute vec3 aColor;
attribute float aSeed;
attribute float aSize;
varying vec3 vColor;
varying float vAlpha;

mat3 rotY(float a) {
  float c = cos(a);
  float s = sin(a);
  return mat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c);
}

void main() {
  float tIn = smoothstep(uShowStart, uShowStart + uFlyIn, uTime);
  float tOut = 1.0 - smoothstep(uShowEnd - 0.85, uShowEnd, uTime);
  float m = smoothstep(uMorphStart, uMorphEnd, uTime);
  vec3 p = mix(aPosA, aPosB, m);
  p = uCenter + rotY(uTime * uSpin) * (p - uCenter);
  vec3 dir = normalize(p - uFormFrom + vec3(1e-4));
  p = mix(uFormFrom + dir * 78.0, p, tIn);
  float s = aSeed * 6.28318;
  p += vec3(sin(uTime * 1.9 + s), cos(uTime * 1.4 + s * 1.7), sin(uTime * 1.2 + s * 2.1)) * 0.15 * tIn;
  float tw = 0.74 + 0.26 * sin(uTime * 3.6 + aSeed * 37.0);
  vAlpha = tIn * tOut * tw;
  vColor = aColor * uBrightness * (1.0 + 1.2 * smoothstep(0.0, 0.05, tIn) * (1.0 - tIn));
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  if (vAlpha <= 0.002) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    return;
  }
  gl_PointSize = aSize * uPointScale / max(1.0, -mv.z);
  gl_Position = projectionMatrix * mv;
}
`;

interface ShellSpec {
  t: number;
  az: number;
  radius: number;
  height: number;
  style: number;
  count: number;
  size: number;
  speed: number;
  gain: number;
  colorA: [number, number, number];
  colorB: [number, number, number];
}

const GOLD: [number, number, number] = [1.0, 0.58, 0.16];
const GOLD_LIGHT: [number, number, number] = [1.0, 0.82, 0.42];
const VIOLET: [number, number, number] = [0.52, 0.34, 1.0];
const BLUE: [number, number, number] = [0.24, 0.55, 1.0];
const SILVER: [number, number, number] = [0.58, 0.66, 0.8];
const WHITE: [number, number, number] = [0.8, 0.77, 0.7];

function buildShellSpecs(): ShellSpec[] {
  const s = (
    t: number,
    az: number,
    radius: number,
    height: number,
    style: number,
    count: number,
    size: number,
    speed: number,
    a: [number, number, number],
    b: [number, number, number]
  ): ShellSpec => ({ t, az, radius, height, style, count, size, speed, gain: 1, colorA: a, colorB: b });
  const shells = [
    s(30.6, -2.0, 125, 62, 0, 380, 1.05, 24, SILVER, WHITE),
    s(31.4, 0.35, 118, 54, 1, 420, 0.95, 26, VIOLET, BLUE),
    s(32.1, 1.15, 108, 48, 0, 360, 1.0, 22, GOLD, GOLD_LIGHT),
    s(32.8, 2.9, 100, 34, 2, 340, 1.0, 18, SILVER, BLUE),
    s(33.6, -1.0, 128, 66, 3, 380, 0.95, 25, GOLD, GOLD_LIGHT),
    s(34.4, 1.85, 104, 44, 0, 360, 1.0, 22, VIOLET, BLUE),
    s(35.2, -2.4, 116, 58, 1, 400, 0.9, 24, SILVER, WHITE),
    s(36.0, 2.3, 120, 50, 0, 380, 1.05, 23, GOLD, GOLD_LIGHT),
    s(36.8, 0.0, 112, 60, 2, 340, 1.0, 21, VIOLET, BLUE),
    s(37.6, -1.57, 122, 72, 3, 400, 0.95, 27, SILVER, WHITE),
    s(38.4, 0.5, 108, 46, 0, 360, 1.0, 22, GOLD, GOLD_LIGHT),
    s(39.2, 2.7, 120, 56, 1, 400, 0.95, 25, VIOLET, BLUE),
    s(39.8, 1.57, 100, 60, 0, 340, 1.0, 21, SILVER, WHITE),
    // Finale: launches are timed so every burst lands *before* the 46 s mark
    // (rocket rise is 1.05-1.6 s) and 4-6 shells stay blooming at once.
    s(40.4, 2.9, 115, 82, 0, 420, 1.0, 23, GOLD, GOLD_LIGHT),
    s(41.0, 0.35, 110, 96, 1, 440, 1.0, 26, VIOLET, BLUE),
    s(41.6, -1.57, 88, 108, 0, 480, 1.15, 28, SILVER, WHITE),
    s(42.2, 2.3, 112, 88, 3, 420, 1.0, 24, GOLD, GOLD_LIGHT),
    s(42.8, -0.5, 118, 112, 1, 440, 1.05, 27, VIOLET, BLUE),
    s(43.3, 0.9, 100, 92, 2, 400, 1.0, 22, SILVER, WHITE),
    s(43.8, -1.57, 85, 122, 0, 540, 1.2, 30, GOLD, GOLD_LIGHT),
    s(44.2, -2.6, 95, 100, 3, 420, 1.0, 24, VIOLET, BLUE),
    s(44.45, 0.2, 90, 110, 0, 400, 1.0, 23, SILVER, WHITE),
  ];
  // Wide finale frames sit 250-350 m away: give the closing shells larger,
  // hotter sparks so 4-5 golden / violet-blue / silver bursts stay legible.
  for (const shell of shells) {
    if (shell.t >= 40) {
      shell.gain = 2.3;
      shell.size *= 1.7;
    }
  }
  return shells;
}

class FireworkBursts {
  readonly points: THREE.Points;
  readonly material: THREE.ShaderMaterial;
  private geometry: THREE.BufferGeometry;

  constructor(specs: ShellSpec[]) {
    const rng = mulberry32(0xf1ea20);
    let total = 0;
    for (const s of specs) total += s.count;

    const pos = new Float32Array(total * 3);
    const launch = new Float32Array(total * 3);
    const center = new Float32Array(total * 3);
    const vel = new Float32Array(total * 3);
    const col = new Float32Array(total * 3);
    const t0 = new Float32Array(total);
    const rise = new Float32Array(total);
    const life = new Float32Array(total);
    const size = new Float32Array(total);
    const seed = new Float32Array(total);
    const style = new Float32Array(total);
    const grav = new Float32Array(total);
    const drag = new Float32Array(total);

    let i = 0;
    for (const spec of specs) {
      const bx = LAKE_CX + Math.cos(spec.az) * spec.radius;
      const bz = LAKE_CZ + Math.sin(spec.az) * spec.radius;
      const gy = Math.max(queryTerrainHeight(bx, bz), WATER_LEVEL_Y) + 0.8;
      const launchX = bx + (rng() - 0.5) * 9;
      const launchZ = bz + (rng() - 0.5) * 9;
      const centerX = bx + (rng() - 0.5) * 6;
      const centerY = spec.height;
      const centerZ = bz + (rng() - 0.5) * 6;
      const riseTime = 1.05 + rng() * 0.55;

      // ring shells pick a random plane normal
      let nX = 0;
      let nY = 1;
      let nZ = 0;
      if (spec.style === 1) {
        const u = rng() * 2 - 1;
        const phi = rng() * Math.PI * 2;
        const sq = Math.sqrt(1 - u * u);
        nX = sq * Math.cos(phi);
        nY = u;
        nZ = sq * Math.sin(phi);
        if (Math.abs(nY) > 0.85) nY = 0.85;
      }
      let t1x = 1, t1y = 0, t1z = 0;
      let t2x = 0, t2y = 1, t2z = 0;
      if (spec.style === 1) {
        // build an orthonormal basis for the ring plane
        const refX = Math.abs(nY) < 0.9 ? 0 : 1;
        const refY = Math.abs(nY) < 0.9 ? 1 : 0;
        const refZ = 0;
        t1x = refY * nZ - refZ * nY;
        t1y = refZ * nX - refX * nZ;
        t1z = refX * nY - refY * nX;
        const l1 = Math.hypot(t1x, t1y, t1z) || 1;
        t1x /= l1; t1y /= l1; t1z /= l1;
        t2x = nY * t1z - nZ * t1y;
        t2y = nZ * t1x - nX * t1z;
        t2z = nX * t1y - nY * t1x;
      }

      for (let p = 0; p < spec.count; p++) {
        let dx: number;
        let dy: number;
        let dz: number;
        if (spec.style === 1) {
          const a = (p / spec.count) * Math.PI * 2 + (rng() - 0.5) * 0.05;
          dx = t1x * Math.cos(a) + t2x * Math.sin(a);
          dy = t1y * Math.cos(a) + t2y * Math.sin(a);
          dz = t1z * Math.cos(a) + t2z * Math.sin(a);
        } else {
          const u = rng() * 2 - 1;
          const phi = rng() * Math.PI * 2;
          const sq = Math.sqrt(1 - u * u);
          dx = sq * Math.cos(phi);
          dy = u;
          dz = sq * Math.sin(phi);
        }
        const layer = rng();
        const layerSpeed = layer < 0.55 ? 1.0 : 0.6;
        const layerBright = layer < 0.55 ? 1.0 : 0.5;
        const speed = spec.speed * (0.7 + rng() * 0.52) * layerSpeed * 1.12;
        launch[i * 3] = launchX;
        launch[i * 3 + 1] = gy;
        launch[i * 3 + 2] = launchZ;
        center[i * 3] = centerX;
        center[i * 3 + 1] = centerY;
        center[i * 3 + 2] = centerZ;
        vel[i * 3] = dx * speed;
        vel[i * 3 + 1] = dy * speed * (spec.style === 1 ? 1.0 : 0.92);
        vel[i * 3 + 2] = dz * speed;
        const mixT = rng();
        const hot = rng() < 0.18 ? 1.15 : 1.0;
        col[i * 3] = lerp(spec.colorA[0], spec.colorB[0], mixT) * layerBright * hot * spec.gain;
        col[i * 3 + 1] = lerp(spec.colorA[1], spec.colorB[1], mixT) * layerBright * hot * spec.gain;
        col[i * 3 + 2] = lerp(spec.colorA[2], spec.colorB[2], mixT) * layerBright * hot * spec.gain;
        t0[i] = spec.t;
        rise[i] = riseTime;
        life[i] = (spec.style === 2 ? 3.1 : 2.35) + rng() * 1.5;
        size[i] = spec.size * (0.55 + rng() * 0.95) * 0.72;
        seed[i] = rng() * 100;
        style[i] = spec.style;
        grav[i] = spec.style === 2 ? 2.4 + rng() * 1.6 : 0.3 + rng() * 0.55;
        drag[i] = 0.8 + rng() * 0.5;
        i++;
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("aLaunch", new THREE.BufferAttribute(launch, 3));
    geo.setAttribute("aCenter", new THREE.BufferAttribute(center, 3));
    geo.setAttribute("aVel", new THREE.BufferAttribute(vel, 3));
    geo.setAttribute("aColor", new THREE.BufferAttribute(col, 3));
    geo.setAttribute("aT0", new THREE.BufferAttribute(t0, 1));
    geo.setAttribute("aRise", new THREE.BufferAttribute(rise, 1));
    geo.setAttribute("aLife", new THREE.BufferAttribute(life, 1));
    geo.setAttribute("aSize", new THREE.BufferAttribute(size, 1));
    geo.setAttribute("aSeed", new THREE.BufferAttribute(seed, 1));
    geo.setAttribute("aStyle", new THREE.BufferAttribute(style, 1));
    geo.setAttribute("aGravity", new THREE.BufferAttribute(grav, 1));
    geo.setAttribute("aDrag", new THREE.BufferAttribute(drag, 1));
    geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e4);
    this.geometry = geo;

    this.material = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uPointScale: { value: 800 },
      },
      vertexShader: BURST_VERT,
      fragmentShader: BURST_FRAG,
      transparent: true,
      depthWrite: false,
      depthTest: true,
      blending: THREE.AdditiveBlending,
    });
    this.points = new THREE.Points(geo, this.material);
    this.points.name = "fireworkBursts";
    this.points.frustumCulled = false;
    this.points.renderOrder = 5;
  }
}

/* ------------------------- formations (logo + digits) -------------------- */

function buildLogoPositions(center: THREE.Vector3, scale: number, tilt: THREE.Euler): Float32Array {
  const rng = mulberry32(0x1a09);
  const out = new Float32Array(LING_LOGO_POINT_COUNT * 3);
  const q = new THREE.Quaternion().setFromEuler(tilt);
  const v = new THREE.Vector3();
  // center the cloud on its own bounds first
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < LING_LOGO_POINT_COUNT; i++) {
    minX = Math.min(minX, LING_LOGO_POINTS[i * 4]);
    maxX = Math.max(maxX, LING_LOGO_POINTS[i * 4]);
    minY = Math.min(minY, LING_LOGO_POINTS[i * 4 + 1]);
    maxY = Math.max(maxY, LING_LOGO_POINTS[i * 4 + 1]);
  }
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  for (let i = 0; i < LING_LOGO_POINT_COUNT; i++) {
    const nx = LING_LOGO_POINTS[i * 4] - cx;
    const ny = LING_LOGO_POINTS[i * 4 + 1] - cy;
    const depth =
      Math.sin(nx * 2.4 + 0.7) * 1.7 +
      Math.cos(ny * 2.1 - 0.4) * 1.25 +
      (rng() - 0.5) * 0.9;
    v.set(nx * scale, ny * scale, depth).applyQuaternion(q).add(center);
    out[i * 3] = v.x;
    out[i * 3 + 1] = v.y;
    out[i * 3 + 2] = v.z;
  }
  return out;
}

function buildLogoColors(): Float32Array {
  const out = new Float32Array(LING_LOGO_POINT_COUNT * 3);
  const deep = new THREE.Color(0.1, 0.26, 1.0);
  const cyan = new THREE.Color(0.14, 0.8, 1.0);
  const white = new THREE.Color(0.85, 0.95, 1.0);
  const tmp = new THREE.Color();
  for (let i = 0; i < LING_LOGO_POINT_COUNT; i++) {
    const tone = LING_LOGO_POINTS[i * 4 + 2];
    const edge = LING_LOGO_POINTS[i * 4 + 3];
    tmp.copy(deep).lerp(cyan, clamp(tone, 0, 1));
    if (edge > 0.5) tmp.lerp(white, 0.35);
    out[i * 3] = tmp.r;
    out[i * 3 + 1] = tmp.g;
    out[i * 3 + 2] = tmp.b;
  }
  return out;
}

const DIGIT_BITMAPS: Record<string, string[]> = {
  "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
  "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
  "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
  "3": ["11111", "00010", "00100", "00010", "00001", "10001", "01110"],
  "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
  "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
  "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
  "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
  "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
  "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
};

interface DigitData {
  positions: Float32Array;
  count: number;
}

function buildDigitData(
  text: string,
  targetCount: number,
  seed: number,
  center: THREE.Vector3
): DigitData {
  const rng = mulberry32(seed);
  const cells: Array<[number, number]> = [];
  for (let di = 0; di < text.length; di++) {
    const rows = DIGIT_BITMAPS[text[di]] ?? DIGIT_BITMAPS["0"];
    for (let r = 0; r < 7; r++) {
      for (let c = 0; c < 5; c++) {
        if (rows[r][c] === "1") cells.push([di * 6 + c, 6 - r]);
      }
    }
  }
  const gridW = text.length * 6 - 1;
  const gridH = 7;
  const candidates: Array<[number, number]> = [];
  for (const [cx0, cy0] of cells) {
    for (let sy = 0; sy < 4; sy++) {
      for (let sx = 0; sx < 4; sx++) {
        candidates.push([cx0 + (sx + 0.5) / 4, cy0 + (sy + 0.5) / 4]);
      }
    }
  }
  const positions = new Float32Array(targetCount * 3);
  const halfW = 28;
  const halfH = (28 * gridH) / gridW;
  for (let i = 0; i < targetCount; i++) {
    const idx = Math.min(
      candidates.length - 1,
      Math.floor(((i + rng() * 0.92) / targetCount) * candidates.length)
    );
    const [gx, gy] = candidates[idx];
    const nx = (gx / (gridW - 1)) * 2 - 1;
    const ny = (gy / (gridH - 1)) * 2 - 1;
    positions[i * 3] = nx * halfW + (rng() - 0.5) * 0.6 + center.x;
    positions[i * 3 + 1] = ny * halfH + (rng() - 0.5) * 0.6 + center.y;
    positions[i * 3 + 2] = (rng() - 0.5) * 5.0 + center.z;
  }
  return { positions, count: targetCount };
}

interface FormationOptions {
  positionsA: Float32Array;
  positionsB?: Float32Array;
  colors: Float32Array;
  sizes: Float32Array;
  count: number;
  center: THREE.Vector3;
  showStart: number;
  showEnd: number;
  morphStart: number;
  morphEnd: number;
  flyIn: number;
  spin: number;
  brightness: number;
  formFrom: THREE.Vector3;
}

class FireworkFormation {
  readonly points: THREE.Points;
  readonly material: THREE.ShaderMaterial;

  constructor(opts: FormationOptions) {
    const count = opts.count;
    const posB =
      opts.positionsB ?? opts.positionsA;
    const seeds = new Float32Array(count);
    const rng = mulberry32(0x33aa11);
    for (let i = 0; i < count; i++) seeds[i] = rng();
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(count * 3), 3));
    geo.setAttribute("aPosA", new THREE.BufferAttribute(opts.positionsA, 3));
    geo.setAttribute("aPosB", new THREE.BufferAttribute(posB, 3));
    geo.setAttribute("aColor", new THREE.BufferAttribute(opts.colors, 3));
    geo.setAttribute("aSeed", new THREE.BufferAttribute(seeds, 1));
    geo.setAttribute("aSize", new THREE.BufferAttribute(opts.sizes, 1));
    geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e4);

    this.material = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uPointScale: { value: 800 },
        uShowStart: { value: opts.showStart },
        uShowEnd: { value: opts.showEnd },
        uMorphStart: { value: opts.morphStart },
        uMorphEnd: { value: opts.morphEnd },
        uFlyIn: { value: opts.flyIn },
        uSpin: { value: opts.spin },
        uBrightness: { value: opts.brightness },
        uCenter: { value: opts.center.clone() },
        uFormFrom: { value: opts.formFrom.clone() },
      },
      vertexShader: FORMATION_VERT,
      fragmentShader: POINT_FRAG,
      transparent: true,
      depthWrite: false,
      depthTest: true,
      blending: THREE.AdditiveBlending,
    });
    this.points = new THREE.Points(geo, this.material);
    this.points.name = "fireworkFormation";
    this.points.frustumCulled = false;
    this.points.renderOrder = 6;
  }
}

/* ========================================================================== */
/* 9. Night grade pass                                                        */
/* ========================================================================== */

const GradeShader = {
  uniforms: {
    tDiffuse: { value: null as THREE.Texture | null },
    uVignette: { value: 0.62 },
    uGrain: { value: 0.006 },
    uTime: { value: 0 },
    uMidnight: { value: 0 },
  },
  vertexShader: /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`,
  fragmentShader: /* glsl */ `
uniform sampler2D tDiffuse;
uniform float uVignette;
uniform float uGrain;
uniform float uTime;
uniform float uMidnight;
varying vec2 vUv;

float ghash(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

void main() {
  vec4 c = texture2D(tDiffuse, vUv);
  vec2 d = vUv - 0.5;
  float vig = 1.0 - uVignette * smoothstep(0.16, 0.78, length(d) * 1.18);
  c.rgb *= vig;
  c.rgb = mix(c.rgb, c.rgb * vec3(0.93, 0.98, 1.07), 0.4);
  c.rgb *= mix(1.0, 0.94, uMidnight);
  float g = ghash(vUv * 1024.0 + fract(uTime * 13.0) * 171.0) - 0.5;
  c.rgb += g * uGrain;
  gl_FragColor = c;
}
`,
};

/* ========================================================================== */
/* 10. Environment assembly                                                   */
/* ========================================================================== */

export interface EnvironmentContext {
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  renderer: THREE.WebGLRenderer;
  assets: AssetBundle;
}

export function createEnvironmentAndSky(ctx: EnvironmentContext): EnvironmentHandle {
  const { scene, camera, renderer, assets } = ctx;
  const group = new THREE.Group();
  group.name = "environmentSky";

  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMappingExposure = 1.06;

  const fogColor = new THREE.Color(0x0a1424);
  const fogDensity = 0.0021;
  scene.fog = new THREE.FogExp2(fogColor, fogDensity);

  /* ---------------- terrain ---------------- */
  const terrain = buildTerrain(assets);
  group.add(terrain);

  /* ---------------- sky dome ---------------- */
  const moonPos = SITE_PLAN.fullMoonCenter.clone();
  const moonDir = moonPos.clone().normalize();
  const skyMat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uMoonDir: { value: moonDir },
      uZenith: { value: new THREE.Color(0.006, 0.011, 0.03) },
      uHorizon: { value: new THREE.Color(0.03, 0.05, 0.095) },
      uMoonGlow: { value: new THREE.Color(0.5, 0.64, 1.0) },
      uMidnight: { value: 0 },
    },
    vertexShader: SKY_VERT,
    fragmentShader: SKY_FRAG,
    side: THREE.BackSide,
    depthWrite: false,
    depthTest: true,
    fog: false,
  });
  const skyDome = new THREE.Mesh(new THREE.SphereGeometry(900, 64, 32), skyMat);
  skyDome.name = "skyDome";
  skyDome.renderOrder = -10;
  skyDome.frustumCulled = false;
  group.add(skyDome);

  // Bake a cool, seamless night environment from our own sky dome for PBR IBL
  // (the pre-staged outdoor HDRI is a warm dusk panorama that would tint the
  // snow brown, so it is deliberately not used as the scene environment).
  {
    const envRT = new THREE.WebGLCubeRenderTarget(256, { type: THREE.HalfFloatType });
    const envCam = new THREE.CubeCamera(2, 2000, envRT);
    const envScene = new THREE.Scene();
    const envSky = new THREE.Mesh(new THREE.SphereGeometry(900, 48, 24), skyMat);
    envScene.add(envSky);
    envCam.position.set(LAKE_CX, 42, LAKE_CZ);
    envCam.update(renderer, envScene);
    scene.environment = envRT.texture;
    scene.environmentIntensity = 1.25;
    envSky.geometry.dispose();
  }

  /* ---------------- full moon ---------------- */
  const moonGroup = new THREE.Group();
  moonGroup.position.copy(moonPos);
  const moonMat = new THREE.MeshBasicMaterial({
    map: makeMoonTexture(),
    color: new THREE.Color().setRGB(2.3, 2.42, 2.7),
    fog: false,
    toneMapped: false,
  });
  const moonMesh = new THREE.Mesh(new THREE.SphereGeometry(9, 48, 32), moonMat);
  moonMesh.name = "fullMoon";
  moonGroup.add(moonMesh);
  const haloMat = new THREE.SpriteMaterial({
    map: makeGlowTexture("rgba(235,244,255,0.95)", "rgba(170,200,255,0.42)"),
    color: new THREE.Color().setRGB(0.75, 0.9, 1.35),
    transparent: true,
    opacity: 0.5,
    depthWrite: false,
    depthTest: true,
    blending: THREE.AdditiveBlending,
    fog: false,
  });
  const moonHalo = new THREE.Sprite(haloMat);
  moonHalo.name = "moonHalo";
  moonHalo.scale.set(48, 48, 1);
  moonHalo.position.set(0, 0, 0);
  moonHalo.renderOrder = 2;
  moonGroup.add(moonHalo);
  group.add(moonGroup);

  /* ---------------- moonlight ---------------- */
  const moonLight = new THREE.DirectionalLight(0xbcd3ff, 1.72);
  moonLight.name = "moonlight";
  moonLight.position.copy(moonPos);
  moonLight.target.position.set(LAKE_CX, 0, LAKE_CZ);
  moonLight.castShadow = true;
  moonLight.shadow.mapSize.set(2048, 2048);
  moonLight.shadow.camera.left = -270;
  moonLight.shadow.camera.right = 270;
  moonLight.shadow.camera.top = 270;
  moonLight.shadow.camera.bottom = -270;
  moonLight.shadow.camera.near = 1;
  moonLight.shadow.camera.far = 640;
  moonLight.shadow.bias = -0.0006;
  moonLight.shadow.normalBias = 0.55;
  moonLight.shadow.radius = 2.5;
  group.add(moonLight);
  group.add(moonLight.target);

  const hemi = new THREE.HemisphereLight(0x3b5682, 0x0e131c, 0.6);
  hemi.name = "nightAmbient";
  group.add(hemi);
  const fill = new THREE.DirectionalLight(0x476ea8, 0.22);
  fill.name = "southFill";
  fill.position.set(60, 40, 170);
  group.add(fill);

  /* ---------------- lake ---------------- */
  const waterNormal = assets.loadTexture("./assets/textures/waternormals.jpg", { srgb: false });
  const waterGeo = new THREE.CircleGeometry(300, 112);
  waterGeo.rotateX(-Math.PI / 2);
  const lake = new LakeWater({
    geometry: waterGeo,
    normalMap: waterNormal,
    fogColor,
    fogDensity,
  });
  group.add(lake.mesh);

  /* ---------------- shoreline ---------------- */
  const shoreGroup = new THREE.Group();
  shoreGroup.name = "shoreline";
  buildShoreline(assets, shoreGroup);
  group.add(shoreGroup);

  /* ---------------- fireworks ---------------- */
  const fireworkGroup = new THREE.Group();
  fireworkGroup.name = "pyrotechnics";
  const bursts = new FireworkBursts(buildShellSpecs());
  fireworkGroup.add(bursts.points);

  const logoCenter = SITE_PLAN.brandFireworkCenter.clone();
  const logoColors = buildLogoColors();
  const logoSizes = new Float32Array(LING_LOGO_POINT_COUNT);
  for (let i = 0; i < LING_LOGO_POINT_COUNT; i++) logoSizes[i] = 0.58 + (i % 5) * 0.065;
  const logoMain = new FireworkFormation({
    positionsA: buildLogoPositions(logoCenter, 16.5, new THREE.Euler(0.2, 0.45, -0.34, "XYZ")),
    colors: logoColors,
    sizes: logoSizes,
    count: LING_LOGO_POINT_COUNT,
    center: logoCenter,
    showStart: 33.2,
    showEnd: 37.9,
    morphStart: 1e9,
    morphEnd: 1e9 + 1,
    flyIn: 1.35,
    spin: 0.055,
    brightness: 1.22,
    formFrom: logoCenter.clone().add(new THREE.Vector3(0, -26, 0)),
  });
  fireworkGroup.add(logoMain.points);

  const echoCenter = new THREE.Vector3(-72, 50, -128);
  const echoLogo = new FireworkFormation({
    positionsA: buildLogoPositions(echoCenter, 10.5, new THREE.Euler(0.26, -0.5, 0.3, "XYZ")),
    colors: logoColors,
    sizes: logoSizes,
    count: LING_LOGO_POINT_COUNT,
    center: echoCenter,
    showStart: 43.4,
    showEnd: TOUR_DURATION_SEC + 1.0,
    morphStart: 1e9,
    morphEnd: 1e9 + 1,
    flyIn: 1.0,
    spin: -0.075,
    brightness: 0.82,
    formFrom: echoCenter.clone().add(new THREE.Vector3(0, -18, 0)),
  });
  fireworkGroup.add(echoLogo.points);

  // High above the viaduct deck (15 m) and the 30-70 m mountain ridge so the
  // year morph reads as a sky event instead of projecting onto the lake.
  const yearCenter = new THREE.Vector3(
    SITE_PLAN.finaleYearCenter.x,
    104,
    SITE_PLAN.finaleYearCenter.z
  );
  const DIGIT_COUNT = 1500;
  const digitsA = buildDigitData("2026", DIGIT_COUNT, 0x2026, yearCenter);
  const digitsB = buildDigitData("2027", DIGIT_COUNT, 0x2027, yearCenter);
  const digitColors = new Float32Array(DIGIT_COUNT * 3);
  const digitSizes = new Float32Array(DIGIT_COUNT);
  {
    const gold = new THREE.Color(0.95, 0.52, 0.12);
    const white = new THREE.Color(1.0, 0.94, 0.76);
    const tmp = new THREE.Color();
    for (let i = 0; i < DIGIT_COUNT; i++) {
      const t = clamp((digitsA.positions[i * 3 + 1] - yearCenter.y) / 9.5, 0, 1);
      tmp.copy(gold).lerp(white, 0.14 + 0.44 * t);
      digitColors[i * 3] = tmp.r;
      digitColors[i * 3 + 1] = tmp.g;
      digitColors[i * 3 + 2] = tmp.b;
      digitSizes[i] = 1.0 + (i % 5) * 0.08;
    }
  }
  const yearDigits = new FireworkFormation({
    positionsA: digitsA.positions,
    positionsB: digitsB.positions,
    colors: digitColors,
    sizes: digitSizes,
    count: DIGIT_COUNT,
    center: yearCenter,
    showStart: 38.9,
    showEnd: TOUR_DURATION_SEC + 2.0,
    morphStart: 41.35,
    morphEnd: 42.55,
    flyIn: 1.25,
    spin: 0,
    brightness: 1.22,
    formFrom: yearCenter.clone().add(new THREE.Vector3(0, -20, 0)),
  });
  fireworkGroup.add(yearDigits.points);
  group.add(fireworkGroup);

  /* ---------------- post processing ---------------- */
  const sizeV2 = new THREE.Vector2();
  renderer.getSize(sizeV2);
  const composer = new EffectComposer(renderer);
  composer.renderTarget1.samples = 4;
  composer.renderTarget2.samples = 4;

  const renderPass = new RenderPass(scene, camera);
  composer.addPass(renderPass);

  const gtao = new GTAOPass(scene, camera, sizeV2.x, sizeV2.y);
  gtao.output = GTAOPass.OUTPUT.Default;
  gtao.blendIntensity = 0.95;
  gtao.updateGtaoMaterial({
    radius: 1.15,
    distanceExponent: 1.6,
    thickness: 1.0,
    distanceFallOff: 1.0,
    scale: 1.0,
    samples: 16,
  });
  gtao.updatePdMaterial({
    lumaPhi: 10,
    depthPhi: 2,
    normalPhi: 3,
    radius: 4,
    radiusExponent: 2,
    rings: 2,
    samples: 16,
  });
  const gtaoSetSize = gtao.setSize.bind(gtao);
  gtao.setSize = (w: number, h: number): void => {
    gtaoSetSize(Math.max(2, Math.floor(w * 0.6)), Math.max(2, Math.floor(h * 0.6)));
  };
  gtao.setSize(sizeV2.x, sizeV2.y);

  // Hide non-opaque / non-contributing objects in the AO depth + normal pass.
  const gtaoRender = gtao.render.bind(gtao);
  gtao.render = (
    r: THREE.WebGLRenderer,
    writeBuffer: THREE.WebGLRenderTarget,
    readBuffer: THREE.WebGLRenderTarget,
    deltaTime: number,
    maskActive: boolean
  ): void => {
    pushAoExclusions();
    try {
      gtaoRender(r, writeBuffer, readBuffer, deltaTime, maskActive);
    } finally {
      popAoExclusions();
    }
  };
  composer.addPass(gtao);

  const bloom = new UnrealBloomPass(new THREE.Vector2(sizeV2.x, sizeV2.y), 0.34, 0.22, 0.92);
  const bloomSetSize = bloom.setSize.bind(bloom);
  bloom.setSize = (w: number, h: number): void => {
    bloomSetSize(Math.max(2, Math.floor(w * 0.5)), Math.max(2, Math.floor(h * 0.5)));
  };
  bloom.setSize(sizeV2.x, sizeV2.y);
  composer.addPass(bloom);

  const gradePass = new ShaderPass(GradeShader);
  composer.addPass(gradePass);
  composer.addPass(new OutputPass());

  /* ---------------- AO exclusion bookkeeping ---------------- */
  let aoObjects: THREE.Object3D[] = [];
  const aoSaved: boolean[] = [];
  let aoFrame = 0;

  function refreshAoList(): void {
    aoObjects = [];
    scene.traverse((o) => {
      if (o === skyDome || o === lake.mesh || o === moonMesh || o === moonHalo) {
        aoObjects.push(o);
        return;
      }
      if ((o as THREE.Points).isPoints || (o as THREE.Sprite).isSprite) {
        aoObjects.push(o);
        return;
      }
      const mesh = o as THREE.Mesh;
      if (mesh.isMesh) {
        const m = mesh.material;
        const mats = Array.isArray(m) ? m : [m];
        if (mats.some((mm) => mm && (mm as THREE.Material).transparent)) aoObjects.push(o);
      }
    });
  }

  function pushAoExclusions(): void {
    aoSaved.length = 0;
    for (let i = 0; i < aoObjects.length; i++) {
      aoSaved.push(aoObjects[i].visible);
      aoObjects[i].visible = false;
    }
  }

  function popAoExclusions(): void {
    for (let i = 0; i < aoObjects.length; i++) aoObjects[i].visible = aoSaved[i];
  }

  /* ---------------- handle ---------------- */
  const dbSize = new THREE.Vector2();

  const handle: EnvironmentHandle = {
    group,
    renderFrame: () => {
      renderer.getDrawingBufferSize(dbSize);
      const pointScale = 0.5 * camera.projectionMatrix.elements[5] * dbSize.y;
      bursts.material.uniforms.uPointScale.value = pointScale;
      logoMain.material.uniforms.uPointScale.value = pointScale;
      echoLogo.material.uniforms.uPointScale.value = pointScale;
      yearDigits.material.uniforms.uPointScale.value = pointScale;
      if (aoFrame % 180 === 0) refreshAoList();
      aoFrame++;
      composer.render();
      // The moon and every caster are static: freeze the shadow map after warm-up.
      if (aoFrame > 3) renderer.shadowMap.autoUpdate = false;
    },
    resize: (w: number, h: number) => {
      composer.setSize(w, h);
      renderer.getDrawingBufferSize(dbSize);
      lake.setSize(dbSize.x * 0.5, dbSize.y * 0.5);
    },
    update: (timeSec: number, midnightBlend: number, cameraPos: THREE.Vector3) => {
      skyMat.uniforms.uTime.value = timeSec;
      skyMat.uniforms.uMidnight.value = midnightBlend;
      // Keep the sky's moon glow locked onto the real moon mesh for any camera.
      skyMat.uniforms.uMoonDir.value.copy(moonPos).sub(cameraPos).normalize();
      lake.material.uniforms.uTime.value = timeSec;
      bursts.material.uniforms.uTime.value = timeSec;
      logoMain.material.uniforms.uTime.value = timeSec;
      echoLogo.material.uniforms.uTime.value = timeSec;
      yearDigits.material.uniforms.uTime.value = timeSec;
      bloom.strength = 0.34 + 0.12 * midnightBlend;
      hemi.intensity = 0.6 - 0.14 * midnightBlend;
      moonLight.intensity = 1.72 - 0.2 * midnightBlend;
      gradePass.uniforms.uMidnight.value = midnightBlend;
      gradePass.uniforms.uTime.value = timeSec;
      gradePass.uniforms.uVignette.value = 0.62 + 0.05 * midnightBlend;
    },
  };

  // Prime the reflection + shadow state on the first frame.
  renderer.shadowMap.autoUpdate = true;
  renderer.shadowMap.needsUpdate = true;
  return handle;
}
