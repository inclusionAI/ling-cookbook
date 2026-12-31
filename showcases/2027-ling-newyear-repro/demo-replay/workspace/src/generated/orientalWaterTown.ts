import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import {
  SITE_PLAN,
  TOUR_DURATION_SEC,
  WATER_LEVEL_Y,
  type AssetBundle,
  type ObstacleVolume,
  type ZoneHandle,
} from "../contracts/tourContract.ts";
import { queryTerrainHeight } from "./environmentAndSky.ts";

/* ============================================================================
   Jiangnan water-town, Leifeng Pagoda and mountain railway
   ----------------------------------------------------------------------------
   All fixed masonry is built in metres against queryTerrainHeight(). Arches are
   genuine open geometry, roofs overlap their wall heads, and every stair has a
   full-depth riser/support down into the lake bed. Dynamic systems are pure
   functions of the tour clock so scrubbing is deterministic.
   ========================================================================== */

const TAU = Math.PI * 2;
const UP = new THREE.Vector3(0, 1, 0);
const TERRACE_Y = 4.75;
const VIADUCT_Y = SITE_PLAN.viaductArc.deckY;

const clamp = (v: number, lo: number, hi: number): number =>
  v < lo ? lo : v > hi ? hi : v;
const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;

function rngFactory(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a += 0x6d2b79f5;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function canvasTexture(
  size: number,
  painter: (ctx: CanvasRenderingContext2D, size: number) => void,
  srgb = true
): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;
  painter(ctx, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = 4;
  return tex;
}

/** Physical-scale XYZ box/triplanar UVs; avoids stretched terrace masonry. */
function applyWorldUV(geometry: THREE.BufferGeometry, scale = 0.38): void {
  const p = geometry.attributes.position as THREE.BufferAttribute;
  const n = geometry.attributes.normal as THREE.BufferAttribute;
  if (!p || !n) return;
  let uv = geometry.attributes.uv as THREE.BufferAttribute | undefined;
  if (!uv) {
    uv = new THREE.BufferAttribute(new Float32Array(p.count * 2), 2);
    geometry.setAttribute("uv", uv);
  }
  for (let i = 0; i < p.count; i++) {
    const ax = Math.abs(n.getX(i));
    const ay = Math.abs(n.getY(i));
    const az = Math.abs(n.getZ(i));
    let u: number;
    let v: number;
    if (ay >= ax && ay >= az) {
      u = p.getX(i) * scale;
      v = p.getZ(i) * scale;
    } else if (ax >= az) {
      u = p.getZ(i) * scale;
      v = p.getY(i) * scale;
    } else {
      u = p.getX(i) * scale;
      v = p.getY(i) * scale;
    }
    uv.setXY(i, u, v);
  }
  uv.needsUpdate = true;
}

function prepareMesh(
  mesh: THREE.Mesh,
  cast = true,
  receive = true
): THREE.Mesh {
  mesh.castShadow = cast;
  mesh.receiveShadow = receive;
  return mesh;
}

function addBox(
  parent: THREE.Object3D,
  material: THREE.Material,
  size: [number, number, number],
  position: [number, number, number],
  name = "stoneBox",
  uvScale = 0.38
): THREE.Mesh {
  const geo = new THREE.BoxGeometry(...size);
  applyWorldUV(geo, uvScale);
  const mesh = prepareMesh(new THREE.Mesh(geo, material));
  mesh.position.set(...position);
  mesh.name = name;
  parent.add(mesh);
  return mesh;
}

function addCylinder(
  parent: THREE.Object3D,
  material: THREE.Material,
  radiusTop: number,
  radiusBottom: number,
  height: number,
  sides: number,
  position: [number, number, number],
  name = "cylinder",
  uvScale = 0.38,
  openEnded = false
): THREE.Mesh {
  const geo = new THREE.CylinderGeometry(
    radiusTop,
    radiusBottom,
    height,
    sides,
    1,
    openEnded
  );
  applyWorldUV(geo, uvScale);
  const mesh = prepareMesh(new THREE.Mesh(geo, material));
  mesh.position.set(...position);
  mesh.name = name;
  parent.add(mesh);
  return mesh;
}

function addSphere(
  parent: THREE.Object3D,
  material: THREE.Material,
  radius: number,
  position: [number, number, number],
  scale: [number, number, number] = [1, 1, 1],
  detail = 12
): THREE.Mesh {
  const mesh = prepareMesh(
    new THREE.Mesh(new THREE.SphereGeometry(radius, detail, Math.max(6, detail / 2)), material)
  );
  mesh.position.set(...position);
  mesh.scale.set(...scale);
  parent.add(mesh);
  return mesh;
}

function addBeam(
  parent: THREE.Object3D,
  material: THREE.Material,
  a: THREE.Vector3,
  b: THREE.Vector3,
  thickness: number,
  name = "beam"
): THREE.Mesh {
  const delta = b.clone().sub(a);
  const length = delta.length();
  const geo = new THREE.BoxGeometry(thickness, length, thickness);
  applyWorldUV(geo, 0.45);
  const mesh = prepareMesh(new THREE.Mesh(geo, material));
  mesh.name = name;
  mesh.position.copy(a).add(b).multiplyScalar(0.5);
  mesh.quaternion.setFromUnitVectors(UP, delta.normalize());
  parent.add(mesh);
  return mesh;
}

function addTube(
  parent: THREE.Object3D,
  material: THREE.Material,
  curve: THREE.Curve<THREE.Vector3>,
  radius: number,
  segments = 16,
  radial = 6
): THREE.Mesh {
  const mesh = prepareMesh(
    new THREE.Mesh(new THREE.TubeGeometry(curve, segments, radius, radial, false), material)
  );
  parent.add(mesh);
  return mesh;
}

class FaceBuilder {
  private positions: number[] = [];

  tri(
    a: [number, number, number],
    b: [number, number, number],
    c: [number, number, number]
  ): void {
    this.positions.push(...a, ...b, ...c);
  }

  quad(
    a: [number, number, number],
    b: [number, number, number],
    c: [number, number, number],
    d: [number, number, number]
  ): void {
    this.tri(a, b, c);
    this.tri(a, c, d);
  }

  build(uvScale = 0.38): THREE.BufferGeometry {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(this.positions, 3));
    geo.computeVertexNormals();
    applyWorldUV(geo, uvScale);
    geo.computeBoundingSphere();
    return geo;
  }
}

/** CCW polygon extruded between two Z planes, with correctly wound sides. */
function extrudePolygonGeometry(
  polygon: Array<[number, number]>,
  z0: number,
  z1: number,
  uvScale = 0.38
): THREE.BufferGeometry {
  const pts = polygon.map(([x, y]) => new THREE.Vector2(x, y));
  if (THREE.ShapeUtils.isClockWise(pts)) pts.reverse();
  const p = pts.map((v) => [v.x, v.y] as [number, number]);
  const b = new FaceBuilder();
  for (let i = 1; i < p.length - 1; i++) {
    const a = p[0];
    const c = p[i];
    const d = p[i + 1];
    b.tri([a[0], a[1], z1], [c[0], c[1], z1], [d[0], d[1], z1]);
    b.tri([a[0], a[1], z0], [d[0], d[1], z0], [c[0], c[1], z0]);
  }
  for (let i = 0; i < p.length; i++) {
    const a = p[i];
    const c = p[(i + 1) % p.length];
    b.quad(
      [a[0], a[1], z0],
      [c[0], c[1], z0],
      [c[0], c[1], z1],
      [a[0], a[1], z1]
    );
  }
  return b.build(uvScale);
}

function makeWoodTexture(): THREE.CanvasTexture {
  const rng = rngFactory(0x7a11);
  return canvasTexture(512, (g, s) => {
    g.fillStyle = "#63351f";
    g.fillRect(0, 0, s, s);
    for (let x = 0; x < s; x += 64) {
      g.fillStyle = x % 128 === 0 ? "rgba(255,185,105,.055)" : "rgba(20,5,0,.07)";
      g.fillRect(x + 2, 0, 60, s);
      g.strokeStyle = "rgba(22,8,3,.55)";
      g.lineWidth = 2;
      g.beginPath();
      g.moveTo(x, 0);
      g.lineTo(x, s);
      g.stroke();
    }
    for (let i = 0; i < 150; i++) {
      const x = rng() * s;
      const y = rng() * s;
      g.strokeStyle = `rgba(30,10,3,${0.05 + rng() * 0.15})`;
      g.lineWidth = 0.6 + rng();
      g.beginPath();
      g.moveTo(x, y);
      g.bezierCurveTo(x + 7, y + 30, x - 6, y + 70, x + 3, y + 120);
      g.stroke();
    }
  });
}

function makePlasterTexture(): THREE.CanvasTexture {
  const rng = rngFactory(0x921c);
  return canvasTexture(256, (g, s) => {
    const img = g.createImageData(s, s);
    for (let i = 0; i < img.data.length; i += 4) {
      const n = 190 + Math.floor((rng() - 0.5) * 24);
      img.data[i] = n + 16;
      img.data[i + 1] = n + 5;
      img.data[i + 2] = n - 13;
      img.data[i + 3] = 255;
    }
    g.putImageData(img, 0, 0);
    for (let i = 0; i < 28; i++) {
      g.fillStyle = `rgba(83,54,30,${rng() * 0.045})`;
      g.beginPath();
      g.ellipse(rng() * s, rng() * s, 8 + rng() * 28, 4 + rng() * 18, rng() * TAU, 0, TAU);
      g.fill();
    }
  });
}

function makeRoofTextures(): { map: THREE.CanvasTexture; bump: THREE.CanvasTexture } {
  const rng = rngFactory(0x1e1f0);
  const map = canvasTexture(512, (g, s) => {
    g.fillStyle = "#a56a2c";
    g.fillRect(0, 0, s, s);
    const row = 42;
    const col = 42;
    for (let y = -row; y < s + row; y += row) {
      const ri = Math.round(y / row);
      for (let x = -col; x < s + col; x += col) {
        const xx = x + (ri % 2) * col * 0.5;
        const v = 150 + Math.floor(rng() * 45);
        g.fillStyle = `rgb(${v + 25},${v},${Math.floor(v * 0.55)})`;
        g.fillRect(xx + 2, y + 2, col - 4, row - 4);
        g.strokeStyle = "rgba(48,24,8,.7)";
        g.lineWidth = 2;
        g.strokeRect(xx + 1, y + 1, col - 2, row - 2);
        g.strokeStyle = "rgba(255,218,133,.25)";
        g.lineWidth = 2;
        g.beginPath();
        g.moveTo(xx + 6, y + 6);
        g.lineTo(xx + col - 7, y + 6);
        g.stroke();
      }
    }
  });
  const bump = canvasTexture(256, (g, s) => {
    g.fillStyle = "#777";
    g.fillRect(0, 0, s, s);
    for (let y = 0; y < s; y += 21) {
      for (let x = 0; x < s; x += 21) {
        g.fillStyle = "#a8a8a8";
        g.fillRect(x + 2, y + 2, 17, 16);
        g.strokeStyle = "#444";
        g.strokeRect(x + 1, y + 1, 19, 18);
      }
    }
  }, false);
  return { map, bump };
}

function makeGlowTexture(): THREE.CanvasTexture {
  return canvasTexture(128, (g, s) => {
    const c = s / 2;
    const grad = g.createRadialGradient(c, c, 0, c, c, c);
    grad.addColorStop(0, "rgba(255,248,205,1)");
    grad.addColorStop(0.13, "rgba(255,193,75,.82)");
    grad.addColorStop(0.42, "rgba(255,128,28,.18)");
    grad.addColorStop(1, "rgba(255,90,10,0)");
    g.fillStyle = grad;
    g.fillRect(0, 0, s, s);
  });
}

function makePlaqueTexture(): THREE.CanvasTexture {
  return canvasTexture(512, (g, s) => {
    g.fillStyle = "#3a100d";
    g.fillRect(0, 0, s, s);
    g.strokeStyle = "#d8aa4c";
    g.lineWidth = 16;
    g.strokeRect(12, 12, s - 24, s - 24);
    g.strokeStyle = "rgba(255,220,130,.45)";
    g.lineWidth = 3;
    g.strokeRect(28, 28, s - 56, s - 56);
    g.fillStyle = "#f2cc72";
    g.font = "bold 112px 'Songti SC', 'SimSun', serif";
    g.textAlign = "center";
    g.textBaseline = "middle";
    g.fillText("雷 峰 塔", s / 2, s / 2 + 4);
  });
}

interface MaterialKit {
  stone: THREE.MeshStandardMaterial;
  stoneLight: THREE.MeshStandardMaterial;
  stoneDark: THREE.MeshStandardMaterial;
  wetStone: THREE.MeshPhysicalMaterial;
  paving: THREE.MeshStandardMaterial;
  rock: THREE.MeshStandardMaterial;
  snow: THREE.MeshStandardMaterial;
  wood: THREE.MeshStandardMaterial;
  darkWood: THREE.MeshStandardMaterial;
  redWood: THREE.MeshPhysicalMaterial;
  plaster: THREE.MeshStandardMaterial;
  roof: THREE.MeshPhysicalMaterial;
  roofUnder: THREE.MeshStandardMaterial;
  gold: THREE.MeshStandardMaterial;
  bronze: THREE.MeshStandardMaterial;
  iron: THREE.MeshStandardMaterial;
  paper: THREE.MeshStandardMaterial;
  bluePaper: THREE.MeshStandardMaterial;
  poolGlow: THREE.MeshStandardMaterial;
  white: THREE.MeshStandardMaterial;
  red: THREE.MeshStandardMaterial;
  black: THREE.MeshBasicMaterial;
}

function createMaterialKit(assets: AssetBundle): MaterialKit {
  const stoneDiff = assets.loadTexture("./assets/textures/brick_pavement_02_diff_1k.jpg", { srgb: true });
  const stoneNor = assets.loadTexture("./assets/textures/brick_pavement_02_nor_gl_1k.jpg", { srgb: false });
  const stoneRough = assets.loadTexture("./assets/textures/brick_pavement_02_rough_1k.jpg", { srgb: false });
  const rockDiff = assets.loadTexture("./assets/textures/rock_face_03_diff_1k.jpg", { srgb: true });
  const rockNor = assets.loadTexture("./assets/textures/rock_face_03_nor_gl_1k.jpg", { srgb: false });
  const rockRough = assets.loadTexture("./assets/textures/rock_face_03_rough_1k.jpg", { srgb: false });
  const snowDiff = assets.loadTexture("./assets/textures/snow_02_diff_1k.jpg", { srgb: true });
  const snowNor = assets.loadTexture("./assets/textures/snow_02_nor_gl_1k.jpg", { srgb: false });
  const snowRough = assets.loadTexture("./assets/textures/snow_02_rough_1k.jpg", { srgb: false });
  const woodMap = makeWoodTexture();
  const plasterMap = makePlasterTexture();
  const roofMaps = makeRoofTextures();
  const env = assets.outdoorEnvMap;
  const pbr = (
    name: string,
    color: number,
    roughness: number,
    map = stoneDiff,
    normal = stoneNor,
    rough = stoneRough
  ): THREE.MeshStandardMaterial => {
    const mat = new THREE.MeshStandardMaterial({
      name,
      color,
      map,
      normalMap: normal,
      normalScale: new THREE.Vector2(0.65, 0.65),
      roughnessMap: rough,
      roughness,
      metalness: 0.02,
      envMap: env,
      envMapIntensity: 0.5,
    });
    return mat;
  };
  const stone = pbr("blueLimestone", 0xb7c9d5, 0.76);
  const stoneLight = pbr("carvedPaleStone", 0xd5dcda, 0.71);
  const stoneDark = pbr("stoneRecess", 0x748b9b, 0.86);
  const paving = pbr("wetBluestonePaving", 0xacc6da, 0.55);
  const wetStone = new THREE.MeshPhysicalMaterial({
    name: "waterlineStone",
    color: 0x647f88,
    map: stoneDiff,
    normalMap: stoneNor,
    normalScale: new THREE.Vector2(0.8, 0.8),
    roughnessMap: stoneRough,
    roughness: 0.32,
    metalness: 0.04,
    clearcoat: 0.4,
    clearcoatRoughness: 0.3,
    envMap: env,
    envMapIntensity: 0.7,
  });
  const rock = pbr("mountainRock", 0x8a8c91, 0.92, rockDiff, rockNor, rockRough);
  rock.normalScale.set(0.85, 0.85);
  const snow = pbr("mountainSnow", 0xe5eef8, 0.9, snowDiff, snowNor, snowRough);
  snow.normalScale.set(0.45, 0.45);
  const wood = new THREE.MeshStandardMaterial({
    name: "oiledWalnut",
    color: 0x8b5a38,
    map: woodMap,
    roughness: 0.58,
    metalness: 0,
    envMap: env,
    envMapIntensity: 0.45,
  });
  const darkWood = wood.clone();
  darkWood.name = "darkCarvedWood";
  darkWood.color.set(0x3c231b);
  darkWood.roughness = 0.66;
  const redWood = new THREE.MeshPhysicalMaterial({
    name: "crimsonLacquer",
    color: 0x8f2e25,
    map: woodMap,
    roughness: 0.36,
    metalness: 0.02,
    clearcoat: 0.62,
    clearcoatRoughness: 0.25,
    envMap: env,
    envMapIntensity: 0.65,
  });
  const plaster = new THREE.MeshStandardMaterial({
    name: "warmLimePlaster",
    color: 0xe1b884,
    map: plasterMap,
    roughness: 0.88,
    envMap: env,
    envMapIntensity: 0.25,
  });
  const roof = new THREE.MeshPhysicalMaterial({
    name: "amberGlazedTile",
    color: 0xf4c775,
    map: roofMaps.map,
    bumpMap: roofMaps.bump,
    bumpScale: 0.09,
    roughness: 0.31,
    metalness: 0.14,
    clearcoat: 0.72,
    clearcoatRoughness: 0.22,
    envMap: env,
    envMapIntensity: 0.8,
    emissive: 0x7a370c,
    emissiveIntensity: 0.35,
  });
  const roofUnder = new THREE.MeshStandardMaterial({
    name: "eaveUnderside",
    color: 0x3f6b62,
    roughness: 0.58,
    metalness: 0.05,
    envMap: env,
    envMapIntensity: 0.4,
  });
  const gold = new THREE.MeshStandardMaterial({
    name: "festiveGold",
    color: 0xd9a63d,
    roughness: 0.27,
    metalness: 0.78,
    envMap: env,
    envMapIntensity: 0.95,
    emissive: 0x2d1602,
    emissiveIntensity: 0.24,
  });
  const bronze = new THREE.MeshStandardMaterial({
    name: "agedBronze",
    color: 0x736039,
    roughness: 0.48,
    metalness: 0.68,
    envMap: env,
    envMapIntensity: 0.7,
  });
  const iron = new THREE.MeshStandardMaterial({
    name: "blackIron",
    color: 0x20282d,
    roughness: 0.44,
    metalness: 0.72,
    envMap: env,
    envMapIntensity: 0.6,
  });
  const paper = new THREE.MeshStandardMaterial({
    name: "warmLanternPaper",
    color: 0xffc66d,
    roughness: 0.72,
    emissive: 0xff7b24,
    emissiveIntensity: 1.7,
  });
  const bluePaper = new THREE.MeshStandardMaterial({
    name: "coolPaperWindow",
    color: 0x90b6c5,
    roughness: 0.75,
    emissive: 0x244d5b,
    emissiveIntensity: 0.4,
  });
  const poolGlow = new THREE.MeshStandardMaterial({
    name: "threePoolsInnerLight",
    color: 0xffd68a,
    roughness: 0.45,
    emissive: 0xff9a36,
    emissiveIntensity: 2.2,
  });
  const white = new THREE.MeshStandardMaterial({
    name: "koiPearl",
    color: 0xffe6cf,
    roughness: 0.4,
    emissive: 0xff9c65,
    emissiveIntensity: 0.75,
  });
  const red = new THREE.MeshStandardMaterial({
    name: "koiVermilion",
    color: 0xff6b25,
    roughness: 0.38,
    emissive: 0xff3d08,
    emissiveIntensity: 0.9,
  });
  const black = new THREE.MeshBasicMaterial({ name: "tunnelDarkness", color: 0x030507 });
  return {
    stone,
    stoneLight,
    stoneDark,
    wetStone,
    paving,
    rock,
    snow,
    wood,
    darkWood,
    redWood,
    plaster,
    roof,
    roofUnder,
    gold,
    bronze,
    iron,
    paper,
    bluePaper,
    poolGlow,
    white,
    red,
    black,
  };
}

interface TransformPlacement {
  position: THREE.Vector3;
  rotationY: number;
  scale: THREE.Vector3;
}

class BoxInstances {
  private placements: TransformPlacement[] = [];

  constructor(
    private parent: THREE.Object3D,
    private material: THREE.Material,
    private name: string
  ) {}

  add(
    position: THREE.Vector3,
    scale: THREE.Vector3,
    rotationY = 0
  ): void {
    this.placements.push({ position: position.clone(), scale: scale.clone(), rotationY });
  }

  build(): THREE.InstancedMesh | null {
    if (this.placements.length === 0) return null;
    const geo = new THREE.BoxGeometry(1, 1, 1);
    const inst = new THREE.InstancedMesh(geo, this.material, this.placements.length);
    inst.name = this.name;
    inst.castShadow = true;
    inst.receiveShadow = true;
    const m = new THREE.Matrix4();
    const q = new THREE.Quaternion();
    const e = new THREE.Euler();
    this.placements.forEach((p, i) => {
      e.set(0, p.rotationY, 0);
      q.setFromEuler(e);
      m.compose(p.position, q, p.scale);
      inst.setMatrixAt(i, m);
    });
    inst.instanceMatrix.needsUpdate = true;
    this.parent.add(inst);
    return inst;
  }
}

function spawnModelInstances(
  parent: THREE.Object3D,
  assets: AssetBundle,
  id: string,
  placements: TransformPlacement[],
  name: string
): void {
  if (placements.length === 0) return;
  const proto = assets.spawnProp(id);
  if (!proto) return;
  proto.updateMatrixWorld(true);
  const buckets: Array<{ geo: THREE.BufferGeometry; mat: THREE.Material; local: THREE.Matrix4 }> = [];
  proto.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh || !mesh.geometry || Array.isArray(mesh.material)) return;
    buckets.push({ geo: mesh.geometry, mat: mesh.material, local: mesh.matrixWorld.clone() });
  });
  const m = new THREE.Matrix4();
  const world = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const e = new THREE.Euler();
  for (const bucket of buckets) {
    const mat = bucket.mat;
    if (mat instanceof THREE.MeshStandardMaterial) {
      const clone = mat.clone();
      clone.envMap = assets.outdoorEnvMap;
      clone.envMapIntensity = 0.55;
      bucket.mat = clone;
    }
    const inst = new THREE.InstancedMesh(bucket.geo, bucket.mat, placements.length);
    inst.name = `${name}_${bucket.geo.uuid.slice(0, 5)}`;
    inst.castShadow = true;
    inst.receiveShadow = true;
    placements.forEach((p, i) => {
      e.set(0, p.rotationY, 0);
      q.setFromEuler(e);
      m.compose(p.position, q, p.scale);
      world.multiplyMatrices(m, bucket.local);
      inst.setMatrixAt(i, world);
    });
    inst.instanceMatrix.needsUpdate = true;
    parent.add(inst);
  }
}

function makePlacing(
  x: number,
  z: number,
  scale: number,
  rotationY: number,
  y?: number
): TransformPlacement {
  const ground = y ?? queryTerrainHeight(x, z);
  return {
    position: new THREE.Vector3(x, ground - 0.08, z),
    rotationY,
    scale: new THREE.Vector3(scale, scale, scale),
  };
}

/** Merge only opaque, non-instanced meshes in a static architectural group. */
function bakeStaticMeshes(group: THREE.Group): void {
  group.updateWorldMatrix(true, true);
  const inverse = group.matrixWorld.clone().invert();
  const originals: THREE.Mesh[] = [];
  const buckets = new Map<string, { material: THREE.Material; geometries: THREE.BufferGeometry[] }>();
  group.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh || (mesh as THREE.InstancedMesh).isInstancedMesh || mesh.userData.noMerge) return;
    if (Array.isArray(mesh.material) || mesh.material.transparent) return;
    const source = mesh.geometry;
    if (!source.attributes.position) return;
    let geo = source.clone();
    if (geo.index) {
      const expanded = geo.toNonIndexed();
      geo.dispose();
      geo = expanded;
    }
    for (const key of Object.keys(geo.attributes)) {
      if (key !== "position" && key !== "normal" && key !== "uv") geo.deleteAttribute(key);
    }
    if (!geo.attributes.normal) geo.computeVertexNormals();
    if (!geo.attributes.uv) {
      geo.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(geo.attributes.position.count * 2), 2));
    }
    const relative = new THREE.Matrix4().multiplyMatrices(inverse, mesh.matrixWorld);
    geo.applyMatrix4(relative);
    const key = mesh.material.uuid;
    let bucket = buckets.get(key);
    if (!bucket) {
      bucket = { material: mesh.material, geometries: [] };
      buckets.set(key, bucket);
    }
    bucket.geometries.push(geo);
    originals.push(mesh);
  });
  for (const mesh of originals) mesh.parent?.remove(mesh);
  for (const bucket of buckets.values()) {
    const merged = bucket.geometries.length === 1
      ? bucket.geometries[0]
      : mergeGeometries(bucket.geometries, false);
    if (!merged) continue;
    const mesh = new THREE.Mesh(merged, bucket.material);
    mesh.name = `baked_${bucket.material.name || bucket.material.uuid.slice(0, 6)}`;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    group.add(mesh);
  }
}

function addGlowSprite(
  parent: THREE.Object3D,
  texture: THREE.Texture,
  color: number,
  opacity: number,
  position: THREE.Vector3,
  scale: number
): THREE.Sprite {
  const mat = new THREE.SpriteMaterial({
    map: texture,
    color,
    transparent: true,
    opacity,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const sprite = new THREE.Sprite(mat);
  sprite.position.copy(position);
  sprite.scale.set(scale, scale, 1);
  parent.add(sprite);
  return sprite;
}

function addStoneRail(
  parent: THREE.Object3D,
  kit: MaterialKit,
  a: THREE.Vector3,
  b: THREE.Vector3,
  baseY: number,
  height = 1.0,
  spacing = 0.95
): void {
  const delta = b.clone().sub(a);
  const length = delta.length();
  if (length < 0.2) return;
  const direction = delta.clone().normalize();
  const y0 = baseY;
  addBeam(parent, kit.stoneLight, a.clone().setY(y0 + height), b.clone().setY(y0 + height), 0.22, "railTop");
  addBeam(parent, kit.stone, a.clone().setY(y0 + 0.23), b.clone().setY(y0 + 0.23), 0.16, "railBottom");
  const count = Math.max(2, Math.ceil(length / spacing));
  for (let i = 0; i <= count; i++) {
    const p = a.clone().lerp(b, i / count);
    const end = i === 0 || i === count;
    const h = end ? height + 0.12 : height * 0.72;
    addBox(parent, kit.stoneLight, [end ? 0.32 : 0.15, h, end ? 0.32 : 0.15], [p.x, y0 + h / 2, p.z], end ? "railPost" : "baluster");
    if (end) addBox(parent, kit.stoneLight, [0.44, 0.12, 0.44], [p.x, y0 + h + 0.04, p.z], "postCap");
  }
  // Ensure the beam ends are explicit and square at diagonal balustrades.
  void direction;
}

function addOctagonalRail(
  parent: THREE.Object3D,
  kit: MaterialKit,
  radius: number,
  baseY: number,
  skipDirection?: THREE.Vector3,
  height = 0.95
): void {
  const points: THREE.Vector3[] = [];
  for (let i = 0; i < 8; i++) {
    const a = Math.PI / 8 + (i * TAU) / 8;
    points.push(new THREE.Vector3(Math.cos(a) * radius, baseY, Math.sin(a) * radius));
  }
  for (let i = 0; i < 8; i++) {
    const a = points[i];
    const b = points[(i + 1) % 8];
    const mid = a.clone().add(b).multiplyScalar(0.5);
    if (skipDirection) {
      const n = mid.clone().setY(0).normalize();
      if (n.dot(skipDirection) > 0.82) continue;
    }
    addStoneRail(parent, kit, a, b, baseY, height, 1.0);
  }
}

function buildPalaceLantern(
  parent: THREE.Object3D,
  kit: MaterialKit,
  glow: THREE.Texture,
  position: THREE.Vector3,
  scale = 1
): void {
  const group = new THREE.Group();
  group.position.copy(position);
  group.scale.setScalar(scale);
  parent.add(group);
  addBox(group, kit.stoneLight, [0.65, 0.35, 0.65], [0, 0.18, 0], "lanternFoot");
  addBox(group, kit.darkWood, [0.19, 3.3, 0.19], [0, 1.85, 0], "lanternMast");
  addBeam(group, kit.redWood, new THREE.Vector3(0, 3.35, 0), new THREE.Vector3(0.85, 3.35, 0), 0.16, "lanternArm");
  addBeam(group, kit.gold, new THREE.Vector3(0.82, 3.35, 0), new THREE.Vector3(0.82, 2.95, 0), 0.045, "lanternHanger");
  const lx = 0.82;
  addCylinder(group, kit.gold, 0.48, 0.48, 0.12, 8, [lx, 2.92, 0], "palaceRoofTop");
  addCylinder(group, kit.paper, 0.4, 0.4, 0.78, 8, [lx, 2.47, 0], "palacePaper");
  addCylinder(group, kit.redWood, 0.43, 0.43, 0.1, 8, [lx, 2.08, 0], "palaceBase");
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * TAU;
    addBox(group, kit.redWood, [0.055, 0.8, 0.055], [lx + Math.cos(a) * 0.405, 2.47, Math.sin(a) * 0.405], "palaceRib");
  }
  addCylinder(group, kit.gold, 0.06, 0.11, 0.3, 8, [lx, 1.85, 0], "palaceTassel");
  addSphere(group, kit.gold, 0.09, [lx, 3.11, 0], [1, 1, 1], 8);
  addGlowSprite(group, glow, 0xff9b3d, 0.34, new THREE.Vector3(lx, 2.48, 0), 2.3);
}

function buildStoneDrum(parent: THREE.Object3D, kit: MaterialKit, x: number, y: number, z: number): void {
  const group = new THREE.Group();
  group.position.set(x, y, z);
  parent.add(group);
  addBox(group, kit.stone, [1.15, 0.55, 0.85], [0, 0.28, 0], "drumPedestal");
  addBox(group, kit.stoneLight, [1.35, 0.15, 1.0], [0, 0.62, 0], "drumPedestalCap");
  const drum = addCylinder(group, kit.stoneLight, 0.67, 0.67, 0.38, 24, [0, 1.28, 0], "carvedStoneDrum");
  drum.rotation.z = Math.PI / 2;
  for (const side of [-1, 1]) {
    const ring = prepareMesh(new THREE.Mesh(new THREE.TorusGeometry(0.51, 0.065, 8, 24), kit.stone));
    ring.position.set(side * 0.21, 1.28, 0);
    ring.rotation.y = Math.PI / 2;
    group.add(ring);
    addSphere(group, kit.stone, 0.14, [side * 0.23, 1.28, 0], [0.55, 1, 1], 10);
  }
}

interface Koi {
  group: THREE.Group;
  tail: THREE.Group;
  centerX: number;
  centerZ: number;
  radiusX: number;
  radiusZ: number;
  speed: number;
  phase: number;
}

function createKoi(material: THREE.Material, white: THREE.Material, phase: number): Koi {
  const group = new THREE.Group();
  group.name = "luminousKoi";
  const bodyGroup = new THREE.Group();
  group.add(bodyGroup);
  const body = addSphere(bodyGroup, material, 1, [0, 0, 0], [0.64, 0.13, 0.24], 12);
  body.castShadow = false;
  const head = addSphere(bodyGroup, white, 0.28, [0.43, 0.005, 0], [1.1, 0.45, 0.85], 10);
  head.castShadow = false;
  for (const side of [-1, 1]) {
    addSphere(bodyGroup, material, 0.045, [0.56, 0.09, side * 0.16], [1, 0.7, 0.7], 6).castShadow = false;
  }
  const tail = new THREE.Group();
  tail.position.set(-0.54, 0, 0);
  group.add(tail);
  const finMaterial = material.clone();
  if (finMaterial instanceof THREE.MeshStandardMaterial) finMaterial.side = THREE.DoubleSide;
  else finMaterial.side = THREE.DoubleSide;
  const tailGeo = new THREE.BufferGeometry();
  tailGeo.setAttribute("position", new THREE.Float32BufferAttribute([
    0, 0, 0, -0.52, 0, 0.36, -0.38, 0, 0,
    0, 0, 0, -0.38, 0, 0, -0.52, 0, -0.36,
  ], 3));
  tailGeo.computeVertexNormals();
  const tailMesh = new THREE.Mesh(tailGeo, finMaterial);
  tailMesh.castShadow = false;
  tail.add(tailMesh);
  for (const side of [-1, 1]) {
    const finGeo = new THREE.BufferGeometry();
    finGeo.setAttribute("position", new THREE.Float32BufferAttribute([
      0.12, 0, side * 0.17, -0.2, 0, side * 0.48, -0.18, 0, side * 0.15,
    ], 3));
    finGeo.computeVertexNormals();
    const fin = new THREE.Mesh(finGeo, finMaterial);
    fin.castShadow = false;
    bodyGroup.add(fin);
  }
  bakeStaticMeshes(bodyGroup);
  bodyGroup.traverse((o) => {
    if ((o as THREE.Mesh).isMesh) o.castShadow = false;
  });
  tailMesh.castShadow = false;
  group.userData.phase = phase;
  return { group, tail, centerX: 0, centerZ: 0, radiusX: 3, radiusZ: 2, speed: 0.2, phase };
}

function buildKoi(parent: THREE.Object3D, kit: MaterialKit): Koi[] {
  const rng = rngFactory(0x1c01);
  const kois: Koi[] = [];
  const centers: Array<[number, number, number]> = [
    [-2, 10, 0],
    [38, 43, 0],
    [57, 55, 0],
  ];
  for (let i = 0; i < 18; i++) {
    const c = centers[i % centers.length];
    const koi = createKoi(i % 3 === 0 ? kit.white : kit.red, i % 3 === 0 ? kit.red : kit.white, rng() * TAU);
    koi.centerX = c[0];
    koi.centerZ = c[1];
    koi.radiusX = 2.2 + rng() * 5.5;
    koi.radiusZ = 1.8 + rng() * 4.2;
    koi.speed = 0.12 + rng() * 0.11;
    koi.group.userData.baseScale = 0.65 + rng() * 0.55;
    koi.group.scale.setScalar(koi.group.userData.baseScale);
    parent.add(koi.group);
    kois.push(koi);
  }
  return kois;
}

interface SkyLantern {
  group: THREE.Group;
  base: THREE.Vector3;
  phase: number;
  drift: number;
}

function createSkyLantern(kit: MaterialKit, glow: THREE.Texture): SkyLantern {
  const group = new THREE.Group();
  group.name = "skyLantern";
  addCylinder(group, kit.paper, 0.32, 0.42, 0.78, 8, [0, 0, 0], "skyLanternPaper");
  addCylinder(group, kit.redWood, 0.34, 0.34, 0.06, 8, [0, 0.41, 0], "skyLanternTop");
  addCylinder(group, kit.darkWood, 0.43, 0.43, 0.07, 8, [0, -0.42, 0], "skyLanternBottom");
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * TAU + Math.PI / 4;
    addBox(group, kit.redWood, [0.035, 0.8, 0.035], [Math.cos(a) * 0.37, 0, Math.sin(a) * 0.37], "skyLanternRib");
  }
  addGlowSprite(group, glow, 0xff9b38, 0.28, new THREE.Vector3(0, -0.05, 0), 1.7);
  bakeStaticMeshes(group);
  group.traverse((o) => {
    if ((o as THREE.Mesh).isMesh) o.castShadow = false;
  });
  return { group, base: new THREE.Vector3(), phase: 0, drift: 1 };
}

function buildSkyLanterns(parent: THREE.Object3D, kit: MaterialKit, glow: THREE.Texture): SkyLantern[] {
  const rng = rngFactory(0x5a19);
  const lanterns: SkyLantern[] = [];
  const bases = [
    [-15, 112], [1, 116], [-18, 124], [53, 74], [73, 62], [81, 80],
    [27, 88], [53, 94], [-7, 104], [44, 73], [70, 91], [15, 119],
  ];
  for (let i = 0; i < bases.length; i++) {
    const l = createSkyLantern(kit, glow);
    const [x, z] = bases[i];
    l.base.set(x, Math.max(queryTerrainHeight(x, z), WATER_LEVEL_Y) + 1.4 + rng() * 3, z);
    l.phase = rng();
    l.drift = 0.7 + rng() * 0.8;
    l.group.scale.setScalar(0.75 + rng() * 0.35);
    parent.add(l.group);
    lanterns.push(l);
  }
  return lanterns;
}

function buildWatersideTerrace(
  parent: THREE.Group,
  assets: AssetBundle,
  kit: MaterialKit,
  glow: THREE.Texture,
  obstacles: ObstacleVolume[]
): void {
  const terrace = new THREE.Group();
  terrace.name = "openBluestoneWatersideTerrace";
  parent.add(terrace);
  const cx = SITE_PLAN.watersideTerraceCenter.x;
  const cz = SITE_PLAN.watersideTerraceCenter.z;
  const left = cx - 11;
  const right = cx + 11;
  const north = cz - 8;
  const south = cz + 8;
  const bottom = -5.2;

  addBox(terrace, kit.stoneDark, [22.8, TERRACE_Y - 0.3 - bottom, 16.8], [cx, (TERRACE_Y - 0.3 + bottom) / 2, cz], "fullDepthQuayFoundation", 0.28);
  addBox(terrace, kit.wetStone, [23.1, 0.85, 17.1], [cx, 0.02, cz], "waterlineQuayBand", 0.32);
  addBox(terrace, kit.stoneLight, [23.2, 0.32, 17.2], [cx, TERRACE_Y - 0.34, cz], "quayCoping", 0.35);
  addBox(terrace, kit.paving, [22.2, 0.3, 16.2], [cx, TERRACE_Y - 0.15, cz], "bluestonePaving", 0.45);

  // Individually jointed paving slabs, with small physical reveals.
  for (let iz = 0; iz < 8; iz++) {
    for (let ix = 0; ix < 11; ix++) {
      const w = 1.92;
      const d = 1.92;
      addBox(
        terrace,
        (ix + iz) % 4 === 0 ? kit.stone : kit.paving,
        [w, 0.07, d],
        [left + 1.02 + ix * 2.0, TERRACE_Y + 0.025, north + 1.02 + iz * 2.0],
        "jointedPavingSlab",
        0.42
      );
    }
  }

  // North water stair: every tread continues to the lake bed.
  const stairWidth = 7.0;
  const stairSteps = 12;
  const stairRun = 0.72;
  const lowY = 0.38;
  for (let i = 0; i < stairSteps; i++) {
    const top = lerp(TERRACE_Y - 0.16, lowY + 0.28, i / (stairSteps - 1));
    const z = north - (i + 0.5) * stairRun;
    addBox(terrace, kit.stone, [stairWidth, top - bottom, stairRun + 0.035], [cx, (top + bottom) / 2, z], "fullDepthQuayStair", 0.4);
    addBox(terrace, kit.stoneLight, [stairWidth + 0.12, 0.08, stairRun + 0.08], [cx, top + 0.025, z], "quayStairNosing", 0.45);
  }
  const stairEndZ = north - stairSteps * stairRun - 1.25;
  addBox(terrace, kit.stone, [8.4, lowY - bottom, 3.0], [cx, (lowY + bottom) / 2, stairEndZ], "solidWaterLanding");
  addBox(terrace, kit.stoneLight, [8.7, 0.18, 3.2], [cx, lowY + 0.02, stairEndZ], "waterLandingCoping");
  for (const side of [-1, 1]) {
    const x = cx + side * (stairWidth / 2 + 0.25);
    for (let i = 0; i < stairSteps; i++) {
      const top = lerp(TERRACE_Y - 0.16, lowY + 0.28, i / (stairSteps - 1)) + 0.52;
      const z = north - (i + 0.5) * stairRun;
      addBox(terrace, kit.stone, [0.38, top - bottom, stairRun + 0.04], [x, (top + bottom) / 2, z], "stairCheekFullDepth");
    }
  }

  // Low inset balustrades leave both the south entrance and north stair open.
  const railY = TERRACE_Y + 0.08;
  const segments: Array<[THREE.Vector3, THREE.Vector3]> = [
    [new THREE.Vector3(left + 0.4, 0, north + 0.4), new THREE.Vector3(cx - 3.8, 0, north + 0.4)],
    [new THREE.Vector3(cx + 3.8, 0, north + 0.4), new THREE.Vector3(right - 0.4, 0, north + 0.4)],
    [new THREE.Vector3(left + 0.4, 0, south - 0.4), new THREE.Vector3(cx - 3.5, 0, south - 0.4)],
    [new THREE.Vector3(cx + 3.5, 0, south - 0.4), new THREE.Vector3(right - 0.4, 0, south - 0.4)],
    [new THREE.Vector3(left + 0.4, 0, north + 0.4), new THREE.Vector3(left + 0.4, 0, south - 0.4)],
    [new THREE.Vector3(right - 0.4, 0, north + 0.4), new THREE.Vector3(right - 0.4, 0, south - 0.4)],
  ];
  for (const [a, b] of segments) addStoneRail(terrace, kit, a, b, railY, 0.92, 0.9);

  // Short open-sky entry steps meet the rising southern road, never a gate frame.
  for (let i = 0; i < 3; i++) {
    const top = TERRACE_Y + 0.18 + i * 0.24;
    const z = south + 0.65 + i * 0.65;
    addBox(terrace, kit.stone, [6.4, top - 3.4, 0.7], [cx, (top + 3.4) / 2, z], "openEntryStep");
  }

  // Carved drums and single-mast palace lanterns flank, but do not cover, the path.
  buildStoneDrum(terrace, kit, cx - 4.4, TERRACE_Y + 0.06, south - 1.4);
  buildStoneDrum(terrace, kit, cx + 4.4, TERRACE_Y + 0.06, south - 1.4);
  const lampPositions = [
    [left + 1.25, north + 2.0], [right - 1.25, north + 2.0],
    [left + 1.25, south - 2.0], [right - 1.25, south - 2.0],
    [left + 1.2, cz], [right - 1.2, cz],
  ];
  for (const [x, z] of lampPositions) {
    buildPalaceLantern(terrace, kit, glow, new THREE.Vector3(x, TERRACE_Y + 0.07, z), 0.92);
  }

  // Pre-staged CC0 winter plum trees, plus a few street lamps at the quay.
  const trees = [
    makePlacing(left + 1.1, north + 3.4, 1.03, 0.2, TERRACE_Y + 0.02),
    makePlacing(right - 1.0, north + 4.2, 0.94, 1.5, TERRACE_Y + 0.02),
    makePlacing(left + 1.0, south - 3.0, 1.08, 2.7, TERRACE_Y + 0.02),
    makePlacing(right - 1.2, south - 2.8, 0.9, 4.1, TERRACE_Y + 0.02),
  ];
  for (const [x, z, s, r] of [
    [-23, 119, 1.05, 0.8], [7, 124, 0.96, 2.2], [-24, 106, 0.9, 3.1],
    [18, 120, 1.0, 1.3], [99, 72, 0.92, 4.4], [51, 57, 0.88, 2.4],
  ] as Array<[number, number, number, number]>) {
    const y = queryTerrainHeight(x, z);
    if (y > 0.6) trees.push(makePlacing(x, z, s, r, y));
  }
  spawnModelInstances(terrace, assets, "plum_blossom_tree_01", trees, "winterPlumBlossoms");
  const streetLamps = [
    makePlacing(-24, 113, 0.92, 0),
    makePlacing(7, 115, 0.92, Math.PI),
  ].filter((p) => p.position.y > 0.2);
  spawnModelInstances(terrace, assets, "street_lamp_01", streetLamps, "quayStreetLamp");

  obstacles.push({
    id: "waterside-terrace",
    label: "Full-depth bluestone terrace and quay stairs",
    box: new THREE.Box3(
      new THREE.Vector3(left - 1, bottom, north - 13),
      new THREE.Vector3(right + 1, TERRACE_Y + 1.2, south + 3)
    ),
  });
}

function createArchSpandrel(
  parent: THREE.Object3D,
  material: THREE.Material,
  chord: number,
  innerHalf: number,
  springY: number,
  rise: number,
  deckBottom: number,
  width: number
): void {
  const b = new FaceBuilder();
  const segments = 40;
  const zFront = width / 2;
  const zBack = -width / 2;
  const heightAt = (x: number): number =>
    springY + rise * Math.sqrt(Math.max(0, 1 - (x * x) / (innerHalf * innerHalf)));
  for (let i = 0; i < segments; i++) {
    const x0 = lerp(-innerHalf, innerHalf, i / segments);
    const x1 = lerp(-innerHalf, innerHalf, (i + 1) / segments);
    const y0 = heightAt(x0);
    const y1 = heightAt(x1);
    const t = deckBottom;
    // Front and rear spandrels leave the entire ellipse below open.
    b.quad([x0, y0, zFront], [x1, y1, zFront], [x1, t, zFront], [x0, t, zFront]);
    b.quad([x1, y1, zBack], [x0, y0, zBack], [x0, t, zBack], [x1, t, zBack]);
    b.quad([x0, t, zFront], [x1, t, zFront], [x1, t, zBack], [x0, t, zBack]);
  }
  // Solid end returns meet the supporting piers without covering the opening.
  for (const side of [-1, 1]) {
    const x = side * innerHalf;
    const zA: [number, number, number] = [x, springY, zFront];
    const zB: [number, number, number] = [x, springY, zBack];
    const tA: [number, number, number] = [x, deckBottom, zFront];
    const tB: [number, number, number] = [x, deckBottom, zBack];
    if (side > 0) b.quad(zA, zB, tB, tA);
    else b.quad(zB, zA, tA, tB);
  }
  const mesh = prepareMesh(new THREE.Mesh(b.build(0.38), material));
  mesh.name = "openEllipticalArchSpandrel";
  parent.add(mesh);
}

function addArchRing(
  parent: THREE.Object3D,
  kit: MaterialKit,
  chord: number,
  innerHalf: number,
  springY: number,
  rise: number,
  thickness: number,
  width: number,
  segments = 27
): void {
  for (let i = 0; i < segments; i++) {
    const gap = 0.006;
    const a0 = (i / segments) * Math.PI + gap;
    const a1 = ((i + 1) / segments) * Math.PI - gap;
    const inner0: [number, number] = [innerHalf * Math.cos(a0), springY + rise * Math.sin(a0)];
    const inner1: [number, number] = [innerHalf * Math.cos(a1), springY + rise * Math.sin(a1)];
    const outer1: [number, number] = [(innerHalf + thickness) * Math.cos(a1), springY + (rise + thickness) * Math.sin(a1)];
    const outer0: [number, number] = [(innerHalf + thickness) * Math.cos(a0), springY + (rise + thickness) * Math.sin(a0)];
    const geo = extrudePolygonGeometry(
      [inner0, inner1, outer1, outer0],
      -width / 2,
      width / 2,
      0.42
    );
    const mesh = prepareMesh(new THREE.Mesh(geo, i % 5 === 0 ? kit.stoneLight : i % 7 === 0 ? kit.stoneDark : kit.stone));
    mesh.name = "individualStoneVoussoir";
    parent.add(mesh);
  }
  // Proud keystones make the crown readable from either canal bank.
  for (const side of [-1, 1]) {
    addBox(
      parent,
      kit.stoneLight,
      [0.72, 1.05, 0.28],
      [0, springY + rise + thickness * 0.45, side * (width / 2 + 0.13)],
      "archKeystone"
    );
  }
}

interface BridgeBuild {
  group: THREE.Group;
  sparkLocal: THREE.Vector3;
  deckY: number;
}

function buildCanalBridge(
  parent: THREE.Group,
  kit: MaterialKit,
  glow: THREE.Texture,
  center: THREE.Vector3,
  rotationY: number,
  span: number,
  deckY: number,
  rise: number,
  id: string
): BridgeBuild {
  const group = new THREE.Group();
  group.name = id;
  group.position.copy(center);
  group.rotation.y = rotationY;
  parent.add(group);
  const width = 5.8;
  const bottom = -8.5;
  const pier = 3.0;
  const innerHalf = span / 2 - pier / 2 - 0.3;
  const spring = 0.85;
  const thickness = 0.78;
  const deckBottom = deckY - 0.46;

  createArchSpandrel(group, kit.stone, span, innerHalf, spring, rise, deckBottom, width);
  addArchRing(group, kit, span, innerHalf, spring, rise, thickness, width + 0.12);
  addBox(group, kit.paving, [span + 0.3, 0.58, width + 0.55], [0, deckY - 0.29, 0], "bridgeDeck", 0.42);
  addBox(group, kit.stoneLight, [span + 0.55, 0.18, width + 0.72], [0, deckY + 0.015, 0], "bridgeDeckCoping", 0.44);

  for (const side of [-1, 1]) {
    const x = side * span / 2;
    addBox(group, kit.stone, [pier, deckBottom - bottom, width], [x, (deckBottom + bottom) / 2, 0], "solidBridgePier", 0.34);
    addBox(group, kit.stoneDark, [pier + 1.0, 1.1, width + 0.9], [x, bottom + 0.55, 0], "bridgePierFooting");
    addBox(group, kit.stoneLight, [pier + 0.55, 0.35, width + 0.45], [x, deckBottom - 0.12, 0], "pierCap");
    // Recessed vertical pier panels are proud, shallow stone carvings.
    for (const face of [-1, 1]) {
      addBox(group, kit.stoneDark, [1.4, 3.5, 0.12], [x, 2.4, face * (width / 2 + 0.06)], "pierCarvedPanel");
    }
  }

  // Full-depth stepped approach ramps; the lowest landings remain submerged.
  const endY = 1.45;
  const count = 12;
  const run = 0.68;
  const start = span / 2 + pier / 2;
  for (const side of [-1, 1]) {
    for (let i = 0; i < count; i++) {
      const top = deckY - ((i + 1) / (count + 1)) * (deckY - endY);
      const x = side * (start + (i + 0.5) * run);
      addBox(group, kit.stone, [run + 0.04, top - bottom, width + 0.25], [x, (top + bottom) / 2, 0], "solidApproachRampStep", 0.4);
      addBox(group, kit.stoneLight, [run + 0.07, 0.075, width + 0.36], [x, top + 0.025, 0], "approachNosing", 0.45);
    }
    const landingX = side * (start + count * run + 1.35);
    addBox(group, kit.stone, [2.8, endY - bottom, width + 1.0], [landingX, (endY + bottom) / 2, 0], "groundedBridgeApproachLanding");
    addBox(group, kit.stoneLight, [3.0, 0.16, width + 1.15], [landingX, endY + 0.02, 0], "approachLandingCoping");
  }

  for (const face of [-1, 1]) {
    const z = face * (width / 2 - 0.12);
    addStoneRail(group, kit, new THREE.Vector3(-span / 2, 0, z), new THREE.Vector3(span / 2, 0, z), deckY + 0.08, 0.88, 0.85);
    for (const x of [-span / 2, 0, span / 2]) {
      // Only abutment-end lanterns; the center post would obstruct the crown.
      if (x === 0) continue;
      buildPalaceLantern(group, kit, glow, new THREE.Vector3(x, deckY + 0.08, z), 0.52);
    }
  }

  // Molten-iron vessel is bolted to the right abutment, not across the arch void.
  const sparkLocal = new THREE.Vector3(span / 2, deckY + 0.95, -width / 2 - 1.15);
  addBox(group, kit.stoneDark, [2.25, deckY - bottom, 2.0], [span / 2, (deckY + bottom) / 2, -width / 2 - 1.0], "sparkFurnaceSupport");
  addBox(group, kit.stoneLight, [2.55, 0.3, 2.3], [span / 2, deckY - 0.05, -width / 2 - 1.0], "furnaceSupportCap");
  addCylinder(group, kit.iron, 1.02, 0.58, 0.72, 18, [sparkLocal.x, sparkLocal.y - 0.35, sparkLocal.z], "moltenIronCrucible");
  addCylinder(group, kit.poolGlow, 0.88, 0.88, 0.065, 24, [sparkLocal.x, sparkLocal.y + 0.02, sparkLocal.z], "moltenIronSurface");
  group.updateMatrixWorld(true);
  return { group, sparkLocal: sparkLocal.clone().add(new THREE.Vector3(0, 0.12, 0)), deckY };
}

function createSparkMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    name: "moltenIronSparkFountain",
    uniforms: {
      uTime: { value: 0 },
      uScale: { value: 760 },
    },
    vertexShader: /* glsl */ `
      uniform float uTime;
      uniform float uScale;
      attribute vec3 aVelocity;
      attribute float aSeed;
      attribute float aSize;
      varying float vAlpha;
      varying vec3 vColor;
      void main() {
        float age = fract(uTime * (0.34 + aSeed * 0.08) + aSeed * 7.13);
        float seconds = age * 1.35;
        vec3 p = position + aVelocity * seconds;
        p.y -= 4.8 * seconds * seconds;
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        gl_Position = projectionMatrix * mv;
        gl_PointSize = clamp(aSize * uScale / max(2.0, -mv.z), 1.0, 8.0);
        vAlpha = pow(1.0 - age, 0.65) * smoothstep(0.0, 0.035, age);
        vColor = mix(vec3(1.0, 0.12, 0.005), vec3(1.0, 0.65, 0.16), pow(1.0 - age, 2.0));
      }
    `,
    fragmentShader: /* glsl */ `
      varying float vAlpha;
      varying vec3 vColor;
      void main() {
        vec2 d = gl_PointCoord - 0.5;
        float r = length(d) * 2.0;
        if (r > 1.0) discard;
        float core = exp(-r * r * 5.0);
        gl_FragColor = vec4(vColor * (1.25 + core), vAlpha * core);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
}

function addSparkFountain(
  dynamic: THREE.Group,
  kit: MaterialKit,
  glow: THREE.Texture,
  material: THREE.ShaderMaterial,
  origin: THREE.Vector3,
  seed: number
): void {
  const rng = rngFactory(seed);
  const count = 440;
  const positions = new Float32Array(count * 3);
  const velocities = new Float32Array(count * 3);
  const seeds = new Float32Array(count);
  const sizes = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const a = rng() * TAU;
    const radial = 0.8 + rng() * 2.8;
    positions.set([origin.x + (rng() - 0.5) * 0.35, origin.y, origin.z + (rng() - 0.5) * 0.35], i * 3);
    velocities.set([Math.cos(a) * radial, 3.4 + rng() * 4.2, Math.sin(a) * radial], i * 3);
    seeds[i] = rng();
    sizes[i] = 0.24 + rng() * 0.5;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setAttribute("aVelocity", new THREE.BufferAttribute(velocities, 3));
  geo.setAttribute("aSeed", new THREE.BufferAttribute(seeds, 1));
  geo.setAttribute("aSize", new THREE.BufferAttribute(sizes, 1));
  geo.boundingSphere = new THREE.Sphere(origin.clone().add(new THREE.Vector3(0, 3, 0)), 15);
  const points = new THREE.Points(geo, material);
  points.name = "goldenMoltenIronSparkFountain";
  points.frustumCulled = false;
  points.renderOrder = 4;
  dynamic.add(points);
  addGlowSprite(dynamic, glow, 0xff7b20, 0.62, origin.clone(), 3.6);
  const light = new THREE.PointLight(0xff7d27, 38, 18, 2);
  light.position.copy(origin).add(new THREE.Vector3(0, 0.8, 0));
  dynamic.add(light);
}

function buildBridgesAndFountains(
  root: THREE.Group,
  dynamic: THREE.Group,
  kit: MaterialKit,
  glow: THREE.Texture,
  obstacles: ObstacleVolume[]
): THREE.ShaderMaterial {
  const bridges = new THREE.Group();
  bridges.name = "hollowStoneCanalBridges";
  root.add(bridges);
  const main = buildCanalBridge(
    bridges, kit, glow, SITE_PLAN.canalMainBridgeCenter, -0.18, 28, 7.0, 4.25, "mainHollowCanalBridge"
  );
  const second = buildCanalBridge(
    bridges, kit, glow, SITE_PLAN.canalSecondBridgeCenter, 0.24, 24, 5.9, 3.55, "secondHollowCanalBridge"
  );
  const sparkMaterial = createSparkMaterial();
  for (const [index, bridge] of [main, second].entries()) {
    bridge.group.updateMatrixWorld(true);
    const origin = bridge.sparkLocal.clone().applyMatrix4(bridge.group.matrixWorld);
    addSparkFountain(dynamic, kit, glow, sparkMaterial, origin, 0x51a0 + index * 919);
    obstacles.push({
      id: `canal-bridge-${index + 1}`,
      label: "Grounded hollow stone arch bridge",
      box: new THREE.Box3(
        new THREE.Vector3(-25, -8.5, -5).applyMatrix4(bridge.group.matrixWorld),
        new THREE.Vector3(25, bridge.deckY + 1.3, 5).applyMatrix4(bridge.group.matrixWorld)
      ),
    });
  }
  return sparkMaterial;
}

function buildShoreCauseway(parent: THREE.Group, kit: MaterialKit): void {
  const center = SITE_PLAN.leifengPagodaCenter;
  const dir = new THREE.Vector3(26, 0, 16).normalize();
  const start = center.clone().addScaledVector(dir, 20.2);
  const samples: THREE.Vector3[] = [];
  const controls = [start, new THREE.Vector3(90, 0, 82), new THREE.Vector3(103, 0, 95), new THREE.Vector3(114, 0, 106)];
  for (let j = 0; j < controls.length - 1; j++) {
    const a = controls[j];
    const b = controls[j + 1];
    const n = Math.max(2, Math.ceil(a.distanceTo(b) / 1.4));
    for (let i = 0; i <= n; i++) {
      if (j > 0 && i === 0) continue;
      const p = a.clone().lerp(b, i / n);
      p.y = Math.max(0.55, queryTerrainHeight(p.x, p.z) + 0.2);
      samples.push(p);
    }
  }
  const b = new FaceBuilder();
  const bottom = -4.8;
  const width = 4.4;
  const left: THREE.Vector3[] = [];
  const right: THREE.Vector3[] = [];
  for (let i = 0; i < samples.length; i++) {
    const prev = samples[Math.max(0, i - 1)];
    const next = samples[Math.min(samples.length - 1, i + 1)];
    const tangent = next.clone().sub(prev).setY(0).normalize();
    const side = new THREE.Vector3(-tangent.z, 0, tangent.x);
    left.push(samples[i].clone().addScaledVector(side, width / 2));
    right.push(samples[i].clone().addScaledVector(side, -width / 2));
  }
  const v = (p: THREE.Vector3, y: number): [number, number, number] => [p.x, y, p.z];
  for (let i = 0; i < samples.length - 1; i++) {
    const l0 = left[i];
    const l1 = left[i + 1];
    const r0 = right[i];
    const r1 = right[i + 1];
    b.quad(v(l0, l0.y), v(l1, l1.y), v(r1, r1.y), v(r0, r0.y));
    b.quad(v(l0, bottom), v(r0, bottom), v(r1, bottom), v(l1, bottom));
    b.quad(v(l0, bottom), v(l1, bottom), v(l1, l1.y), v(l0, l0.y));
    b.quad(v(r0, bottom), v(r0, r0.y), v(r1, r1.y), v(r1, bottom));
  }
  // Close the buried start/end caps.
  b.quad(v(left[0], bottom), v(left[0], left[0].y), v(right[0], right[0].y), v(right[0], bottom));
  const last = samples.length - 1;
  b.quad(v(left[last], bottom), v(right[last], bottom), v(right[last], right[last].y), v(left[last], left[last].y));
  const mesh = prepareMesh(new THREE.Mesh(b.build(0.36), kit.paving));
  mesh.name = "solidTerrainConnectedShoreCauseway";
  parent.add(mesh);
}

function buildThreePoolsLantern(
  parent: THREE.Group,
  kit: MaterialKit,
  glow: THREE.Texture,
  position: THREE.Vector3,
  index: number
): void {
  const group = new THREE.Group();
  group.name = `threePoolsWaterLantern_${index + 1}`;
  group.position.set(position.x, 0, position.z);
  parent.add(group);
  const bed = queryTerrainHeight(position.x, position.z);
  addCylinder(group, kit.stoneDark, 1.6, 1.95, 0.55 - bed, 16, [0, (0.55 + bed) / 2, 0], "threePoolsGroundedPile", 0.45);
  addCylinder(group, kit.stone, 1.9, 2.1, 0.48, 16, [0, 0.32, 0], "threePoolsLotusBase");
  addCylinder(group, kit.stoneLight, 1.68, 1.88, 0.24, 16, [0, 0.68, 0], "lotusBaseCoping");
  for (let i = 0; i < 10; i++) {
    const a = (i / 10) * TAU;
    const petal = addSphere(group, kit.stoneLight, 0.62, [Math.cos(a) * 1.35, 0.72, Math.sin(a) * 1.35], [0.85, 0.24, 0.4], 10);
    petal.rotation.y = -a;
  }
  addCylinder(group, kit.stone, 0.88, 1.18, 0.75, 12, [0, 1.1, 0], "threePoolsStem");
  addCylinder(group, kit.stoneLight, 1.35, 1.12, 0.24, 16, [0, 1.52, 0], "lanternLowerRing");
  addCylinder(group, kit.poolGlow, 0.62, 0.62, 1.25, 16, [0, 2.17, 0], "threePoolsLuminousHeart");
  for (let i = 0; i < 8; i++) {
    const a = Math.PI / 8 + (i / 8) * TAU;
    addCylinder(group, kit.stone, 0.15, 0.18, 1.4, 8, [Math.cos(a) * 1.08, 2.16, Math.sin(a) * 1.08], "stoneWindowColumn");
  }
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * TAU;
    const rim = prepareMesh(new THREE.Mesh(new THREE.TorusGeometry(0.31, 0.07, 7, 18), kit.stoneLight));
    rim.position.set(Math.cos(a) * 1.1, 2.18, Math.sin(a) * 1.1);
    rim.rotation.y = Math.PI / 2 - a;
    group.add(rim);
  }
  addCylinder(group, kit.stoneLight, 1.15, 1.4, 0.26, 16, [0, 2.89, 0], "lanternUpperRing");
  addCylinder(group, kit.roof, 0.08, 1.85, 1.02, 8, [0, 3.46, 0], "threePoolsStoneRoof", 0.5);
  addCylinder(group, kit.gold, 0.07, 0.16, 0.55, 10, [0, 4.15, 0], "threePoolsFinial");
  addSphere(group, kit.gold, 0.17, [0, 3.96, 0], [1, 1, 1], 10);
  addGlowSprite(group, glow, 0xffae45, 0.44, new THREE.Vector3(0, 2.18, 0), 4.0);
  const waterRing = new THREE.Mesh(
    new THREE.RingGeometry(2.15, 2.21, 48),
    new THREE.MeshBasicMaterial({ color: 0xe6a653, transparent: true, opacity: 0.2, side: THREE.DoubleSide, depthWrite: false })
  );
  waterRing.rotation.x = -Math.PI / 2;
  waterRing.position.y = 0.035;
  group.add(waterRing);
}

function addPagodaFacePanel(
  parent: THREE.Group,
  kit: MaterialKit,
  radius: number,
  face: number,
  y: number,
  width: number,
  height: number,
  door: boolean
): void {
  const a = (face / 8) * TAU;
  const normal = new THREE.Vector3(Math.cos(a), 0, Math.sin(a));
  const apothem = radius * Math.cos(Math.PI / 8);
  const panel = new THREE.Group();
  panel.position.copy(normal).multiplyScalar(apothem + 0.025);
  panel.position.y = y;
  panel.rotation.y = Math.PI / 2 - a;
  parent.add(panel);
  addBox(panel, kit.redWood, [width, height, 0.2], [0, 0, 0], door ? "pagodaDoorFrame" : "pagodaWindowFrame");
  addBox(panel, door ? kit.paper : kit.bluePaper, [width - 0.24, height - 0.24, 0.055], [0, 0, 0.12], door ? "doorWarmInset" : "latticeWindowGlow");
  addBox(panel, kit.darkWood, [0.09, height - 0.16, 0.07], [0, 0, 0.18], "windowCenterMullion");
  addBox(panel, kit.darkWood, [width - 0.15, 0.08, 0.07], [0, 0.08, 0.18], "windowCrossMullion");
  for (const side of [-1, 1]) {
    addBox(panel, kit.gold, [0.07, height - 0.12, 0.06], [side * (width / 2 - 0.1), 0, 0.17], "windowGoldTrim");
  }
  if (door) {
    addBox(panel, kit.stoneLight, [width + 0.65, 0.2, 0.8], [0, -height / 2 - 0.05, 0.25], "doorThreshold");
    for (const side of [-1, 1]) addSphere(panel, kit.gold, 0.075, [side * 0.16, -0.05, 0.22], [1, 1, 0.5], 8);
  }
}

function addBracketCornice(
  parent: THREE.Group,
  kit: MaterialKit,
  radius: number,
  wallTop: number
): void {
  addCylinder(parent, kit.darkWood, radius + 0.48, radius + 0.36, 0.34, 8, [0, wallTop - 0.56, 0], "octagonalBracketCorniceLower", 0.4).rotation.y = Math.PI / 8;
  addCylinder(parent, kit.redWood, radius + 0.72, radius + 0.58, 0.34, 8, [0, wallTop - 0.2, 0], "octagonalBracketCorniceUpper", 0.4).rotation.y = Math.PI / 8;
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * TAU;
    const n = new THREE.Vector3(Math.cos(a), 0, Math.sin(a));
    const block = new THREE.Group();
    block.position.copy(n).multiplyScalar(radius * Math.cos(Math.PI / 8) + 0.42);
    block.position.y = wallTop - 0.42;
    block.rotation.y = Math.PI / 2 - a;
    parent.add(block);
    addBox(block, kit.gold, [0.7, 0.18, 0.65], [0, -0.18, 0], "dougongGoldBlock");
    addBox(block, kit.darkWood, [0.42, 0.26, 0.85], [0, 0.02, 0.12], "dougongArm");
    addBox(block, kit.redWood, [0.86, 0.16, 0.4], [0, 0.2, 0.25], "dougongCap");
  }
}

function buildLeifengPagoda(parent: THREE.Group, kit: MaterialKit, obstacles: ObstacleVolume[]): void {
  const site = SITE_PLAN.leifengPagodaCenter;
  const ground = queryTerrainHeight(site.x, site.z);
  const pagoda = new THREE.Group();
  pagoda.name = "fiveStoryOctagonalLeifengPagoda";
  pagoda.position.set(site.x, 0, site.z);
  parent.add(pagoda);
  const podiumTop = Math.max(4.65, ground + 2.1);
  const base = -5.5;
  const podium = addCylinder(pagoda, kit.stone, 12.4, 13.0, podiumTop - base, 8, [0, (podiumTop + base) / 2, 0], "fullDepthOctagonalStonePodium", 0.34);
  podium.rotation.y = Math.PI / 8;
  addCylinder(pagoda, kit.wetStone, 13.05, 13.15, 0.75, 8, [0, 0.08, 0], "podiumWaterline", 0.36).rotation.y = Math.PI / 8;
  addCylinder(pagoda, kit.stoneLight, 12.68, 12.68, 0.34, 8, [0, podiumTop - 0.17, 0], "podiumCoping", 0.38).rotation.y = Math.PI / 8;
  addCylinder(pagoda, kit.paving, 12.25, 12.25, 0.18, 8, [0, podiumTop + 0.04, 0], "podiumPaving", 0.42).rotation.y = Math.PI / 8;
  addOctagonalRail(pagoda, kit, 11.25, podiumTop + 0.12, new THREE.Vector3(26, 0, 16).normalize(), 1.02);

  // Grand 16-riser stair and quay landing: each tread is a solid full-depth block.
  const stairDir = new THREE.Vector3(26, 0, 16).normalize();
  const stairs = new THREE.Group();
  stairs.name = "fullDepthPagodaQuayStairAndLanding";
  stairs.rotation.y = Math.atan2(stairDir.x, stairDir.z);
  pagoda.add(stairs);
  const stairCount = 16;
  const run = 0.55;
  const stairWidth = 6.2;
  const low = 0.55;
  for (let i = 0; i < stairCount; i++) {
    const top = podiumTop - ((i + 1) / stairCount) * (podiumTop - low);
    const z = 9.6 + (i + 0.5) * run;
    addBox(stairs, kit.stone, [stairWidth, top - base, run + 0.035], [0, (top + base) / 2, z], "pagodaFullDepthQuayStair", 0.4);
    addBox(stairs, kit.stoneLight, [stairWidth + 0.12, 0.08, run + 0.06], [0, top + 0.025, z], "pagodaStairNosing", 0.45);
    for (const side of [-1, 1]) {
      const cheekTop = top + 0.55;
      addBox(stairs, kit.stone, [0.4, cheekTop - base, run + 0.04], [side * (stairWidth / 2 + 0.23), (cheekTop + base) / 2, z], "quayStairSolidCheek");
    }
  }
  const landingZ = 9.6 + stairCount * run + 1.65;
  addBox(stairs, kit.stone, [8.0, low - base, 4.4], [0, (low + base) / 2, landingZ], "solidPagodaQuayLanding", 0.35);
  addBox(stairs, kit.stoneLight, [8.35, 0.18, 4.7], [0, low + 0.02, landingZ], "quayLandingCoping");
  for (const side of [-1, 1]) {
    addStoneRail(stairs, kit, new THREE.Vector3(side * 3.75, 0, landingZ - 2), new THREE.Vector3(side * 3.75, 0, landingZ + 2), low + 0.1, 0.85, 0.85);
  }
  buildShoreCauseway(parent, kit);

  const radii = [8.3, 7.35, 6.45, 5.65, 4.95];
  const heights = [5.2, 4.8, 4.35, 4.0, 3.7];
  let tierBase = podiumTop + 0.18;
  let finalApex = tierBase;
  for (let tier = 0; tier < 5; tier++) {
    const r = radii[tier];
    const h = heights[tier];
    const floorR = r + 1.58;
    addCylinder(pagoda, kit.stoneLight, floorR, floorR, 0.34, 8, [0, tierBase, 0], `tier${tier + 1}InsetOctagonalGallery`, 0.38).rotation.y = Math.PI / 8;
    addOctagonalRail(pagoda, kit, r + 1.25, tierBase + 0.18, undefined, 0.88);
    const wallBase = tierBase + 0.15;
    const wallTop = wallBase + h;
    const body = addCylinder(pagoda, kit.plaster, r, r * 1.012, h, 8, [0, wallBase + h / 2, 0], `tier${tier + 1}OctagonalCoreWall`, 0.34);
    body.rotation.y = Math.PI / 8;
    addCylinder(pagoda, kit.redWood, r + 0.1, r + 0.12, 0.28, 8, [0, wallBase + 0.14, 0], "tierLowerLacquerBand", 0.4).rotation.y = Math.PI / 8;
    addCylinder(pagoda, kit.redWood, r + 0.12, r + 0.1, 0.25, 8, [0, wallTop - 0.12, 0], "tierUpperLacquerBand", 0.4).rotation.y = Math.PI / 8;
    for (let face = 0; face < 8; face++) {
      const a = Math.PI / 8 + (face / 8) * TAU;
      addCylinder(pagoda, kit.redWood, 0.13, 0.16, h, 8, [Math.cos(a) * r, wallBase + h / 2, Math.sin(a) * r], "pagodaCornerColumn", 0.5);
      const isDoor = tier === 0 && face === 2;
      const panelH = isDoor ? h * 0.77 : h * (tier === 0 ? 0.47 : 0.44);
      const panelW = r * (isDoor ? 0.34 : 0.42);
      addPagodaFacePanel(pagoda, kit, r, face, wallBase + h * (isDoor ? 0.46 : 0.55), panelW, panelH, isDoor);
    }
    addBracketCornice(pagoda, kit, r, wallTop);

    const eaveY = wallTop - 0.12;
    const outerR = r + 2.78 - tier * 0.08;
    const roofRise = 1.58 - tier * 0.055;
    const innerR = tier < 4 ? radii[tier + 1] + 0.28 : 0.1;
    // Closed frustum caps intersect wall and cornice, so no sky gap can appear.
    const roofMesh = addCylinder(pagoda, kit.roof, innerR, outerR, roofRise, 8, [0, eaveY + roofRise / 2, 0], `tier${tier + 1}WallEmbeddedGlazedRoof`, 0.5);
    roofMesh.rotation.y = Math.PI / 8;
    addCylinder(pagoda, kit.roofUnder, Math.max(0.08, innerR - 0.08), outerR - 0.04, 0.22, 8, [0, eaveY - 0.06, 0], "closedEaveUnderside", 0.44).rotation.y = Math.PI / 8;

    for (let side = 0; side < 8; side++) {
      const a = Math.PI / 8 + (side / 8) * TAU;
      const bottom = new THREE.Vector3(Math.cos(a) * outerR, eaveY + 0.02, Math.sin(a) * outerR);
      const top = new THREE.Vector3(Math.cos(a) * Math.max(0.12, innerR), eaveY + roofRise, Math.sin(a) * Math.max(0.12, innerR));
      addBeam(pagoda, kit.gold, bottom, top, 0.105, "glazedRoofHipRib");
      const tip = bottom.clone().multiplyScalar(1.055);
      tip.y = eaveY + 0.43;
      const control = bottom.clone();
      control.y = eaveY - 0.01;
      const curve = new THREE.QuadraticBezierCurve3(bottom, control, tip);
      addTube(pagoda, kit.roofUnder, curve, 0.095, 8, 6);
      addSphere(pagoda, kit.gold, 0.105, [tip.x, tip.y, tip.z], [1, 1, 1], 8);
      // Two intermediate tile ribs per octagonal face read at close range.
      const a0 = Math.PI / 8 + (side / 8) * TAU;
      const a1 = Math.PI / 8 + ((side + 1) / 8) * TAU;
      for (const f of [1 / 3, 2 / 3]) {
        const low = bottom.clone().lerp(new THREE.Vector3(Math.cos(a1) * outerR, eaveY + 0.02, Math.sin(a1) * outerR), f);
        const high = top.clone().lerp(new THREE.Vector3(Math.cos(a1) * Math.max(0.12, innerR), eaveY + roofRise, Math.sin(a1) * Math.max(0.12, innerR)), f);
        addBeam(pagoda, kit.bronze, low, high, 0.045, "glazedTileRowRib");
      }
      void a0;
      void a1;
    }
    if (tier === 0) {
      const plaqueY = wallTop - 0.85;
      const apothem = r * Math.cos(Math.PI / 8) + 0.18;
      addBox(pagoda, kit.gold, [3.75, 1.22, 0.22], [0, plaqueY, apothem], "leifengPlaqueFrame");
      const plaqueMat = new THREE.MeshBasicMaterial({ map: makePlaqueTexture(), color: 0xffffff });
      const plaque = new THREE.Mesh(new THREE.PlaneGeometry(3.5, 1.0), plaqueMat);
      plaque.position.set(0, plaqueY, apothem + 0.125);
      pagoda.add(plaque);
    }
    tierBase = eaveY + 0.72;
    finalApex = eaveY + roofRise;
  }

  // Lotus-and-pearl golden finial tightly closes the fifth pyramidal roof.
  addCylinder(pagoda, kit.gold, 0.65, 0.92, 0.3, 16, [0, finalApex + 0.08, 0], "finialLotusBase");
  addSphere(pagoda, kit.gold, 0.48, [0, finalApex + 0.52, 0], [1, 0.78, 1], 16);
  addCylinder(pagoda, kit.bronze, 0.1, 0.18, 3.25, 12, [0, finalApex + 2.0, 0], "finialMast");
  for (let i = 0; i < 5; i++) {
    addCylinder(pagoda, kit.gold, 0.34 - i * 0.04, 0.34 - i * 0.04, 0.08, 16, [0, finalApex + 0.95 + i * 0.43, 0], "finialConcentricRing");
  }
  addSphere(pagoda, kit.gold, 0.26, [0, finalApex + 3.68, 0], [0.8, 1.25, 0.8], 12);

  obstacles.push({
    id: "leifeng-pagoda",
    label: "Five-story octagonal pagoda and full-depth podium",
    box: new THREE.Box3(
      new THREE.Vector3(site.x - 13.5, base, site.z - 13.5),
      new THREE.Vector3(site.x + 13.5, finalApex + 4.0, site.z + 13.5)
    ),
  });
}

function buildThreePools(parent: THREE.Group, kit: MaterialKit, glow: THREE.Texture): void {
  const pools = new THREE.Group();
  pools.name = "wellProportionedThreePoolsWaterLanterns";
  parent.add(pools);
  SITE_PLAN.threePoolsCenters.forEach((p, i) => buildThreePoolsLantern(pools, kit, glow, p, i));
}

function viaductPoint(angle: number, radius: number = SITE_PLAN.viaductArc.radius, y: number = VIADUCT_Y): THREE.Vector3 {
  const c = SITE_PLAN.viaductArc.center;
  return new THREE.Vector3(c.x + Math.cos(angle) * radius, y, c.z + Math.sin(angle) * radius);
}

function viaductRotation(angle: number): number {
  return -angle - Math.PI / 2;
}

function addArcStrip(
  parent: THREE.Object3D,
  material: THREE.Material,
  a0: number,
  a1: number,
  radius: number,
  width: number,
  bottom: number,
  top: number,
  name: string,
  segments = 160
): THREE.Mesh {
  const b = new FaceBuilder();
  const p = (a: number, r: number, y: number): [number, number, number] => {
    const v = viaductPoint(a, r, y);
    return [v.x, v.y, v.z];
  };
  for (let i = 0; i < segments; i++) {
    const x0 = lerp(a0, a1, i / segments);
    const x1 = lerp(a0, a1, (i + 1) / segments);
    const i0 = radius - width / 2;
    const o0 = radius + width / 2;
    b.quad(p(x0, i0, top), p(x1, i0, top), p(x1, o0, top), p(x0, o0, top));
    b.quad(p(x0, i0, bottom), p(x0, o0, bottom), p(x1, o0, bottom), p(x1, i0, bottom));
    b.quad(p(x0, o0, bottom), p(x0, o0, top), p(x1, o0, top), p(x1, o0, bottom));
    b.quad(p(x0, i0, bottom), p(x1, i0, bottom), p(x1, i0, top), p(x0, i0, top));
  }
  b.quad(p(a0, radius - width / 2, bottom), p(a0, radius - width / 2, top), p(a0, radius + width / 2, top), p(a0, radius + width / 2, bottom));
  b.quad(p(a1, radius - width / 2, bottom), p(a1, radius + width / 2, bottom), p(a1, radius + width / 2, top), p(a1, radius - width / 2, top));
  const mesh = prepareMesh(new THREE.Mesh(b.build(0.36), material));
  mesh.name = name;
  parent.add(mesh);
  return mesh;
}

function buildScannedPortalRocks(
  portal: THREE.Group,
  assets: AssetBundle,
  index: number
): void {
  portal.updateMatrixWorld(true);
  const rng = rngFactory(0x7011 + index * 37);
  const boulders: TransformPlacement[] = [];
  const rocks: TransformPlacement[] = [];
  const addRock = (
    id: "boulder_01" | "rock_07",
    side: number,
    x: number,
    z: number,
    scale: number
  ): void => {
    const world = portal.localToWorld(new THREE.Vector3(x, 0, z));
    const ground = queryTerrainHeight(world.x, world.z);
    const placement: TransformPlacement = {
      position: new THREE.Vector3(x, ground - portal.position.y - 0.1, z),
      rotationY: rng() * TAU,
      scale: new THREE.Vector3(scale, scale * (0.86 + rng() * 0.22), scale),
    };
    (id === "boulder_01" ? boulders : rocks).push(placement);
  };
  // Large scanned boulders form two irregular flank clusters; smaller rock_07
  // scans fill the contacts without introducing any synthetic dome or hill.
  for (let i = 0; i < 14; i++) {
    const side = i % 2 === 0 ? -1 : 1;
    const x = side * (5.0 + (i % 3) * 1.65 + rng() * 1.1);
    const z = -2.8 + (i % 5) * 2.25 + rng() * 1.3;
    addRock("boulder_01", side, x, z, 1.05 + rng() * 0.85);
  }
  for (let i = 0; i < 30; i++) {
    const side = i % 2 === 0 ? -1 : 1;
    const x = side * (4.1 + (i % 4) * 1.75 + rng() * 1.25);
    const z = -3.8 + (i % 6) * 2.45 + rng() * 1.4;
    addRock("rock_07", side, x, z, 0.85 + rng() * 1.2);
  }
  spawnModelInstances(portal, assets, "boulder_01", boulders, `portal_${index}_scannedBoulderClusters`);
  spawnModelInstances(portal, assets, "rock_07", rocks, `portal_${index}_scannedRockClusters`);
}

function createTunnelPortal(
  parent: THREE.Group,
  kit: MaterialKit,
  assets: AssetBundle,
  angle: number,
  extension: number,
  west: boolean,
  obstacles: ObstacleVolume[],
  index: number
): void {
  const portalAngle = west ? angle - extension : angle + extension;
  const baseY = VIADUCT_Y - 4.5;
  const portal = new THREE.Group();
  portal.name = west ? "westMountainTunnelPortal" : "eastMountainTunnelPortal";
  portal.position.copy(viaductPoint(portalAngle, SITE_PLAN.viaductArc.radius, baseY));
  const tangent = new THREE.Vector3(-Math.sin(portalAngle), 0, Math.cos(portalAngle));
  const inward = tangent.clone().multiplyScalar(west ? -1 : 1);
  portal.rotation.y = Math.atan2(inward.x, inward.z);
  parent.add(portal);

  const outer = new THREE.Shape();
  outer.moveTo(-7.0, -8);
  outer.lineTo(7.0, -8);
  outer.lineTo(7.0, 7.4);
  outer.quadraticCurveTo(6.9, 9.6, 0, 11.0);
  outer.quadraticCurveTo(-6.9, 9.6, -7.0, 7.4);
  outer.closePath();
  const r = 2.45;
  const holeBase = 2.6;
  const vertical = 4.35;
  const hole = new THREE.Path();
  hole.moveTo(-r, holeBase);
  hole.lineTo(-r, holeBase + vertical);
  hole.absarc(0, holeBase + vertical, r, Math.PI, 0, true);
  hole.lineTo(r, holeBase);
  hole.closePath();
  outer.holes.push(hole);
  const portalGeo = new THREE.ExtrudeGeometry(outer, { depth: 7.5, bevelEnabled: false, curveSegments: 24 });
  applyWorldUV(portalGeo, 0.36);
  const facade = prepareMesh(new THREE.Mesh(portalGeo, kit.stone));
  facade.name = "compactMasonryArchedTunnelPortal";
  portal.add(facade);

  // Matching radial voussoirs on both mouths make the shallow vault legible
  // from the viaduct and from the wide southern lake camera.
  const archCenterY = holeBase + vertical;
  for (let i = 0; i < 15; i++) {
    const a0 = (i / 15) * Math.PI + 0.008;
    const a1 = ((i + 1) / 15) * Math.PI - 0.008;
    const poly: Array<[number, number]> = [
      [Math.cos(a0) * r, archCenterY + Math.sin(a0) * r],
      [Math.cos(a1) * r, archCenterY + Math.sin(a1) * r],
      [Math.cos(a1) * (r + 0.64), archCenterY + Math.sin(a1) * (r + 0.64)],
      [Math.cos(a0) * (r + 0.64), archCenterY + Math.sin(a0) * (r + 0.64)],
    ];
    for (const rear of [false, true]) {
      const z0 = rear ? 7.54 : -0.4;
      const z1 = rear ? 7.92 : -0.04;
      const block = prepareMesh(new THREE.Mesh(extrudePolygonGeometry(poly, z0, z1, 0.42), i % 4 === 0 ? kit.stoneLight : kit.stone));
      block.name = rear ? "rearTunnelArchVoussoir" : "frontTunnelArchVoussoir";
      portal.add(block);
    }
  }
  for (const side of [-1, 1]) {
    for (const rear of [false, true]) {
      for (let i = 0; i < 5; i++) {
        const h = vertical / 5;
        addBox(
          portal,
          i % 2 ? kit.stone : kit.stoneLight,
          [0.64, h - 0.035, 0.44],
          [side * (r + 0.31), holeBase + (i + 0.5) * h, rear ? 7.7 : -0.18],
          "tunnelJambStone"
        );
      }
    }
    addBox(portal, kit.stoneDark, [1.8, 12.0, 8.5], [side * 6.65, -1.8, 3.8], "tunnelWingWall");
  }
  for (const rear of [false, true]) {
    addBox(portal, kit.stoneLight, [0.86, 1.05, 0.54], [0, archCenterY + r + 0.29, rear ? 7.68 : -0.23], "tunnelKeystone");
  }

  const darkShape = new THREE.Shape(hole.getPoints(28));
  const dark = new THREE.Mesh(new THREE.ShapeGeometry(darkShape), kit.black);
  dark.position.z = 9.45;
  dark.rotation.y = Math.PI;
  dark.name = "deepTunnelDarkness";
  portal.add(dark);
  for (const side of [-1, 1]) {
    addBox(portal, kit.black, [0.18, vertical + 0.5, 9.2], [side * (r - 0.08), holeBase + vertical / 2, 4.7], "tunnelInnerSide", 1).castShadow = false;
  }

  buildScannedPortalRocks(portal, assets, index);
  portal.updateMatrixWorld(true);
  obstacles.push({
    id: `mountain-tunnel-${index}`,
    label: "Compact masonry railway tunnel, retaining walls and scanned rock clusters",
    box: new THREE.Box3(
      new THREE.Vector3(-12, -8, -4).applyMatrix4(portal.matrixWorld),
      new THREE.Vector3(12, 11, 14).applyMatrix4(portal.matrixWorld)
    ),
  });
}

interface TrainCar {
  group: THREE.Group;
  wheels: THREE.Mesh[];
}

function createWheel(parent: THREE.Object3D, kit: MaterialKit, x: number, z: number): THREE.Mesh {
  const wheel = addCylinder(parent, kit.iron, 0.47, 0.47, 0.18, 16, [x, 0.49, z], "trainWheel", 0.5);
  wheel.geometry.rotateX(Math.PI / 2);
  wheel.userData.noMerge = true;
  const hub = addCylinder(wheel, kit.gold, 0.17, 0.17, 0.205, 12, [0, 0, 0], "wheelHub", 0.5);
  hub.geometry.rotateX(Math.PI / 2);
  hub.userData.noMerge = true;
  return wheel;
}

function createSteamMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    name: "softChimneySteamPlume",
    uniforms: { uTime: { value: 0 }, uScale: { value: 720 } },
    vertexShader: /* glsl */ `
      uniform float uTime;
      uniform float uScale;
      attribute float aSeed;
      varying float vAlpha;
      varying float vAge;
      void main() {
        float age = fract(uTime * 0.20 + aSeed);
        float spread = 0.10 + age * 0.72;
        float wobble = sin(aSeed * 91.7 + age * 7.0 + uTime * 0.35);
        vec3 p = vec3(-age * age * 3.2 + wobble * spread * 0.34, age * 7.4, cos(aSeed * 53.1 + age * 5.0) * spread);
        p.x += sin(age * 12.0 + aSeed * 17.0) * 0.16;
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        gl_Position = projectionMatrix * mv;
        gl_PointSize = clamp((0.65 + age * 2.6) * uScale / max(4.0, -mv.z), 1.0, 110.0);
        vAlpha = (1.0 - age) * smoothstep(0.0, 0.08, age) * 0.20;
        vAge = age;
      }
    `,
    fragmentShader: /* glsl */ `
      varying float vAlpha;
      varying float vAge;
      void main() {
        vec2 d = gl_PointCoord - 0.5;
        float r = length(d) * 2.0;
        if (r > 1.0) discard;
        float soft = exp(-r * r * 3.4) * (1.0 - smoothstep(0.7, 1.0, r));
        vec3 col = mix(vec3(0.76, 0.82, 0.86), vec3(0.34, 0.40, 0.48), vAge);
        gl_FragColor = vec4(col, soft * vAlpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.NormalBlending,
  });
}

function createPassengerCarriage(kit: MaterialKit): TrainCar {
  const car = new THREE.Group();
  car.name = "festivePassengerCarriage";
  const wheels: THREE.Mesh[] = [];
  addBox(car, kit.iron, [6.7, 0.34, 2.15], [0, 0.88, 0], "carriageUnderframe");
  addBox(car, kit.redWood, [6.35, 2.15, 2.08], [0, 2.0, 0], "crimsonCarriageBody");
  addBox(car, kit.gold, [6.55, 0.13, 2.22], [0, 1.05, 0], "carriageGoldBelt");
  addBox(car, kit.roofUnder, [6.85, 0.28, 2.48], [0, 3.18, 0], "carriageCurvedRoofBase");
  addBox(car, kit.roof, [6.45, 0.22, 2.22], [0, 3.39, 0], "carriageGlazedRoof");
  for (const side of [-1, 1]) {
    for (const x of [-2.25, -0.75, 0.75, 2.25]) {
      addBox(car, kit.gold, [1.02, 1.12, 0.09], [x, 2.18, side * 1.065], "carriageWindowFrame");
      addBox(car, kit.paper, [0.82, 0.9, 0.055], [x, 2.18, side * 1.12], "warmCarriageWindow");
      addBox(car, kit.darkWood, [0.055, 0.96, 0.05], [x, 2.18, side * 1.16], "carriageWindowMullion");
    }
    for (const x of [-2.25, 2.25]) {
      wheels.push(createWheel(car, kit, x, side * 1.03));
    }
  }
  for (const x of [-3.25, 3.25]) {
    addBox(car, kit.gold, [0.18, 0.22, 1.6], [x, 0.72, 0], "carriageCoupler");
    addSphere(car, kit.paper, 0.17, [x * 0.92, 1.22, 0], [1, 1.2, 1], 8);
  }
  return { group: car, wheels };
}

function createLocomotive(kit: MaterialKit, steamMaterial: THREE.ShaderMaterial): TrainCar {
  const car = new THREE.Group();
  car.name = "festiveSteamLocomotive";
  const wheels: THREE.Mesh[] = [];
  addBox(car, kit.iron, [7.2, 0.4, 2.25], [0, 0.86, 0], "locomotiveUnderframe");
  const boiler = addCylinder(car, kit.redWood, 0.78, 0.88, 4.25, 20, [0.65, 1.9, 0], "crimsonSteamBoiler", 0.5);
  boiler.geometry.rotateZ(Math.PI / 2);
  addCylinder(car, kit.gold, 0.89, 0.89, 0.16, 20, [2.79, 1.9, 0], "boilerFrontBand", 0.5).rotation.z = Math.PI / 2;
  addBox(car, kit.redWood, [2.15, 2.7, 2.15], [-2.25, 2.12, 0], "locomotiveCab");
  addBox(car, kit.roof, [2.55, 0.24, 2.52], [-2.25, 3.55, 0], "locomotiveCabRoof");
  for (const side of [-1, 1]) {
    addBox(car, kit.gold, [1.25, 1.05, 0.08], [-2.25, 2.48, side * 1.09], "cabWindowFrame");
    addBox(car, kit.paper, [1.02, 0.82, 0.045], [-2.25, 2.48, side * 1.14], "cabWarmWindow");
    for (const x of [-2.35, 0.0, 2.15]) wheels.push(createWheel(car, kit, x, side * 1.06));
    addBox(car, kit.gold, [5.7, 0.1, 0.1], [0.15, 1.25, side * 1.14], "boilerGoldRail");
  }
  const front = addCylinder(car, kit.black, 0.62, 0.62, 0.06, 20, [2.9, 1.9, 0], "locomotiveSmokeboxDoor", 0.5);
  front.geometry.rotateZ(Math.PI / 2);
  addCylinder(car, kit.iron, 0.25, 0.36, 1.12, 14, [1.35, 3.05, 0], "steamChimney");
  addCylinder(car, kit.gold, 0.39, 0.31, 0.22, 14, [1.35, 3.67, 0], "chimneyCrown");
  addBox(car, kit.iron, [0.85, 0.65, 1.65], [3.25, 0.75, 0], "cowcatcher");
  for (const z of [-0.75, 0.75]) {
    const lamp = addSphere(car, kit.paper, 0.22, [3.05, 2.15, z], [0.7, 1, 1], 10);
    lamp.castShadow = false;
  }
  const steamGeo = new THREE.BufferGeometry();
  const count = 110;
  const positions = new Float32Array(count * 3);
  const seeds = new Float32Array(count);
  const rng = rngFactory(0x57e4);
  for (let i = 0; i < count; i++) seeds[i] = rng();
  steamGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  steamGeo.setAttribute("aSeed", new THREE.BufferAttribute(seeds, 1));
  const steam = new THREE.Points(steamGeo, steamMaterial);
  steam.name = "animatedSoftChimneySteam";
  steam.position.set(1.35, 3.88, 0);
  steam.frustumCulled = false;
  steam.renderOrder = 3;
  car.add(steam);
  return { group: car, wheels };
}

function buildViaductAndTrain(
  root: THREE.Group,
  dynamic: THREE.Group,
  kit: MaterialKit,
  assets: AssetBundle,
  obstacles: ObstacleVolume[]
): (timeSec: number) => void {
  const viaduct = new THREE.Group();
  viaduct.name = "curvedNineArchMountainViaduct";
  root.add(viaduct);
  const arc = SITE_PLAN.viaductArc;
  const a0 = arc.angleWest;
  const a1 = arc.angleEast;
  const r = arc.radius;
  const spanCount = 9;
  const delta = (a1 - a0) / spanCount;
  const chord = 2 * r * Math.sin(delta / 2);
  const pier = 3.1;
  const width = 6.8;
  const deckBottom = VIADUCT_Y - 0.56;
  const portalExt = 0.055;
  const trackExt = 0.14;

  // Piers and arches: each opening is independently hollow between piers.
  for (let i = 0; i <= spanCount; i++) {
    const a = a0 + i * delta;
    const pierPoint = viaductPoint(a, r, 0);
    const ground = queryTerrainHeight(pierPoint.x, pierPoint.z);
    const bottom = ground - 2.0;
    const group = new THREE.Group();
    group.name = `viaductPier_${i}`;
    group.position.copy(viaductPoint(a, r, 0));
    group.rotation.y = viaductRotation(a);
    viaduct.add(group);
    addBox(group, kit.stone, [pier, deckBottom - bottom, width], [0, (deckBottom + bottom) / 2, 0], "groundedViaductPier", 0.33);
    addBox(group, kit.stoneDark, [pier + 1.2, 1.25, width + 1.0], [0, bottom + 0.62, 0], "viaductPierSpreadFooting");
    addBox(group, kit.stoneLight, [pier + 0.65, 0.42, width + 0.5], [0, deckBottom - 0.16, 0], "viaductPierCap");
    for (const face of [-1, 1]) {
      addBox(group, kit.stoneDark, [1.35, 3.8, 0.1], [0, bottom + (deckBottom - bottom) * 0.43, face * (width / 2 + 0.045)], "viaductPierRecess");
      addBox(group, kit.stoneLight, [2.1, 0.22, 0.2], [0, bottom + 1.45, face * (width / 2 + 0.08)], "pierStoneCourse");
    }
  }

  for (let i = 0; i < spanCount; i++) {
    const mid = a0 + (i + 0.5) * delta;
    const rMid = r * Math.cos(delta / 2);
    const group = new THREE.Group();
    group.name = `openViaductArch_${i + 1}`;
    group.position.copy(viaductPoint(mid, rMid, 0));
    group.rotation.y = viaductRotation(mid);
    viaduct.add(group);
    const midWorld = viaductPoint(mid, r, 0);
    const ground = queryTerrainHeight(midWorld.x, midWorld.z);
    const spring = clamp(ground + 0.12, 0.45, 3.2);
    const rise = 10.2 - spring;
    const innerHalf = chord / 2 - pier / 2;
    createArchSpandrel(group, kit.stone, chord, innerHalf, spring, rise, deckBottom, width);
    addArchRing(group, kit, chord, innerHalf, spring, rise, 0.92, width + 0.1, 29);
    // A shallow impost course locks arch springings into both pier caps.
    for (const side of [-1, 1]) {
      addBox(group, kit.stoneLight, [1.3, 0.34, width + 0.3], [side * (chord / 2 - pier / 2), spring - 0.08, 0], "archImpostCourse");
    }
  }

  // Continuous curved deck, ballast and track; no segmented train jumps.
  addArcStrip(viaduct, kit.paving, a0, a1, r, width + 0.35, deckBottom, VIADUCT_Y, "continuousCurvedViaductDeck", 220);
  const approachStart = a0 - trackExt;
  const approachEnd = a1 + trackExt;
  const westRetaining = addArcStrip(viaduct, kit.stoneDark, approachStart, a0, r, width + 1.0, -3.0, deckBottom, "westFullDepthMountainApproach", 24);
  const eastRetaining = addArcStrip(viaduct, kit.stoneDark, a1, approachEnd, r, width + 1.0, -3.0, deckBottom, "eastFullDepthMountainApproach", 24);
  westRetaining.receiveShadow = eastRetaining.receiveShadow = true;
  addArcStrip(viaduct, kit.stoneDark, a0 - portalExt, a1 + portalExt, r, 3.65, VIADUCT_Y, VIADUCT_Y + 0.14, "continuousStoneBallast", 240);
  for (const side of [-1, 1]) {
    addArcStrip(viaduct, kit.stone, a0 - portalExt, a1 + portalExt, r + side * 3.15, 0.34, VIADUCT_Y, VIADUCT_Y + 0.72, "curvedViaductParapet", 220);
    addArcStrip(viaduct, kit.stoneLight, a0 - portalExt, a1 + portalExt, r + side * 3.15, 0.48, VIADUCT_Y + 0.72, VIADUCT_Y + 0.86, "parapetCoping", 220);
    const railPoints: THREE.Vector3[] = [];
    for (let j = 0; j <= 220; j++) {
      railPoints.push(viaductPoint(lerp(approachStart, approachEnd, j / 220), r + side * 0.78, VIADUCT_Y + 0.29));
    }
    const curve = new THREE.CatmullRomCurve3(railPoints, false, "centripetal");
    const rail = addTube(viaduct, kit.iron, curve, 0.085, 360, 6);
    rail.name = "continuousSteelRail";
  }

  const sleepers = new BoxInstances(viaduct, kit.darkWood, "instancedCurvedRailwaySleepers");
  const sleeperCount = Math.ceil((approachEnd - approachStart) * r / 0.82);
  for (let i = 0; i <= sleeperCount; i++) {
    const a = lerp(approachStart, approachEnd, i / sleeperCount);
    sleepers.add(viaductPoint(a, r, VIADUCT_Y + 0.19), new THREE.Vector3(0.24, 0.15, 2.65), viaductRotation(a));
  }
  sleepers.build();
  const posts = new BoxInstances(viaduct, kit.stoneLight, "instancedViaductParapetPosts");
  const postCount = Math.floor((a1 - a0) * r / 5.2);
  for (let i = 0; i <= postCount; i++) {
    const a = lerp(a0, a1, i / Math.max(1, postCount));
    for (const side of [-1, 1]) {
      posts.add(viaductPoint(a, r + side * 3.15, VIADUCT_Y + 0.72), new THREE.Vector3(0.5, 1.12, 0.5), viaductRotation(a));
    }
  }
  posts.build();

  createTunnelPortal(viaduct, kit, assets, a0, portalExt, true, obstacles, 0);
  createTunnelPortal(viaduct, kit, assets, a1, portalExt, false, obstacles, 1);
  obstacles.push({
    id: "curved-railway-viaduct",
    label: "Nine open arches, continuous track and grounded piers",
    box: new THREE.Box3(new THREE.Vector3(-125, -3, -114), new THREE.Vector3(125, VIADUCT_Y + 1.4, -5))
  });

  const steamMaterial = createSteamMaterial();
  const locomotive = createLocomotive(kit, steamMaterial);
  const cars: TrainCar[] = [locomotive];
  for (let i = 0; i < 4; i++) cars.push(createPassengerCarriage(kit));
  const train = new THREE.Group();
  train.name = "animatedFiveVehicleFestiveTrain";
  dynamic.add(train);
  for (const car of cars) {
    train.add(car.group);
    bakeStaticMeshes(car.group);
    car.group.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) o.castShadow = false;
    });
  }

  return (timeSec: number): void => {
    steamMaterial.uniforms.uTime.value = timeSec;
    // Gentle mid-tour acceleration keeps the consist visible in the wide
    // verification frame and eases it into the eastern mountain at the finale.
    const headTravel = 0.22 + timeSec * 0.018 -
      0.24 * Math.sin(Math.PI * timeSec / TOUR_DURATION_SEC);
    const spacingAngle = 7.9 / r;
    cars.forEach((car, i) => {
      const angle = lerp(a0, a1, headTravel) - i * spacingAngle;
      car.group.position.copy(viaductPoint(angle, r, VIADUCT_Y + 0.37));
      car.group.rotation.y = viaductRotation(angle);
      const wheelSpin = -headTravel * (a1 - a0) * r / 0.47;
      for (const wheel of car.wheels) wheel.rotation.z = wheelSpin;
    });
  };
}

export function createOrientalWaterTown({ assets }: { assets: AssetBundle }): ZoneHandle {
  const group = new THREE.Group();
  group.name = "orientalWaterTownCompleteZone";
  group.userData.architecture = {
    openSkyTerraceEntrance: true,
    canalHollowArches: 2,
    pagodaStories: 5,
    threePoolsLanterns: 3,
    viaductHollowArches: 9,
    trainVehicles: 5,
  };
  group.userData.viewAnchors = {
    terrace: SITE_PLAN.watersideTerraceCenter.clone().add(new THREE.Vector3(0, 2, 0)),
    pagoda: SITE_PLAN.leifengPagodaCenter.clone().add(new THREE.Vector3(0, 18, 0)),
    viaduct: new THREE.Vector3(0, VIADUCT_Y, -106),
  };
  const staticRoot = new THREE.Group();
  staticRoot.name = "batchedStaticJiangnanArchitecture";
  const dynamic = new THREE.Group();
  dynamic.name = "deterministicAnimatedWaterTownSystems";
  group.add(staticRoot, dynamic);
  const obstacles: ObstacleVolume[] = [];
  const kit = createMaterialKit(assets);
  kit.black.side = THREE.DoubleSide;
  const glow = makeGlowTexture();

  buildWatersideTerrace(staticRoot, assets, kit, glow, obstacles);
  const sparkMaterial = buildBridgesAndFountains(staticRoot, dynamic, kit, glow, obstacles);
  buildLeifengPagoda(staticRoot, kit, obstacles);
  buildThreePools(staticRoot, kit, glow);
  const updateViaduct = buildViaductAndTrain(staticRoot, dynamic, kit, assets, obstacles);
  const kois = buildKoi(dynamic, kit);
  const skyLanterns = buildSkyLanterns(dynamic, kit, glow);

  // One material-keyed merge for all fixed masonry, preserving instanced trees,
  // transparent water rings, sprites, lights and every animated system.
  bakeStaticMeshes(staticRoot);
  group.updateMatrixWorld(true);

  const update = (timeSec: number, _guidePos: THREE.Vector3, _cameraPos: THREE.Vector3): void => {
    sparkMaterial.uniforms.uTime.value = timeSec;
    kit.poolGlow.emissiveIntensity = 2.05 + Math.sin(timeSec * 2.2) * 0.22;
    for (const koi of kois) {
      const angle = timeSec * koi.speed + koi.phase;
      const dx = -Math.sin(angle) * koi.radiusX;
      const dz = Math.cos(angle) * koi.radiusZ;
      koi.group.position.set(
        koi.centerX + Math.cos(angle) * koi.radiusX,
        WATER_LEVEL_Y + 0.075 + Math.sin(timeSec * 1.4 + koi.phase) * 0.025,
        koi.centerZ + Math.sin(angle) * koi.radiusZ
      );
      koi.group.rotation.y = Math.atan2(-dz, dx);
      koi.group.rotation.z = Math.sin(timeSec * 1.8 + koi.phase) * 0.025;
      koi.tail.rotation.y = Math.sin(timeSec * 5.2 + koi.phase) * 0.48;
      const scale = Number(koi.group.userData.baseScale ?? 0.85);
      koi.group.scale.setScalar(scale * (1 + Math.sin(timeSec * 2.1 + koi.phase) * 0.018));
    }
    skyLanterns.forEach((lantern, i) => {
      const age = (timeSec * 0.022 + lantern.phase) % 1;
      lantern.group.position.set(
        lantern.base.x + Math.sin(timeSec * 0.23 + i * 1.7) * (0.5 + age * 1.4) + age * lantern.drift * 3.2,
        lantern.base.y + age * 25.0,
        lantern.base.z + Math.cos(timeSec * 0.17 + i) * (0.35 + age) - age * 1.2
      );
      lantern.group.rotation.y = timeSec * 0.09 + i * 0.7;
      lantern.group.rotation.z = Math.sin(timeSec * 0.35 + i) * 0.035;
    });
    updateViaduct(timeSec);
  };

  // Establish a useful deterministic pose even before the host's first update.
  update(0, new THREE.Vector3(), new THREE.Vector3());
  return { group, obstacles, update };
}
