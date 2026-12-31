import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import {
  SITE_PLAN,
  type AssetBundle,
  type ObstacleVolume,
  type ZoneHandle,
} from "../contracts/tourContract.ts";
import { queryTerrainHeight } from "./environmentAndSky.ts";

/* ============================================================================
   Winter study & village
   ----------------------------------------------------------------------------
   Local attic axes: +Y up, -Z is the outward window / lake direction. All
   architecture uses metres and all exterior footings sample the same terrain
   height field used by the rendered world. Nothing in this module mutates the
   shared site plan or depends on wall-clock time.
   ========================================================================== */

const STUDY_YAW = SITE_PLAN.atticStudyYaw;
const DESK_TOP = 0.92;
const CLOCK_PIVOT = new THREE.Vector3(0, 0.0628, 0.015);
const BASE_HAND_ANGLES = { hour: 158.8294, minute: 298.7458, second: 24.2236 };
const TAU = Math.PI * 2;

const clamp = (v: number, lo: number, hi: number): number => Math.max(lo, Math.min(hi, v));
const deg = THREE.MathUtils.degToRad;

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
  if (srgb) tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  return tex;
}

function makeWoodTexture(): THREE.CanvasTexture {
  const rng = rngFactory(0x510d);
  return canvasTexture(512, (g, s) => {
    g.fillStyle = "#5b321e";
    g.fillRect(0, 0, s, s);
    const plankH = 64;
    for (let row = 0; row < s / plankH; row++) {
      const y = row * plankH;
      const light = row % 2 === 0;
      g.fillStyle = light ? "#69402a" : "#59321f";
      g.fillRect(0, y + 1, s, plankH - 2);
      g.strokeStyle = "rgba(20,8,3,.72)";
      g.lineWidth = 2;
      g.beginPath();
      g.moveTo(0, y);
      g.lineTo(s, y);
      g.stroke();
      for (let n = 0; n < 22; n++) {
        const yy = y + 4 + rng() * (plankH - 8);
        g.strokeStyle = `rgba(${25 + rng() * 45},${10 + rng() * 20},4,${0.08 + rng() * 0.18})`;
        g.lineWidth = 0.5 + rng() * 1.2;
        g.beginPath();
        for (let x = 0; x <= s; x += 12) {
          const wave = Math.sin(x * 0.035 + rng() * 2) * 1.6;
          if (x === 0) g.moveTo(x, yy + wave);
          else g.lineTo(x, yy + wave);
        }
        g.stroke();
      }
      for (let k = 0; k < 3; k++) {
        const x = rng() * s;
        const yy = y + rng() * plankH;
        g.strokeStyle = "rgba(30,12,5,.34)";
        g.beginPath();
        g.ellipse(x, yy, 12 + rng() * 18, 2 + rng() * 3, 0, 0, TAU);
        g.stroke();
      }
    }
  });
}

function makePlasterTexture(): THREE.CanvasTexture {
  const rng = rngFactory(0x9a57e);
  return canvasTexture(512, (g, s) => {
    g.fillStyle = "#c9bda5";
    g.fillRect(0, 0, s, s);
    const img = g.getImageData(0, 0, s, s);
    for (let i = 0; i < img.data.length; i += 4) {
      const n = (rng() - 0.5) * 22;
      img.data[i] = clamp(img.data[i] + n + 5, 0, 255);
      img.data[i + 1] = clamp(img.data[i + 1] + n + 2, 0, 255);
      img.data[i + 2] = clamp(img.data[i + 2] + n, 0, 255);
    }
    g.putImageData(img, 0, 0);
    for (let i = 0; i < 45; i++) {
      const x = rng() * s;
      const y = rng() * s;
      const r = 12 + rng() * 55;
      const grad = g.createRadialGradient(x, y, 0, x, y, r);
      grad.addColorStop(0, "rgba(83,67,48,.055)");
      grad.addColorStop(1, "rgba(83,67,48,0)");
      g.fillStyle = grad;
      g.fillRect(x - r, y - r, r * 2, r * 2);
    }
  });
}

function makeRoofTexture(): THREE.CanvasTexture {
  const rng = rngFactory(0x51A7E);
  return canvasTexture(512, (g, s) => {
    g.fillStyle = "#202b35";
    g.fillRect(0, 0, s, s);
    const rowH = 42;
    const colW = 64;
    for (let row = -1; row < s / rowH + 1; row++) {
      const offset = row % 2 ? colW * 0.5 : 0;
      for (let col = -1; col < s / colW + 1; col++) {
        const x = col * colW + offset;
        const y = row * rowH;
        const v = 30 + Math.floor(rng() * 18);
        g.fillStyle = `rgb(${v},${v + 8},${v + 14})`;
        g.fillRect(x + 1, y + 2, colW - 2, rowH - 3);
        g.strokeStyle = "rgba(7,12,17,.65)";
        g.strokeRect(x + 1, y + 2, colW - 2, rowH - 3);
        g.strokeStyle = "rgba(130,150,165,.10)";
        g.beginPath();
        g.moveTo(x + 4, y + 5);
        g.lineTo(x + colW - 4, y + 5);
        g.stroke();
      }
    }
  });
}

function makeRugTexture(): THREE.CanvasTexture {
  return canvasTexture(512, (g, s) => {
    g.fillStyle = "#4b1720";
    g.fillRect(0, 0, s, s);
    g.strokeStyle = "#b78a4a";
    g.lineWidth = 12;
    g.strokeRect(22, 22, s - 44, s - 44);
    g.lineWidth = 3;
    g.strokeRect(43, 43, s - 86, s - 86);
    g.translate(s / 2, s / 2);
    for (let k = 0; k < 16; k++) {
      g.rotate(TAU / 16);
      g.fillStyle = k % 2 ? "rgba(199,151,76,.34)" : "rgba(222,190,126,.23)";
      g.beginPath();
      g.moveTo(0, -150);
      g.lineTo(20, -58);
      g.lineTo(0, -82);
      g.lineTo(-20, -58);
      g.closePath();
      g.fill();
    }
    g.strokeStyle = "#c49a58";
    g.lineWidth = 8;
    g.beginPath();
    for (let i = 0; i <= 16; i++) {
      const a = (i / 16) * TAU;
      const r = i % 2 ? 55 : 112;
      const x = Math.cos(a) * r;
      const y = Math.sin(a) * r;
      if (i === 0) g.moveTo(x, y);
      else g.lineTo(x, y);
    }
    g.closePath();
    g.stroke();
  });
}

function makeClockTexture(): THREE.CanvasTexture {
  return canvasTexture(1024, (g, s) => {
    const c = s / 2;
    const grad = g.createRadialGradient(c * 0.8, c * 0.72, 20, c, c, c);
    grad.addColorStop(0, "#fff6d9");
    grad.addColorStop(0.75, "#dfd2ad");
    grad.addColorStop(1, "#9b835a");
    g.fillStyle = grad;
    g.fillRect(0, 0, s, s);
    g.strokeStyle = "#5c4428";
    g.lineWidth = 13;
    g.beginPath();
    g.arc(c, c, 474, 0, TAU);
    g.stroke();
    g.lineWidth = 3;
    g.beginPath();
    g.arc(c, c, 438, 0, TAU);
    g.stroke();
    for (let i = 0; i < 60; i++) {
      const a = (i / 60) * TAU;
      const major = i % 5 === 0;
      const r0 = major ? 398 : 414;
      const r1 = 435;
      g.strokeStyle = major ? "#4a3420" : "#806a46";
      g.lineWidth = major ? 7 : 3;
      g.beginPath();
      g.moveTo(c + Math.sin(a) * r0, c - Math.cos(a) * r0);
      g.lineTo(c + Math.sin(a) * r1, c - Math.cos(a) * r1);
      g.stroke();
    }
    const romans = ["XII", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI"];
    g.fillStyle = "#352518";
    g.textAlign = "center";
    g.textBaseline = "middle";
    g.font = "600 66px Georgia, serif";
    romans.forEach((text, i) => {
      const a = (i / 12) * TAU;
      g.fillText(text, c + Math.sin(a) * 328, c - Math.cos(a) * 328);
    });
    g.fillStyle = "#8a642d";
    g.font = "italic 30px Georgia, serif";
    g.fillText("FROSTVALE", c, c + 174);
    g.beginPath();
    g.arc(c, c, 16, 0, TAU);
    g.fill();
  });
}

function makeYearSignTexture(): THREE.CanvasTexture {
  return canvasTexture(1024, (g, s) => {
    const grad = g.createLinearGradient(0, 0, 0, s);
    grad.addColorStop(0, "#172835");
    grad.addColorStop(0.5, "#07131c");
    grad.addColorStop(1, "#1c2530");
    g.fillStyle = grad;
    g.fillRect(0, 0, s, s);
    g.strokeStyle = "#d9a84e";
    g.lineWidth = 18;
    g.strokeRect(25, 25, s - 50, s - 50);
    g.lineWidth = 3;
    g.strokeRect(52, 52, s - 104, s - 104);
    g.textAlign = "center";
    g.textBaseline = "middle";
    g.shadowColor = "#ffb84f";
    g.shadowBlur = 38;
    g.fillStyle = "#ffe2a0";
    g.font = "700 410px Georgia, serif";
    g.fillText("2026", s / 2, s * 0.46);
    g.shadowBlur = 12;
    g.fillStyle = "#d9b56d";
    g.font = "500 56px Georgia, serif";
    g.fillText("HAPPY NEW YEAR", s / 2, s * 0.78);
    g.fillStyle = "#f7dca0";
    for (const x of [90, s - 90]) {
      for (const y of [90, s - 90]) {
        g.beginPath();
        g.arc(x, y, 13, 0, TAU);
        g.fill();
      }
    }
  });
}

function makeSmallPlaqueTexture(): THREE.CanvasTexture {
  return canvasTexture(512, (g, s) => {
    g.fillStyle = "#14212a";
    g.fillRect(0, 0, s, s);
    g.strokeStyle = "#b78b45";
    g.lineWidth = 14;
    g.strokeRect(15, 15, s - 30, s - 30);
    g.fillStyle = "#f5cf79";
    g.textAlign = "center";
    g.textBaseline = "middle";
    g.font = "700 260px Georgia, serif";
    g.fillText("2026", s / 2, s * 0.49);
    g.fillStyle = "#c8a56a";
    g.font = "36px Georgia, serif";
    g.fillText("FROSTVALE", s / 2, s * 0.82);
  });
}

function makeGlowTexture(): THREE.CanvasTexture {
  const tex = canvasTexture(128, (g, s) => {
    const grad = g.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
    grad.addColorStop(0, "rgba(255,248,211,1)");
    grad.addColorStop(0.12, "rgba(255,193,94,.8)");
    grad.addColorStop(0.4, "rgba(255,139,43,.18)");
    grad.addColorStop(1, "rgba(255,110,20,0)");
    g.fillStyle = grad;
    g.fillRect(0, 0, s, s);
  });
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  return tex;
}

function makeSparkTexture(): THREE.CanvasTexture {
  const tex = canvasTexture(128, (g, s) => {
    const c = s / 2;
    const grad = g.createRadialGradient(c, c, 0, c, c, c);
    grad.addColorStop(0, "rgba(255,255,239,1)");
    grad.addColorStop(0.1, "rgba(255,210,115,.8)");
    grad.addColorStop(0.35, "rgba(255,157,50,.16)");
    grad.addColorStop(1, "rgba(255,130,20,0)");
    g.fillStyle = grad;
    g.fillRect(0, 0, s, s);
    g.translate(c, c);
    g.fillStyle = "rgba(255,244,202,.92)";
    g.beginPath();
    g.moveTo(0, -61);
    g.lineTo(5, -7);
    g.lineTo(60, 0);
    g.lineTo(5, 7);
    g.lineTo(0, 61);
    g.lineTo(-5, 7);
    g.lineTo(-60, 0);
    g.lineTo(-5, -7);
    g.closePath();
    g.fill();
  });
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  return tex;
}

function makeSmokeTexture(): THREE.CanvasTexture {
  const tex = canvasTexture(128, (g, s) => {
    const grad = g.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
    grad.addColorStop(0, "rgba(195,205,218,.48)");
    grad.addColorStop(0.45, "rgba(140,155,174,.18)");
    grad.addColorStop(1, "rgba(110,125,145,0)");
    g.fillStyle = grad;
    g.fillRect(0, 0, s, s);
  });
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  return tex;
}

interface MaterialLibrary {
  cobble: THREE.MeshPhysicalMaterial;
  stone: THREE.MeshStandardMaterial;
  snow: THREE.MeshStandardMaterial;
  wood: THREE.MeshStandardMaterial;
  walnut: THREE.MeshPhysicalMaterial;
  darkWood: THREE.MeshStandardMaterial;
  plaster: THREE.MeshStandardMaterial;
  roof: THREE.MeshStandardMaterial;
  gold: THREE.MeshStandardMaterial;
  iron: THREE.MeshStandardMaterial;
  windowGlow: THREE.MeshStandardMaterial;
  glass: THREE.MeshPhysicalMaterial;
  porcelain: THREE.MeshPhysicalMaterial;
  paper: THREE.MeshStandardMaterial;
  rug: THREE.MeshStandardMaterial;
  clockFace: THREE.MeshStandardMaterial;
  yearSign: THREE.MeshStandardMaterial;
  yearPlaque: THREE.MeshStandardMaterial;
  redBook: THREE.MeshStandardMaterial;
  greenBook: THREE.MeshStandardMaterial;
  blueBook: THREE.MeshStandardMaterial;
}

function pbrMaterial(
  assets: AssetBundle,
  root: string,
  options: {
    color?: number;
    roughness?: number;
    metalness?: number;
    normalScale?: number;
    clearcoat?: number;
    envMapIntensity?: number;
  } = {}
): THREE.MeshPhysicalMaterial {
  const map = assets.loadTexture(`./assets/textures/${root}_diff_1k.jpg`, { srgb: true });
  const normalMap = assets.loadTexture(`./assets/textures/${root}_nor_gl_1k.jpg`, { srgb: false });
  const roughnessMap = assets.loadTexture(`./assets/textures/${root}_rough_1k.jpg`, { srgb: false });
  return new THREE.MeshPhysicalMaterial({
    map,
    normalMap,
    roughnessMap,
    color: options.color ?? 0xffffff,
    roughness: options.roughness ?? 0.78,
    metalness: options.metalness ?? 0,
    normalScale: new THREE.Vector2(options.normalScale ?? 0.65, options.normalScale ?? 0.65),
    clearcoat: options.clearcoat ?? 0,
    clearcoatRoughness: 0.38,
    envMapIntensity: options.envMapIntensity ?? 0.75,
  });
}

function createMaterials(assets: AssetBundle): MaterialLibrary {
  const woodMap = makeWoodTexture();
  const plasterMap = makePlasterTexture();
  const roofMap = makeRoofTexture();
  const clockMap = makeClockTexture();
  const signMap = makeYearSignTexture();
  const plaqueMap = makeSmallPlaqueTexture();
  const rugMap = makeRugTexture();
  const wood = new THREE.MeshStandardMaterial({
    map: woodMap,
    bumpMap: woodMap,
    bumpScale: 0.022,
    roughness: 0.66,
    envMapIntensity: 0.7,
  });
  const darkWood = wood.clone();
  darkWood.color.set(0xbda38e);
  darkWood.roughness = 0.68;
  const walnut = new THREE.MeshPhysicalMaterial({
    map: woodMap,
    bumpMap: woodMap,
    bumpScale: 0.012,
    color: 0xb28a70,
    roughness: 0.38,
    clearcoat: 0.48,
    clearcoatRoughness: 0.25,
    envMapIntensity: 1.0,
  });
  const roof = new THREE.MeshStandardMaterial({
    map: roofMap,
    bumpMap: roofMap,
    bumpScale: 0.045,
    roughness: 0.73,
    metalness: 0.08,
    envMapIntensity: 0.72,
  });
  return {
    cobble: pbrMaterial(assets, "cobblestone_floor_01", {
      color: 0x9aa7b7,
      roughness: 0.63,
      normalScale: 0.82,
      clearcoat: 0.2,
      envMapIntensity: 0.82,
    }),
    stone: pbrMaterial(assets, "brick_pavement_02", {
      color: 0x9c9b99,
      roughness: 0.83,
      normalScale: 0.7,
      envMapIntensity: 0.58,
    }),
    snow: pbrMaterial(assets, "snow_02", {
      color: 0xe5efff,
      roughness: 0.9,
      normalScale: 0.46,
      envMapIntensity: 0.68,
    }),
    wood,
    walnut,
    darkWood,
    plaster: new THREE.MeshStandardMaterial({
      map: plasterMap,
      bumpMap: plasterMap,
      bumpScale: 0.018,
      color: 0xd0c2aa,
      roughness: 0.94,
      envMapIntensity: 0.42,
    }),
    roof,
    gold: new THREE.MeshStandardMaterial({
      color: 0xd8a84d,
      metalness: 0.82,
      roughness: 0.27,
      envMapIntensity: 1.25,
      emissive: 0x281204,
      emissiveIntensity: 0.16,
    }),
    iron: new THREE.MeshStandardMaterial({ color: 0x18212a, metalness: 0.72, roughness: 0.4 }),
    windowGlow: new THREE.MeshStandardMaterial({
      color: 0xffc879,
      emissive: 0xffa844,
      emissiveIntensity: 1.15,
      roughness: 0.35,
    }),
    glass: new THREE.MeshPhysicalMaterial({
      color: 0xb9d7e8,
      transparent: true,
      opacity: 0.1,
      roughness: 0.08,
      metalness: 0,
      depthWrite: false,
      side: THREE.DoubleSide,
      envMapIntensity: 1.1,
    }),
    porcelain: new THREE.MeshPhysicalMaterial({
      color: 0xf4eee0,
      roughness: 0.18,
      clearcoat: 0.75,
      clearcoatRoughness: 0.12,
      envMapIntensity: 1.0,
    }),
    paper: new THREE.MeshStandardMaterial({ color: 0xcfc4ab, roughness: 0.93, side: THREE.DoubleSide }),
    rug: new THREE.MeshStandardMaterial({ map: rugMap, roughness: 1, envMapIntensity: 0.25 }),
    clockFace: new THREE.MeshStandardMaterial({
      map: clockMap,
      emissiveMap: clockMap,
      emissive: 0xffdca0,
      emissiveIntensity: 0.17,
      roughness: 0.48,
      metalness: 0.03,
    }),
    yearSign: new THREE.MeshStandardMaterial({
      map: signMap,
      emissiveMap: signMap,
      emissive: 0xffc775,
      emissiveIntensity: 0.30,
      roughness: 0.32,
      metalness: 0.08,
    }),
    yearPlaque: new THREE.MeshStandardMaterial({
      map: plaqueMap,
      emissiveMap: plaqueMap,
      emissive: 0xffc76b,
      emissiveIntensity: 0.20,
      roughness: 0.35,
      metalness: 0.18,
    }),
    redBook: new THREE.MeshStandardMaterial({ color: 0x5e1e25, roughness: 0.72 }),
    greenBook: new THREE.MeshStandardMaterial({ color: 0x243e35, roughness: 0.76 }),
    blueBook: new THREE.MeshStandardMaterial({ color: 0x24364f, roughness: 0.74 }),
  };
}

/* ----------------------------- mesh helpers ------------------------------- */

function addMesh(
  parent: THREE.Object3D,
  geometry: THREE.BufferGeometry,
  material: THREE.Material,
  name: string,
  cast = true,
  receive = true
): THREE.Mesh {
  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = name;
  mesh.castShadow = cast;
  mesh.receiveShadow = receive;
  parent.add(mesh);
  return mesh;
}

function batchStaticMeshes(
  root: THREE.Group,
  skip: (mesh: THREE.Mesh) => boolean = () => false
): void {
  root.updateWorldMatrix(true, true);
  const inverseRoot = root.matrixWorld.clone().invert();
  const buckets = new Map<string, {
    material: THREE.Material;
    geometries: THREE.BufferGeometry[];
    meshes: THREE.Mesh[];
    cast: boolean;
    receive: boolean;
  }>();
  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh || (mesh as THREE.InstancedMesh).isInstancedMesh || skip(mesh)) return;
    if (Array.isArray(mesh.material) || mesh.material.transparent) return;
    const geometry = mesh.geometry.index ? mesh.geometry.toNonIndexed() : mesh.geometry.clone();
    const relative = new THREE.Matrix4().multiplyMatrices(inverseRoot, mesh.matrixWorld);
    geometry.applyMatrix4(relative);
    if (!geometry.attributes.normal) geometry.computeVertexNormals();
    if (!geometry.attributes.uv) {
      geometry.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(geometry.attributes.position.count * 2), 2));
    }
    for (const name of Object.keys(geometry.attributes)) {
      if (name !== "position" && name !== "normal" && name !== "uv") geometry.deleteAttribute(name);
    }
    geometry.morphAttributes = {};
    const key = `${mesh.material.uuid}:${mesh.castShadow}:${mesh.receiveShadow}`;
    const bucket = buckets.get(key) ?? { material: mesh.material, geometries: [], meshes: [], cast: mesh.castShadow, receive: mesh.receiveShadow };
    bucket.geometries.push(geometry);
    bucket.meshes.push(mesh);
    buckets.set(key, bucket);
  });
  let batchIndex = 0;
  buckets.forEach((bucket) => {
    const merged = mergeGeometries(bucket.geometries, false);
    if (merged) {
      const mesh = addMesh(root, merged, bucket.material, `${root.name}_static_batch_${batchIndex++}`, bucket.cast, bucket.receive);
      mesh.name = `${root.name}_static_batch_${batchIndex - 1}`;
      mesh.geometry.computeBoundingSphere();
      bucket.meshes.forEach((oldMesh) => oldMesh.removeFromParent());
    }
    bucket.geometries.forEach((geometry) => geometry.dispose());
  });
}

function applyBoxUV(geometry: THREE.BufferGeometry, scale: number): void {
  const p = geometry.attributes.position as THREE.BufferAttribute;
  const n = geometry.attributes.normal as THREE.BufferAttribute;
  const uv = geometry.attributes.uv as THREE.BufferAttribute;
  for (let i = 0; i < p.count; i++) {
    const nx = Math.abs(n.getX(i));
    const ny = Math.abs(n.getY(i));
    const nz = Math.abs(n.getZ(i));
    let u: number;
    let v: number;
    if (nx >= ny && nx >= nz) {
      u = p.getZ(i) / scale;
      v = p.getY(i) / scale;
    } else if (ny >= nx && ny >= nz) {
      u = p.getX(i) / scale;
      v = p.getZ(i) / scale;
    } else {
      u = p.getX(i) / scale;
      v = p.getY(i) / scale;
    }
    uv.setXY(i, u, v);
  }
  uv.needsUpdate = true;
}

function addBox(
  parent: THREE.Object3D,
  w: number,
  h: number,
  d: number,
  material: THREE.Material,
  x: number,
  y: number,
  z: number,
  name: string,
  uvScale = 1
): THREE.Mesh {
  const geo = new THREE.BoxGeometry(w, h, d);
  applyBoxUV(geo, uvScale);
  const mesh = addMesh(parent, geo, material, name);
  mesh.position.set(x, y, z);
  return mesh;
}

function addCylinder(
  parent: THREE.Object3D,
  rt: number,
  rb: number,
  h: number,
  segments: number,
  material: THREE.Material,
  x: number,
  y: number,
  z: number,
  name: string
): THREE.Mesh {
  const mesh = addMesh(parent, new THREE.CylinderGeometry(rt, rb, h, segments), material, name);
  mesh.position.set(x, y, z);
  return mesh;
}

function addBeamBetween(
  parent: THREE.Object3D,
  a: THREE.Vector3,
  b: THREE.Vector3,
  radius: number,
  material: THREE.Material,
  name: string,
  segments = 8
): THREE.Mesh {
  const dir = b.clone().sub(a);
  const mesh = addMesh(parent, new THREE.CylinderGeometry(radius, radius, dir.length(), segments), material, name);
  mesh.position.copy(a).add(b).multiplyScalar(0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
  return mesh;
}

function addGableWall(
  parent: THREE.Object3D,
  w: number,
  eaveY: number,
  ridgeY: number,
  depth: number,
  z: number,
  material: THREE.Material,
  name: string
): THREE.Mesh {
  const shape = new THREE.Shape();
  shape.moveTo(-w / 2, 0);
  shape.lineTo(w / 2, 0);
  shape.lineTo(0, ridgeY - eaveY);
  shape.closePath();
  const geo = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false, steps: 1 });
  const uv = geo.attributes.uv as THREE.BufferAttribute;
  const p = geo.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < p.count; i++) uv.setXY(i, p.getX(i) / 2.2, p.getY(i) / 2.2);
  const mesh = addMesh(parent, geo, material, name);
  mesh.position.set(0, eaveY, z);
  return mesh;
}

interface RoofOptions {
  w: number;
  d: number;
  eaveY: number;
  ridgeY: number;
  overhang?: number;
  name: string;
}

function addGableRoof(parent: THREE.Object3D, m: MaterialLibrary, opts: RoofOptions): void {
  const { w, d, eaveY, ridgeY, overhang = 0.48, name } = opts;
  const run = w / 2 + overhang;
  const rise = ridgeY - eaveY + 0.12;
  const slope = Math.hypot(run, rise);
  const angle = Math.atan2(rise, run);
  const roofDepth = d + overhang * 2;
  const pillows: THREE.Matrix4[] = [];
  const matrix = new THREE.Matrix4();
  const quat = new THREE.Quaternion();
  const scale = new THREE.Vector3();
  const pos = new THREE.Vector3();
  for (const side of [-1, 1]) {
    const center = new THREE.Vector3(side * run * 0.5, (eaveY + ridgeY) * 0.5, 0);
    const roof = addBox(parent, slope, 0.18, roofDepth, m.roof, center.x, center.y, 0, `${name}_slateSlope`, 1.7);
    roof.rotation.z = -side * angle;
    const normal = new THREE.Vector3(side * Math.sin(angle), Math.cos(angle), 0);
    const snowCenter = center.clone().addScaledVector(normal, 0.16);
    const cap = addBox(parent, slope * 0.995, 0.13, roofDepth * 0.998, m.snow, snowCenter.x, snowCenter.y, 0, `${name}_snowSlope`, 1.9);
    cap.rotation.z = -side * angle;
    const eave = addBox(parent, 0.17, 0.22, roofDepth, m.darkWood, side * run, eaveY - 0.04, 0, `${name}_eaveBeam`, 1.2);
    eave.rotation.z = -side * angle;
    for (let z = -d / 2 - 0.25; z <= d / 2 + 0.25; z += 0.72) {
      pos.set(side * (run - 0.04), eaveY + 0.16, z);
      scale.set(0.48 + (Math.sin(z * 7.3) + 1) * 0.08, 0.18, 0.53);
      matrix.compose(pos, quat, scale);
      pillows.push(matrix.clone());
    }
  }
  addBox(parent, 0.34, 0.24, roofDepth + 0.08, m.snow, 0, ridgeY + 0.18, 0, `${name}_ridgeSnow`, 1.4);
  const pillowMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 8, 5), m.snow, pillows.length);
  pillowMesh.name = `${name}_softSnowPillows`;
  pillowMesh.castShadow = true;
  pillowMesh.receiveShadow = true;
  pillows.forEach((mat, i) => pillowMesh.setMatrixAt(i, mat));
  pillowMesh.instanceMatrix.needsUpdate = true;
  parent.add(pillowMesh);
}

function addWindow(
  parent: THREE.Object3D,
  m: MaterialLibrary,
  x: number,
  y: number,
  z: number,
  w: number,
  h: number,
  yaw = 0,
  name = "warmWindow",
  shutters = false
): THREE.Group {
  const g = new THREE.Group();
  g.name = name;
  g.position.set(x, y, z);
  g.rotation.y = yaw;
  parent.add(g);
  addBox(g, w, h, 0.055, m.windowGlow, 0, 0, 0, `${name}_glass`, 1);
  addBox(g, 0.1, h + 0.18, 0.13, m.darkWood, -w / 2 - 0.04, 0, 0.055, `${name}_jambL`, 0.7);
  addBox(g, 0.1, h + 0.18, 0.13, m.darkWood, w / 2 + 0.04, 0, 0.055, `${name}_jambR`, 0.7);
  addBox(g, w + 0.2, 0.1, 0.13, m.darkWood, 0, h / 2 + 0.04, 0.055, `${name}_head`, 0.7);
  addBox(g, w + 0.32, 0.12, 0.34, m.darkWood, 0, -h / 2 - 0.07, 0.1, `${name}_sill`, 0.7);
  addBox(g, 0.055, h, 0.08, m.darkWood, 0, 0, 0.07, `${name}_mullion`, 0.7);
  addBox(g, w, 0.055, 0.08, m.darkWood, 0, 0.06, 0.07, `${name}_transom`, 0.7);
  addBox(g, w * 0.94, 0.07, 0.3, m.snow, 0, -h / 2 + 0.015, 0.13, `${name}_sillSnow`, 0.8);
  if (shutters) {
    for (const side of [-1, 1]) {
      const shutter = addBox(g, w * 0.34, h * 0.96, 0.07, m.wood, side * (w * 0.72), 0, -0.015, `${name}_shutter`, 0.65);
      shutter.rotation.y = side * 0.12;
      for (const yy of [-h * 0.27, h * 0.27]) {
        addBox(g, w * 0.32, 0.07, 0.09, m.darkWood, side * (w * 0.72), yy, 0.04, `${name}_shutterBrace`, 0.7);
      }
    }
  }
  return g;
}

function addTimberCornerFrame(parent: THREE.Object3D, m: MaterialLibrary, w: number, d: number, h: number): void {
  for (const x of [-w / 2, w / 2]) {
    for (const z of [-d / 2, d / 2]) {
      addBox(parent, 0.2, h + 0.12, 0.2, m.darkWood, x, h / 2, z, "oakCornerPost", 0.8);
    }
  }
  for (const y of [0.18, h * 0.49, h - 0.05]) {
    addBox(parent, w + 0.28, 0.18, 0.2, m.darkWood, 0, y, d / 2 + 0.035, "oakFrontRail", 0.8);
    addBox(parent, w + 0.28, 0.18, 0.2, m.darkWood, 0, y, -d / 2 - 0.035, "oakBackRail", 0.8);
    addBox(parent, 0.2, 0.18, d, m.darkWood, w / 2 + 0.035, y, 0, "oakSideRail", 0.8);
    addBox(parent, 0.2, 0.18, d, m.darkWood, -w / 2 - 0.035, y, 0, "oakSideRail", 0.8);
  }
}

interface ChaletOptions {
  name: string;
  w: number;
  d: number;
  levels: 1 | 2;
  foundationBottom: number;
  m: MaterialLibrary;
  parent: THREE.Object3D;
  elaborate?: boolean;
}

function createChalet(opts: ChaletOptions): THREE.Group {
  const { name, w, d, levels, foundationBottom, m, parent } = opts;
  const g = new THREE.Group();
  g.name = name;
  parent.add(g);
  const h = levels === 2 ? 5.75 : 4.75;
  const ridge = h + (levels === 2 ? 2.45 : 2.15);
  addBox(g, w + 0.3, -foundationBottom, d + 0.3, m.stone, 0, foundationBottom / 2, 0, `${name}_retainingFoundation`, 1.25);
  addBox(g, w, h, d, m.plaster, 0, h / 2, 0, `${name}_solidWalls`, 2.1);
  addBox(g, w + 0.06, 0.72, d + 0.06, m.wood, 0, 0.36, 0, `${name}_oakWainscot`, 1.1);
  addTimberCornerFrame(g, m, w, d, h);
  addGableWall(g, w, h, ridge, 0.2, d / 2 - 0.2, m.plaster, `${name}_frontClosedGable`);
  addGableWall(g, w, h, ridge, 0.2, -d / 2, m.plaster, `${name}_backClosedGable`);
  for (const z of [-d / 2 - 0.055, d / 2 + 0.055]) {
    addBeamBetween(g, new THREE.Vector3(-w / 2, h + 0.03, z), new THREE.Vector3(0, ridge - 0.05, z), 0.09, m.darkWood, `${name}_gableRafter`);
    addBeamBetween(g, new THREE.Vector3(w / 2, h + 0.03, z), new THREE.Vector3(0, ridge - 0.05, z), 0.09, m.darkWood, `${name}_gableRafter`);
    addBox(g, 0.16, ridge - h, 0.16, m.darkWood, 0, h + (ridge - h) / 2, z, `${name}_kingPost`, 0.8);
    addBox(g, w * 0.82, 0.14, 0.16, m.darkWood, 0, h + 0.62, z, `${name}_gableTie`, 0.8);
  }
  addGableRoof(g, m, { w, d, eaveY: h, ridgeY: ridge, overhang: 0.52, name });

  const door = addBox(g, 1.08, 2.15, 0.11, m.darkWood, 0, 1.075, d / 2 + 0.07, `${name}_frontDoor`, 0.7);
  for (let y = 0.28; y < 2.0; y += 0.28) addBox(door, 0.88, 0.035, 0.035, m.gold, 0, y - 1.075, 0.07, `${name}_doorPlank`, 0.4);
  const handle = addMesh(g, new THREE.SphereGeometry(0.055, 10, 6), m.gold, `${name}_doorLatch`);
  handle.position.set(0.37, 1.05, d / 2 + 0.17);
  const winW = w > 6 ? 1.15 : 0.96;
  for (const x of [-w * 0.29, w * 0.29]) {
    addWindow(g, m, x, 1.4, d / 2 + 0.07, winW, 1.15, 0, `${name}_lowerWindow`, true);
  }
  const upperY = levels === 2 ? 4.25 : 3.35;
  for (const x of [-w * 0.26, w * 0.26]) {
    addWindow(g, m, x, upperY, d / 2 + 0.07, winW, 1.2, 0, `${name}_upperWindow`, true);
  }
  for (const side of [-1, 1]) {
    const yaw = side * Math.PI / 2;
    addWindow(g, m, side * (w / 2 + 0.07), 1.45, 0.55, 1.0, 1.1, yaw, `${name}_sideWindow`, false);
    if (levels === 2) addWindow(g, m, side * (w / 2 + 0.07), 4.2, -0.65, 1.05, 1.2, yaw, `${name}_sideUpperWindow`, false);
  }

  // Deep stone entry steps extend below the foundation datum, never floating.
  for (let i = 0; i < 3; i++) {
    const top = -i * 0.19;
    const bottom = Math.min(foundationBottom + 0.12, top - 0.55);
    addBox(g, 1.7 + i * 0.28, top - bottom, 0.52, m.stone, 0, (top + bottom) / 2, d / 2 + 0.38 + i * 0.44, `${name}_entryStep${i}`, 0.9);
  }
  if (levels === 2) {
    const balconyY = 2.62;
    addBox(g, w * 0.86, 0.16, 0.78, m.wood, 0, balconyY, d / 2 + 0.42, `${name}_balconyDeck`, 0.8);
    for (let x = -w * 0.39; x <= w * 0.39; x += 0.36) {
      addBox(g, 0.065, 0.83, 0.065, m.darkWood, x, balconyY + 0.48, d / 2 + 0.77, `${name}_baluster`, 0.5);
    }
    addBox(g, w * 0.84, 0.1, 0.11, m.darkWood, 0, balconyY + 0.92, d / 2 + 0.77, `${name}_handrail`, 0.6);
  }

  const chimneyX = w * 0.24;
  const chimneyZ = -d * 0.18;
  const chimneyBase = ridge - 0.75;
  addBox(g, 0.72, 2.25, 0.72, m.stone, chimneyX, chimneyBase + 1.0, chimneyZ, `${name}_chimney`, 0.85);
  addBox(g, 0.9, 0.18, 0.9, m.stone, chimneyX, chimneyBase + 2.14, chimneyZ, `${name}_chimneyCap`, 0.85);
  addBox(g, 0.56, 0.06, 0.56, m.iron, chimneyX, chimneyBase + 2.25, chimneyZ, `${name}_chimneySoot`, 0.6);
  batchStaticMeshes(g);
  return g;
}

/* --------------------------- attic study ---------------------------------- */

interface AlarmRig {
  root: THREE.Group;
  hour: THREE.Group;
  minute: THREE.Group;
  second: THREE.Group;
}

interface SmokePuff {
  sprite: THREE.Sprite;
  base: THREE.Vector3;
  offset: number;
}

interface StudyRig {
  group: THREE.Group;
  alarm: AlarmRig;
  flameMaterials: THREE.MeshStandardMaterial[];
  glowSprites: THREE.Sprite[];
  smoke: SmokePuff[];
  deskLight: THREE.PointLight;
  roomLight: THREE.PointLight;
}

function collectFlameMaterials(root: THREE.Object3D, into: Set<THREE.MeshStandardMaterial>): void {
  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh) return;
    const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (const mat of materials) {
      if (mat instanceof THREE.MeshStandardMaterial && /flame|wick|glow/i.test(mat.name)) {
        into.add(mat);
      }
    }
  });
}

function prepareAlarmClock(assets: AssetBundle): AlarmRig {
  const source = assets.spawnProp("alarm_clock_01");
  const root = new THREE.Group();
  root.name = "CC0_vintage_alarm_clock_11_58";
  if (source) root.add(source);
  else {
    addCylinder(root, 0.12, 0.12, 0.08, 24, mGoldFallback(), 0, 0.08, 0, "clockFallsBackToBrassCase");
  }
  const makePivot = (name: string): THREE.Group => {
    const pivot = new THREE.Group();
    pivot.name = `${name}_truePivot`;
    pivot.position.copy(CLOCK_PIVOT);
    root.add(pivot);
    const hand = root.getObjectByName(name);
    if (hand) {
      hand.removeFromParent();
      hand.position.set(0, -CLOCK_PIVOT.y, -CLOCK_PIVOT.z);
      hand.rotation.set(0, 0, 0);
      pivot.add(hand);
    }
    return pivot;
  };
  return { root, hour: makePivot("houd_hand"), minute: makePivot("minute_hand"), second: makePivot("second_hand") };
}

function mGoldFallback(): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({ color: 0xb88a3d, metalness: 0.8, roughness: 0.3 });
}

function setAlarmTime(rig: AlarmRig, timeSec: number): void {
  const desired = {
    hour: 359,
    minute: 348,
    second: (timeSec % 60) * 6,
  };
  rig.hour.rotation.z = -deg(desired.hour - BASE_HAND_ANGLES.hour);
  rig.minute.rotation.z = -deg(desired.minute - BASE_HAND_ANGLES.minute);
  rig.second.rotation.z = -deg(desired.second - BASE_HAND_ANGLES.second);
}

function addPlaque(
  parent: THREE.Object3D,
  material: THREE.Material,
  frameMaterial: THREE.Material,
  w: number,
  h: number,
  d: number,
  x: number,
  y: number,
  z: number,
  name: string
): THREE.Group {
  const g = new THREE.Group();
  g.name = name;
  g.position.set(x, y, z);
  parent.add(g);
  addBox(g, w, h, d, frameMaterial, 0, 0, 0, `${name}_solidFrame`, 0.6);
  const face = addMesh(g, new THREE.PlaneGeometry(w * 0.94, h * 0.88), material, `${name}_printedFace`, false, true);
  face.position.z = d / 2 + 0.006;
  return g;
}

function addCasement(
  parent: THREE.Object3D,
  m: MaterialLibrary,
  hingeX: number,
  direction: 1 | -1,
  angle: number,
  name: string
): THREE.Group {
  const g = new THREE.Group();
  g.name = name;
  g.position.set(hingeX, 2.53, -4.38);
  g.rotation.y = angle;
  parent.add(g);
  const w = 2.62;
  const h = 2.62;
  const cx = direction * w * 0.5;
  addBox(g, 0.11, h + 0.12, 0.12, m.darkWood, 0, 0, 0, `${name}_hingeStile`, 0.65);
  addBox(g, 0.11, h + 0.12, 0.12, m.darkWood, direction * w, 0, 0, `${name}_outerStile`, 0.65);
  addBox(g, w, 0.11, 0.12, m.darkWood, cx, h / 2, 0, `${name}_topRail`, 0.65);
  addBox(g, w, 0.11, 0.12, m.darkWood, cx, -h / 2, 0, `${name}_bottomRail`, 0.65);
  addBox(g, w - 0.16, h - 0.16, 0.025, m.glass, cx, 0, -0.018, `${name}_clearOpenGlass`, 1);
  addBox(g, 0.055, h - 0.1, 0.08, m.darkWood, cx, 0, 0.045, `${name}_slenderMullion`, 0.55);
  addBox(g, w - 0.1, 0.055, 0.08, m.darkWood, cx, 0.12, 0.045, `${name}_transom`, 0.55);
  for (const yy of [-h * 0.36, h * 0.36]) {
    const hinge = addCylinder(g, 0.055, 0.055, 0.25, 12, m.gold, 0, yy, 0, `${name}_brassHinge`);
    hinge.rotation.z = 0;
  }
  addBox(g, 0.06, 0.22, 0.09, m.gold, direction * (w - 0.16), -0.1, 0.11, `${name}_latch`, 0.4);
  return g;
}

function addBookshelf(parent: THREE.Object3D, m: MaterialLibrary): void {
  const g = new THREE.Group();
  g.name = "study_bound_bookcase";
  g.position.set(-4.68, 0, 1.25);
  g.rotation.y = Math.PI / 2;
  parent.add(g);
  addBox(g, 2.5, 2.9, 0.36, m.darkWood, 0, 1.45, 0, "bookcase_back", 0.8);
  for (const x of [-1.25, 1.25]) addBox(g, 0.14, 3.0, 0.56, m.walnut, x, 1.5, 0.1, "bookcase_side", 0.65);
  for (let shelf = 0; shelf < 5; shelf++) {
    const y = 0.12 + shelf * 0.65;
    addBox(g, 2.55, 0.11, 0.62, m.walnut, 0, y, 0.12, "bookcase_shelf", 0.65);
    for (let i = 0; i < 9; i++) {
      const h = 0.34 + ((i * 7 + shelf * 3) % 5) * 0.035;
      const w = 0.12 + ((i + shelf) % 3) * 0.025;
      const mat = [m.redBook, m.greenBook, m.blueBook][(i + shelf) % 3];
      const book = addBox(g, w, h, 0.35, mat, -1.02 + i * 0.245, y + 0.065 + h / 2, 0.18, "boundVolume", 0.4);
      book.rotation.z = i === 7 ? -0.11 : 0;
      addBox(book, w * 0.75, 0.018, 0.012, m.gold, 0, h * 0.28, 0.183, "giltBookLine", 0.2);
    }
  }
}

function addWritingSet(parent: THREE.Object3D, m: MaterialLibrary): void {
  addBox(parent, 0.72, 0.012, 0.48, m.paper, -0.55, DESK_TOP + 0.009, -0.12, "letter_stock", 0.5);
  for (let i = 0; i < 6; i++) {
    addBox(parent, 0.48 - (i % 3) * 0.05, 0.003, 0.008, m.iron, -0.56, DESK_TOP + 0.017, -0.25 + i * 0.052, "inkedLetterLine", 0.2);
  }
  addCylinder(parent, 0.07, 0.085, 0.105, 16, m.iron, -1.03, DESK_TOP + 0.055, -0.17, "inkwell");
  addCylinder(parent, 0.045, 0.045, 0.025, 16, m.gold, -1.03, DESK_TOP + 0.12, -0.17, "inkwell_lid");
  addBeamBetween(
    parent,
    new THREE.Vector3(-0.98, DESK_TOP + 0.13, -0.14),
    new THREE.Vector3(-0.64, DESK_TOP + 0.58, -0.25),
    0.009,
    m.paper,
    "quill_shaft",
    6
  );
  const feather = addMesh(parent, new THREE.ConeGeometry(0.055, 0.32, 7), m.paper, "quill_feather");
  feather.position.set(-0.71, DESK_TOP + 0.43, -0.23);
  feather.rotation.z = -0.55;
}

function addStudyChair(parent: THREE.Object3D, m: MaterialLibrary, x: number, z: number, yaw: number): void {
  const g = new THREE.Group();
  g.name = "walnut_reading_chair";
  g.position.set(x, 0.025, z);
  g.rotation.y = yaw;
  parent.add(g);
  addBox(g, 0.86, 0.13, 0.82, m.walnut, 0, 0.52, 0, "chair_seat", 0.6);
  for (const xx of [-0.34, 0.34]) {
    for (const zz of [-0.3, 0.3]) addBox(g, 0.1, 0.52, 0.1, m.darkWood, xx, 0.26, zz, "chair_leg", 0.5);
  }
  for (const xx of [-0.36, 0.36]) addBox(g, 0.11, 1.28, 0.11, m.darkWood, xx, 0.93, -0.32, "chair_backPost", 0.5);
  for (let i = 0; i < 4; i++) addBox(g, 0.68, 0.12, 0.09, m.walnut, 0, 0.78 + i * 0.22, -0.32, "chair_backSlat", 0.5);
  addBox(g, 0.72, 0.09, 0.65, m.rug, 0, 0.61, 0.02, "chair_cushion", 0.5);
}

function createStudy(assets: AssetBundle, m: MaterialLibrary): StudyRig {
  const g = new THREE.Group();
  g.name = "AtticStudy_LocalMinusZ_IsLakeView";
  g.position.copy(SITE_PLAN.atticStudyOrigin);
  g.rotation.y = STUDY_YAW;

  const W = 10.4;
  const D = 8.4;
  const H = 4.9;
  const openingW = 5.6;
  const openingBottom = 1.15;
  const openingTop = 3.9;
  const frontZ = -D / 2;
  const wallT = 0.26;
  const foundationBottom = -1.35;

  addBox(g, W + 0.55, -foundationBottom + 0.08, D + 0.55, m.stone, 0, (foundationBottom - 0.08) / 2, 0, "study_stone_platform", 1.35);
  addBox(g, W, 0.16, D, m.wood, 0, -0.08, 0, "study_walnut_floor", 1.15);
  addBox(g, W, openingBottom, wallT, m.plaster, 0, openingBottom / 2, frontZ, "study_front_below_open_window", 2.0);
  const sideW = (W - openingW) / 2;
  for (const side of [-1, 1]) {
    addBox(g, sideW, H, wallT, m.plaster, side * (openingW / 2 + sideW / 2), H / 2, frontZ, "study_front_side_pier", 2.0);
  }
  addBox(g, W, H - openingTop, wallT, m.plaster, 0, (H + openingTop) / 2, frontZ, "study_front_above_open_window", 2.0);
  for (const side of [-1, 1]) {
    addBox(g, wallT, H, D, m.plaster, side * W / 2, H / 2, 0, "study_solid_side_wall", 2.0);
    addBox(g, 0.12, 1.02, D - 0.35, m.wood, side * (W / 2 - 0.19), 0.51, 0, "study_interior_wainscot", 0.9);
    for (const z of [-D / 2, 0, D / 2]) {
      addBox(g, 0.22, H, 0.22, m.darkWood, side * (W / 2 - 0.09), H / 2, z, "study_oak_upright", 0.8);
    }
    for (const y of [0.22, 1.06, 3.95, 4.78]) {
      addBox(g, 0.18, 0.18, D, m.darkWood, side * (W / 2 - 0.18), y, 0, "study_side_horizontal_beam", 0.8);
    }
  }
  addBox(g, W, H, wallT, m.plaster, 0, H / 2, D / 2, "study_rear_wall", 2.0);
  addBox(g, W, 1.02, 0.12, m.wood, 0, 0.51, D / 2 - 0.19, "study_rear_wainscot", 0.9);
  for (const x of [-W / 2 + 0.1, 0, W / 2 - 0.1]) {
    addBox(g, 0.2, H, 0.18, m.darkWood, x, H / 2, D / 2 - 0.17, "study_rear_oak_frame", 0.8);
  }
  addGableWall(g, W, H, 7.35, 0.2, frontZ - 0.2, m.plaster, "study_front_closed_gable");
  addGableWall(g, W, H, 7.35, 0.2, D / 2 - 0.2, m.plaster, "study_rear_closed_gable");
  addBox(g, W, 0.12, D, m.wood, 0, 4.83, 0, "study_ceiling", 1.2);
  for (const z of [-3.5, -1.25, 1.25, 3.5]) {
    addBox(g, W, 0.22, 0.22, m.darkWood, 0, 4.65, z, "study_exposed_ceiling_beam", 0.85);
  }
  addGableRoof(g, m, { w: W, d: D, eaveY: H, ridgeY: 7.35, overhang: 0.58, name: "study" });

  // True jambs stay inside the wall void. Decorative interior and exterior
  // crowns sit on different proud planes, with no coincident wall faces.
  for (const side of [-1, 1]) {
    const x = side * (openingW / 2 - 0.07);
    addBox(g, 0.14, openingTop - openingBottom, 0.18, m.darkWood, x, (openingTop + openingBottom) / 2, frontZ + 0.01, "study_internal_window_jamb", 0.7);
    addBox(g, 0.24, openingTop - openingBottom + 0.34, 0.18, m.wood, side * (openingW / 2 + 0.13), (openingTop + openingBottom) / 2, -4.005, "study_interior_proud_crown", 0.75);
    addBox(g, 0.25, openingTop - openingBottom + 0.34, 0.16, m.wood, side * (openingW / 2 + 0.14), (openingTop + openingBottom) / 2, -4.405, "study_exterior_proud_crown", 0.75);
  }
  addBox(g, openingW, 0.14, 0.18, m.darkWood, 0, openingTop - 0.07, frontZ + 0.01, "study_internal_jamb_head", 0.7);
  addBox(g, openingW, 0.14, 0.18, m.darkWood, 0, openingBottom + 0.07, frontZ + 0.01, "study_internal_jamb_sill", 0.7);
  addBox(g, 6.25, 0.22, 0.18, m.wood, 0, 4.01, -4.005, "study_interior_crown_head", 0.75);
  addBox(g, 6.28, 0.23, 0.16, m.wood, 0, 4.015, -4.405, "study_exterior_crown_head", 0.75);
  addBox(g, 6.35, 0.17, 0.68, m.walnut, 0, 1.105, -3.89, "study_deep_interior_sill", 0.8);
  addBox(g, 6.4, 0.18, 0.48, m.wood, 0, 1.075, -4.47, "study_exterior_sill", 0.8);
  addBox(g, 6.12, 0.10, 0.4, m.snow, 0, 1.205, -4.48, "study_sill_snow_cap", 1.0);
  addCasement(g, m, -openingW / 2 + 0.07, 1, deg(105), "study_left_open_casement");
  addCasement(g, m, openingW / 2 - 0.07, -1, deg(-105), "study_right_open_casement");

  // Gable trusses and exterior log courses make both study and wing legible.
  for (const z of [frontZ - 0.23, D / 2 + 0.04]) {
    addBeamBetween(g, new THREE.Vector3(-W / 2, H + 0.05, z), new THREE.Vector3(0, 7.27, z), 0.1, m.darkWood, "study_gable_rafter");
    addBeamBetween(g, new THREE.Vector3(W / 2, H + 0.05, z), new THREE.Vector3(0, 7.27, z), 0.1, m.darkWood, "study_gable_rafter");
    addBox(g, 0.16, 2.35, 0.16, m.darkWood, 0, 6.05, z, "study_gable_kingpost", 0.75);
  }
  for (const side of [-1, 1]) {
    for (let y = 0.32; y < H; y += 0.38) {
      addBox(g, 0.13, 0.13, D + 0.12, m.wood, side * (W / 2 + 0.06), y, 0, "study_exterior_log_course", 0.85);
    }
  }
  addBox(g, 1.25, 2.35, 0.12, m.darkWood, 3.65, 1.175, D / 2 + 0.17, "study_rear_entry_door", 0.75);
  addWindow(g, m, -2.7, 2.15, D / 2 + 0.17, 1.2, 1.35, Math.PI, "study_rear_window", true);

  // A full second storey is attached only at the rear corner, outside the
  // outward window sightline and visible as part of the wide cabin complex.
  const cabin = createChalet({
    name: "AdjoiningCabin_TwoStorey",
    w: 7.2,
    d: 6.4,
    levels: 2,
    foundationBottom: -1.75,
    m,
    parent: g,
    elaborate: true,
  });
  cabin.position.set(6.5, -0.04, 7.0);
  addBox(g, 2.3, 4.4, 1.1, m.darkWood, 4.25, 2.2, 4.35, "cabin_enclosed_connector", 0.8);
  addBox(g, 2.65, 0.2, 1.45, m.snow, 4.25, 4.48, 4.35, "connector_snow_cap", 0.8);

  const smoke: SmokePuff[] = [];
  const smokeMap = makeSmokeTexture();
  const chimneyBase = 5.75 + 2.45 - 0.75;
  for (let i = 0; i < 8; i++) {
    const mat = new THREE.SpriteMaterial({
      map: smokeMap,
      color: 0xaebbd0,
      transparent: true,
      opacity: 0,
      depthWrite: false,
    });
    const sprite = new THREE.Sprite(mat);
    sprite.name = "cabin_chimney_smoke";
    const base = new THREE.Vector3(7.2 * 0.24, chimneyBase + 2.35, -6.4 * 0.18);
    sprite.position.copy(base);
    sprite.scale.set(0.7, 0.7, 1);
    cabin.add(sprite);
    smoke.push({ sprite, base, offset: i / 8 });
  }

  const rug = addBox(g, 5.5, 0.026, 3.4, m.rug, 0, 0.013, -0.3, "study_handwoven_rug", 1);
  rug.castShadow = false;
  addBookshelf(g, m);

  // Desk joinery: polished top, inset apron, four grounded legs, lower stretchers.
  addBox(g, 4.6, 0.14, 1.75, m.walnut, 0, DESK_TOP - 0.07, -0.75, "study_polished_walnut_desktop", 0.9);
  addBox(g, 4.35, 0.25, 0.10, m.walnut, 0, 0.71, 0.04, "desk_front_apron", 0.65);
  addBox(g, 4.35, 0.25, 0.10, m.walnut, 0, 0.71, -1.54, "desk_rear_apron", 0.65);
  for (const x of [-1.95, 1.95]) {
    for (const z of [-1.4, -0.1]) {
      addBox(g, 0.17, 0.77, 0.17, m.walnut, x, 0.411, z, "desk_grounded_leg", 0.55);
    }
    addBox(g, 0.12, 0.12, 1.3, m.darkWood, x, 0.25, -0.75, "desk_side_stretcher", 0.55);
  }
  addBox(g, 3.9, 0.12, 0.12, m.darkWood, 0, 0.25, -1.4, "desk_long_stretcher", 0.55);

  addPlaque(g, m.yearSign, m.gold, 1.45, 0.52, 0.10, 0, DESK_TOP + 0.34, -1.12, "desk_2026_centrepiece");
  addBox(g, 1.74, 0.08, 0.42, m.gold, 0, DESK_TOP + 0.04, -1.12, "year_plaque_brass_foot", 0.55);
  for (const x of [-0.66, 0.66]) {
    const finial = addMesh(g, new THREE.SphereGeometry(0.04, 12, 8), m.gold, "year_plaque_finial");
    finial.position.set(x, DESK_TOP + 0.63, -1.12);
  }

  const clock = prepareAlarmClock(assets);
  clock.root.position.set(-0.72, DESK_TOP + 0.002, -0.50);
  clock.root.scale.setScalar(2.15);
  g.add(clock.root);

  const tea = assets.spawnProp("tea_set_01");
  if (tea) {
    tea.name = "CC0_porcelain_tea_set_on_clear_walnut";
    tea.position.set(0.92, DESK_TOP + 0.003, -0.20);
    tea.scale.setScalar(1.34);
    tea.rotation.y = -0.25;
    g.add(tea);
  }
  const books = assets.spawnProp("book_encyclopedia_set_01");
  if (books) {
    books.name = "CC0_bound_encyclopaedia_stack";
    books.position.set(0.25, DESK_TOP + 0.003, -0.82);
    books.scale.setScalar(0.68);
    books.rotation.y = 0.16;
    g.add(books);
  }
  const oilLamp = assets.spawnProp("vintage_oil_lamp");
  if (oilLamp) {
    oilLamp.name = "CC0_porcelain_oil_lamp";
    oilLamp.position.set(-0.82, DESK_TOP + 0.002, -1.18);
    oilLamp.scale.setScalar(0.70);
    g.add(oilLamp);
  }
  const candles = assets.spawnProp("brass_candleholders");
  if (candles) {
    candles.name = "CC0_three_branch_brass_candelabrum";
    candles.position.set(1.35, DESK_TOP + 0.002, -1.17);
    candles.scale.setScalar(1.2);
    g.add(candles);
  }
  addWritingSet(g, m);
  addStudyChair(g, m, 3.15, 0.15, -Math.PI * 0.63);
  addStudyChair(g, m, -3.1, -2.55, Math.PI * 0.85);

  const glowMap = makeGlowTexture();
  const glowSprites: THREE.Sprite[] = [];
  const glowPositions = [
    new THREE.Vector3(-0.82, DESK_TOP + 0.25, -1.18),
    new THREE.Vector3(1.35, DESK_TOP + 0.26, -1.15),
    new THREE.Vector3(0, 1.62, -1.0),
  ];
  glowPositions.forEach((p, i) => {
    const mat = new THREE.SpriteMaterial({
      map: glowMap,
      color: 0xffbd6a,
      transparent: true,
      opacity: i === 2 ? 0.15 : 0.34,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const sprite = new THREE.Sprite(mat);
    sprite.name = "study_candle_halo";
    sprite.position.copy(p);
    sprite.scale.setScalar(i === 2 ? 0.65 : 0.42);
    g.add(sprite);
    glowSprites.push(sprite);
  });

  const roomLight = new THREE.PointLight(0xffb66d, 19, 12, 2);
  roomLight.name = "warm_study_room_light";
  roomLight.position.set(0, 2.75, 1.0);
  g.add(roomLight);
  const deskLight = new THREE.PointLight(0xffc27a, 4.2, 6.5, 2);
  deskLight.name = "warm_desk_light";
  deskLight.position.set(0, 1.75, -0.65);
  g.add(deskLight);
  const cabinLight = new THREE.PointLight(0xffa852, 12, 9, 2);
  cabinLight.name = "cabin_porch_light";
  cabinLight.position.set(5.8, 2.7, 4.1);
  g.add(cabinLight);

  const flameMaterials = new Set<THREE.MeshStandardMaterial>();
  [clock.root, tea, books, oilLamp, candles].forEach((obj) => {
    if (obj) collectFlameMaterials(obj, flameMaterials);
  });
  setAlarmTime(clock, 0);
  return { group: g, alarm: clock, flameMaterials: [...flameMaterials], glowSprites, smoke, deskLight, roomLight };
}

/* ------------------------- street & site grounding ------------------------ */

interface StreetFrame {
  center: THREE.Vector3;
  tangent: THREE.Vector3;
  side: THREE.Vector3;
  yaw: number;
}

function streetRaw(t: number, out: THREE.Vector3): THREE.Vector3 {
  const x = -116 + 108 * t;
  const z = 96 + 20 * t + 4.8 * Math.sin(Math.PI * t) + 0.45 * Math.sin(TAU * t);
  return out.set(x, 0, z);
}

function streetFrame(t: number): StreetFrame {
  const tt = clamp(t, 0, 1);
  const center = streetRaw(tt, new THREE.Vector3());
  const a = streetRaw(clamp(tt - 0.001, 0, 1), new THREE.Vector3());
  const b = streetRaw(clamp(tt + 0.001, 0, 1), new THREE.Vector3());
  const tangent = b.sub(a).setY(0).normalize();
  const side = new THREE.Vector3(tangent.z, 0, -tangent.x).normalize();
  return { center, tangent, side, yaw: Math.atan2(tangent.x, tangent.z) };
}

function addBellLayby(parent: THREE.Object3D, m: MaterialLibrary): void {
  const center = SITE_PLAN.roadsideBellCenter;
  const rings = 10;
  const sectors = 72;
  const radius = 5.1;
  const positions: number[] = [center.x, queryTerrainHeight(center.x, center.z) + 0.24, center.z];
  const uvs: number[] = [center.x / 4.2, center.z / 4.2];
  const indices: number[] = [];
  const heightAt = (x: number, z: number, r: number): number => queryTerrainHeight(x, z) + 0.24 - 0.025 * (r / radius);
  for (let ring = 1; ring <= rings; ring++) {
    const r = (ring / rings) * radius;
    for (let sector = 0; sector < sectors; sector++) {
      const a = (sector / sectors) * TAU;
      const x = center.x + Math.cos(a) * r;
      const z = center.z + Math.sin(a) * r;
      positions.push(x, heightAt(x, z, r), z);
      uvs.push(x / 4.2, z / 4.2);
    }
  }
  for (let sector = 0; sector < sectors; sector++) {
    const next = (sector + 1) % sectors;
    indices.push(0, 1 + next, 1 + sector);
  }
  for (let ring = 1; ring < rings; ring++) {
    const inner = 1 + (ring - 1) * sectors;
    const outer = 1 + ring * sectors;
    for (let sector = 0; sector < sectors; sector++) {
      const next = (sector + 1) % sectors;
      const a = inner + sector;
      const b = inner + next;
      const c = outer + sector;
      const d = outer + next;
      indices.push(a, b, c, b, d, c);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  addMesh(parent, geometry, m.cobble, "bell_retaining_cobblestone_layby", false, true);

  const skirtPositions: number[] = [];
  const skirtUvs: number[] = [];
  const skirtIndices: number[] = [];
  for (let j = 0; j <= sectors; j++) {
    const a = (j / sectors) * TAU;
    const r = radius;
    const x = center.x + Math.cos(a) * r;
    const z = center.z + Math.sin(a) * r;
    const top = heightAt(x, z, r);
    const bottom = queryTerrainHeight(x, z) - 0.62;
    skirtPositions.push(x, top, z, x, bottom, z);
    skirtUvs.push(j / 12, 0, j / 12, 0.6);
    if (j < sectors) {
      const i = j * 2;
      skirtIndices.push(i, i + 1, i + 2, i + 2, i + 1, i + 3);
    }
  }
  const skirtGeo = new THREE.BufferGeometry();
  skirtGeo.setAttribute("position", new THREE.Float32BufferAttribute(skirtPositions, 3));
  skirtGeo.setAttribute("uv", new THREE.Float32BufferAttribute(skirtUvs, 2));
  skirtGeo.setIndex(skirtIndices);
  skirtGeo.computeVertexNormals();
  const skirtMat = m.stone.clone();
  skirtMat.side = THREE.DoubleSide;
  addMesh(parent, skirtGeo, skirtMat, "bell_layby_deep_stone_retaining_skirt", false, true);
}

function addStreetRibbon(parent: THREE.Object3D, m: MaterialLibrary): void {
  addBellLayby(parent, m);
  const segments = 180;
  const width = 5.4;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const lengthApprox = 137;
  for (let i = 0; i <= segments; i++) {
    const t = i / segments;
    const f = streetFrame(t);
    for (let j = 0; j < 3; j++) {
      const offset = (j - 1) * width * 0.5;
      const p = f.center.clone().addScaledVector(f.side, offset);
      const camber = j === 1 ? 0.30 : 0.25;
      positions.push(p.x, queryTerrainHeight(p.x, p.z) + camber, p.z);
      uvs.push(j * 0.5, (t * lengthApprox) / width);
    }
    if (i < segments) {
      const a = i * 3;
      const b = (i + 1) * 3;
      indices.push(a, b, a + 1, a + 1, b, b + 1, a + 1, b + 1, a + 2, a + 2, b + 1, b + 2);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  const road = addMesh(parent, geo, m.cobble, "winter_descending_cobblestone_street", false, true);
  road.name = "winter_descending_cobblestone_street";

  const skirtMat = m.stone.clone();
  skirtMat.side = THREE.DoubleSide;
  for (const sideSign of [-1, 1]) {
    const sidePos: number[] = [];
    const sideUv: number[] = [];
    const sideIdx: number[] = [];
    for (let i = 0; i <= segments; i++) {
      const t = i / segments;
      const f = streetFrame(t);
      const p = f.center.clone().addScaledVector(f.side, sideSign * width * 0.5);
      const ground = queryTerrainHeight(p.x, p.z);
      const top = ground + 0.26;
      const bottom = ground - 0.82;
      sidePos.push(p.x, top, p.z, p.x, bottom, p.z);
      sideUv.push(0, (t * lengthApprox) / 1.8, 0.45, (t * lengthApprox) / 1.8);
      if (i < segments) {
        const a = i * 2;
        const b = (i + 1) * 2;
        sideIdx.push(a, a + 1, b, b, a + 1, b + 1);
      }
    }
    const sideGeo = new THREE.BufferGeometry();
    sideGeo.setAttribute("position", new THREE.Float32BufferAttribute(sidePos, 3));
    sideGeo.setAttribute("uv", new THREE.Float32BufferAttribute(sideUv, 2));
    sideGeo.setIndex(sideIdx);
    sideGeo.computeVertexNormals();
    addMesh(parent, sideGeo, skirtMat, "street_deep_retaining_skirt", false, true);
  }

  const rows = 142;
  const curbGeo = new THREE.BoxGeometry(0.34, 0.28, 0.82);
  applyBoxUV(curbGeo, 0.8);
  const capsGeo = new THREE.BoxGeometry(0.40, 0.07, 0.79);
  applyBoxUV(capsGeo, 0.8);
  const curbs = new THREE.InstancedMesh(curbGeo, m.stone, rows * 2);
  const caps = new THREE.InstancedMesh(capsGeo, m.snow, rows * 2);
  curbs.name = "instanced_stone_street_curbs";
  caps.name = "instanced_snow_capped_curbs";
  curbs.castShadow = curbs.receiveShadow = true;
  caps.castShadow = caps.receiveShadow = true;
  const mat = new THREE.Matrix4();
  const quat = new THREE.Quaternion();
  const one = new THREE.Vector3(1, 1, 1);
  let index = 0;
  for (let i = 0; i < rows; i++) {
    const t = (i + 0.5) / rows;
    const f = streetFrame(t);
    quat.setFromAxisAngle(new THREE.Vector3(0, 1, 0), f.yaw);
    for (const sideSign of [-1, 1]) {
      const p = f.center.clone().addScaledVector(f.side, sideSign * (width * 0.5 + 0.12));
      const ground = queryTerrainHeight(p.x, p.z);
      mat.compose(new THREE.Vector3(p.x, ground + 0.29, p.z), quat, one);
      curbs.setMatrixAt(index, mat);
      mat.compose(new THREE.Vector3(p.x, ground + 0.465, p.z), quat, one);
      caps.setMatrixAt(index, mat);
      index++;
    }
  }
  curbs.instanceMatrix.needsUpdate = true;
  caps.instanceMatrix.needsUpdate = true;
  parent.add(curbs, caps);

  // Open waterside arrival: low bollards only, never an overhead portal.
  for (const sideSign of [-1, 1]) {
    const f = streetFrame(0.985);
    const p = f.center.clone().addScaledVector(f.side, sideSign * 3.15);
    const y = queryTerrainHeight(p.x, p.z);
    addBox(parent, 0.72, 0.32, 0.72, m.stone, p.x, y + 0.16, p.z, "waterside_arrival_bollard_foot", 0.8);
    addCylinder(parent, 0.17, 0.22, 0.9, 10, m.stone, p.x, y + 0.68, p.z, "waterside_arrival_bollard");
    addCylinder(parent, 0.25, 0.25, 0.10, 12, m.snow, p.x, y + 1.16, p.z, "bollard_snow_cap");
  }
}

function addGroundedPath(parent: THREE.Object3D, m: MaterialLibrary, points: THREE.Vector3[], width: number, name: string): void {
  const curve = new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(p.x, 0, p.z)), false, "centripetal");
  const segments = 64;
  const pos: number[] = [];
  const uv: number[] = [];
  const idx: number[] = [];
  for (let i = 0; i <= segments; i++) {
    const t = i / segments;
    const c = curve.getPoint(t);
    const tangent = curve.getTangent(t).setY(0).normalize();
    const side = new THREE.Vector3(tangent.z, 0, -tangent.x);
    for (const s of [-1, 1]) {
      const p = c.clone().addScaledVector(side, s * width * 0.5);
      pos.push(p.x, queryTerrainHeight(p.x, p.z) + 0.20, p.z);
      uv.push(s < 0 ? 0 : 1, (t * 32) / width);
    }
    if (i < segments) {
      const a = i * 2;
      idx.push(a, a + 2, a + 1, a + 1, a + 2, a + 3);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  const pathMat = m.cobble.clone();
  pathMat.side = THREE.DoubleSide;
  addMesh(parent, geo, pathMat, name, false, true);
}

interface HousePlacement {
  center: THREE.Vector3;
  radius: number;
}

interface StreetBuild {
  houses: HousePlacement[];
}

function buildChaletStreet(parent: THREE.Object3D, m: MaterialLibrary): StreetBuild {
  addStreetRibbon(parent, m);
  const towerApproach = streetFrame(0.31).center.clone();
  addGroundedPath(
    parent,
    m,
    [towerApproach, new THREE.Vector3(-82, 0, 96), new THREE.Vector3(-80, 0, 86), new THREE.Vector3(-82, 0, 79)],
    2.8,
    "clock_tower_grounded_lane"
  );

  const specs = [
    { t: 0.16, side: 1, offset: 9.5, w: 6.0, d: 5.2, levels: 1 as const },
    { t: 0.34, side: 1, offset: 11.0, w: 5.7, d: 5.0, levels: 2 as const },
    { t: 0.84, side: 1, offset: 12.0, w: 6.1, d: 5.2, levels: 1 as const },
    { t: 0.94, side: 1, offset: 12.0, w: 5.2, d: 4.7, levels: 1 as const },
  ];
  const houses: HousePlacement[] = [];
  specs.forEach((spec, i) => {
    const f = streetFrame(spec.t);
    const center = f.center.clone().addScaledVector(f.side, spec.side * spec.offset);
    const toStreet = f.center.clone().sub(center);
    const yaw = Math.atan2(toStreet.x, toStreet.z);
    const queries: number[] = [queryTerrainHeight(center.x, center.z)];
    for (const x of [-spec.w / 2, spec.w / 2]) {
      for (const z of [-spec.d / 2, spec.d / 2]) {
        const wx = center.x + Math.cos(yaw) * x + Math.sin(yaw) * z;
        const wz = center.z - Math.sin(yaw) * x + Math.cos(yaw) * z;
        queries.push(queryTerrainHeight(wx, wz));
      }
    }
    const floorY = Math.max(...queries) + 0.20;
    const foundationBottom = Math.min(...queries) - 0.85 - floorY;
    const house = createChalet({
      name: `TimberChalet_${String(i + 1).padStart(2, "0")}`,
      w: spec.w,
      d: spec.d,
      levels: spec.levels,
      foundationBottom,
      m,
      parent,
      elaborate: i === 2,
    });
    house.position.set(center.x, floorY, center.z);
    house.rotation.y = yaw;
    house.userData.obstacleLabel = `${house.name} solid stone and timber volume`;
    houses.push({ center: center.clone(), radius: Math.hypot(spec.w, spec.d) * 0.55 });
  });

  // Eight grounded CC0 lamps, with five actual warm lights for a balanced
  // forward-lighting cost. The remaining lamps still carry emissive halos.
  const lampProto = parent.userData.lampPrototype as THREE.Object3D | null;
  const lampTimes = [0.09, 0.23, 0.39, 0.57, 0.72, 0.86, 0.97];
  const placements: Array<{ pos: THREE.Vector3; yaw: number; scale: number }> = [];
  lampTimes.forEach((t, i) => {
    const f = streetFrame(t);
    const sideSign = i % 2 === 0 ? -1 : 1;
    const p = f.center.clone().addScaledVector(f.side, sideSign * 3.55);
    p.y = queryTerrainHeight(p.x, p.z) + 0.025;
    placements.push({ pos: p, yaw: f.yaw, scale: 0.88 + (i % 3) * 0.05 });
  });
  if (lampProto) {
    const buckets: Array<{ geo: THREE.BufferGeometry; mat: THREE.Material; local: THREE.Matrix4 }> = [];
    lampProto.updateMatrixWorld(true);
    lampProto.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (mesh.isMesh) buckets.push({ geo: mesh.geometry, mat: mesh.material as THREE.Material, local: mesh.matrixWorld.clone() });
    });
    const matrix = new THREE.Matrix4();
    const quat = new THREE.Quaternion();
    const scale = new THREE.Vector3();
    for (const bucket of buckets) {
      const inst = new THREE.InstancedMesh(bucket.geo, bucket.mat, placements.length);
      inst.name = "instanced_CC0_street_lamp";
      inst.castShadow = inst.receiveShadow = true;
      placements.forEach((p, i) => {
        quat.setFromAxisAngle(new THREE.Vector3(0, 1, 0), p.yaw);
        scale.setScalar(p.scale);
        matrix.compose(p.pos, quat, scale);
        inst.setMatrixAt(i, new THREE.Matrix4().multiplyMatrices(matrix, bucket.local));
      });
      inst.instanceMatrix.needsUpdate = true;
      parent.add(inst);
    }
  }
  const glowMap = makeGlowTexture();
  placements.forEach((p, i) => {
    const glow = new THREE.Sprite(new THREE.SpriteMaterial({
      map: glowMap,
      color: 0xffb45f,
      transparent: true,
      opacity: 0.32,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    }));
    glow.name = "street_lamp_warm_halo";
    glow.position.copy(p.pos).add(new THREE.Vector3(0, 3.25 * p.scale, 0));
    glow.scale.set(1.35, 1.35, 1);
    parent.add(glow);
    if (i % 2 === 0 || i === lampTimes.length - 1) {
      const light = new THREE.PointLight(0xffb268, 9, 10, 2);
      light.name = "grounded_street_lamp_light";
      light.position.copy(glow.position);
      parent.add(light);
    }
  });
  return { houses };
}

/* ---------------------------- four-dial tower ----------------------------- */

interface TowerRig {
  group: THREE.Group;
  hours: THREE.Group[];
  minutes: THREE.Group[];
  seconds: THREE.Group[];
}

function addClockHand(parent: THREE.Object3D, m: MaterialLibrary, length: number, width: number, z: number, name: string): THREE.Group {
  const g = new THREE.Group();
  g.name = name;
  g.position.z = z;
  parent.add(g);
  addBox(g, width, length * 0.82, 0.045, m.iron, 0, length * 0.34, 0, `${name}_blade`, 0.3);
  addBox(g, width * 0.8, length * 0.2, 0.04, m.gold, 0, -length * 0.11, 0, `${name}_tail`, 0.3);
  return g;
}

function createClockTower(m: MaterialLibrary): TowerRig {
  const g = new THREE.Group();
  g.name = "Frostvale_Four_Dial_Clock_Tower";
  const ground = Math.max(SITE_PLAN.clockTowerCenter.y, queryTerrainHeight(SITE_PLAN.clockTowerCenter.x, SITE_PLAN.clockTowerCenter.z)) + 0.08;
  g.position.set(SITE_PLAN.clockTowerCenter.x, ground, SITE_PLAN.clockTowerCenter.z);
  addBox(g, 7.1, 0.42, 7.1, m.stone, 0, -0.21, 0, "tower_stone_podium", 1.25);
  addBox(g, 4.4, 1.0, 4.4, m.stone, 0, -0.5, 0, "tower_embedded_foundation", 1.2);
  addBox(g, 4.2, 6.3, 4.2, m.stone, 0, 3.15, 0, "tower_lower_masonry", 1.35);
  addBox(g, 4.8, 6.1, 4.8, m.stone, 0, 9.0, 0, "tower_clock_chamber", 1.35);
  for (const y of [0.25, 5.95, 6.25, 11.95]) {
    const w = y > 6 ? 5.08 : 4.48;
    addBox(g, w, 0.20, w, m.stone, 0, y, 0, "tower_belt_course", 1.1);
  }
  addBox(g, 5.15, 0.24, 5.15, m.darkWood, 0, 12.10, 0, "tower_roof_eave", 1.0);

  // Alternating corner quoins are instanced, with physical stone proportions.
  const quoinGeo = new THREE.BoxGeometry(0.56, 0.30, 0.56);
  applyBoxUV(quoinGeo, 0.75);
  const quoins = new THREE.InstancedMesh(quoinGeo, m.stone, 4 * 25);
  quoins.name = "tower_instanced_corner_quoins";
  quoins.castShadow = quoins.receiveShadow = true;
  const mat = new THREE.Matrix4();
  let q = 0;
  for (const x of [-2.13, 2.13]) {
    for (const z of [-2.13, 2.13]) {
      for (let i = 0; i < 25; i++) {
        const y = 0.35 + i * 0.46;
        const s = i % 2 ? 0.88 : 1.08;
        mat.makeScale(s, 1, 2 - s);
        mat.setPosition(x, y, z);
        quoins.setMatrixAt(q++, mat);
      }
    }
  }
  quoins.instanceMatrix.needsUpdate = true;
  g.add(quoins);

  // Arched oak entrance, with a real raised arch and stone jambs.
  addBox(g, 1.45, 2.25, 0.13, m.darkWood, 0, 1.125, 2.16, "tower_arched_oak_door", 0.75);
  const arch = addMesh(g, new THREE.TorusGeometry(0.73, 0.13, 8, 28, Math.PI), m.stone, "tower_door_stone_arch");
  arch.position.set(0, 2.23, 2.20);
  for (const x of [-0.73, 0.73]) addBox(g, 0.25, 2.25, 0.26, m.stone, x, 1.125, 2.20, "tower_door_stone_jamb", 0.8);
  addBox(g, 0.08, 0.22, 0.08, m.gold, 0.43, 1.05, 2.27, "tower_door_latch", 0.35);
  addWindow(g, m, 0, 4.25, 2.16, 0.72, 1.35, 0, "tower_front_slit", false);
  addWindow(g, m, 2.16, 3.6, 0, 0.72, 1.35, Math.PI / 2, "tower_east_slit", false);
  addWindow(g, m, -2.16, 3.6, 0, 0.72, 1.35, -Math.PI / 2, "tower_west_slit", false);

  const hours: THREE.Group[] = [];
  const minutes: THREE.Group[] = [];
  const seconds: THREE.Group[] = [];
  const dialSides = [
    { p: new THREE.Vector3(0, 8.95, 2.47), yaw: 0 },
    { p: new THREE.Vector3(0, 8.95, -2.47), yaw: Math.PI },
    { p: new THREE.Vector3(2.47, 8.95, 0), yaw: Math.PI / 2 },
    { p: new THREE.Vector3(-2.47, 8.95, 0), yaw: -Math.PI / 2 },
  ];
  dialSides.forEach((side, i) => {
    const dial = new THREE.Group();
    dial.name = `tower_clock_dial_${i + 1}`;
    dial.position.copy(side.p);
    dial.rotation.y = side.yaw;
    g.add(dial);
    const face = addMesh(dial, new THREE.CircleGeometry(1.35, 64), m.clockFace, "tower_ivory_clock_face", false, true);
    face.position.z = 0;
    const stoneRim = addMesh(dial, new THREE.TorusGeometry(1.46, 0.12, 10, 64), m.stone, "tower_clock_stone_rim");
    stoneRim.position.z = -0.015;
    const goldRim = addMesh(dial, new THREE.TorusGeometry(1.37, 0.045, 8, 64), m.gold, "tower_clock_brass_rim");
    goldRim.position.z = 0.045;
    const innerRim = addMesh(dial, new THREE.TorusGeometry(1.17, 0.018, 6, 64), m.gold, "tower_clock_inner_bead");
    innerRim.position.z = 0.025;
    hours.push(addClockHand(dial, m, 0.78, 0.105, 0.095, "tower_hour_hand"));
    minutes.push(addClockHand(dial, m, 1.10, 0.072, 0.14, "tower_minute_hand"));
    seconds.push(addClockHand(dial, m, 1.16, 0.025, 0.18, "tower_second_hand"));
    const pin = addCylinder(dial, 0.105, 0.105, 0.09, 20, m.gold, 0, 0, 0.18, "tower_clock_central_pin");
    pin.rotation.x = Math.PI / 2;
    // The year is on its own cartouche below the dial, far clear of VI/VII.
    addPlaque(dial, m.yearPlaque, m.gold, 1.58, 0.52, 0.10, 0, -1.96, 0.02, "tower_2026_year_cartouche");
  });

  const roof = addMesh(g, new THREE.ConeGeometry(3.42, 3.05, 4, 1), m.roof, "tower_pyramidal_slate_roof");
  roof.position.y = 13.66;
  roof.rotation.y = Math.PI / 4;
  const snowRoof = addMesh(g, new THREE.ConeGeometry(3.48, 3.10, 4, 1, true), m.snow, "tower_snow_pyramid");
  snowRoof.position.y = 13.70;
  snowRoof.rotation.y = Math.PI / 4;
  addCylinder(g, 0.075, 0.11, 2.05, 12, m.gold, 0, 16.05, 0, "tower_golden_finial");
  const orb = addMesh(g, new THREE.SphereGeometry(0.20, 16, 10), m.gold, "tower_finial_orb");
  orb.position.y = 15.35;
  const tip = addMesh(g, new THREE.ConeGeometry(0.17, 0.62, 12), m.gold, "tower_finial_tip");
  tip.position.y = 17.25;
  const belongsToDial = (mesh: THREE.Mesh): boolean => {
    let parent = mesh.parent;
    while (parent && parent !== g) {
      if (parent.name.startsWith("tower_clock_dial_")) return true;
      parent = parent.parent;
    }
    return false;
  };
  batchStaticMeshes(g, belongsToDial);
  const towerStone = m.stone.clone();
  towerStone.color.set(0xc5c9ce);
  towerStone.emissive.set(0x263650);
  towerStone.emissiveIntensity = 0.16;
  g.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (mesh.isMesh && mesh.material === m.stone) mesh.material = towerStone;
  });
  const moonFill = new THREE.PointLight(0x9dbdff, 65, 27, 2);
  moonFill.name = "tower_cool_moon_fill";
  moonFill.position.set(5, 10, 7);
  g.add(moonFill);
  const entryGlow = new THREE.PointLight(0xffb66b, 12, 9, 2);
  entryGlow.name = "tower_entry_lantern_fill";
  entryGlow.position.set(0, 3.0, 3.0);
  g.add(entryGlow);
  g.userData.obstacleLabel = "four-dial clock tower solid masonry and roof";
  return { group: g, hours, minutes, seconds };
}

/* ------------------------ damped roadside bell ---------------------------- */

interface BellRig {
  group: THREE.Group;
  swing: THREE.Group;
  clapper: THREE.Group;
  spark: THREE.Sprite;
}

function createRoadsideBell(m: MaterialLibrary): BellRig {
  const surveyPoint = SITE_PLAN.roadsideBellCenter;
  const f = streetFrame(0.60);
  // Offset the physical structure from its survey marker so the low tour camera
  // never enters the gallows; the retaining layby still bridges back to the road.
  const p = surveyPoint.clone().addScaledVector(f.side, 3.2);
  const ground = queryTerrainHeight(p.x, p.z);
  const g = new THREE.Group();
  g.name = "Roadside_Golden_Festival_Bell_Gallows";
  g.position.set(p.x, ground, p.z);
  // Local X follows the street; both posts therefore stay on the roadside.
  g.rotation.y = f.yaw - Math.PI / 2;
  g.scale.setScalar(0.90);
  for (const x of [-1.65, 1.65]) {
    addBox(g, 0.78, 0.62, 0.78, m.stone, x, -0.10, 0, "bell_gallows_embedded_footing", 0.8);
    addBox(g, 0.30, 5.75, 0.30, m.darkWood, x, 2.55, 0, "bell_gallows_oak_post", 0.75);
    addBox(g, 0.48, 0.18, 0.48, m.snow, x, 5.46, 0, "bell_gallows_post_snow", 0.7);
    addBeamBetween(g, new THREE.Vector3(x, 3.65, 0), new THREE.Vector3(x * 0.55, 5.25, 0), 0.095, m.wood, "bell_gallows_diagonal_brace");
  }
  addBox(g, 4.0, 0.32, 0.36, m.darkWood, 0, 5.34, 0, "bell_gallows_crossbeam", 0.8);
  addBox(g, 4.12, 0.09, 0.43, m.snow, 0, 5.56, 0, "bell_gallows_crossbeam_snow", 0.8);
  const axle = addCylinder(g, 0.10, 0.10, 0.68, 16, m.gold, 0, 5.12, 0, "bell_fixed_axle");
  axle.rotation.x = Math.PI / 2;

  const swing = new THREE.Group();
  swing.name = "bell_damped_pendulum_pivot";
  swing.position.set(0, 5.10, 0);
  g.add(swing);
  const bellGold = m.gold.clone();
  bellGold.color.set(0xe0ad45);
  bellGold.roughness = 0.22;
  bellGold.emissive.set(0x3b1b04);
  bellGold.emissiveIntensity = 0.32;
  const profile = [
    new THREE.Vector2(0.12, 0),
    new THREE.Vector2(0.22, -0.12),
    new THREE.Vector2(0.29, -0.38),
    new THREE.Vector2(0.38, -0.72),
    new THREE.Vector2(0.51, -1.02),
    new THREE.Vector2(0.70, -1.25),
    new THREE.Vector2(0.76, -1.34),
    new THREE.Vector2(0.74, -1.43),
    new THREE.Vector2(0.62, -1.45),
    new THREE.Vector2(0.55, -1.30),
    new THREE.Vector2(0.39, -0.92),
    new THREE.Vector2(0.23, -0.48),
    new THREE.Vector2(0.10, -0.30),
  ];
  const bell = addMesh(swing, new THREE.LatheGeometry(profile, 40), bellGold, "golden_festival_bell_lathed_shell");
  bell.position.y = -0.18;
  for (const y of [-0.83, -1.30]) {
    const band = addMesh(swing, new THREE.TorusGeometry(y === -1.30 ? 0.70 : 0.48, 0.035, 8, 40), m.gold, "bell_raised_decorative_band");
    band.rotation.x = Math.PI / 2;
    band.position.y = y - 0.18;
  }
  const crown = addMesh(swing, new THREE.TorusGeometry(0.19, 0.055, 8, 24), m.gold, "bell_crown_loop");
  crown.position.y = -0.10;
  const clapper = new THREE.Group();
  clapper.name = "bell_clapper_counter_swing";
  swing.add(clapper);
  addCylinder(clapper, 0.035, 0.035, 1.10, 8, m.iron, 0, -0.70, 0, "bell_clapper_rod");
  const clapperBall = addMesh(clapper, new THREE.SphereGeometry(0.16, 16, 10), m.iron, "bell_clapper_ball");
  clapperBall.position.y = -1.30;

  const sparkMat = new THREE.SpriteMaterial({
    map: makeSparkTexture(),
    color: 0xffd18a,
    transparent: true,
    opacity: 0,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const spark = new THREE.Sprite(sparkMat);
  spark.name = "brief_bell_warm_spark_glint";
  spark.position.set(0.68, -1.30, 0.12);
  spark.scale.set(1.2, 1.2, 1);
  spark.visible = false;
  swing.add(spark);

  // A real shaded lantern on the gallows illuminates the lathed gold bell.
  addBeamBetween(g, new THREE.Vector3(1.25, 5.32, 0), new THREE.Vector3(1.25, 4.86, 0), 0.025, m.iron, "bell_lantern_hanger", 6);
  addBox(g, 0.26, 0.38, 0.26, m.windowGlow, 1.25, 4.58, 0, "bell_gallows_lantern_glass", 0.4);
  addBox(g, 0.38, 0.08, 0.38, m.iron, 1.25, 4.81, 0, "bell_lantern_roof", 0.4);
  addBox(g, 0.34, 0.07, 0.34, m.iron, 1.25, 4.35, 0, "bell_lantern_foot", 0.4);
  for (const x of [1.10, 1.40]) {
    for (const z of [-0.13, 0.13]) addBox(g, 0.035, 0.40, 0.035, m.iron, x, 4.58, z, "bell_lantern_frame", 0.3);
  }
  const lanternLight = new THREE.PointLight(0xffb568, 20, 10, 2);
  lanternLight.name = "bell_gallows_warm_lantern";
  lanternLight.position.set(1.25, 4.54, 0.35);
  g.add(lanternLight);
  return { group: g, swing, clapper, spark };
}

/* ----------------------- instanced winter vegetation ---------------------- */

interface InstancePlacement {
  pos: THREE.Vector3;
  yaw: number;
  scale: number;
}

function addInstancedFromModel(
  proto: THREE.Object3D | null,
  placements: InstancePlacement[],
  parent: THREE.Object3D,
  name: string
): void {
  if (!proto || placements.length === 0) return;
  proto.updateMatrixWorld(true);
  const buckets: Array<{ geo: THREE.BufferGeometry; mat: THREE.Material; local: THREE.Matrix4 }> = [];
  proto.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (mesh.isMesh) buckets.push({ geo: mesh.geometry, mat: mesh.material as THREE.Material, local: mesh.matrixWorld.clone() });
  });
  const matrix = new THREE.Matrix4();
  const quat = new THREE.Quaternion();
  const scale = new THREE.Vector3();
  const up = new THREE.Vector3(0, 1, 0);
  for (const bucket of buckets) {
    const inst = new THREE.InstancedMesh(bucket.geo, bucket.mat, placements.length);
    inst.name = name;
    inst.castShadow = inst.receiveShadow = true;
    placements.forEach((p, i) => {
      quat.setFromAxisAngle(up, p.yaw);
      scale.setScalar(p.scale);
      matrix.compose(p.pos, quat, scale);
      inst.setMatrixAt(i, new THREE.Matrix4().multiplyMatrices(matrix, bucket.local));
    });
    inst.instanceMatrix.needsUpdate = true;
    parent.add(inst);
  }
}

function buildWinterVegetation(
  assets: AssetBundle,
  parent: THREE.Object3D,
  houses: HousePlacement[],
  study: THREE.Group
): void {
  const rng = rngFactory(0x5107 + 31);
  const pineSpots: InstancePlacement[] = [];
  const rockSpots: InstancePlacement[] = [];
  let attempts = 0;
  while (pineSpots.length < 34 && attempts < 450) {
    attempts++;
    const t = 0.035 + rng() * 0.95;
    const f = streetFrame(t);
    const sideSign = rng() > 0.5 ? 1 : -1;
    const p = f.center.clone().addScaledVector(f.side, sideSign * (8.0 + rng() * 9.0));
    const ground = queryTerrainHeight(p.x, p.z);
    if (ground < 2.5 || ground > 31) continue;
    if (p.distanceTo(SITE_PLAN.clockTowerCenter) < 10) continue;
    if (p.distanceTo(SITE_PLAN.roadsideBellCenter) < 22.0) continue;
    // Candidates are still at y = 0 here, so a 3D distance to the elevated
    // study origin would silently permit trunks inside the room footprint.
    const studyHorizontalDistance = Math.hypot(
      p.x - SITE_PLAN.atticStudyOrigin.x,
      p.z - SITE_PLAN.atticStudyOrigin.z
    );
    if (studyHorizontalDistance < 14.0) continue;
    const outward = new THREE.Vector3(-Math.sin(STUDY_YAW), 0, -Math.cos(STUDY_YAW));
    const fromStudy = p.clone().sub(SITE_PLAN.atticStudyOrigin);
    const alongSight = fromStudy.dot(outward);
    const sightOffset = fromStudy.clone().addScaledVector(outward, -alongSight);
    if (alongSight > 0 && alongSight < 185 && sightOffset.length() < 18.0) continue;
    if (houses.some((h) => p.distanceTo(h.center) < h.radius + 2.2)) continue;
    pineSpots.push({ pos: new THREE.Vector3(p.x, ground - 0.07, p.z), yaw: rng() * TAU, scale: 0.68 + rng() * 0.52 });
  }
  // Deliberate bluff silhouettes behind and beside, never in front of, the study.
  study.updateMatrixWorld(true);
  const bluffLocals = [
    new THREE.Vector3(10.8, 0, 12.5),
    new THREE.Vector3(13.0, 0, 5.8),
    new THREE.Vector3(4.0, 0, 14.0),
    new THREE.Vector3(-7.2, 0, 12.5),
    new THREE.Vector3(-14.0, 0, 7.0),
    new THREE.Vector3(-14.0, 0, -1.0),
  ];
  bluffLocals.forEach((local, i) => {
    const p = study.localToWorld(local.clone());
    const y = queryTerrainHeight(p.x, p.z);
    pineSpots.push({ pos: new THREE.Vector3(p.x, y - 0.07, p.z), yaw: i * 1.71, scale: 0.88 + (i % 3) * 0.13 });
  });
  addInstancedFromModel(assets.spawnProp("snow_pine_tree_01"), pineSpots, parent, "instanced_CC0_snow_laden_pine");

  for (let i = 0; i < 24; i++) {
    const t = 0.06 + rng() * 0.90;
    const f = streetFrame(t);
    const sideSign = i % 2 ? 1 : -1;
    const p = f.center.clone().addScaledVector(f.side, sideSign * (4.6 + rng() * 3.2));
    const y = queryTerrainHeight(p.x, p.z);
    rockSpots.push({ pos: new THREE.Vector3(p.x, y - 0.16, p.z), yaw: rng() * TAU, scale: 0.48 + rng() * 0.65 });
  }
  addInstancedFromModel(assets.spawnProp("boulder_01"), rockSpots, parent, "instanced_winter_roadside_boulders");
}

/* ------------------------------ snowfall ---------------------------------- */

const SNOW_VERT = /* glsl */ `
uniform float uTime;
uniform float uPointScale;
attribute float aGround;
attribute float aSeed;
varying float vAlpha;
void main() {
  float speed = 0.55 + aSeed * 0.85;
  float fall = mod(position.y - aGround - uTime * speed + aSeed * 19.0, 12.0);
  vec3 p = vec3(
    position.x + sin(uTime * 0.43 + aSeed * 51.0) * 0.72,
    aGround + fall,
    position.z + cos(uTime * 0.31 + aSeed * 37.0) * 0.38
  );
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  gl_PointSize = (0.022 + aSeed * 0.030) * uPointScale / max(1.0, -mv.z);
  gl_Position = projectionMatrix * mv;
  vAlpha = smoothstep(0.0, 0.8, fall) * (1.0 - smoothstep(10.4, 12.0, fall)) * (0.28 + aSeed * 0.34);
}
`;
const SNOW_FRAG = /* glsl */ `
varying float vAlpha;
void main() {
  vec2 p = gl_PointCoord - 0.5;
  float r = dot(p, p) * 4.0;
  if (r > 1.0) discard;
  float soft = 1.0 - smoothstep(0.25, 1.0, r);
  gl_FragColor = vec4(0.84, 0.91, 1.0, soft * vAlpha);
}
`;

function createSnowfall(parent: THREE.Object3D): THREE.Points {
  const rng = rngFactory(0x5105 + 9);
  const count = 920;
  const positions = new Float32Array(count * 3);
  const grounds = new Float32Array(count);
  const seeds = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const t = 0.055 + rng() * 0.94;
    const f = streetFrame(t);
    const p = f.center.clone().addScaledVector(f.side, (rng() - 0.5) * 27);
    const ground = queryTerrainHeight(p.x, p.z);
    positions[i * 3] = p.x;
    positions[i * 3 + 1] = ground + rng() * 12;
    positions[i * 3 + 2] = p.z;
    grounds[i] = ground;
    seeds[i] = rng();
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setAttribute("aGround", new THREE.BufferAttribute(grounds, 1));
  geo.setAttribute("aSeed", new THREE.BufferAttribute(seeds, 1));
  const mat = new THREE.ShaderMaterial({
    uniforms: { uTime: { value: 0 }, uPointScale: { value: 720 } },
    vertexShader: SNOW_VERT,
    fragmentShader: SNOW_FRAG,
    transparent: true,
    depthWrite: false,
    blending: THREE.NormalBlending,
  });
  const snow = new THREE.Points(geo, mat);
  snow.name = "winter_deterministic_snowfall";
  snow.frustumCulled = false;
  snow.renderOrder = 3;
  parent.add(snow);
  return snow;
}

/* ------------------------------ zone handle ------------------------------- */

function registerObstacle(obstacles: ObstacleVolume[], root: THREE.Object3D, id: string, label: string): void {
  root.updateWorldMatrix(true, true);
  const box = new THREE.Box3().setFromObject(root);
  if (!box.isEmpty()) obstacles.push({ id, label, box });
}

export function createWinterVillage(ctx: { assets: AssetBundle }): ZoneHandle {
  const { assets } = ctx;
  const group = new THREE.Group();
  group.name = "WinterVillage_and_Candlelit_2026_Study";
  const m = createMaterials(assets);
  const study = createStudy(assets, m);
  group.add(study.group);
  const cabin = study.group.getObjectByName("AdjoiningCabin_TwoStorey")!;
  cabin.userData.obstacleLabel = "rear two-storey cabin wing solid volume";

  // Asset prototypes stay outside the rendered graph and are consumed by the
  // instancing helper, keeping draw calls low on the long village street.
  group.userData.lampPrototype = assets.spawnProp("street_lamp_01");
  const street = buildChaletStreet(group, m);
  delete group.userData.lampPrototype;
  const tower = createClockTower(m);
  group.add(tower.group);
  const bell = createRoadsideBell(m);
  group.add(bell.group);
  group.updateMatrixWorld(true);
  buildWinterVegetation(assets, group, street.houses, study.group);
  const snowfall = createSnowfall(group);

  // Only actual wall solids are registered here: the camera can sit inside the
  // study and pass through the genuine open window without a phantom box.
  study.group.traverse((obj) => {
    if (
      obj.name === "study_front_below_open_window" ||
      obj.name === "study_front_side_pier" ||
      obj.name === "study_front_above_open_window" ||
      obj.name === "study_solid_side_wall" ||
      obj.name === "study_rear_wall" ||
      obj.name === "cabin_enclosed_connector"
    ) {
      obj.userData.obstacleLabel = `${obj.name} architectural solid`;
    }
  });
  const obstacles: ObstacleVolume[] = [];
  let obstacleIndex = 0;
  group.traverse((obj) => {
    const label = obj.userData.obstacleLabel as string | undefined;
    if (label) registerObstacle(obstacles, obj, `winter-architecture-${obstacleIndex++}`, label);
  });

  const update = (timeSec: number, _guidePos: THREE.Vector3, _cameraPos: THREE.Vector3): void => {
    setAlarmTime(study.alarm, timeSec);
    const secondAngle = -deg((timeSec % 60) * 6);
    tower.hours.forEach((hand) => { hand.rotation.z = -deg(359); });
    tower.minutes.forEach((hand) => { hand.rotation.z = -deg(348); });
    tower.seconds.forEach((hand) => { hand.rotation.z = secondAngle; });

    const damping = Math.exp(-0.032 * timeSec);
    const wave = Math.sin(TAU * 0.58 * timeSec);
    bell.swing.rotation.z = 0.44 * damping * wave;
    bell.clapper.rotation.z = -0.19 * damping * Math.sin(TAU * 0.58 * timeSec - 0.62);
    const glint = Math.exp(-Math.pow((timeSec - 8.4) / 0.23, 2)) + 0.85 * Math.exp(-Math.pow((timeSec - 14.25) / 0.24, 2));
    bell.spark.visible = glint > 0.012;
    const sparkMat = bell.spark.material as THREE.SpriteMaterial;
    sparkMat.opacity = clamp(glint, 0, 1);
    bell.spark.scale.setScalar(1.05 + glint * 0.75);

    const flicker = 0.94 + 0.035 * Math.sin(timeSec * 11.3) + 0.02 * Math.sin(timeSec * 23.7 + 1.3);
    study.flameMaterials.forEach((mat) => { mat.emissiveIntensity = 2.4 * flicker; });
    study.glowSprites.forEach((sprite, i) => {
      const mat = sprite.material as THREE.SpriteMaterial;
      const base = i === 2 ? 0.15 : 0.34;
      mat.opacity = base * (0.90 + 0.10 * flicker);
    });
    study.deskLight.intensity = 4.2 * flicker;
    study.roomLight.intensity = 19 * (0.985 + 0.015 * Math.sin(timeSec * 7.1));
    study.smoke.forEach((puff, i) => {
      const phase = (timeSec * 0.055 + puff.offset) % 1;
      puff.sprite.position.copy(puff.base);
      puff.sprite.position.y += phase * 3.6;
      puff.sprite.position.x += phase * 0.82 + Math.sin(timeSec * 0.3 + i) * phase * 0.15;
      puff.sprite.position.z += Math.cos(timeSec * 0.24 + i) * phase * 0.18;
      const s = 0.58 + phase * 1.45;
      puff.sprite.scale.set(s, s, 1);
      const mat = puff.sprite.material as THREE.SpriteMaterial;
      mat.opacity = Math.sin(Math.PI * phase) * 0.12;
    });
    (snowfall.material as THREE.ShaderMaterial).uniforms.uTime.value = timeSec;
  };

  group.updateMatrixWorld(true);
  update(0, SITE_PLAN.watersideTerraceCenter, SITE_PLAN.atticStudyOrigin);
  return { group, obstacles, update };
}

