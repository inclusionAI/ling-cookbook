import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { RGBELoader } from "three/examples/jsm/loaders/RGBELoader.js";
import type { AssetBundle } from "../contracts/tourContract.ts";

const MODEL_IDS = [
  "alarm_clock_01",
  "brass_candleholders",
  "vintage_oil_lamp",
  "tea_set_01",
  "book_encyclopedia_set_01",
  "chinese_chandelier",
  "street_lamp_01",
  "snow_pine_tree_01",
  "plum_blossom_tree_01",
  "boulder_01",
  "rock_07",
] as const;

function preparePrototypeMaterials(root: THREE.Object3D): void {
  root.traverse((node) => {
    const mesh = node as THREE.Mesh;
    if (!mesh.isMesh || !mesh.material) return;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    const list = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    const mapped = list.map((mat) => {
      const m = mat.clone() as THREE.MeshStandardMaterial;
      const n = (m.name || mesh.name || "").toLowerCase();
      if (/glass|lens|crystal/.test(n)) {
        m.transparent = true;
        m.opacity = 0.22;
        m.roughness = 0.08;
        m.depthWrite = false;
      } else if (/flame|wick|bulb|glow/.test(n)) {
        m.emissive = new THREE.Color(0xffbe55);
        m.emissiveIntensity = 2.4;
      }
      return m;
    });
    mesh.material = Array.isArray(mesh.material) ? mapped : mapped[0];
  });
}

function normalizeAssetUrl(rawUrl: string): string {
  const clean = rawUrl.trim().replace(/^public\//, "");
  if (clean.startsWith("./")) return clean;
  if (clean.startsWith("/assets/")) return `.${clean}`;
  if (clean.startsWith("assets/")) return `./${clean}`;
  return clean;
}

export async function loadPreStagedAssets(
  renderer: THREE.WebGLRenderer
): Promise<AssetBundle & { waitForPendingTextures: () => Promise<void> }> {
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  const rgbe = new RGBELoader();
  const gltfLoader = new GLTFLoader();
  const texLoader = new THREE.TextureLoader();

  const loadHdr = async (file: string): Promise<THREE.Texture | null> => {
    try {
      const raw = await rgbe.loadAsync(`./assets/hdri/${file}`);
      const env = pmrem.fromEquirectangular(raw).texture;
      raw.dispose();
      return env;
    } catch {
      return null;
    }
  };

  const [indoorEnvMap, outdoorEnvMap] = await Promise.all([
    loadHdr("christmas_photo_studio_04_1k.hdr"),
    loadHdr("blaubeuren_night_1k.hdr"),
  ]);
  pmrem.dispose();

  const prototypes = new Map<string, THREE.Object3D>();
  await Promise.all(
    MODEL_IDS.map(async (id) => {
      try {
        const gltf = await gltfLoader.loadAsync(`./assets/models/${id}.glb`);
        preparePrototypeMaterials(gltf.scene);
        prototypes.set(id, gltf.scene);
      } catch {
        // Missing asset degrades gracefully without crashing
      }
    })
  );

  const pendingTextures: Array<Promise<void>> = [];

  return {
    indoorEnvMap,
    outdoorEnvMap,
    spawnProp: (id: string) => {
      const src = prototypes.get(id);
      return src ? src.clone(true) : null;
    },
    loadTexture: (relUrl: string, options?: { repeat?: number; srgb?: boolean }) => {
      const normalized = normalizeAssetUrl(relUrl);
      let resolveTex!: () => void;
      const done = new Promise<void>((res) => {
        resolveTex = res;
      });
      pendingTextures.push(done);
      const tex = texLoader.load(
        normalized,
        () => resolveTex(),
        undefined,
        () => resolveTex()
      );
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      if (options?.repeat) tex.repeat.set(options.repeat, options.repeat);
      tex.colorSpace = options?.srgb === false ? THREE.NoColorSpace : THREE.SRGBColorSpace;
      tex.anisotropy = 4;
      return tex;
    },
    listLoadedModelIds: () => Array.from(prototypes.keys()),
    waitForPendingTextures: async () => {
      if (pendingTextures.length === 0) return;
      await Promise.race([
        Promise.allSettled(pendingTextures),
        new Promise<void>((res) => setTimeout(res, 6000)),
      ]);
    },
  };
}
