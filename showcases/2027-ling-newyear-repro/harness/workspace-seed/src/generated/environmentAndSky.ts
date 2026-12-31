import * as THREE from "three";
import type { AssetBundle, EnvironmentHandle } from "../contracts/tourContract.ts";

export function queryTerrainHeight(_x: number, _z: number): number {
  return 0;
}

export function createEnvironmentAndSky(ctx: {
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  renderer: THREE.WebGLRenderer;
  assets: AssetBundle;
}): EnvironmentHandle {
  const group = new THREE.Group();
  return {
    group,
    renderFrame: () => ctx.renderer.render(ctx.scene, ctx.camera),
    resize: () => {},
    update: () => {},
  };
}
