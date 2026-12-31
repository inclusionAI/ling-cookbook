import * as THREE from "three";
import type { AssetBundle, ZoneHandle } from "../contracts/tourContract.ts";

export function createWinterVillage(_ctx: { assets: AssetBundle }): ZoneHandle {
  return {
    group: new THREE.Group(),
    obstacles: [],
    update: () => {},
  };
}
