import * as THREE from "three";
import type { CameraDirectorHandle } from "../contracts/tourContract.ts";

export function createCameraChoreography(): CameraDirectorHandle {
  const overviewCam = new THREE.Vector3(0, 58, 215);
  const overviewLook = new THREE.Vector3(0, 18, 0);
  const guide = new THREE.Vector3(0, 12, 80);
  return {
    group: new THREE.Group(),
    sample: (timeSec: number) => ({
      timeSec,
      cameraPos: overviewCam.clone(),
      lookAt: overviewLook.clone(),
      guidePos: guide.clone(),
      fov: 52,
      near: 0.2,
      rollRad: 0,
      midnightBlend: 0,
    }),
    update: () => {},
  };
}
