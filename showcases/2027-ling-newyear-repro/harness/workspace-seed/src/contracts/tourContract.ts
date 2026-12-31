import * as THREE from "three";

export const TOUR_DURATION_SEC = 46.0;
export const WATER_LEVEL_Y = 0.0;

export interface ObstacleVolume {
  id: string;
  label: string;
  box: THREE.Box3;
}

/**
 * Shared neighborhood site plan so independent scene builders place landmarks
 * coherently around the same mountain-lake basin without overlapping.
 */
export const SITE_PLAN = {
  lakeCenter: new THREE.Vector3(0, WATER_LEVEL_Y, 10),
  lakeNominalRadius: 104,
  mountainRingInnerRadius: 165,
  atticStudyOrigin: new THREE.Vector3(-116, 17.5, 96),
  atticStudyYaw: -0.92,
  clockTowerCenter: new THREE.Vector3(-82, 11.0, 74),
  roadsideBellCenter: new THREE.Vector3(-53, 12.0, 109),
  watersideTerraceCenter: new THREE.Vector3(-8, 4.5, 116),
  canalMainBridgeCenter: new THREE.Vector3(46, 0.0, 96),
  canalSecondBridgeCenter: new THREE.Vector3(82, 0.0, 56),
  leifengPagodaCenter: new THREE.Vector3(64, 2.2, 66),
  threePoolsCenters: [
    new THREE.Vector3(35, WATER_LEVEL_Y, 48),
    new THREE.Vector3(24, WATER_LEVEL_Y, 56),
    new THREE.Vector3(28, WATER_LEVEL_Y, 38),
  ],
  viaductArc: {
    center: new THREE.Vector3(0, 0, 16),
    radius: 122,
    deckY: 15.0,
    angleEast: -0.22,
    angleWest: -Math.PI + 0.22,
  },
  fullMoonCenter: new THREE.Vector3(-98, 76, -142),
  brandFireworkCenter: new THREE.Vector3(35, 43, -104),
  finaleYearCenter: new THREE.Vector3(0, 34, -26),
} as const;

export interface AssetBundle {
  indoorEnvMap: THREE.Texture | null;
  outdoorEnvMap: THREE.Texture | null;
  spawnProp: (id: string) => THREE.Object3D | null;
  loadTexture: (relUrl: string, options?: { repeat?: number; srgb?: boolean }) => THREE.Texture;
  listLoadedModelIds: () => string[];
}

export interface EnvironmentHandle {
  group: THREE.Group;
  renderFrame: () => void;
  resize: (width: number, height: number) => void;
  update: (timeSec: number, midnightBlend: number, cameraPos: THREE.Vector3) => void;
}

export interface ZoneHandle {
  group: THREE.Group;
  obstacles: ObstacleVolume[];
  update: (timeSec: number, guidePos: THREE.Vector3, cameraPos: THREE.Vector3) => void;
}

export interface CameraSample {
  timeSec: number;
  cameraPos: THREE.Vector3;
  lookAt: THREE.Vector3;
  guidePos: THREE.Vector3;
  fov: number;
  near: number;
  rollRad: number;
  midnightBlend: number;
}

export interface CameraDirectorHandle {
  group: THREE.Group;
  sample: (timeSec: number) => CameraSample;
  update: (timeSec: number, cameraPos: THREE.Vector3) => void;
}

export interface StereoScoreBuffer {
  sampleRate: number;
  durationSec: number;
  left: Float32Array;
  right: Float32Array;
}
