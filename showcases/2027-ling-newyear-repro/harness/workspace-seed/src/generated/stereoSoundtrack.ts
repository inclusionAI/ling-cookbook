import type { StereoScoreBuffer } from "../contracts/tourContract.ts";

export function synthesizeStereoScore(durationSec: number, sampleRate = 48000): StereoScoreBuffer {
  return {
    sampleRate,
    durationSec,
    left: new Float32Array(0),
    right: new Float32Array(0),
  };
}
