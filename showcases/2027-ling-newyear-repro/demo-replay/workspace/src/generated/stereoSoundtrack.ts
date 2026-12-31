import type { StereoScoreBuffer } from "../contracts/tourContract.ts";

/**
 * Deterministic, sample-accurate stereo score for the 46 second New Year tour.
 *
 * Everything is synthesized in memory: no samples, audio files, random number
 * generator state, or Web Audio node graph are required. The arrangement is
 * intentionally event based so its landmarks line up with the camera director.
 */

const TAU = Math.PI * 2;
const MASTER_PEAK = 0.86; // approximately -1.31 dBFS, with headroom for conversion.

type StereoChannels = Pick<StereoScoreBuffer, "left" | "right">;
type ToneKind =
  | "celesta"
  | "bell"
  | "bronze"
  | "pluck"
  | "chime"
  | "crystal"
  | "string"
  | "pad"
  | "bass";

interface PartialVoice {
  readonly ratio: number;
  readonly gain: number;
  readonly decay: number;
}

interface ToneOptions {
  start: number;
  frequency: number;
  duration: number;
  amplitude: number;
  kind: ToneKind;
  pan?: number;
  attack?: number;
  release?: number;
  decay?: number;
  detune?: number;
  brightness?: number;
  phase?: number;
}

interface ChordOptions {
  start: number;
  end: number;
  notes: readonly number[];
  amplitude: number;
  kind: "string" | "pad";
  spread?: number;
  attack?: number;
  release?: number;
  brightness?: number;
}

interface NoiseOptions {
  start: number;
  duration: number;
  amplitude: number;
  pan?: number;
  seed: number;
  decay?: number;
  /** Above zero, switches the noise source from high-pass to low-pass. */
  lowpass?: number;
  release?: number;
}

const PARTIALS: Record<ToneKind, readonly PartialVoice[]> = {
  celesta: [
    { ratio: 1, gain: 1, decay: 1 },
    { ratio: 2.002, gain: 0.34, decay: 1.45 },
    { ratio: 3.01, gain: 0.15, decay: 2.1 },
    { ratio: 4.98, gain: 0.065, decay: 2.8 },
  ],
  bell: [
    { ratio: 1, gain: 1, decay: 0.72 },
    { ratio: 2.01, gain: 0.44, decay: 1.05 },
    { ratio: 2.74, gain: 0.29, decay: 1.35 },
    { ratio: 4.16, gain: 0.17, decay: 1.75 },
    { ratio: 5.43, gain: 0.09, decay: 2.2 },
  ],
  bronze: [
    { ratio: 0.5, gain: 0.34, decay: 0.45 },
    { ratio: 1, gain: 1, decay: 0.55 },
    { ratio: 1.51, gain: 0.28, decay: 0.72 },
    { ratio: 2.02, gain: 0.23, decay: 0.9 },
    { ratio: 2.94, gain: 0.16, decay: 1.2 },
    { ratio: 4.21, gain: 0.08, decay: 1.65 },
  ],
  pluck: [
    { ratio: 1, gain: 1, decay: 1.15 },
    { ratio: 2, gain: 0.46, decay: 1.65 },
    { ratio: 3.01, gain: 0.24, decay: 2.25 },
    { ratio: 4.02, gain: 0.13, decay: 2.85 },
    { ratio: 5.03, gain: 0.075, decay: 3.4 },
  ],
  chime: [
    { ratio: 1, gain: 1, decay: 1.7 },
    { ratio: 2.76, gain: 0.34, decay: 2.15 },
    { ratio: 5.4, gain: 0.17, decay: 2.7 },
    { ratio: 8.93, gain: 0.07, decay: 3.4 },
  ],
  crystal: [
    { ratio: 1, gain: 1, decay: 1.05 },
    { ratio: 2.005, gain: 0.29, decay: 1.4 },
    { ratio: 3.99, gain: 0.17, decay: 1.9 },
    { ratio: 6.12, gain: 0.075, decay: 2.5 },
  ],
  string: [
    { ratio: 1, gain: 1, decay: 1 },
    { ratio: 2, gain: 0.29, decay: 1 },
    { ratio: 3, gain: 0.17, decay: 1 },
    { ratio: 4, gain: 0.105, decay: 1 },
    { ratio: 5, gain: 0.065, decay: 1 },
    { ratio: 6, gain: 0.04, decay: 1 },
    { ratio: 7, gain: 0.025, decay: 1 },
  ],
  pad: [
    { ratio: 0.5, gain: 0.16, decay: 1 },
    { ratio: 1, gain: 1, decay: 1 },
    { ratio: 2, gain: 0.2, decay: 1 },
    { ratio: 3, gain: 0.07, decay: 1 },
  ],
  bass: [
    { ratio: 0.5, gain: 0.3, decay: 0.75 },
    { ratio: 1, gain: 1, decay: 1 },
    { ratio: 2, gain: 0.16, decay: 1.8 },
  ],
};

const DECAY_BY_KIND: Record<ToneKind, number> = {
  celesta: 1.65,
  bell: 0.78,
  bronze: 0.5,
  pluck: 2.15,
  chime: 3.1,
  crystal: 1.15,
  string: 0,
  pad: 0,
  bass: 1.3,
};

const ATTACK_BY_KIND: Record<ToneKind, number> = {
  celesta: 0.003,
  bell: 0.004,
  bronze: 0.006,
  pluck: 0.004,
  chime: 0.002,
  crystal: 0.006,
  string: 0.24,
  pad: 0.7,
  bass: 0.003,
};

const clamp = (value: number, min: number, max: number): number =>
  Math.max(min, Math.min(max, value));

const smoothstep01 = (value: number): number => {
  const t = clamp(value, 0, 1);
  return t * t * (3 - 2 * t);
};

const midi = (note: number): number => 440 * Math.pow(2, (note - 69) / 12);

function createRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Add an additive acoustic voice. Independent left/right detuning is used for
 * the sustained bed, while discrete pan and delayed reflections supply width
 * for the shorter percussion and melodic events.
 */
function addTone(channels: StereoChannels, sampleRate: number, options: ToneOptions): void {
  const sampleCount = channels.left.length;
  const first = Math.max(0, Math.floor(options.start * sampleRate));
  const last = Math.min(sampleCount, Math.floor((options.start + options.duration) * sampleRate));
  if (last <= first || options.amplitude <= 0 || options.frequency <= 0) return;

  const attack = Math.max(1 / sampleRate, options.attack ?? ATTACK_BY_KIND[options.kind]);
  const defaultRelease = Math.min(0.5, options.duration * 0.22);
  const release = Math.max(
    1 / sampleRate,
    options.release !== undefined && options.duration > options.release
      ? options.release
      : defaultRelease,
  );
  const baseDecay = options.decay ?? DECAY_BY_KIND[options.kind];
  const brightness = options.brightness ?? 0;
  const detune = options.detune ?? 0;
  const pan = clamp(options.pan ?? 0, -1, 1);
  const leftGain = Math.cos((pan + 1) * Math.PI * 0.25);
  const rightGain = Math.sin((pan + 1) * Math.PI * 0.25);
  const phaseBase = options.phase ?? 0;
  const isPluck = options.kind === "pluck";
  const isString = options.kind === "string" || options.kind === "pad";

  for (const partial of PARTIALS[options.kind]) {
    const frequency = options.frequency * partial.ratio;
    const partialGain =
      options.amplitude *
      partial.gain *
      Math.pow(partial.ratio, -brightness);
    const decay = baseDecay * partial.decay;
    const phaseOffset = phaseBase * partial.ratio;

    if (Math.abs(detune) < 1e-9) {
      for (let index = first; index < last; index++) {
        const time = index / sampleRate - options.start;
        const attackEnvelope = time < attack ? time / attack : 1;
        const remaining = options.duration - time;
        const releaseEnvelope = remaining < release ? remaining / release : 1;
        let envelope = attackEnvelope * releaseEnvelope;
        if (decay !== 0) envelope *= Math.exp(-decay * time);

        let phase = TAU * frequency * time + phaseOffset;
        if (isPluck) phase += 0.018 * Math.exp(-time * 9) * partial.ratio;
        if (isString) phase += 0.0022 * Math.sin(TAU * 5.05 * time + phaseBase);
        const sample = Math.sin(phase) * partialGain * envelope;
        channels.left[index] += sample * leftGain;
        channels.right[index] += sample * rightGain;
      }
    } else {
      const leftFrequency = frequency * (1 - detune);
      const rightFrequency = frequency * (1 + detune);
      for (let index = first; index < last; index++) {
        const time = index / sampleRate - options.start;
        const attackEnvelope = time < attack ? time / attack : 1;
        const remaining = options.duration - time;
        const releaseEnvelope = remaining < release ? remaining / release : 1;
        let envelope = attackEnvelope * releaseEnvelope;
        if (decay !== 0) envelope *= Math.exp(-decay * time);

        const vibrato = 0.0018 * Math.sin(TAU * 4.9 * time + phaseBase);
        const leftSample = Math.sin(TAU * leftFrequency * time + phaseOffset + vibrato);
        const rightSample = Math.sin(TAU * rightFrequency * time + phaseOffset - vibrato);
        channels.left[index] += leftSample * partialGain * envelope * leftGain;
        channels.right[index] += rightSample * partialGain * envelope * rightGain;
      }
    }
  }
}

/** Main voice plus a quiet, opposite-side Haas reflection. */
function addWideTone(
  channels: StereoChannels,
  sampleRate: number,
  options: ToneOptions,
  reflection = 0.14,
  delaySec = 0.037,
): void {
  addTone(channels, sampleRate, options);
  if (options.start + delaySec >= options.start + options.duration) return;
  addTone(channels, sampleRate, {
    ...options,
    start: options.start + delaySec,
    duration: Math.max(0.01, options.duration - delaySec),
    amplitude: options.amplitude * reflection,
    pan: clamp(-(options.pan ?? 0) * 0.75 + 0.08, -0.9, 0.9),
    brightness: (options.brightness ?? 0) + 0.55,
    phase: (options.phase ?? 0) + 1.37,
  });
}

function addChord(
  channels: StereoChannels,
  sampleRate: number,
  options: ChordOptions,
): void {
  const duration = Math.max(0, options.end - options.start);
  if (duration <= 0) return;
  const spread = options.spread ?? 0.55;
  for (let index = 0; index < options.notes.length; index++) {
    const noteCount = Math.max(1, options.notes.length - 1);
    const pan = options.notes.length === 1 ? 0 : (index / noteCount * 2 - 1) * spread;
    addTone(channels, sampleRate, {
      start: options.start,
      frequency: midi(options.notes[index]),
      duration,
      amplitude: options.amplitude,
      kind: options.kind,
      pan,
      attack: options.attack ?? (options.kind === "pad" ? 0.85 : 0.32),
      release: options.release ?? 1.2,
      decay: 0,
      detune: options.kind === "pad" ? 0.00085 : 0.00055,
      brightness: options.brightness ?? 0.12,
      phase: index * 0.731 + 0.2,
    });
  }
}

/** Seeded, independently decorrelated noise for ticks, chimes, sparks and air. */
function addNoiseBurst(
  channels: StereoChannels,
  sampleRate: number,
  options: NoiseOptions,
): void {
  const first = Math.max(0, Math.floor(options.start * sampleRate));
  const last = Math.min(
    channels.left.length,
    Math.floor((options.start + options.duration) * sampleRate),
  );
  if (last <= first || options.amplitude <= 0) return;

  const randomLeft = createRandom(options.seed);
  const randomRight = createRandom((options.seed ^ 0x9e3779b9) >>> 0);
  const decay = options.decay ?? 0;
  const lowpass = options.lowpass ?? 0;
  const release = Math.max(
    1 / sampleRate,
    options.release !== undefined && options.duration > options.release
      ? options.release
      : Math.min(0.08, options.duration * 0.35),
  );
  const pan = clamp(options.pan ?? 0, -1, 1);
  const leftGain = Math.cos((pan + 1) * Math.PI * 0.25);
  const rightGain = Math.sin((pan + 1) * Math.PI * 0.25);
  let previousLeft = 0;
  let previousRight = 0;
  let lowLeft = 0;
  let lowRight = 0;

  for (let index = first; index < last; index++) {
    const time = index / sampleRate - options.start;
    const whiteLeft = randomLeft() * 2 - 1;
    const whiteRight = randomRight() * 2 - 1;
    let signalLeft: number;
    let signalRight: number;
    if (lowpass > 0) {
      lowLeft += lowpass * (whiteLeft - lowLeft);
      lowRight += lowpass * (whiteRight - lowRight);
      signalLeft = lowLeft;
      signalRight = lowRight;
    } else {
      signalLeft = whiteLeft - previousLeft;
      signalRight = whiteRight - previousRight;
      previousLeft = whiteLeft;
      previousRight = whiteRight;
    }
    const attackEnvelope = Math.min(1, time * sampleRate * 0.2);
    const remaining = options.duration - time;
    const releaseEnvelope = remaining < release ? remaining / release : 1;
    const envelope = attackEnvelope * releaseEnvelope * (decay === 0 ? 1 : Math.exp(-decay * time));
    channels.left[index] += signalLeft * options.amplitude * envelope * leftGain;
    channels.right[index] += signalRight * options.amplitude * envelope * rightGain;
  }
}

function addClockTick(
  channels: StereoChannels,
  sampleRate: number,
  start: number,
  pan: number,
  accent: boolean,
  seed: number,
): void {
  const amplitude = accent ? 0.07 : 0.052;
  addNoiseBurst(channels, sampleRate, {
    start,
    duration: 0.055,
    amplitude,
    pan,
    seed,
    decay: 65,
    release: 0.012,
  });
  addTone(channels, sampleRate, {
    start,
    frequency: accent ? 2180 : 1840,
    duration: 0.085,
    amplitude: amplitude * 0.65,
    kind: "chime",
    pan: clamp(-pan * 0.4, -0.7, 0.7),
    attack: 0.001,
    release: 0.025,
    decay: 48,
    brightness: 0.8,
    phase: seed * 0.001,
  });
}

function addSleighBell(
  channels: StereoChannels,
  sampleRate: number,
  start: number,
  pan: number,
  accent: boolean,
  seed: number,
): void {
  const amplitude = accent ? 0.055 : 0.032;
  addNoiseBurst(channels, sampleRate, {
    start,
    duration: 0.2,
    amplitude,
    pan,
    seed,
    decay: 18,
    release: 0.05,
  });
  const base = accent ? 6220 : 5180;
  addTone(channels, sampleRate, {
    start,
    frequency: base,
    duration: 0.28,
    amplitude: amplitude * 0.52,
    kind: "chime",
    pan: -pan * 0.35,
    attack: 0.001,
    release: 0.08,
    decay: 17,
    phase: seed * 0.003,
  });
}

function addGoldenBell(channels: StereoChannels, sampleRate: number): void {
  const start = 14.5;
  const frequency = midi(74); // D5: brilliant but still warm beside the pad.
  addTone(channels, sampleRate, {
    start,
    frequency,
    duration: 6.6,
    amplitude: 0.34,
    kind: "bell",
    pan: -0.12,
    attack: 0.003,
    release: 0.65,
    decay: 0.76,
    detune: 0.00035,
    phase: 0.4,
  });
  addTone(channels, sampleRate, {
    start: start + 0.002,
    frequency: frequency * 0.5,
    duration: 5.8,
    amplitude: 0.095,
    kind: "bell",
    pan: 0.2,
    attack: 0.005,
    release: 0.7,
    decay: 0.85,
    detune: 0.0005,
    phase: 1.1,
  });

  // Unequal early reflections create a broad, realistic open-air decay.
  const reflections = [
    { delay: 0.041, gain: 0.12, pan: -0.78 },
    { delay: 0.083, gain: 0.085, pan: 0.72 },
    { delay: 0.137, gain: 0.05, pan: -0.42 },
  ];
  for (const reflection of reflections) {
    addTone(channels, sampleRate, {
      start: start + reflection.delay,
      frequency,
      duration: 6.6 - reflection.delay,
      amplitude: 0.34 * reflection.gain,
      kind: "bell",
      pan: reflection.pan,
      attack: 0.004,
      release: 0.65,
      decay: 0.82,
      brightness: 0.7,
      phase: reflection.delay * 9,
    });
  }
  addNoiseBurst(channels, sampleRate, {
    start,
    duration: 0.075,
    amplitude: 0.055,
    pan: -0.15,
    seed: 14501,
    decay: 48,
    release: 0.02,
  });
}

function addSparkFountain(
  channels: StereoChannels,
  sampleRate: number,
  start: number,
  end: number,
  count: number,
  seed: number,
  centerPan: number,
): void {
  const random = createRandom(seed);
  for (let index = 0; index < count; index++) {
    const at = start + (end - start) * random();
    const pan = clamp(centerPan + (random() - 0.5) * 1.15, -0.95, 0.95);
    const duration = 0.018 + random() * 0.042;
    const amplitude = 0.009 + random() * 0.018;
    addNoiseBurst(channels, sampleRate, {
      start: at,
      duration,
      amplitude,
      pan,
      seed: seed + index * 31,
      decay: 55 + random() * 35,
      release: Math.min(0.015, duration * 0.5),
    });
    if (index % 3 === 0) {
      addTone(channels, sampleRate, {
        start: at,
        frequency: 3900 + random() * 4300,
        duration: 0.065 + random() * 0.07,
        amplitude: amplitude * 0.42,
        kind: "crystal",
        pan: -pan * 0.5,
        attack: 0.001,
        release: 0.035,
        decay: 32,
        brightness: 0.4,
        phase: random() * TAU,
      });
    }
  }
}

function addTrainPulse(
  channels: StereoChannels,
  sampleRate: number,
  start: number,
  pan: number,
  strength: number,
  seed: number,
): void {
  addWideTone(
    channels,
    sampleRate,
    {
      start,
      frequency: 72 + strength * 9,
      duration: 0.3,
      amplitude: 0.07 * strength,
      kind: "bass",
      pan,
      attack: 0.002,
      release: 0.11,
      decay: 10,
      brightness: 0.4,
      phase: seed * 0.01,
    },
    0.055,
    0.019,
  );
  addNoiseBurst(channels, sampleRate, {
    start: start + 0.014,
    duration: 0.09,
    amplitude: 0.018 * strength,
    pan: -pan * 0.65,
    seed,
    decay: 34,
    release: 0.03,
  });
}

function addFireworkBoom(
  channels: StereoChannels,
  sampleRate: number,
  start: number,
  pan: number,
  amplitude: number,
  seed: number,
): void {
  const duration = 2.7;
  const first = Math.max(0, Math.floor(start * sampleRate));
  const last = Math.min(channels.left.length, Math.floor((start + duration) * sampleRate));
  if (last <= first) return;
  const randomLeft = createRandom(seed);
  const randomRight = createRandom((seed ^ 0xa511e9b3) >>> 0);
  const leftGain = Math.cos((pan + 1) * Math.PI * 0.25);
  const rightGain = Math.sin((pan + 1) * Math.PI * 0.25);
  let phase = 0;
  let lowLeft = 0;
  let lowRight = 0;

  for (let index = first; index < last; index++) {
    const time = index / sampleRate - start;
    const frequency = 47 + 74 * Math.exp(-time * 6.5) + 7 * Math.exp(-time * 2.2);
    phase += TAU * frequency / sampleRate;
    lowLeft += 0.075 * (randomLeft() * 2 - 1 - lowLeft);
    lowRight += 0.075 * (randomRight() * 2 - 1 - lowRight);
    const attackEnvelope = Math.min(1, time * 130);
    const releaseEnvelope = Math.min(1, (duration - time) / 0.35);
    const envelope = attackEnvelope * releaseEnvelope * Math.exp(-time * 1.75);
    const left = (Math.sin(phase) * 0.92 + lowLeft * 0.72) * envelope * amplitude;
    const right = (Math.sin(phase * 1.0015) * 0.92 + lowRight * 0.72) * envelope * amplitude;
    channels.left[index] += left * leftGain;
    channels.right[index] += right * rightGain;
  }
  addNoiseBurst(channels, sampleRate, {
    start,
    duration: 0.19,
    amplitude: amplitude * 0.16,
    pan: -pan * 0.5,
    seed: seed ^ 0x68bc21eb,
    decay: 17,
    release: 0.06,
  });
}

function addBronzeBell(
  channels: StereoChannels,
  sampleRate: number,
  start: number,
  pan: number,
  seed: number,
): void {
  const frequency = midi(50); // D3, with a sub-octave bronze body.
  addTone(channels, sampleRate, {
    start,
    frequency,
    duration: 6.4,
    amplitude: 0.36,
    kind: "bronze",
    pan,
    attack: 0.005,
    release: 0.8,
    decay: 0.5,
    detune: 0.0004,
    phase: seed * 0.013,
  });
  addTone(channels, sampleRate, {
    start: start + 0.003,
    frequency: frequency * 0.5,
    duration: 6.1,
    amplitude: 0.13,
    kind: "bronze",
    pan: -pan * 0.6,
    attack: 0.006,
    release: 0.85,
    decay: 0.57,
    detune: 0.00055,
    phase: 0.8,
  });
  addTone(channels, sampleRate, {
    start: start + 0.061,
    frequency,
    duration: 6.25,
    amplitude: 0.038,
    kind: "bronze",
    pan: clamp(-pan * 0.9 + 0.18, -0.9, 0.9),
    attack: 0.006,
    release: 0.8,
    decay: 0.56,
    brightness: 0.85,
    phase: 2.1,
  });
  addNoiseBurst(channels, sampleRate, {
    start,
    duration: 0.12,
    amplitude: 0.06,
    pan,
    seed,
    decay: 29,
    release: 0.04,
  });
}

function addBrandFirework(channels: StereoChannels, sampleRate: number): void {
  addFireworkBoom(channels, sampleRate, 32.82, -0.08, 0.36, 32821);
  addSparkFountain(channels, sampleRate, 32.65, 34.15, 34, 33140, 0.05);

  const ascending = [74, 78, 81, 86];
  ascending.forEach((note, index) => {
    addWideTone(channels, sampleRate, {
      start: 32.72 + index * 0.082,
      frequency: midi(note),
      duration: 1.3,
      amplitude: 0.065,
      kind: "crystal",
      pan: -0.72 + index * 0.48,
      attack: 0.003,
      release: 0.38,
      decay: 2.2,
      phase: index * 0.9,
    });
  });

  // The Ling silhouette blossoms into a bright D-major crystalline chord.
  const chord = [62, 66, 69, 74, 78, 81];
  chord.forEach((note, index) => {
    addWideTone(
      channels,
      sampleRate,
      {
        start: 33.0 + index * 0.012,
        frequency: midi(note),
        duration: 3.75,
        amplitude: 0.072,
        kind: "crystal",
        pan: -0.78 + index * 0.312,
        attack: 0.008,
        release: 0.85,
        decay: 1.05,
        detune: 0.00025,
        phase: index * 0.67,
      },
      0.11,
      0.047 + index * 0.003,
    );
  });
  addChord(channels, sampleRate, {
    start: 32.95,
    end: 37.1,
    notes: [50, 57, 62, 66],
    amplitude: 0.04,
    kind: "string",
    spread: 0.5,
    attack: 0.12,
    release: 1.1,
    brightness: 0.25,
  });
}

function compose(channels: StereoChannels, sampleRate: number): void {
  // A continuous D-major-centered bed keeps all six neighborhoods related.
  addChord(channels, sampleRate, {
    start: 0, end: 10.1, notes: [50, 57, 62, 66], amplitude: 0.043,
    kind: "pad", spread: 0.48, attack: 0.75, release: 1.6,
  });
  addChord(channels, sampleRate, {
    start: 8.55, end: 18.65, notes: [47, 54, 59, 66], amplitude: 0.04,
    kind: "pad", spread: 0.58, attack: 1.0, release: 1.8,
  });
  addChord(channels, sampleRate, {
    start: 17.75, end: 30.15, notes: [50, 57, 64, 69], amplitude: 0.046,
    kind: "pad", spread: 0.62, attack: 1.0, release: 1.8,
  });
  addChord(channels, sampleRate, {
    start: 29.35, end: 38.25, notes: [43, 50, 55, 59, 62], amplitude: 0.043,
    kind: "string", spread: 0.64, attack: 0.7, release: 1.65,
  });
  addChord(channels, sampleRate, {
    start: 36.95, end: 41.35, notes: [45, 52, 57, 64], amplitude: 0.041,
    kind: "pad", spread: 0.55, attack: 0.65, release: 1.55,
  });

  // 0–9 s: intimate escapement and music-box/celesta melody.
  for (let index = 0; index < 12; index++) {
    const at = 0.34 + index * 0.72;
    const pan = -0.32 + 0.64 * ((index % 4) / 3);
    addClockTick(channels, sampleRate, at, pan, index % 4 === 0, 1000 + index * 17);
    if (index % 2 === 1) {
      addClockTick(channels, sampleRate, at + 0.105, -pan * 0.7, false, 1100 + index * 19);
    }
  }

  const openingMelody: ReadonlyArray<readonly [number, number, number]> = [
    [0.68, 74, -0.55], [1.28, 78, -0.25], [1.88, 81, 0.08],
    [2.56, 78, 0.42], [3.17, 76, 0.58], [3.77, 74, 0.28],
    [4.45, 71, -0.12], [5.06, 74, -0.48], [5.75, 78, -0.18],
    [6.43, 83, 0.22], [7.06, 81, 0.54], [7.74, 78, 0.2],
    [8.34, 74, -0.18], [8.78, 69, -0.48],
  ];
  openingMelody.forEach(([at, note, pan], index) => {
    addWideTone(channels, sampleRate, {
      start: at,
      frequency: midi(note),
      duration: 1.9,
      amplitude: 0.13,
      kind: "celesta",
      pan,
      attack: 0.003,
      release: 0.46,
      decay: 1.75,
      detune: 0.00018,
      phase: index * 0.47,
    });
  });
  [8.15, 8.48, 8.84, 9.15].forEach((at, index) => {
    addWideTone(channels, sampleRate, {
      start: at,
      frequency: midi([86, 93, 90, 93][index]),
      duration: 1.65,
      amplitude: 0.036,
      kind: "chime",
      pan: -0.65 + index * 0.42,
      decay: 2.25,
      release: 0.5,
      phase: index,
    });
  });

  // 9–18 s: light winter rhythm and one wide golden-bell statement.
  for (let index = 0; index < 17; index++) {
    const at = 9.18 + index * 0.48;
    addSleighBell(
      channels,
      sampleRate,
      at,
      Math.sin(index * 1.71) * 0.62,
      index % 4 === 0,
      2000 + index * 23,
    );
  }
  for (let index = 0; index < 6; index++) {
    addWideTone(channels, sampleRate, {
      start: 9.1 + index * 1.48,
      frequency: midi(index % 2 === 0 ? 50 : 45),
      duration: 1.2,
      amplitude: 0.055,
      kind: "bass",
      pan: index % 2 === 0 ? -0.22 : 0.22,
      attack: 0.02,
      release: 0.55,
      decay: 1.8,
      brightness: 0.4,
      phase: index * 0.4,
    });
  }
  addGoldenBell(channels, sampleRate);

  // 18–30 s: guzheng-like plucked phrases, low octave answers and water air.
  const canalMelody: ReadonlyArray<readonly [number, number, number]> = [
    [18.18, 74, -0.46], [18.55, 76, -0.15], [18.93, 78, 0.2],
    [19.35, 81, 0.52], [19.84, 78, 0.35], [20.25, 76, 0.06],
    [20.72, 74, -0.28], [21.16, 71, -0.55], [21.72, 69, -0.22],
    [22.2, 71, 0.12], [22.66, 74, 0.44], [23.15, 76, 0.57],
    [23.72, 78, 0.32], [24.22, 81, -0.02], [24.76, 83, 0.38],
    [25.25, 81, 0.62], [25.72, 78, 0.3], [26.16, 76, -0.05],
    [26.58, 74, -0.38], [27.06, 71, -0.6], [27.57, 69, -0.25],
    [28.12, 74, 0.12], [28.57, 76, 0.4], [29.02, 78, 0.58],
    [29.43, 81, 0.24],
  ];
  canalMelody.forEach(([at, note, pan], index) => {
    addWideTone(channels, sampleRate, {
      start: at,
      frequency: midi(note),
      duration: 1.75,
      amplitude: 0.115,
      kind: "pluck",
      pan,
      attack: 0.004,
      release: 0.34,
      decay: 2.25,
      detune: 0.00015,
      phase: index * 0.39,
    }, 0.12, 0.043 + (index % 3) * 0.008);
    if (index % 4 === 0) {
      addTone(channels, sampleRate, {
        start: at + 0.018,
        frequency: midi(note - 12),
        duration: 1.9,
        amplitude: 0.055,
        kind: "pluck",
        pan: -pan * 0.7,
        attack: 0.006,
        release: 0.45,
        decay: 1.9,
        brightness: 0.45,
        phase: 1.3,
      });
    }
  });

  // Soft pentatonic strums under the solo line.
  [
    [18.05, [50, 57, 62, 66]],
    [22.0, [47, 54, 59, 66]],
    [25.95, [50, 57, 64, 69]],
    [28.95, [45, 52, 57, 64]],
  ].forEach(([at, notes], phraseIndex) => {
    const chordNotes = notes as readonly number[];
    chordNotes.forEach((note, index) => {
      addTone(channels, sampleRate, {
        start: Number(at) + index * 0.047,
        frequency: midi(note),
        duration: 2.1,
        amplitude: 0.045,
        kind: "pluck",
        pan: -0.52 + index * 0.35,
        attack: 0.005,
        release: 0.5,
        decay: 1.9,
        brightness: 0.32,
        phase: phraseIndex + index * 0.6,
      });
    });
  });

  addSparkFountain(channels, sampleRate, 20.8, 23.15, 58, 24012, -0.1);
  addSparkFountain(channels, sampleRate, 26.55, 28.4, 52, 26014, 0.32);
  [18.7, 20.35, 23.8, 25.45, 28.75].forEach((at, index) => {
    addWideTone(channels, sampleRate, {
      start: at,
      frequency: [1568, 1760, 2093, 1976, 2349][index],
      duration: 0.52,
      amplitude: 0.026,
      kind: "pluck",
      pan: -0.55 + index * 0.27,
      attack: 0.002,
      release: 0.22,
      decay: 7.2,
      phase: index * 0.8,
    });
  });

  // 30–37.5 s: rail momentum, rising strings, and the Ling brand chord.
  for (let index = 0; index < 16; index++) {
    const at = 30.08 + index * 0.46;
    const progress = index / 15;
    addTrainPulse(
      channels,
      sampleRate,
      at,
      Math.sin(index * 1.43) * 0.4,
      0.72 + progress * 0.34,
      30000 + index * 29,
    );
  }
  addChord(channels, sampleRate, {
    start: 29.9, end: 33.25, notes: [43, 50, 55, 59, 62], amplitude: 0.029,
    kind: "string", spread: 0.65, attack: 0.45, release: 0.85, brightness: 0.2,
  });
  addChord(channels, sampleRate, {
    start: 32.7, end: 36.2, notes: [45, 52, 57, 61, 64], amplitude: 0.03,
    kind: "string", spread: 0.6, attack: 0.4, release: 0.9, brightness: 0.22,
  });
  [
    [30.15, 76, -0.46, 1.85], [31.15, 78, -0.12, 1.9],
    [32.08, 81, 0.32, 2.0], [33.0, 86, 0.58, 2.7],
    [34.85, 83, -0.35, 1.9], [35.85, 81, 0.08, 2.0],
  ].forEach(([at, note, pan, duration], index) => {
    addWideTone(channels, sampleRate, {
      start: at,
      frequency: midi(note),
      duration,
      amplitude: 0.042,
      kind: "string",
      pan,
      attack: 0.28,
      release: 0.65,
      decay: 0.25,
      detune: 0.0005,
      brightness: 0.2,
      phase: index * 0.7,
    });
  });
  addBrandFirework(channels, sampleRate);

  // 37.5–46 s: fireworks, three bronze tolls, and the warm 2027 resolve.
  addFireworkBoom(channels, sampleRate, 37.72, -0.55, 0.28, 37720);
  addFireworkBoom(channels, sampleRate, 38.42, 0.5, 0.3, 38420);
  addFireworkBoom(channels, sampleRate, 39.3, -0.2, 0.32, 39300);
  addFireworkBoom(channels, sampleRate, 40.12, 0.58, 0.34, 40120);
  addFireworkBoom(channels, sampleRate, 41.02, 0.0, 0.42, 41020);
  addSparkFountain(channels, sampleRate, 37.85, 38.55, 22, 37911, -0.4);
  addSparkFountain(channels, sampleRate, 39.35, 40.0, 24, 39311, 0.4);
  addSparkFountain(channels, sampleRate, 41.0, 41.65, 30, 41011, 0.0);

  addBronzeBell(channels, sampleRate, 38.55, -0.38, 38550);
  addBronzeBell(channels, sampleRate, 39.7, 0.34, 39700);
  addBronzeBell(channels, sampleRate, 40.82, -0.06, 40820);

  addChord(channels, sampleRate, {
    start: 40.96, end: 46.0, notes: [50, 57, 62, 66, 69, 74], amplitude: 0.052,
    kind: "pad", spread: 0.68, attack: 0.58, release: 2.4, brightness: 0.15,
  });
  addChord(channels, sampleRate, {
    start: 41.02, end: 45.92, notes: [50, 57, 62, 66, 69], amplitude: 0.024,
    kind: "string", spread: 0.62, attack: 0.75, release: 2.2, brightness: 0.2,
  });
  [74, 78, 81, 86].forEach((note, index) => {
    addWideTone(channels, sampleRate, {
      start: 41.1 + index * 0.13,
      frequency: midi(note),
      duration: 3.7,
      amplitude: 0.062,
      kind: "celesta",
      pan: -0.55 + index * 0.37,
      attack: 0.006,
      release: 0.9,
      decay: 1.35,
      phase: index * 0.77,
    });
  });
}

/** Soft waveform shaping, boundary fades, and deterministic peak normalization. */
function finalizeMaster(channels: StereoChannels, sampleRate: number, durationSec: number): void {
  const length = channels.left.length;
  if (length === 0) return;
  const duration = length / sampleRate;
  const fadeIn = Math.max(1 / sampleRate, Math.min(0.35, duration * 0.08));
  const fadeOut = Math.max(1 / sampleRate, Math.min(2.8, duration * 0.18));
  let peak = 0;

  for (let index = 0; index < length; index++) {
    const time = index / sampleRate;
    const fade = smoothstep01(time / fadeIn) * smoothstep01((duration - time) / fadeOut);
    const rawLeft = channels.left[index];
    const rawRight = channels.right[index];
    // tanh is only a gentle soft limiter here; final normalization happens
    // afterwards so the delivered peak remains consistent and click-free.
    let left = Number.isFinite(rawLeft) ? Math.tanh(rawLeft * 1.2) / 1.2 : 0;
    let right = Number.isFinite(rawRight) ? Math.tanh(rawRight * 1.2) / 1.2 : 0;
    left *= fade;
    right *= fade;
    channels.left[index] = left;
    channels.right[index] = right;
    peak = Math.max(peak, Math.abs(left), Math.abs(right));
  }

  const gain = peak > 1e-9 ? MASTER_PEAK / peak : 0;
  const edgeSamples = Math.min(32, length);
  for (let index = 0; index < length; index++) {
    let left = channels.left[index] * gain;
    let right = channels.right[index] * gain;
    if (index < edgeSamples) {
      const edgeFade = index / edgeSamples;
      left *= edgeFade;
      right *= edgeFade;
    }
    const samplesFromEnd = length - 1 - index;
    if (samplesFromEnd < edgeSamples) {
      const edgeFade = samplesFromEnd / edgeSamples;
      left *= edgeFade;
      right *= edgeFade;
    }
    channels.left[index] = left;
    channels.right[index] = right;
  }
  // Explicit zero endpoints make trimming and loop boundaries especially safe.
  channels.left[0] = 0;
  channels.right[0] = 0;
  channels.left[length - 1] = 0;
  channels.right[length - 1] = 0;
}

/**
 * Synthesize the complete tour score. The default is exactly 48 kHz; a
 * different rate is supported for offline probing and clean resampling tests.
 */
export function synthesizeStereoScore(
  durationSec: number,
  sampleRate = 48000,
): StereoScoreBuffer {
  if (!Number.isFinite(durationSec) || durationSec < 0) {
    throw new RangeError("durationSec must be a finite, non-negative number.");
  }
  if (!Number.isFinite(sampleRate) || sampleRate <= 0) {
    throw new RangeError("sampleRate must be a finite, positive number.");
  }

  const sampleCount = Math.floor(durationSec * sampleRate);
  const left = new Float32Array(sampleCount);
  const right = new Float32Array(sampleCount);
  if (sampleCount > 0) {
    const channels: StereoChannels = { left, right };
    // Composition uses the tour's real-time landmarks even for small probes;
    // voices are clipped safely to the returned buffer by every voice writer.
    compose(channels, sampleRate);
    finalizeMaster(channels, sampleRate, durationSec);
  }

  return { sampleRate, durationSec, left, right };
}
