import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { TOUR_DURATION_SEC, type ObstacleVolume } from "../contracts/tourContract.ts";
import { loadPreStagedAssets } from "./assetLoader.ts";
import { createEnvironmentAndSky, queryTerrainHeight } from "../generated/environmentAndSky.ts";
import { createWinterVillage } from "../generated/winterVillage.ts";
import { createOrientalWaterTown } from "../generated/orientalWaterTown.ts";
import { createCameraChoreography } from "../generated/cameraChoreography.ts";
import { synthesizeStereoScore } from "../generated/stereoSoundtrack.ts";

export interface ViewOverride {
  cam: [number, number, number];
  look: [number, number, number];
  fov?: number;
  near?: number;
}

declare global {
  interface Window {
    __TOUR_HOST__?: {
      stepTo: (sec: number, override?: ViewOverride) => Record<string, unknown>;
      setHudVisible: (visible: boolean) => void;
      getTelemetry: () => Record<string, unknown>;
      auditMotionAndClearance: () => Record<string, unknown>;
      probeAudio: () => Record<string, unknown>;
      renderAudioPcm: (durationSec?: number, sampleRate?: number) => { left: Float32Array; right: Float32Array; sampleRate: number };
    };
    __TOUR_DEBUG__?: Record<string, unknown>;
  }
}

async function boot(): Promise<void> {
  const container = document.getElementById("app")!;
  const params = new URLSearchParams(window.location.search);
  const deterministic = params.get("deterministic") === "1";

  const w = container.clientWidth || window.innerWidth || 1280;
  const h = container.clientHeight || window.innerHeight || 720;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x090f1f);

  const camera = new THREE.PerspectiveCamera(50, w / h, 0.05, 1400);
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance", preserveDrawingBuffer: deterministic });
  renderer.setSize(w, h);
  renderer.setPixelRatio(deterministic ? 1 : Math.min(window.devicePixelRatio || 1, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.info.autoReset = false;
  container.appendChild(renderer.domElement);

  const fallbackHemi = new THREE.HemisphereLight(0x89a8dc, 0x202a40, 0.55);
  scene.add(fallbackHemi);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.enabled = false;

  const assets = await loadPreStagedAssets(renderer);
  const environment = createEnvironmentAndSky({ scene, camera, renderer, assets });
  const winter = createWinterVillage({ assets });
  const oriental = createOrientalWaterTown({ assets });
  const director = createCameraChoreography();
  await assets.waitForPendingTextures();

  scene.add(environment.group, winter.group, oriental.group, director.group);
  const obstacles: ObstacleVolume[] = [...winter.obstacles, ...oriental.obstacles];

  let timeSec = 0;
  let playing = !deterministic;
  let freeOrbit = false;
  let audioCtx: AudioContext | null = null;
  let audioSource: AudioBufferSourceNode | null = null;
  let soundOn = false;

  const hud = document.createElement("div");
  hud.className = "tour-hud";
  if (deterministic) hud.hidden = true;
  hud.innerHTML = `
    <button type="button" id="btn-play">Pause</button>
    <input type="range" id="scrubber" min="0" max="${TOUR_DURATION_SEC}" step="0.05" value="0" aria-label="Timeline" />
    <span id="time-readout">00.0 / ${TOUR_DURATION_SEC.toFixed(1)}s</span>
    <button type="button" id="btn-sound">Sound Off</button>
  `;
  container.appendChild(hud);

  const btnPlay = hud.querySelector<HTMLButtonElement>("#btn-play")!;
  const scrubber = hud.querySelector<HTMLInputElement>("#scrubber")!;
  const readout = hud.querySelector<HTMLSpanElement>("#time-readout")!;
  const btnSound = hud.querySelector<HTMLButtonElement>("#btn-sound")!;

  renderer.domElement.addEventListener("pointerdown", () => {
    if (!deterministic && !freeOrbit) {
      freeOrbit = true;
      playing = false;
      btnPlay.textContent = "Resume Tour";
      controls.enabled = true;
      controls.target.copy(director.sample(timeSec).lookAt);
      controls.update();
    }
  }, { capture: true });

  function stopAudioNode(): void {
    if (audioSource) {
      try { audioSource.stop(); audioSource.disconnect(); } catch {}
      audioSource = null;
    }
  }

  function startAudioAt(offsetSec: number): void {
    stopAudioNode();
    if (!soundOn) return;
    if (!audioCtx) audioCtx = new AudioContext({ sampleRate: 48000 });
    if (audioCtx.state === "suspended") void audioCtx.resume();
    const score = synthesizeStereoScore(TOUR_DURATION_SEC, audioCtx.sampleRate);
    if (score.left.length === 0) return;
    const buf = audioCtx.createBuffer(2, score.left.length, score.sampleRate);
    buf.getChannelData(0).set(score.left);
    buf.getChannelData(1).set(score.right);
    const src = audioCtx.createBufferSource();
    src.buffer = buf;
    src.connect(audioCtx.destination);
    src.start(0, Math.max(0, Math.min(TOUR_DURATION_SEC - 0.1, offsetSec)));
    audioSource = src;
  }

  btnPlay.addEventListener("click", () => {
    if (freeOrbit) {
      freeOrbit = false;
      controls.enabled = false;
      playing = true;
    } else {
      playing = !playing;
    }
    btnPlay.textContent = playing ? "Pause" : "Play";
    if (playing && soundOn) startAudioAt(timeSec);
    else stopAudioNode();
  });

  scrubber.addEventListener("input", () => {
    playing = false;
    freeOrbit = false;
    controls.enabled = false;
    btnPlay.textContent = "Play";
    stopAudioNode();
    applyFrame(Number(scrubber.value));
  });

  btnSound.addEventListener("click", () => {
    soundOn = !soundOn;
    btnSound.textContent = soundOn ? "Sound On" : "Sound Off";
    if (soundOn && playing) startAudioAt(timeSec);
    else stopAudioNode();
  });

  function applyFrame(sec: number, override?: ViewOverride): Record<string, unknown> {
    timeSec = Math.max(0, Math.min(TOUR_DURATION_SEC, sec));
    const s = director.sample(timeSec);
    if (override) {
      camera.position.set(override.cam[0], override.cam[1], override.cam[2]);
      camera.fov = override.fov ?? 52;
      camera.near = override.near ?? 0.15;
      camera.updateProjectionMatrix();
      camera.up.set(0, 1, 0);
      camera.lookAt(override.look[0], override.look[1], override.look[2]);
    } else if (!freeOrbit) {
      camera.position.copy(s.cameraPos);
      camera.fov = s.fov;
      camera.near = s.near;
      camera.updateProjectionMatrix();
      camera.up.set(0, 1, 0);
      camera.lookAt(s.lookAt);
      if (Math.abs(s.rollRad) > 1e-4) camera.rotateZ(s.rollRad);
    } else {
      controls.update();
    }
    director.update(timeSec, camera.position);
    winter.update(timeSec, s.guidePos, camera.position);
    oriental.update(timeSec, s.guidePos, camera.position);
    environment.update(timeSec, s.midnightBlend, camera.position);
    renderer.info.reset();
    environment.renderFrame();
    scrubber.value = timeSec.toFixed(2);
    readout.textContent = `${timeSec.toFixed(1).padStart(4, "0")} / ${TOUR_DURATION_SEC.toFixed(1)}s`;
    return getTelemetry();
  }

  function getTelemetry(): Record<string, unknown> {
    let meshCount = 0;
    scene.traverse((o) => { if ((o as THREE.Mesh).isMesh) meshCount++; });
    return {
      timeSec: Number(timeSec.toFixed(2)),
      drawCalls: renderer.info.render.calls,
      triangles: renderer.info.render.triangles,
      meshCount,
      loadedModels: assets.listLoadedModelIds(),
    };
  }

  window.addEventListener("resize", () => {
    const nw = container.clientWidth || window.innerWidth;
    const nh = container.clientHeight || window.innerHeight;
    camera.aspect = nw / Math.max(1, nh);
    camera.updateProjectionMatrix();
    renderer.setSize(nw, nh);
    environment.resize(nw, nh);
    if (!playing) applyFrame(timeSec);
  });

  window.__TOUR_DEBUG__ = { THREE, scene, camera, renderer, assets, environment, winter, oriental, director, queryTerrainHeight };
  window.__TOUR_HOST__ = {
    stepTo: (sec, override) => applyFrame(sec, override),
    setHudVisible: (vis) => { hud.hidden = !vis; },
    getTelemetry,
    auditMotionAndClearance: () => {
      const collisions: string[] = [];
      for (let t = 0; t <= TOUR_DURATION_SEC; t += 0.25) {
        const s = director.sample(t);
        for (const ob of obstacles) {
          if (ob.box.containsPoint(s.cameraPos)) {
            collisions.push(`${ob.id}@${t.toFixed(2)}s`);
          }
        }
      }
      const dt = 1 / 60;
      const n = Math.floor(TOUR_DURATION_SEC * 60);
      const pos: THREE.Vector3[] = [];
      for (let i = 0; i <= n; i++) pos.push(director.sample(i * dt).cameraPos.clone());
      let maxAccel = 0;
      let accelSpikesOver120 = 0;
      for (let i = 1; i < n; i++) {
        const ax = (pos[i + 1].x - 2 * pos[i].x + pos[i - 1].x) / (dt * dt);
        const ay = (pos[i + 1].y - 2 * pos[i].y + pos[i - 1].y) / (dt * dt);
        const az = (pos[i + 1].z - 2 * pos[i].z + pos[i - 1].z) / (dt * dt);
        const a = Math.hypot(ax, ay, az);
        if (a > maxAccel) maxAccel = a;
        if (a > 120) accelSpikesOver120++;
      }
      return {
        obstacleCount: obstacles.length,
        collisions: collisions.slice(0, 10),
        collisionCount: collisions.length,
        maxPosAccel_m_s2: Number(maxAccel.toFixed(2)),
        accelSpikesOver120,
      };
    },
    probeAudio: () => {
      const score = synthesizeStereoScore(TOUR_DURATION_SEC, 48000);
      if (score.left.length === 0) return { nonSilent: false, maxDb: -100, meanDb: -100, stereoDiff: 0 };
      let peak = 0, sumSq = 0, diffSq = 0;
      const len = Math.min(score.left.length, score.right.length);
      for (let i = 0; i < len; i++) {
        const l = score.left[i], r = score.right[i];
        const m = Math.max(Math.abs(l), Math.abs(r));
        if (m > peak) peak = m;
        sumSq += 0.5 * (l * l + r * r);
        diffSq += (l - r) * (l - r);
      }
      const maxDb = 20 * Math.log10(Math.max(1e-6, peak));
      const meanDb = 10 * Math.log10(Math.max(1e-12, sumSq / Math.max(1, len)));
      return {
        nonSilent: peak > 0.02 && meanDb > -45,
        maxDb: Number(maxDb.toFixed(2)),
        meanDb: Number(meanDb.toFixed(2)),
        stereoDiff: Number(Math.sqrt(diffSq / Math.max(1, len)).toFixed(4)),
        sampleRate: score.sampleRate,
      };
    },
    renderAudioPcm: (dur = TOUR_DURATION_SEC, sr = 48000) => {
      const s = synthesizeStereoScore(dur, sr);
      return { left: s.left, right: s.right, sampleRate: s.sampleRate };
    },
  };

  applyFrame(0);
  let prev = performance.now();
  function tick(now: number): void {
    const dt = Math.min(0.05, (now - prev) / 1000);
    prev = now;
    if (playing) {
      let next = timeSec + dt;
      if (next > TOUR_DURATION_SEC) {
        next = 0;
        if (soundOn) startAudioAt(0);
      }
      applyFrame(next);
    } else if (freeOrbit) {
      applyFrame(timeSec);
    }
    requestAnimationFrame(tick);
  }
  if (!deterministic) requestAnimationFrame(tick);
}

void boot();
