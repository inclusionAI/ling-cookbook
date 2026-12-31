#!/usr/bin/env node
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { buildWorkspace, launchWebglChromium } from "../tools/probeRunner.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_DIR = path.resolve(__dirname, "../..");

const FPS = 60;
const DURATION_SEC = 46.0;
const TOTAL_FRAMES = Math.round(DURATION_SEC * FPS) + 1; // 2761 frames
const SAMPLE_RATE = 48000;

const MIME: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".glb": "model/gltf-binary",
  ".hdr": "application/octet-stream",
};

function writeStereoWav16(wavPath: string, left: number[], right: number[], sampleRate: number): void {
  const numSamples = Math.min(left.length, right.length);
  const dataSize = numSamples * 4;
  const buf = Buffer.alloc(44 + dataSize);
  buf.write("RIFF", 0);
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write("WAVE", 8);
  buf.write("fmt ", 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20); // PCM
  buf.writeUInt16LE(2, 22); // Stereo
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 4, 28);
  buf.writeUInt16LE(4, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36);
  buf.writeUInt32LE(dataSize, 40);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const l = Math.max(-1, Math.min(1, left[i] || 0));
    const r = Math.max(-1, Math.min(1, right[i] || 0));
    buf.writeInt16LE(Math.round(l * 32767), offset);
    buf.writeInt16LE(Math.round(r * 32767), offset + 2);
    offset += 4;
  }
  fs.writeFileSync(wavPath, buf);
}

async function startStaticBuildServer(distDir: string, publicAssetsDir: string) {
  const server = http.createServer((req, res) => {
    const pathname = decodeURIComponent((req.url || "/").split("?")[0]);
    const tryServe = (baseDir: string, rel: string): boolean => {
      const clean = rel.replace(/^\/+/, "") || "index.html";
      const abs = path.resolve(baseDir, clean);
      if (abs !== baseDir && !abs.startsWith(`${baseDir}${path.sep}`)) return false;
      if (!fs.existsSync(abs) || !fs.statSync(abs).isFile()) return false;
      res.writeHead(200, { "Content-Type": MIME[path.extname(abs).toLowerCase()] || "application/octet-stream" });
      fs.createReadStream(abs).pipe(res);
      return true;
    };

    if (pathname.startsWith("/assets/")) {
      const sub = pathname.slice("/assets/".length);
      if (tryServe(path.join(distDir, "assets"), sub)) return;
      if (tryServe(publicAssetsDir, sub)) return;
    }
    if (tryServe(distDir, pathname)) return;
    res.writeHead(404);
    res.end("Not found");
  });

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  const port = typeof addr === "object" && addr ? addr.port : 0;
  return {
    url: `http://127.0.0.1:${port}/?deterministic=1`,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  const preferDemo = args.includes("--demo");
  const outIdx = args.indexOf("--out");

  const liveWs = path.join(PROJECT_DIR, "runtime", "workspace");
  const demoDist = path.join(PROJECT_DIR, "demo-replay", "bundle");
  const publicAssetsDir = path.join(PROJECT_DIR, "public", "assets");

  let distDir = "";
  if (!preferDemo && fs.existsSync(path.join(liveWs, "index.html"))) {
    const built = buildWorkspace(liveWs, path.join(PROJECT_DIR, "node_modules", ".bin"));
    if (!built.ok) throw new Error(`Live workspace build failed:\n${built.log}`);
    distDir = built.distDir;
  } else if (fs.existsSync(path.join(demoDist, "index.html"))) {
    distDir = demoDist;
  } else {
    throw new Error("No built tour found in runtime/workspace or demo-replay/dist. Run synthesis first.");
  }

  const recordingsDir = path.join(PROJECT_DIR, "recordings");
  fs.mkdirSync(recordingsDir, { recursive: true });

  const outMp4 =
    outIdx >= 0 && args[outIdx + 1]
      ? path.resolve(args[outIdx + 1])
      : path.join(recordingsDir, "new-year-3d-tour-ling33-1080p60.mp4");
  const outGrid = outMp4.replace(/\.mp4$/i, "-verify-4x3.jpg");

  console.log(`[record] Serving build from ${distDir}`);
  const srv = await startStaticBuildServer(distDir, publicAssetsDir);
  const browser = await launchWebglChromium();
  const tmpWav = path.join(os.tmpdir(), `tour-audio-${Date.now()}.wav`);

  try {
    const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
    const runtimeErrors: string[] = [];
    page.on("console", (m) => {
      if (m.type() === "error") runtimeErrors.push(m.text());
    });
    page.on("pageerror", (e) => runtimeErrors.push(e.message));

    await page.goto(srv.url, { waitUntil: "networkidle", timeout: 45_000 });
    await page.waitForFunction(() => Boolean((window as any).__TOUR_HOST__), null, { timeout: 30_000 });
    await page.evaluate(() => (window as any).__TOUR_HOST__.setHudVisible(false));

    // 1. Export deterministic 48kHz stereo WAV
    console.log(`[record] Synthesizing ${DURATION_SEC}s 48kHz stereo audio track...`);
    const pcm = await page.evaluate(
      ({ dur, sr }) => {
        const res = (window as any).__TOUR_HOST__.renderAudioPcm(dur, sr);
        const left = Array.from(res.left as Float32Array);
        const right = Array.from(res.right as Float32Array);
        return { left, right, sampleRate: res.sampleRate as number };
      },
      { dur: DURATION_SEC, sr: SAMPLE_RATE }
    );
    if (pcm.left.length === 0) {
      console.warn("[record] Warning: stereo soundtrack stub returned 0 samples; generating quiet ambient silence.");
      const n = Math.round(DURATION_SEC * SAMPLE_RATE);
      writeStereoWav16(tmpWav, new Array(n).fill(0), new Array(n).fill(0), SAMPLE_RATE);
    } else {
      writeStereoWav16(tmpWav, pcm.left, pcm.right, pcm.sampleRate || SAMPLE_RATE);
    }

    // 2. Capture 2,761 frames at 1920x1080 @ 60fps directly into ffmpeg
    console.log(`[record] Capturing ${TOTAL_FRAMES} frames (1920x1080 @ ${FPS}fps) -> ${outMp4}`);
    const ffArgs = [
      "-y",
      "-f",
      "image2pipe",
      "-vcodec",
      "mjpeg",
      "-framerate",
      String(FPS),
      "-i",
      "-",
      "-i",
      tmpWav,
      "-c:v",
      "libx264",
      "-preset",
      "fast",
      "-crf",
      "18",
      "-pix_fmt",
      "yuv420p",
      "-g",
      "60",
      "-c:a",
      "aac",
      "-b:a",
      "192k",
      "-ar",
      String(SAMPLE_RATE),
      "-ac",
      "2",
      "-shortest",
      "-movflags",
      "+faststart",
      outMp4,
    ];
    const ff = spawn("ffmpeg", ffArgs, { stdio: ["pipe", "ignore", "pipe"] });
    let ffErr = "";
    ff.stderr.on("data", (d) => {
      ffErr += d.toString("utf8");
    });

    for (let i = 0; i < TOTAL_FRAMES; i++) {
      const t = Math.min(DURATION_SEC, i / FPS);
      await page.evaluate((sec) => (window as any).__TOUR_HOST__.stepTo(sec), t);
      const jpg = await page.screenshot({ type: "jpeg", quality: 92 });
      const canContinue = ff.stdin.write(jpg);
      if (!canContinue) {
        await new Promise<void>((resolve) => ff.stdin.once("drain", resolve));
      }
      if (i % 300 === 0 || i === TOTAL_FRAMES - 1) {
        console.log(`  frame ${i}/${TOTAL_FRAMES - 1} (t=${t.toFixed(2)}s)`);
      }
    }
    ff.stdin.end();

    const exitCode = await new Promise<number>((resolve) => ff.on("close", (code) => resolve(code ?? 1)));
    if (exitCode !== 0) {
      throw new Error(`ffmpeg exited with code ${exitCode}:\n${ffErr.slice(-1500)}`);
    }
    if (runtimeErrors.length > 0) {
      console.warn(`[record] Runtime warnings/errors observed (${runtimeErrors.length}):\n${runtimeErrors.slice(0, 5).join("\n")}`);
    }

    // 3. Decode a 4x3 (12-frame) verification contact sheet directly from the finished MP4
    const tileVf = `fps=12/${DURATION_SEC},scale=480:270,tile=4x3`;
    spawnSync("ffmpeg", ["-y", "-i", outMp4, "-vf", tileVf, "-frames:v", "1", "-q:v", "2", outGrid], {
      encoding: "utf8",
    });

    // 4. Verify audio loudness and stream metadata via ffprobe + volumedetect
    const probe = spawnSync(
      "ffprobe",
      ["-v", "error", "-show_entries", "format=duration,size:stream=codec_name,width,height,r_frame_rate,channels,sample_rate", "-of", "json", outMp4],
      { encoding: "utf8" }
    );
    const vol = spawnSync("ffmpeg", ["-i", outMp4, "-af", "volumedetect", "-f", "null", "-"], {
      encoding: "utf8",
    });
    const meanVol = /mean_volume:\s*([-\d.]+\s*dB)/.exec(vol.stderr || "")?.[1] || "n/a";
    const maxVol = /max_volume:\s*([-\d.]+\s*dB)/.exec(vol.stderr || "")?.[1] || "n/a";

    console.log(`[record] Saved MP4: ${outMp4}`);
    console.log(`[record] Saved 4x3 decoded grid: ${outGrid}`);
    console.log(`[record] Audio loudness: mean=${meanVol}, max=${maxVol}`);
    console.log(`[record] Stream summary: ${(probe.stdout || "").trim()}`);
  } finally {
    fs.rmSync(tmpWav, { force: true });
    await browser.close();
    await srv.close();
  }
}

main().catch((err) => {
  console.error("[record] FAILED:", err);
  process.exit(1);
});
