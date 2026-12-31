import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { chromium, type Browser } from "playwright-core";
import type { StageAgentId } from "../types.ts";

export interface BuildCheckResult {
  ok: boolean;
  log: string;
  distDir: string;
}

export interface CapturedProbeShot {
  label: string;
  relPath: string;
  base64Jpg: string;
}

export interface StageProbeReport {
  buildOk: boolean;
  buildLog: string;
  browserRan: boolean;
  consoleErrors: string[];
  pageErrors: string[];
  telemetry: Record<string, unknown>;
  motionAudit?: Record<string, unknown>;
  audioProbe?: Record<string, unknown>;
  shots: CapturedProbeShot[];
}

export function sha256File(absPath: string): string {
  if (!fs.existsSync(absPath)) return "";
  return crypto.createHash("sha256").update(fs.readFileSync(absPath)).digest("hex");
}

export function discoverCrossPlatformChromium(): string[] {
  const candidates: string[] = [];
  if (process.env.CHROME_PATH && fs.existsSync(process.env.CHROME_PATH)) {
    candidates.push(process.env.CHROME_PATH);
  }

  const home = os.homedir();
  const playwrightCaches = [
    process.env.PLAYWRIGHT_BROWSERS_PATH || "",
    path.join(home, "Library/Caches/ms-playwright"),
    path.join(home, ".cache/ms-playwright"),
    process.env.LOCALAPPDATA ? path.join(process.env.LOCALAPPDATA, "ms-playwright") : "",
  ].filter(Boolean);

  const subBins = [
    "chrome-headless-shell-mac-arm64/chrome-headless-shell",
    "chrome-headless-shell-mac-x64/chrome-headless-shell",
    "chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
    "chrome-mac-x64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
    "chrome-headless-shell-linux64/chrome-headless-shell",
    "chrome-linux/chrome",
    "chrome-linux64/chrome",
    "chrome-win/chrome.exe",
    "chrome-win64/chrome.exe",
  ];

  for (const dir of playwrightCaches) {
    if (!fs.existsSync(dir)) continue;
    for (const entry of fs.readdirSync(dir).sort().reverse()) {
      if (!entry.startsWith("chromium")) continue;
      for (const sub of subBins) {
        const p = path.join(dir, entry, sub);
        if (fs.existsSync(p)) candidates.push(p);
      }
    }
  }

  const systemPaths = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/snap/bin/chromium",
    "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  ];
  for (const sp of systemPaths) {
    if (fs.existsSync(sp)) candidates.push(sp);
  }
  return candidates;
}

export function hasHeadlessBrowser(): boolean {
  return discoverCrossPlatformChromium().length > 0;
}

export async function launchWebglChromium(): Promise<Browser> {
  const bins = discoverCrossPlatformChromium();
  const launchArgs = [
    "--enable-webgl",
    "--ignore-gpu-blocklist",
    "--use-gl=angle",
    "--no-sandbox",
    "--disable-dev-shm-usage",
  ];
  if (process.platform === "darwin") {
    launchArgs.push("--use-angle=metal");
  }
  for (const executablePath of bins) {
    try {
      return await chromium.launch({ headless: true, executablePath, args: launchArgs });
    } catch {
      // try next candidate
    }
  }
  return await chromium.launch({ headless: true, args: launchArgs });
}

export function buildWorkspace(workspaceDir: string, nodeModulesBin: string): BuildCheckResult {
  const env = {
    ...process.env,
    PATH: `${nodeModulesBin}${path.delimiter}${process.env.PATH || ""}`,
  };
  const tsc = spawnSync(path.join(nodeModulesBin, "tsc"), ["--noEmit"], {
    cwd: workspaceDir,
    env,
    encoding: "utf8",
    timeout: 60_000,
  });
  if (tsc.status !== 0) {
    return {
      ok: false,
      log: `[tsc --noEmit failed]\n${tsc.stdout || ""}\n${tsc.stderr || ""}`.trim(),
      distDir: path.join(workspaceDir, "dist"),
    };
  }
  const vite = spawnSync(path.join(nodeModulesBin, "vite"), ["build"], {
    cwd: workspaceDir,
    env,
    encoding: "utf8",
    timeout: 90_000,
  });
  if (vite.status !== 0) {
    return {
      ok: false,
      log: `[vite build failed]\n${vite.stdout || ""}\n${vite.stderr || ""}`.trim(),
      distDir: path.join(workspaceDir, "dist"),
    };
  }
  return {
    ok: true,
    log: `${vite.stdout || ""}`.trim(),
    distDir: path.join(workspaceDir, "dist"),
  };
}

interface StageCameraProbeSpec {
  label: string;
  timeSec: number;
  override?: { cam: [number, number, number]; look: [number, number, number]; fov?: number; near?: number };
}

function getViewsForStage(stageId: StageAgentId): StageCameraProbeSpec[] {
  // Study desk view computed from SITE_PLAN.atticStudyOrigin (-116, 17.5, 96, yaw=-0.92)
  const cos = Math.cos(-0.92);
  const sin = Math.sin(-0.92);
  const studyToWorld = (lx: number, ly: number, lz: number): [number, number, number] => [
    Number((-116 + lx * cos + lz * sin).toFixed(2)),
    Number((17.5 + ly).toFixed(2)),
    Number((96 - lx * sin + lz * cos).toFixed(2)),
  ];

  if (stageId === "world-environment-artist") {
    return [
      { label: "01-moonlit-lake-reflection", timeSec: 29.6, override: { cam: [72, 14, 42], look: [-60, 10, -96], fov: 52 } },
      { label: "02-brand-emblem-firework", timeSec: 34.8, override: { cam: [-24, 22, -56], look: [32, 38, -104], fov: 52 } },
      { label: "03-valley-2027-finale", timeSec: 43.8, override: { cam: [0, 56, 218], look: [0, 28, -18], fov: 54 } },
    ];
  }
  if (stageId === "winter-village-architect") {
    return [
      { label: "01-study-desk-closeup", timeSec: 2.0, override: { cam: studyToWorld(0, 1.15, 0.85), look: studyToWorld(0, 0.92, -0.5), fov: 46, near: 0.04 } },
      { label: "02-casement-window-view", timeSec: 5.8, override: { cam: studyToWorld(0.08, 1.65, -1.1), look: [-82, 22, 74], fov: 50, near: 0.06 } },
      { label: "03-cobblestone-street-and-bell", timeSec: 14.3, override: { cam: [-61, 13.4, 106], look: [-42, 11.2, 113], fov: 52 } },
    ];
  }
  if (stageId === "oriental-watertown-architect") {
    return [
      { label: "01-waterside-terrace-and-canal", timeSec: 19.2, override: { cam: [-14, 8.2, 122], look: [36, 5.5, 98], fov: 52 } },
      { label: "02-leifeng-pagoda-and-stairs", timeSec: 24.5, override: { cam: [64, 6.2, 92], look: [64, 18.5, 66], fov: 54 } },
      { label: "03-viaduct-train-and-portals", timeSec: 34.8, override: { cam: [0, 48, 196], look: [0, 20, -18], fov: 56 } },
    ];
  }
  if (stageId === "procedural-audio-composer") {
    return [
      { label: "01-tour-02p0s-study", timeSec: 2.0 },
      { label: "02-tour-24p5s-pagoda", timeSec: 24.5 },
      { label: "03-tour-43p8s-finale-2027", timeSec: 43.8 },
    ];
  }
  // Stage 4 (cinematic-camera-director): 10-frame storyboard along the choreographed 46s tour
  return [
    { label: "01-tour-02p0s-study-desk", timeSec: 2.0 },
    { label: "02-tour-05p8s-window-exit", timeSec: 5.8 },
    { label: "03-tour-09p8s-clock-plaza", timeSec: 9.8 },
    { label: "04-tour-14p3s-street-bell", timeSec: 14.3 },
    { label: "05-tour-19p2s-canal-terrace", timeSec: 19.2 },
    { label: "06-tour-24p5s-leifeng-pagoda", timeSec: 24.5 },
    { label: "07-tour-29p6s-moon-lake", timeSec: 29.6 },
    { label: "08-tour-35p2s-train-firework", timeSec: 35.2 },
    { label: "09-tour-39p6s-ascending-valley", timeSec: 39.6 },
    { label: "10-tour-43p8s-finale-2027", timeSec: 43.8 },
  ];
}

export async function runStageProbe(options: {
  stageId: StageAgentId;
  workspaceDir: string;
  nodeModulesBin: string;
  previewUrl: string;
  onPreviewRebuilt: () => void;
}): Promise<StageProbeReport> {
  const built = buildWorkspace(options.workspaceDir, options.nodeModulesBin);
  if (!built.ok) {
    return {
      buildOk: false,
      buildLog: built.log,
      browserRan: false,
      consoleErrors: [],
      pageErrors: [],
      telemetry: {},
      shots: [],
    };
  }

  options.onPreviewRebuilt();

  if (!hasHeadlessBrowser()) {
    return {
      buildOk: true,
      buildLog: built.log,
      browserRan: false,
      consoleErrors: [],
      pageErrors: [],
      telemetry: { note: "TypeScript and Vite build succeeded (no local Chromium detected for headless screenshot capture)." },
      shots: [],
    };
  }

  const probeOutDir = path.join(options.workspaceDir, "probes", options.stageId);
  fs.mkdirSync(probeOutDir, { recursive: true });

  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];
  let browser: Browser | null = null;

  try {
    browser = await launchWebglChromium();
    const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });
    page.on("pageerror", (err) => pageErrors.push(err.message));

    await page.goto(`${options.previewUrl}?deterministic=1&t=${Date.now()}`, {
      waitUntil: "networkidle",
      timeout: 30_000,
    });
    await page.waitForFunction(() => Boolean((window as any).__TOUR_HOST__), null, { timeout: 20_000 });

    const views = getViewsForStage(options.stageId);
    const shots: CapturedProbeShot[] = [];
    let lastTelemetry: Record<string, unknown> = {};

    for (const v of views) {
      lastTelemetry = await page.evaluate(
        ({ sec, ov }) => (window as any).__TOUR_HOST__.stepTo(sec, ov),
        { sec: v.timeSec, ov: v.override }
      );
      const relPath = `probes/${options.stageId}/${v.label}.jpg`;
      const absPath = path.join(options.workspaceDir, relPath);
      const buf = await page.screenshot({ path: absPath, type: "jpeg", quality: 82 });
      shots.push({
        label: `${v.label} (t=${v.timeSec.toFixed(1)}s)`,
        relPath,
        base64Jpg: buf.toString("base64"),
      });
    }

    const motionAudit =
      options.stageId === "cinematic-camera-director" || options.stageId === "procedural-audio-composer"
        ? await page.evaluate(() => (window as any).__TOUR_HOST__.auditMotionAndClearance())
        : undefined;

    const audioProbe =
      options.stageId === "procedural-audio-composer"
        ? await page.evaluate(() => (window as any).__TOUR_HOST__.probeAudio())
        : undefined;

    return {
      buildOk: true,
      buildLog: built.log,
      browserRan: true,
      consoleErrors,
      pageErrors,
      telemetry: lastTelemetry,
      motionAudit,
      audioProbe,
      shots,
    };
  } catch (err) {
    return {
      buildOk: true,
      buildLog: built.log,
      browserRan: false,
      consoleErrors,
      pageErrors: [...pageErrors, err instanceof Error ? err.message : String(err)],
      telemetry: {},
      shots: [],
    };
  } finally {
    if (browser) await browser.close().catch(() => {});
  }
}
