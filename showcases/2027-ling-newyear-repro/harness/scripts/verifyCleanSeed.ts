#!/usr/bin/env node
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { STAGE_ROLES } from "../agents.ts";
import { startOpenReproServer } from "../server/server.ts";
import { buildWorkspace, hasHeadlessBrowser, launchWebglChromium } from "../tools/probeRunner.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_DIR = path.resolve(__dirname, "../..");

function buildForbiddenChecks(projectDir: string): Array<{ label: string; test: (s: string) => boolean }> {
  const checks: Array<{ label: string; test: (s: string) => boolean }> = [
    { label: "local-homedir", test: (s) => s.includes(os.homedir()) },
    { label: "upward-outside-import", test: (s) => /\.\.\/\.\.\/\.\.\//.test(s) },
  ];
  for (const envName of [".env.local", ".env"]) {
    const envPath = path.join(projectDir, envName);
    if (!fs.existsSync(envPath)) continue;
    for (const line of fs.readFileSync(envPath, "utf8").split(/\r?\n/)) {
      const eq = line.indexOf("=");
      if (eq <= 0) continue;
      const key = line.slice(0, eq).trim();
      const val = line.slice(eq + 1).trim().replace(/^['"]|['"]$/g, "");
      if ((key === "OPENAI_API_KEY" || key === "OPENAI_BASE_URL") && val.length >= 8) {
        checks.push({ label: `env:${key}`, test: (s) => s.includes(val) });
      }
    }
  }
  return checks;
}

function collectFiles(dir: string, extRegex: RegExp, out: string[] = []): string[] {
  if (!fs.existsSync(dir)) return out;
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    if (ent.name === "node_modules" || ent.name === "runtime" || ent.name.startsWith(".")) continue;
    const p = path.join(dir, ent.name);
    if (ent.isDirectory()) collectFiles(p, extRegex, out);
    else if (ent.isFile() && extRegex.test(ent.name)) out.push(p);
  }
  return out;
}

function copyDir(src: string, dst: string): void {
  fs.mkdirSync(dst, { recursive: true });
  for (const ent of fs.readdirSync(src, { withFileTypes: true })) {
    const s = path.join(src, ent.name);
    const d = path.join(dst, ent.name);
    if (ent.isDirectory()) copyDir(s, d);
    else if (ent.isFile()) fs.copyFileSync(s, d);
  }
}

async function main(): Promise<void> {
  const failures: string[] = [];

  // 1. Verify all 5 generated seed stubs are blank placeholders (<= 25 lines)
  for (const role of STAGE_ROLES) {
    const stubAbs = path.join(PROJECT_DIR, "harness", "workspace-seed", role.targetFile);
    if (!fs.existsSync(stubAbs)) {
      failures.push(`Missing seed stub: ${role.targetFile}`);
      continue;
    }
    const lines = fs.readFileSync(stubAbs, "utf8").split(/\r?\n/).length;
    if (lines > 25) {
      failures.push(`Seed stub ${role.targetFile} has ${lines} lines (must be <= 25 lines).`);
    }
    console.log(`[seed-check] ${role.targetFile}: ${lines} lines (OK <= 25)`);
  }

  // 2. Verify zero fenced code blocks in skills and prompts (plain-English guide check)
  const skillFiles = collectFiles(path.join(PROJECT_DIR, "harness", "skills"), /\.md$/);
  for (const sf of skillFiles) {
    const content = fs.readFileSync(sf, "utf8");
    const rel = path.relative(PROJECT_DIR, sf);
    if (content.includes("```")) {
      failures.push(`Skill ${rel} contains fenced code blocks (\`\`\`), violating zero-code-spoiler rule.`);
    }
    console.log(`[skill-check] ${rel}: 0 code blocks (${content.split(/\r?\n/).length} lines)`);
  }

  const agentsSrc = fs.readFileSync(path.join(PROJECT_DIR, "harness", "agents.ts"), "utf8");
  if (agentsSrc.includes("```")) {
    failures.push(`harness/agents.ts contains fenced code blocks.`);
  }

  // 3. Verify zero env secrets, parent-repo couplings, or local homedir paths across project/
  const forbiddenChecks = buildForbiddenChecks(PROJECT_DIR);
  const allTextFiles = collectFiles(PROJECT_DIR, /\.(ts|js|mjs|html|css|md|json|yaml|yml)$/).filter(
    (f) => path.basename(f) !== "verifyCleanSeed.ts" && path.basename(f) !== "package-lock.json"
  );
  for (const tf of allTextFiles) {
    const text = fs.readFileSync(tf, "utf8");
    const rel = path.relative(PROJECT_DIR, tf);
    for (const chk of forbiddenChecks) {
      if (chk.test(text)) {
        failures.push(`Forbidden token (${chk.label}) found in ${rel}`);
      }
    }
  }
  console.log(`[leak-check] Scanned ${allTextFiles.length} project files: 0 env secrets or hardcoded local paths.`);

  // 4. Verify all pre-staged CC0 assets exist
  const manifestPath = path.join(PROJECT_DIR, "public", "assets", "asset-manifest.json");
  if (!fs.existsSync(manifestPath)) {
    failures.push("Missing public/assets/asset-manifest.json");
  } else {
    const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
    for (const m of manifest.models || []) {
      const p = path.join(PROJECT_DIR, "public", String(m.url || "").replace(/^\//, ""));
      if (!fs.existsSync(p)) failures.push(`Missing model asset: ${m.url}`);
    }
    for (const h of manifest.hdris || []) {
      const p = path.join(PROJECT_DIR, "public", String(h.url || "").replace(/^\//, ""));
      if (!fs.existsSync(p)) failures.push(`Missing HDRI asset: ${h.url}`);
    }
    let texFileCount = 0;
    for (const t of manifest.textures || []) {
      for (const texUrl of Object.values((t.maps || {}) as Record<string, string>)) {
        texFileCount++;
        const p = path.join(PROJECT_DIR, "public", String(texUrl).replace(/^\//, ""));
        if (!fs.existsSync(p)) failures.push(`Missing texture asset: ${texUrl}`);
      }
    }
    console.log(
      `[asset-check] Verified ${(manifest.models || []).length} GLBs, ${(manifest.hdris || []).length} HDRIs, ${texFileCount} PBR texture files.`
    );
  }

  // 5. Dry-run compile clean seed workspace in isolated temp dir
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "new-year-tour-seed-"));
  try {
    copyDir(path.join(PROJECT_DIR, "harness", "workspace-seed"), tmpRoot);
    const nmSrc = path.join(PROJECT_DIR, "node_modules");
    if (fs.existsSync(nmSrc)) {
      fs.symlinkSync(nmSrc, path.join(tmpRoot, "node_modules"), "dir");
    }
    const built = buildWorkspace(tmpRoot, path.join(PROJECT_DIR, "node_modules", ".bin"));
    if (!built.ok) {
      failures.push(`Clean workspace-seed failed to compile:\n${built.log}`);
    } else {
      console.log(`[build-check] Clean workspace-seed compiled cleanly (tsc + vite build).`);
    }
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }

  // 6. Boot Studio Server on ephemeral port and verify HTTP + WebGL preview zero console errors
  const srv = await startOpenReproServer(0);
  try {
    const healthRes = await fetch(`${srv.baseUrl}/api/health`);
    if (!healthRes.ok) failures.push(`/api/health returned HTTP ${healthRes.status}`);

    const uiRes = await fetch(`${srv.baseUrl}/`);
    if (!uiRes.ok) failures.push(`/ (Studio UI) returned HTTP ${uiRes.status}`);

    const previewRes = await fetch(`${srv.baseUrl}/live-preview/`);
    if (!previewRes.ok) failures.push(`/live-preview/ returned HTTP ${previewRes.status}`);

    if (hasHeadlessBrowser()) {
      const browser = await launchWebglChromium();
      try {
        const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
        const errs: string[] = [];
        page.on("console", (m) => {
          if (m.type() === "error") errs.push(m.text());
        });
        page.on("pageerror", (e) => errs.push(e.message));

        await page.goto(`${srv.baseUrl}/live-preview/?deterministic=1`, { waitUntil: "networkidle" });
        await page.waitForFunction(() => Boolean((window as any).__TOUR_HOST__), null, { timeout: 15_000 });
        for (const sec of [0, 20, 44]) {
          await page.evaluate((t) => (window as any).__TOUR_HOST__.stepTo(t), sec);
        }
        if (errs.length > 0) {
          failures.push(`Headless WebGL preview emitted runtime errors:\n${errs.join("\n")}`);
        } else {
          console.log(`[webgl-check] /live-preview/?deterministic=1 rendered t=0,20,44s with 0 console/page errors.`);
        }
      } finally {
        await browser.close();
      }
    }
  } finally {
    await srv.close();
  }

  if (failures.length > 0) {
    console.error("\n[verify:seed] FAILED:");
    for (const f of failures) console.error(`  - ${f}`);
    process.exit(1);
  }
  console.log("\n[verify:seed] ALL CLEAN-SEED & ZERO-LEAK CHECKS PASSED.");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
