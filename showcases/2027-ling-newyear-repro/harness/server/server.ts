#!/usr/bin/env node
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { WebSocketServer, type WebSocket } from "ws";

import { STAGE_ROLES } from "../agents.ts";
import type { StageAgentId } from "../types.ts";
import { ProgressiveTourOrchestrator } from "./orchestrator.ts";
import { handleOpenAiWireProxy, type UpstreamModelConfig } from "./wireProxy.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_DIR = path.resolve(__dirname, "../..");

const MIME: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".ts": "text/plain; charset=utf-8",
  ".md": "text/plain; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".svg": "image/svg+xml",
  ".glb": "model/gltf-binary",
  ".hdr": "application/octet-stream",
};

function loadDotEnvIfPresent(projectDir: string): void {
  for (const name of [".env.local", ".env"]) {
    const p = path.join(projectDir, name);
    if (!fs.existsSync(p)) continue;
    const lines = fs.readFileSync(p, "utf8").split(/\r?\n/);
    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith("#")) continue;
      const eq = trimmed.indexOf("=");
      if (eq <= 0) continue;
      const k = trimmed.slice(0, eq).trim();
      const v = trimmed.slice(eq + 1).trim().replace(/^['"]|['"]$/g, "");
      if (!process.env[k] && v) process.env[k] = v;
    }
  }
}

function sendJson(res: http.ServerResponse, status: number, body: unknown): void {
  if (res.writableEnded || res.destroyed) return;
  if (res.headersSent) {
    res.destroy();
    return;
  }
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
  });
  res.end(JSON.stringify(body));
}

async function readJsonBody(req: http.IncomingMessage): Promise<Record<string, any>> {
  const chunks: Buffer[] = [];
  for await (const c of req) chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
  const raw = Buffer.concat(chunks).toString("utf8").trim();
  return raw ? JSON.parse(raw) : {};
}

function serveStaticFile(res: http.ServerResponse, rootDir: string, relSubPath: string): boolean {
  const clean = decodeURIComponent(relSubPath.split("?")[0]).replace(/^\/+/, "") || "index.html";
  const root = path.resolve(rootDir);
  let candidate = path.resolve(root, clean);
  if (candidate !== root && !candidate.startsWith(`${root}${path.sep}`)) return false;
  if (fs.existsSync(candidate) && fs.statSync(candidate).isDirectory()) {
    candidate = path.join(candidate, "index.html");
  }
  if (!fs.existsSync(candidate) || !fs.statSync(candidate).isFile()) return false;
  const ext = path.extname(candidate).toLowerCase();
  res.writeHead(200, {
    "Content-Type": MIME[ext] || "application/octet-stream",
    "Cache-Control": "no-cache",
  });
  const stream = fs.createReadStream(candidate);
  stream.on("error", () => {
    if (!res.destroyed) res.destroy();
  });
  stream.pipe(res);
  return true;
}

function listWorkspaceSourceFiles(workspaceDir: string, seedDir: string): Array<{ path: string; lines: number; generated: boolean }> {
  const out: Array<{ path: string; lines: number; generated: boolean }> = [];
  const collect = (baseDir: string, relDir: string, generatedOnly = false) => {
    const abs = path.join(baseDir, relDir);
    if (!fs.existsSync(abs)) return;
    for (const ent of fs.readdirSync(abs, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
      if (ent.name.startsWith(".")) continue;
      const rel = relDir ? `${relDir}/${ent.name}` : ent.name;
      if (ent.isDirectory()) collect(baseDir, rel, generatedOnly);
      else if (ent.isFile() && /\.(ts|md|json|html)$/.test(ent.name)) {
        if (generatedOnly && !rel.startsWith("src/generated/")) continue;
        const p = path.join(baseDir, rel);
        const lines = fs.readFileSync(p, "utf8").split(/\r?\n/).length;
        out.push({ path: rel, lines, generated: rel.startsWith("src/generated/") });
      }
    }
  };
  collect(workspaceDir, "src/generated", true);
  collect(seedDir, "src/contracts");
  collect(seedDir, "src/host");
  if (fs.existsSync(path.join(seedDir, "ASSETS_GUIDE.md"))) {
    out.push({
      path: "ASSETS_GUIDE.md",
      lines: fs.readFileSync(path.join(seedDir, "ASSETS_GUIDE.md"), "utf8").split(/\r?\n/).length,
      generated: false,
    });
  }
  return out;
}

export async function startOpenReproServer(customPort?: number) {
  loadDotEnvIfPresent(PROJECT_DIR);
  const port = customPort ?? Number(process.env.PORT || 5295);

  const initialUpstream: UpstreamModelConfig = {
    apiUrl: process.env.OPENAI_BASE_URL || "",
    apiKey: process.env.OPENAI_API_KEY || "",
    model: process.env.MODEL_NAME || "Ling-3.3-flash",
    maxTokens: Number(process.env.MAX_TOKENS || 49152),
    supportsVision: process.env.SUPPORTS_VISION !== "0",
  };

  const wsClients = new Set<WebSocket>();
  const broadcast = (payload: Record<string, unknown>) => {
    const msg = JSON.stringify(payload);
    for (const c of wsClients) {
      if (c.readyState === 1) c.send(msg);
    }
  };

  const orchestrator = new ProgressiveTourOrchestrator({
    projectDir: PROJECT_DIR,
    port,
    initialUpstream,
    broadcastFn: broadcast,
  });

  if (orchestrator.getSnapshot().mode === "live") {
    await orchestrator.initializeLiveSessions(false);
  }

  const validStageIds = new Set<string>(STAGE_ROLES.map((r) => r.id));
  const uiDistDir = path.join(PROJECT_DIR, "ui-dist");
  const publicAssetsDir = path.join(PROJECT_DIR, "public", "assets");

  const server = http.createServer(async (req, res) => {
    try {
      const urlObj = new URL(req.url || "/", `http://127.0.0.1:${port}`);
      const pathname = urlObj.pathname;

      // 1. Local loopback OpenAI-compatible wire proxy for pi-durable
      const proxyMatch = /^\/wire-proxy\/([^/]+)\/v1\/chat\/completions$/.exec(pathname);
      if (proxyMatch && req.method === "POST") {
        const stageId = decodeURIComponent(proxyMatch[1]) as StageAgentId;
        if (!validStageIds.has(stageId)) {
          sendJson(res, 404, { error: "Unknown stage agent" });
          return;
        }
        await handleOpenAiWireProxy({
          req,
          res,
          stageId,
          getUpstream: () => orchestrator.getUpstreamConfig(),
          onPacketCompleted: ({ stageId: st, model, status, durationMs }) => {
            console.log(`[wire:${st}] model=${model} status=${status} (${(durationMs / 1000).toFixed(1)}s)`);
          },
        });
        return;
      }

      // 2. REST API for Web Studio UI
      if (pathname === "/api/health" && req.method === "GET") {
        sendJson(res, 200, { ok: true, snapshot: orchestrator.getSnapshot() });
        return;
      }

      if (pathname === "/api/state" && req.method === "GET") {
        sendJson(res, 200, orchestrator.getSnapshot());
        return;
      }

      if (pathname === "/api/connection" && req.method === "POST") {
        const body = await readJsonBody(req);
        const updated = orchestrator.updateConnection({
          apiUrl: body.apiUrl,
          apiKey: body.apiKey,
          model: body.model,
          maxTokens: body.maxTokens ? Number(body.maxTokens) : undefined,
          supportsVision: typeof body.supportsVision === "boolean" ? body.supportsVision : undefined,
        });
        sendJson(res, 200, { ok: true, connection: updated, snapshot: orchestrator.getSnapshot() });
        return;
      }

      if (pathname === "/api/mode" && req.method === "POST") {
        const body = await readJsonBody(req);
        if (body.mode === "live" || body.mode === "demo-replay") {
          if (body.mode === "live") await orchestrator.initializeLiveSessions(false);
          orchestrator.setMode(body.mode);
        }
        sendJson(res, 200, { ok: true, snapshot: orchestrator.getSnapshot() });
        return;
      }

      if (pathname === "/api/pipeline/start" && req.method === "POST") {
        const body = await readJsonBody(req);
        const conn = orchestrator.getPublicConnection();
        if (!conn.apiUrl || !conn.apiKeyConfigured) {
          sendJson(res, 400, {
            ok: false,
            error: "Please enter your API Base URL and API Key in Configure API first.",
          });
          return;
        }
        void orchestrator.runFullPipeline({ resetFirst: Boolean(body.resetFirst) }).catch((err) => {
          console.error("[pipeline] error:", err);
        });
        sendJson(res, 200, { ok: true });
        return;
      }

      if (pathname === "/api/pipeline/stop" && req.method === "POST") {
        await orchestrator.stopActiveRuns();
        sendJson(res, 200, { ok: true });
        return;
      }

      if (pathname === "/api/pipeline/reset" && req.method === "POST") {
        await orchestrator.stopActiveRuns();
        await orchestrator.initializeLiveSessions(true);
        sendJson(res, 200, { ok: true, snapshot: orchestrator.getSnapshot() });
        return;
      }

      const stageStepsMatch = /^\/api\/stages\/([^/]+)\/steps$/.exec(pathname);
      if (stageStepsMatch && req.method === "GET") {
        const stageId = decodeURIComponent(stageStepsMatch[1]) as StageAgentId;
        if (!validStageIds.has(stageId)) {
          sendJson(res, 404, { error: "Unknown stage" });
          return;
        }
        sendJson(res, 200, { stageId, steps: orchestrator.getStageSteps(stageId) });
        return;
      }

      const stageRunMatch = /^\/api\/stages\/([^/]+)\/run$/.exec(pathname);
      if (stageRunMatch && req.method === "POST") {
        const stageId = decodeURIComponent(stageRunMatch[1]) as StageAgentId;
        if (!validStageIds.has(stageId)) {
          sendJson(res, 404, { error: "Unknown stage" });
          return;
        }
        const conn = orchestrator.getPublicConnection();
        if (!conn.apiUrl || !conn.apiKeyConfigured) {
          sendJson(res, 400, { ok: false, error: "Configure API Base URL and API Key first." });
          return;
        }
        const body = await readJsonBody(req);
        void orchestrator.runSingleStage(stageId, body.prompt);
        sendJson(res, 200, { ok: true });
        return;
      }

      if (pathname === "/api/workspace-files" && req.method === "GET") {
        const files = listWorkspaceSourceFiles(orchestrator.getActiveWorkspaceDir(), orchestrator.seedDir);
        sendJson(res, 200, { files });
        return;
      }

      if (pathname === "/api/workspace-file" && req.method === "GET") {
        const rel = urlObj.searchParams.get("path") || "";
        const activeWs = orchestrator.getActiveWorkspaceDir();
        if (serveStaticFile(res, activeWs, rel)) return;
        if (serveStaticFile(res, orchestrator.seedDir, rel)) return;
        sendJson(res, 404, { error: "File not found" });
        return;
      }

      // 3. 3D Preview iframe (/live-preview/* serves either active live build or bundled demo-replay build,
      //    falling back to project/public/assets/* for shared CC0 GLBs/HDRIs/textures!)
      if (pathname === "/live-preview") {
        res.writeHead(302, { Location: "/live-preview/" });
        res.end();
        return;
      }
      if (pathname.startsWith("/live-preview/")) {
        const sub = pathname.slice("/live-preview".length) || "/index.html";
        if (sub.startsWith("/assets/")) {
          const assetSub = sub.slice("/assets/".length);
          if (serveStaticFile(res, path.join(orchestrator.getActiveDistDir(), "assets"), assetSub)) return;
          if (serveStaticFile(res, publicAssetsDir, assetSub)) return;
        }
        if (serveStaticFile(res, orchestrator.getActiveDistDir(), sub)) return;
        res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
        res.end(
          `<!doctype html><html><body style="margin:0;display:grid;place-items:center;height:100vh;background:#080d1a;color:#9fb0cf;font-family:sans-serif;font-size:14px">Waiting for first stage build...</body></html>`
        );
        return;
      }
      if (pathname.startsWith("/assets/")) {
        const assetSub = pathname.slice("/assets/".length);
        if (!serveStaticFile(res, path.join(uiDistDir, "assets"), assetSub)) {
          if (serveStaticFile(res, publicAssetsDir, assetSub)) return;
        } else {
          return;
        }
      }

      // 4. Studio Frontend UI (ui-dist/)
      if (serveStaticFile(res, uiDistDir, pathname)) return;

      res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
      res.end("Not found");
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error(`[server] Request error (${req.method} ${req.url}): ${msg}`);
      if (res.writableEnded || res.destroyed) return;
      if (res.headersSent) {
        res.destroy();
        return;
      }
      sendJson(res, 500, { error: msg });
    }
  });

  // Disable Node's default 5-minute HTTP timeouts so long streaming turns never abort mid-flight
  server.requestTimeout = 0;
  server.headersTimeout = 0;
  server.keepAliveTimeout = 0;

  const wss = new WebSocketServer({ server, path: "/ws" });
  wss.on("connection", (ws) => {
    wsClients.add(ws);
    ws.send(JSON.stringify({ type: "snapshot", snapshot: orchestrator.getSnapshot() }));
    ws.on("close", () => wsClients.delete(ws));
  });

  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
  const actualAddr = server.address();
  const actualPort = typeof actualAddr === "object" && actualAddr ? actualAddr.port : port;
  console.log(`[new-year-3d-tour] Running at http://127.0.0.1:${actualPort}`);

  return {
    port: actualPort,
    baseUrl: `http://127.0.0.1:${actualPort}`,
    orchestrator,
    close: async () => {
      await orchestrator.stopActiveRuns();
      for (const c of wsClients) c.close();
      wss.close();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  startOpenReproServer().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
