import http from "node:http";
import { Readable } from "node:stream";
import type { StageAgentId } from "../types.ts";

export interface UpstreamModelConfig {
  apiUrl: string;
  apiKey: string;
  model: string;
  maxTokens: number;
  supportsVision: boolean;
}

let mutexTail: Promise<void> = Promise.resolve();

function acquireSingleLane<T>(task: () => Promise<T>): Promise<T> {
  const next = mutexTail.then(task, task);
  mutexTail = next.then(
    () => undefined,
    () => undefined
  );
  return next;
}

export function normalizeChatCompletionsUrl(rawApiUrl: string): string {
  const trimmed = rawApiUrl.trim().replace(/\/+$/, "");
  if (!trimmed) throw new Error("API Base URL is empty. Configure API URL and API Key first.");
  if (trimmed.endsWith("/chat/completions")) return trimmed;
  if (trimmed.endsWith("/v1")) return `${trimmed}/chat/completions`;
  return `${trimmed}/v1/chat/completions`;
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new Error("Client disconnected"));
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        reject(new Error("Client disconnected"));
      },
      { once: true }
    );
  });
}

export async function handleOpenAiWireProxy(options: {
  req: http.IncomingMessage;
  res: http.ServerResponse;
  stageId: StageAgentId;
  getUpstream: () => UpstreamModelConfig;
  onPacketCompleted?: (summary: {
    stageId: StageAgentId;
    model: string;
    status: number;
    durationMs: number;
  }) => void;
}): Promise<void> {
  const { req, res, stageId } = options;
  const chunks: Buffer[] = [];
  for await (const c of req) chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
  const rawBody = Buffer.concat(chunks).toString("utf8");

  const abortCtrl = new AbortController();
  res.on("close", () => {
    if (!res.writableEnded) abortCtrl.abort();
  });
  res.on("error", () => {
    abortCtrl.abort();
  });

  await acquireSingleLane(async () => {
    if (abortCtrl.signal.aborted) return;

    const upstream = options.getUpstream();
    if (!upstream.apiUrl.trim() || !upstream.apiKey.trim()) {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          error: {
            message: "Missing API Base URL or API Key. Open Configure API in the top bar (or set .env) first.",
          },
        })
      );
      return;
    }

    const endpoint = normalizeChatCompletionsUrl(upstream.apiUrl);
    let parsed: Record<string, any> = {};
    try {
      parsed = JSON.parse(rawBody);
    } catch {
      res.writeHead(400, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: { message: "Invalid JSON request body" } }));
      return;
    }

    parsed.model = upstream.model || "Ling-3.3-flash";
    if (upstream.maxTokens > 0) {
      parsed.max_tokens = Math.min(Number(parsed.max_tokens || upstream.maxTokens), upstream.maxTokens);
    }
    const outboundBody = JSON.stringify(parsed);

    const startedMs = Date.now();
    const maxAttempts = 24;

    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
      if (abortCtrl.signal.aborted) return;
      try {
        const upRes = await fetch(endpoint, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${upstream.apiKey}`,
            Accept: "*/*",
          },
          body: outboundBody,
          signal: AbortSignal.any([abortCtrl.signal, AbortSignal.timeout(900_000)]),
        });

        if (
          (upRes.status === 406 || upRes.status === 408 || upRes.status === 429 || upRes.status >= 500) &&
          attempt < maxAttempts
        ) {
          const errBody = await upRes.text().catch(() => "");
          const isTpm = errBody.includes("TPM_LIMIT_EXCEEDED") || upRes.status === 406 || upRes.status === 429;
          const backoffMs = isTpm
            ? Math.min(36_000, Math.round(4500 * Math.pow(1.25, attempt - 1) + Math.random() * 1500))
            : Math.min(25_000, Math.round(1200 * Math.pow(1.45, attempt - 1) + Math.random() * 600));
          console.warn(
            `[wire-proxy:${stageId}] HTTP ${upRes.status} on attempt ${attempt}/${maxAttempts}; retrying in ${backoffMs}ms...`
          );
          await sleep(backoffMs, abortCtrl.signal);
          continue;
        }

        const ct = upRes.headers.get("content-type") || "application/json";
        if (abortCtrl.signal.aborted || res.destroyed || res.writableEnded) return;
        res.writeHead(upRes.status, {
          "Content-Type": ct,
          "Cache-Control": "no-cache",
        });

        if (upRes.body) {
          const nodeStream = Readable.fromWeb(upRes.body as any);
          for await (const chunk of nodeStream) {
            if (abortCtrl.signal.aborted || res.destroyed || res.writableEnded) break;
            res.write(chunk);
          }
        }
        if (!res.writableEnded && !res.destroyed) {
          res.end();
        }
        options.onPacketCompleted?.({
          stageId,
          model: parsed.model,
          status: upRes.status,
          durationMs: Date.now() - startedMs,
        });
        return;
      } catch (err) {
        if (abortCtrl.signal.aborted) return;
        const msg = err instanceof Error ? err.message : String(err);

        // Once response headers have been sent to the downstream client, we cannot retry or
        // call writeHead again; destroy the stream cleanly so the client sees a truncated stream
        // instead of crashing the server with ERR_HTTP_HEADERS_SENT or corrupting SSE output.
        if (res.headersSent) {
          console.warn(
            `[wire-proxy:${stageId}] upstream stream interrupted after headers sent (${msg}); closing downstream response.`
          );
          if (!res.destroyed) {
            res.destroy();
          }
          return;
        }

        if (attempt < maxAttempts) {
          const backoffMs = Math.min(25_000, 2000 * attempt);
          console.warn(`[wire-proxy:${stageId}] network error (${msg}); retrying in ${backoffMs}ms...`);
          await sleep(backoffMs, abortCtrl.signal);
          continue;
        }

        if (!res.writableEnded && !res.destroyed) {
          res.writeHead(502, { "Content-Type": "application/json" });
          res.end(
            JSON.stringify({
              error: { message: msg },
            })
          );
        }
        return;
      }
    }
  });
}
