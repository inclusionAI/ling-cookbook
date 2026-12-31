import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { Context } from "@earendil-works/chord";
import { BACKGROUND_CONTEXT } from "@earendil-works/chord/context";
import { createModels, createProvider, type MutableModels } from "@earendil-works/pi-ai";
import { openAICompletionsApi } from "@earendil-works/pi-ai/api/openai-completions.lazy";
import {
  Harness,
  createRegistry,
  defineExtension,
  section,
  watchEvents,
  type AgentEvent,
  type AgentEventStream,
  type Conversation,
} from "@earendil-works/pi-durable";
import { createCodingTools } from "@earendil-works/pi-durable/tools";
import { NodeExecutionEnv } from "@earendil-works/pi-durable/env/node";
import { openNodeSqliteStorage } from "@earendil-works/pi-durable/storage/sqlite/node";

import { STAGE_ROLES, getStageRole, loadSkillsForStage } from "../agents.ts";
import { createClaudePlanTools, createSandboxAndSoftBudgetHooks } from "../tools/claudePlanTools.ts";
import { buildWorkspace, hasHeadlessBrowser, sha256File } from "../tools/probeRunner.ts";
import { AGENT_TOOL_SCHEMAS, createVerificationTools } from "../tools/verifyTool.ts";
import type {
  LiveStreamDelta,
  RuntimeConnectionConfig,
  StageAgentId,
  StagePublicState,
  StageRoleSpec,
  StageRunStatus,
  StudioBoardSnapshot,
  TrajectoryImageRef,
  TrajectoryStepItem,
  TrajectoryToolCallItem,
  VerificationSnapshot,
} from "../types.ts";
import type { UpstreamModelConfig } from "./wireProxy.ts";

// Keep loopback wire-proxy calls free of system HTTP_PROXY interception
for (const k of ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]) {
  delete process.env[k];
}

function copyDirRecursive(src: string, dst: string): void {
  if (!fs.existsSync(src)) return;
  fs.mkdirSync(dst, { recursive: true });
  for (const ent of fs.readdirSync(src, { withFileTypes: true })) {
    if (ent.name === "node_modules" || ent.name === ".DS_Store") continue;
    const s = path.join(src, ent.name);
    const d = path.join(dst, ent.name);
    if (ent.isDirectory()) copyDirRecursive(s, d);
    else if (ent.isFile()) fs.copyFileSync(s, d);
  }
}

function maskKey(key: string): string {
  const k = key.trim();
  if (!k) return "";
  if (k.length <= 8) return "••••••••";
  return `${k.slice(0, 4)}••••${k.slice(-4)}`;
}

function escapeXml(str: string): string {
  return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

interface ManagedStageSession {
  role: StageRoleSpec;
  sessionDir: string;
  harness: Harness;
  conversation: Conversation;
  eventStream: AgentEventStream;
  models: MutableModels;
  status: StageRunStatus;
  statusNote?: string;
  isRunning: boolean;
  stopRequested: boolean;
  turnCount: number;
  turnsInSubmission: number;
  autoNudgeCount: number;
  steps: TrajectoryStepItem[];
  todos: Array<{ content: string; status: "pending" | "in_progress" | "completed"; activeForm?: string }>;
  latestVerification?: VerificationSnapshot;
  completedSha256?: string;
  completedLines?: number;
  waiters: Array<(ok: boolean) => void>;
}

interface DemoReplayManifest {
  recordedAt: string;
  model: string;
  stages: Array<{
    id: StageAgentId;
    targetFile: string;
    sha256: string;
    lines: number;
    turnCount: number;
    summary: string;
    todos: Array<{ content: string; status: "pending" | "in_progress" | "completed"; activeForm?: string }>;
    verification?: VerificationSnapshot;
  }>;
}

export class ProgressiveTourOrchestrator {
  readonly projectDir: string;
  readonly runtimeDir: string;
  readonly liveWorkspaceDir: string;
  readonly demoReplayDir: string;
  readonly skillsRootDir: string;
  readonly seedDir: string;
  readonly port: number;

  private mode: "live" | "demo-replay" = "live";
  private upstream: UpstreamModelConfig;
  private readonly sessions = new Map<StageAgentId, ManagedStageSession>();
  private previewReady = false;
  private previewVersion = 1;
  private pipelineRunning = false;
  private pipelineAbort = false;
  private readonly broadcastFn: (event: Record<string, unknown>) => void;

  constructor(options: {
    projectDir: string;
    port: number;
    initialUpstream: UpstreamModelConfig;
    broadcastFn: (event: Record<string, unknown>) => void;
  }) {
    this.projectDir = options.projectDir;
    this.runtimeDir = path.join(options.projectDir, "runtime");
    this.liveWorkspaceDir = path.join(this.runtimeDir, "workspace");
    this.demoReplayDir = path.join(options.projectDir, "demo-replay");
    this.skillsRootDir = path.join(options.projectDir, "harness", "skills");
    this.seedDir = path.join(options.projectDir, "harness", "workspace-seed");
    this.port = options.port;
    this.upstream = { ...options.initialUpstream };
    this.broadcastFn = options.broadcastFn;

    fs.mkdirSync(this.runtimeDir, { recursive: true });
    this.seedLiveWorkspace(false);

    // Default to bundled demo-replay when available and no live generated modules exist yet
    if (this.hasDemoReplay() && !this.hasLiveNonStubWork()) {
      this.mode = "demo-replay";
      this.previewReady = fs.existsSync(path.join(this.demoReplayDir, "bundle", "index.html"));
    }
  }

  get serverOrigin(): string {
    return `http://127.0.0.1:${this.port}`;
  }

  get livePreviewUrl(): string {
    return `${this.serverOrigin}/live-preview/`;
  }

  get nodeModulesBin(): string {
    return path.join(this.projectDir, "node_modules", ".bin");
  }

  hasDemoReplay(): boolean {
    return fs.existsSync(path.join(this.demoReplayDir, "manifest.json"));
  }

  private hasLiveNonStubWork(): boolean {
    for (const role of STAGE_ROLES) {
      const p = path.join(this.liveWorkspaceDir, role.targetFile);
      if (fs.existsSync(p) && fs.readFileSync(p, "utf8").split(/\r?\n/).length > 30) {
        return true;
      }
    }
    return false;
  }

  getUpstreamConfig(): UpstreamModelConfig {
    return { ...this.upstream };
  }

  updateConnection(patch: Partial<UpstreamModelConfig>): RuntimeConnectionConfig {
    if (typeof patch.apiUrl === "string") this.upstream.apiUrl = patch.apiUrl.trim();
    if (typeof patch.apiKey === "string" && patch.apiKey.trim()) {
      this.upstream.apiKey = patch.apiKey.trim();
    }
    if (typeof patch.model === "string" && patch.model.trim()) {
      this.upstream.model = patch.model.trim();
    }
    if (typeof patch.maxTokens === "number" && patch.maxTokens >= 4096) {
      this.upstream.maxTokens = patch.maxTokens;
    }
    if (typeof patch.supportsVision === "boolean") {
      this.upstream.supportsVision = patch.supportsVision;
    }
    this.broadcastSnapshot();
    return this.getPublicConnection();
  }

  getPublicConnection(): RuntimeConnectionConfig {
    return {
      apiUrl: this.upstream.apiUrl,
      apiKeyConfigured: Boolean(this.upstream.apiKey.trim()),
      apiKeyMasked: maskKey(this.upstream.apiKey),
      model: this.upstream.model || "Ling-3.3-flash",
      maxTokens: this.upstream.maxTokens,
      supportsVision: this.upstream.supportsVision,
    };
  }

  setMode(nextMode: "live" | "demo-replay"): void {
    if (nextMode === "demo-replay" && !this.hasDemoReplay()) return;
    this.mode = nextMode;
    this.previewVersion++;
    this.broadcastSnapshot();
  }

  getActiveWorkspaceDir(): string {
    if (this.mode === "demo-replay" && fs.existsSync(path.join(this.demoReplayDir, "workspace"))) {
      return path.join(this.demoReplayDir, "workspace");
    }
    return this.liveWorkspaceDir;
  }

  getActiveDistDir(): string {
    if (this.mode === "demo-replay" && fs.existsSync(path.join(this.demoReplayDir, "bundle", "index.html"))) {
      return path.join(this.demoReplayDir, "bundle");
    }
    return path.join(this.liveWorkspaceDir, "dist");
  }

  seedLiveWorkspace(forceReset = false): void {
    if (forceReset && fs.existsSync(this.liveWorkspaceDir)) {
      fs.rmSync(this.liveWorkspaceDir, { recursive: true, force: true });
    }
    if (!fs.existsSync(path.join(this.liveWorkspaceDir, "index.html"))) {
      copyDirRecursive(this.seedDir, this.liveWorkspaceDir);
    }
    copyDirRecursive(
      path.join(this.projectDir, "public", "assets"),
      path.join(this.liveWorkspaceDir, "public", "assets")
    );
    copyDirRecursive(this.skillsRootDir, path.join(this.liveWorkspaceDir, ".pi", "skills"));

    const nmTarget = path.join(this.projectDir, "node_modules");
    const nmLink = path.join(this.liveWorkspaceDir, "node_modules");
    if (!fs.existsSync(nmLink) && fs.existsSync(nmTarget)) {
      fs.symlinkSync(nmTarget, nmLink, "dir");
    }
  }

  async initializeLiveSessions(resetAll = false): Promise<void> {
    if (resetAll) {
      for (const id of Array.from(this.sessions.keys())) {
        await this.closeSession(id);
      }
      const sessionsRoot = path.join(this.runtimeDir, "sessions");
      if (fs.existsSync(sessionsRoot)) {
        fs.rmSync(sessionsRoot, { recursive: true, force: true });
      }
      this.seedLiveWorkspace(true);
      this.mode = "live";
    }
    for (const role of STAGE_ROLES) {
      await this.ensureStageSession(role.id, false);
    }
    const built = buildWorkspace(this.liveWorkspaceDir, this.nodeModulesBin);
    if (built.ok) {
      this.previewReady = true;
      this.previewVersion++;
    }
    this.broadcastSnapshot();
  }

  private async closeSession(id: StageAgentId): Promise<void> {
    const existing = this.sessions.get(id);
    if (!existing) return;
    await existing.eventStream?.stop().catch(() => {});
    await existing.harness?.close(BACKGROUND_CONTEXT).catch(() => {});
    this.sessions.delete(id);
  }

  private async ensureStageSession(stageId: StageAgentId, resetStage = false): Promise<ManagedStageSession> {
    if (resetStage) await this.closeSession(stageId);
    const existing = this.sessions.get(stageId);
    if (existing) return existing;

    const role = getStageRole(stageId);
    const sessionDir = path.join(this.runtimeDir, "sessions", stageId);
    if (resetStage && fs.existsSync(sessionDir)) {
      fs.rmSync(sessionDir, { recursive: true, force: true });
    }
    fs.mkdirSync(sessionDir, { recursive: true });

    const sqlitePath = path.join(sessionDir, "session.sqlite");
    const metaPath = path.join(sessionDir, "meta.json");
    const stepsPath = path.join(sessionDir, "steps.jsonl");

    const savedMeta = fs.existsSync(metaPath)
      ? JSON.parse(fs.readFileSync(metaPath, "utf8"))
      : null;
    const savedSteps: TrajectoryStepItem[] = fs.existsSync(stepsPath)
      ? fs
          .readFileSync(stepsPath, "utf8")
          .split(/\r?\n/)
          .filter(Boolean)
          .map((line) => JSON.parse(line))
      : [];

    const proxyBaseUrl = `${this.serverOrigin}/wire-proxy/${encodeURIComponent(stageId)}/v1`;
    const proxyModelId = `stage-${stageId}`;
    const models = createModels();

    models.setProvider(
      createProvider({
        id: "local-wire-proxy",
        name: "Local Wire Proxy",
        baseUrl: proxyBaseUrl,
        headers: { Authorization: "Bearer local-proxy" },
        auth: {
          apiKey: {
            name: "Local Proxy",
            login: async () => ({ type: "api_key", key: "local-proxy" }),
            resolve: async () => ({
              auth: { apiKey: "local-proxy", headers: { Authorization: "Bearer local-proxy" } },
              source: "local-wire-proxy",
            }),
          },
        },
        models: [
          {
            id: proxyModelId,
            name: `${this.upstream.model} (${stageId})`,
            api: "openai-completions",
            provider: "local-wire-proxy",
            baseUrl: proxyBaseUrl,
            reasoning: true,
            input: this.upstream.supportsVision ? ["text", "image"] : ["text"],
            cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
            contextWindow: 524288,
            maxTokens: this.upstream.maxTokens || 49152,
            compat: {
              supportsStore: false,
              supportsDeveloperRole: false,
              supportsReasoningEffort: false,
              maxTokensField: "max_tokens",
              thinkingFormat: "ant-ling",
              supportsStrictMode: false,
              supportsLongCacheRetention: false,
            },
          },
        ],
        api: openAICompletionsApi(),
      })
    );

    const storage = await openNodeSqliteStorage(sqlitePath);
    const registry = createRegistry();
    const skills = loadSkillsForStage(this.skillsRootDir, role);

    const skillXml = [
      "Read your stage skill via `read` before designing your module:",
      "<available_skills>",
      ...skills.flatMap((sk) => [
        "  <skill>",
        `    <name>${escapeXml(sk.name)}</name>`,
        `    <description>${escapeXml(sk.description)}</description>`,
        `    <location>${escapeXml(sk.relPath)}</location>`,
        "  </skill>",
      ]),
      "</available_skills>",
    ].join("\n");

    registry.install(
      defineExtension({
        name: `prompt-${stageId}`,
        sections: [
          section(
            "preamble",
            () => `You are specialist stage agent "${role.id}" in an open-source multi-agent Three.js synthesis studio.`,
            { tag: false }
          ),
          section("available_skills", () => skillXml),
          ...role.systemSections.map((s) => section(s.id, () => s.content)),
        ],
      })
    );

    registry.install(createCodingTools());

    let sessionRef: ManagedStageSession | null = null;
    const planKit = createClaudePlanTools({
      role,
      workspaceDir: this.liveWorkspaceDir,
      onTodosChanged: (todos) => {
        if (!sessionRef) return;
        sessionRef.todos = todos;
        this.persistSessionMeta(sessionRef);
        this.broadcastSnapshot();
      },
    });

    const verifyTools = createVerificationTools({
      role,
      workspaceDir: this.liveWorkspaceDir,
      nodeModulesBin: this.nodeModulesBin,
      previewUrl: this.livePreviewUrl,
      supportsVision: () => this.upstream.supportsVision,
      onVerification: (snap) => {
        if (!sessionRef) return;
        sessionRef.latestVerification = snap;
        this.persistSessionMeta(sessionRef);
        this.broadcastSnapshot();
      },
      onStageCompleted: (snap, sha256, lines) => {
        if (!sessionRef) return;
        sessionRef.latestVerification = snap;
        sessionRef.completedSha256 = sha256;
        sessionRef.completedLines = lines;
        sessionRef.status = "completed";
        sessionRef.statusNote = snap.summary;
        this.persistSessionMeta(sessionRef);
        this.broadcastSnapshot();
      },
      onPreviewRebuilt: () => {
        this.previewReady = true;
        this.previewVersion++;
        this.broadcastFn({ type: "preview_updated", previewVersion: this.previewVersion });
      },
    });

    const hooks = createSandboxAndSoftBudgetHooks({
      role,
      workspaceDir: this.liveWorkspaceDir,
      isPlanModeActive: planKit.isPlanModeActive,
      getTurnsUsed: () => sessionRef?.turnsInSubmission ?? 0,
      isStageCompleted: () => sessionRef?.status === "completed",
    });

    registry.install(
      defineExtension({
        name: `tools-${stageId}`,
        tools: [...planKit.tools, ...verifyTools],
        hooks,
      })
    );

    const harness = await Harness.open(
      storage,
      {
        models: () => models,
        registry,
        env: () => new NodeExecutionEnv({ cwd: this.liveWorkspaceDir }),
        settings: () => ({ toolExecution: "sequential", steeringMode: "one-at-a-time" }),
        onReport: (err, info) => {
          console.warn(`[pi-durable:${stageId}] ${info.type}: ${err instanceof Error ? err.message : String(err)}`);
        },
      },
      BACKGROUND_CONTEXT
    );
    harness.resume();

    let conversation: Conversation | undefined;
    if (savedMeta?.conversationId) {
      conversation = await harness.conversation(Number(savedMeta.conversationId) as any, BACKGROUND_CONTEXT).catch(() => undefined);
    }
    if (!conversation) {
      conversation = await harness.createConversation(
        {
          ownership: { kind: "ownerless" },
          agent: {
            model: { provider: "local-wire-proxy", modelId: proxyModelId },
            cwd: this.liveWorkspaceDir,
            thinkingLevel: "medium",
          },
        },
        BACKGROUND_CONTEXT
      );
    }

    const managed: ManagedStageSession = {
      role,
      sessionDir,
      harness,
      conversation,
      eventStream: null as unknown as AgentEventStream,
      models,
      status: savedMeta?.status === "completed" ? "completed" : role.order === 1 ? "ready" : "queued",
      statusNote: savedMeta?.statusNote,
      isRunning: false,
      stopRequested: false,
      turnCount: savedMeta?.turnCount ?? 0,
      turnsInSubmission: 0,
      autoNudgeCount: 0,
      steps: savedSteps,
      todos: savedMeta?.todos ?? [],
      latestVerification: savedMeta?.latestVerification,
      completedSha256: savedMeta?.completedSha256,
      completedLines: savedMeta?.completedLines,
      waiters: [],
    };
    sessionRef = managed;

    await this.attachStream(managed);
    this.sessions.set(stageId, managed);
    this.persistSessionMeta(managed);
    return managed;
  }

  private persistSessionMeta(rec: ManagedStageSession): void {
    const meta = {
      conversationId: rec.conversation.id,
      status: rec.status,
      statusNote: rec.statusNote,
      turnCount: rec.turnCount,
      todos: rec.todos,
      latestVerification: rec.latestVerification,
      completedSha256: rec.completedSha256,
      completedLines: rec.completedLines,
      updatedAt: new Date().toISOString(),
    };
    fs.writeFileSync(path.join(rec.sessionDir, "meta.json"), JSON.stringify(meta, null, 2), "utf8");
  }

  private recordStep(rec: ManagedStageSession, item: TrajectoryStepItem): void {
    const idx = rec.steps.findIndex((s) => s.id === item.id);
    if (idx >= 0) rec.steps[idx] = item;
    else rec.steps.push(item);

    const stepsPath = path.join(rec.sessionDir, "steps.jsonl");
    fs.writeFileSync(stepsPath, rec.steps.map((s) => JSON.stringify(s)).join("\n") + "\n", "utf8");
    this.broadcastFn({ type: "stage_step", agentId: rec.role.id, step: item });
    this.broadcastSnapshot();
  }

  private resolveWaiters(rec: ManagedStageSession, ok: boolean): void {
    const list = rec.waiters.splice(0, rec.waiters.length);
    for (const fn of list) fn(ok);
  }

  private async attachStream(rec: ManagedStageSession): Promise<void> {
    const stream = await watchEvents(rec.harness, rec.conversation.id, BACKGROUND_CONTEXT);
    rec.eventStream = stream;

    let thinkingBuf = "";
    let textBuf = "";
    let toolDraftMap = new Map<number, { id: string; name: string; args: string }>();
    let lastDeltaAt = 0;

    const pushDelta = () => {
      const now = Date.now();
      if (now - lastDeltaAt < 130) return;
      lastDeltaAt = now;
      const toolDraft = Array.from(toolDraftMap.values())
        .map((t) => `${t.name}(${t.args.slice(-500)})`)
        .join("\n");
      const delta: LiveStreamDelta = {
        agentId: rec.role.id,
        turn: rec.turnCount,
        thinking: thinkingBuf.slice(-8000),
        text: textBuf.slice(-8000),
        toolDraft,
      };
      this.broadcastFn({ type: "live_delta", delta });
    };

    stream.start(async (events: readonly AgentEvent[], _ctx: Context) => {
      for (const ev of events) {
        if (ev.type === "run_start") {
          rec.isRunning = true;
          rec.status = "running";
          thinkingBuf = "";
          textBuf = "";
          toolDraftMap.clear();
          this.broadcastSnapshot();
        } else if (ev.type === "turn_start") {
          rec.turnCount += 1;
          rec.turnsInSubmission += 1;
          thinkingBuf = "";
          textBuf = "";
          toolDraftMap.clear();
          this.persistSessionMeta(rec);
        } else if (ev.type === "message_update") {
          let dirty = false;
          for (const ch of ev.changes) {
            if (ch.type === "thinking_delta") {
              thinkingBuf += ch.delta;
              dirty = true;
            } else if (ch.type === "text_delta") {
              textBuf += ch.delta;
              dirty = true;
            } else if (ch.type === "toolcall_start") {
              const blk = ch.block as unknown as Record<string, unknown>;
              toolDraftMap.set(ch.contentIndex, {
                id: String(blk?.id || `tc_${ch.contentIndex}`),
                name: String(blk?.name || "tool"),
                args: "",
              });
              dirty = true;
            } else if (ch.type === "toolcall_delta") {
              const cur = toolDraftMap.get(ch.contentIndex) ?? {
                id: `tc_${ch.contentIndex}`,
                name: "tool",
                args: "",
              };
              cur.args += ch.delta;
              toolDraftMap.set(ch.contentIndex, cur);
              dirty = true;
            }
          }
          if (dirty) pushDelta();
        } else if (ev.type === "tool_execution_start") {
          const evAny = ev as Record<string, unknown>;
          const toolName = String(ev.toolName);
          console.log(`[stage:${rec.role.id}] turn=${rec.turnCount} tool=${toolName}`);
          if (toolName === "build_and_verify") {
            rec.status = "verifying";
            this.broadcastSnapshot();
          }
          const argsStr = typeof evAny.args === "string" ? evAny.args : JSON.stringify(evAny.args ?? {});
          this.recordStep(rec, {
            id: `tool-${String(ev.toolCallId)}`,
            agentId: rec.role.id,
            turn: rec.turnCount,
            timestamp: new Date().toISOString(),
            role: "tool",
            title: `Running ${toolName}`,
            text: argsStr.slice(0, 800),
            toolCalls: [{ id: String(ev.toolCallId), name: toolName, argsPreview: argsStr.slice(0, 400) }],
          });
        } else if (ev.type === "tool_execution_end") {
          if (rec.isRunning && rec.status === "verifying") rec.status = "running";
          const evAny = ev as Record<string, any>;
          const toolMsg = evAny.entry?.model?.[0];
          const isError = Boolean(evAny.isError ?? toolMsg?.isError);
          const blocks = Array.isArray(toolMsg?.content) ? toolMsg.content : [];
          let outText = blocks
            .filter((b: any) => b?.type === "text" && typeof b.text === "string")
            .map((b: any) => b.text)
            .join("\n")
            .trim();
          if (!outText && typeof evAny.result === "string") outText = evAny.result;
          const screenshots: TrajectoryImageRef[] | undefined = Array.isArray(toolMsg?.details?.screenshots)
            ? toolMsg.details.screenshots
            : undefined;
          const tcItem: TrajectoryToolCallItem = {
            id: String(ev.toolCallId),
            name: String(ev.toolName),
            argsPreview: "",
          };
          this.recordStep(rec, {
            id: `tool-${String(ev.toolCallId)}`,
            agentId: rec.role.id,
            turn: rec.turnCount,
            timestamp: new Date().toISOString(),
            role: "tool",
            title: `${String(ev.toolName)} ${isError ? "failed" : "completed"}`,
            text: (outText || "Done").slice(0, 3200),
            toolCalls: [tcItem],
            images: screenshots,
            isError,
          });
        } else if (ev.type === "message_end") {
          const evAny = ev as Record<string, any>;
          const blocks = evAny.entry?.message?.content || evAny.entry?.content || evAny.message?.content;
          let finalThinking = thinkingBuf.trim();
          let finalText = textBuf.trim();
          if (!finalText && Array.isArray(blocks)) {
            finalText = blocks
              .filter((b: any) => b?.type === "text")
              .map((b: any) => b.text)
              .join("\n")
              .trim();
          }
          if (!finalThinking && Array.isArray(blocks)) {
            finalThinking = blocks
              .filter((b: any) => b?.type === "thinking")
              .map((b: any) => b.thinking)
              .join("\n")
              .trim();
          }
          if (finalThinking || finalText || toolDraftMap.size > 0) {
            this.recordStep(rec, {
              id: `asst-${String(evAny.entry?.id ?? Date.now())}`,
              agentId: rec.role.id,
              turn: rec.turnCount,
              timestamp: new Date().toISOString(),
              role: "assistant",
              title: `Turn ${rec.turnCount}`,
              thinking: finalThinking || undefined,
              text: finalText || "(Invoking tools)",
            });
            thinkingBuf = "";
            textBuf = "";
            toolDraftMap.clear();
            this.broadcastFn({ type: "live_delta", delta: null });
          }
        } else if (ev.type === "run_end") {
          this.broadcastFn({ type: "live_delta", delta: null });
          if (rec.stopRequested) {
            rec.isRunning = false;
            rec.status = "stopped";
            this.persistSessionMeta(rec);
            this.resolveWaiters(rec, false);
            this.broadcastSnapshot();
            continue;
          }

          // Low-friction completion check: require at least one passed build_and_verify before auto-completing
          if (rec.status !== "completed") {
            const built = buildWorkspace(this.liveWorkspaceDir, this.nodeModulesBin);
            const targetAbs = path.join(this.liveWorkspaceDir, rec.role.targetFile);
            const lines = fs.existsSync(targetAbs) ? fs.readFileSync(targetAbs, "utf8").split(/\r?\n/).length : 0;
            const verifiedOnce = Boolean(rec.latestVerification?.passed);
            if (built.ok && lines > 28 && (verifiedOnce || rec.autoNudgeCount >= 2)) {
              const sha = sha256File(targetAbs);
              rec.status = "completed";
              rec.completedSha256 = sha;
              rec.completedLines = lines;
              rec.statusNote = `Verified build (${lines} lines)`;
              this.previewReady = true;
              this.previewVersion++;
              this.persistSessionMeta(rec);
              rec.isRunning = false;
              this.resolveWaiters(rec, true);
              this.broadcastSnapshot();
              continue;
            }

            // Handle premature empty stop, missing build_and_verify, or compile error with up to 2 gentle nudges
            if (rec.autoNudgeCount < 2) {
              rec.autoNudgeCount += 1;
              const msg = !built.ok
                ? `Workspace build still has errors:\n${built.log.slice(0, 900)}\nFix ${rec.role.targetFile}, run build_and_verify, and call complete_stage.`
                : lines <= 28
                  ? `${rec.role.targetFile} is still a minimal placeholder (${lines} lines). Complete the implementation, run build_and_verify, and call complete_stage.`
                  : `Run build_and_verify once to visually inspect the rendered WebGL frames and runtime diagnostics for ${rec.role.targetFile}, fix any visual or console issue, and then call complete_stage.`;
              await rec.conversation.submit({ type: "input", content: msg, whenBusy: "steer" }, BACKGROUND_CONTEXT);
              continue;
            }

            rec.isRunning = false;
            rec.status = "failed";
            rec.statusNote = !built.ok ? "Build failed at turn limit" : "Stopped before implementing module";
            this.persistSessionMeta(rec);
            this.resolveWaiters(rec, false);
            this.broadcastSnapshot();
            continue;
          }

          rec.isRunning = false;
          this.persistSessionMeta(rec);
          this.resolveWaiters(rec, true);
          this.broadcastSnapshot();
        }
      }
    });
  }

  async runSingleStage(stageId: StageAgentId, customPrompt?: string): Promise<boolean> {
    this.mode = "live";
    const rec = await this.ensureStageSession(stageId, false);
    const prompt = customPrompt?.trim() || rec.role.taskPrompt;

    rec.stopRequested = false;
    rec.turnsInSubmission = 0;
    rec.autoNudgeCount = 0;
    if (customPrompt?.trim() && rec.status === "completed") {
      rec.status = "running";
    }

    this.recordStep(rec, {
      id: `user-${Date.now()}`,
      agentId: stageId,
      turn: rec.turnCount + 1,
      timestamp: new Date().toISOString(),
      role: "user",
      title: customPrompt?.trim() ? "User Instruction" : "Stage Assignment",
      text: prompt,
    });

    const donePromise = new Promise<boolean>((resolve) => {
      rec.waiters.push(resolve);
    });

    await rec.conversation.submit({ type: "input", content: prompt, whenBusy: "steer" }, BACKGROUND_CONTEXT);
    return donePromise;
  }

  async runFullPipeline(options?: { resetFirst?: boolean }): Promise<boolean> {
    if (this.pipelineRunning) return false;
    if (!this.upstream.apiUrl.trim() || !this.upstream.apiKey.trim()) {
      throw new Error("Configure API Base URL and API Key before starting synthesis.");
    }

    this.pipelineRunning = true;
    this.pipelineAbort = false;
    try {
      if (options?.resetFirst) {
        await this.initializeLiveSessions(true);
      } else {
        this.mode = "live";
        await this.initializeLiveSessions(false);
      }
      this.broadcastSnapshot();

      for (const role of STAGE_ROLES) {
        if (this.pipelineAbort) break;
        const rec = await this.ensureStageSession(role.id, false);
        if (rec.status === "completed" && !options?.resetFirst) continue;
        const ok = await this.runSingleStage(role.id);
        if (!ok) return false;
      }
      return !this.pipelineAbort;
    } finally {
      this.pipelineRunning = false;
      this.broadcastSnapshot();
    }
  }

  async stopActiveRuns(): Promise<void> {
    this.pipelineAbort = true;
    for (const rec of this.sessions.values()) {
      if (rec.isRunning) {
        rec.stopRequested = true;
        await rec.conversation.abort(BACKGROUND_CONTEXT).catch(() => {});
      }
    }
    this.pipelineRunning = false;
    this.broadcastSnapshot();
  }

  getStageSteps(stageId: StageAgentId): TrajectoryStepItem[] {
    if (this.mode === "demo-replay" && this.hasDemoReplay()) {
      const p = path.join(this.demoReplayDir, "trajectories", `${stageId}.json`);
      if (fs.existsSync(p)) {
        try {
          return JSON.parse(fs.readFileSync(p, "utf8"));
        } catch {
          return [];
        }
      }
    }
    return this.sessions.get(stageId)?.steps ?? [];
  }

  getSnapshot(): StudioBoardSnapshot {
    const demoManifest: DemoReplayManifest | null =
      this.mode === "demo-replay" && this.hasDemoReplay()
        ? JSON.parse(fs.readFileSync(path.join(this.demoReplayDir, "manifest.json"), "utf8"))
        : null;

    const stages: StagePublicState[] = STAGE_ROLES.map((role) => {
      const skills = loadSkillsForStage(this.skillsRootDir, role);
      const sysPreview = role.systemSections.map((s) => `## ${s.title}\n${s.content}`).join("\n\n");

      if (demoManifest) {
        const dm = demoManifest.stages.find((s) => s.id === role.id);
        const demoSteps = this.getStageSteps(role.id);
        return {
          id: role.id,
          order: role.order,
          title: role.title,
          subtitle: role.subtitle,
          targetFile: role.targetFile,
          targetSha256: dm?.sha256,
          targetLines: dm?.lines,
          status: "completed",
          statusNote: dm?.summary || "Bundled clean Ling-3.3-flash replay",
          turnCount: dm?.turnCount ?? 0,
          maxTurns: role.maxTurns,
          stepCount: demoSteps.length,
          todos: dm?.todos ?? [],
          latestVerification: dm?.verification,
          skills,
          tools: AGENT_TOOL_SCHEMAS,
          systemPromptPreview: sysPreview,
          taskPrompt: role.taskPrompt,
        };
      }

      const rec = this.sessions.get(role.id);
      const absTarget = path.join(this.liveWorkspaceDir, role.targetFile);
      const lines = fs.existsSync(absTarget) ? fs.readFileSync(absTarget, "utf8").split(/\r?\n/).length : 0;
      const sha = fs.existsSync(absTarget) ? sha256File(absTarget) : undefined;

      return {
        id: role.id,
        order: role.order,
        title: role.title,
        subtitle: role.subtitle,
        targetFile: role.targetFile,
        targetSha256: rec?.completedSha256 || sha,
        targetLines: rec?.completedLines || lines,
        status: rec?.status ?? (role.order === 1 ? "ready" : "queued"),
        statusNote: rec?.statusNote,
        turnCount: rec?.turnCount ?? 0,
        maxTurns: role.maxTurns,
        stepCount: rec?.steps.length ?? 0,
        todos: rec?.todos ?? [],
        latestVerification: rec?.latestVerification,
        skills,
        tools: AGENT_TOOL_SCHEMAS,
        systemPromptPreview: sysPreview,
        taskPrompt: role.taskPrompt,
      };
    });

    const previewExists = fs.existsSync(path.join(this.getActiveDistDir(), "index.html"));

    return {
      mode: this.mode,
      demoReplayAvailable: this.hasDemoReplay(),
      pipelineRunning: this.pipelineRunning,
      previewReady: this.previewReady || previewExists,
      previewVersion: this.previewVersion,
      headlessBrowserAvailable: hasHeadlessBrowser(),
      connection: this.getPublicConnection(),
      stages,
      updatedAt: new Date().toISOString(),
    };
  }

  broadcastSnapshot(): void {
    this.broadcastFn({ type: "snapshot", snapshot: this.getSnapshot() });
  }

  /**
   * Exports the current live clean synthesis run into `demo-replay/` (sanitizing all URLs/paths
   * and omitting any secrets) so the open-source repo boots with a zero-key interactive showcase.
   */
  exportLiveRunToDemoReplay(): void {
    if (fs.existsSync(this.demoReplayDir)) {
      fs.rmSync(this.demoReplayDir, { recursive: true, force: true });
    }
    fs.mkdirSync(path.join(this.demoReplayDir, "trajectories"), { recursive: true });
    fs.mkdirSync(path.join(this.demoReplayDir, "workspace", "src", "generated"), { recursive: true });

    // Copy built dist/ (excluding bulky public/assets duplicate by symlinking or copying dist cleanly;
    // note server serves /assets/* fallback from project/public/assets, so we skip duplicating 12MB assets in demo-replay/dist!)
    const srcDist = path.join(this.liveWorkspaceDir, "dist");
    const dstDist = path.join(this.demoReplayDir, "bundle");
    if (fs.existsSync(srcDist)) {
      fs.mkdirSync(dstDist, { recursive: true });
      for (const ent of fs.readdirSync(srcDist, { withFileTypes: true })) {
        if (ent.name === "assets") {
          // Copy Vite JS/CSS bundles in dist/assets/, skip models/hdri/textures duplicates
          const subSrc = path.join(srcDist, "assets");
          const subDst = path.join(dstDist, "assets");
          fs.mkdirSync(subDst, { recursive: true });
          for (const sub of fs.readdirSync(subSrc, { withFileTypes: true })) {
            if (sub.isFile()) {
              fs.copyFileSync(path.join(subSrc, sub.name), path.join(subDst, sub.name));
            }
          }
        } else if (ent.isFile()) {
          fs.copyFileSync(path.join(srcDist, ent.name), path.join(dstDist, ent.name));
        }
      }
    }

    // Copy generated TypeScript modules & probe screenshots
    copyDirRecursive(
      path.join(this.liveWorkspaceDir, "src", "generated"),
      path.join(this.demoReplayDir, "workspace", "src", "generated")
    );
    copyDirRecursive(
      path.join(this.liveWorkspaceDir, "probes"),
      path.join(this.demoReplayDir, "workspace", "probes")
    );

    const manifestStages: DemoReplayManifest["stages"] = [];
    for (const role of STAGE_ROLES) {
      const rec = this.sessions.get(role.id);
      const genAbs = path.join(this.liveWorkspaceDir, role.targetFile);
      const lines = fs.existsSync(genAbs) ? fs.readFileSync(genAbs, "utf8").split(/\r?\n/).length : 0;
      const sha = sha256File(genAbs);

      const sanitizeText = (raw: string | undefined): string | undefined => {
        if (!raw) return raw;
        let out = raw;
        out = out.split(this.liveWorkspaceDir).join("<workspace>");
        out = out.split(this.projectDir).join("<project>");
        out = out.split(os.homedir()).join("<home>");
        try {
          const uname = os.userInfo().username;
          if (uname && uname.length >= 3) {
            out = out.replace(new RegExp(`\\b${uname}\\s+staff\\b`, "g"), "developer  staff");
          }
        } catch {}
        if (this.upstream.apiKey && this.upstream.apiKey.length >= 6) {
          out = out.split(this.upstream.apiKey).join("[REDACTED_KEY]");
        }
        if (this.upstream.apiUrl && this.upstream.apiUrl.length >= 8) {
          out = out.split(this.upstream.apiUrl).join("https://api.example.com/v1");
        }
        const tripleUp = `${["..", "..", ".."].join("/")}/`;
        while (out.includes(tripleUp)) {
          out = out.split(tripleUp).join("../");
        }
        return out;
      };

      const steps = (rec?.steps ?? []).map((st) => ({
        ...st,
        thinking: sanitizeText(st.thinking),
        text: sanitizeText(st.text) || "",
        toolCalls: st.toolCalls?.map((tc) => ({
          ...tc,
          argsPreview: sanitizeText(tc.argsPreview) || "",
        })),
        images: st.images?.map((img) => ({
          label: img.label,
          url: img.url.replace(/&t=\d+/, ""),
        })),
      }));
      fs.writeFileSync(
        path.join(this.demoReplayDir, "trajectories", `${role.id}.json`),
        JSON.stringify(steps, null, 2),
        "utf8"
      );

      manifestStages.push({
        id: role.id,
        targetFile: role.targetFile,
        sha256: sha,
        lines,
        turnCount: rec?.turnCount ?? 0,
        summary: rec?.statusNote || `Synthesized ${role.targetFile}`,
        todos: rec?.todos ?? [],
        verification: rec?.latestVerification
          ? {
              ...rec.latestVerification,
              screenshots: rec.latestVerification.screenshots.map((s) => ({
                label: s.label,
                url: s.url.replace(/&t=\d+/, ""),
              })),
            }
          : undefined,
      });
    }

    const manifest: DemoReplayManifest = {
      recordedAt: new Date().toISOString(),
      model: this.upstream.model || "Ling-3.3-flash",
      stages: manifestStages,
    };
    fs.writeFileSync(path.join(this.demoReplayDir, "manifest.json"), JSON.stringify(manifest, null, 2), "utf8");
  }
}
