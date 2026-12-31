import fs from "node:fs";
import path from "node:path";
import { defineTool } from "@earendil-works/pi-durable";
import { Type } from "@sinclair/typebox";
import type {
  AgentToolSchemaSummary,
  StageRoleSpec,
  TrajectoryImageRef,
  VerificationSnapshot,
} from "../types.ts";
import { ENTER_PLAN_DESC, EXIT_PLAN_DESC, TODO_WRITE_DESC } from "./claudePlanTools.ts";
import { buildWorkspace, runStageProbe, sha256File } from "./probeRunner.ts";

export const AGENT_TOOL_SCHEMAS: AgentToolSchemaSummary[] = [
  { name: "read", description: "Read source files or inspect PNG/JPG images multimodally in the workspace.", category: "coding" },
  { name: "write", description: "Write a file within your stage's writable path.", category: "coding" },
  { name: "edit", description: "Apply targeted exact-text replacements to your module.", category: "coding" },
  { name: "bash", description: "Run read-only or typecheck commands inside the workspace.", category: "coding" },
  { name: "EnterPlanMode", description: ENTER_PLAN_DESC, category: "planning" },
  { name: "ExitPlanMode", description: EXIT_PLAN_DESC, category: "planning" },
  { name: "TodoWrite", description: TODO_WRITE_DESC, category: "planning" },
  {
    name: "build_and_verify",
    description: "Compile TypeScript + Vite bundle, refresh live 3D preview, and capture headless WebGL inspection screenshots + scene telemetry.",
    category: "verification",
  },
  {
    name: "complete_stage",
    description: "Run final build verification, record SHA-256 provenance of your generated module, and complete this stage.",
    category: "verification",
  },
];

export function createVerificationTools(ctx: {
  role: StageRoleSpec;
  workspaceDir: string;
  nodeModulesBin: string;
  previewUrl: string;
  supportsVision: () => boolean;
  onVerification: (snap: VerificationSnapshot) => void;
  onStageCompleted: (snap: VerificationSnapshot, sha256: string, lines: number) => void;
  onPreviewRebuilt: () => void;
}) {
  const buildAndVerify = defineTool({
    name: "build_and_verify",
    description:
      "Compile TypeScript and Vite bundle, update the live 3D preview viewport, and capture headless WebGL screenshots plus objective runtime diagnostics for your stage.",
    replay: "unsafe",
    parameters: Type.Object({}),
    async execute() {
      const report = await runStageProbe({
        stageId: ctx.role.id,
        workspaceDir: ctx.workspaceDir,
        nodeModulesBin: ctx.nodeModulesBin,
        previewUrl: ctx.previewUrl,
        onPreviewRebuilt: ctx.onPreviewRebuilt,
      });

      if (!report.buildOk) {
        const failSnap: VerificationSnapshot = {
          passed: false,
          checkedAt: new Date().toISOString(),
          summary: `Build failed:\n${report.buildLog.slice(0, 500)}`,
          metrics: { buildOk: false },
          screenshots: [],
        };
        ctx.onVerification(failSnap);
        return {
          isError: true,
          output: [{ type: "text", text: `Build failed. Fix the TypeScript/Vite errors below:\n\n${report.buildLog}` }],
        };
      }

      const screenshots: TrajectoryImageRef[] = report.shots.map((s) => ({
        label: s.label,
        url: `/api/workspace-file?path=${encodeURIComponent(s.relPath)}&t=${Date.now()}`,
      }));

      const runtimeClean = report.consoleErrors.length === 0 && report.pageErrors.length === 0;
      const diagLines = [
        `Build succeeded (runtimeErrors=${report.consoleErrors.length + report.pageErrors.length}).`,
        `Telemetry: ${JSON.stringify(report.telemetry)}`,
      ];
      if (report.motionAudit) {
        diagLines.push(`Motion & Clearance Audit: ${JSON.stringify(report.motionAudit)}`);
      }
      if (report.audioProbe) {
        diagLines.push(`Stereo Audio Probe: ${JSON.stringify(report.audioProbe)}`);
      }
      if (!runtimeClean) {
        diagLines.push(`Console/Page Errors:\n${[...report.consoleErrors, ...report.pageErrors].join("\n")}`);
      } else {
        diagLines.push(
          `Inspect the rendered screenshots carefully. If geometry, lighting, water, framing, or smoothness needs polish, refine ${ctx.role.targetFile}; once everything looks crisp and complete, mark your TodoWrite items completed and call complete_stage.`
        );
      }

      const snap: VerificationSnapshot = {
        passed: runtimeClean,
        checkedAt: new Date().toISOString(),
        summary: diagLines[0],
        metrics: {
          ...report.telemetry,
          ...(report.motionAudit ? { motion: report.motionAudit } : {}),
          ...(report.audioProbe ? { audio: report.audioProbe } : {}),
          runtimeErrors: report.consoleErrors.length + report.pageErrors.length,
        },
        screenshots,
      };
      ctx.onVerification(snap);

      const imageBlocks = ctx.supportsVision()
        ? report.shots.map((s) => ({
            type: "image" as const,
            data: s.base64Jpg,
            mimeType: "image/jpeg",
          }))
        : [];

      const detailShots = screenshots.map((s) => ({ label: s.label, url: s.url }));

      return {
        isError: !runtimeClean,
        output: [{ type: "text", text: diagLines.join("\n") }, ...imageBlocks],
        details: { screenshots: detailShots },
      };
    },
  });

  const completeStage = defineTool({
    name: "complete_stage",
    description:
      "Perform final build verification, record SHA-256 provenance of your generated TypeScript module, and complete your stage.",
    replay: "unsafe",
    parameters: Type.Object({
      summary: Type.String({ description: "Concise summary of what your stage built and verified." }),
    }),
    async execute(args) {
      const built = buildWorkspace(ctx.workspaceDir, ctx.nodeModulesBin);
      if (!built.ok) {
        return {
          isError: true,
          output: [{ type: "text", text: `Cannot complete stage while build fails:\n${built.log}` }],
        };
      }
      ctx.onPreviewRebuilt();
      const abs = path.join(ctx.workspaceDir, ctx.role.targetFile);
      const lines = fs.existsSync(abs) ? fs.readFileSync(abs, "utf8").split(/\r?\n/).length : 0;
      if (lines <= 28) {
        return {
          isError: true,
          output: [
            {
              type: "text",
              text: `${ctx.role.targetFile} is still a minimal stub (${lines} lines). Implement your stage before calling complete_stage.`,
            },
          ],
        };
      }
      const sha = sha256File(abs);
      const snap: VerificationSnapshot = {
        passed: true,
        checkedAt: new Date().toISOString(),
        summary: args.summary,
        metrics: { buildOk: true, lines, sha256: sha },
        screenshots: [],
      };
      ctx.onStageCompleted(snap, sha, lines);
      return {
        output: [
          {
            type: "text",
            text: `Stage ${ctx.role.id} completed (${ctx.role.targetFile}: ${lines} lines, sha256=${sha.slice(
              0,
              16
            )}...). Output a short closing note without calling further tools.`,
          },
        ],
      };
    },
  });

  return [buildAndVerify, completeStage];
}
