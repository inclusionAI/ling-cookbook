import fs from "node:fs";
import path from "node:path";
import { defineTool, GenerationTask, hook, ToolTask, type HookRegistration } from "@earendil-works/pi-durable";
import { Type } from "@sinclair/typebox";
import type { StageRoleSpec } from "../types.ts";

export const ENTER_PLAN_DESC =
  "Enter read-only planning mode at the start of your stage to inspect your `.pi/skills/*/SKILL.md`, `ASSETS_GUIDE.md`, and `src/contracts/tourContract.ts`, outline a clean modular architecture, and prepare before writing code.";

export const EXIT_PLAN_DESC =
  "Exit planning mode once your implementation plan is ready so you can track tasks via `TodoWrite` and write your TypeScript module.";

export const TODO_WRITE_DESC =
  "Maintain a concise single-level checklist (`pending`, `in_progress`, `completed`) for your stage, including running `build_and_verify` as your final verification step.";

export function checkWorkspaceWriteFence(
  role: StageRoleSpec,
  workspaceDir: string,
  candidatePath: string
): { allowed: boolean; rel: string; reason?: string } {
  const root = path.resolve(workspaceDir);
  const abs = path.resolve(root, String(candidatePath || "").trim());
  if (abs !== root && !abs.startsWith(`${root}${path.sep}`)) {
    return { allowed: false, rel: candidatePath, reason: `Path "${candidatePath}" escapes the workspace sandbox.` };
  }
  const rel = path.relative(root, abs).replace(/\\/g, "/");
  if (rel === ".pi" || rel.startsWith(".pi/") || rel.startsWith("probes/")) {
    return { allowed: true, rel };
  }
  const ok = role.writablePaths.some((p) => rel === p || rel.startsWith(`${p}/`));
  if (!ok) {
    return {
      allowed: false,
      rel,
      reason: `Stage "${role.id}" may only write to ${role.writablePaths.join(", ")} (plus .pi/).`,
    };
  }
  return { allowed: true, rel };
}

export function createClaudePlanTools(options: {
  role: StageRoleSpec;
  workspaceDir: string;
  onTodosChanged: (
    todos: Array<{ content: string; status: "pending" | "in_progress" | "completed"; activeForm?: string }>
  ) => void;
}) {
  const planDir = path.join(options.workspaceDir, ".pi", "stages", options.role.id);
  const stateFile = path.join(planDir, "plan-state.json");
  const planFile = path.join(planDir, "plan.md");
  const todosFile = path.join(planDir, "todos.json");

  const enterPlan = defineTool({
    name: "EnterPlanMode",
    description: ENTER_PLAN_DESC,
    replay: "safe",
    parameters: Type.Object({}),
    async execute() {
      fs.mkdirSync(planDir, { recursive: true });
      fs.writeFileSync(stateFile, JSON.stringify({ mode: "plan", at: new Date().toISOString() }, null, 2));
      return {
        output: [
          {
            type: "text",
            text: `Plan mode active for ${options.role.id}. Inspect your skill in .pi/skills/, ASSETS_GUIDE.md, and src/contracts/tourContract.ts, then call ExitPlanMode with your concise plan.`,
          },
        ],
      };
    },
  });

  const exitPlan = defineTool({
    name: "ExitPlanMode",
    description: EXIT_PLAN_DESC,
    replay: "safe",
    parameters: Type.Object({
      plan: Type.Optional(Type.String({ description: "Concise architecture and implementation plan." })),
    }),
    async execute(args) {
      fs.mkdirSync(planDir, { recursive: true });
      if (typeof args.plan === "string" && args.plan.trim()) {
        fs.writeFileSync(planFile, `${args.plan.trim()}\n`, "utf8");
      }
      fs.writeFileSync(stateFile, JSON.stringify({ mode: "code", at: new Date().toISOString() }, null, 2));
      return {
        output: [
          {
            type: "text",
            text: `Plan approved for ${options.role.id}. Create a 3-5 item checklist with TodoWrite and implement ${options.role.targetFile}.`,
          },
        ],
      };
    },
  });

  const todoWrite = defineTool({
    name: "TodoWrite",
    description: TODO_WRITE_DESC,
    replay: "safe",
    parameters: Type.Object({
      todos: Type.Array(
        Type.Object({
          content: Type.String(),
          status: Type.Union([
            Type.Literal("pending"),
            Type.Literal("in_progress"),
            Type.Literal("completed"),
          ]),
          activeForm: Type.Optional(Type.String()),
        })
      ),
    }),
    async execute(args) {
      fs.mkdirSync(planDir, { recursive: true });
      fs.writeFileSync(todosFile, JSON.stringify(args.todos, null, 2), "utf8");
      options.onTodosChanged(args.todos);
      const done = args.todos.filter((t) => t.status === "completed").length;
      const lines = args.todos.map((t, i) => `${i + 1}. [${t.status}] ${t.content}`).join("\n");
      return {
        output: [
          {
            type: "text",
            text: `Checklist updated (${done}/${args.todos.length} completed):\n${lines}`,
          },
        ],
      };
    },
  });

  return {
    tools: [enterPlan, exitPlan, todoWrite],
    isPlanModeActive: () => {
      try {
        if (!fs.existsSync(stateFile)) return false;
        return JSON.parse(fs.readFileSync(stateFile, "utf8"))?.mode === "plan";
      } catch {
        return false;
      }
    },
  };
}

export function createSandboxAndSoftBudgetHooks(options: {
  role: StageRoleSpec;
  workspaceDir: string;
  isPlanModeActive: () => boolean;
  getTurnsUsed: () => number;
  isStageCompleted: () => boolean;
}): HookRegistration[] {
  const root = path.resolve(options.workspaceDir);
  const maxTurns = options.role.maxTurns;
  const softRemindAt = Math.max(16, maxTurns - 8);

  const toolHook = hook(ToolTask, {
    beforeTool: async (call) => {
      const c = call as unknown as { name?: string; arguments?: Record<string, unknown>; args?: Record<string, unknown> };
      const name = String(c.name || "");
      const args = (c.arguments ?? c.args ?? {}) as Record<string, unknown>;
      const turns = options.getTurnsUsed();

      if (options.isStageCompleted() && (name === "write" || name === "edit" || name === "complete_stage")) {
        return { block: "Stage is already verified and completed. Output a brief closing summary and stop." };
      }

      // Hard ceiling safety net only past maxTurns + 6, always permitting read, TodoWrite, and complete_stage
      if (turns >= maxTurns + 6 && name !== "read" && name !== "TodoWrite" && name !== "complete_stage") {
        return {
          block: `Turn ceiling reached (${turns}/${maxTurns}). Call complete_stage now to finalize your verified module.`,
        };
      }

      if (name === "read") {
        const p = String(args.path || "").trim();
        if (p) {
          const abs = path.resolve(root, p);
          if (abs !== root && !abs.startsWith(`${root}${path.sep}`)) {
            return { block: `Path "${p}" is outside the workspace directory.` };
          }
        }
      }

      if (name === "write" || name === "edit") {
        const p = String(args.path || "").trim();
        if (options.isPlanModeActive() && !p.startsWith(".pi/")) {
          return { block: `Currently in read-only Plan Mode. Write your plan under .pi/ or call ExitPlanMode first.` };
        }
        const check = checkWorkspaceWriteFence(options.role, options.workspaceDir, p);
        if (!check.allowed) return { block: check.reason! };
      }

      if (name === "bash") {
        const cmd = String(args.command || "");
        if (/\b(?:npm|pnpm|yarn|bun)\s+(?:install|i|add)\b/i.test(cmd)) {
          return { block: "Dependencies are pre-installed; do not run package manager install commands." };
        }
        if (/\b(?:http\.server|vite\s+preview|chrome-headless-shell|chromium)\b/i.test(cmd)) {
          return { block: "Use the built-in build_and_verify tool instead of spawning external servers or browsers." };
        }
        if (options.isPlanModeActive()) {
          // Strip harmless stream redirections (2>/dev/null, 2>&1) before checking for file writes
          const stripped = cmd.replace(/\b\d*>\s*\/dev\/null\b/g, "").replace(/\b2>&1\b/g, "");
          if (/(?:>>?|<<|\btee\b|\brm\b|\bmv\b|\bcp\b)/.test(stripped)) {
            return { block: "Plan mode is read-only for source files. Call ExitPlanMode before modifying files." };
          }
        }
      }
      return undefined;
    },
    afterTool: async (call, result) => {
      const name = String((call as unknown as { name?: string }).name || "");
      if (name === "TodoWrite" || name === "complete_stage" || result?.isError) return undefined;
      const turns = options.getTurnsUsed();
      if (turns < softRemindAt || !Array.isArray(result?.output)) return undefined;
      return {
        ...result,
        output: [
          ...result.output,
          {
            type: "text",
            text: `\n\n[Gentle turn budget reminder (${turns}/${maxTurns} turns used): wrap up your current edit, run build_and_verify once to confirm a clean build, mark TodoWrite completed, and call complete_stage.]`,
          },
        ],
      };
    },
  });

  const genHook = hook(GenerationTask, {
    beforeRequest: async () => undefined,
  });

  return [genHook, toolHook];
}
