#!/usr/bin/env node
import { STAGE_ROLES } from "../agents.ts";
import type { StageAgentId } from "../types.ts";
import { startOpenReproServer } from "./server.ts";

async function main() {
  const args = process.argv.slice(2);
  const resetFirst = args.includes("--reset");
  const exportDemo = args.includes("--export-demo");
  const exportOnly = args.includes("--export-only");
  const stageIdx = args.indexOf("--stage");
  const onlyStage = stageIdx >= 0 ? (args[stageIdx + 1] as StageAgentId) : undefined;
  const promptIdx = args.indexOf("--prompt");
  const customPrompt = promptIdx >= 0 ? args[promptIdx + 1] : undefined;

  const srv = await startOpenReproServer(Number(process.env.PORT || 5296));
  try {
    if (exportOnly) {
      await srv.orchestrator.initializeLiveSessions(false);
      srv.orchestrator.exportLiveRunToDemoReplay();
      console.log(`[headless] Exported sanitized demo-replay bundle to project/demo-replay/`);
      return;
    }
    const conn = srv.orchestrator.getPublicConnection();
    if (!conn.apiUrl || !conn.apiKeyConfigured) {
      throw new Error(
        "Missing OPENAI_BASE_URL or OPENAI_API_KEY in environment (.env). Set them before running headless synthesis."
      );
    }
    console.log(
      `[headless] API ready | model=${conn.model} | maxTokens=${conn.maxTokens} | vision=${conn.supportsVision}`
    );

    if (onlyStage) {
      await srv.orchestrator.initializeLiveSessions(resetFirst);
      console.log(`[headless] Running single stage: ${onlyStage}...`);
      const ok = await srv.orchestrator.runSingleStage(onlyStage, customPrompt);
      if (!ok) throw new Error(`Stage ${onlyStage} did not complete cleanly.`);
    } else {
      console.log(`[headless] Running all ${STAGE_ROLES.length} progressive stages (reset=${resetFirst})...`);
      const ok = await srv.orchestrator.runFullPipeline({ resetFirst });
      if (!ok) throw new Error("Full 5-stage synthesis pipeline stopped before completion.");
    }

    const snap = srv.orchestrator.getSnapshot();
    for (const st of snap.stages) {
      console.log(
        `  - [${st.status.toUpperCase()}] ${st.id} -> ${st.targetFile} (${st.targetLines ?? 0}L, turns=${st.turnCount}, sha256=${(st.targetSha256 || "").slice(0, 12)})`
      );
    }

    if (exportDemo) {
      srv.orchestrator.exportLiveRunToDemoReplay();
      console.log(`[headless] Exported sanitized demo-replay bundle to project/demo-replay/`);
    }
  } finally {
    await srv.close();
  }
}

main().catch((err) => {
  console.error("[headless] FAILED:", err);
  process.exit(1);
});
