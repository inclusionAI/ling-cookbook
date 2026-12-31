import type {
  LiveStreamDelta,
  StageAgentId,
  StudioBoardSnapshot,
  TrajectoryStepItem,
} from "../harness/types.ts";

const LOCAL_CONN_STORAGE_KEY = "ny3d_tour_conn_v1";

let snapshot: StudioBoardSnapshot | null = null;
let selectedStageId: StageAgentId = "world-environment-artist";
let currentSteps: TrajectoryStepItem[] = [];
let activeDelta: LiveStreamDelta | null = null;
let lastPreviewVersion = -1;
let selectedFilePath = "src/generated/environmentAndSky.ts";

const STATUS_TEXT: Record<string, string> = {
  queued: "Queued",
  ready: "Ready",
  running: "Running",
  verifying: "Verifying",
  completed: "Completed",
  stopped: "Stopped",
  failed: "Failed",
};

function esc(raw: string): string {
  return String(raw || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Modern Web Guidance: popover="hint" fallback to "auto" on browsers where hint defaults to manual
function setupPopoverHintFallback(): void {
  const probe = document.createElement("div") as HTMLElement & { popover?: string };
  if ("popover" in HTMLElement.prototype) {
    probe.popover = "hint";
    if (probe.popover !== "hint") {
      document.addEventListener(
        "beforetoggle",
        (ev: Event) => {
          const t = ev.target as (HTMLElement & { popover?: string; id?: string }) | null;
          const toggleEv = ev as Event & { newState?: string };
          if (t && toggleEv.newState === "open" && t.getAttribute("popover") === "hint") {
            t.popover = "auto";
          }
        },
        true
      );
    }
  }
}

// Modern Web Guidance: accessible tabs with focusgroupstart, hidden="until-found", and beforematch sync
function setupAccessibleTabs(): void {
  const tablist = document.getElementById("main-tablist")!;
  const tabs = Array.from(tablist.querySelectorAll<HTMLButtonElement>('[role="tab"]'));
  const panels = tabs.map((t) => document.getElementById(t.dataset.panel!)!);

  const activateTab = (target: HTMLButtonElement) => {
    for (let i = 0; i < tabs.length; i++) {
      const isSelected = tabs[i] === target;
      tabs[i].setAttribute("aria-selected", String(isSelected));
      tabs[i].toggleAttribute("focusgroupstart", isSelected);
      const panel = panels[i];
      if (isSelected) {
        panel.removeAttribute("hidden");
        panel.setAttribute("tabindex", "0");
      } else {
        panel.setAttribute("hidden", "until-found");
        panel.removeAttribute("tabindex");
      }
    }
    target.scrollIntoView({ block: "nearest", inline: "nearest" });
    if (target.id === "tab-files") void loadWorkspaceFiles();
    if (target.id === "tab-prompts") renderPromptsInspector();
  };

  for (let i = 0; i < tabs.length; i++) {
    tabs[i].addEventListener("click", () => activateTab(tabs[i]));
    panels[i].addEventListener("beforematch", () => activateTab(tabs[i]));
  }

  tablist.addEventListener("keydown", (ev) => {
    if (ev.key !== "ArrowRight" && ev.key !== "ArrowLeft") return;
    const idx = tabs.findIndex((t) => t.getAttribute("aria-selected") === "true");
    if (idx < 0) return;
    ev.preventDefault();
    const next = tabs[(idx + (ev.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
    next.focus();
    activateTab(next);
  });
}

async function restoreSavedBrowserConnection(): Promise<void> {
  try {
    const raw = localStorage.getItem(LOCAL_CONN_STORAGE_KEY);
    if (!raw) return;
    const saved = JSON.parse(raw);
    if (saved && (saved.apiUrl || saved.apiKey || saved.model)) {
      await fetch("/api/connection", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(saved),
      });
    }
  } catch {
    // ignore storage errors
  }
}

function openApiDialog(errorMsg?: string): void {
  const dlg = document.getElementById("api-dialog") as HTMLDialogElement;
  const urlIn = document.getElementById("input-api-url") as HTMLInputElement;
  const keyIn = document.getElementById("input-api-key") as HTMLInputElement;
  const modelIn = document.getElementById("input-model") as HTMLInputElement;
  const maxIn = document.getElementById("input-max-tokens") as HTMLInputElement;
  const visIn = document.getElementById("input-vision") as HTMLInputElement;
  const keyNote = document.getElementById("api-key-note")!;
  const errBox = document.getElementById("dialog-error")!;

  if (snapshot) {
    urlIn.value = snapshot.connection.apiUrl || "";
    modelIn.value = snapshot.connection.model || "Ling-3.3-flash";
    maxIn.value = String(snapshot.connection.maxTokens || 65536);
    visIn.checked = snapshot.connection.supportsVision;
    keyIn.value = "";
    keyIn.placeholder = snapshot.connection.apiKeyConfigured
      ? `Configured (${snapshot.connection.apiKeyMasked}) — leave blank to keep`
      : "Enter your API key";
    keyNote.textContent = snapshot.connection.apiKeyConfigured
      ? `Active key: ${snapshot.connection.apiKeyMasked} (stored locally only)`
      : "Kept in local memory only; never written to trajectory files.";
  }

  if (errorMsg) {
    errBox.textContent = errorMsg;
    errBox.hidden = false;
  } else {
    errBox.hidden = true;
  }

  if (!dlg.open) dlg.showModal();
}

function setupApiDialog(): void {
  const dlg = document.getElementById("api-dialog") as HTMLDialogElement;
  const openBtn = document.getElementById("btn-open-api")!;
  const closeBtn = document.getElementById("btn-close-dialog")!;
  const cancelBtn = document.getElementById("btn-cancel-api")!;
  const form = document.getElementById("api-form") as HTMLFormElement;

  // Fallback for browsers without native Invoker Commands (`command="show-modal"`)
  if (!("commandForElement" in HTMLButtonElement.prototype)) {
    openBtn.addEventListener("click", () => openApiDialog());
  } else {
    openBtn.addEventListener("click", () => {
      // Populate current fields right as dialog opens
      setTimeout(() => openApiDialog(), 0);
    });
  }

  const closeCleanly = () => {
    dlg.returnValue = "";
    dlg.close();
  };
  closeBtn.addEventListener("click", closeCleanly);
  cancelBtn.addEventListener("click", closeCleanly);

  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const urlIn = document.getElementById("input-api-url") as HTMLInputElement;
    const keyIn = document.getElementById("input-api-key") as HTMLInputElement;
    const modelIn = document.getElementById("input-model") as HTMLInputElement;
    const maxIn = document.getElementById("input-max-tokens") as HTMLInputElement;
    const visIn = document.getElementById("input-vision") as HTMLInputElement;

    const payload: Record<string, unknown> = {
      apiUrl: urlIn.value.trim(),
      model: modelIn.value.trim() || "Ling-3.3-flash",
      maxTokens: Number(maxIn.value) || 65536,
      supportsVision: visIn.checked,
    };
    if (keyIn.value.trim()) {
      payload.apiKey = keyIn.value.trim();
    }

    const res = await fetch("/api/connection", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (data.snapshot) {
      snapshot = data.snapshot;
      try {
        const prev = JSON.parse(localStorage.getItem(LOCAL_CONN_STORAGE_KEY) || "{}");
        localStorage.setItem(
          LOCAL_CONN_STORAGE_KEY,
          JSON.stringify({
            ...prev,
            apiUrl: payload.apiUrl,
            model: payload.model,
            maxTokens: payload.maxTokens,
            supportsVision: payload.supportsVision,
            ...(payload.apiKey ? { apiKey: payload.apiKey } : {}),
          })
        );
      } catch {}
      renderHeaderAndStages();
    }
    closeCleanly();
  });
}

function renderHeaderAndStages(): void {
  if (!snapshot) return;

  const connDot = document.getElementById("conn-dot")!;
  const connLabel = document.getElementById("conn-label")!;
  const readyConn = Boolean(snapshot.connection.apiUrl && snapshot.connection.apiKeyConfigured);
  connDot.classList.toggle("ok", readyConn);
  connLabel.textContent = readyConn
    ? `${snapshot.connection.model} (${snapshot.connection.apiKeyMasked})`
    : `${snapshot.connection.model} (Configure API)`;

  const modeSwitch = document.getElementById("mode-switch")!;
  const btnDemo = document.getElementById("btn-mode-demo")!;
  const btnLive = document.getElementById("btn-mode-live")!;
  modeSwitch.hidden = !snapshot.demoReplayAvailable;
  btnDemo.classList.toggle("active", snapshot.mode === "demo-replay");
  btnLive.classList.toggle("active", snapshot.mode === "live");

  const btnScratch = document.getElementById("btn-start-scratch") as HTMLButtonElement;
  const btnResume = document.getElementById("btn-resume") as HTMLButtonElement;
  const btnStop = document.getElementById("btn-stop") as HTMLButtonElement;

  btnStop.hidden = !snapshot.pipelineRunning;
  btnScratch.disabled = snapshot.pipelineRunning;
  const hasIncompleteLive =
    snapshot.mode === "live" &&
    !snapshot.pipelineRunning &&
    snapshot.stages.some((s) => s.turnCount > 0) &&
    snapshot.stages.some((s) => s.status !== "completed");
  btnResume.hidden = !hasIncompleteLive;

  const previewMeta = document.getElementById("preview-meta")!;
  previewMeta.textContent =
    snapshot.mode === "demo-replay"
      ? `Viewing bundled ${snapshot.connection.model} clean build`
      : snapshot.pipelineRunning
        ? "Synthesizing live 3D scene..."
        : "Live workspace ready";

  if (snapshot.previewVersion !== lastPreviewVersion && snapshot.previewReady) {
    lastPreviewVersion = snapshot.previewVersion;
    reloadPreviewIframe();
  }

  const stagesEl = document.getElementById("stages-list")!;
  stagesEl.innerHTML = snapshot.stages
    .map((st) => {
      const sel = st.id === selectedStageId ? "selected" : "";
      const badgeCls = st.status;
      const linesInfo = st.targetLines && st.targetLines > 28 ? `${st.targetLines} lines` : "blank stub";
      return `
        <button type="button" class="stage-card ${sel}" data-stage="${esc(st.id)}">
          <div class="stage-head">
            <span class="stage-title">${esc(st.title)}</span>
            <span class="stage-badge ${esc(badgeCls)}">${esc(STATUS_TEXT[st.status] || st.status)}</span>
          </div>
          <div class="stage-meta">
            <span>${esc(st.targetFile.replace("src/generated/", ""))} (${esc(linesInfo)})</span>
            <span>Turns: ${st.turnCount}/${st.maxTurns}</span>
          </div>
        </button>
      `;
    })
    .join("");

  for (const btn of Array.from(stagesEl.querySelectorAll<HTMLButtonElement>(".stage-card"))) {
    btn.addEventListener("click", () => {
      const next = btn.dataset.stage as StageAgentId;
      if (next && next !== selectedStageId) {
        selectedStageId = next;
        activeDelta = null;
        renderHeaderAndStages();
        void fetchStageSteps(selectedStageId);
        renderPromptsInspector();
      }
    });
  }

  renderTodosBar();
}

function renderTodosBar(): void {
  const bar = document.getElementById("todos-bar")!;
  const st = snapshot?.stages.find((s) => s.id === selectedStageId);
  if (!st || !st.todos || st.todos.length === 0) {
    bar.hidden = true;
    return;
  }
  bar.hidden = false;
  bar.innerHTML = st.todos
    .map((t) => {
      const mark = t.status === "completed" ? "[x]" : t.status === "in_progress" ? "[>]" : "[ ]";
      return `<div class="todo-item ${esc(t.status)}">${mark} ${esc(t.content)}</div>`;
    })
    .join("");
}

async function fetchStageSteps(stageId: StageAgentId): Promise<void> {
  const res = await fetch(`/api/stages/${encodeURIComponent(stageId)}/steps`);
  const data = await res.json();
  if (stageId !== selectedStageId) return;
  currentSteps = Array.isArray(data.steps) ? data.steps : [];
  renderTrajectorySteps();
}

function renderTrajectorySteps(): void {
  const container = document.getElementById("stream-steps")!;
  if (currentSteps.length === 0) {
    container.innerHTML = `<div class="step-card"><div class="step-text" style="color:var(--text-muted)">No steps recorded for this stage yet. Configure your API and click Build From Scratch to watch the agent plan, code, and visually verify this module.</div></div>`;
    return;
  }
  container.innerHTML = currentSteps
    .map((s) => {
      const errCls = s.isError ? "error" : "";
      const thinkingHtml = s.thinking
        ? `<div class="step-thinking">${esc(s.thinking)}</div>`
        : "";
      const shotsHtml =
        s.images && s.images.length > 0
          ? `<div class="step-shots">${s.images
              .map(
                (img) =>
                  `<a href="${esc(img.url)}" target="_blank" rel="noopener"><img src="${esc(img.url)}" alt="${esc(
                    img.label
                  )}" loading="lazy" /><span>${esc(img.label)}</span></a>`
              )
              .join("")}</div>`
          : "";
      return `
        <article class="step-card ${errCls}">
          <div class="step-header">
            <span class="step-role">${esc(s.title)}</span>
            <span>${esc(s.timestamp.slice(11, 19))}</span>
          </div>
          ${thinkingHtml}
          <div class="step-text">${esc(s.text)}</div>
          ${shotsHtml}
        </article>
      `;
    })
    .join("");

  const scroller = document.getElementById("stream-container")!;
  scroller.scrollTop = scroller.scrollHeight;
}

function renderLiveDelta(): void {
  const box = document.getElementById("live-delta-box")!;
  if (!activeDelta || activeDelta.agentId !== selectedStageId) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  box.innerHTML = `
    <div class="delta-label">Streaming Turn ${activeDelta.turn}...</div>
    ${activeDelta.thinking ? `<div class="step-thinking">${esc(activeDelta.thinking)}</div>` : ""}
    ${activeDelta.text ? `<div class="step-text">${esc(activeDelta.text)}</div>` : ""}
    ${activeDelta.toolDraft ? `<div class="step-thinking">${esc(activeDelta.toolDraft)}</div>` : ""}
  `;
  const scroller = document.getElementById("stream-container")!;
  scroller.scrollTop = scroller.scrollHeight;
}

function reloadPreviewIframe(): void {
  const iframe = document.getElementById("preview-iframe") as HTMLIFrameElement;
  iframe.src = `/live-preview/?v=${Date.now()}`;
}

async function loadWorkspaceFiles(): Promise<void> {
  const res = await fetch("/api/workspace-files");
  const data = await res.json();
  const files: Array<{ path: string; lines: number; generated: boolean }> = data.files || [];
  const listEl = document.getElementById("file-list")!;
  listEl.innerHTML = files
    .map((f) => {
      const act = f.path === selectedFilePath ? "active" : "";
      return `<button type="button" class="file-btn ${act}" data-path="${esc(f.path)}">
        <span>${esc(f.path.replace(/^src\//, ""))}</span>
        <span>${f.lines}L</span>
      </button>`;
    })
    .join("");

  for (const btn of Array.from(listEl.querySelectorAll<HTMLButtonElement>(".file-btn"))) {
    btn.addEventListener("click", () => {
      selectedFilePath = btn.dataset.path!;
      void loadWorkspaceFiles();
    });
  }

  const codeEl = document.getElementById("code-viewer")!;
  const fRes = await fetch(`/api/workspace-file?path=${encodeURIComponent(selectedFilePath)}`);
  codeEl.textContent = fRes.ok ? await fRes.text() : "Unable to load file.";
}

function renderPromptsInspector(): void {
  const viewer = document.getElementById("prompts-viewer")!;
  const st = snapshot?.stages.find((s) => s.id === selectedStageId);
  if (!st) return;

  const skillsHtml = st.skills
    .map(
      (sk) => `
      <div class="prompt-section">
        <h2>Workspace Skill: ${esc(sk.relPath)}</h2>
        <pre>${esc(sk.content)}</pre>
      </div>
    `
    )
    .join("");

  const toolsText = st.tools.map((t) => `- ${t.name} (${t.category}): ${t.description}`).join("\n");

  viewer.innerHTML = `
    <div class="prompt-section">
      <h2>System Prompt (${esc(st.id)})</h2>
      <pre>${esc(st.systemPromptPreview)}</pre>
    </div>
    <div class="prompt-section">
      <h2>Stage Task Prompt</h2>
      <pre>${esc(st.taskPrompt)}</pre>
    </div>
    <div class="prompt-section">
      <h2>Agent Tool Set (${st.tools.length} tools)</h2>
      <pre>${esc(toolsText)}</pre>
    </div>
    ${skillsHtml}
  `;
}

function setupControls(): void {
  document.getElementById("btn-reload-preview")!.addEventListener("click", reloadPreviewIframe);

  document.getElementById("btn-mode-demo")!.addEventListener("click", async () => {
    const res = await fetch("/api/mode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "demo-replay" }),
    });
    const data = await res.json();
    if (data.snapshot) {
      snapshot = data.snapshot;
      renderHeaderAndStages();
      void fetchStageSteps(selectedStageId);
    }
  });

  document.getElementById("btn-mode-live")!.addEventListener("click", async () => {
    const res = await fetch("/api/mode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "live" }),
    });
    const data = await res.json();
    if (data.snapshot) {
      snapshot = data.snapshot;
      renderHeaderAndStages();
      void fetchStageSteps(selectedStageId);
    }
  });

  document.getElementById("btn-start-scratch")!.addEventListener("click", async () => {
    if (!snapshot?.connection.apiUrl || !snapshot?.connection.apiKeyConfigured) {
      openApiDialog("Enter your OpenAI-compatible API Base URL and API Key to build from scratch.");
      return;
    }
    const res = await fetch("/api/pipeline/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ resetFirst: true }),
    });
    if (!res.ok) {
      const err = await res.json();
      openApiDialog(err.error || "Unable to start pipeline.");
    } else {
      selectedStageId = "world-environment-artist";
      currentSteps = [];
      renderTrajectorySteps();
    }
  });

  document.getElementById("btn-resume")!.addEventListener("click", async () => {
    if (!snapshot?.connection.apiUrl || !snapshot?.connection.apiKeyConfigured) {
      openApiDialog("Enter your API Base URL and API Key first.");
      return;
    }
    await fetch("/api/pipeline/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ resetFirst: false }),
    });
  });

  document.getElementById("btn-stop")!.addEventListener("click", async () => {
    await fetch("/api/pipeline/stop", { method: "POST" });
  });

  document.getElementById("steer-form")!.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    if (!snapshot?.connection.apiUrl || !snapshot?.connection.apiKeyConfigured) {
      openApiDialog("Enter your API Base URL and API Key before running or steering a stage.");
      return;
    }
    const input = document.getElementById("steer-input") as HTMLInputElement;
    const prompt = input.value.trim();
    input.value = "";
    await fetch(`/api/stages/${encodeURIComponent(selectedStageId)}/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: prompt || undefined }),
    });
  });
}

function connectWebSocket(): void {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws`);
  ws.addEventListener("message", (ev) => {
    const msg = JSON.parse(String(ev.data));
    if (msg.type === "snapshot") {
      snapshot = msg.snapshot;
      // Auto-follow whichever stage is currently running during live pipeline execution
      const runningStage = snapshot?.stages.find((s) => s.status === "running" || s.status === "verifying");
      if (runningStage && runningStage.id !== selectedStageId && snapshot?.pipelineRunning) {
        selectedStageId = runningStage.id;
        void fetchStageSteps(selectedStageId);
      }
      renderHeaderAndStages();
    } else if (msg.type === "stage_step") {
      if (msg.agentId === selectedStageId) {
        const idx = currentSteps.findIndex((s) => s.id === msg.step.id);
        if (idx >= 0) currentSteps[idx] = msg.step;
        else currentSteps.push(msg.step);
        renderTrajectorySteps();
      }
    } else if (msg.type === "live_delta") {
      activeDelta = msg.delta;
      renderLiveDelta();
    } else if (msg.type === "preview_updated") {
      reloadPreviewIframe();
    }
  });
  ws.addEventListener("close", () => {
    setTimeout(connectWebSocket, 1500);
  });
}

async function init(): Promise<void> {
  setupPopoverHintFallback();
  setupAccessibleTabs();
  setupApiDialog();
  setupControls();
  await restoreSavedBrowserConnection();

  const res = await fetch("/api/state");
  snapshot = await res.json();
  renderHeaderAndStages();
  renderPromptsInspector();
  await fetchStageSteps(selectedStageId);
  connectWebSocket();
}

void init();
