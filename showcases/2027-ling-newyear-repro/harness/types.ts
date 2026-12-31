export type StageAgentId =
  | "world-environment-artist"
  | "winter-village-architect"
  | "oriental-watertown-architect"
  | "cinematic-camera-director"
  | "procedural-audio-composer";

export type StageRunStatus =
  | "queued"
  | "ready"
  | "running"
  | "verifying"
  | "completed"
  | "stopped"
  | "failed";

export interface RuntimeConnectionConfig {
  apiUrl: string;
  apiKeyConfigured: boolean;
  apiKeyMasked: string;
  model: string;
  maxTokens: number;
  supportsVision: boolean;
}

export interface AgentSkillSummary {
  name: string;
  description: string;
  relPath: string;
  content: string;
}

export interface AgentToolSchemaSummary {
  name: string;
  description: string;
  category: "coding" | "planning" | "verification";
}

export interface StageRoleSpec {
  id: StageAgentId;
  order: number;
  title: string;
  subtitle: string;
  targetFile: string;
  writablePaths: string[];
  skillNames: string[];
  maxTurns: number;
  systemSections: Array<{ id: string; title: string; content: string }>;
  taskPrompt: string;
}

export interface TrajectoryImageRef {
  label: string;
  url: string;
}

export interface TrajectoryToolCallItem {
  id: string;
  name: string;
  argsPreview: string;
}

export interface TrajectoryStepItem {
  id: string;
  agentId: StageAgentId;
  turn: number;
  timestamp: string;
  role: "user" | "assistant" | "tool" | "system";
  title: string;
  thinking?: string;
  text: string;
  toolCalls?: TrajectoryToolCallItem[];
  images?: TrajectoryImageRef[];
  isError?: boolean;
}

export interface LiveStreamDelta {
  agentId: StageAgentId;
  turn: number;
  thinking: string;
  text: string;
  toolDraft: string;
}

export interface VerificationSnapshot {
  passed: boolean;
  checkedAt: string;
  summary: string;
  metrics: Record<string, unknown>;
  screenshots: TrajectoryImageRef[];
}

export interface StagePublicState {
  id: StageAgentId;
  order: number;
  title: string;
  subtitle: string;
  targetFile: string;
  targetSha256?: string;
  targetLines?: number;
  status: StageRunStatus;
  statusNote?: string;
  turnCount: number;
  maxTurns: number;
  stepCount: number;
  todos: Array<{ content: string; status: "pending" | "in_progress" | "completed"; activeForm?: string }>;
  latestVerification?: VerificationSnapshot;
  skills: AgentSkillSummary[];
  tools: AgentToolSchemaSummary[];
  systemPromptPreview: string;
  taskPrompt: string;
}

export interface StudioBoardSnapshot {
  mode: "live" | "demo-replay";
  demoReplayAvailable: boolean;
  pipelineRunning: boolean;
  previewReady: boolean;
  previewVersion: number;
  headlessBrowserAvailable: boolean;
  connection: RuntimeConnectionConfig;
  stages: StagePublicState[];
  updatedAt: string;
}
