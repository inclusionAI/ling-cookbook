import fs from "node:fs";
import path from "node:path";
import type { AgentSkillSummary, StageAgentId, StageRoleSpec } from "./types.ts";

const SHARED_WORKSPACE_BRIEF = [
  "Workspace layout:",
  "- `ASSETS_GUIDE.md`: inventory of pre-staged CC0 `.glb` models, 1K `.hdr` environment maps, 1K PBR ground/water `.jpg` textures, and the brand firework silhouette.",
  "- `src/contracts/tourContract.ts` (read-only): shared module interfaces, 46.0-second duration constant, and neighborhood site plan (`SITE_PLAN`).",
  "- `src/contracts/lingLogoPoints.ts` (read-only): normalized point cloud for the brand firework.",
  "- `src/host/assetLoader.ts` & `src/host/main.ts` (read-only): Three.js WebGL host and pre-staged asset loader.",
  "- `src/generated/{environmentAndSky,winterVillage,orientalWaterTown,cameraChoreography,stereoSoundtrack}.ts`: the five progressive synthesis modules.",
  "",
  "Available tools:",
  "- Standard coding tools: `read` (reads text files and displays PNG/JPG images multimodally), `write`, `edit`, `bash`.",
  "- Planning & checklist tools: `EnterPlanMode`, `ExitPlanMode`, `TodoWrite`.",
  "- Verification & completion tools: `build_and_verify` (runs TypeScript + Vite build and captures headless WebGL inspection frames + objective scene telemetry) and `complete_stage`.",
  "",
  "Working rhythm:",
  "- Start with `EnterPlanMode` to read your `.pi/skills/*/SKILL.md`, `ASSETS_GUIDE.md`, and `src/contracts/tourContract.ts`.",
  "- Outline a concise modular design and exit plan mode via `ExitPlanMode`, then track 3 to 5 clear milestones using `TodoWrite`.",
  "- Write clean, well-structured TypeScript (using helper functions and `THREE.InstancedMesh` where appropriate), run `build_and_verify` to inspect the rendered WebGL frames and diagnostics, refine any visual or structural defect you spot in the screenshots, mark your todos completed, and finish by calling `complete_stage`.",
].join("\n");

export const STAGE_ROLES: StageRoleSpec[] = [
  {
    id: "world-environment-artist",
    order: 1,
    title: "Stage 1: Alpine Valley, Rippled Lake & Fireworks",
    subtitle: "Generates continuous mountain-lake terrain heightfield, nocturnal PBR/AO pipeline, rippled moonlit lake, and New Year fireworks.",
    targetFile: "src/generated/environmentAndSky.ts",
    writablePaths: ["src/generated/environmentAndSky.ts"],
    skillNames: ["world-terrain-water-and-fireworks"],
    maxTurns: 44,
    systemSections: [
      {
        id: "mission",
        title: "Role & Creative Goal",
        content: [
          "You are the World Environment, Water & Pyrotechnics Artist (`world-environment-artist`), authoring `src/generated/environmentAndSky.ts`.",
          "Design and export `queryTerrainHeight(x, z)` matching `SITE_PLAN` in `src/contracts/tourContract.ts`, and implement `createEnvironmentAndSky(ctx)` delivering the triplanar PBR snow-and-rock mountain valley, seamless aurora starfield sky, 3D full moon, softly rippled lake reflection (`Moon in the Water`) with snow-kissed shoreline boulders, nocturnal shadow + ambient-occlusion + selective-bloom post-processing, the oblique 3D brand emblem firework, and multi-layered `2026 -> 2027` finale fireworks.",
        ].join("\n"),
      },
      {
        id: "workspace_guide",
        title: "Workspace & Verification",
        content: SHARED_WORKSPACE_BRIEF,
      },
    ],
    taskPrompt:
      "Begin with `EnterPlanMode` to read `.pi/skills/world-terrain-water-and-fireworks/SKILL.md`, `ASSETS_GUIDE.md`, `src/contracts/tourContract.ts`, and inspect `public/assets/brand/ling-logo-original.png` with `read`. Exit plan mode with a clear plan, track milestones via `TodoWrite`, implement `src/generated/environmentAndSky.ts` (exporting both `queryTerrainHeight` and `createEnvironmentAndSky`), visually inspect the rendered valley, moonlit water, and fireworks via `build_and_verify`, refine any visual issues, and call `complete_stage`.",
  },
  {
    id: "winter-village-architect",
    order: 2,
    title: "Stage 2: Cozy 2026 Study & Aurora Winter Street",
    subtitle: "Builds the candle-lit desk close-up, Z-fighting-free casement window, cobblestone snow street, pines, clock tower, and swinging golden bell.",
    targetFile: "src/generated/winterVillage.ts",
    writablePaths: ["src/generated/winterVillage.ts"],
    skillNames: ["procedural-festival-architecture"],
    maxTurns: 44,
    systemSections: [
      {
        id: "mission",
        title: "Role & Creative Goal",
        content: [
          "You are the Winter Study & Village Architect (`winter-village-architect`), authoring `src/generated/winterVillage.ts`.",
          "Import `queryTerrainHeight` from `./environmentAndSky.ts` and `SITE_PLAN` from `../contracts/tourContract.ts`.",
          "Build the warm candle-lit opening study (`2026` desk centerpiece, pre-staged CC0 tabletop props without coplanar plate slicing, indoor alarm clock synchronized with the outdoor clock tower just before midnight, non-overlapping interior/exterior window moldings with an unobstructed outward view, and a warm two-story cabin wing behind the study room so the cabin complex reads clearly in wide shots) together with the descending cobblestone winter street, timber chalets, snow-laden pine trees, four-dial stone clock tower, and damped-pendulum roadside golden bell.",
        ].join("\n"),
      },
      {
        id: "workspace_guide",
        title: "Workspace & Verification",
        content: SHARED_WORKSPACE_BRIEF,
      },
    ],
    taskPrompt:
      "Start with `EnterPlanMode` to read `.pi/skills/procedural-festival-architecture/SKILL.md`, `ASSETS_GUIDE.md`, `src/contracts/tourContract.ts`, and check `queryTerrainHeight` in `src/generated/environmentAndSky.ts`. Exit plan mode, track tasks with `TodoWrite`, implement `src/generated/winterVillage.ts`, run `build_and_verify` to inspect the desk close-up, window framing, and winter street screenshots, fix any coplanar overlap or floating geometry, and call `complete_stage`.",
  },
  {
    id: "oriental-watertown-architect",
    order: 3,
    title: "Stage 3: Jiangnan Canal, Leifeng Pagoda & Steam Viaduct",
    subtitle: "Builds the open bluestone terrace, plum trees, arch bridges, five-story octagonal pagoda, Three Pools, and mountain-tunnel railway viaduct.",
    targetFile: "src/generated/orientalWaterTown.ts",
    writablePaths: ["src/generated/orientalWaterTown.ts"],
    skillNames: ["procedural-festival-architecture"],
    maxTurns: 46,
    systemSections: [
      {
        id: "mission",
        title: "Role & Creative Goal",
        content: [
          "You are the Jiangnan Water-Town & Railway Viaduct Architect (`oriental-watertown-architect`), authoring `src/generated/orientalWaterTown.ts`.",
          "Import `queryTerrainHeight` from `./environmentAndSky.ts` and `SITE_PLAN` from `../contracts/tourContract.ts`.",
          "Build the open Jiangnan bluestone waterside terrace (no overhead crossbeam gate), blossoming winter plum trees, grounded hollow stone arch bridges with golden molten-iron spark fountains, luminous koi and sky lanterns, the five-story octagonal Hangzhou Leifeng Pagoda (with full-depth grounded stone quay stairs, inset octagonal balustrades, wall-embedded glazed-tile eaves supported by bracket cornices, and a closed top finial roof), well-proportioned Three Pools water lanterns, and the curved multi-arch stone viaduct sweeping smoothly at both ends into stone mountain tunnel portals with an animated multi-carriage train puffing a soft chimney steam plume.",
        ].join("\n"),
      },
      {
        id: "workspace_guide",
        title: "Workspace & Verification",
        content: SHARED_WORKSPACE_BRIEF,
      },
    ],
    taskPrompt:
      "Use `EnterPlanMode` first to read `.pi/skills/procedural-festival-architecture/SKILL.md`, `ASSETS_GUIDE.md`, `src/contracts/tourContract.ts`, and `queryTerrainHeight` in `src/generated/environmentAndSky.ts`. Exit plan mode, track milestones with `TodoWrite`, implement `src/generated/orientalWaterTown.ts`, inspect the waterside terrace, five-story pagoda, and viaduct train screenshots via `build_and_verify`, resolve any floating steps, eave gaps, or ungrounded bridge ends, and call `complete_stage`.",
  },
  {
    id: "cinematic-camera-director",
    order: 4,
    title: "Stage 4: 46s Smooth One-Shot Camera & Starlight Guide",
    subtitle: "Directs the continuous zero-jerk 46-second flight from the 2026 study desk out into the 2027 lake-and-mountain finale.",
    targetFile: "src/generated/cameraChoreography.ts",
    writablePaths: ["src/generated/cameraChoreography.ts"],
    skillNames: ["smooth-one-shot-camera-direction"],
    maxTurns: 40,
    systemSections: [
      {
        id: "mission",
        title: "Role & Creative Goal",
        content: [
          "You are the Cinematic Single-Take Camera Director (`cinematic-camera-director`), authoring `src/generated/cameraChoreography.ts`.",
          "The complete 3D valley, winter study and cobblestone street, and Jiangnan canal, pagoda, and viaduct train are now assembled in the workspace.",
          "Choreograph a continuous, silky-smooth 46.0-second single-take camera flight (`createCameraChoreography`) with zero 60fps acceleration spikes or collisions, accompanied by an abstract luminous starlight orb guide (kept clear of the clock tower dial) and subtle foreground parallax snowflakes along the outdoor flight corridor.",
        ].join("\n"),
      },
      {
        id: "workspace_guide",
        title: "Workspace & Verification",
        content: [
          SHARED_WORKSPACE_BRIEF,
          "- Tip: rely on `src/contracts/tourContract.ts` (`SITE_PLAN`) and the 10-frame storyboard returned by `build_and_verify` rather than reading thousands of lines of sibling scene files.",
        ].join("\n"),
      },
    ],
    taskPrompt:
      "Start with `EnterPlanMode` to read `.pi/skills/smooth-one-shot-camera-direction/SKILL.md` and `src/contracts/tourContract.ts`. Exit plan mode with a concise choreography plan, track milestones via `TodoWrite`, implement `src/generated/cameraChoreography.ts`, inspect the 10-frame storyboard and 60fps motion smoothness / obstacle clearance diagnostics returned by `build_and_verify`, refine framing or smoothness if needed, and call `complete_stage`.",
  },
  {
    id: "procedural-audio-composer",
    order: 5,
    title: "Stage 5: 48kHz Stereo Procedural Score",
    subtitle: "Synthesizes a two-channel procedural soundtrack synchronized to the six narrative acts and New Year midnight bells.",
    targetFile: "src/generated/stereoSoundtrack.ts",
    writablePaths: ["src/generated/stereoSoundtrack.ts"],
    skillNames: ["procedural-stereo-score"],
    maxTurns: 30,
    systemSections: [
      {
        id: "mission",
        title: "Role & Creative Goal",
        content: [
          "You are the Procedural Stereo Soundtrack Composer (`procedural-audio-composer`), authoring `src/generated/stereoSoundtrack.ts`.",
          "Implement `synthesizeStereoScore(durationSec, sampleRate)` returning deterministic 48kHz stereo `Float32Array` channels synchronized to the 46.0-second New Year tour—evolving from intimate study clock ticks and music box through the street golden bell chime, Jiangnan plucked strings and spark crackles, viaduct train pulse and brand firework chord, into midnight bronze bell tolls and a warm 2027 finale sustain.",
        ].join("\n"),
      },
      {
        id: "workspace_guide",
        title: "Workspace & Verification",
        content: SHARED_WORKSPACE_BRIEF,
      },
    ],
    taskPrompt:
      "Use `EnterPlanMode` to read `.pi/skills/procedural-stereo-score/SKILL.md` and `src/contracts/tourContract.ts`. Exit plan mode, track steps via `TodoWrite`, implement `src/generated/stereoSoundtrack.ts`, run `build_and_verify` to confirm healthy stereo loudness (`maxDb`, `meanDb`, stereo width) and clean tour assembly, and call `complete_stage`.",
  },
];

export function getStageRole(id: StageAgentId): StageRoleSpec {
  const found = STAGE_ROLES.find((s) => s.id === id);
  if (!found) throw new Error(`Unknown stage agent: ${id}`);
  return found;
}

export function loadSkillsForStage(skillsRoot: string, role: StageRoleSpec): AgentSkillSummary[] {
  const list: AgentSkillSummary[] = [];
  for (const name of role.skillNames) {
    const abs = path.join(skillsRoot, name, "SKILL.md");
    if (!fs.existsSync(abs)) continue;
    const content = fs.readFileSync(abs, "utf8");
    const desc = /^description:\s*(.+)$/m.exec(content)?.[1]?.trim() || name;
    list.push({
      name,
      description: desc,
      relPath: `.pi/skills/${name}/SKILL.md`,
      content,
    });
  }
  return list;
}
