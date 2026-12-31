# New Year 3D Grand Tour (2026 -> 2027)

[English](#english) | [简体中文](#简体中文)

![Final 3D Grand Tour 3x3 Showcase](docs/final-showcase-3x3.jpg)

---

## English

An open-source Three.js New Year (`2026 -> 2027`) 3D tour demo showing how a model (default `Ling-3.3-flash`) can build a complete 3D scene step by step from plain-English prompts.

Enter an OpenAI-compatible API URL, API Key, and model name to watch the model write a 46-second 3D New Year scene in five steps from empty source files.

A pre-recorded `Ling-3.3-flash` run is included in `demo-replay/`, so you can preview the 3D scene and each build step right away without an API key.

![Synthesis Studio Workbench](docs/studio-workbench.jpg)

### Quick Start

Requires Node.js 22 or newer. If Chrome, Chromium, or Edge is installed locally, the runner automatically captures 3D screenshots during each step so the model can check its own output.

```bash
npm install
npm start
```

Open `http://127.0.0.1:5295` in your browser:

- Without an API key, play the bundled demo right away: inspect each build step on the left, and drag the timeline or orbit the 3D view with your mouse on the right.
- Click `Ling-3.3-flash (Configure API)`, enter your `API Base URL`, `API Key`, and `Model` (default `Ling-3.3-flash`), then click `Build From Scratch` to run from empty files (your API key stays in local memory only and is never written to files).

![API Configuration Modal](docs/studio-api-modal.jpg)

### How It Works

The task is split into five TypeScript files under `harness/workspace-seed/src/generated/`. Each file starts as an empty function stub; using the bundled CC0 3D props and plain-English guides, the model writes each part in order:

- `environmentAndSky.ts` builds the snow-mountain lake valley terrain, aurora night sky, rippled lake reflections, and New Year fireworks.
- `winterVillage.ts` builds the opening `2026` study desk, wooden window, snowy cobblestone street, clock tower, and roadside golden bell.
- `orientalWaterTown.ts` builds the waterside stone terrace, plum blossom trees, stone arch bridges, five-story Leifeng Pagoda, and lakeside steam train.
- `cameraChoreography.ts` creates the continuous 46-second camera flight from the indoor desk out across the lake valley.
- `stereoSoundtrack.ts` generates two-channel background music that follows the camera tour.

The top 3x3 image shows the scene after a few rounds of follow-up refinement; the 3x3 image below shows a single default run bundled in `demo-replay/`:

![Zero-Spoiler Clean Replay 3x3](docs/clean-repro-3x3.jpg)

### Notes on Running Live

- A full five-step build writes roughly 7,000 to 8,000 lines of Three.js code with multiple compile and screenshot checks along the way, so an end-to-end run typically takes 30 to 50 minutes depending on API throughput and rate limits.
- Model generation is stochastic: terrain shapes, building proportions, lighting, and camera framing vary from run to run, and a single pass may still leave minor clipping, scale, or lighting quirks rather than matching the reference frames on the first try.
- The top 3x3 showcase was not produced in a single pass; after the initial build finished, we sent a few rounds of follow-up instructions to fix visual issues spotted in the frames. When running it yourself, you can use the input box at the bottom left to ask any step for targeted fixes or re-run an individual step.

### CLI Commands

```bash
# Check empty starter files and local setup
npm run verify:seed

# Run all 5 build steps from the command line (set OPENAI_BASE_URL and OPENAI_API_KEY)
npm run synthesize:headless -- --reset

# Record the generated scene as a 1080p 60fps MP4 video (requires ffmpeg)
npm run record:mp4
```

### Third-Party Assets

Pre-staged 3D models, PBR textures, and HDRIs in `public/assets/` come from Poly Haven (`CC0 1.0`), listed in [THIRD_PARTY_ASSETS.md](THIRD_PARTY_ASSETS.md).

---

## 简体中文

这是一个用 Three.js 制作 `2026 -> 2027` 跨年 3D 巡游短片的开源示例，用来展示模型（默认 `Ling-3.3-flash`）按自然语言要求逐步写出完整 3D 场景的效果。

填入兼容 OpenAI 格式的接口地址、API Key 和模型名称，就可以在浏览器里看着模型从空白代码文件开始，分 5 步写出一段 46 秒的 3D 跨年巡游场景。

仓库内置了一份 `Ling-3.3-flash` 的生成记录（`demo-replay/`），不填 Key 也能直接打开网页看 3D 画面和每一步的生成过程。

### 快速启动

需要 Node.js 22 或更高版本。如果本机装有 Chrome、Chromium 或 Edge，运行过程中会自动截取 3D 画面供模型检查效果。

```bash
npm install
npm start
```

浏览器打开 `http://127.0.0.1:5295`：

- 不填 Key 时可直接播放内置示例，左侧查看每一步的生成记录，右侧拖动进度条或用鼠标旋转视角。
- 点击右上角 `Ling-3.3-flash (Configure API)`，填入接口地址、API Key 和模型名（默认 `Ling-3.3-flash`，API Key 只保存在本地内存里，不会写入文件），再点 `Build From Scratch` 即可从头运行。

### 生成步骤

整个任务按顺序拆成 5 个代码文件（位于 `harness/workspace-seed/src/generated/`）。初始文件只留了空的函数入口，仓库提供基础 3D 摆件素材和文字说明，由模型依次写出各个部分：

- `environmentAndSky.ts` 生成雪山湖谷地形、极光夜空、湖面倒影和跨年烟花。
- `winterVillage.ts` 生成开场 `2026` 书桌、木窗、雪地石板街、钟楼和路边金钟。
- `orientalWaterTown.ts` 生成水边石台、梅花、石拱桥、五层古塔和跨湖小火车。
- `cameraChoreography.ts` 生成从书桌穿出窗外飞向湖山全景的 46 秒连续镜头路线。
- `stereoSoundtrack.ts` 生成随镜头推进变化的双声道背景音乐。

顶部首图是经过几轮对话微调后的最终画面九分图；英文区下方的九分图是模型按默认提示词单次跑完的画面（对应仓库内置的 `demo-replay/`）。

### 运行与效果说明

- 从头跑完 5 个步骤大约要生成七八千行 Three.js 代码，期间会多次编译并截取画面检查，完整跑一轮通常需要 30 到 50 分钟（视接口速度和限流情况而定）。
- 模型输出带有随机性，每次重新生成的地形细节、建筑造型、灯光和镜头角度都会有差异，单次运行不一定一步到位，局部可能会出现穿模、比例不匀或明暗偏差。
- 顶部首图的最终画面并不是一次生成的，而是在首轮跑通后，根据画面里的具体问题又向对应步骤补充了几轮修改指令调整出来的。如果你自己跑完一轮觉得某处不够理想，也可以直接在页面左下角输入框里给对应步骤发修改意见，或者单独重跑该步骤。

### 命令行工具

```bash
# 检查初始空文件和运行环境
npm run verify:seed

# 在命令行从头运行全部 5 个生成步骤（需配置 OPENAI_BASE_URL 与 OPENAI_API_KEY）
npm run synthesize:headless -- --reset

# 将生成的场景录制成 1080p 60fps MP4 视频（需安装 ffmpeg）
npm run record:mp4
```

### 第三方素材说明

`public/assets/` 下的预置三维模型、PBR 贴图与环境贴图源自 Poly Haven（`CC0 1.0` 公共领域授权），详见 [THIRD_PARTY_ASSETS.md](THIRD_PARTY_ASSETS.md)。
