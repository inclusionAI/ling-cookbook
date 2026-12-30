---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.5
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---
##### Copyright 2026 Ant Group.

Licensed under the MIT License (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://opensource.org/licenses/MIT

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

+++

# Ming-Image-0.2-Design on Apple Silicon Mac (MLX) Deployment Guide

<table align="left">
  <td>
    <a target="_blank" href="https://www.ant-ling.com/"><img src="https://img.shields.io/badge/Official_Website-ant--ling.com-6366f1?style=flat-square" alt="Website" /></a>
  </td>
  <td>
    <a target="_blank" href="https://github.com/inclusionAI/ling-cookbook"><img src="https://img.shields.io/badge/GitHub-Ling_Cookbook-181717?style=flat-square&logo=github" alt="GitHub" /></a>
  </td>
  <td>
    <a target="_blank" href="https://huggingface.co/inclusionAI"><img src="https://img.shields.io/badge/Hugging_Face-inclusionAI-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face" /></a>
  </td>
  <td>
    <a target="_blank" href="https://www.modelscope.cn/organization/inclusionAI"><img src="https://img.shields.io/badge/ModelScope-inclusionAI-624AFF?style=flat-square&logo=modelscope" alt="ModelScope" /></a>
  </td>
  <td>
    <a target="_blank" href="https://x.com/AntLingAGI"><img src="https://img.shields.io/badge/X-@AntLingAGI-000000?style=flat-square&logo=x" alt="X" /></a>
  </td>
  <td>
    <a target="_blank" href="https://discord.com/invite/GNaQc8WC5T"><img src="https://img.shields.io/badge/Discord-Ling_Community-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord" /></a>
  </td>
</table>

<br><br>

Ming-Image-0.2-Design is an open-source visual design image generation model (MIT License). It combines an approximately 17.0B Mixture-of-Experts (MoE) vision-language encoder (~0.79B active parameters per token), a 1.3B conditioning bridge, a 6.15B diffusion backbone, and a 4-channel transparent VAE (RGBA VAE). It supports Chinese and English typography, native transparent-background RGBA output, single- and multi-reference image editing, and high-resolution generation up to the 2048 tier.

This guide shows how to run Ming-Image-0.2-Design on Apple Silicon Mac using a pure Python MLX stack (inference runner from the open-source [Phosphene](https://github.com/mrbizarro/Phosphene) project, using 8-bit language encoder weights with a full-precision BF16 diffusion backbone, with no PyTorch or Transformers dependency).

- To deploy the companion single-image multi-layer decomposition model, see the [Ming-Image-0.2-Design-Layer on Apple Silicon Mac (MLX) Deployment Guide](../ming-image-0.2-design-layer/mac-mlx-ming-image-0-2-design-layer.ipynb) (both models share 16.11 GiB of byte-identical 8-bit language encoder shards).
- Once deployed, see the [Ming-Image-0.2-Design Usage & Prompting Guide](../../model-usage/ming-image-0.2-design/ming-image-0-2-design.ipynb) for structured JSON layouts, transparent-background editing rules, reference consistency, and troubleshooting patterns.

---

### Hardware & Memory Mode Matrix

The local MLX weights consist of 20 pinned files (including the vision tower and RGBA VAE encoder required for image editing), totaling about 32 GiB on disk. Select the loading strategy with `--low-memory` according to your Mac unified memory capacity:

| Memory Mode Flag | Weight Loading Strategy | Measured Peak Memory (1024 Tier) | Recommended Unified Memory | Target Mac Hardware |
| :--- | :--- | :--- | :--- | :--- |
| `--low-memory llm` | Unloads language encoder after prompt encoding; keeps diffusion backbone resident | 12.15 – 12.24 GiB | ≥ 24 GB | MacBook Pro 24 GB / 36 GB / 48 GB+ |
| `--low-memory full` | Streams both language encoder and diffusion backbone layer by layer | 4.23 GiB (2.20 GiB during denoising) | ≥ 16 GB | MacBook Air / Pro 16 GB |

Note: The 4.23 GiB peak for `--low-memory full` was measured on a 48 GB Apple M5 Pro with streaming enabled; long-running stress testing on a physical 16 GB Mac has not yet been conducted. Avoid `--low-memory off` (see Step 4 benchmarks).

> [!TIP]
> Environment requirements:
> - macOS on Apple Silicon, Python 3.12, `mlx >= 0.32`;
> - At least 35 GiB of free disk space (about 51 GiB combined if you also deploy Ming-Image-0.2-Design-Layer with shared language shards);
> - Use `uv` to create an isolated virtual environment and avoid polluting the system Python.

+++

### Step 1: Set Up Python Virtual Environment and Fetch Runner Code

Create an isolated Python 3.12 virtual environment, install the 5 dependencies required for pure Python MLX inference, and clone the runner repository:

```{code-cell}
# Purpose: Install uv (if missing), create an isolated Python 3.12 environment, install MLX dependencies, and clone Phosphene
# Focus: PyTorch and Transformers are not needed; only mlx, pillow, numpy, safetensors, and tokenizers are installed
!brew install uv 2>/dev/null || pip3 install -U uv
!uv venv --python 3.12 .venv
!source .venv/bin/activate && uv pip install -U mlx pillow numpy safetensors tokenizers
!git clone --depth 1 https://github.com/mrbizarro/Phosphene.git ./Phosphene
```

Verify the MLX version and confirm that the runner module imports cleanly:

```{code-cell}
# Purpose: Verify the MLX version and confirm that the ming_image runner imports cleanly
# Focus: Confirm the terminal prints the MLX version with no missing dependency errors
!PYTHONPATH=./Phosphene/scripts .venv/bin/python -c "import importlib.metadata, ming_image.run; print('mlx:', importlib.metadata.version('mlx'), '| runner ok')"
```

Typical terminal output:

```text
mlx: 0.32.2 | runner ok
```

+++

### Step 2: Download Weights and Verify SHA-256

The weights total about 32 GiB (18 base files from `amarck/Ming-Image-0.2-Design-MLX`, plus `vision.safetensors` and `vae_encoder.safetensors` extracted from upstream `inclusionAI/Ming-Image-0.2-Design`). This download may take several minutes. Please be patient.

Run the bundled fetcher to download all 20 files and verify each SHA-256 digest automatically (supports resuming after interruption):

```{code-cell}
# Purpose: Download all 20 Ming-Image-0.2-Design MLX weight files and verify SHA-256 checksums
# Focus: ~32 GiB total; re-run the same command to resume if interrupted
!PYTHONPATH=./Phosphene/scripts .venv/bin/python -m ming_image.fetch \
  --dir ./models/Ming-Image-0.2-Design-MLX
```

If Hugging Face access is slow on your network, point your mirror environment variable first, fetch the 20 files into `./models/Ming-Image-0.2-Design-MLX`, and run `--check` to verify all SHA-256 hashes without re-downloading:

```{code-cell}
# Purpose: Run full SHA-256 verification only without re-downloading
# Focus: Confirm "verified" output and exit code 0 for all 20 weight files
!PYTHONPATH=./Phosphene/scripts .venv/bin/python -m ming_image.fetch \
  --dir ./models/Ming-Image-0.2-Design-MLX \
  --check
```

Typical terminal output:

```text
[ming-image] verified ./models/Ming-Image-0.2-Design-MLX
```

+++

### Step 3: Verify Core Capabilities and Preview Outputs

The four checks below verify text-to-image typography, native transparent RGBA output, 2048 high-resolution bilingual packaging, and reference-based image editing. Commands default to `--low-memory llm` (for 24 GB+ Macs), except Step 3.1 which demonstrates `--low-memory full`; on 16 GB Unified Memory Macs, switch `--low-memory llm` to `--low-memory full` in all commands.

#### Step 3.1: 1024-Tier Multi-Depth Poster Generation (Text-to-Image)

This test generates a 3:4 portrait independent bookstore event poster (`864×1152`) combining foreground objects (emerald brass desk lamp, open art book, spectacles), a midground reader, distant bookshelves with a sunset arched window, and bilingual/CJK serif typography (headline "秋夜书店漫游", subtitle "周五晚七点 · 南山旧书店" with thin horizontal rules, and red seal "夜读"):

```{code-cell}
# Purpose: Verify 1024-tier (3:4, 864x1152) multi-depth poster generation with serif Chinese typography
# Focus: Check per-stage timing, peak memory, text stroke integrity, and foreground/midground/background depth separation
!mkdir -p ./outputs/design_demo
!PYTHONPATH=./Phosphene/scripts .venv/bin/python -m ming_image.run \
  --model ./models/Ming-Image-0.2-Design-MLX \
  --prompt "一张精致写实水彩插画风格的中文独立书店活动海报，竖版 3:4 构图。画面最上方保留干净的暖米白色留白标题区：顶部居中为端正黑色宋体大标题「秋夜书店漫游」，下方配小号副标题「周五晚七点 · 南山旧书店」和两侧极细水平横线。主体画面呈现层次丰富的书店纵深空间：近景木质阅览桌一角摆放着一盏复古祖母绿灯罩黄铜台灯、摊开的精装画册与一副圆框眼镜；中景是一位身穿燕麦色针织开衫的年轻读者安静站在过道旁低头翻阅精装书（侧身清晰，不与前景台灯重叠遮挡脸部）；远景是通顶深木色书架、温暖吊灯与尽头洒落金色夕阳的拱形木窗。画面最下方留白处有一枚小巧朱红圆形印章，内有白色宋体「夜读」二字。" \
  --tier standard --aspect 3:4 --steps 12 --seed 42 \
  --low-memory full \
  --out ./outputs/design_demo/01_poster_zh_1024.png \
  --metrics ./outputs/design_demo/01_poster_zh_1024.json
```

Typical terminal output (Apple M5 Pro 48 GB, `--low-memory full`; on 24 GB+ Macs, `--low-memory llm` cuts runtime by ~10 s to ~44 s at ~12.2 GiB peak):

```text
[ming-image] stage encode (low_memory=full, mode=t2i, refs=0, canvas=864x1152, steps=12, seed=42)
[mlx] encode: peak 2.66 GiB · active 0.00 GiB · cache 0.00 GiB
[ming-image] stage denoise
[mlx] denoise: peak 2.21 GiB · active 0.00 GiB · cache 0.00 GiB
[ming-image] stage decode
[mlx] decode: peak 4.23 GiB · active 0.00 GiB · cache 0.00 GiB
[ming-image] done 54.71s ./outputs/design_demo/01_poster_zh_1024.png
```

Measured output preview:

![1024-tier multi-depth independent bookstore poster output](../../../resources/assets/ming-image-0.2-design/01-poster-zh-1024.jpg)

#### Step 3.2: Native Transparent-Background (RGBA) Generation

Passing `--transparent` prepends the upstream RGBA trigger prefix automatically and saves a 4-channel PNG with a true alpha channel:

```{code-cell}
# Purpose: Verify native 4-channel RGBA transparent-background product generation and measure transparent pixel ratio
# Focus: Confirm RGBA mode, high background transparency, and clean edges without white halos on dark backgrounds
!PYTHONPATH=./Phosphene/scripts .venv/bin/python -m ming_image.run \
  --model ./models/Ming-Image-0.2-Design-MLX \
  --prompt "A clear glass cold brew coffee bottle filled with dark iced coffee, visible ice cubes and crisp water condensation droplets, wrapped with a textured kraft paper label reading 'COLD BREW' in clean bold black sans-serif typography and a tiny leaf icon underneath. Centered upright studio product photography, generous empty margin around the bottle." \
  --transparent --tier standard --aspect 1:1 --steps 12 --seed 42 \
  --low-memory llm \
  --out ./outputs/design_demo/02_transparent_rgba_1024.png

!.venv/bin/python -c "import numpy as np; from PIL import Image; im = Image.open('./outputs/design_demo/02_transparent_rgba_1024.png'); a = np.asarray(im)[:,:,3]; print('mode:', im.mode, 'size:', im.size, f'transparent(<10): {(a<10).mean()*100:.1f}%')"
```

Typical terminal output:

```text
mode: RGBA size: (1024, 1024) transparent(<10): 81.9%
```

Measured output on light and dark checkerboards (47.2 s total, 12.22 GiB peak):

![Native RGBA cold brew bottle preview on light and dark checkerboards](../../../resources/assets/ming-image-0.2-design/en/02-transparent-rgba-checkerboard.jpg)

#### Step 3.3: 2048 High-Resolution Bilingual Packaging Generation

Set `--tier high` to generate `2048×2048` (~4 MP) assets for packaging or posters containing fine multi-line small text:

```{code-cell}
# Purpose: Verify 2048x2048 high-resolution tier (--tier high) for bilingual packaging typography
# Focus: Takes about 4-5 minutes with ~13.3 GiB peak memory; recommended on Macs with 24 GB+ Unified Memory
!PYTHONPATH=./Phosphene/scripts .venv/bin/python -m ming_image.run \
  --model ./models/Ming-Image-0.2-Design-MLX \
  --prompt "A flat top-down luxury tea gift box packaging design on deep emerald green matte textured paper with thin metallic gold double-line outer border. Centered elegant gold-foil Chinese serif title '明前龙井', directly beneath it refined gold English small caps 'WEST LAKE LONGJING · SPRING HARVEST 2026'. Below the typography, a delicate fine-line gold illustration of a young tea sprout in front of distant misty hills and lake ripples. Near the bottom center, a small octagonal gold badge reading '特级'." \
  --tier high --aspect 1:1 --steps 12 --seed 42 \
  --low-memory llm \
  --out ./outputs/design_demo/12_packaging_bilingual_2048.png
```

Full view and center detail crop (277.9 s total, 13.32 GiB peak):

![2048 high-resolution bilingual tea packaging full view and center typography crop](../../../resources/assets/ming-image-0.2-design/en/03-packaging-2048-with-crop.jpg)

#### Step 3.4: Reference-Based Image Editing, Outfit Swap, and Relighting

Pass `--input-image` once (or twice for dual-reference editing) to enter image editing mode. The commands below first generate a daylight pottery studio portrait, then feed that image back in to preserve identity and pose while swapping the beige linen apron for a dark navy knit cardigan and relighting the setting to a warm evening tea house:

```{code-cell}
# Purpose: Verify single-reference image editing (generate a daylight studio portrait, then preserve identity/pose while changing outfit and lighting)
# Focus: Single-reference editing encodes both vision features and reference VAE latents (~90-100 s for 12 steps, ~12.5 GiB peak)
!PYTHONPATH=./Phosphene/scripts .venv/bin/python -m ming_image.run \
  --model ./models/Ming-Image-0.2-Design-MLX \
  --prompt "Natural window-lit editorial portrait photography of a smiling East Asian female ceramic artisan in her late 20s wearing a beige linen apron in a sunlit pottery studio, gently holding a handmade celadon ceramic teacup with both hands, warm natural skin texture, shallow depth of field, 85mm lens, subtle 35mm film grain." \
  --tier standard --aspect 3:4 --steps 12 --seed 106 \
  --low-memory llm \
  --out ./outputs/design_demo/06_portrait_src.png

!PYTHONPATH=./Phosphene/scripts .venv/bin/python -m ming_image.run \
  --model ./models/Ming-Image-0.2-Design-MLX \
  --input-image ./outputs/design_demo/06_portrait_src.png \
  --prompt "Keep the exact same East Asian woman's face, expression, hairstyle, and pose holding the celadon teacup, change her beige linen apron to a dark navy knit cardigan, and change the background to a cozy warm-lit evening tea house with soft wooden lattice windows and golden bokeh." \
  --aspect match --steps 12 --seed 115 \
  --low-memory llm \
  --out ./outputs/design_demo/15_portrait_relight.png
```

Before-and-after comparison (reference 42.8 s, edited output 92.1 s, 12.49 GiB peak):

![Single-reference portrait outfit swap and evening tea house relighting comparison](../../../resources/assets/ming-image-0.2-design/en/04-edit-relight-compare.jpg)

You can also invoke `MingImageEngine` directly from Python to customize sampling or reuse engine logic:

```{code-cell}
# Purpose: Call MingImageEngine directly from Python for text-to-image generation and measure end-to-end elapsed time
# Focus: Always call engine.close() inside finally to release MLX GPU cache cleanly
import sys, time
from pathlib import Path

sys.path.insert(0, "./Phosphene/scripts")
from ming_image.models import MingImageEngine

t0 = time.perf_counter()
engine = MingImageEngine(Path("./models/Ming-Image-0.2-Design-MLX"), low_memory="llm", compile_dit=True)
try:
    cond, cond2 = engine.encode_prompt("Minimalist flat vector coffee cup icon on warm cream background")
    latents = engine.denoise(cond, cond2, width=1024, height=1024, steps=12, seed=42)
    img = engine.decode(latents)
    img.save("./outputs/design_demo/python_sdk_test.png")
finally:
    engine.close()

print(f"done in {time.perf_counter() - t0:.2f}s -> {img.size} {img.mode}")
```

+++

### Step 4: Performance Benchmark, Memory Mode Ablation, and Step Count Comparison

Run the following benchmark script with the same bookstore poster prompt and seed (`seed=42`, canvas `864×1152`) to measure end-to-end elapsed time and peak memory across streaming step counts and resident mode:

```{code-cell}
# Purpose: Benchmark low-memory streaming mode (full) across 6/8/12/16 steps and compare against resident mode (llm) with the same prompt and seed
# Focus: Runs strictly sequentially; printed numbers align with the step strip and hardware benchmark table below
import json, os, subprocess
from pathlib import Path

PROMPT = (
    "一张精致写实水彩插画风格的中文独立书店活动海报，竖版 3:4 构图。"
    "画面最上方保留干净的暖米白色留白标题区：顶部居中为端正黑色宋体大标题「秋夜书店漫游」，"
    "下方配小号副标题「周五晚七点 · 南山旧书店」和两侧极细水平横线。"
    "主体画面呈现层次丰富的书店纵深空间：近景木质阅览桌一角摆放着一盏复古祖母绿灯罩黄铜台灯、摊开的精装画册与一副圆框眼镜；"
    "中景是一位身穿燕麦色针织开衫的年轻读者安静站在过道旁低头翻阅精装书（侧身清晰，不与前景台灯重叠遮挡脸部）；"
    "远景是通顶深木色书架、温暖吊灯与尽头洒落金色夕阳的拱形木窗。"
    "画面最下方留白处有一枚小巧朱红圆形印章，内有白色宋体「夜读」二字。"
)
OUT = Path("./outputs/design_bench_local")
OUT.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONPATH": "./Phosphene/scripts"}

cases = [
    ("full_6steps", ["--low-memory", "full", "--steps", "6"]),
    ("full_8steps", ["--low-memory", "full", "--steps", "8"]),
    ("full_12steps", ["--low-memory", "full", "--steps", "12"]),
    ("full_16steps", ["--low-memory", "full", "--steps", "16"]),
    ("llm_12steps", ["--low-memory", "llm", "--steps", "12"]),
]

for name, extra in cases:
    out_png = OUT / f"{name}.png"
    met_json = OUT / f"{name}.json"
    subprocess.run(
        [
            ".venv/bin/python", "-m", "ming_image.run",
            "--model", "./models/Ming-Image-0.2-Design-MLX",
            "--prompt", PROMPT,
            "--tier", "standard", "--aspect", "3:4", "--seed", "42",
            "--out", str(out_png), "--metrics", str(met_json),
            *extra,
        ],
        env=env,
        check=True,
    )
    m = json.loads(met_json.read_text(encoding="utf-8"))
    print(f"{name:14s} | total={m['total_seconds']:6.2f}s | peak={m['peak_gib']:5.2f} GiB | size={m['width']}x{m['height']}")
```

Typical terminal output (Apple M5 Pro 48 GB, macOS 27.0, Python 3.12.14, MLX 0.32.2):

```text
full_6steps    | total= 25.85s | peak= 4.23 GiB | size=864x1152
full_8steps    | total= 35.28s | peak= 4.23 GiB | size=864x1152
full_12steps   | total= 54.71s | peak= 4.23 GiB | size=864x1152
full_16steps   | total= 68.18s | peak= 4.23 GiB | size=864x1152
llm_12steps    | total= 44.42s | peak=12.19 GiB | size=864x1152
```

#### Measured Benchmark Summary (Apple M5 Pro 48 GB, 12 Steps)

| Task Type | Canvas Resolution | Memory Mode | Measured Elapsed Time | Measured Peak Memory |
| :--- | :--- | :--- | :--- | :--- |
| 1024-tier text-to-image (poster / bottle / illustration) | 864×1152 / 1024×1024 / 1280×720 | `--low-memory llm` | 35.3 – 52.4 s | 12.15 – 12.24 GiB |
| 1024-tier text-to-image (low-memory streaming) | 864×1152 | `--low-memory full` | 54.3 – 54.7 s (+22%) | 4.23 GiB (0.26 / 255 pixel MAE vs `llm`) |
| 1024-tier text-to-image (all resident, not recommended) | 864×1152 | `--low-memory off` | 44.0 s | 18.91 GiB (0.00 MAE vs `llm`) |
| 2048-tier high-res text-to-image (`--tier high`) | 2048×2048 | `--low-memory llm` | 277.9 s | 13.32 GiB |
| Single-reference editing | 832×1248 / 864×1152 | `--low-memory llm` | 84.0 – 139.4 s | 12.45 – 12.57 GiB |
| Dual-reference fusion editing | 832×1248 / 1024×1024 | `--low-memory llm` | 180.4 – 186.2 s | 13.10 GiB |

Step-count ablation (`6 / 8 / 12 / 16` steps, same prompt and seed, `--low-memory full`): 6 steps work well for rapid composition checks, 8 steps for quick previews, 12 steps as the default setting, while 16 steps add ~25% elapsed time for negligible visual gain.

![Sampling step count comparison across 6, 8, 12, and 16 steps](../../../resources/assets/ming-image-0.2-design/en/05-steps-ablation-strip.jpg)

+++

### Step 5: Troubleshooting & Runtime Tuning

- Running stably on 16 GB Unified Memory Macs: pass `--low-memory full` consistently to hold peak memory around 4.23 GiB (only ~10 s slower than `llm` mode). Avoid running `--tier high` (2048 tier) or dual-reference editing on 16 GB machines.
- Avoid `--low-memory off`: measured outputs are bit-identical to `--low-memory llm` (0.000000 pixel MAE) and only 0.4 s faster, while consuming 6.72 GiB more memory.
- Run batch jobs sequentially on a single Mac: a resident inference process peaks at 12.2 – 13.3 GiB. Launching parallel processes on the same Apple Silicon GPU causes severe memory contention and lengthens total runtime; use a sequential outer loop instead.
- Slow or interrupted weight downloads: set `export HF_ENDPOINT=https://hf-mirror.com` (or use a local mirror) to fetch all 20 files into one directory, then run `python -m ming_image.fetch --dir <dir> --check` to confirm every SHA-256 passes.
- Other deployment ecosystems: for node-based graphical workflows or NVIDIA GPU servers, see [ComfyUI](https://github.com/Comfy-Org/ComfyUI) (native split weights), [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio/tree/main/examples/ming_image) (low-VRAM CUDA inference and LoRA fine-tuning), and [vLLM-Omni](https://github.com/vllm-project/vllm-omni/blob/main/recipes/inclusionAI/Ming-Image.md) (multi-GPU serving).
- Advanced prompting and quality tuning: continue with the [Ming-Image-0.2-Design Usage & Prompting Guide](../../model-usage/ming-image-0.2-design/ming-image-0-2-design.ipynb) for Figma JSON layout specs, transparent editing control, reference consistency, and FAQ troubleshooting.
