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

# Ming-Image-0.2-Design-Layer Usage & Decomposition Guide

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

> [!TIP]
> This guide documents practical layer-decomposition patterns and measured findings rather than a single universal best practice. If you plan to use the model in production workloads, obtain API access via [ant-ling.com](https://www.ant-ling.com/) or the [Ant Ling MaaS Platform](https://maas.antdigital.com/models/) and run evaluations on your own tasks to verify each configuration.

If you have not deployed the decomposition model locally yet, start with the [Ming-Image-0.2-Design-Layer on Apple Silicon Mac (MLX) Deployment Guide](../../local-deploy/ming-image-0.2-design-layer/mac-mlx-ming-image-0-2-design-layer.ipynb). For upstream generation and layout control tips, see the companion [Ming-Image-0.2-Design Usage & Prompting Guide](../ming-image-0.2-design/ming-image-0-2-design.ipynb).

+++

## Part 1: Problem & Background

Decomposing a graphic design, UI screenshot, or character sheet into editable RGBA layers is harder than standard segmentation for two reasons. First, the model must decide both which elements belong together and which layer physically sits in front of another. Second, once a foreground object is lifted away, the occluded wood grain, bookshelf, window frame, or character base head behind it must be cleanly inpainted. In practice, inverted layer ordering, overly tight sibling bounding boxes, or experimental warm-start flags on fine text can cause back capes to cover torsos, pull all UI text into Layer 1, collapse middle cards to blank layers, or double-ghost small strokes.

This guide covers the following model and runtime setup:

- Model: Ming-Image-0.2-Design-Layer (shares the 17.0B vision-language encoder and 4-channel RGBA VAE with Ming-Image-0.2-Design, paired with a retrained multi-layer conditioning bridge and 6.15B diffusion backbone; local MLX uses 8-bit language encoder weights with a full-precision BF16 diffusion backbone)
- Inference stack: pure Python MLX (`ming-layer-mlx` CLI), with cross-framework notes for upstream PyTorch CLI and ComfyUI

+++

## Part 2: Quick Reference

### Do's and Don'ts Comparison

| Scenario | Do | Don't | Impact |
| :--- | :--- | :--- | :--- |
| Splitting characters, garments, or tabletop scenes with occlusion (capes, back hair, props) | Order Layer 1 through Layer N strictly front-to-back in physical space, placing back hair, rear capes, and background last | List layers in arbitrary order, putting rear capes or long back hair ahead of the torso | Final compositing stacks Layer 1 on top down to Layer N at the bottom. Ordering a rear cape before the torso hides the torso upon recompositing |
| Extracting UI cards, metric widgets, or overlapping tabletop objects | Use normalized 0–999 `xyxy` bounding-box syntax to pin each foreground unit | Rely on plain prose ("Layer 1 header, Layer 2 cards, Layer 3 chart") | Pure prose exhibits a strong text-to-Layer-1 prior that pulls all labels into Layer 1, leaving UI cards empty |
| Splitting 3+ visually similar compact cards placed side by side in a row | Group the entire sibling row into one row-level bounding box, then slice individual cards by pixel grid | Draw tight individual bounding boxes for each sibling card at the 512 tier | At 512 resolution, tight adjacent boxes for near-identical cards often collapse the middle card to an empty layer and fuse it into its neighbor |
| Extracting 1–2 px hairlines and small Chinese typography cleanly | Verify layer order at 512 tier first, then reuse `--from-conditions` to run full `--resolution 1024` | Warm-start 512 latents into 1024 via `--refine-from` (step 9 – 10) on fine small text | Late-step denoising on upscaled 512 latents fails to align fine CJK strokes, creating heavy double-stroke ghosting |
| Recoloring or re-texturing one subject in a finished poster without disturbing text or background | Extract the target layer at 1024 tier with Design-Layer, re-edit that single layer with Design, and alpha-composite back onto untouched layers | Re-feed the entire finished poster into whole-image editing repeatedly | Whole-image editing resamples the entire canvas, introducing subtle drift on untouched props, shelving, and header paper; single-layer editing holds untouched regions at `0.00` drift |
| Passing custom layer plans to the upstream PyTorch CLI | Keep `Decompose this image into N layers` and `Number of layers: N` at the start of the prompt | Strip those header lines and rely only on `--num-layers` | The upstream CLI parses layer count from the prompt header; omitting it silently ignores `--num-layers` and falls back to 5 layers |
| Managing memory or speed on Apple Silicon Mac | Use streaming BF16 (`--stream-dit`, etc., ~1.14 GiB DiT peak) on 16 GB Macs; use `--cfg-reuse 2` (~14.6% faster) for mild resident speedups | Enable `--dit-bits 8` dynamic quantization or treat `--solver ab2` as a speedup flag | `--dit-bits 8` is slower and uses more memory than streaming BF16; `--solver ab2` runs ~24% slower than Euler on local MLX and conflicts with cache/refine flags |

### Task Selection Guide

| Your Task | Recommended Approach |
| :--- | :--- |
| Split illustrations, oil/ink paintings, or posters with clear visual boundaries | Prompt: 4 – 5 layers ordered strictly front-to-back in natural language, ending with the full background<br>Flags: 512 tier resident fused kernels (`--steps 12 --cfg 2.0`, ~2 – 3 min) or streaming BF16 (~1.15 GiB DiT peak) |
| Extract UI widgets or overlapping tabletop objects for downstream editing | Prompt: 0–999 bounding boxes per element; append `including its cast shadow` in `target` when shadows should move with the object<br>Export: package RGBA PNGs into OpenRaster (`.ora`) for Krita / GIMP / Photopea or `.psd` conversion |
| Prepare 2D character sheets for Live2D or Spine rigging | Prompt: list visible parts only, strictly ordered `glasses/hairpin -> front bangs -> facial features -> Head (Source Base) -> outer layer/props -> torso & legs/shoes -> back hair/cape -> background`<br>Flags: 6 – 9 layers at 512 tier, then export `.ora` |
| Remove an object, watermark, or comic speech bubble without visible seams | Prompt: 2 layers only—Layer 1 uses a 0–999 bounding box covering the object (plus shadow or bubble tail), Layer 2 is `The remaining background.`<br>Post-processing: discard Layer 1; for HD originals, upscale Layer 2 and paste back only inside a feathered mask over the bounding box |
| Separate a solid object from its soft tabletop cast shadow | Prompt: 3-layer bounding boxes—Layer 1 boxes the solid body with `excluding its cast shadow`, Layer 2 boxes the shadow with `Only the soft semi-transparent cast shadow`, Layer 3 is the remaining background<br>Result: shadow opacity and placement can be adjusted independently downstream |
| Recolor one item in a finished design without touching typography or background | Pipeline: extract HD layer with Design-Layer -> edit that single layer with Design (clean `alpha < 15` first; if an occluded/edge-clipped layer returns an opaque flat backdrop, reuse the original layer's cleaned alpha) -> composite back onto untouched layers |
| Convert a Figma-JSON page generated by Ming-Image-0.2-Design into editable layers | Pipeline: read `(cx, cy, w, h)` from the generation JSON, convert in reverse order (top-to-bottom) to 0–999 bounding boxes (merging sibling card rows into one box) -> run Design-Layer -> export `.ora` |

+++

## Part 3: Detailed Guides

Two basic mechanics explain most of Ming-Image-0.2-Design-Layer's behavior. First, inference runs in two decoupled stages: the vision-language encoder reads the input image and layer plan to save `conditions.safetensors` (~3 – 4 s, independent of output resolution and seed), and then the diffusion backbone jointly denoises all `N` transparent layers alongside the source frame so occlusion and background inpainting stay coherent. Second, layer indices strictly encode physical Z-order: `Layer 1` is always topmost and `Layer N` is always at the bottom. What upstream calls "prompt expansion (PE)" is not an internal hidden switch—it simply rewrites a brief request into a clean per-layer checklist before inference.

### 3.1 Writing Clear Layer Plans and Physical Front-to-Back Order

For oil paintings, ink landscapes, and posters with distinct visual silhouettes, clear front-to-back natural-language plans produce clean separation and occlusion inpainting. Follow three conventions:

- Always start with `Decompose this image into N layers with the following specifications:` and `Number of layers: N` so local MLX and the upstream PyTorch CLI agree on layer count instead of silently defaulting to 5 layers.
- Order layers strictly front-to-back in physical space—for example `calligraphy -> red seal -> foreground pine cliff -> fishing boat -> distant mountains and rice paper`, or `sleeping cat -> desk and globe -> bookshelf and ladder -> sunlit window background`.
- Assign one cohesive visual unit per layer and explicitly reserve the last layer for the remaining background.

```{code-cell}
# Purpose: Demonstrate natural-language front-to-back layer plans on oil (4 layers) and traditional ink landscape (5 layers) artworks
# Focus: Strict front-to-back ordering allows the final background layer to inpaint occluded river water, mountains, and sunlit window scenery cleanly
# Corresponds to figure below: [4-layer oil painting and 5-layer ink landscape decomposition]
import os, subprocess
from pathlib import Path

OUT = Path("./outputs/usage_layer")
OUT.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONPATH": "./ming-layer-mlx"}

ink_plan = OUT / "ink_5layers.txt"
ink_plan.write_text(
    "Decompose this image into 5 layers with the following specifications:\n\n"
    "Number of layers: 5\n"
    "Layer 1: The vertical black Chinese calligraphy inscription '山高水长' near the top right.\n"
    "Layer 2: The small vermilion red square seal stamp below the calligraphy.\n"
    "Layer 3: The foreground gnarled ink pine tree and rocky cliff on the lower left.\n"
    "Layer 4: The lone small wooden fishing boat with a fisherman on the lower right river.\n"
    "Layer 5: The distant misty ink mountains, calm river water, and textured rice paper background.\n",
    encoding="utf-8",
)

subprocess.run(
    [
        ".venv/bin/python", "-m", "ming_layer.pipeline",
        "--image", "./outputs/design_demo/13_ink_painting_zh_1152x864.png",
        "--prompt-file", str(ink_plan),
        "--out", str(OUT / "ink_5L_512"),
        "--layers", "5", "--resolution", "512", "--steps", "12", "--cfg", "2.0", "--seed", "42",
        "--fused-projections", "--packed-qkv", "--fused-mod-norm",
    ],
    env=env,
    check=True,
)
```

Measured transparent strips for impasto oil painting (4 layers, 134.2 s) and traditional ink landscape (5 layers, 139.1 s):

![Natural-language decomposition of a 4-layer oil painting and 5-layer ink landscape](../../../resources/assets/model-usage/ming-image-0.2-design-layer/en/01-art-styles-layers.jpg)

+++

### 3.2 Pinning Regions with 0–999 Bounding Boxes, Breaking the Text Prior, and Splitting Shadows

On UI dashboards or cluttered tabletop scenes, plain prose runs into two predictable failure modes: all text across the dashboard gets pulled into `Layer 1` (leaving cards empty), or neighboring props stick together. Normalized 0–999 `xyxy` bounding boxes resolve both:

```text
Layer k: The foreground element at bbox [x1, y1, x2, y2] (normalized 0-999 coordinates on a 1000x1000 scale, xyxy); target: <object description>.
```

One phrase inside `target` also controls shadow ownership:

- Shadow attached to the object (for moving props cleanly): write `with its soft contact shadow` or `including its cast shadow`.
- Solid object and cast shadow on separate layers (for independent shadow opacity editing): box the solid object in `Layer 1` with `excluding its cast shadow`, and box the shadow footprint in `Layer 2` with `Only the soft semi-transparent cast shadow of ... falling on the tabletop`.

```{code-cell}
# Purpose: Demonstrate 0-999 bounding boxes for (1) breaking UI text-to-L1 pull on a weather dashboard, and (2) separating a ceramic teapot from its cast tabletop shadow
# Focus: The shadow-split example uses streaming BF16 (--stream-dit, etc.) at only 0.92 GiB DiT peak (118.4 s total)
# Corresponds to figures below: [UI dashboard prose vs BBox] and [Teapot body + independent shadow 3-layer split]
import os, subprocess
from pathlib import Path

OUT = Path("./outputs/usage_layer")
OUT.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONPATH": "./ming-layer-mlx"}

# 1. UI dashboard 4-layer BBox plan (keeps card text inside its card instead of pulling into L1)
ui_bbox = OUT / "ui_dashboard_bbox_4L.txt"
ui_bbox.write_text(
    "Decompose this image into 4 layers with the following specifications:\n\n"
    "Number of layers: 4\n"
    "Layer 1: The foreground element at bbox [60, 155, 310, 345] (normalized 0-999 coordinates on a 1000x1000 scale, xyxy); "
    "target: The top-left Hangzhou 22°C weather header text block.\n"
    "Layer 2: The foreground element at bbox [430, 130, 945, 365] (normalized 0-999 coordinates on a 1000x1000 scale, xyxy); "
    "target: The three rounded metric mini-cards (humidity 58%, UV medium, PM2.5 18) including their text and icons.\n"
    "Layer 3: The foreground element at bbox [60, 405, 945, 895] (normalized 0-999 coordinates on a 1000x1000 scale, xyxy); "
    "target: The bottom temperature curve card with orange wave chart and time labels.\n"
    "Layer 4: The remaining frosted-glass container frame and light gray background.\n",
    encoding="utf-8",
)

# 2. Solid object vs independent cast shadow 3-layer BBox plan
shadow_bbox = OUT / "teapot_shadow_split_3L.txt"
shadow_bbox.write_text(
    "Decompose this image into 3 layers with the following specifications:\n\n"
    "Number of layers: 3\n"
    "Layer 1: The foreground element at bbox [368, 505, 616, 705] (normalized 0-999 coordinates on a 1000x1000 scale, xyxy); "
    "target: Only the solid handmade speckled stoneware ceramic teapot and lid itself, excluding its cast shadow on the wooden desk.\n"
    "Layer 2: The foreground element at bbox [360, 640, 640, 745] (normalized 0-999 coordinates on a 1000x1000 scale, xyxy); "
    "target: Only the soft semi-transparent cast shadow of the ceramic teapot falling on the wooden tabletop.\n"
    "Layer 3: The remaining background.\n",
    encoding="utf-8",
)

subprocess.run(
    [
        ".venv/bin/python", "-m", "ming_layer.pipeline",
        "--image", "./outputs/usage_design/tabletop_src.png",
        "--prompt-file", str(shadow_bbox),
        "--out", str(OUT / "teapot_shadow_split_3L"),
        "--layers", "3", "--resolution", "512", "--steps", "12", "--cfg", "2.0", "--seed", "42",
        "--stream-dit", "--stream-refiners", "--ffn-chunk", "2048", "--vae-eval-resnets",
    ],
    env=env,
    check=True,
)
```

| Case | UI Dashboard Layer Plan | Role | Observed Result |
| :--- | :--- | :--- | :--- |
| Example 1A | Plain prose (5 layers) | Baseline | Every label and number on the dashboard is pulled into L1; L2 cards reduce to one lone icon; empty card frames leak into L3 |
| Example 1B | 0–999 bounding boxes (4 layers) | Recommended | Temperature header, 3 metric cards with intact text, and bottom temperature curve separate cleanly as complete widgets |

![Comparison of plain-prose vs 0-999 bounding-box UI dashboard decomposition](../../../resources/assets/model-usage/ming-image-0.2-design-layer/en/02-ui-text-prior-vs-bbox.jpg)

On five overlapping tabletop objects using 6 layers, the sketchbook, teapot, succulent, and brass lamp lift cleanly while the partially occluded framed ink print (L5) and full wooden desk (L6) are inpainted completely:

![6-layer 0-999 bounding-box separation and occlusion inpainting on five overlapping tabletop props](../../../resources/assets/model-usage/ming-image-0.2-design-layer/en/03-tabletop-bbox-6layers.jpg)

Splitting the stoneware teapot and its shadow into two dedicated bounding boxes yields a shadowless teapot body (L1), a standalone semi-transparent cast shadow (L2), and a clean wooden desk (L3):

![Independent separation of solid ceramic teapot body and soft tabletop cast shadow](../../../resources/assets/model-usage/ming-image-0.2-design-layer/en/10-independent-shadow-split.jpg)

+++

### 3.3 2D Character Rigging Split Conventions (Live2D / Spine Prep)

Follow four conventions when splitting anime character art into animatable transparent parts:

- List only parts actually visible in the artwork; do not allocate placeholder layers for absent items.
- Declare a dedicated `Head (Source Base)` layer placed behind facial features (eyes, brows, mouth) so blinking, talking, and head turns never expose transparent gaps.
- Keep strict physical front-to-back order: `glasses/hairpin -> front bangs -> facial features -> Head (Source Base) -> outer cardigan & handheld props -> blouse, skirt, legs & shoes -> back hair or rear cape -> background`. Always express left/right from the viewer's perspective (`on the viewer's left/right`).
- Keep legs, socks, and shoes together as one unified lower-body layer rather than over-fragmenting ankles.

```{code-cell}
# Purpose: Split an original astronomer character sheet into 8 Live2D-ready RGBA parts in strict front-to-back physical order
# Focus: Places back hair in L8 and clean Head (Source Base) in L5 behind facial features; streaming BF16 peaks at only 1.47 GiB DiT memory
# Corresponds to figure below: [8-layer original character rigging split]
import os, subprocess
from pathlib import Path

OUT = Path("./outputs/usage_layer")
OUT.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONPATH": "./ming-layer-mlx"}

rig_plan = OUT / "char_rigging_8L.txt"
rig_plan.write_text(
    "Decompose this image into 8 layers with the following specifications:\n\n"
    "Number of layers: 8\n"
    "Layer 1: Thin round gold eyeglasses worn in front of the eyes.\n"
    "Layer 2: Tiny gold crescent hairpin clipped on the front bangs.\n"
    "Layer 3: Front hair bangs and side face-framing strands in front of the face.\n"
    "Layer 4: Facial features including warm amber eyes, eyebrows, nose, and gentle smiling mouth.\n"
    "Layer 5: Head (Source Base) with clean skin face, ears, and neck without facial features or front bangs.\n"
    "Layer 6: Cream knitted cardigan, hands, and small leather-bound star atlas held in front of the torso.\n"
    "Layer 7: White collared blouse, dark navy pleated midi skirt, white socks, and brown loafers as a unified lower body.\n"
    "Layer 8: Back shoulder-length slate-blue hair behind the neck and the plain white background.\n",
    encoding="utf-8",
)

subprocess.run(
    [
        ".venv/bin/python", "-m", "ming_layer.pipeline",
        "--image", "./outputs/usage_design/02_char_opaque_white.png",
        "--prompt-file", str(rig_plan),
        "--out", str(OUT / "char_rigging_8L_512"),
        "--layers", "8", "--resolution", "512", "--steps", "12", "--cfg", "2.0", "--seed", "42",
        "--stream-dit", "--stream-refiners", "--ffn-chunk", "2048", "--vae-eval-resnets",
    ],
    env=env,
    check=True,
)
```

Direct comparison of inverted vs corrected Z-order: placing the rear starry cape before the sweater hides the entire torso upon recompositing; moving the torso ahead of the cape keeps the collar clasp on the torso layer and places the rear drape cleanly behind:

![Comparison of inverted cape Z-order vs corrected front-to-back physical Z-order](../../../resources/assets/model-usage/ming-image-0.2-design-layer/en/04-rigging-zorder-compare.jpg)

Full 8-layer rigging split on the original astronomer sheet (glasses, crescent hairpin, bangs, facial features, clean bald Head Source Base, cardigan & atlas, blouse/skirt/shoes, and back hair):

![8-layer Live2D rigging split of an original character illustration](../../../resources/assets/model-usage/ming-image-0.2-design-layer/en/09-orig-char-rigging-8layers.jpg)

+++

### 3.4 Reverse Workflow: Object Removal and Comic Speech-Bubble Cleaning via 0–999 BBox

Because Ming-Image-0.2-Design-Layer inpaints occluded regions automatically, a 2-layer split doubles as a clean object remover, watermark cleaner, or textless manga panel cleaner:

- Point `Layer 1` at the unwanted object with a 0–999 bounding box (include its cast shadow or the entire speech bubble border and tail), then discard `Layer 1`.
- Set `Layer 2` to `The remaining background.` to obtain the inpainted result.
- Preserving full original HD sharpness: running at 512 tier takes only ~91 s. Instead of replacing the entire HD original with the 512-sized `Layer 2`, upscale `Layer 2` to match the original resolution and composite it back only inside a 2%-expanded bounding-box mask feathered with a 12 – 16 px Gaussian blur. Every pixel outside the edited box remains 100% untouched.

```{code-cell}
# Purpose: Remove the stoneware teapot (and shadow) via a 2-layer 0-999 BBox split and paste the inpainted patch back onto the 1152x864 HD original with feathered masking
# Focus: 2-layer 512-tier split takes ~91 s; feathered paste-back prevents downsampling the rest of the HD photograph
# Corresponds to figure below: [Tabletop teapot removal and comic speech-bubble clean scan]
import os, subprocess
import numpy as np
from pathlib import Path
from PIL import Image, ImageFilter

OUT = Path("./outputs/usage_layer")
OUT.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONPATH": "./ming-layer-mlx"}

src_path = Path("./outputs/usage_design/tabletop_src.png")
rm_plan = OUT / "remove_teapot_2L.txt"
rm_plan.write_text(
    "Decompose this image into 2 layers with the following specifications:\n\n"
    "Number of layers: 2\n"
    "Layer 1: The foreground element at bbox [368, 505, 616, 730] (normalized 0-999 coordinates on a 1000x1000 scale, xyxy); "
    "target: The handmade speckled stoneware ceramic teapot with lid and its soft cast shadow on the wooden desk.\n"
    "Layer 2: The remaining background.\n",
    encoding="utf-8",
)

out_dir = OUT / "remove_teapot_2L"
subprocess.run(
    [
        ".venv/bin/python", "-m", "ming_layer.pipeline",
        "--image", str(src_path), "--prompt-file", str(rm_plan),
        "--out", str(out_dir), "--layers", "2", "--resolution", "512",
        "--steps", "12", "--cfg", "2.0", "--seed", "42",
        "--fused-projections", "--packed-qkv", "--fused-mod-norm",
    ],
    env=env,
    check=True,
)

# Paste upscaled Layer 2 back onto the HD original only inside a feathered BBox mask
orig_hd = Image.open(src_path).convert("RGB")
bg_l2 = Image.open(out_dir / "layer-02.png").convert("RGB").resize(orig_hd.size, Image.Resampling.BICUBIC)
w, h = orig_hd.size
mask_arr = np.zeros((h, w), dtype=np.uint8)
mask_arr[int(0.490 * h):int(0.745 * h), int(0.355 * w):int(0.630 * w)] = 255
mask = Image.fromarray(mask_arr, mode="L").filter(ImageFilter.GaussianBlur(radius=14))
Image.composite(bg_l2, orig_hd, mask).save(out_dir / "hd_feathered_removed.png")
```

Tabletop teapot removal (feathered HD paste-back) and original comic panel speech-bubble removal (94.7 s):

![0-999 bounding-box object removal with HD feathered paste-back and textless comic bubble cleaning](../../../resources/assets/model-usage/ming-image-0.2-design-layer/en/05-bbox-object-and-comic-removal.jpg)

+++

### 3.5 Layer Count Limits and Dense Sibling Card Grouping

Multi-layer joint attention scales quickly with `N`, so keep single-pass splits between 3 and 9 layers. When three or more visually similar flat cards sit tightly side by side in a row, two empirical boundaries apply:

- Do not draw separate per-card bounding boxes at the 512 tier: the middle card commonly collapses into an empty layer while merging into its neighbor.
- Instead, group the entire row into one row-level bounding box (for example `bbox [45, 648, 955, 922]`) to extract all cards cleanly together, then slice individual cards by fixed pixel coordinates in code. Even if you crop and zoom that flat text-card row for a second pass through Design-Layer, the text-to-Layer-1 prior still pulls text across cards into Layer 1—so pixel-slicing the extracted row layer is both faster and cleaner.

![Comparison of per-card bounding-box collapse vs row-level grouped bounding-box extraction](../../../resources/assets/model-usage/ming-image-0.2-design-layer/en/06-sibling-cards-grouping-fix.jpg)

+++

### 3.6 Resolution Tiers, Cross-Framework Parameters, and Acceleration Flag Benchmarks

All configurations below were benchmarked on the same 5-layer poster reusing identical `conditions.safetensors` and `seed = 42`:

| Configuration | Measured Elapsed Time | DiT Peak Memory | Composite MAE vs Baseline | Measured Conclusion & Guidance |
| :--- | :--- | :--- | :--- | :--- |
| 512 tier default resident BF16 (`shift = 6.0`, Euler, `cfg_reuse = 1`) | 138.8 s | 12.82 GiB | Baseline (0.00) | Daily default on 24–48 GB Macs |
| 512 tier streaming BF16 (`--stream-dit`, etc.) | 153.2 s | 1.14 GiB | 0.61 / 255 | Recommended for 16 GB Macs; nearly identical output |
| 512 tier midpoint guidance reuse (`--cfg-reuse 2`) | 118.6 s (-14.6%) | 12.82 GiB | 0.85 / 255 | Validated speedup with minimal impact on subtitle/hairline clarity |
| 512 tier ComfyUI default `shift` check (`--scheduler-shift 3.16`) | 155.8 s | 12.82 GiB | 1.13 / 255 | Very small visual delta at 512 tier; ComfyUI's default `3.16` does not severely degrade splits |
| 512 tier 2nd-order solver (`--solver ab2`) | 172.2 s (+24% slower) | 12.98 GiB | 1.38 / 255 | Avoid for speed; mutually exclusive in code with `--cfg-reuse`, `--refine-from`, and residual caches |
| 512 → 1024 latent warm-start (`--refine-from`, `start-step 10 / 9`) | 195.1 – 294.8 s | 3.07 GiB (stream) / 16.23 GiB (resident) | 9.6 – 22.5 vs full 1024 | Avoid on designs with fine Chinese text: introduces severe double-stroke ghosting |
| Full 1024 tier (`--resolution 1024`) | 1063.5 s (resident) / 1105.9 s (stream) | 14.29 GiB (resident) / 3.07 GiB (stream) | 1024 reference | Only reliable option for sharp hairlines and small CJK strokes; verify plan at 512 first |

Subtitle layer (`L2`, "周五晚七点 · 南山旧书店") detail comparison across 512 tier, 512→1024 warm-start (`--refine-from`), and full 1024 tier:

![Detail comparison of 512 tier, 512-to-1024 warm-start ghosting, and full 1024 tier on fine subtitle typography](../../../resources/assets/model-usage/ming-image-0.2-design-layer/en/08-512-vs-refine-vs-1024-text.jpg)

Tip: Because the decomposition model's guidance formulation is shifted, the default `--cfg 2.0` is already strong. Keep `--cfg` between `1.5` and `2.0`; pushing above `4.0` causes oversaturated colors and dark halo artifacts along transparent edges.

+++

### 3.7 Two-Model Workflows: Single-Layer Surgical Editing and Editable Delivery

Chaining Ming-Image-0.2-Design and Ming-Image-0.2-Design-Layer handles two common production needs cleanly:

#### 3.7.1 Single-Layer Surgical Editing (Recoloring One Subject with Zero Drift Elsewhere)

Feeding a finished poster straight back into image editing to recolor one item inevitably introduces pixel drift across untouched foreground props, shelves, and header typography (on the bookstore poster, whole-image recoloring of the reader's sweater drifted the untouched left desk lamp by `8.8 / 255`, right bookshelves by `6.4 / 255`, and top header by `4.0 / 255` relative to the source). Extracting the target layer at 1024 tier, editing only that layer, and alpha-compositing it back onto untouched layers confines every pixel change to that single element.

One measured engineering detail matters here: when the isolated subject floats freely with empty margins on all four sides, `--transparent` returns native `alpha = 0`. However, when an extracted layer is clipped by foreground occlusion (like the midground reader standing behind the reading table here) or touches a canvas edge, Design's edit mode keeps the subject pixel-aligned while falling back to a flat opaque backdrop. For pure color or material swaps that preserve the silhouette, clean weak alpha residue (`alpha < 15 -> 0`) before editing and, if the edited output falls back to an opaque backdrop, inherit the cleaned original layer's alpha channel for lossless recompositing:

```{code-cell}
# Purpose: Demonstrate single-layer surgical editing on the 1024-tier bookstore midground reader layer (L4), recoloring only the oatmeal knit cardigan to burgundy wool while leaving lamp, shelves, and text untouched
# Focus: Untouched left lamp and right bookshelves measure 0.00 / 255 drift; if an occluded layer returns an opaque flat backdrop, inheriting the cleaned L4 alpha channel restores exact transparency
# Corresponds to figure below: [Original poster, whole-image recolor, edited L4, and recomposited result]
import os, subprocess
import numpy as np
from pathlib import Path
from PIL import Image

OUT = Path("./outputs/usage_layer/surgical_edit")
OUT.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONPATH": "./Phosphene/scripts"}

# Assume poster_1024_dir holds the completed 1024-tier 5-layer bookstore split; layer-04.png is the midground reader
poster_1024_dir = Path("./outputs/layer_demo/poster_5L_1024")
orig_l4 = np.asarray(Image.open(poster_1024_dir / "layer-04.png").convert("RGBA")).copy()
clean_alpha = np.where(orig_l4[:, :, 3] < 15, 0, orig_l4[:, :, 3]).astype(np.uint8)

# Pre-clean weak background alpha residue to transparent white before sending to Design edit mode
clean_ref = orig_l4.copy()
clean_ref[clean_alpha == 0] = [255, 255, 255, 0]
clean_ref_path = OUT / "layer_04_clean_ref.png"
Image.fromarray(clean_ref, "RGBA").save(clean_ref_path)

edited_raw = OUT / "layer_04_burgundy_raw.png"
subprocess.run(
    [
        ".venv/bin/python", "-m", "ming_image.run",
        "--model", "./models/Ming-Image-0.2-Design-MLX",
        "--input-image", str(clean_ref_path),
        "--prompt", (
            "cutout PNG, alpha=0 outside the object. Keep the exact hand-drawn watercolor illustration style, "
            "young reader's face, hairstyle, side profile pose, hands, open hardcover book, size, and exact position "
            "on the canvas unchanged. Change only the oatmeal knit cardigan into a deep burgundy-crimson wool knit "
            "cardigan with wooden buttons, matching soft warm studio shading. Preserve the clean transparent background "
            "around the subject with generous empty margin."
        ),
        "--width", "864", "--height", "1152", "--steps", "12", "--seed", "707",
        "--low-memory", "full", "--out", str(edited_raw),
    ],
    env=env,
    check=True,
)

# If an occluded/clipped layer falls back to a flat opaque backdrop, reuse the cleaned original layer alpha
ed_arr = np.asarray(Image.open(edited_raw).convert("RGBA")).copy()
if (ed_arr[:, :, 3] < 10).mean() < 0.05:
    ed_arr[:, :, 3] = clean_alpha
edited_l4 = Image.fromarray(ed_arr, "RGBA")
edited_l4.save(OUT / "layer_04_burgundy_rgba.png")

# Recomposite bottom-to-top: replace only layer-04 while keeping shelves, desk lamp, and text untouched
canvas = Image.open(poster_1024_dir / "layer-05.png").convert("RGBA")
for im in [
    edited_l4,
    Image.open(poster_1024_dir / "layer-03.png").convert("RGBA"),
    Image.open(poster_1024_dir / "layer-02.png").convert("RGBA"),
    Image.open(poster_1024_dir / "layer-01.png").convert("RGBA"),
]:
    canvas = Image.alpha_composite(canvas, im)
canvas.save(OUT / "poster_surgical_recomposited.png")
```

![Comparison of whole-image edit drift vs single-layer surgical recoloring with zero drift on untouched regions](../../../resources/assets/model-usage/ming-image-0.2-design-layer/en/07-surgical-single-layer-edit.jpg)

#### 3.7.2 Converting Figma JSON Coordinates to 0–999 Bounding Boxes for `.ora` Delivery

If the source image was generated by Ming-Image-0.2-Design from Figma-style JSON, you do not need to measure coordinates manually: read each foreground element's `(cx, cy, w, h)` from the JSON, convert in reverse order (top foreground down to background) to 0–999 `xyxy` boxes (grouping sibling card rows per Section 3.5), run Design-Layer, and export `.ora`:

```{code-cell}
# Purpose: Convert normalized Figma JSON (cx, cy, w, h) coordinates from Ming-Image-0.2-Design into 0-999 xyxy bounding boxes for Design-Layer
# Focus: Figma JSON is ordered bottom-to-top; skip the background layer and reverse to top-to-bottom order when building a decomposition prompt
def figma_box_to_bbox_999(cx: float, cy: float, w: float, h: float) -> list[int]:
    x1 = max(0, min(999, int(round((cx - w / 2.0) * 999))))
    y1 = max(0, min(999, int(round((cy - h / 2.0) * 999))))
    x2 = max(0, min(999, int(round((cx + w / 2.0) * 999))))
    y2 = max(0, min(999, int(round((cy + h / 2.0) * 999))))
    return [x1, y1, x2, y2]

print("hero_right ->", figma_box_to_bbox_999(0.745, 0.365, 0.43, 0.44))
print("bottom_row ->", figma_box_to_bbox_999(0.50, 0.785, 0.91, 0.27))
```

Related use cases: the same multi-layer occlusion inpainting supports 2.5D parallax motion prep (splitting foreground, midground, and background across 4 – 6 layers for Z-axis camera moves in After Effects) and multi-language e-commerce localization (lifting promotional copy layers while keeping studio product photography intact for native font overlays).

+++

## Part 4: FAQ (Symptom-to-Fix Lookup)

- A rear cape or long back hair covers the character's torso after recompositing.
  Check layer numbering. Layer 1 always renders on top; list torso, outer garments, and handheld props before back hair and rear capes (see Section 3.3).
- Splitting a UI screenshot pulls every card's text into Layer 1.
  Stop using plain prose for UI layouts. Pin the header, metric card group, and chart with 0–999 bounding boxes so each widget keeps its own text (see Section 3.2).
- The middle card of a 3-card row comes out completely blank.
  Do not box three tightly spaced sibling cards individually at 512 tier; group the whole row into one row-level bounding box and slice individual cards by pixel grid afterward (see Section 3.5).
- Thin 1–2 px decorative hairlines or small Chinese subtitle strokes fade out or ghost.
  512 tier has a spatial resolution limit for 1–2 px lines. Verify your plan at 512 tier first, then reuse `conditions.safetensors` to run full `--resolution 1024`; avoid `--refine-from` warm-starting on fine small text (see Section 3.6).
- Upstream PyTorch CLI outputs 5 layers even though `--num-layers 8` was passed.
  Check that your prompt file starts with both `Decompose this image into 8 layers` and `Number of layers: 8`.
- Decomposition runs slowly or hits memory pressure on a 16 GB Mac.
  Use streaming BF16 (`--stream-dit --stream-refiners --ffn-chunk 2048 --vae-eval-resnets`, ~1.14 GiB DiT peak at 512 / ~3.07 GiB at 1024) instead of `--dit-bits 8`. On 24–48 GB Macs in resident mode, add `--cfg-reuse 2` for ~15% speedup, and keep layer counts within 3 – 9.
- Colors look scorched or dark halos appear along transparent edges.
  Lower `--cfg` into the `1.5` – `2.0` range; the model's shifted guidance formula overshoots above `4.0`.

+++

## Related Documents & Asset Notes

- All visual examples in this guide were decomposed from locally synthesized original artwork without external copyrighted reference images.
- Deployment guide: [Ming-Image-0.2-Design-Layer on Apple Silicon Mac (MLX) Deployment Guide](../../local-deploy/ming-image-0.2-design-layer/mac-mlx-ming-image-0-2-design-layer.ipynb)
- Companion generation guide: [Ming-Image-0.2-Design Usage & Prompting Guide](../ming-image-0.2-design/ming-image-0-2-design.ipynb)
