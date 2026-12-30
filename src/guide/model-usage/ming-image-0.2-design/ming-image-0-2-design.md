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

# Ming-Image-0.2-Design Usage & Prompting Guide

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
> This guide documents practical prompting patterns and measured findings rather than a single universal best practice. If you plan to use the model in production workloads, obtain API access via [ant-ling.com](https://www.ant-ling.com/) or the [Ant Ling MaaS Platform](https://maas.antdigital.com/models/) and run evaluations on your own tasks to verify each configuration.

If you have not deployed the model locally yet, start with the [Ming-Image-0.2-Design on Apple Silicon Mac (MLX) Deployment Guide](../../local-deploy/ming-image-0.2-design/mac-mlx-ming-image-0-2-design.ipynb). To decompose finished designs into editable transparent layers, see the companion [Ming-Image-0.2-Design-Layer Usage & Decomposition Guide](../ming-image-0.2-design-layer/ming-image-0-2-design-layer.ipynb).

+++

## Part 1: Problem & Background

Visual design image generation models are more sensitive to prompt structure, reference image alpha channels, and resolution tiers than plain text models. For the exact same concept, casual natural-language prose and structured layout JSON can differ sharply in spelling accuracy, margin discipline, and unsolicited decorative icons. In image editing mode, whether the reference PNG carries a true transparent background, how unchanged anchors are stated, and whether you change the random seed all directly shape the output. Obtaining repeatable results on real design tasks usually takes a few controlled iterations.

This guide covers the following model and runtime setup:

- Model: Ming-Image-0.2-Design (combining an ~17.0B vision-language encoder, a 1.3B conditioning bridge, a 6.15B diffusion backbone, and a 4-channel RGBA VAE; the local MLX setup uses 8-bit language encoder weights with a full-precision BF16 diffusion backbone)
- Inference stack: pure Python MLX (Phosphene `ming_image` CLI and Python API), with cross-framework notes for upstream PyTorch, ComfyUI, and DiffSynth-Studio where defaults differ

+++

## Part 2: Quick Reference

### Do's and Don'ts Comparison

| Scenario | Do | Don't | Impact |
| :--- | :--- | :--- | :--- |
| Multi-block posters, web landing pages, or tables with exact Chinese/English copy | Use two-key Figma-style structured JSON (`canvas_settings` + `layers`), quoting each rendered string once in full | Pack all regions, colors, and copy into one long prose paragraph, or repeat the same heading in explanatory clauses | Explicit coordinates and hierarchy assign region ownership. Long prose encourages unsolicited clipart and causes text typos or duplicated strings |
| Editing an existing character or object to output a transparent background (RGBA) | Cut out the reference background to true `alpha = 0` first, pass `--transparent`, and leave generous empty margin around the subject | Pass an opaque white or photo-backdrop reference and rely on transparent prompt prefixes alone | In edit mode, the RGBA VAE encoder carries the reference's alpha channel directly into generation. An opaque reference locks the output to an opaque background even with `--transparent` |
| Keeping small reference accessories (hairpins, earrings, brooches) accurate | Describe the accessory positively as small, understated, and copied verbatim from the reference | Decompose the geometry into evocative nouns (e.g., "twin-forked") or append negative bans ("do NOT draw a fork, wrench, or scissors") | The tokenizer has no dedicated negative-suppression mechanism; naming forbidden objects activates them in attention. Close-up crops easily turn a hairpin into a literal fork or wrench |
| Applying a new brand label onto a bottle or package | Generate or prepare a blank unprinted transparent bottle first, then combine it with the transparent logo via dual-reference editing | Feed a bottle that already carries large printed text directly into relabeling | Reference latents inherit pixel-level surface texture. Relabeling over existing print lets old letters bleed through the new label and often collapses transparent alpha |
| Borrowing watercolor/painting brushwork and palette without locking composition | Skip reference VAE latents via Python (`ref_latents=None`), or disconnect the edit node's VAE input in ComfyUI, keeping vision-language input only | Run default dual-path CLI editing on a reference with strong architectural lines or framing | Default editing spatially aligns reference latents to the same canvas positions. Without disconnecting `ref_latents`, walls, doorways, and framing stay locked in place and runtime nearly doubles |
| Designing packaging, cards, or infographics with dense multi-line small text | Switch to `--tier high` (2048 tier) at 12 steps | Squeeze tiny English footnotes into corners at the 1024 tier (e.g., `1280×720`) | Too few pixels are allocated per tiny glyph at 1024 tier. Small English words drift or drop strokes; switching to 2048 tier restores sharp legible strokes |
| Re-editing a newly generated image at the exact same dimensions | Pass a new `--seed` explicitly | Reuse the exact `--seed` that generated the source image at identical width and height | Reusing the identical initial noise trajectory at matching dimensions interferes with reference latents and can introduce periodic stripes or color banding |

### Task Selection Guide

| Your Task | Recommended Approach |
| :--- | :--- |
| Multi-block web pages, posters, 4-panel grids, or structured pricing tables | Prompt: Figma-style JSON with `canvas_settings` and bottom-to-top `layers`; split tables into one `table_row` layer per row<br>Flags: `--tier standard --steps 12` for regular layouts; `--tier high` (2048) for fine multi-line text |
| Creating standalone transparent-background products, logos, or character sheets from scratch | Prompt: describe subject and material, centering it with generous empty margins and no floor shadow<br>Flags: `--transparent` (auto-prepends upstream RGBA trigger prefix), `--steps 12` |
| Generating multi-pose transparent sprites for one consistent character | Reference: must be an `alpha = 0` transparent PNG (cut out white backgrounds first)<br>Prompt: lock face, hair, and outfit at the start; anchor small accessories positively to the reference; request full body with generous 4-sided margin<br>Flags: single `--input-image`, `--transparent --steps 12`, fresh `--seed` per pose |
| Preserving facial identity while changing lighting, time of day, or background | Reference: single `--input-image`<br>Prompt: state preserved face, hair, expression, and outfit first, followed by new light direction, color temperature, and background bokeh<br>Flags: `--steps 12`, fresh `--seed` |
| Wrapping a transparent logo onto a product or blending two subjects into one scene | Reference: two `--input-image` flags; start from a blank unprinted product photo when relabeling, and keep both references near the target aspect ratio<br>Prompt: explicitly state what Image 1 and Image 2 contribute plus shared lighting and perspective<br>Flags: `--steps 12`, fresh `--seed` |
| Transferring painting brushwork and palette to a completely new composition | API: use Python `MingImageEngine` with `ref_images=[img]` and `ref_latents=None` in `denoise()` (or disconnect VAE input in ComfyUI)<br>Prompt: describe the new subject and composition clearly while matching the reference's wash and palette<br>Flags: `--steps 12` (~half the runtime of default dual-path editing) |
| Painterly watercolor, impasto oil, or ink illustrations with expressive brushwork | Prompt: skip rigid JSON rectangles; write layered natural-language prose covering foreground, midground, background, texture, and negative space<br>Flags: `--tier standard --steps 12` (6 – 8 steps for draft exploration) |

+++

## Part 3: Detailed Guides

Before diving into recipes, two architectural facts explain most of Ming-Image-0.2-Design's behavior. First, the tokenizer contains no special hidden tokens for layouts or transparency—both Figma JSON and RGBA prefixes work through normal language conditioning. Second, in image-edit mode, every reference image flows along two parallel paths: a vision-language path (3-channel RGB only, carrying style, identity, and semantics) and a reference VAE latent path (4-channel RGBA spatially aligned to the target canvas, locking geometry and alpha). Keeping those two paths in mind makes almost every behavior below predictable.

### 3.1 Controlling Multi-Block Layouts and Typography with Figma JSON

When a design combines navigation bars, split hero sections, 4-panel grids, or multi-row comparison tables, plain prose struggles to enforce alignment, clean whitespace, and exact spelling simultaneously. Ming-Image-0.2-Design follows a compact Figma-like JSON schema reliably when you follow four rules:

- Keep only two top-level keys: `canvas_settings` (aspect ratio, resolution, overall backdrop) and `layers` (ordered from bottom background to topmost overlay).
- Specify geometry with normalized center/size strings such as `"cx: 0.50, cy: 0.25, w: 0.88, h: 0.14"`, paired with `hierarchy_and_relation` for placement and `color_specs` for hex colors.
- Quote each visible string exactly once in its owning layer's `description`; avoid spelling the same title again in relational notes to prevent duplicated text.
- For multi-row tables, do not lump the whole table into one layer; write the header and each data row as separate `table_row` layers listing cells left to right.

```{code-cell}
# Purpose: Compare plain prose vs Figma-style JSON at identical seed (seed=501) on a 4-block bilingual coffee landing page, plus demonstrate a row-split 4x4 pricing table
# Focus: Both landing page runs share 1280x720 canvas and seed=501; inspect unsolicited clipart removal and spelling accuracy
# Corresponds to figures below: [Example 1A / Baseline], [Example 1B / Recommended], and [Example 1C / Table]
import json, os, subprocess
from pathlib import Path

OUT = Path("./outputs/usage_design")
OUT.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONPATH": "./Phosphene/scripts"}

# Example 1A (Baseline): plain prose describing the same 4-block coffee landing page
plain_prompt = (
    "Design a clean minimal specialty coffee web landing page in 16:9 ratio on warm off-white #FAF7F2 background. "
    "Top navigation bar with brand 'MORNING DRIP' on the left and links 'ROASTS', 'BREW GUIDE', 'JOURNAL' on the right. "
    "Hero section split left and right: left has small label 'AUTUMN MICRO-LOT', large Chinese serif title '晨光手冲', "
    "subtitle '小批次浅中烘焙 · 产区直达风味', and dark button '探索豆单'; right has a rounded studio photo of a ceramic pour-over dripper. "
    "Bottom row has 3 equal cards: '01 · 埃塞俄比亚 / 耶加雪菲日晒 / 白桃·茉莉花·柑橘', "
    "'02 · 哥伦比亚 / 粉红波旁水洗 / 红柚·焦糖·蜂蜜', '03 · 云南保山 / 高海拔卡蒂姆 / 烤杏仁·黑糖·可可'."
)

# Example 1B (Recommended): two-key Figma-style JSON specifying explicit coordinates and hex palette
figma_landing = {
    "canvas_settings": {
        "aspect_ratio": "16:9",
        "resolution": "1280x720",
        "background": "Clean editorial specialty coffee web page on #FAF7F2 warm off-white background",
    },
    "layers": [
        {
            "id": "bg",
            "type": "background",
            "coordinates": "cx: 0.50, cy: 0.50, w: 1.00, h: 1.00",
            "color_specs": "#FAF7F2",
            "description": "Flat warm off-white editorial webpage background.",
        },
        {
            "id": "navbar",
            "type": "navigation_bar",
            "coordinates": "cx: 0.50, cy: 0.065, w: 0.92, h: 0.075",
            "color_specs": "text #1E1A17, divider #E6DDD2",
            "hierarchy_and_relation": "Top horizontal header spanning full content width with a subtle bottom hairline.",
            "description": "Left bold brand wordmark 'MORNING DRIP'; right evenly spaced links 'ROASTS', 'BREW GUIDE', 'JOURNAL'.",
        },
        {
            "id": "hero_left",
            "type": "typography_column",
            "coordinates": "cx: 0.275, cy: 0.365, w: 0.44, h: 0.43",
            "color_specs": "eyebrow #A3572A, title #1E1A17, body #5C534B, button #231D1A, button_text #FAF7F2",
            "hierarchy_and_relation": "Left column of the split hero section below navbar.",
            "description": "Vertical stack: uppercase eyebrow 'AUTUMN MICRO-LOT', large Chinese serif heading '晨光手冲', subtitle '小批次浅中烘焙 · 产区直达风味', and rounded pill button '探索豆单'. No extra decorative icons.",
        },
        {
            "id": "hero_right",
            "type": "photo_card",
            "coordinates": "cx: 0.745, cy: 0.365, w: 0.43, h: 0.44",
            "color_specs": "warm sunlit wood and ceramic tones",
            "hierarchy_and_relation": "Right column of the split hero section, vertically aligned with hero_left.",
            "description": "Rounded-corner studio photograph of a minimalist ceramic pour-over coffee dripper brewing over a glass server on a sunlit wooden table.",
        },
        {
            "id": "card_01",
            "type": "info_card",
            "coordinates": "cx: 0.195, cy: 0.785, w: 0.29, h: 0.26",
            "color_specs": "fill #F2ECE3, pill #9E5227, text #1E1A17, sub #6B6157",
            "hierarchy_and_relation": "Left card in a 3-column bottom grid below the hero section.",
            "description": "Clean typography-only card (no illustrations or clipart): small terracotta badge '01 · 埃塞俄比亚', bold title '耶加雪菲日晒', notes '白桃 · 茉莉花 · 柑橘'.",
        },
        {
            "id": "card_02",
            "type": "info_card",
            "coordinates": "cx: 0.50, cy: 0.785, w: 0.29, h: 0.26",
            "color_specs": "fill #F2ECE3, pill #9E5227, text #1E1A17, sub #6B6157",
            "hierarchy_and_relation": "Center card in the 3-column bottom grid.",
            "description": "Clean typography-only card (no illustrations or clipart): small terracotta badge '02 · 哥伦比亚', bold title '粉红波旁水洗', notes '红柚 · 焦糖 · 蜂蜜'.",
        },
        {
            "id": "card_03",
            "type": "info_card",
            "coordinates": "cx: 0.805, cy: 0.785, w: 0.29, h: 0.26",
            "color_specs": "fill #F2ECE3, pill #9E5227, text #1E1A17, sub #6B6157",
            "hierarchy_and_relation": "Right card in the 3-column bottom grid.",
            "description": "Clean typography-only card (no illustrations or clipart): small terracotta badge '03 · 云南保山', bold title '高海拔卡蒂姆', notes '烤杏仁 · 黑糖 · 可可'.",
        },
    ],
}

# Example 1C (Table): split a 4x4 bilingual pricing table into separate header and body table_row layers
figma_table = {
    "canvas_settings": {
        "aspect_ratio": "16:9",
        "resolution": "1280x720",
        "background": "Clean warm ivory paper #F9F6F0, Swiss editorial minimalist UI card style",
    },
    "layers": [
        {"id": "bg", "type": "background", "coordinates": "cx: 0.50, cy: 0.50, w: 1.00, h: 1.00", "color_specs": "#F9F6F0", "description": "Flat warm ivory editorial background."},
        {"id": "header", "type": "typography_group", "coordinates": "cx: 0.50, cy: 0.13, w: 0.88, h: 0.14", "color_specs": "title #1F1B18, accent #9A5B32", "description": "Centered title '手冲咖啡豆订阅方案对比' and small English eyebrow 'ROAST SUBSCRIPTION PLANS'."},
        {"id": "row_head", "type": "table_row", "coordinates": "cx: 0.50, cy: 0.29, w: 0.88, h: 0.11", "color_specs": "fill #26211D, text #F9F6F0", "description": "Four evenly spaced column headers left to right: '订阅方案', '每期豆量', '烘焙风格', '月付价格'."},
        {"id": "row_1", "type": "table_row", "coordinates": "cx: 0.50, cy: 0.44, w: 0.88, h: 0.14", "color_specs": "fill #FFFFFF, border #E5DDD2, text #26211D", "description": "Four aligned cells left to right: '轻享探索', '200g', '浅中烘花果', '¥98 / 月'."},
        {"id": "row_2", "type": "table_row", "coordinates": "cx: 0.50, cy: 0.60, w: 0.88, h: 0.14", "color_specs": "fill #F4ECE1, border #D5B895, text #26211D", "description": "Four aligned cells left to right: '日常手冲', '400g', '双产地拼配', '¥178 / 月'."},
        {"id": "row_3", "type": "table_row", "coordinates": "cx: 0.50, cy: 0.76, w: 0.88, h: 0.14", "color_specs": "fill #FFFFFF, border #E5DDD2, text #26211D", "description": "Four aligned cells left to right: '工作室分享', '1000g', '自由定制', '¥398 / 月'."},
    ],
}

for name, text, seed in [
    ("01a_plain_web", plain_prompt, 501),
    ("01b_figma_web", json.dumps(figma_landing, ensure_ascii=False, indent=2), 501),
    ("01c_figma_table", json.dumps(figma_table, ensure_ascii=False, indent=2), 841),
]:
    pf = OUT / f"{name}.txt"
    pf.write_text(text, encoding="utf-8")
    subprocess.run(
        [
            ".venv/bin/python", "-m", "ming_image.run",
            "--model", "./models/Ming-Image-0.2-Design-MLX",
            "--prompt-file", str(pf),
            "--tier", "standard", "--aspect", "16:9", "--steps", "12", "--seed", str(seed),
            "--low-memory", "llm", "--out", str(OUT / f"{name}.png"),
        ],
        env=env,
        check=True,
    )
```

| Case | Prompt Style | Role | Observed Result |
| :--- | :--- | :--- | :--- |
| Example 1A | Plain prose describing 4 blocks (`seed=501`) | Baseline | Model inserts unsolicited coffee beans and sliced grapefruit into the bottom cards and misspells labels (`埃塞ooo比亚`, `Columbiaa`) |
| Example 1B | Two-key Figma JSON (`seed=501`) | Recommended | All 4 blocks align cleanly, unsolicited clipart disappears, palette and navbar follow spec exactly (~13 s longer due to token count) |
| Example 1C | Row-split 4×4 pricing table JSON | Extended example | Title, English eyebrow, 4 columns × 4 rows, highlighted row, and currency symbols render aligned with zero typos |

![Same-seed comparison of plain prose baseline vs Figma structured JSON landing page](../../../resources/assets/model-usage/ming-image-0.2-design/en/01-figma-json-vs-plain.jpg)

The same schema handles 4-panel bilingual botanical posters and 4×4 comparison tables cleanly:

![Four-seasons bilingual botanical quadrant poster generated with Figma JSON](../../../resources/assets/model-usage/ming-image-0.2-design/02-figma-json-quadrant.jpg)

![Row-split 4x4 bilingual pricing table output](../../../resources/assets/model-usage/ming-image-0.2-design/06-figma-json-table-4x4.jpg)

Note: For expressive watercolor, oil, or traditional ink illustrations, avoid forcing elements into rigid JSON rectangles; layered natural-language prose produces more natural brushwork and spacing.

+++

### 3.2 Native Transparent RGBA Generation and Edit-Mode Alpha Gating

Ming-Image-0.2-Design's VAE natively decodes 4-channel RGBA, but transparent backgrounds behave differently between text-to-image and image-edit modes:

- Text-to-image mode: pass `--transparent` (or prepend one of the 10 upstream RGBA trigger prefixes such as `RGBA, 4-channel, transparent background.`) to generate standalone transparent products, flat logos, or character sheets. Measured transparent coverage runs 71% – 82% with clean edges on dark checkerboards.
- Image-edit mode: when you pass an opaque white-background or real-photo reference, the reference VAE path carries that opaque alpha plane straight into denoising, locking output transparency to `0.0%` even when `--transparent` is set. Cut out the reference background to true `alpha = 0` first (keeping subject RGB intact), pass `--transparent`, and request a centered full-body subject with empty margins on all four sides to recover ~75% clean transparency.
- Half-body sticker boundary: feeding an `alpha = 0` reference with a "close-up half-body sticker" prompt produces a die-cut white outline around the subject while preserving outer transparency (~36.6%). If you omit "sticker" and force the torso bottom flush against the canvas edge, the output can occasionally collapse to a solid black opaque background. For borderless cropped half-body cutouts, generate on a clean solid background first and separate the foreground with Ming-Image-0.2-Design-Layer.

```{code-cell}
# Purpose: Verify edit-mode alpha gating by comparing opaque white ref, alpha=0 full-body ref, and alpha=0 half-body sticker ref on the same character
# Focus: Examples 2A and 2B share the exact same prompt and seed (802); only reference background transparency changes, shifting output alpha from 0.0% to 75.7%
# Corresponds to figure below: [Example 2A / Baseline], [Example 2B / Recommended], and [Example 2C / Control]
import os, subprocess
import numpy as np
from pathlib import Path
from PIL import Image

OUT = Path("./outputs/usage_design")
OUT.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONPATH": "./Phosphene/scripts"}

# 1. Generate an original transparent-background base character with 4-sided margin
base_rgba = OUT / "02_char_base_rgba.png"
subprocess.run(
    [
        ".venv/bin/python", "-m", "ming_image.run",
        "--model", "./models/Ming-Image-0.2-Design-MLX",
        "--prompt", (
            "Full-body anime character standing illustration in clean cel-shaded watercolor lineart: "
            "a gentle young woman astronomer with shoulder-length slate-blue hair, warm amber eyes, "
            "thin round gold glasses, and one tiny minimalist gold crescent-moon hairpin clipped quietly on her left bangs. "
            "She wears a cream knitted cardigan over a white collared blouse, a dark navy pleated midi skirt, "
            "white socks, and brown loafers, holding a small leather-bound star atlas lightly with both hands. "
            "Centered full-body from head to shoes with generous empty space on all four sides, crisp edges, no cast floor shadow."
        ),
        "--transparent", "--width", "832", "--height", "1248", "--steps", "12", "--seed", "801",
        "--low-memory", "llm", "--out", str(base_rgba),
    ],
    env=env,
    check=True,
)

# 2. Flatten a copy onto solid white so subject RGB pixels are identical between 2A and 2B
im_rgba = Image.open(base_rgba).convert("RGBA")
opaque_ref = OUT / "02_char_opaque_white.png"
Image.alpha_composite(Image.new("RGBA", im_rgba.size, (255, 255, 255, 255)), im_rgba).convert("RGB").save(opaque_ref)

# Same pose prompt (reproduces the measured comparison figure verbatim; English translation: keep face, slate-blue hair, gold glasses,
# outfit, and tiny gold hairpin copied from the reference; full-body waving pose holding the blue star atlas, centered with generous 4-sided margin)
pose_prompt = (
    "保持参考图中同一位星象学徒少女的五官、灰蓝色及肩短发、细圆金丝眼镜与全套穿搭（米白针织开衫、白衬衫、深蓝百褶中裙、白袜与棕色乐福鞋）严格一致；"
    "发际那枚极小巧克制、轮廓简净的金色小发饰尺寸与形状严格照抄参考图原样。"
    "改为全身轻快迈步并抬起右手轻轻挥手打招呼的姿态，左手自然抱着蓝色封面的星图笔记，表情温和微笑。画面为完整全身立绘，角色悬浮居中，上下左右四边留足干净空白，不要裁切脚部或头顶，不要地面阴影。"
)

# 3. Run the three controlled cases: 2A (opaque white ref), 2B (alpha=0 full-body), 2C (alpha=0 half-body sticker)
for tag, ref_path, prompt, seed in [
    ("02a_opaque_ref", opaque_ref, pose_prompt, 802),
    ("02b_alpha0_fullbody", base_rgba, pose_prompt, 802),
    ("02c_alpha0_sticker", base_rgba,
     "保持参考图中同一位少女的五官、灰蓝色短发、金丝眼镜、小巧金色发饰与米白开衫穿搭严格一致，发饰尺寸与形状严格照抄参考图原样。"
     "构图改为近景半身贴纸：腰部以上出镜，人物躯干底部直接延伸并裁切在画面最下缘，她微笑着用右手轻扶眼镜框。", 803),
]:
    out_p = OUT / f"{tag}.png"
    subprocess.run(
        [
            ".venv/bin/python", "-m", "ming_image.run",
            "--model", "./models/Ming-Image-0.2-Design-MLX",
            "--input-image", str(ref_path), "--prompt", prompt,
            "--transparent", "--width", "832", "--height", "1248", "--steps", "12", "--seed", str(seed),
            "--low-memory", "llm", "--out", str(out_p),
        ],
        env=env,
        check=True,
    )
    a = np.asarray(Image.open(out_p).convert("RGBA"))[:, :, 3]
    print(f"{tag:22s} | transparent(<10): {(a < 10).mean() * 100:.1f}%")
```

Three native RGBA text-to-image outputs (product bottle, minimal logo, anime character):

![Three native RGBA text-to-image examples on light and dark checkerboards](../../../resources/assets/model-usage/ming-image-0.2-design/en/03-rgba-t2i-examples.jpg)

| Case | Reference Input & Framing | Role | Measured Transparency & Behavior |
| :--- | :--- | :--- | :--- |
| Example 2A | Opaque white reference + `--transparent` | Baseline (avoid) | `0.0%` transparent; output stays locked to a solid white background |
| Example 2B | `alpha = 0` transparent reference + `--transparent` + centered full body | Recommended | `75.7%` transparent; clean hair and shoe edges on dark checkerboard with natural pose change |
| Example 2C | `alpha = 0` transparent reference + `--transparent` + half-body sticker | Control (situational) | `36.6%` transparent; adds a white die-cut sticker outline. For borderless cropped cutouts, generate on a solid background and split with Design-Layer |

![Edit-mode alpha gating comparison between opaque and transparent references](../../../resources/assets/model-usage/ming-image-0.2-design/en/07-edit-alpha-gating-compare.jpg)

Tip: If you only have a white-background reference image, flood-fill only the outer connected white region to `alpha = 0` before editing so white clothing or highlights inside the subject stay intact.

+++

### 3.3 Single- and Dual-Reference Editing: Preventing Text Bleed and Seed Collisions

Four practical rules govern `--input-image` editing quality:

- For single-image relighting or local edits, list all unchanged anchors first (face, hair, pose, outfit), then specify the new light direction, color temperature, and background.
- For dual-reference product relabeling, do not paste a new logo directly over a bottle that already carries large printed text. Relabeling over the printed `COLD BREW` bottle lets old letters (`BREW`) bleed beneath the new emblem and drops output transparency to `0.02%`. Generate a blank unprinted transparent bottle first, then combine the blank bottle and transparent logo in a second dual-reference pass—yielding zero text bleed, natural cylindrical perspective wrap, and `78.1%` clean transparency.
- When passing two references, explicitly state what `Image 1` and `Image 2` supply. If their aspect ratios differ widely, pad the secondary asset with transparent margin to match the target aspect ratio so it is not stretched.
- When editing an image at the exact same width and height as its original generation, always change `--seed` to avoid faint striping or tonal banding.

```{code-cell}
# Purpose: Demonstrate two-step relabeling (generate a blank unprinted glass bottle first, then apply the transparent logo via dual-reference editing)
# Focus: Uses fresh seeds (831, 832) and matched 1:1 RGBA references, eliminating old-text bleed and keeping 78.1% transparency
# Corresponds to figure below: [Example 3B / Recommended]
import os, subprocess
from pathlib import Path

OUT = Path("./outputs/usage_design")
OUT.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONPATH": "./Phosphene/scripts"}

# Step 1: Generate a completely blank glass cold brew bottle on transparent background
blank_bottle = OUT / "03_blank_bottle_rgba.png"
subprocess.run(
    [
        ".venv/bin/python", "-m", "ming_image.run",
        "--model", "./models/Ming-Image-0.2-Design-MLX",
        "--prompt", (
            "Studio product photography of a clean minimalist amber-tinted clear glass cold brew coffee bottle "
            "filled with dark iced coffee and subtle condensation droplets, sealed with a matte black screw cap. "
            "Completely blank smooth glass front with NO label, NO paper sticker, and NO text anywhere on the bottle. "
            "Centered upright with generous clean transparent margin on all four sides."
        ),
        "--transparent", "--tier", "standard", "--aspect", "1:1", "--steps", "12", "--seed", "831",
        "--low-memory", "llm", "--out", str(blank_bottle),
    ],
    env=env,
    check=True,
)

# Step 2: Combine blank bottle (Image 1) and transparent brand emblem (Image 2)
subprocess.run(
    [
        ".venv/bin/python", "-m", "ming_image.run",
        "--model", "./models/Ming-Image-0.2-Design-MLX",
        "--input-image", str(blank_bottle),
        "--input-image", "./outputs/design_demo/04_logo_en_rgba_1024.png",
        "--prompt", (
            "Commercial studio product shot combining Image 1 and Image 2: keep the exact blank glass cold brew bottle, "
            "dark coffee liquid, condensation droplets, matte black cap, and upright studio lighting from Image 1. "
            "Neatly wrap a clean textured cream kraft-paper rectangular label onto the front center of the bottle "
            "featuring the minimalist emblem and typography from Image 2 crisply printed in deep forest green ink, "
            "curving naturally with the cylindrical glass perspective. Preserve the clean transparent background."
        ),
        "--transparent", "--tier", "standard", "--aspect", "1:1", "--steps", "12", "--seed", "832",
        "--low-memory", "llm", "--out", str(OUT / "03_blank_bottle_relabel.png"),
    ],
    env=env,
    check=True,
)
```

| Case | Product Relabeling Workflow | Role | Observed Result |
| :--- | :--- | :--- | :--- |
| Example 3A | Direct dual-ref relabeling over a printed bottle | Baseline (avoid) | Old `BREW` text bleeds beneath the new emblem and transparency collapses to `0.02%` (solid tabletop scene) |
| Example 3B | Pre-generate blank transparent bottle, then dual-ref apply transparent emblem | Recommended | Zero old-text bleed, natural curved kraft label wrap, and `78.1%` clean transparency preserved |

![Comparison of relabeling over printed bottle vs blank-bottle two-step relabeling](../../../resources/assets/model-usage/ming-image-0.2-design/en/09-blank-bottle-relabel-compare.jpg)

+++

### 3.4 Borrowing Style Without Locking Composition: Vision-Only Semantic Reference

When you want to reuse a watercolor or oil painting's brushwork and palette for a completely new scene, passing `--input-image` via the default CLI sends reference VAE latents that pin original walls, doorways, or silhouettes to the same pixel positions—while nearly doubling denoising time.

Calling `MingImageEngine` from Python lets you pass `ref_images=[ref_im]` to `encode_prompt()` while keeping `ref_latents=None` in `denoise()` (equivalent to disconnecting the edit node's VAE port in ComfyUI). The model absorbs brushwork and palette strictly through the vision-language encoder, unlocks full composition freedom, and cuts 12-step runtime in half (measured: 96.4 s down to 47.3 s).

```{code-cell}
# Purpose: Compare default dual-path editing (with ref_latents) vs vision-only style transfer (ref_latents=None) at identical reference and seed
# Focus: Both runs share the watercolor rain-alley reference and seed=821; ref_latents=None halves runtime and unlocks open-lake composition
# Corresponds to figure below: [Example 4A / Baseline] and [Example 4B / Recommended]
import sys, time
from pathlib import Path
from PIL import Image

sys.path.insert(0, "./Phosphene/scripts")
from ming_image.models import MingImageEngine

ref_im = Image.open("./outputs/design_demo/05_watercolor_zh_1152x864.png").convert("RGBA")
prompt = (
    "A small wooden rowboat with a red paper lantern floating on a misty autumn lake, "
    "painted in the exact same gentle East Asian watercolor wash style and warm-cool pigment palette as the reference painting."
)

engine = MingImageEngine(Path("./models/Ming-Image-0.2-Design-MLX"), low_memory="llm", compile_dit=True)
try:
    for tag, use_ref_latents in [("04a_dual_locked", True), ("04b_vlm_only", False)]:
        t0 = time.perf_counter()
        ref_lat = engine.encode_ref_latents([ref_im], width=1152, height=864, crop_to_target_aspect=True) if use_ref_latents else None
        cond, cond2 = engine.encode_prompt(prompt, ref_images=[ref_im])
        lat = engine.denoise(cond, cond2, width=1152, height=864, steps=12, seed=821, ref_latents=ref_lat)
        img = engine.decode(lat)
        out_p = Path("./outputs/usage_design") / f"{tag}.png"
        img.save(out_p)
        print(f"{tag:18s} | use_ref_latents={str(use_ref_latents):5s} | total={time.perf_counter() - t0:.1f}s")
finally:
    engine.close()
```

| Case | Reference Path | Role | Elapsed Time & Composition Behavior |
| :--- | :--- | :--- | :--- |
| Example 4A | Default dual-path (`ref_images` + `ref_latents`) | Baseline | 96.4 s; rowboat is wedged tightly between the original white alley walls and doorway, with the umbrella fixed in place |
| Example 4B | Vision-only (`ref_images`, `ref_latents=None`) | Recommended (style transfer) | 47.3 s (2× faster); preserves watercolor wash, palette, and motifs while opening into a wide misty lake composition |

![Comparison of dual-path layout lock vs vision-only ref_latents=None style transfer](../../../resources/assets/model-usage/ming-image-0.2-design/en/05-vlm-only-style-ref.jpg)

Note: Full-scene prompts (such as an open lake or interior room) still produce opaque scenes even with `ref_latents=None` and transparent prefixes. Use this mode for style transfer and recomposition rather than background removal.

+++

### 3.5 Keeping Small Accessories Stable Across Multi-Pose Character Generations

For generating multiple poses, framings, and lighting setups of one character, a single reference image at 12 steps gives a practical balance of pose freedom and speed (~85 – 110 s per image). The detail that breaks most often is not the face, but small accessories such as hairpins, earrings, or collar pins:

- Do not break small accessories down into suggestive geometric terms (like "twin-forked" or "Y-shaped"), which the model readily enlarges into cutlery or tools.
- Do not add negative bans ("do NOT draw a dinner fork, wrench, or pair of scissors"): naming those concrete nouns activates them directly on the character's hair.
- Instead, use concise positive reference anchoring—stating that the small, clean-silhouette accessory keeps the exact size and shape shown in the reference image.

```{code-cell}
# Purpose: Compare geometric breakdown + negative bans vs pure positive reference anchoring at identical reference and seed (seed=804)
# Focus: Inspect the hairpin crop on the left bangs—Example 5A morphs into a silver wrench-fork, while Example 5B preserves the small gold crescent
# Corresponds to figure below: [Example 5A / Baseline] and [Example 5B / Recommended]
import os, subprocess
from pathlib import Path

OUT = Path("./outputs/usage_design")
env = {**os.environ, "PYTHONPATH": "./Phosphene/scripts"}
base_rgba = OUT / "02_char_base_rgba.png"

# Example 5A (Baseline, avoid): geometric wording plus negative object bans
bad_prompt = (
    "Keep the exact same anime girl, slate-blue hair, round gold glasses, and cream cardigan from the reference image. "
    "Close-up bust portrait in a quiet wooden library, gently smiling while looking at a brass astrolabe. "
    "On her left bangs sits a twin-forked metal hairpin (do NOT draw it as a dinner fork, wrench, or pair of scissors)."
)

# Example 5B (Recommended): pure positive reference anchoring with zero forbidden-object nouns
# (English meaning: keep face, slate-blue hair, round gold glasses, and cream cardigan strictly identical;
# copy the small understated gold hairpin's exact size and shape from the reference; close-up bust portrait in a quiet wooden library holding a brass astrolabe)
good_prompt = (
    "保持参考图中同一位少女的五官、灰蓝色短发、细圆金丝眼镜与米白开衫严格一致；"
    "她刘海上那枚极小巧克制、轮廓简净的金色发饰尺寸与形状严格照抄参考图原样。"
    "构图为安静木质图书馆内的近景半身特写，她面带温和微笑低头端详手中的黄铜星盘，窗外柔和暖光洒落。"
)

for tag, prompt in [("05a_bad_negative_hairpin", bad_prompt), ("05b_good_positive_hairpin", good_prompt)]:
    subprocess.run(
        [
            ".venv/bin/python", "-m", "ming_image.run",
            "--model", "./models/Ming-Image-0.2-Design-MLX",
            "--input-image", str(base_rgba), "--prompt", prompt,
            "--width", "832", "--height", "1248", "--steps", "12", "--seed", "804",
            "--low-memory", "llm", "--out", str(OUT / f"{tag}.png"),
        ],
        env=env,
        check=True,
    )
```

| Case | Hairpin Prompt Wording (`seed=804`) | Role | Observed Close-Up Result |
| :--- | :--- | :--- | :--- |
| Example 5A | `twin-forked` + `do NOT draw it as a dinner fork, wrench, or pair of scissors` | Baseline (avoid) | Hairpin turns into a literal silver wrench-and-fork hybrid on her bangs |
| Example 5B | Pure positive reference anchoring with no forbidden-object nouns | Recommended | Exact small gold crescent shape and scale preserved verbatim |

![Same-seed comparison of negative-ban hairpin artifact vs positive reference anchoring](../../../resources/assets/model-usage/ming-image-0.2-design/en/08-accessory-positive-anchor.jpg)

+++

### 3.6 Dense Small Text, Resolution Tiers, and Step Counts

- Step count selection: use `--steps 6` (~23 s resident / ~26 s streaming) or `--steps 8` (~30 s / ~35 s) for rapid composition screening; keep the default `--steps 12` (~44 s / ~55 s) for final outputs. Increasing to 16 steps adds 23% – 25% time on text-to-image (and nearly 70% on editing) with minimal visual gain.
- Typography resolution boundary: at the 1024 tier (e.g., `1280×720`), medium-to-large headlines, calligraphy, card headers, and table cells render accurately, but tiny corner footnotes (for example `Silicon` drifting to `Silloon`) and distant perspective street signage degrade. Whenever fine multi-line copy matters, switch directly to `--tier high` (2048 tier, e.g., `2048×2048`, ~4.6 min, ~13.3 GiB peak).

![Detail comparison of tiny 1024-tier footnote spelling drift vs sharp 2048-tier bilingual packaging copy](../../../resources/assets/model-usage/ming-image-0.2-design/en/04-1024-tiny-text-vs-2048.jpg)

+++

### 3.7 Cross-Framework Notes and When to Fine-Tune (LoRA)

Two cross-ecosystem notes are worth keeping in mind outside local MLX:

- ComfyUI sampler `shift` default: upstream inference and local MLX run with static `shift = 6.0`, whereas some ComfyUI graphs default to `shift = 3.16`. If ComfyUI contrast or brushwork looks noticeably different from upstream outputs, set `shift` to `6.0` first to compare.
- When to switch to LoRA fine-tuning: prompting plus 1 – 2 reference images covers most layout, transparent-asset, and single-character pose needs. When you need to bake a consistent house visual system, original illustration style, or specific product form factor into the weights without supplying references on every call, use upstream [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio/tree/main/examples/ming_image) to fine-tune LoRA adapters on the 6.15B diffusion backbone (natively supporting 4-channel RGBA training and two-stage low-VRAM split training).

+++

## Part 4: FAQ (Symptom-to-Fix Lookup)

- Unsolicited decorative icons, coffee beans, or fruit clipart appear inside text cards.
  Long natural-language flavor or product terms trigger illustrative doodles. Switch to Section 3.1's Figma JSON layout and explicitly mark those layers `typography-only card (no illustrations or clipart)`.
- Chinese or English text renders with duplicates or typos.
  Confirm that each string appears in quotes only once across all layers (never repeated in relational clauses). If typos appear in tiny corner footnotes at the 1024 tier, switch to `--tier high` (2048 tier).
- `--transparent` was passed in edit mode, yet the output still has a solid white or real-scene background.
  Check whether the `--input-image` reference itself is opaque. In edit mode, cut out the reference background to true `alpha = 0` first and keep empty margin on all four sides (see Section 3.2, Example 2B).
- Old product text bleeds through a new label and the background turns opaque.
  Do not relabel directly over a printed bottle. Generate a blank unprinted transparent bottle first, then combine it with the transparent logo in a second dual-reference pass (see Section 3.3, Example 3B).
- Style transfer keeps copying the reference's walls, doors, or pose positions.
  The default CLI encodes reference VAE latents that lock spatial layout. Use Python `MingImageEngine` with `ref_latents=None` (or disconnect the VAE input in ComfyUI) to transfer brushwork and palette while freeing composition and halving runtime (see Section 3.4).
- Small hairpins or earrings mutate into forks, wrenches, or strange metal tools in close-ups.
  Remove geometric shape breakdowns and all negative bans (`do NOT draw...`). Use concise positive reference anchoring instead (see Section 3.5, Example 5B).
- Faint striping or tonal banding appears when re-editing a generated image at identical dimensions.
  Check whether you reused the original `--seed`; pick a fresh random seed and re-run.

+++

## Related Documents & Asset Notes

- All visual examples in this guide were synthesized locally with Ming-Image-0.2-Design without external copyrighted reference images.
- Deployment guide: [Ming-Image-0.2-Design on Apple Silicon Mac (MLX) Deployment Guide](../../local-deploy/ming-image-0.2-design/mac-mlx-ming-image-0-2-design.ipynb)
- Companion layer-splitting guide: [Ming-Image-0.2-Design-Layer Usage & Decomposition Guide](../ming-image-0.2-design-layer/ming-image-0-2-design-layer.ipynb)
