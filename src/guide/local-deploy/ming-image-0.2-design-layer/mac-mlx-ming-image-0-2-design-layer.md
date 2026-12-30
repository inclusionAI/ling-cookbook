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

# Ming-Image-0.2-Design-Layer on Apple Silicon Mac (MLX) Deployment Guide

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

Ming-Image-0.2-Design-Layer is an open-source single-image multi-layer RGBA decomposition model (MIT License). Given a finished graphic design, illustration, UI screenshot, or photograph along with a layer plan, it outputs independent transparent PNG layers and automatically inpaints occluded background regions behind foreground objects.

This guide shows how to run Ming-Image-0.2-Design-Layer on Apple Silicon Mac using a pure Python MLX stack (inference code from the open-source [ming-layer-mlx](https://github.com/kikutadev/ming-layer-mlx) project, combining shared 8-bit language encoder weights with a full-precision BF16 diffusion backbone, with no PyTorch or Transformers dependency).

- If you already deployed the [Ming-Image-0.2-Design on Apple Silicon Mac (MLX) Deployment Guide](../ming-image-0.2-design/mac-mlx-ming-image-0-2-design.ipynb), the 4 `llm-q8` language encoder shards (16.11 GiB total) are byte-for-byte identical by SHA-256 and can be reused via symlinks without re-downloading.
- Once deployed, see the [Ming-Image-0.2-Design-Layer Usage & Decomposition Guide](../../model-usage/ming-image-0.2-design-layer/ming-image-0-2-design-layer.ipynb) for physical Z-ordering, 0–999 bounding boxes, 2D character rigging splits, object removal, and single-layer surgical editing.

---

### Hardware, Resolution Tier & Memory Mode Matrix

Downloading Ming-Image-0.2-Design-Layer standalone requires about 35 GiB of disk space. Symlinking the 16.11 GiB language shards from Ming-Image-0.2-Design reduces the incremental download to ~19 GiB (~51 GiB combined for both models).

| Execution Mode Flags | Resolution Tier | Measured DiT Peak Memory (5 Layers) | Recommended Unified Memory | Target Mac Hardware |
| :--- | :--- | :--- | :--- | :--- |
| Resident BF16 + fused kernels (`--fused-projections --packed-qkv --fused-mod-norm`) | 512 tier (daily default) | 12.82 GiB | ≥ 24 GB | MacBook Pro 24 GB / 36 GB / 48 GB+ |
| Resident BF16 + fused kernels | 1024 tier (fine detail) | 14.29 GiB | ≥ 32 GB | MacBook Pro 36 GB / 48 GB+ |
| Streaming BF16 (`--stream-dit --stream-refiners --ffn-chunk 2048 --vae-eval-resnets`) | 512 / 1024 tier | 1.14 – 1.15 GiB (512); 3.07 GiB (1024) | ≥ 16 GB | MacBook Air / Pro 16 GB / 24 GB |

Note: The 1.14 – 1.15 GiB and 3.07 GiB streaming BF16 peaks were measured on a 48 GB Apple M5 Pro with streaming flags enabled; extended stress testing on a physical 16 GB Mac has not yet been performed. Avoid `--dit-bits 8` dynamic quantization (see Step 4 benchmarks).

> [!TIP]
> Environment requirements:
> - macOS on Apple Silicon, Python 3.12, `mlx==0.32.2`;
> - If you already created `.venv` in the [Ming-Image-0.2-Design Deployment Guide](../ming-image-0.2-design/mac-mlx-ming-image-0-2-design.ipynb), reuse the same virtual environment.

+++

### Step 1: Set Up Environment and Clone ming-layer-mlx

Create a Python 3.12 virtual environment with `uv` (if not already present), clone `ming-layer-mlx`, and install its dependencies:

```{code-cell}
# Purpose: Create an isolated Python 3.12 virtual environment (if missing), clone ming-layer-mlx, and install dependencies
# Focus: Requires only mlx, numpy, Pillow, and tokenizers
!brew install uv 2>/dev/null || pip3 install -U uv
!test -d .venv || uv venv --python 3.12 .venv
!git clone --depth 1 https://github.com/kikutadev/ming-layer-mlx.git ./ming-layer-mlx
!source .venv/bin/activate && uv pip install -r ./ming-layer-mlx/requirements.txt
```

Verify that `ming_layer` imports cleanly:

```{code-cell}
# Purpose: Verify that the ming_layer package and MLX runtime are ready
# Focus: Confirm the terminal prints the MLX version with no errors
!PYTHONPATH=./ming-layer-mlx .venv/bin/python -c "import importlib.metadata, ming_layer.pipeline; print('mlx:', importlib.metadata.version('mlx'), '| ming_layer ok')"
```

Typical terminal output:

```text
mlx: 0.32.2 | ming_layer ok
```

+++

### Step 2: Download Weights, Reuse Shared Shards, and Verify SHA-256

This download may take several minutes. Please be patient. Choose Option A or Option B depending on whether you already downloaded `Ming-Image-0.2-Design-MLX`:

#### Option A: Reuse 16.11 GiB Language Shards from Design via Symlinks (Recommended, ~19 GiB Incremental)

Symlink the 4 byte-identical `llm-q8` shards from the Design directory into `./ming-layer-mlx/weights/llm/`, then download only the `official` and `dit` weight groups:

```{code-cell}
# Purpose: Symlink the 4 shared 8-bit language shards from Design (saving 16.11 GiB) and download the Layer-specific official and dit groups
# Focus: The downloader verifies byte length and SHA-256 for every file and skips verified existing files automatically
!mkdir -p ./ming-layer-mlx/weights/llm
!for i in 1 2 3 4; do \
  ln -sf "$(pwd)/models/Ming-Image-0.2-Design-MLX/llm-q8-0000${i}-of-00004.safetensors" \
         "./ming-layer-mlx/weights/llm/llm-q8-0000${i}-of-00004.safetensors"; \
done
!PYTHONPATH=./ming-layer-mlx .venv/bin/python -m ming_layer.download_weights --groups official,dit --workers 4
```

#### Option B: Standalone Design-Layer Download (~35 GiB Total)

If Design is not installed locally, download all three weight groups directly:

```{code-cell}
# Purpose: Download all three Ming-Image-0.2-Design-Layer weight groups and verify SHA-256 checksums
# Focus: ~35 GiB total; supports resuming cleanly if interrupted
!PYTHONPATH=./ming-layer-mlx .venv/bin/python -m ming_layer.download_weights --groups official,llm,dit --workers 4
```

Note: Re-running `--groups official,llm,dit` after completion prints `verified existing ...` for every file.

+++

### Step 3: Verify Multi-Layer Decomposition and Preview Outputs

Using the multi-depth bookstore event poster (`01_poster_zh_1024.png`) generated in Step 3.1 of the [Ming-Image-0.2-Design Deployment Guide](../ming-image-0.2-design/mac-mlx-ming-image-0-2-design.ipynb), the checks below verify natural-language 5-layer depth decomposition, 0–999 bounding-box guided extraction, condition-cache reuse, and OpenRaster (`.ora`) export.

The basic examples default to streaming BF16 (`--stream-dit --stream-refiners --ffn-chunk 2048 --vae-eval-resnets`) so 16 GB Macs can run directly (~1.15 GiB DiT peak at 512 tier). On 24 GB+ Macs, replace those flags with `--fused-projections --packed-qkv --fused-mod-norm` to reduce elapsed time by 10% – 20%.

#### Step 3.1: 512-Tier Natural-Language 5-Layer Multi-Depth Poster Decomposition

Write the 5-layer decomposition plan `poster_5layers.txt` (ordered strictly front-to-back by physical depth) and run 512-tier streaming BF16 decomposition:

```{code-cell}
# Purpose: Write a 5-layer front-to-back decomposition plan isolating title/seal, subtitle/hairlines, foreground desk objects, midground reader, and inpainted background
# Focus: Strict front-to-back ordering allows L5 to cleanly inpaint the bookshelves, aisle floor, and sunset window behind foreground elements
from pathlib import Path

Path("./outputs/layer_demo").mkdir(parents=True, exist_ok=True)
Path("./outputs/layer_demo/poster_5layers.txt").write_text(
    "Decompose this image into 5 layers with the following specifications:\n\n"
    "Number of layers: 5\n"
    "Layer 1: The large black serif Chinese headline text '秋夜书店漫游' at the top and the small red circular seal stamp '夜读' at the bottom.\n"
    "Layer 2: The smaller subtitle text '周五晚七点 · 南山旧书店' and its left and right thin horizontal lines.\n"
    "Layer 3: The foreground objects on the wooden reading table: the vintage emerald-green glass shade brass desk lamp, the pair of round spectacles, and the open illustrated hardcover art book.\n"
    "Layer 4: The midground young reader in an oatmeal knit cardigan standing in the bookstore aisle holding and reading an open hardcover book.\n"
    "Layer 5: The remaining background: the tall floor-to-ceiling wooden bookshelves filled with books, the glowing sunset arched window, the overhead pendant lamp, the wooden tabletop surface, and the warm off-white poster border.\n",
    encoding="utf-8",
)
```

```{code-cell}
# Purpose: Run 512-tier streaming BF16 5-layer decomposition (outputs 448x576 RGBA layers and composite.png)
# Focus: The output directory must be empty (create-only guard); also saves conditions.safetensors for subsequent reuse
!rm -rf ./outputs/layer_demo/poster_5L_512_stream
!PYTHONPATH=./ming-layer-mlx .venv/bin/python -m ming_layer.pipeline \
  --image ./outputs/design_demo/01_poster_zh_1024.png \
  --prompt-file ./outputs/layer_demo/poster_5layers.txt \
  --out ./outputs/layer_demo/poster_5L_512_stream \
  --layers 5 --resolution 512 --steps 12 --cfg 2.0 --seed 42 \
  --stream-dit --stream-refiners --ffn-chunk 2048 --vae-eval-resnets
```

Measured 5-layer decomposition preview (streaming BF16: 177.5 s total, 1.15 GiB DiT peak; foreground desk objects, midground reader, and distant bookshelves separate cleanly by depth, and L5 inpaints the occluded bookshelves, aisle floor, and sunset arched window):

![5-layer RGBA decomposition strip of the multi-depth bookstore poster](../../../resources/assets/ming-image-0.2-design-layer/en/01-poster-5layers-strip.jpg)

#### Step 3.2: 0–999 Bounding-Box Guided Extraction

Use normalized 0–999 `xyxy` bounding boxes to pull out specific foreground elements—here the foreground brass lamp and the midground reader—while leaving the rest in Layer 3:

```{code-cell}
# Purpose: Use normalized 0-999 xyxy bounding boxes to isolate the foreground emerald desk lamp and midground reader, assigning everything else to Layer 3
# Focus: 3-layer decomposition takes ~119 s at 0.96 GiB DiT peak; Layer 3 automatically inpaints the bookshelves and tabletop behind both subjects
from pathlib import Path

Path("./outputs/layer_demo/poster_bbox_3L.txt").write_text(
    "Decompose this image into 3 layers with the following specifications:\n\n"
    "Number of layers: 3\n"
    "Layer 1: The foreground element at bbox [10, 405, 365, 810] (normalized 0-999 coordinates on a 1000x1000 scale, xyxy); "
    "target: The vintage emerald-green glass shade brass desk lamp and its cord on the left side of the wooden table.\n"
    "Layer 2: The foreground element at bbox [399, 388, 689, 756] (normalized 0-999 coordinates on a 1000x1000 scale, xyxy); "
    "target: The midground young reader in an oatmeal knit cardigan standing in the aisle reading a hardcover book.\n"
    "Layer 3: The remaining background.\n",
    encoding="utf-8",
)
```

```{code-cell}
# Purpose: Run 3-layer bounding-box guided decomposition
# Focus: Inspect layer-01.png, layer-02.png, and layer-03.png, and note how unallocated poster text behaves when no dedicated text layer is declared
!rm -rf ./outputs/layer_demo/poster_bbox_3L_512
!PYTHONPATH=./ming-layer-mlx .venv/bin/python -m ming_layer.pipeline \
  --image ./outputs/design_demo/01_poster_zh_1024.png \
  --prompt-file ./outputs/layer_demo/poster_bbox_3L.txt \
  --out ./outputs/layer_demo/poster_bbox_3L_512 \
  --layers 3 --resolution 512 --steps 12 --cfg 2.0 --seed 42 \
  --stream-dit --stream-refiners --ffn-chunk 2048 --vae-eval-resnets
```

Measured bounding-box overlay and 3-layer preview (119.1 s total, 0.96 GiB DiT peak; because no separate text layer was declared, the model merged the top title and bottom seal into L1 alongside the lamp, while L2 isolated the midground reader cleanly and L3 inpainted the shelves and desk behind both):

![0 to 999 bounding-box guided 3-layer decomposition preview](../../../resources/assets/ming-image-0.2-design-layer/en/02-bbox-3layers-strip.jpg)

#### Step 3.3: Condition Cache Reuse Across Execution Modes and Resolutions

The `conditions.safetensors` file produced during encoding (~3 s, 1.54 GiB peak) depends only on the input image and prompt text, not on output resolution, random seed, step count, or memory mode. Once 512-tier layering looks right, pass `--from-conditions` to skip vision-language encoding when switching to resident mode or full 1024-tier output:

```{code-cell}
# Purpose: Reuse conditions.safetensors from Step 3.1 to re-run denoising with resident fused kernels on 24 GB+ Macs (or set --resolution 1024 for full HD)
# Focus: Skips MLLM encoding; keep --stream-dit flags if running 1024 tier on 16-24 GB Macs (~3.07 GiB DiT peak)
!rm -rf ./outputs/layer_demo/poster_5L_512_resident
!PYTHONPATH=./ming-layer-mlx .venv/bin/python -m ming_layer.pipeline \
  --image ./outputs/design_demo/01_poster_zh_1024.png \
  --prompt-file ./outputs/layer_demo/poster_5layers.txt \
  --from-conditions ./outputs/layer_demo/poster_5L_512_stream/conditions.safetensors \
  --out ./outputs/layer_demo/poster_5L_512_resident \
  --layers 5 --resolution 512 --steps 12 --cfg 2.0 --seed 42 \
  --fused-projections --packed-qkv --fused-mod-norm
```

#### Step 3.4: Export Editable OpenRaster (`.ora`) Layered Files

Packaging the output RGBA PNGs into standard OpenRaster (`.ora`) lets designers open all named layers in correct Z-order directly inside Krita, GIMP, or Photopea, and re-export to `.psd` if needed:

```{code-cell}
# Purpose: Package ming_layer.pipeline RGBA PNG outputs into a standard OpenRaster (.ora) layered project file
# Focus: Per the OpenRaster spec, mimetype must be the first archive entry stored uncompressed (ZIP_STORED)
import io, zipfile
from pathlib import Path
from PIL import Image

def export_ora(case_dir: Path, labels: list[str], ora_path: Path) -> Path:
    layers = sorted(case_dir.glob("layer-*.png"))
    merged = Image.open(case_dir / "composite.png").convert("RGBA")
    w, h = merged.size
    xml_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<image version="0.0.3" w="{w}" h="{h}">',
        "  <stack>",
    ]
    for idx, lp in enumerate(layers, 1):
        name = labels[idx - 1] if idx - 1 < len(labels) else f"Layer {idx}"
        safe = name.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")
        xml_lines.append(
            f'    <layer name="{safe}" src="data/layer_{idx:02d}.png" '
            'x="0" y="0" opacity="1.0" visibility="visible" composite-op="svg:src-over" />'
        )
    xml_lines += ["  </stack>", "</image>"]

    thumb = merged.copy()
    thumb.thumbnail((256, 256), Image.Resampling.LANCZOS)
    tb, mb = io.BytesIO(), io.BytesIO()
    thumb.save(tb, format="PNG")
    merged.save(mb, format="PNG")

    with zipfile.ZipFile(ora_path, "w") as zf:
        zf.writestr("mimetype", "image/openraster", compress_type=zipfile.ZIP_STORED)
        zf.writestr("stack.xml", "\n".join(xml_lines), compress_type=zipfile.ZIP_DEFLATED)
        for idx, lp in enumerate(layers, 1):
            zf.write(lp, arcname=f"data/layer_{idx:02d}.png", compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("mergedimage.png", mb.getvalue(), compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("Thumbnails/thumbnail.png", tb.getvalue(), compress_type=zipfile.ZIP_DEFLATED)
    return ora_path

out_ora = export_ora(
    Path("./outputs/layer_demo/poster_5L_512_stream"),
    ["L1_TitleAndSeal", "L2_Subtitle", "L3_ForegroundDeskLamp", "L4_MidgroundReader", "L5_BookstoreBG"],
    Path("./outputs/layer_demo/poster_5L_512_stream.ora"),
)
print(f"exported {out_ora} ({out_ora.stat().st_size / 1024:.0f} KB)")
```

+++

### Step 4: Performance Benchmarks, Memory Mode Ablation, and Layer Scaling

Run the snippet below to compare `result.json` metrics and composite pixel MAE between resident and streaming modes:

```{code-cell}
# Purpose: Read result.json from resident and streaming runs and measure pixel-wise MAE between their recomposited outputs
# Focus: Confirms streaming BF16 cuts DiT peak memory by ~91% with negligible pixel drift
import json
import numpy as np
from pathlib import Path
from PIL import Image

for label, d in [
    ("5L_512_resident", Path("./outputs/layer_demo/poster_5L_512_resident")),
    ("5L_512_stream  ", Path("./outputs/layer_demo/poster_5L_512_stream")),
]:
    r = json.loads((d / "result.json").read_text(encoding="utf-8"))
    print(f"{label} | total={r['total_s']:6.1f}s | dit_peak={r['dit_peak_gib']:5.2f} GiB | bucket={r['bucket']}")

a = np.asarray(Image.open("./outputs/layer_demo/poster_5L_512_resident/composite.png").convert("RGB"), dtype=np.float32)
b = np.asarray(Image.open("./outputs/layer_demo/poster_5L_512_stream/composite.png").convert("RGB"), dtype=np.float32)
print(f"composite MAE (resident vs stream): {np.abs(a - b).mean():.2f} / 255")
```

Typical terminal output (Apple M5 Pro 48 GB, reusing cached conditions):

```text
5L_512_resident | total= 138.8s | dit_peak=12.82 GiB | bucket=[448, 576]
5L_512_stream   | total= 153.2s | dit_peak= 1.14 GiB | bucket=[448, 576]
composite MAE (resident vs stream): 0.61 / 255
```

#### Measured Benchmark Summary (Apple M5 Pro 48 GB, 12 Steps, cfg=2.0)

1. Memory and precision ablation on the same 5-layer poster (`448×576` / `864×1152`):

| Execution Mode | Measured Elapsed Time | DiT Peak Memory | Composite MAE vs Resident BF16 | Practical Recommendation |
| :--- | :--- | :--- | :--- | :--- |
| Resident BF16 + fused kernels | 138.8 s | 12.82 GiB | Baseline (0.00) | Daily default on 24–48 GB Macs |
| Streaming BF16 (`--stream-dit`, etc.) | 153.2 s (+10%) | 1.14 GiB (-91.1%) | 0.61 / 255 | Use on 16 GB Macs or under memory pressure |
| Dynamic 8-bit quantization (`--dit-bits 8`) | 178.3 s (+28%) | 7.51 GiB | 0.64 / 255 | Avoid (slower and uses more memory than streaming BF16) |
| Full 1024 tier (resident, 864×1152) | 1063.5 s (~17m 44s) | 14.29 GiB | — | Use when preserving 1–2 px hairlines and small text |
| Full 1024 tier (streaming BF16, 864×1152) | 1105.9 s (~18m 26s) | 3.07 GiB | — | Use for 1024 final passes on 16–24 GB Macs |

2. Layer count `N` scaling at 512 tier with resident fused kernels:

| Number of Layers `N` | Typical Resolution Bucket | Measured Elapsed Time | DiT Peak Memory |
| :--- | :--- | :--- | :--- |
| 3 layers | 448×576 | 117.3 – 119.1 s | 12.48 – 12.49 GiB |
| 4 layers | 576×416 / 672×384 | 128.5 – 134.2 s | 12.57 – 12.68 GiB |
| 5 layers | 448×576 / 672×384 | 138.8 – 166.5 s | 12.74 – 12.82 GiB |
| 6 layers | 448×576 / 576×416 | 154.7 – 217.3 s | 12.94 – 12.99 GiB |
| 7 layers | 672×384 | 254.1 s | 13.23 GiB |
| 9 layers | 416×640 | 335.8 s | 13.58 GiB |

Detail comparison on the bookstore poster subtitle layer (`L2`, "周五晚七点 · 南山旧书店"): the 512 tier softens 1–2 px horizontal rules, whereas the full 1024 tier preserves sharp rules and clean character strokes.

![512-tier vs 1024-tier decomposition detail on subtitle hairlines and small strokes](../../../resources/assets/ming-image-0.2-design-layer/en/03-512-vs-1024-detail-compare.jpg)

+++

### Step 5: Troubleshooting & Runtime Tuning

- Why you should avoid `--dit-bits 8`: on Apple Silicon MLX, runtime dequantization overhead exceeds the memory bandwidth saved (178.3 s and 7.51 GiB peak for 5 layers). Layer-by-layer streaming BF16 (`--stream-dit --stream-refiners --ffn-chunk 2048 --vae-eval-resnets`) is 25 s faster and cuts DiT peak memory down to 1.14 GiB.
- `FileExistsError: create-only output`: to prevent overwriting prior splits, `ming_layer.pipeline` requires `--out` to point to a non-existent or empty directory. Pick a new output path or remove the previous directory before re-running.
- `condition provenance mismatch` when reusing `--from-conditions`: the cache validates both the input image SHA-256 and exact `--prompt-file` contents. Whenever either changes, drop `--from-conditions` to re-encode (takes only 3 – 4 s).
- Planning around 1024-tier runtime: verify your layer plan and Z-order at 512 tier first, then reuse `--from-conditions` to run a full `--resolution 1024` final pass (keep streaming BF16 flags to hold DiT peak around 3.07 GiB). Do not use `--refine-from` warm-starting on designs with fine Chinese text, as it introduces visible double-stroke ghosting (see Section 3.6 of the [Ming-Image-0.2-Design-Layer Usage & Decomposition Guide](../../model-usage/ming-image-0.2-design-layer/ming-image-0-2-design-layer.ipynb)).
- Keep single-pass layer count reasonable: cross-layer joint attention scales quickly with `N`. Keep routine jobs to 3 – 9 layers; for dense layouts, split coarse regions first and crop/process sub-blocks separately (see the usage guide).
