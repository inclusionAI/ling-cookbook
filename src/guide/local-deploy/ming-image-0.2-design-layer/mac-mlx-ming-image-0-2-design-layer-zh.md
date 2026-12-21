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

# Ming-Image-0.2-Design-Layer on Apple Silicon Mac (MLX) 部署指南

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

Ming-Image-0.2-Design-Layer 是开源单图多图层 RGBA 分解模型（MIT 许可），输入一张完整设计图、插画、界面截图或照片以及拆层说明，可输出多张带透明通道的独立 PNG 图层，并自动补全前景背后被遮挡的底图区域。

本指南演示如何在 Apple Silicon Mac 上使用纯 Python MLX 方案运行 Ming-Image-0.2-Design-Layer（推理代码来自开源项目 [ming-layer-mlx](https://github.com/kikutadev/ming-layer-mlx)，采用 8-bit 共享语言编码模块与 BF16 扩散主干，推理不依赖 PyTorch 或 Transformers）。

- 如果你已经部署了 [Ming-Image-0.2-Design Mac MLX 部署指南](../ming-image-0.2-design/mac-mlx-ming-image-0-2-design-zh.ipynb)，两套模型的 4 片 8-bit 语言模型权重（共 16.11 GiB）SHA-256 逐字节一致，可直接通过符号链接复用，无需重复下载。
- 完成部署后，关于物理前后顺序、0–999 边界框控制、角色绑定拆件、物体消除与高分辨率暖启动精修，请参阅 [Ming-Image-0.2-Design-Layer 使用与拆层调优指南](../../model-usage/ming-image-0.2-design-layer/ming-image-0-2-design-layer-zh.ipynb)。

---

### 设备内存档位、分辨率桶与运行模式选型

单独下载 Ming-Image-0.2-Design-Layer 完整 MLX 权重约需 35 GiB 磁盘空间；复用 Design 的 16.11 GiB 语言分片后，仅需增量 19 GiB（两款模型合装共占 51 GiB）。

| 运行模式参数 | 分辨率档位 | 5 层拆解实测峰值内存（DiT） | 推荐统一内存 | 适用 Mac 设备 |
| :--- | :--- | :--- | :--- | :--- |
| 常驻 BF16 + 融合核（`--fused-projections --packed-qkv --fused-mod-norm`） | 512 档（常用） | 12.82 GiB | ≥ 24 GB | MacBook Pro 24 GB / 36 GB / 48 GB+ |
| 常驻 BF16 + 融合核 | 1024 档（细线精修） | 14.29 GiB | ≥ 32 GB | MacBook Pro 36 GB / 48 GB+ |
| 流式 BF16（`--stream-dit --stream-refiners --ffn-chunk 2048 --vae-eval-resnets`） | 512 档 / 1024 档 | 1.14 – 1.15 GiB（512 档）；3.07 GiB（1024 档） | ≥ 16 GB | MacBook Air / Pro 16 GB / 24 GB |

注：上表流式 BF16 的 1.14 GiB 峰值是在 48 GB 统一内存的 Apple M5 Pro 实机上运行流式参数测得，尚未在 16 GB 实体机上做长时间连续压测。不建议开启 `--dit-bits 8` 动态量化（详见步骤 4 反测结果）。

> [!TIP]
> 环境要求：
> - macOS + Apple Silicon 芯片，Python 3.12，`mlx==0.32.2`；
> - 如已按 [Ming-Image-0.2-Design 部署指南](../ming-image-0.2-design/mac-mlx-ming-image-0-2-design-zh.ipynb) 创建过 `.venv`，可直接复用同一个虚拟环境。

+++

### 步骤 1: 准备环境与拉取 ming-layer-mlx 代码

如果尚未创建虚拟环境，使用 `uv` 创建 Python 3.12 环境，拉取 `ming-layer-mlx` 仓库并安装依赖：

```{code-cell}
# 用途：创建独立 Python 3.12 虚拟环境（若已有 .venv 可跳过创建）、拉取 ming-layer-mlx 并安装依赖
# 关注点：依赖仅包含 mlx、numpy、Pillow 与 tokenizers
!brew install uv 2>/dev/null || pip3 install -U uv
!test -d .venv || uv venv --python 3.12 .venv
!git clone --depth 1 https://github.com/kikutadev/ming-layer-mlx.git ./ming-layer-mlx
!source .venv/bin/activate && uv pip install -r ./ming-layer-mlx/requirements.txt
```

检查模块导入是否正常：

```{code-cell}
# 用途：检查 ming_layer 包与 MLX 环境是否就绪
# 关注点：确认终端正常输出 MLX 版本号且无报错
!PYTHONPATH=./ming-layer-mlx .venv/bin/python -c "import importlib.metadata, ming_layer.pipeline; print('mlx:', importlib.metadata.version('mlx'), '| ming_layer ok')"
```

典型运行输出：

```text
mlx: 0.32.2 | ming_layer ok
```

+++

### 步骤 2: 下载权重、复用共享分片并校验 SHA-256

大文件下载耗时较长，请耐心等待。按你是否已经下载过 `Ming-Image-0.2-Design-MLX` 选择以下两种方式之一：

#### 方式 A：已部署 Design，软链复用 16.11 GiB 语言分片（推荐，仅需增量下载约 19 GiB）

先将 Design 目录中 4 个 SHA-256 逐字节相同的 `llm-q8` 分片软链至 `./ming-layer-mlx/weights/llm/`，再只下载 `official` 与 `dit` 分组：

```{code-cell}
# 用途：复用 Design 目录的 4 个 8-bit 语言分片（省 16.11 GiB），并下载拆层专属的 official 与 dit 权重
# 关注点：下载脚本会自动校验全部文件的字节数与 SHA-256；如已存在同哈希文件会自动跳过
!mkdir -p ./ming-layer-mlx/weights/llm
!for i in 1 2 3 4; do \
  ln -sf "$(pwd)/models/Ming-Image-0.2-Design-MLX/llm-q8-0000${i}-of-00004.safetensors" \
         "./ming-layer-mlx/weights/llm/llm-q8-0000${i}-of-00004.safetensors"; \
done
!PYTHONPATH=./ming-layer-mlx .venv/bin/python -m ming_layer.download_weights --groups official,dit --workers 4
```

#### 方式 B：独立部署 Design-Layer（全量下载约 35 GiB）

如果本机未部署 Design，直接下载全部三个分组即可：

```{code-cell}
# 用途：独立下载 Ming-Image-0.2-Design-Layer 所需的全部 3 组权重并校验 SHA-256
# 关注点：首次全量约 35 GiB，支持中断后重新执行断点续传
!PYTHONPATH=./ming-layer-mlx .venv/bin/python -m ming_layer.download_weights --groups official,llm,dit --workers 4
```

注：校验全部文件无误后，再次运行 `--groups official,llm,dit` 会对每个已存在文件打印 `verified existing ...`。

+++

### 步骤 3: 基础拆层验证与分层预览

下面以 [Ming-Image-0.2-Design 部署指南](../ming-image-0.2-design/mac-mlx-ming-image-0-2-design-zh.ipynb) 步骤 3.1 中生成的近中远三层景深书店活动海报（`01_poster_zh_1024.png`）作为输入，依次验证自然语言 5 层景深拆解、0–999 边界框引导拆层、条件编码缓存复用，以及导出标准 OpenRaster（`.ora`）可编辑分层文件。

下方基础示例默认采用流式 BF16 参数（`--stream-dit --stream-refiners --ffn-chunk 2048 --vae-eval-resnets`），16 GB 统一内存设备也可直接运行（512 档 DiT 峰值约 1.15 GiB）。在 24 GB 及以上统一内存设备上，可将其替换为 `--fused-projections --packed-qkv --fused-mod-norm` 以缩短约 10% 至 20% 耗时。

#### 步骤 3.1: 512 档自然语言 5 层多景深海报拆解

先写入 5 层拆解计划文件 `poster_5layers.txt`（严格按从前到后的物理景深顺序描述每一层），再运行 512 档流式 BF16 拆层：

```{code-cell}
# 用途：编写书店活动海报 5 层景深拆层说明，分别隔离标题印章、副标题细线、近景桌灯画册、中景阅读者与远景书架拱窗
# 关注点：严格按由近及远、由前到后的顺序排布，末层会自动补全前景桌灯与人物遮挡的书架、过道地面与窗景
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
# 用途：调用 ming_layer.pipeline 执行 512 档流式 BF16 五层拆解（输出 448x576 透明单层与复原合成图）
# 关注点：输出目录必须为空目录（脚本为防误覆盖采用 create-only 保护）；目录下会自动产出 conditions.safetensors 供后续复用
!rm -rf ./outputs/layer_demo/poster_5L_512_stream
!PYTHONPATH=./ming-layer-mlx .venv/bin/python -m ming_layer.pipeline \
  --image ./outputs/design_demo/01_poster_zh_1024.png \
  --prompt-file ./outputs/layer_demo/poster_5layers.txt \
  --out ./outputs/layer_demo/poster_5L_512_stream \
  --layers 5 --resolution 512 --steps 12 --cfg 2.0 --seed 42 \
  --stream-dit --stream-refiners --ffn-chunk 2048 --vae-eval-resnets
```

实测 5 层拆解展开预览（流式 BF16 总耗时 177.5 秒，DiT 峰值 1.15 GiB；近景桌灯画册眼镜、中景阅读者与远景书架拱窗分层清晰，L5 自动补全了原本被前景与人物遮挡的书架、过道地面与窗景）：

![中文书店活动海报 5 层透明拆解展开预览](../../../resources/assets/ming-image-0.2-design-layer/01-poster-5layers-strip.jpg)

#### 步骤 3.2: 0–999 边界框引导精确拆层

在拆层说明中使用 0–999 归一化 `xyxy` 坐标框，可以直接指定将近景台灯与中景阅读者各自剥离到独立透明层，其余归入第 3 层背景：

```{code-cell}
# 用途：使用 0-999 归一化边界框（xyxy）定向剥离近景祖母绿台灯与中景阅读者两层，其余归入第 3 层背景
# 关注点：3 层拆解耗时约 119 秒，DiT 峰值仅 0.96 GiB；第 3 层会自动补全两位前景背后的书架、桌面与拱窗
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
# 用途：运行 3 层边界框引导拆层
# 关注点：对比输出目录中的 layer-01.png、layer-02.png 与 layer-03.png，并观察未单设文字层时模型对海报标题的处理
!rm -rf ./outputs/layer_demo/poster_bbox_3L_512
!PYTHONPATH=./ming-layer-mlx .venv/bin/python -m ming_layer.pipeline \
  --image ./outputs/design_demo/01_poster_zh_1024.png \
  --prompt-file ./outputs/layer_demo/poster_bbox_3L.txt \
  --out ./outputs/layer_demo/poster_bbox_3L_512 \
  --layers 3 --resolution 512 --steps 12 --cfg 2.0 --seed 42 \
  --stream-dit --stream-refiners --ffn-chunk 2048 --vae-eval-resnets
```

实测边界框标注与 3 层透明展开预览（总耗时 119.1 秒，DiT 峰值 0.96 GiB；由于未单设文字图层，模型把上下标题与红印章自动并入了首层 L1，中景阅读者 L2 独立无污染，背景层 L3 干净补全了台灯和阅读者身后的书架与木桌）：

![0 到 999 边界框引导 3 层拆解预览](../../../resources/assets/ming-image-0.2-design-layer/02-bbox-3layers-strip.jpg)

#### 步骤 3.3: 条件编码缓存复用（跨模式与跨分辨率）

编码阶段（约 3 秒，峰值 1.54 GiB）产出的 `conditions.safetensors` 只与原图和拆层提示词有关，与分辨率档位、随机种子、采样步数和内存模式无关。验证 512 档分层准确后，传入 `--from-conditions` 即可直接跳过语言视觉编码，切换为常驻加速模式或升级到全量 1024 档位：

```{code-cell}
# 用途：复用步骤 3.1 已生成的 conditions.safetensors，在 24 GB 及以上 Mac 上切换常驻融合核重新去噪，或将 --resolution 改为 1024 跑高清终稿
# 关注点：跳过 MLLM 编码，直接复用条件缓存；如需在 16 GB 设备跑 1024 档，请保留 --stream-dit 等流式参数（DiT 峰值约 3.07 GiB）
!rm -rf ./outputs/layer_demo/poster_5L_512_resident
!PYTHONPATH=./ming-layer-mlx .venv/bin/python -m ming_layer.pipeline \
  --image ./outputs/design_demo/01_poster_zh_1024.png \
  --prompt-file ./outputs/layer_demo/poster_5layers.txt \
  --from-conditions ./outputs/layer_demo/poster_5L_512_stream/conditions.safetensors \
  --out ./outputs/layer_demo/poster_5L_512_resident \
  --layers 5 --resolution 512 --steps 12 --cfg 2.0 --seed 42 \
  --fused-projections --packed-qkv --fused-mod-norm
```

#### 步骤 3.4: 导出可编辑 OpenRaster（`.ora`）分层工程文件

将输出的透明 PNG 打包为标准 `.ora` 文件后，可以直接在 Krita、GIMP 或网页端 Photopea 中打开，保留全部图层名称与正确的叠放顺序，再另存为 `.psd` 交付给下游设计师：

```{code-cell}
# 用途：将 ming_layer.pipeline 输出的多张透明 PNG 打包为标准 OpenRaster (.ora) 分层工程文件
# 关注点：按规范 mimetype 必须以 ZIP_STORED 无压缩方式写在归档首位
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

### 步骤 4: 性能测速、内存模式消融与层数扩展基准

以下脚本读取单次运行生成的 `result.json`，汇总耗时、峰值内存并与基准模式对比像素误差：

```{code-cell}
# 用途：读取已完成的常驻模式与流式模式 result.json，并计算两者复原合成图的逐像素平均误差（MAE）
# 关注点：验证流式 BF16 在削减 91% DiT 峰值内存后画质几乎没有变化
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

典型运行输出（Apple M5 Pro 48 GB，复用条件缓存）：

```text
5L_512_resident | total= 138.8s | dit_peak=12.82 GiB | bucket=[448, 576]
5L_512_stream   | total= 153.2s | dit_peak= 1.14 GiB | bucket=[448, 576]
composite MAE (resident vs stream): 0.61 / 255
```

#### 实机基准汇总（Apple M5 Pro 48 GB，12 步，cfg=2.0）

一、同图 5 层海报（`448×576`）内存与精度模式消融：

| 运行模式 | 实测总耗时 | DiT 峰值内存 | 相对常驻 BF16 合成图平均误差 | 实测建议 |
| :--- | :--- | :--- | :--- | :--- |
| 常驻 BF16 + 融合核 | 138.8 秒 | 12.82 GiB | 基线（0.00） | 24–48 GB 设备日常默认 |
| 流式 BF16（`--stream-dit` 等） | 153.2 秒（+10%） | 1.14 GiB（-91.1%） | 0.61 / 255 | 16 GB 设备或内存紧张时使用 |
| 动态 8-bit 量化（`--dit-bits 8`） | 178.3 秒（+28%） | 7.51 GiB | 0.64 / 255 | 不推荐（比流式 BF16 更慢且占内存更多） |
| 1024 高清全量（常驻，864×1152） | 1063.5 秒（约 17 分 44 秒） | 14.29 GiB | — | 仅在需要保留极细线条与极小文字时使用 |
| 1024 高清全量（流式 BF16，864×1152） | 1105.9 秒（约 18 分 26 秒） | 3.07 GiB | — | 16–24 GB 设备跑 1024 终稿时使用 |

二、512 档常驻融合核下不同层数 `N` 的实测耗时与显存变化：

| 拆分层数 `N` | 典型分辨率桶 | 实测总耗时 | DiT 峰值内存 |
| :--- | :--- | :--- | :--- |
| 3 层 | 448×576 | 117.3 – 119.1 秒 | 12.48 – 12.49 GiB |
| 4 层 | 576×416 / 672×384 | 128.5 – 134.2 秒 | 12.57 – 12.68 GiB |
| 5 层 | 448×576 / 672×384 | 138.8 – 166.5 秒 | 12.74 – 12.82 GiB |
| 6 层 | 448×576 / 576×416 | 154.7 – 217.3 秒 | 12.94 – 12.99 GiB |
| 7 层 | 672×384 | 254.1 秒 | 13.23 GiB |
| 9 层 | 416×640 | 335.8 秒 | 13.58 GiB |

下图展示同一书店海报副标题层（L2，「周五晚七点 · 南山旧书店」）在 512 档与 1024 档下的局部清晰度对比：512 档会把 1 至 2 像素宽的装饰横线弱化，而 1024 档能够完整保留细横线和汉字笔画。

![512 档与 1024 档拆层在副标题和细横线处的细节对比](../../../resources/assets/ming-image-0.2-design-layer/03-512-vs-1024-detail-compare.jpg)

+++

### 步骤 5: 常见问题与运行调优

- 为什么不建议开启 `--dit-bits 8`：在 Apple Silicon MLX 上运行时动态量化引入的反量化开销高于节省的带宽，实测 5 层拆解耗时达 178.3 秒且峰值仍要 7.51 GiB；改用逐层流式 BF16（`--stream-dit --stream-refiners --ffn-chunk 2048 --vae-eval-resnets`）不仅快 25 秒，还能把 DiT 峰值压低到 1.14 GiB。
- 输出目录报 `FileExistsError: create-only output`：为了避免意外覆盖已有分层结果，`ming_layer.pipeline` 要求 `--out` 指向不存在或为空的目录；重新跑同一实验时换用新目录名或先清理旧目录即可。
- 复用 `--from-conditions` 报 `condition provenance mismatch`：条件缓存会自动校验输入图片的 SHA-256 和 `--prompt-file` 文本是否与编码时完全一致；只要原图或拆层文字做过任何修改，去掉 `--from-conditions` 重新编码即可（只需 3 至 4 秒）。
- 1024 高清全量拆层耗时较长怎么规划：建议先在 512 档确认分层计划与前后顺序准确，确认后直接复用 `--from-conditions` 跑全量 `--resolution 1024` 终稿（内存紧张时保留流式 BF16 参数，DiT 峰值仅约 3.07 GiB）；含细小中文字的海报不建议使用 `--refine-from` 暖启动（易出现笔画重影，详见 [Ming-Image-0.2-Design-Layer 使用与拆层调优指南](../../model-usage/ming-image-0.2-design-layer/ming-image-0-2-design-layer-zh.ipynb) 3.6 节）。
- 单次拆层不要设置过多层数：每增加一层，跨层联合注意力的计算量都会明显增长，常规任务建议控制在 3 到 9 层；复杂画面可先按大块拆分，再对局部裁切放大做第二轮细拆（详见拆层调优指南）。
