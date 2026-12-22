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

# Ming-Image-0.2-Design on Apple Silicon Mac (MLX) 部署指南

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

Ming-Image-0.2-Design 是开源视觉设计图像生成模型（MIT 许可），包含约 17.0B MoE 语言视觉编码模块（每个词元激活约 0.79B）、1.3B 条件桥接模块、6.15B 扩散主干以及 4 通道透明编解码器（RGBA VAE），支持中英文排版、原生透明底输出、单图与多图参考编辑，以及最高 2048 像素级别的高清生成。

本指南演示如何在 Apple Silicon Mac 上使用纯 Python MLX 方案运行 Ming-Image-0.2-Design（推理代码来自开源项目 [Phosphene](https://github.com/mrbizarro/Phosphene)，权重采用 8-bit 语言编码模块与 BF16 全精度扩散主干，推理过程无需安装 PyTorch 或 Transformers）。

- 如需继续部署配套的单图多图层分解模型，请参考 [Ming-Image-0.2-Design-Layer Mac MLX 部署指南](../ming-image-0.2-design-layer/mac-mlx-ming-image-0-2-design-layer-zh.ipynb)（两套模型可以共享 16.11 GiB 的 8-bit 语言模型分片）。
- 完成部署后，关于结构化排版、透明底编辑控制、参考图一致性和避坑经验，请参阅 [Ming-Image-0.2-Design 使用与提示词调优指南](../../model-usage/ming-image-0.2-design/ming-image-0-2-design-zh.ipynb)。

---

### 设备内存档位与运行模式选型

本地 MLX 权重包含 20 个固定文件（含图像编辑所需的视觉塔与透明编码器），总磁盘占用约 32 GiB。不同内存容量的 Mac 可通过 `--low-memory` 切换加载方式：

| 运行模式参数 | 权重加载方式 | 1024 档实测峰值内存 | 推荐统一内存 | 适用 Mac 设备 |
| :--- | :--- | :--- | :--- | :--- |
| `--low-memory llm` | 编码完成后释放语言模块，扩散主干常驻内存 | 12.15 – 12.24 GiB | ≥ 24 GB | MacBook Pro 24 GB / 36 GB / 48 GB+ |
| `--low-memory full` | 语言模块与扩散主干均逐层流式加载 | 4.23 GiB（去噪阶段 2.20 GiB） | ≥ 16 GB | MacBook Air / Pro 16 GB |

注：上表 `--low-memory full` 的 4.23 GiB 峰值是在 48 GB 统一内存的 Apple M5 Pro 实机上通过流式参数测得，尚未在 16 GB 实体机上做长时间连续压测。不建议使用 `--low-memory off`（详见步骤 4 实测对照）。

> [!TIP]
> 环境要求：
> - macOS + Apple Silicon 芯片，Python 3.12，`mlx >= 0.32`；
> - 磁盘预留空间不少于 35 GiB（如果后续还要一起部署 Ming-Image-0.2-Design-Layer，两套共享分片后合计约 51 GiB）；
> - 推荐使用 `uv` 创建独立虚拟环境，避免触碰系统 Python 环境。

+++

### 步骤 1: 准备 Python 虚拟环境与推理代码

在工作目录创建独立的 Python 3.12 虚拟环境，安装纯 Python MLX 推理所需的 5 个依赖库，并拉取推理脚本：

```{code-cell}
# 用途：安装 uv（如尚未安装）、创建独立虚拟环境、安装 MLX 推理依赖并拉取推理代码
# 关注点：不需要安装 torch 或 transformers，仅保留 mlx、pillow、numpy、safetensors 和 tokenizers
!brew install uv 2>/dev/null || pip3 install -U uv
!uv venv --python 3.12 .venv
!source .venv/bin/activate && uv pip install -U mlx pillow numpy safetensors tokenizers
!git clone --depth 1 https://github.com/mrbizarro/Phosphene.git ./Phosphene
```

检查当前虚拟环境中的 MLX 版本以及是否能正常导入推理模块：

```{code-cell}
# 用途：检查 MLX 版本与推理入口是否就绪
# 关注点：确认终端正常输出 MLX 版本号且没有缺失依赖报错
!PYTHONPATH=./Phosphene/scripts .venv/bin/python -c "import importlib.metadata, ming_image.run; print('mlx:', importlib.metadata.version('mlx'), '| runner ok')"
```

典型运行输出：

```text
mlx: 0.32.2 | runner ok
```

+++

### 步骤 2: 下载权重并校验 SHA-256

权重总计约 32 GiB（含 `amarck/Ming-Image-0.2-Design-MLX` 的 18 个基础文件，以及从官方仓库 `inclusionAI/Ming-Image-0.2-Design` 提取的 `vision.safetensors` 与 `vae_encoder.safetensors`）。大文件下载耗时较长，请耐心等待。

使用自带脚本下载并逐文件校验 SHA-256（支持断点续传）：

```{code-cell}
# 用途：拉取 Ming-Image-0.2-Design 的 20 个 MLX 权重文件并自动执行 SHA-256 完整性校验
# 关注点：约 32 GiB，首次下载耗时取决于带宽；中断后重新运行同一命令即可续传
!PYTHONPATH=./Phosphene/scripts .venv/bin/python -m ming_image.fetch \
  --dir ./models/Ming-Image-0.2-Design-MLX
```

如果本地网络访问 Hugging Face 较慢，可以先将环境变量指向镜像站，再用 `curl` 或镜像下载脚本把这 20 个文件拉取到 `./models/Ming-Image-0.2-Design-MLX`，最后运行 `--check` 校验所有文件的 SHA-256：

```{code-cell}
# 用途：仅执行全量 SHA-256 校验，不重复下载
# 关注点：确认输出 verified 且返回码为 0，说明 20 个权重文件完整无损
!PYTHONPATH=./Phosphene/scripts .venv/bin/python -m ming_image.fetch \
  --dir ./models/Ming-Image-0.2-Design-MLX \
  --check
```

典型运行输出：

```text
[ming-image] verified ./models/Ming-Image-0.2-Design-MLX
```

+++

### 步骤 3: 基础能力验证与成图预览

下面通过 4 个基础样例验证文生图、原生透明底输出、2048 高清排版和参考图编辑是否运行正常。默认命令使用 `--low-memory llm`（24 GB 及以上 Mac）；如果你的设备是 16 GB 统一内存，将命令中的 `--low-memory llm` 改为 `--low-memory full` 即可。

#### 步骤 3.1: 1024 档中文平面海报文生图

```{code-cell}
# 用途：测试 1024 分辨率档位（3:4，实际画布 864x1152）多景深中文书店活动海报生成
# 关注点：核对输出日志中的阶段耗时、峰值内存，以及标题、副标题、印章与近中远景层次的清晰度
!mkdir -p ./outputs/design_demo
!PYTHONPATH=./Phosphene/scripts .venv/bin/python -m ming_image.run \
  --model ./models/Ming-Image-0.2-Design-MLX \
  --prompt "一张精致写实水彩插画风格的中文独立书店活动海报，竖版 3:4 构图。画面最上方保留干净的暖米白色留白标题区：顶部居中为端正黑色宋体大标题「秋夜书店漫游」，下方配小号副标题「周五晚七点 · 南山旧书店」和两侧极细水平横线。主体画面呈现层次丰富的书店纵深空间：近景木质阅览桌一角摆放着一盏复古祖母绿灯罩黄铜台灯、摊开的精装画册与一副圆框眼镜；中景是一位身穿燕麦色针织开衫的年轻读者安静站在过道旁低头翻阅精装书（侧身清晰，不与前景台灯重叠遮挡脸部）；远景是通顶深木色书架、温暖吊灯与尽头洒落金色夕阳的拱形木窗。画面最下方留白处有一枚小巧朱红圆形印章，内有白色宋体「夜读」二字。" \
  --tier standard --aspect 3:4 --steps 12 --seed 42 \
  --low-memory full \
  --out ./outputs/design_demo/01_poster_zh_1024.png \
  --metrics ./outputs/design_demo/01_poster_zh_1024.json
```

典型运行输出（Apple M5 Pro 48 GB，`--low-memory full` 模式；24 GB 及以上 Mac 改用 `--low-memory llm` 可缩短约 10 秒，峰值约 12.2 GiB）：

```text
[ming-image] stage encode (low_memory=full, mode=t2i, refs=0, canvas=864x1152, steps=12, seed=42)
[mlx] encode: peak 2.66 GiB · active 0.00 GiB · cache 0.00 GiB
[ming-image] stage denoise
[mlx] denoise: peak 2.21 GiB · active 0.00 GiB · cache 0.00 GiB
[ming-image] stage decode
[mlx] decode: peak 4.23 GiB · active 0.00 GiB · cache 0.00 GiB
[ming-image] done 54.71s ./outputs/design_demo/01_poster_zh_1024.png
```

实测成图预览：

![1024 档中文独立书店活动海报实测成图](../../../resources/assets/ming-image-0.2-design/01-poster-zh-1024.jpg)

#### 步骤 3.2: 原生透明底（RGBA）文生图

添加 `--transparent` 参数会自动在提示词开头拼入官方透明底触发前缀，并输出带真实 Alpha 通道的 4 通道 PNG：

```{code-cell}
# 用途：测试原生 4 通道 RGBA 透明底产品图生成，并统计透明像素比例
# 关注点：确认输出图像模式为 RGBA，透明背景比例高且深浅底色下边缘无白晕
!PYTHONPATH=./Phosphene/scripts .venv/bin/python -m ming_image.run \
  --model ./models/Ming-Image-0.2-Design-MLX \
  --prompt "A clear glass cold brew coffee bottle filled with dark iced coffee, visible ice cubes and crisp water condensation droplets, wrapped with a textured kraft paper label reading 'COLD BREW' in clean bold black sans-serif typography and a tiny leaf icon underneath. Centered upright studio product photography, generous empty margin around the bottle." \
  --transparent --tier standard --aspect 1:1 --steps 12 --seed 42 \
  --low-memory llm \
  --out ./outputs/design_demo/02_transparent_rgba_1024.png

!.venv/bin/python -c "import numpy as np; from PIL import Image; im = Image.open('./outputs/design_demo/02_transparent_rgba_1024.png'); a = np.asarray(im)[:,:,3]; print('mode:', im.mode, 'size:', im.size, f'transparent(<10): {(a<10).mean()*100:.1f}%')"
```

典型运行输出：

```text
mode: RGBA size: (1024, 1024) transparent(<10): 81.9%
```

浅色与深色棋盘格下的实测透明效果预览（总耗时 47.2 秒，峰值 12.22 GiB）：

![原生透明底冷萃咖啡瓶在浅色和深色棋盘格下的预览](../../../resources/assets/ming-image-0.2-design/02-transparent-rgba-checkerboard.jpg)

#### 步骤 3.3: 2048 高清双语排版生成

将 `--tier` 切换为 `high` 即可生成 2048×2048（约 400 万像素）高清设计图，适合需要清晰展示多行小字的包装或海报场景：

```{code-cell}
# 用途：测试 2048x2048 高分辨率档位（--tier high）的中英双语文字清晰度
# 关注点：该档位单图耗时约 4 至 5 分钟，峰值内存约 13.3 GiB，建议在 24 GB 及以上 Mac 运行
!PYTHONPATH=./Phosphene/scripts .venv/bin/python -m ming_image.run \
  --model ./models/Ming-Image-0.2-Design-MLX \
  --prompt "A flat top-down luxury tea gift box packaging design on deep emerald green matte textured paper with thin metallic gold double-line outer border. Centered elegant gold-foil Chinese serif title '明前龙井', directly beneath it refined gold English small caps 'WEST LAKE LONGJING · SPRING HARVEST 2026'. Below the typography, a delicate fine-line gold illustration of a young tea sprout in front of distant misty hills and lake ripples. Near the bottom center, a small octagonal gold badge reading '特级'." \
  --tier high --aspect 1:1 --steps 12 --seed 42 \
  --low-memory llm \
  --out ./outputs/design_demo/12_packaging_bilingual_2048.png
```

实测全图与中心小字局部放大预览（总耗时 277.9 秒，峰值 13.32 GiB）：

![2048 高清双语茶叶礼盒全图及中心小字局部放大](../../../resources/assets/ming-image-0.2-design/03-packaging-2048-with-crop.jpg)

#### 步骤 3.4: 参考图编辑、换装与重打光

通过 `--input-image` 传入 1 张（或重复传入 2 张）参考图即可进入图像编辑模式。下面先生成一张自然光陶艺室人像，再传入该图保持五官和捧杯姿态不变，把米色亚麻围裙换成藏蓝针织开衫并将环境光影改为晚间暖光茶室：

```{code-cell}
# 用途：验证单参考图编辑流程（先生成日光陶艺室人像，再保持五官与姿态不变换装并调整环境光影）
# 关注点：参考图编辑需要编码视觉特征和参考潜变量，单参考 12 步耗时约 90 至 100 秒，峰值约 12.5 GiB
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

实测编辑前后对比（参考原图 42.8 秒，编辑换装重打光 92.1 秒，峰值 12.49 GiB）：

![单参考图人像换装与重打光前后对比](../../../resources/assets/ming-image-0.2-design/04-edit-relight-compare.jpg)

也可以直接在 Python 中调用 `MingImageEngine` 复用已加载的配置或定制采样流程：

```{code-cell}
# 用途：演示通过 Python 接口直接调用 MingImageEngine 执行文生图并统计总耗时
# 关注点：调用结束后务必在 finally 中执行 engine.close() 释放 MLX 显存缓存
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

### 步骤 4: 性能测速、内存模式消融与步数对照

运行以下测速脚本，在相同中文海报提示词和随机种子（`seed=42`，画布 `864×1152`）下实测不同内存模式与采样步数的端到端耗时和峰值内存：

```{code-cell}
# 用途：在相同中文书店海报提示词与种子下，实测低内存流式模式（full）四档步数（6/8/12/16）及常驻模式（llm）的耗时与峰值内存
# 关注点：所有任务严格串行运行；打印结果可直接对照下方的步数对比图与实机基准表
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

典型运行输出（Apple M5 Pro 48 GB，macOS 27.0，Python 3.12.14，MLX 0.32.2）：

```text
full_6steps    | total= 25.85s | peak= 4.23 GiB | size=864x1152
full_8steps    | total= 35.28s | peak= 4.23 GiB | size=864x1152
full_12steps   | total= 54.71s | peak= 4.23 GiB | size=864x1152
full_16steps   | total= 68.18s | peak= 4.23 GiB | size=864x1152
llm_12steps    | total= 44.42s | peak=12.19 GiB | size=864x1152
```

#### 实机基准汇总（Apple M5 Pro 48 GB）

下表列出各典型任务在 12 步采样下的实机耗时与峰值统一内存：

| 任务类型 | 画布分辨率 | 运行模式 | 实测总耗时 | 实测峰值内存 |
| :--- | :--- | :--- | :--- | :--- |
| 1024 档文生图（中文海报 / 透明瓶 / 插画） | 864×1152 / 1024×1024 / 1280×720 | `--low-memory llm` | 35.3 – 52.4 秒 | 12.15 – 12.24 GiB |
| 1024 档文生图（极低内存流式） | 864×1152 | `--low-memory full` | 54.3 – 54.7 秒（+22%） | 4.23 GiB（与 `llm` 逐像素平均误差 0.26 / 255） |
| 1024 档文生图（全常驻对照，不推荐） | 864×1152 | `--low-memory off` | 44.0 秒 | 18.91 GiB（与 `llm` 逐像素平均误差 0.00） |
| 2048 档高清文生图（`--tier high`） | 2048×2048 | `--low-memory llm` | 277.9 秒 | 13.32 GiB |
| 单参考图编辑 | 832×1248 / 864×1152 | `--low-memory llm` | 84.0 – 139.4 秒 | 12.45 – 12.57 GiB |
| 双参考图融合编辑 | 832×1248 / 1024×1024 | `--low-memory llm` | 180.4 – 186.2 秒 | 13.10 GiB |

不同采样步数（6 / 8 / 12 / 16 步，同提示词同种子，`--low-memory full`）的画面对比如下：6 步适合快速挑构图，8 步适合常规预览，12 步为默认推荐，16 步耗时多出约 25% 但画面细节收益微小。

![6 步、8 步、12 步与 16 步采样效果对比](../../../resources/assets/ming-image-0.2-design/05-steps-ablation-strip.jpg)

+++

### 步骤 5: 常见问题与运行调优

- 16 GB 统一内存设备如何稳定运行：在命令中固定传入 `--low-memory full`，将全程峰值内存压低至约 4.23 GiB（耗时仅比 `llm` 模式多约 10 秒）。在 16 GB 设备上不建议直接运行 `--tier high`（2048 档）或双参考图编辑。
- 不要使用 `--low-memory off`：实测 `off` 模式与 `llm` 模式的输出像素完全一致（平均误差 `0.000000`），仅快 0.4 秒，却多占用 6.72 GiB 内存。
- 单台 Mac 批量出图务必串行执行：单个常驻推理进程峰值约 12.2–13.3 GiB，同一块 Apple Silicon GPU 上同时开多个推理进程会触发剧烈显存竞争并大幅拉长总耗时，建议用外层循环队列逐张顺序生成。
- 国内网络拉取权重缓慢或中断：可先导出镜像地址 `export HF_ENDPOINT=https://hf-mirror.com` 或分段下载 20 个文件至同一目录，再通过 `python -m ming_image.fetch --dir <目录> --check` 确认全部 SHA-256 通过。
- 其他生态部署路线对照：如果你已习惯节点式图形工作流或需要在 NVIDIA GPU 服务器部署，可分别参考 [ComfyUI](https://github.com/Comfy-Org/ComfyUI)（支持原生拆包权重）、[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio/tree/main/examples/ming_image)（支持 CUDA 低显存推理与 LoRA 微调）与 [vLLM-Omni](https://github.com/vllm-project/vllm-omni/blob/main/recipes/inclusionAI/Ming-Image.md)（适合多卡服务化部署）。
- 进阶提示词与出图调优：继续阅读 [Ming-Image-0.2-Design 使用与提示词调优指南](../../model-usage/ming-image-0.2-design/ming-image-0-2-design-zh.ipynb)，了解结构化 JSON 精确排版、透明底编辑控制、参考图一致性以及常见问题排查。
