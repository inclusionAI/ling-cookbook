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

# Ming-Image-0.2-Design-Layer 使用与拆层调优指南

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
> 本指南记录的是基于实测整理的常见使用技巧与经验，并非唯一最佳实践。如果你计划在正式工作中使用，可以前往 [ant-ling.com](https://www.ant-ling.com/) 或 [蚂蚁百灵 MaaS 平台](https://maas.antdigital.com/models/) 获取 API，并结合实际工作任务做评测来验证不同方案的效果。

如果你还没有在本地把拆层模型跑起来，请先参阅前置部署文档 [Ming-Image-0.2-Design-Layer Mac MLX 部署指南](../../local-deploy/ming-image-0.2-design-layer/mac-mlx-ming-image-0-2-design-layer-zh.ipynb)。如需查阅上游生图与版式控制经验，请参阅配套的 [Ming-Image-0.2-Design 使用与提示词调优指南](../ming-image-0.2-design/ming-image-0-2-design-zh.ipynb)。

+++

## 第一部分：问题和背景

把一张平面图、界面截图或角色立绘拆成多个可编辑透明图层，比普通图像分割多出两层难点：一方面，模型需要同时判断每个视觉元素该归属哪一层、哪一层在物理空间上压在另一层上面；另一方面，前景被拿走之后，背后原本被遮挡的底图、木纹或角色头部素体需要自然补全。实际使用中，如果拆层说明的顺序颠倒、边界框划得过密，或者在含细小文字的画面上盲目使用实验性加速参数，就会出现前景被后景遮住、全图文字被吸进第 1 层、卡片变空白或小字重影等问题。

本指南对应以下模型与推理环境：

- 模型：Ming-Image-0.2-Design-Layer（与 Ming-Image-0.2-Design 共享同一套 17.0B 视觉语言编码模块与 4 通道透明编解码器，配备面向多图层联合生成的重训条件桥与 6.15B 扩散主干；本地 MLX 方案中语言编码模块为 8-bit 量化版本，扩散主干为 BF16 全精度版本）
- 推理框架：纯 Python MLX（`ming-layer-mlx` 命令行工具），同时补充官方 PyTorch 命令行与 ComfyUI 跨框架注意点

+++

## 第二部分：速览

### 推荐做法（Do's）与应该避免的做法（Don'ts）对照

| 场景 | 推荐做法（Do's） | 应该避免的做法（Don'ts） | 影响 |
| :--- | :--- | :--- | :--- |
| 拆解含前景遮挡的人物、服装或场景（如披风、后发、桌面静物） | 严格按物理空间从最靠前到最靠后编写 Layer 1 到 Layer N，把后发、后背披风与背景放在最后 | 随手按想到顺序排列图层，把后背披风或长后发写在躯干前面 | 最终合成按 Layer 1 压在最顶层、Layer N 在最底层叠加。如果后背披风排在躯干前面，合图时会直接把躯干盖住 |
| 拆分 UI 界面卡片、指标块或互有遮挡的桌面静物 | 使用 0–999 归一化 `xyxy` 边界框语法明确框出每个前景单元 | 只用自然语言描述「第 1 层标题、第 2 层卡片、第 3 层图表」 | 模型在纯文本模式下存在强烈的把全图文字吸进第 1 层的倾向。如果不用边界框锁定区域，UI 卡片很容易变成空壳、文字全部跑进顶层 |
| 拆解 3 张以上外观高度相似且紧凑并排的小卡片 | 把整行同类卡片合并为 1 个行级边界框一起剥离，再按像素位置切分单卡 | 在 512 分辨率档位下给 3 张紧密并排的相似卡片分别画独立边界框 | 相似小卡片在 512 档位空间分辨有限。如果逐张硬画相邻边界框，容易导致中间卡片坍缩成空白层并与相邻卡片粘连 |
| 拆分包含 1 至 2 像素细横线与极小中文字的海报并追求锐利终稿 | 先用 512 档位确认图层顺序准确，确认后直接复用 `--from-conditions` 跑全量 1024 档位 | 在含细小中文字的画面上直接用 `--refine-from` 从 512 潜变量跳步暖启动到 1024 | 潜空间放大后再从后期第 9 至 10 步去噪难以对齐细小汉字笔画。实测 `--refine-from` 会给小号中文字带来明显重影糊块，无法替代全量 1024 档位 |
| 希望把一张成品图里的单个物体改颜色或换材质，但不碰背景纸纹与文字 | 先用 Ming-Image-0.2-Design-Layer 拆出目标透明层，再用 Ming-Image-0.2-Design 仅重绘该透明层后贴回原未动图层 | 直接把整张海报反复送进生图模型做整图编辑 | 整图编辑每次都会重新采样整张画布。如果反复整图重绘，背景纸纹会变暗变糙、无关小字也会逐渐发糊；单层重绘可把非目标区域变化控制在极低水平 |
| 使用官方 PyTorch 命令行传入自定义拆层说明 | 在提示词开头保留 `Decompose this image into N layers` 与 `Number of layers: N` | 删掉开头的层数声明，只靠命令行参数 `--num-layers` 指定层数 | 官方推理脚本会直接从提示词文本中解析层数。如果正文里漏写这两句，程序会直接忽略命令行层数参数且不报错，默认只拆出 5 层 |
| 在 Apple Silicon Mac 上控制显存或提速 | 16 GB 设备用流式 BF16（`--stream-dit` 等，峰值约 1.14 GiB）；常驻模式下想轻度提速可试 `--cfg-reuse 2`（约快 14.6%） | 开启 `--dit-bits 8` 动态量化，或把 `--solver ab2` 当作提速开关 | 实测 `--dit-bits 8` 比流式 BF16 更慢且占内存更多；`--solver ab2` 在本地 MLX 上反而比默认 Euler 更慢，且与缓存和断点开关互斥 |

### 按任务选型速览

| 你的任务 | 建议的方案 |
| :--- | :--- |
| 拆解插画、油画、水墨画或简单海报为多张透明层 | 提示词：按从前到后顺序编写 4 至 5 层自然语言描述，末层写清背景<br>参数：512 档位常驻融合核（`--steps 12 --cfg 2.0`），耗时约 2 至 3 分钟 |
| 拆解 UI 界面卡片或互相遮挡的多件静物，并导出给设计师编辑 | 提示词：用 0–999 边界框逐一框出前景，需要投影跟随移动时在 `target` 里写明 `including its cast shadow`<br>导出：用脚本打包为 OpenRaster（`.ora`），由 Krita / GIMP / Photopea 打开或另存 `.psd` |
| 为 2D 角色立绘准备 Live2D / Spine 绑定部件 | 提示词：仅列出画面可见部位，按「眼镜/发饰 → 前发 → 五官 → 素面头部底稿 `Head (Source Base)` → 外搭/手持物 → 躯干下装 → 后发/披风 → 背景」严格排序<br>参数：单次拆 6 至 9 层，512 档位跑通后导出 `.ora` |
| 从照片、静物图或漫画格中无痕移除某个物体、水印或对白气泡 | 提示词：只拆 2 层，Layer 1 用 0–999 边界框框住目标物体（含投影或气泡边框），Layer 2 写 `The remaining background.`<br>后处理：丢弃 Layer 1；若是高清原图，仅把 Layer 2 在边界框羽化区域贴回原始高清图 |
| 把前景物体与它的桌面软投影拆成两张独立图层 | 提示词：用 3 层边界框，Layer 1 框住固体本体并注明 `excluding its cast shadow`，Layer 2 单独框出阴影区域写明 `Only the soft semi-transparent cast shadow`，Layer 3 为剩余背景<br>效果：可在后期软件中独立调节投影透明度或方向 |
| 只修改成品设计图中的某一件道具或配色，保持文字与底图完全不动 | 流程：Ming-Image-0.2-Design-Layer 拆出高清目标透明层 → Ming-Image-0.2-Design 以该透明层为参考并开启 `--transparent` 换新种子重绘 → Alpha 叠加回原未动图层 |
| 把 Ming-Image-0.2-Design 用 Figma JSON 生成的页面直接变成可编辑分层稿 | 流程：从生成时的 Figma JSON 读取各图层 `(cx, cy, w, h)`，脚本逆序自动换算为 0–999 边界框（同类并排小卡片自动合并为一行）→ Ming-Image-0.2-Design-Layer 拆层并导出 `.ora` |

+++

## 第三部分：分节叙述

在看具体拆层写法前，先用两句话说明 Ming-Image-0.2-Design-Layer 的基本机制。第一，模型分两步工作：先用视觉语言模块读懂原图和拆层计划并生成条件缓存（只需 3 至 4 秒，与输出分辨率和种子无关），再在去噪阶段把 `N` 张待生成的透明图层和原图放在一起联合推演，因此能同时处理遮挡关系和背后纹理补全。第二，输出的图层编号严格对应物理叠放次序——`Layer 1` 永远压在最前面，`Layer N` 永远垫在最底层；所谓「提示词扩写（PE）」并不是模型内部的隐藏开关，只是在调用前把简单需求改写成逐层清晰清单。

### 3.1 写出清晰的拆层计划与物理前后顺序

对于油画、水墨山水、插画海报这类各元素视觉轮廓区分明显的画面，用清晰的自然语言逐层描述即可获得准确拆分与遮挡补全。写法上注意三点：

- 开头统一保留 `Decompose this image into N layers with the following specifications:` 与 `Number of layers: N`，确保在本地 MLX 和官方 PyTorch 命令行下行为一致，不会静默回退到默认 5 层。
- 严格按物理空间从近到远、从上到下排列图层，例如水墨画按「书法题字 → 朱红印章 → 近景青松岩石 → 孤舟渔夫 → 远山与宣纸底图」，油画按「伏睡橘猫 → 书桌与地球仪 → 书架与木梯 → 阳光窗景底图」。
- 每一层只放一个清晰可辨的视觉单元，末层明确归为背景。

```{code-cell}
# 用途：演示自然语言拆层计划在油画（4 层）与水墨山水（5 层）上的写法与调用命令
# 关注点：每一层严格按从最靠前到最靠后的物理空间排列，末层自动补全被前景遮挡的窗景与宣纸底图
# 对应下方展示图【油画 4 层与水墨山水 5 层拆解示例】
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

实测油画（4 层，134.2 秒）与传统水墨画（5 层，139.1 秒）的透明单层展开效果：

![厚涂油画 4 层与传统水墨山水 5 层自然语言拆解效果](../../../resources/assets/model-usage/ming-image-0.2-design-layer/01-art-styles-layers.jpg)

+++

### 3.2 用 0–999 边界框精确拆层、破除文字吸附与分离独立阴影

当画面是 UI 仪表板或包含多件互相遮挡的物体时，单靠自然语言往往会出现两种偏差：一是在 UI 界面上把所有文字统统吸进 `Layer 1`，导致下方卡片变成空壳；二是相邻物体互相粘连。改用 0–999 归一化 `xyxy` 边界框语法后，可以精确锁定每个目标区域：

```text
Layer k: The foreground element at bbox [x1, y1, x2, y2] (normalized 0-999 coordinates on a 1000x1000 scale, xyxy); target: <目标对象描述>.
```

同时，你可以通过 `target` 中的一句话灵活控制投影的归属：

- 希望前景移动时投影跟着一起走：在描述末尾写 `with its soft contact shadow` 或 `including its cast shadow`。
- 希望把固体本体和桌面投影拆成两个独立图层（方便后期单独调影深或删影）：`Layer 1` 框住物体本体并写 `excluding its cast shadow`，`Layer 2` 紧贴底部阴影画框并写 `Only the soft semi-transparent cast shadow of ... falling on the tabletop`。

```{code-cell}
# 用途：演示 0-999 边界框在两类典型场景的写法：（1）破除 UI 界面文字吸附；（2）把粗陶茶壶本体与桌面软投影拆成两张独立透明层
# 关注点：阴影分离示例采用流式 BF16（--stream-dit 等），实测 DiT 峰值内存仅 0.92 GiB，总耗时 118.4 秒
# 对应下方对比图【UI 看板纯文本 vs 边界框】与【粗陶茶壶本体和独立投影 3 层拆解】
import os, subprocess
from pathlib import Path

OUT = Path("./outputs/usage_layer")
OUT.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONPATH": "./ming-layer-mlx"}

# 1. UI 仪表板 4 层边界框计划（破除全图文字被吸进 L1 的倾向）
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

# 2. 静物本体与独立软投影 3 层分离计划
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

| 对比项 | UI 仪表板拆层写法 | 定位 | 实测现象 |
| :--- | :--- | :--- | :--- |
| 示例 1A | 纯自然语言描述 5 层 | 基线 | 全图全部中文和数字文字都被吸进 L1，L2 卡片只剩一个孤立小图标，L3 折线图里混入顶部空卡片框 |
| 示例 1B | 0–999 边界框划分 4 层 | 推荐（效果更好） | 左侧温度标题、右上 3 张带字指标卡、底部气温折线图各自按完整组件独立剥离 |

![UI 仪表板纯自然语言拆层与 0 到 999 边界框拆层对比](../../../resources/assets/model-usage/ming-image-0.2-design-layer/02-ui-text-prior-vs-bbox.jpg)

在 5 件交错重叠的木桌静物上使用 6 层 0–999 边界框时，不仅前景水彩本、茶壶、多肉、台灯各自分离，连原本被茶壶和台灯遮住一角的木框水墨画（L5）和整张干净木桌（L6）都能完整补全：

![5 件交错重叠桌面静物的 0 到 999 边界框 6 层分离与遮挡补全效果](../../../resources/assets/model-usage/ming-image-0.2-design-layer/03-tabletop-bbox-6layers.jpg)

当进一步把粗陶茶壶本体与投影分成两层时，模型能够输出不含阴影的茶壶本体（L1）、半透明独立桌面软投影（L2）以及无壶无影的干净木桌（L3）：

![粗陶茶壶本体与半透明桌面软投影独立拆层效果](../../../resources/assets/model-usage/ming-image-0.2-design-layer/10-independent-shadow-split.jpg)

+++

### 3.3 2D 角色绑定拆件规范（Live2D / Spine 预备流程）

把二次元角色立绘拆成可供 Live2D 或 Spine 绑骨的独立透明部件时，需要同时遵守四条经验：

- 只列画面中真实可见的部件，不要为空缺或不存在的部位预留空白层。
- 单独声明一层素面底稿 `Head (Source Base)`，把眼睛、眉毛、嘴巴等五官层排在它前面。这样在后续做眨眼、开口或转头动画时，面部底稿完整连续，不会露出透明空洞。
- 严格遵守物理空间从前到后的顺序：眼镜/发饰 → 前发 → 五官 → 素面头部底稿 → 外搭与手持道具 → 衬衫裙子与腿鞋 → 后发或后背披风 → 背景。左右方位一律按观者视角写 `on the viewer's left/right`。
- 腿部、袜子和鞋子作为一个整体层输出，不要强行把脚踝和鞋子拆碎。

```{code-cell}
# 用途：按严格物理前后顺序把原创星象学徒角色拆成 8 层可绑定透明部件，并打包导出 .ora 工程文件
# 关注点：将后发放在第 8 层末尾、素面头部底稿放在第 5 层（五官与前发之后），流式 BF16 实测 DiT 峰值仅 1.47 GiB
# 对应下方展示图【8 层原创角色绑定拆件】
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

先看物理前后顺序写错与写对的直接对照：把后背星空披风错误排在毛衣躯干之前时，复原合成后披风会直接盖住整件毛衣；把躯干提前到披风之前后，模型会自动把胸前披风领扣保留在躯干层、把后摆完整留在后层：

![角色绑定拆层错误顺序与修正物理前后顺序的效果对比](../../../resources/assets/model-usage/ming-image-0.2-design-layer/04-rigging-zorder-compare.jpg)

按完整 8 层规范拆解原创角色立绘的实测结果（眼镜、小弯月发夹、前发、五官、素面头部底稿、开衫与星图、内搭裙鞋与后发全部独立清晰）：

![原创角色 8 层 Live2D 绑定拆件实测展开效果](../../../resources/assets/model-usage/ming-image-0.2-design-layer/09-orig-char-rigging-8layers.jpg)

+++

### 3.4 反向用法：用 0–999 边界框做无痕物体消除与漫画气泡清图

利用 Ming-Image-0.2-Design-Layer 自动补全遮挡区域的能力，只需要拆 2 层就能完成干净的物体移除、水印清除或漫画无字清图：

- `Layer 1` 用 0–999 边界框框住要消除的物体（务必包含它的投影，或整个对白气泡的边框与尾巴），生成后直接丢弃 `Layer 1`。
- `Layer 2` 写 `The remaining background.`，即为补全后的无干扰画面。
- 保高清技巧：如果在 512 档位运行（耗时仅约 90 秒），不要拿整张 512 尺寸的 `Layer 2` 直接替代原始高清图；只需将 `Layer 2` 放大到原图分辨率后，在边界框外扩约 2% 并做 12 至 16 像素高斯羽化的蒙版区域内贴回原图，全图其余区域就能 100% 保持原始锐度。

```{code-cell}
# 用途：演示 2 层 0-999 边界框无痕移除桌面粗陶茶壶（含投影），并将补全补丁羽化回贴到 1152x864 高清原图
# 关注点：512 档 2 层拆解仅耗时约 91 秒；通过边界框羽化蒙版回贴，避免全图画质被降采样
# 对应下方展示图【静物移除茶壶与漫画对白气泡清图】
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

# 仅在边界框羽化蒙版区域把 Layer 2 贴回原始高清图
orig_hd = Image.open(src_path).convert("RGB")
bg_l2 = Image.open(out_dir / "layer-02.png").convert("RGB").resize(orig_hd.size, Image.Resampling.BICUBIC)
w, h = orig_hd.size
mask_arr = np.zeros((h, w), dtype=np.uint8)
mask_arr[int(0.490 * h):int(0.745 * h), int(0.355 * w):int(0.630 * w)] = 255
mask = Image.fromarray(mask_arr, mode="L").filter(ImageFilter.GaussianBlur(radius=14))
Image.composite(bg_l2, orig_hd, mask).save(out_dir / "hd_feathered_removed.png")
```

静物移除粗陶茶壶（羽化回贴高清原图）与原创漫画格移除中文对白气泡（94.7 秒）的实测效果：

![0 到 999 边界框用于静物物体移除羽化回贴与漫画气泡无字清图效果](../../../resources/assets/model-usage/ming-image-0.2-design-layer/05-bbox-object-and-comic-removal.jpg)

+++

### 3.5 层数控制与密集同类卡片的拆层边界

拆分层数越多，多帧联合注意力的计算量会快速增加，因此常规任务建议将单次层数控制在 3 到 9 层之间。遇到「同一行并排放置 3 张以上外观高度相似的扁平小卡片」时，实测有两条明确规律：

- 不要在 512 档位里给 3 张相似小卡各自画独立边界框：实测中间卡片很容易坍缩成完全空白的一层，内容被吸并到相邻卡片层里。
- 正确做法是把整行同类卡片合并为 1 个行级边界框一起剥离（例如 `bbox [45, 648, 955, 922]`），拿到完整的整行透明卡片层后，直接在代码里按固定网格坐标做像素裁切。实测证明即使把这行扁平文字卡裁切放大后再二次送进拆层模型，模型仍会把三张卡上的黑字一起吸进第 1 层；因此拆完行层后直接像素切单卡既快又准。

![单卡分别画框坍缩与整行合并边界框完整剥离的对比](../../../resources/assets/model-usage/ming-image-0.2-design-layer/06-sibling-cards-grouping-fix.jpg)

+++

### 3.6 分辨率选型、跨框架参数对照与加速开关实测边界

针对 512 档位、1024 档位以及 `ming-layer-mlx` 内置的几项实验性加速开关，我们在同一张 5 层中文海报上复用同一份 `conditions.safetensors` 和 `seed = 42` 做了对照实测，结果差异非常清晰：

| 配置方案 | 实测总耗时 | DiT 峰值内存 | 相对基线合成图平均误差 | 实测结论与适用建议 |
| :--- | :--- | :--- | :--- | :--- |
| 512 档默认常驻 BF16（`shift = 6.0`、Euler、`cfg_reuse = 1`） | 138.8 秒 | 12.82 GiB | 基线（0.00） | 日常 24–48 GB 设备默认推荐 |
| 512 档流式 BF16（`--stream-dit` 等） | 153.2 秒 | 1.14 GiB | 0.61 / 255 | 16 GB 内存设备推荐，画质几乎无损 |
| 512 档中间步复用引导（`--cfg-reuse 2`） | 118.6 秒（快 14.6%） | 12.82 GiB | 0.85 / 255 | 实测有效提速，副标题和细线观感与默认几乎一致 |
| 512 档模拟 ComfyUI 默认 `shift`（`--scheduler-shift 3.16`） | 155.8 秒 | 12.82 GiB | 1.13 / 255 | 512 拆层下画质差异很小，无需担心 ComfyUI 默认 `3.16` 导致严重失真 |
| 512 档二阶求解器（`--solver ab2`） | 172.2 秒（反慢 24%） | 12.98 GiB | 1.38 / 255 | 不推荐用于提速，且代码层面与 `--cfg-reuse`、`--refine-from`、残差缓存互斥 |
| 512 → 1024 潜空间暖启动（`--refine-from`，`start-step 10 / 9`） | 195.1 – 294.8 秒 | 3.07 GiB（流式）/ 16.23 GiB（常驻） | 相对 1024 为 9.6 – 22.5 | 不推荐用于含细小中文字的设计图：小字笔画会出现明显重影和糊块 |
| 全量 1024 档位（`--resolution 1024`） | 1063.5 秒（常驻）/ 1105.9 秒（流式） | 14.29 GiB（常驻）/ 3.07 GiB（流式） | 1024 基准 | 细横线与小号中文字唯一可靠的高清拆层方案，建议 512 验层通过后再跑 |

下图直观展示同一书店海报副标题层（L2，「周五晚七点 · 南山旧书店」）在 512 档、512→1024 暖启动与全量 1024 档位下的文字清晰度差异：

![512 档位、512 到 1024 暖启动与全量 1024 档位在细小中文字处的细节对比](../../../resources/assets/model-usage/ming-image-0.2-design-layer/08-512-vs-refine-vs-1024-text.jpg)

提示：拆层模型的引导强度（`--cfg`）因为底层公式偏移，默认值 `2.0` 已经较强，多数任务保持在 `1.5` 至 `2.0` 即可，不要盲目拉高到 `4.0` 以上，否则色彩容易发焦、图层边缘容易出现黑边杂色。

+++

### 3.7 两款模型联动工作流：单层局部精修与可编辑交付

把 Ming-Image-0.2-Design 与 Ming-Image-0.2-Design-Layer 串联起来，可以解决两类单靠一个模型很难做好、但在实际设计里非常高频的需求：

#### 3.7.1 单层局部精修（改单个主体配色不碰其余前景、书架与文字）

直接把成品海报送回生图模型改某个元素的颜色，画面里原本不该动的台灯、书架、背景纹理和顶部文字都会顺带发生像素漂移（同图实测左侧台灯相对原图漂移 8.8 / 255，右侧书架漂移 6.4 / 255，顶部标题区漂移 4.0 / 255）。改成「先用拆层模型隔离出高清透明单层 → 只把这个单层送回生图模型重绘 → 再叠回未动的原图层」后，就能把修改严格限制在单个目标内部。

这里有一个实测需要注意的工程细节：当目标单层是四周留白完整的悬浮物体时，开启 `--transparent` 可直接输出透明 PNG；但如果该图层在原图里被前景遮挡裁断（例如本例中站在阅览桌后、腰部被桌面遮挡的中景读者）或贴近画布边缘，生图编辑模式可能会在保持主体像素对齐的同时退化为纯色不透明背景。对于只改材质或颜色、不改外轮廓的单层重绘任务，可以先清理原图层极弱底噪（将 `alpha < 15` 归零），重绘完成后若检测到输出背景不透明，直接继承原拆层图层的 Alpha 通道即可回贴合成：

```{code-cell}
# 用途：演示单层局部精修流程：取 1024 档拆出的书店中景读者单层（L4），只把燕麦色针织开衫改成深酒红色羊毛开衫，再叠回未动的台灯、书架与文字图层
# 关注点：左侧台灯与右侧书架相对未动图层漂移均为 0.00 / 255；当被遮挡裁断的单层退化为纯色底时，直接复用原拆层清理后的 Alpha 通道即可贴回原图层
# 对应下方对比图【原始海报、整图直接改衣色与单层局部精修对照】
import os, subprocess
import numpy as np
from pathlib import Path
from PIL import Image

OUT = Path("./outputs/usage_layer/surgical_edit")
OUT.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONPATH": "./Phosphene/scripts"}

# 假设 poster_1024_dir 为已完成的 1024 档 5 层书店海报目录，layer-04.png 为中景读者透明层
poster_1024_dir = Path("./outputs/layer_demo/poster_5L_1024")
orig_l4 = np.asarray(Image.open(poster_1024_dir / "layer-04.png").convert("RGBA")).copy()
clean_alpha = np.where(orig_l4[:, :, 3] < 15, 0, orig_l4[:, :, 3]).astype(np.uint8)

# 预处理：将极弱透明残噪像素清零为纯白透明，再送入生图模型仅重绘衣色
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

# 若被前景遮挡裁断的单层在编辑后退化为不透明纯色底，复用原拆层清理后的 Alpha 通道
ed_arr = np.asarray(Image.open(edited_raw).convert("RGBA")).copy()
if (ed_arr[:, :, 3] < 10).mean() < 0.05:
    ed_arr[:, :, 3] = clean_alpha
edited_l4 = Image.fromarray(ed_arr, "RGBA")
edited_l4.save(OUT / "layer_04_burgundy_rgba.png")

# 按从底到顶顺序重新 Alpha 合成：仅替换 layer-04，其余书架、台灯与文字图层逐像素未动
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

![整图直接改衣色引发未动区域漂移与单层精修回贴零漂移的效果对比](../../../resources/assets/model-usage/ming-image-0.2-design-layer/07-surgical-single-layer-edit.jpg)

#### 3.7.2 从 Figma JSON 自动换算 0–999 边界框并导出 `.ora`

如果源图本身是用 Ming-Image-0.2-Design 的 Figma 结构化 JSON 生成的，就不必手工量坐标去写拆层框：直接读取生成 JSON 里各前景元素的 `(cx, cy, w, h)`，按以下四行代码逆序（从顶层前景到底层背景）换算为 0–999 `xyxy` 边界框（遇到同类并排小卡片按 3.5 节合并为一个行级框），即可自动喂给 Ming-Image-0.2-Design-Layer 拆层并打包 `.ora` 交付给设计师：

```{code-cell}
# 用途：将 Ming-Image-0.2-Design 生成所用的 Figma JSON 归一化坐标 (cx, cy, w, h) 自动换算为拆层模型 0-999 xyxy 边界框
# 关注点：Figma JSON 按从底到顶排列，换算拆层提示词时需跳过底层背景并反转为从顶到底顺序
def figma_box_to_bbox_999(cx: float, cy: float, w: float, h: float) -> list[int]:
    x1 = max(0, min(999, int(round((cx - w / 2.0) * 999))))
    y1 = max(0, min(999, int(round((cy - h / 2.0) * 999))))
    x2 = max(0, min(999, int(round((cx + w / 2.0) * 999))))
    y2 = max(0, min(999, int(round((cy + h / 2.0) * 999))))
    return [x1, y1, x2, y2]

print("hero_right ->", figma_box_to_bbox_999(0.745, 0.365, 0.43, 0.44))
print("bottom_row ->", figma_box_to_bbox_999(0.50, 0.785, 0.91, 0.27))
```

延伸场景：同样的多图层与遮挡补全能力也适用于 2.5D 视差动效分层（按近景、中景、远景与背景拆 4 至 6 层导入 After Effects 拉开 Z 轴景深）以及电商爆款主图多语种复用（拆掉促销文案层后保留原商品与棚拍光影底图，在 Figma 或模板脚本中批量叠印多语种原生字体）。

+++

## 第四部分：FAQ（按现象查询如何控制）

- 拆完叠回合成图后，后背的披风或长发把前面的身体挡住了怎么办？
  检查拆层提示词的编号顺序。Layer 1 始终在最顶层，务必把躯干、外搭和手持物排在后发与后背披风之前，参考 3.3 节对照图。
- 拆解 UI 界面截图时，所有按钮和卡片里的文字全跑到第 1 层里去了怎么办？
  放弃纯自然语言描述，改用 3.2 节的 0–999 边界框语法分别框出标题区、指标卡片区和图表区，即可让每个组件连同内部文字一起剥离。
- 并排的 3 张相似小卡片拆出来中间那张是空的怎么办？
  不要在 512 档位给 3 张紧密并排的同类卡片分别画框；把整行卡片合并为一个行级边界框拆出完整卡片行，再按坐标像素切片，参考 3.5 节。
- 海报里的极细装饰横线或小号中文副标题拆完变淡甚至消失了怎么办？
  512 档位对 1 至 2 像素极细线条存在分辨率上限。请先在 512 档确认分层计划准确，再复用 `conditions.safetensors` 跑全量 `--resolution 1024` 终稿；不要对含细小中文字的画面使用 `--refine-from` 暖启动，以免出现笔画重影（参考 3.6 节）。
- 使用官方 PyTorch 命令行传了 `--num-layers 8`，为什么出来的还是 5 层？
  检查自定义提示词文件开头是否缺少 `Decompose this image into 8 layers` 或 `Number of layers: 8`。补齐这两句声明即可生效。
- 拆层耗时太长，或者 16 GB Mac 内存告警怎么办？
  16 GB 设备请使用流式 BF16 参数（`--stream-dit --stream-refiners --ffn-chunk 2048 --vae-eval-resnets`，峰值约 1.14 GiB），不要开启 `--dit-bits 8`；在 24–48 GB 设备常驻模式下，可以加 `--cfg-reuse 2` 缩短约 15% 耗时，且尽量将单次层数控制在 3 至 9 层。
- 拆出来的画面颜色偏焦或透明边缘发黑怎么办？
  检查 `--cfg` 是否调得过高。因为该模型的引导公式默认偏移，保持 `--cfg` 在 `1.5` 至 `2.0` 之间即可。

+++

## 相关文档与素材说明

- 本指南全部展示配图均基于本地原创合成图像拆解生成，不依赖外部受版权保护的参考图。
- 前置部署指南：[Ming-Image-0.2-Design-Layer Mac MLX 部署指南](../../local-deploy/ming-image-0.2-design-layer/mac-mlx-ming-image-0-2-design-layer-zh.ipynb)
- 配套生图指南：[Ming-Image-0.2-Design 使用与提示词调优指南](../ming-image-0.2-design/ming-image-0-2-design-zh.ipynb)
