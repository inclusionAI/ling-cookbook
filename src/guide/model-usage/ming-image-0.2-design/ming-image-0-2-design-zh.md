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

# Ming-Image-0.2-Design 使用与提示词调优指南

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

如果你还没有在本地把模型跑起来，请先参阅前置部署文档 [Ming-Image-0.2-Design Mac MLX 部署指南](../../local-deploy/ming-image-0.2-design/mac-mlx-ming-image-0-2-design-zh.ipynb)。如需把生成的平面图继续拆成多个可编辑透明图层，请参阅配套的 [Ming-Image-0.2-Design-Layer 使用与拆层调优指南](../ming-image-0.2-design-layer/ming-image-0-2-design-layer-zh.ipynb)。

+++

## 第一部分：问题和背景

视觉设计生图模型在输出行为上比纯文本模型更依赖提示词结构、参考图格式与画布档位。同一个创意，用自然语言随手描述和用结构化布局描述，成图中的文字拼写、版面留白与多余配图差异很明显；进入参考图编辑后，原图有没有透明通道、保留哪些不变要素、是否更换随机种子，也会直接影响最终结果。要在具体设计任务上得到稳定可控的画面，通常需要结合任务特点做几轮对照微调。

本指南对应以下模型与推理环境：

- 模型：Ming-Image-0.2-Design（包含约 17.0B 视觉语言编码模块、1.3B 条件桥接模块、6.15B 扩散主干与 4 通道透明图像编解码器，本地 MLX 方案中语言编码模块为 8-bit 量化版本，扩散主干为 BF16 全精度版本）
- 推理框架：纯 Python MLX（Phosphene `ming_image` 命令行与 Python 接口），同时在涉及跨工具参数差异处补充官方 PyTorch、ComfyUI 与 DiffSynth-Studio 的对照提示

+++

## 第二部分：速览

### 推荐做法（Do's）与应该避免的做法（Don'ts）对照

| 场景 | 推荐做法（Do's） | 应该避免的做法（Don'ts） | 影响 |
| :--- | :--- | :--- | :--- |
| 生成带多区块布局和准确中英文文案的海报、网页或数据表 | 使用双顶层键 Figma 结构化 JSON（`canvas_settings` + `layers`），每段需要画出的文案只在引号内完整写一次 | 把多个模块的位置、颜色和文字混写成一整段长自然语言，或在说明句中反复拼写同一标题 | 结构化坐标和层级能明确划分区域归属。如果改用长自然语言，模型更容易在空白处多画未要求的装饰图标，也更容易出现文字拼错或重影 |
| 编辑已有角色或物体并希望直接得到透明底（RGBA） | 先把参考图的背景抠成真实透明（`alpha = 0`），开启 `--transparent`，并保持主体四周留出足够空白 | 直接传入白底或实景不透明参考图，指望只靠透明底提示词让模型自己抠掉背景 | 编辑模式下图像编解码器会把参考图的背景透明信息直接带入生成参考。如果传入不透明参考图，即使加上官方透明底前缀，输出背景仍会保持不透明 |
| 保持参考图中的细小配饰（发夹、耳饰、胸针等）不走样 | 用正向语言强调配饰尺寸小巧克制，要求严格照抄参考图原样 | 拆解配饰的几何结构词（如「双叉」），或用负向禁词写「不要画成叉子、扳手或剪刀」 | 词表里没有专门的负向抑制机制，提及具体反例物体词反而会诱发模型把对应物体画出来。如果写负向禁词，近景特写下发饰很容易变形为餐叉或扳手 |
| 给包装瓶或商品贴上新品牌标签 | 先生成或准备无字素面透明瓶，再用双参考图贴上干净标签 | 直接把带旧大字的瓶子作为参考图做贴标替换 | 模型会同时继承参考图瓶身原有的像素纹理。如果直接覆盖已有文字的瓶身，旧文字容易从新标签下面透出来，同时容易丢失透明背景 |
| 借用参考图的画风和色调，但希望彻底换掉原图构图 | 通过 Python 接口跳过图像潜变量编码（`ref_latents=None`），或在 ComfyUI 中断开编辑节点的 VAE 输入，只保留视觉理解参考 | 直接按默认双路参考模式传入整张风景或构图鲜明的参考图 | 默认模式会把参考图的像素结构直接对齐到生成画布的相同位置。如果不断开图像潜变量参考，新构图会被原图的墙体、门窗或人物轮廓锁死，且推理时间翻倍 |
| 排版包含多行细小中英文注释的包装、卡片或信息图 | 切换 `--tier high`（2048 分辨率档位）生成，12 步采样 | 在 1024 档位（如 `1280×720`）的边角塞入大量极小英文脚注 | 1024 档位分配给单个极小字母的像素太少。如果强行塞入细小脚标，英文单词容易出现缺笔或拼写变形，改用 2048 档位后文字笔画会明显清晰 |
| 对模型刚生成的图片按相同尺寸做二次编辑 | 显式更换一个新的随机种子（`--seed`） | 在同尺寸二次编辑时直接沿用生成原图所用的同一个 `--seed` | 同尺寸下复用完全相同的初始噪声轨迹容易和参考潜变量产生干扰。如果沿用旧种子，成图可能出现规则条纹或色块断层 |

### 按任务选型速览

| 你的任务 | 建议的方案 |
| :--- | :--- |
| 生成版面规整的多区块网页、海报、四宫格或数据对比表 | 提示词：使用包含 `canvas_settings` 和按从底到顶排序 `layers` 的 Figma 结构化 JSON，数据表按行拆成独立图层<br>参数：常规画布用 `--tier standard --steps 12`；文字极细密时用 `--tier high`（2048 档位） |
| 从零生成可直接叠图的透明底产品、徽标或角色立绘 | 提示词：描述主体与材质，并要求主体居中、四周留白、无地面投影<br>参数：加 `--transparent`（自动拼入官方透明底触发前缀），`--steps 12` |
| 固定同一原创角色生成多套姿态、表情的透明底素材 | 参考图：必须使用 `alpha = 0` 的透明底参考图（若原图带白底，先抠除背景）<br>提示词：句首锁定五官发型与服装，细小配饰只写「尺寸小巧克制、严格照抄参考图原样」，要求完整全身居中留白<br>参数：单参考 `--input-image`，加 `--transparent --steps 12`，每张更换 `--seed` |
| 保持人物五官不变，修改灯光氛围、时间段或背景环境 | 参考图：单参考图 `--input-image`<br>提示词：句首明确写清保持不变的人物五官、发型、神态与服装，紧接着描述新的光源方向、色温与背景虚化<br>参数：`--steps 12`，更换新 `--seed` |
| 将透明徽标贴到商品上，或把两个主体自然融进同一实景 | 参考图：双参考图，连续传入两次 `--input-image`；若给商品换标，商品原图应先准备无字素面版本，两张参考图尽量保持相近画幅比例<br>提示词：明确写清图一负责什么、图二负责什么，以及统一的光照与透视关系<br>参数：`--steps 12`，更换新 `--seed` |
| 只借用参考图的笔触与配色，重新绘制完全不同的构图 | 接口：使用 Python `MingImageEngine` 传入 `ref_images=[img]` 但向 `denoise()` 传 `ref_latents=None`（或在 ComfyUI 中断开编辑节点的 VAE 端口）<br>提示词：清楚描述新的主体与完整构图，写明沿用参考图的笔触与色调<br>参数：`--steps 12`，耗时约为默认双路编辑的一半 |
| 追求强烈艺术笔触的水彩、油画或传统水墨插画 | 提示词：不要套用刻板的 JSON 坐标框，改用分段自然语言描述前景、中景、远景、笔触材质与留白氛围<br>参数：`--tier standard --steps 12`（草图筛选可用 6 至 8 步） |

+++

## 第三部分：分节叙述

在看具体技巧前，先用两句话交代 Ming-Image-0.2-Design 的工作方式。第一，这个模型的词表里没有隐藏的布局或透明控制符号，结构化 JSON 和透明底前缀都是靠普通文本理解驱动的。第二，当你传入参考图做编辑时，参考图会同时走两条通路：一条是视觉理解通路（只看 3 通道彩色画面，负责理解画风、人物特征和语义），另一条是图像潜变量通路（直接把 4 通道 RGBA 像素与透明信息对齐到画布相同位置，负责锁定细节和构图）。理解这两条通路的区别，后面几乎所有现象都能一眼看明白。

### 3.1 用 Figma 结构化 JSON 精确控制多区块版面与文字

当画面包含顶部导航栏、多栏图文、四宫格或多行数据对比表时，用自然语言很难同时管住各个区块的对齐、留白比例和精准文案。Ming-Image-0.2-Design 支持以类似设计稿导出的 JSON 结构来指定版面，写法上注意四个要点：

- 只保留两个顶层字段：`canvas_settings`（画布比例、分辨率与整体风格）与 `layers`（按从底层背景到顶层前景顺序排列的元素数组）。
- 每个元素的几何位置使用归一化中心点和宽高字符串，例如 `"cx: 0.50, cy: 0.25, w: 0.88, h: 0.14"`，并配合 `hierarchy_and_relation` 说明上下左右排布、`color_specs` 指定十六进制色值。
- 每个需要渲染到画面上的标题或正文只在描述中用引号完整写一次，避免在相邻说明里重复拼写导致文字重影。
- 制作多行多列数据对比表时，不要把整张表笼统塞进一个图层，而是把表头和每一行分别写成独立的 `table_row` 图层，按自上而下顺序列出从左到右的单元格内容。

```{code-cell}
# 用途：对比「自然语言描述」与「Figma 结构化 JSON」在相同随机种子（seed=501）下的多区块网页排版差异，并演示按行拆分的 4x4 数据表 JSON
# 关注点：两段调用共用同一画布尺寸（1280x720）和随机种子，观察多余配图是否消失以及中英文案拼写准确度
# 对应下方对比图【示例 1A / 基线】、【示例 1B / 推荐】与【示例 1C / 数据表】
import json, os, subprocess
from pathlib import Path

OUT = Path("./outputs/usage_design")
OUT.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONPATH": "./Phosphene/scripts"}

# 示例 1A（基线）：普通自然语言描述同一个四区块咖啡落地页
plain_prompt = (
    "Design a clean minimal specialty coffee web landing page in 16:9 ratio on warm off-white #FAF7F2 background. "
    "Top navigation bar with brand 'MORNING DRIP' on the left and links 'ROASTS', 'BREW GUIDE', 'JOURNAL' on the right. "
    "Hero section split left and right: left has small label 'AUTUMN MICRO-LOT', large Chinese serif title '晨光手冲', "
    "subtitle '小批次浅中烘焙 · 产区直达风味', and dark button '探索豆单'; right has a rounded studio photo of a ceramic pour-over dripper. "
    "Bottom row has 3 equal cards: '01 · 埃塞俄比亚 / 耶加雪菲日晒 / 白桃·茉莉花·柑橘', "
    "'02 · 哥伦比亚 / 粉红波旁水洗 / 红柚·焦糖·蜂蜜', '03 · 云南保山 / 高海拔卡蒂姆 / 烤杏仁·黑糖·可可'."
)

# 示例 1B（推荐）：使用双顶层键 Figma 结构化 JSON 精确指定每个区块坐标与色值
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

# 示例 1C（数据表）：将 4x4 价格表按表头和每一行拆为独立图层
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

| 对比项 | 提示词写法 | 定位 | 实测现象 |
| :--- | :--- | :--- | :--- |
| 示例 1A | 自然语言描述四区块页面（同种子 `501`） | 基线 | 底部三张卡片自动塞进了未要求的咖啡豆和切开西柚配图，且出现「埃塞ooo比亚」「Columbiaa」等拼写错误 |
| 示例 1B | 双顶层键 Figma 结构化 JSON（同种子 `501`） | 推荐（效果更好） | 四个区块位置对齐、多余配图完全消失、色板与导航栏严格落地，仅因提示词更长多耗时约 13 秒 |
| 示例 1C | 按行拆层的 4×4 数据表 JSON | 进阶范例 | 标题、英文副标、4 列 4 行文字、高亮行与价格符号全部对齐且无错字 |

![同种子自然语言基线与 Figma 结构化 JSON 网页落地页对比](../../../resources/assets/model-usage/ming-image-0.2-design/01-figma-json-vs-plain.jpg)

按同样结构也可以直接写出四宫格双语植物志海报与 4×4 价格对比表：

![Figma 结构化 JSON 生成的四季植物志四宫格双语海报](../../../resources/assets/model-usage/ming-image-0.2-design/02-figma-json-quadrant.jpg)

![按行拆分的 4x4 中英价格对比表实测成图](../../../resources/assets/model-usage/ming-image-0.2-design/06-figma-json-table-4x4.jpg)

注意：如果追求水彩、油画、传统水墨等强笔触氛围的艺术插画，不要硬套矩形 JSON 坐标框，直接用分段自然语言描述远中近景和材质会更自然。

+++

### 3.2 原生透明底生成与编辑模式透明底控制

Ming-Image-0.2-Design 的图像编解码器原生支持 4 通道 RGBA，但文生图和参考图编辑两种模式对透明底的触发条件不一样：

- 文生图模式：只需在命令行加上 `--transparent`（或在提示词开头手动拼入官方 10 条英文透明前缀之一，例如 `Generate an image with a transparent background: `），即可直接生成干净透明底的商业单品、扁平徽标或动漫立绘，实测透明像素占比约 71% 至 82%，深色底检视边缘无白晕。
- 参考图编辑模式：传入带白底或实景背景的不透明参考图时，图像潜变量通路会把参考图的不透明背景信息一起带入画布，即使加上 `--transparent` 也只会输出 `0.0%` 透明像素。必须先把参考图抠成真实 `alpha = 0` 透明 PNG（保持主体区域原始 RGB 颜色不变），再开启 `--transparent` 并要求完整主体居中、四边留白，就能稳定产出约 75% 透明像素的新姿态素材。
- 半身裁切贴纸的边界现象：当输入 `alpha = 0` 透明参考图并要求「近景半身贴纸」时，模型会给主体加上一层白边模切贴纸轮廓并保留外围透明（约 36.6% 透明）；但如果提示词里没有写「贴纸」且要求躯干底边直接紧贴画框下缘裁切，输出有时会退化为不透明纯黑背景。如果希望得到无白边、底边整齐裁切的半身透明图，更稳妥的做法是先正常生成带干净纯色背景的半身图，再交给 Ming-Image-0.2-Design-Layer 剥离背景。

```{code-cell}
# 用途：验证参考图编辑模式下透明底的触发条件：分别用「白底不透明参考」「透明参考全身」「透明参考半身贴纸」做同角色对照
# 关注点：前两组使用完全相同的提示词与随机种子（seed=802），仅改变参考图背景是否透明，观察输出透明率从 0.0% 跳变至 75.7%
# 对应下方对比图【示例 2A / 基线】、【示例 2B / 推荐】与【示例 2C / 对照】
import os, subprocess
import numpy as np
from pathlib import Path
from PIL import Image

OUT = Path("./outputs/usage_design")
OUT.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONPATH": "./Phosphene/scripts"}

# 1. 先从零生成一张原创透明底基准角色图（四边留白）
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

# 2. 复制一份铺平在纯白底上的不透明版本，保证主体 RGB 像素完全一致
im_rgba = Image.open(base_rgba).convert("RGBA")
opaque_ref = OUT / "02_char_opaque_white.png"
Image.alpha_composite(Image.new("RGBA", im_rgba.size, (255, 255, 255, 255)), im_rgba).convert("RGB").save(opaque_ref)

pose_prompt = (
    "保持参考图中同一位星象学徒少女的五官、灰蓝色及肩短发、细圆金丝眼镜与全套穿搭（米白针织开衫、白衬衫、深蓝百褶中裙、白袜与棕色乐福鞋）严格一致；"
    "发际那枚极小巧克制、轮廓简净的金色小发饰尺寸与形状严格照抄参考图原样。"
    "改为全身轻快迈步并抬起右手轻轻挥手打招呼的姿态，左手自然抱着蓝色封面的星图笔记，表情温和微笑。画面为完整全身立绘，角色悬浮居中，上下左右四边留足干净空白，不要裁切脚部或头顶，不要地面阴影。"
)

# 3. 分别执行三组对照：示例 2A（白底不透明参考）、示例 2B（透明参考全身）、示例 2C（透明参考半身贴纸）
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

文生图模式下的三类原生透明底示例（冷萃瓶、极简徽标、原创动漫立绘）：

![文生图模式下三类原生 RGBA 透明底成图示例](../../../resources/assets/model-usage/ming-image-0.2-design/03-rgba-t2i-examples.jpg)

| 对比项 | 输入参考图与构图 | 定位 | 实测透明像素占比与现象 |
| :--- | :--- | :--- | :--- |
| 示例 2A | 白底不透明参考 + `--transparent` | 基线（不推荐） | `0.0%` 透明，输出锁死在纯白不透明背景 |
| 示例 2B | `alpha = 0` 透明参考 + `--transparent` + 全身四边留白 | 推荐（效果更好） | `75.7%` 透明，深色棋盘格下发丝与鞋边干净无白晕，姿态自然切换 |
| 示例 2C | `alpha = 0` 透明参考 + `--transparent` + 近景半身贴纸 | 对照（按需使用） | `36.6%` 透明，模型沿人物边缘自动加上一圈白边贴纸轮廓；若不要白边且底边裁切，建议先出带底半身图再交由拆层模型抠底 |

![编辑模式下不透明参考与透明参考的透明底对照实验](../../../resources/assets/model-usage/ming-image-0.2-design/07-edit-alpha-gating-compare.jpg)

附：如果手里只有带白底的参考图，可以在调用前先用连通区域泛洪填充把外围纯白背景置为 `alpha = 0`，避免破坏主体内部的白色衣物或高光。

+++

### 3.3 单参考与多参考编辑的分工、防残字与换种子规则

使用 `--input-image` 做单图或双图编辑时，有四个直接影响成片质量的注意点：

- 单图重打光或局部替换时，把「必须保持不变的锚点」写在提示词最前面（例如人物五官、发型、手势、服饰），再写需要改变的光源方向、色温与环境背景。
- 双参考图给商品贴新标时，不要直接拿已经印有大号旧文字的商品图去贴标。实测直接覆盖带 `COLD BREW` 字样的冷萃瓶时，旧字母会从新徽标下方透出残影，且输出透明通道会塌缩为不透明实景；改用先生成无字素面透明瓶、再把素瓶与透明徽标双参考融合的两步法后，新标签能自然贴合瓶身弧度，零旧字残留且全程保留 `78.1%` 透明底。
- 传入多张参考图时，提示词要明确写清 `Image 1` 和 `Image 2` 各自负责的元素（例如图一提供瓶身与光照，图二提供徽标图案）；如果两张参考图长宽比相差很大，先把次要参考图按目标画幅居中补齐透明边距，避免被强制拉伸变形。
- 当编辑输出画布与原图尺寸完全相同时，不要复用生成原图时用过的同一个 `--seed`，显式换一个新的随机种子可避免画面出现规则条纹或色阶断层。

```{code-cell}
# 用途：演示「先生成无字素瓶，再与透明徽标双参考贴标」两步法，消除直接覆盖旧标签时的残字透底与丢透明问题
# 关注点：两次调用分别使用不同 seed（831 与 832），且两张参考图均为 1:1 透明 PNG，避免画幅拉伸
# 对应下方对比图【示例 3B / 推荐】
import os, subprocess
from pathlib import Path

OUT = Path("./outputs/usage_design")
OUT.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONPATH": "./Phosphene/scripts"}

# 步骤 1：生成无字素面冷萃玻璃瓶（透明底）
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

# 步骤 2：传入无字素瓶（Image 1）与透明品牌徽标（Image 2）执行双参考贴标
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

| 对比项 | 商品贴标做法 | 定位 | 实测现象 |
| :--- | :--- | :--- | :--- |
| 示例 3A | 直接拿已印字冷萃瓶 + 徽标双参考贴标 | 基线（不推荐） | 新徽标下方透出旧字母「BREW」残影，且输出透明率降为 `0.02%` 变成带桌面的实景图 |
| 示例 3B | 先生成无字素面透明瓶，再双参考贴上透明徽标 | 推荐（效果更好） | 零旧字残留、牛皮纸标签随瓶身弧度自然弯曲，同时保留 `78.1%` 干净透明底 |

![带旧字瓶直接换标与无字素瓶前置换标效果对比](../../../resources/assets/model-usage/ming-image-0.2-design/09-blank-bottle-relabel-compare.jpg)

+++

### 3.4 借用画风不锁构图：纯视觉语义参考模式

如果你手里有一张水彩或油画作品，只想借用它的笔触和配色来画一个完全不同的新场景，直接用 `--input-image` 命令行跑默认双路编辑会把原图的建筑、门窗或人物轮廓锁死在原位，而且因为多了一帧参考图像，推理耗时接近翻倍。

通过 Python 接口直接调用 `MingImageEngine`，把参考图只传给 `encode_prompt(..., ref_images=[ref_im])` 而不调用 `encode_ref_latents()`（即向 `denoise()` 传 `ref_latents=None`；在 ComfyUI 中对应断开编辑节点的 VAE 端口），模型就会只通过视觉理解通路吸收画风与色调，完全放开构图，同时把 12 步推理总耗时压回和普通文生图接近的水平（实测由 96.4 秒降至 47.3 秒）。

```{code-cell}
# 用途：对比「默认双路参考（传入 ref_latents）」与「纯视觉语义参考（ref_latents=None）」在同一参考画与同种子下的构图自由度与耗时
# 关注点：两组共享同一张江南雨巷水彩原图与 seed=821；纯视觉参考跳过 ref_latents 编码，总耗时约减半且完全解放构图
# 对应下方对比图【示例 4A / 基线】与【示例 4B / 推荐】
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

| 对比项 | 参考输入通路 | 定位 | 实测耗时与构图表现 |
| :--- | :--- | :--- | :--- |
| 示例 4A | 默认双路参考（同时传 `ref_images` 和 `ref_latents`） | 基线 | 96.4 秒；新画出的小船被硬塞进原雨巷的左右白墙和门框之间，原油纸伞的位置纹丝未动 |
| 示例 4B | 纯视觉语义参考（只传 `ref_images`，`ref_latents=None`） | 推荐（借画风换构图） | 47.3 秒（快一倍）；完整保留水彩笔触、冷暖色调与灯笼油纸伞元素，同时自然展开为开阔秋湖远山构图 |

![默认双路参考与纯视觉语义参考在借用画风并换构图上的效果对比](../../../resources/assets/model-usage/ming-image-0.2-design/05-vlm-only-style-ref.jpg)

注意：如果提示词描述的是完整湖面或室内场景，即使使用 `ref_latents=None` 并加上透明前缀，模型依然会输出不透明的完整场景；这种模式适合「借画风、借氛围、换构图」，不要当作强行去背景的工具。

+++

### 3.5 同角色多姿态与细小配饰的稳定写法

给同一角色连续生成不同姿态、景别和光影时，单参考图配合中文描述和 12 步采样在姿态自由度与耗时上最均衡（单张约 85 至 110 秒）。最容易翻车的细节往往不是人脸，而是发夹、耳环、领扣这类细小配饰：

- 不要把小配饰拆成容易联想到日常器物的几何词（例如「双叉」「Y 形分叉」），模型很容易把几何词放大画成餐叉或剪刀。
- 更不要用负向禁词去补救（例如「不要画成叉子、扳手或剪刀」），提示词里一旦出现「扳手」「叉子」这些具体名词，反而会把它们激活到画面里。
- 正确写法是只用正向、克制的参考锚定描述，例如「她刘海上那枚极小巧克制、轮廓简净的金色发饰尺寸与形状严格照抄参考图原样」。

```{code-cell}
# 用途：在完全相同的参考图与随机种子（seed=804）下，对比「拆解形状+负向禁词」与「纯正向参考锚定」对细小发饰的影响
# 关注点：放大观察角色左额刘海上的发夹，示例 5A 因提及 fork/wrench 变成了扳手叉子，示例 5B 严格还原了小巧金色弯月
# 对应下方对比图【示例 5A / 基线】与【示例 5B / 推荐】
import os, subprocess
from pathlib import Path

OUT = Path("./outputs/usage_design")
env = {**os.environ, "PYTHONPATH": "./Phosphene/scripts"}
base_rgba = OUT / "02_char_base_rgba.png"

# 示例 5A（基线，错误写法）：拆解几何形状并附加负向禁词
bad_prompt = (
    "Keep the exact same anime girl, slate-blue hair, round gold glasses, and cream cardigan from the reference image. "
    "Close-up bust portrait in a quiet wooden library, gently smiling while looking at a brass astrolabe. "
    "On her left bangs sits a twin-forked metal hairpin (do NOT draw it as a dinner fork, wrench, or pair of scissors)."
)

# 示例 5B（推荐写法）：纯正向参考锚定，不出现任何反例物体词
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

| 对比项 | 发饰提示词写法（同种子 `804`） | 定位 | 实测局部效果 |
| :--- | :--- | :--- | :--- |
| 示例 5A | 写 `twin-forked` 并附加 `do NOT draw it as a dinner fork, wrench, or pair of scissors` | 基线（错误写法） | 角色刘海上直接被画成了一枚银色扳手和叉子的混合体 |
| 示例 5B | 纯正向参考锚定「极小巧克制、轮廓简净，尺寸与形状严格照抄参考图原样」 | 推荐（效果更好） | 发饰尺寸与形状与参考图中的金色弯月完全一致 |

![细小配饰使用负向禁词与纯正向参考锚定的同种子对比](../../../resources/assets/model-usage/ming-image-0.2-design/08-accessory-positive-anchor.jpg)

+++

### 3.6 高密小字、分辨率档位与采样步数选型

- 采样步数选型：快速挑选构图可用 `--steps 6`（约 23 秒）或 `--steps 8`（约 30 秒）；正式出图统一用默认的 `--steps 12`（约 44 秒）；不需要调高到 16 步（文生图耗时增加 23%、单图编辑增加近 70%，但肉眼细节提升很小）。
- 文字清晰度边界：在 1024 档位（如 `1280×720`）中，大中号中英文标题、书法字、卡片标题和表格文字准确度很高，但位于画面边角的极小英文脚注（例如 `Silicon` 可能错拼为 `Silloon`）以及人像背后强透视街景中的远处霓虹招牌容易失真。需要清晰呈现多行小字时，直接改用 `--tier high`（2048 档位，如 `2048×2048`，耗时约 4.6 分钟，峰值约 13.3 GiB）。

![1024 档极小英文脚注边界与 2048 档清晰双语小字局部对比](../../../resources/assets/model-usage/ming-image-0.2-design/04-1024-tiny-text-vs-2048.jpg)

+++

### 3.7 跨推理框架差异提示与微调边界

如果你在本地 MLX 之外同时使用其他推理框架，有两处容易忽略的默认差异：

- ComfyUI 采样器 `shift` 参数：官方推理与本地 MLX 实际都按静态 `shift = 6.0` 运行，而部分 ComfyUI 工作流默认把采样器 `shift` 设为 `3.16`。如果在 ComfyUI 中觉得出图反差或笔触与官方效果有差异，可以先把 `shift` 调到 `6.0` 做对照。
- 何时转向 LoRA 微调：提示词和单双参考图已经能处理大多数排版、透明底和单角色换姿需求；如果你需要把一套固定的品牌视觉语言、原创画风或特定商品造型长期固化进模型且不每次传参考图，或者需要在大批量生成中保持极高的一致性，可以使用上游 [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio/tree/main/examples/ming_image) 对 Ming-Image-0.2-Design 的 6.15B 扩散主干做 LoRA 微调（原生支持 4 通道 RGBA 透明底训练与两阶段低显存拆分训练）。

+++

## 第四部分：FAQ（按现象查询如何控制）

- 画面里多出了我没要求的图标、咖啡豆或水果配图怎么办？
  原因通常是长段自然语言里提到了风味词或商品词，模型顺手补画了具象装饰。改用 3.1 节的 Figma 结构化 JSON，并在对应卡片描述里写明 `typography-only card (no illustrations or clipart)`。
- 画面上的中文或英文标题出现重影、拼错怎么办？
  先排查提示词里是否把同一段文案重复写了两次（确保只用引号完整出现一次）；如果错字出现在 1024 档位边角的极小脚标里，切换到 `--tier high`（2048 档位）即可显著改善。
- 编辑模式加了 `--transparent`，为什么生成的图背景还是纯白或实景？
  检查传入 `--input-image` 的参考图是不是不透明图片。编辑模式下必须先将参考图抠成真实 `alpha = 0` 透明 PNG，同时让生成主体在画布内四边留白，参考 3.2 节示例 2B。
- 给商品瓶换新标签时，旧标签的字透出来且背景变实了怎么办？
  不要在已经印着旧大字的瓶子上直接贴标。先生成或准备一张无字素面透明瓶，再把素瓶与透明徽标按相同画幅比例做双参考融合，参考 3.3 节示例 3B。
- 只想借用一张图的画风，但生成结果总是照搬原图的建筑或人物位置怎么办？
  默认命令行同时送入了像素参考潜变量，会锁定空间位置。改用 3.4 节的 Python 接口把 `ref_latents` 设为 `None`（或在 ComfyUI 中断开编辑节点的 VAE 输入），只走视觉语义参考，构图就能放开且速度翻倍。
- 角色身上的小发夹、耳饰在近景图里变形为叉子或奇怪的金属工具怎么办？
  删掉所有拆解几何形状的词以及「不要画成……」「do NOT draw...」这类负向禁词，改用正向参考锚定表达，要求尺寸小巧克制并严格照抄参考图原样，参考 3.5 节示例 5B。
- 对模型刚生成的图片按相同尺寸做二次编辑时出现条纹或色阶断层怎么办？
  检查是否复用了生成原图时相同的 `--seed`，换一个新的随机种子重新运行即可。

+++

## 相关文档与素材说明

- 本指南全部展示配图均由 Ming-Image-0.2-Design 在本地原创合成，不依赖外部受版权保护的参考图。
- 前置部署指南：[Ming-Image-0.2-Design Mac MLX 部署指南](../../local-deploy/ming-image-0.2-design/mac-mlx-ming-image-0-2-design-zh.ipynb)
- 配套拆层指南：[Ming-Image-0.2-Design-Layer 使用与拆层调优指南](../ming-image-0.2-design-layer/ming-image-0-2-design-layer-zh.ipynb)
