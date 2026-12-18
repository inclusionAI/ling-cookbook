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

    http://opensource.org/licenses/MIT

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

+++

# Ming-3.0-asr-tiny (~8.6B–9B) 使用与提示词指南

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

> [!NOTE]
> 在 GitHub 网页端浏览 `.ipynb` 文件时，内嵌的 `<audio>` 播放器会被自动过滤。如果希望在网页端直接播放示例音频，可以通过 [nbviewer 在线查看本指南](https://nbviewer.org/github/inclusionAI/ling-cookbook/blob/main/guide/model-usage/ming-3.0-asr-tiny/ming-3-0-asr-tiny-zh.ipynb)，或者在本地 JupyterLab 中打开。

> [!TIP]
> 本指南记录的是一些常见的使用技巧与经验，并非适用于所有场景的唯一最佳实践。如果计划在正式工作中使用，可以在 [ant-ling.com](https://www.ant-ling.com/) 或 [maas.antdigital.com/models](https://maas.antdigital.com/models/) 获取 API，并结合实际工作任务做评测，验证不同方案的效果。

本指南面向已经部署好 `Ming-3.0-asr-tiny (~8.6B–9B)` 的开发者。常规短句转写按默认参数就能直接跑通，本文不再重复基础操作，而是聚焦几个在实际使用中最容易遇到的问题：如何用词汇表纠正专有名词、超过 1 分钟的长录音怎么切段、方言和语种参数怎么填、怎么处理内存里的音频数组，以及降噪预处理和量化版本选型。如果你还没有完成环境安装，请先阅读 [Ming-3.0-asr-tiny (~8.6B–9B) 在 Apple Silicon Mac 上的部署指南](../../local-deploy/ming-3.0-asr/mac-mlx-ming-3-0-asr-tiny-zh.ipynb)。

---

## 第一部分：问题和背景

`Ming-3.0-asr-tiny (~8.6B–9B)` 是专用于中文、英文和中文方言转写的语音识别模型（总参数量约 8.6B 至 9B）。它的默认参数主要面向 1 分钟以内的短录音；一旦换成几分钟的会议录音、夹杂英文词的中文录音、粤语录音，或者直接传入内存里的音频数组，就容易遇到截断、漏转后半段或参数报错。

本指南基于以下模型与框架编写：

- 模型：`Ming-3.0-asr-tiny (~8.6B–9B)` 的 BF16 全精度版本与 `Ming-3.0-asr-tiny (~8.6B–9B)` 的 4-bit 量化版本
- 框架：`mlx-audio 0.6.11`（下文涉及 `mlx-audio` 专属校验规则的地方会单独注明）

---

## 第二部分：速览

### 推荐做法（Do's）与应该避免的做法（Don'ts）对照

| 场景 | 推荐做法（Do's） | 应该避免的做法（Don'ts） | 影响 |
| :--- | :--- | :--- | :--- |
| 转写超过 1 分钟的会议或播客录音 | 先在静音停顿处切分成短段，每段单独调用并设 `max_tokens=512`；如果是语速密集、少停顿的连续长录音，建议把单段控制在 29 秒以内，相邻段保留 2.5 秒重叠并在文字层去重拼接，遇到正常音量却返回 `<other>` 或 `<noise>` 时把起点往前移 4 秒重试 | 把 2 到 5 分钟以上的整段音频一次性送入 `model.generate()`，或沿用默认 `max_tokens=256`，或在少停顿的长录音里切出 45 到 65 秒无重叠长段 | 模型每读取 1 秒音频大约占 25 个上下文位置，单次最多支持 8192 个位置，传入超过约 5.4 分钟会直接报错。此外，模型底层的音频编码器按 30 秒一块读取音频：单次传入超过 90 秒时容易提前停住或结尾重复；即使切成 45 到 65 秒，少停顿录音也容易在段尾漏掉两三句话。把单段压进 29 秒并配合重叠去重和空段前移重试，能明显减少漏句和接缝丢词 |
| 希望在转写时用词汇表（`hotwords`）纠正专有名词 | 通过 `hotwords=[...]` 传入 5 到 50 个相关专有名词（传入 200 词也能工作，且不会轻易被无关近音词带偏）；如果录音以中文为主且夹杂英文词，同时显式传入 `language="zh"` | 中英混杂录音在使用 `hotwords` 时留空 `language`，或直接覆盖 `prompt` 传入任意自定义中文指令 | 中英混杂加词汇表时，如果不指定 `language="zh"`，模型可能把语种误判为其他方言并截断后半句；另外在 `mlx-audio` 中自定义 `prompt` 必须以 `ASR_INSTRUCTION` 开头且不含换行符，否则直接报 `ValueError` |
| 识别粤语等中文方言 | 保持 `language=None`，让模型自动判断语种 | 传入 `language="yue"`，或对粤语强行传入 `language="zh"` | `mlx-audio` 的 `language` 参数只接受 `en` 和 `zh`，传入 `yue` 等方言代码会直接报错；如果对粤语强传 `language="zh"`，模型会把部分粤语口语词改写成普通话（例如把「食完饭」「一齐」改写为「吃完饭」「一起」） |
| 传入内存中的 NumPy 音频数组 | 显式传入这段数组真实的 `sample_rate=`，或者直接传入音频文件路径让框架自动转换采样率 | 把 44.1 kHz 或 48 kHz 的内存数组直接传给 `model.generate(arr)` 而不填 `sample_rate` | 传入内存数组时默认按 16 kHz 解析。如果把 44.1 kHz 数组按 16 kHz 读入，语音会被拉慢约 2.75 倍，导致识别完全错乱 |
| 处理音量很低的耳语或带噪声的录音 | 音量低的轻声耳语和常见带噪录音优先直接送原声识别；确认录音里主要是 50/60 Hz 交流电低频轰鸣时，仅单独做 `highpass=f=85` 高通滤波；如果混有较强的宽带杂音或背景音乐且对精度要求更高，改用专门的神经语音增强或人声分离工具 | 对带噪录音跑单遍 `ffmpeg loudnorm` 做响度归一化，或者默认套用 `afftdn` 等传统频谱降噪滤镜 | 模型本身对单纯音量低的耳语适应较好。如果对带噪录音做单遍 `loudnorm`，静音段和背景底噪会被一起放大，不仅处理耗时翻倍，还会诱发模型输出 `<noise>` 或 `<other>` 标签而丢掉整句话（在 BF16 和 4-bit 版本上都会明显提高错误率）；而 `afftdn` 等传统频谱降噪在不同说话人（如童声、轻声）和背景音乐混音上容易削掉人声高频辅音，整体表现往往不如原声直接送入 |
| 在 4-bit 和 BF16 之间选型 | 常规干净中英文、粤语、切段长录音和词汇表任务优先用 4-bit 量化版本；噪音较重的英文录音或对困难录音精度要求更高时用 BF16 全精度版本 | 在内存紧张的设备上一律硬上 BF16 全精度版本 | 在干净语音和常规词汇表场景下，4-bit 量化版本的识别准确度与 BF16 全精度版本几乎一致，且加载更快、内存占用约降为三分之一；只有在噪音较重的英文等困难录音上，BF16 更有优势 |

### 按任务选型速览

| 你的任务 | 建议的方案 |
| :--- | :--- |
| 转写含专有名词、人名或片名的普通话或英语短录音。 | 传入参数：`hotwords=["词1", "词2", ...]`（控制在 5 到 50 词最清爽）<br>语种设置：纯中文或夹杂英文词的中文录音设 `language="zh"`，纯英文设 `language="en"` |
| 转写几分钟到几十分钟的会议录音、播客或课程音轨。 | 音频预处理：停顿较多的录音按 30 到 60 秒在静音处切段即可；语速密集、少停顿的连续长录音建议把每段控制在 29 秒以内，前后保留 2.5 秒重叠并在文字层去重拼接<br>参数设置：每段设 `max_tokens=512`、`no_repeat_ngram_size=10`；英文拼接前先过滤 `<period>` 等标点标签，遇到 `<other>` 或 `<noise>` 空段时把起点前移 4 秒重试 |
| 转写带低频交流轰鸣、环境风机噪声或背景音乐的录音。 | 常规处理：没有专门神经语音增强工具时优先直接送原声，不要套用单遍 `ffmpeg loudnorm` 或默认开启 `afftdn`<br>纯 50/60 Hz 交流轰鸣：可单独使用 `ffmpeg -af "highpass=f=85"` 滤除低频轰鸣，不要叠加 `loudnorm` |
| 转写粤语或西南官话等中文方言录音。 | 语种设置：保持 `language=None`（不要传 `language="zh"` 或 `language="yue"`） |
| 已经把音频解码为内存 NumPy 数组再送入模型。 | 参数设置：必须显式传 `sample_rate=<原采样率>`（如 `sample_rate=44100`） |
| 既要转写，还希望自带标点、做会议摘要或直接语音问答。 | 模型选型：改用 [Ming-3.0-audio-tiny (9.3B) 使用与提示词指南](../ming-3.0-audio/ming-3-0-audio-tiny-zh.ipynb)（支持标点、内容摘要与语音对话） |

---

## 第三部分：分节叙述

下面的代码示例基于 `Ming-3.0-asr-tiny (~8.6B–9B)` 的 BF16 全精度版本（内存受限设备可直接把 `MODEL_ID` 换成 `mlx-community/Ming-3.0-asr-tiny-4bit`）。

```{code-cell}
# 用途：加载 Ming-3.0-asr-tiny (~8.6B–9B) 的 BF16 全精度版本并导入默认指令常量。
# 关注点：内存紧张的 16 GB 设备可直接切换为 4-bit 量化版本；加载后供下方各节代码复用。
import subprocess
from pathlib import Path
import numpy as np
import soundfile as sf
from mlx_audio.stt import load
from mlx_audio.stt.models.ming_v3_asr.ming_v3_asr import ASR_INSTRUCTION

MODEL_ID = "mlx-community/Ming-3.0-asr-tiny-bf16"  # 16 GB 设备可换为 mlx-community/Ming-3.0-asr-tiny-4bit
model = load(MODEL_ID, strict=True)
```

+++

### 3.1 使用词汇表纠正专有名词

`Ming-3.0-asr-tiny (~8.6B–9B)` 原生支持 `hotwords=[...]` 列表，模型会把这些词作为参考附在转写指令后面。使用词汇表时有三个注意点：

- 词数多一点也没关系，且不容易被无关词带偏：在含易混淆词的中英文录音上（例如片名「同囚」易识别成「铜球」、人名 `Nicky Case` 易拼成 `Nikki Case`），即使把词汇表从 4 词扩充到 50 词乃至 200 词，目标词仍能被准确纠正（只是词越多输入越长，识别耗时也会略微增加）；而在清晰录音上故意塞入发音相近的无关词（例如把「漓江、湘江、灵渠」写成「黎姜、香江、零驱」），模型也不会被轻易带偏。
- 以中文为主、夹杂英文人名或术语的录音，搭配词汇表时务必指定 `language="zh"`：例如一句「大家好，我是杨一恒，Edmund Yeo，我是马来西亚的导演」，在不设 `language` 时传入 `hotwords=["杨一恒", "Edmund Yeo"]`，模型会误把整句识别为客家话并把后半句直接截断；只要加上 `language="zh"`，就能把中文与 `Edmund yeo` 完整准确转写出来。
- 自定义 `prompt` 必须以 `ASR_INSTRUCTION` 开头且不含换行符（`mlx-audio 0.6.11` 约束）：如果直接传 `prompt="请转写这段会议"`，框架会立即抛出 `ValueError`。常规场景直接用 `hotwords=[...]` 就够了。

```{code-cell}
# 用途：演示词汇表在中英文专有名词纠偏，以及中英混杂录音配合 language="zh" 时的差异。
# 关注点：对比中英混杂录音（示例 1A 与 1B）在传与不传 language="zh" 时的截断差异，以及英文人名纠偏效果（示例 2A 与 2B）。
ctx_zh = "../../../resources/assets/ming-3.0-asr/sample-context.mp3"
ctx_en = "../../../resources/assets/ming-3.0-asr/sample-en-context.mp3"
mix_zh_en = "../../../resources/assets/ming-3.0-tts/cc0-ref-zh-edmund.mp3"

# 1. 中文易混淆片名纠偏（「铜球」 -> 「同囚」）
r_zh_plain = model.generate(ctx_zh, language="zh")
r_zh_hw = model.generate(ctx_zh, language="zh", hotwords=["同囚", "黄国权", "游学修", "关楚耀"])
print("[中文无词汇表]", r_zh_plain.text)
print("[中文有词汇表]", r_zh_hw.text)

# 对应下方对比表【示例 1A / 基线】：中英混杂加词汇表但不传 language（可能误判方言并截断后半句）
r_mix_auto = model.generate(mix_zh_en, hotwords=["杨一恒", "Edmund Yeo"])
print(f"[混杂 language=None] lang={r_mix_auto.language} | {r_mix_auto.text}")

# 对应下方对比表【示例 1B / 推荐】：中英混杂加词汇表并显式传 language="zh"
r_mix_zh = model.generate(mix_zh_en, language="zh", hotwords=["杨一恒", "Edmund Yeo"])
print(f"[混杂 language='zh'] lang={r_mix_zh.language} | {r_mix_zh.text}")

# 对应下方对比表【示例 2A / 基线】与【示例 2B / 推荐】：英文人名纠偏（nikki -> nicky）
r_en_plain = model.generate(ctx_en, language="en")
r_en_hw = model.generate(ctx_en, language="en", hotwords=["Nicky Case", "Singapore", "Canadian"])
print("[英文无词汇表]", r_en_plain.text)
print("[英文有词汇表]", r_en_hw.text)
```

| 编号 | 示例音频与配置 | 对比定位 | 原声试听 | 识别结果对比 |
| :--- | :--- | :--- | :--- | :--- |
| 示例 1A | 中英混杂语音 + `hotwords`，`language=None` | 基线（易截断） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-zh-edmund.mp3"></audio><br>[cc0-ref-zh-edmund.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-zh-edmund.mp3) | 误判为客家话，仅输出 `啊大家好我是杨一恒`，后半句丢失 |
| 示例 1B | 同段语音 + `hotwords`，`language="zh"` | 推荐（效果更好） | 同上 | 完整输出 `啊大家好我是杨一恒 Edmund yeo我是马来西亚的导演` |
| 示例 2A | 英文自我介绍，不传 `hotwords` | 基线 | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-asr/sample-en-context.mp3"></audio><br>[sample-en-context.mp3](../../../resources/assets/ming-3.0-asr/sample-en-context.mp3) | 将人名误拼为 `nikki case` |
| 示例 2B | 同段语音 + `hotwords=["Nicky Case", ...]` | 推荐（效果更好） | 同上 | 准确纠正为 `nicky case` |

+++

### 3.2 超过 1 分钟的长录音：先切段再转写

虽然模型在内部会自动分段读取较长的音频文件，但在实际转写超过 1 分钟的录音时，仍然会遇到几个常见限制：

- 默认输出上限只有 `max_tokens=256`：Python SDK 中如果忘记调大 `max_tokens`，超过约 1 分钟的快语速录音会直接截断（命令行工具默认上限是 8192，与 Python SDK 不同）。
- 单次最多只能处理约 5 分钟音频：模型每读取 1 秒音频大约要占用 25 个上下文位置，而整个模型一次最多只能处理 8192 个位置。一段 5 分钟的录音就会占掉约 7530 个位置；如果直接传入 6 分钟以上的音频，程序会立刻报错 `ValueError: Audio prompt exceeds the Ming ASR context budget`。
- 单次送入超过 90 秒容易提前停住或结尾重复：哪怕总时长还没到 5 分钟、而且已经把 `max_tokens` 调到了 `1024`，直接把 90 秒、150 秒或 300 秒的英文会议整段送进去，模型仍容易在前半段提前停住或结尾不断重复（例如 300 秒录音整段识别只输出 1364 个字符且结尾重复，而在静音处切段后完整转写出 4463 个字符，总耗时仅约 15.8 秒）。

对于停顿清晰的普通长录音，在安静处切成 30 到 60 秒即可稳定转写；如果面对的是语速密集、缺少停顿的连续长录音，可以再结合以下三条进阶做法进一步减少漏句和接缝错词：

- 把单段控制在 29 秒以内（例如目标 24 秒、上限 29 秒）：模型底层的音频编码器本身按 30 秒一块处理音频。遇到少停顿的长录音时，切成 43 到 62 秒的长段仍偶尔会在段尾悄悄漏掉两三句话；把单段压进 29 秒以内，让每次调用都落在单个 30 秒编码块里，段尾漏转会明显减少。
- 在切分点前后保留 2.5 秒重叠，再在文字层做前后缀模糊去重拼接：即使切点落在词句中间，重叠区也能把被切断的词找回来且不产生重复。拼接英文时，注意先过滤掉模型偶尔输出的 `<period>`、`<comma>` 这类标点标签，否则对齐会错位 1 个词而留下重复片段。
- 对正常音量却返回 `<other>` 或 `<noise>` 的切段做前移重试：如果切分起点刚好落在轻声起句或短暂底噪上，模型容易误判成非人声并直接输出 `<other>` 丢掉整段。只要先检查这段音频并非真静音，再把起点往前移 4 秒（带入前一段的清晰说话声，同时保持总长不超过 29 秒），或者对半拆分重试，通常就能把这一段完整救回来。

需要说明一个当前边界：如果某段 24 秒录音中途说话人或录音通道突然变化，模型只转出前半段就提前结束（返回值不是空的，也不是 `<other>`），上面按空输出触发的重试不会生效。针对多人多通道混剪的困难长录音，可以在此基础上再增加一条判断——当一段有效说话录音转出的字数（或英文词数）每秒明显偏低时，把这段对半切开重跑。

```{code-cell}
# 用途：不依赖额外语音库，将超过 29 秒的长录音按安静处切成不超过 29 秒的重叠片段（默认 2.5 秒重叠），
#       结合文字前后缀模糊去重（自动过滤英文 <period> 等标点标签），并在片段返回 <other> 或 <noise> 时前移起点重试。
# 关注点：
#   1) target_chunk_s=24.0 / max_chunk_s=29.0 让每段落在底层 30 秒单个编码块内，避免 45-65 秒长段尾漏句；
#   2) 当非静音片段只返回 <other> 或 <noise> 时，先把起点往前移 4 秒带入前段清晰人声重试，不行再对半拆分。
import re
from difflib import SequenceMatcher

_PUNCT_RE = re.compile(r"[\s，。！？、；：,.!?;:\"'《》“”‘’\-—…()（）\[\]【】·~`]")
_TAG_RE = re.compile(r"<[a-z_]+>")


def _clean_text(s: str) -> str:
    return _PUNCT_RE.sub("", _TAG_RE.sub("", s.lower()))


def _merge_two(prev: str, nxt: str, is_en: bool) -> str:
    if not prev:
        return nxt
    if not nxt:
        return prev
    if is_en:
        p_norm = [_clean_text(w) for w in prev.split() if _clean_text(w)]
        n_raw = nxt.split()
        n_kept, n_idx = [], []
        for idx, w in enumerate(n_raw):
            cw = _clean_text(w)
            if cw:
                n_kept.append(cw)
                n_idx.append(idx)
        tail, head = p_norm[-20:], n_kept[:20]
        best_score, best_drop = 0.0, 0
        for skip in range(0, min(4, len(head))):
            sub = head[skip:]
            for k in range(1, min(len(tail), len(sub)) + 1):
                a, b = tail[-k:], sub[:k]
                if k == 1:
                    sim = 1.0 if (a[0] == b[0] and len(a[0]) >= 4) else 0.0
                else:
                    hits = sum(1 for x, y in zip(a, b) if x == y or (len(x) >= 4 and SequenceMatcher(None, x, y).ratio() >= 0.8))
                    sim = hits / k
                if sim >= 0.75 and (k * sim - skip * 0.5) > best_score:
                    best_score, best_drop = k * sim - skip * 0.5, skip + k
        if best_drop > 0:
            if best_drop >= len(n_idx):
                return prev
            return (prev + " " + " ".join(n_raw[n_idx[best_drop] :])).strip()
        return (prev + " " + nxt).strip()

    # 中文按字做前后缀模糊去重
    nxt_chars, nxt_pos = [], []
    i = 0
    while i < len(nxt):
        if nxt[i] == "<":
            m = _TAG_RE.match(nxt, i)
            if m:
                i = m.end()
                continue
        if not _PUNCT_RE.match(nxt[i]):
            nxt_chars.append(nxt[i].lower())
            nxt_pos.append(i)
        i += 1
    tail, head = _clean_text(prev)[-36:], "".join(nxt_chars)[:36]
    best_score, best_drop = 0.0, 0
    for skip in range(0, min(5, len(head))):
        sub = head[skip:]
        for k in range(2, min(len(tail), len(sub)) + 1):
            sim = SequenceMatcher(None, tail[-k:], sub[:k]).ratio()
            if sim >= 0.78 and (k * sim - skip * 0.6) > best_score:
                best_score, best_drop = k * sim - skip * 0.6, skip + k
    if best_drop > 0:
        return prev if best_drop >= len(nxt_pos) else prev + nxt[nxt_pos[best_drop] :]
    return prev + nxt


def transcribe_long_audio(
    model,
    audio_path: str,
    *,
    language: str | None = None,
    hotwords: list[str] | None = None,
    target_chunk_s: float = 24.0,
    max_chunk_s: float = 29.0,
    min_chunk_s: float = 14.0,
    overlap_s: float = 2.5,
) -> str:
    tmp = Path(audio_path).with_suffix(".tmp16k.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", audio_path, "-ac", "1", "-ar", "16000", str(tmp)],
        check=True,
    )
    x, sr = sf.read(tmp, dtype="float32")
    tmp.unlink(missing_ok=True)
    if x.ndim == 2:
        x = x.mean(axis=-1)

    total_s = len(x) / sr
    win = int(sr * 0.05)  # 每 50 毫秒统计一次音量
    n_win = max(1, len(x) // win)
    rms = np.sqrt(np.mean(x[: n_win * win].reshape(n_win, win) ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)

    # 先按安静停顿点确定标称切点，再向两端各扩半个重叠窗（保持总长 <= 29 秒）
    cuts, cur = [0.0], 0.0
    step_max = max_chunk_s - overlap_s
    while total_s - cur > max_chunk_s:
        ideal = cur + target_chunk_s
        lo_s, hi_s = cur + min_chunk_s, min(total_s - 2.0, cur + step_max)
        lo_w = max(0, int(max(lo_s, ideal - 5.0) / 0.05))
        hi_w = min(n_win - 1, max(lo_w, int(min(hi_s, ideal + 4.0) / 0.05)))
        best_w = lo_w + int(np.argmin(db[lo_w : hi_w + 1]))
        cur = min(hi_s, max(lo_s, (best_w + 0.5) * 0.05))
        cuts.append(cur)
    cuts.append(total_s)

    is_en = (language or "").lower().startswith("en")
    half_ov = overlap_s / 2.0

    def _run_span(s0: float, s1: float, depth: int = 0, allow_shift: bool = True) -> str:
        seg = x[int(s0 * sr) : int(s1 * sr)]
        res = model.generate(
            seg, sample_rate=16000, language=language, hotwords=hotwords,
            max_tokens=512, no_repeat_ngram_size=10,
        )
        txt = res.text.strip()
        if _clean_text(txt):
            return txt
        # 仅对确实包含语音能量（非真静音）却返回 <other> 或 <noise> 的片段做前移或拆半重试
        p90 = float(np.percentile(db[int(s0 / 0.05) : max(int(s0 / 0.05) + 1, int(s1 / 0.05))], 90))
        if p90 <= -50.0:
            return ""
        dur = s1 - s0
        if allow_shift and s0 >= 1.5 and dur <= 25.0:
            shifted = _run_span(max(0.0, s0 - min(4.0, 29.0 - dur)), s1, depth + 1, allow_shift=False)
            if _clean_text(shifted):
                return shifted
        if depth < 2 and dur >= 6.0:
            mid = 0.5 * (s0 + s1)
            left = _run_span(s0, min(s1, mid + 0.75), depth + 1, allow_shift=False)
            right = _run_span(max(s0, mid - 0.75), s1, depth + 1, allow_shift=False)
            return _merge_two(left, right, is_en)
        return ""

    merged = ""
    for idx in range(len(cuts) - 1):
        s0 = max(0.0, cuts[idx] - (half_ov if idx > 0 else 0.0))
        s1 = min(total_s, cuts[idx + 1] + (half_ov if idx < len(cuts) - 2 else 0.0))
        seg_text = _run_span(s0, s1)
        if _clean_text(seg_text):
            merged = _merge_two(merged, seg_text, is_en)
    return merged

# 用法示例：转写 5 分钟以上的长会议或播客录音
# full_text = transcribe_long_audio(model, "long_meeting.mp3", language="en")
```

+++

### 3.3 方言识别、语种参数与内存音频数组

调用 `model.generate()` 时，有三个和输入格式相关的注意点：

- 识别方言时不要传 `language`：`mlx-audio` 的 `language`（或 `lang_code`）只接受 `en` 和 `zh`（传 `yue`、`Cantonese` 等会直接报 `ValueError`）。识别粤语等中文方言时请保持 `language=None`，模型会自动识别为 `粤语` 并保留原汁原味的口语词（如「几好」「食完饭」「一齐」）；如果强行传入 `language="zh"`，BF16 版本会把部分粤语词改写成普通话。
- 不支持的语种：`Ming-3.0-asr-tiny (~8.6B–9B)` 面向中文普通话、英文及中文方言，不支持日语等其他外语（把日语语音送入时，留空 `language` 会误判为方言并输出乱码，强传 `language="zh"` 会输出中文谐音）。
- 传入内存数组时必须写清 `sample_rate`：如果传入音频文件路径，`mlx-audio` 会自动把采样率转换成 16 kHz；但如果传入的是自己用 `soundfile` 读出来的 44.1 kHz NumPy 数组而漏传 `sample_rate=44100`，模型会默认按 16 kHz 解析，导致整段音频变慢 2.75 倍、识别完全错乱。

```{code-cell}
# 用途：演示两项常见输入错误：
#       1) 粤语录音留空 language=None（推荐）vs 强传 language="zh"（基线，改写口语词）；
#       2) 44.1 kHz 内存数组漏传 sample_rate（识别失效）vs 显式传 sample_rate=44100（正常）。
# 关注点：注意比较输出里的粤语用词差异，以及传入数组时显式指定 sample_rate 的必要性。
cantonese_wav = "../../../resources/assets/ming-3.0-tts/dialect-cantonese.mp3"

# 对应下方对比表【示例 3A / 基线】：对粤语强传 language="zh"，口语词被改写为普通话
r_can_zh = model.generate(cantonese_wav, language="zh")
print("[粤语强传 zh]", r_can_zh.language, "|", r_can_zh.text)

# 对应下方对比表【示例 3B / 推荐】：留空 language=None，自动检测粤语并保留原词
r_can_auto = model.generate(cantonese_wav)
print("[粤语自动检测]", r_can_auto.language, "|", r_can_auto.text)

# 内存数组采样率演示：把 44.1 kHz 音频读入 NumPy 数组
zh_mp3 = "../../../resources/assets/ming-3.0-asr/sample-zh.mp3"
tmp44 = Path("tmp_zh44k.wav")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", zh_mp3, "-ac", "1", "-ar", "44100", str(tmp44)], check=True)
arr44, sr44 = sf.read(tmp44, dtype="float32")
tmp44.unlink(missing_ok=True)

# 应该避免：44.1 kHz 数组不传 sample_rate（按 16 kHz 错误解析）
print("[漏传 sample_rate]", model.generate(arr44).text)
# 推荐做法：显式传入真实采样率 44100
print("[显式 sample_rate=44100]", model.generate(arr44, sample_rate=sr44).text)
```

| 编号 | 场景与写法 | 对比定位 | 原声试听 | 识别结果说明 |
| :--- | :--- | :--- | :--- | :--- |
| 示例 3A | 粤语录音强传 `language="zh"` | 基线（词面被改写） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/dialect-cantonese.mp3"></audio><br>[dialect-cantonese.mp3](../../../resources/assets/ming-3.0-tts/dialect-cantonese.mp3) | 输出 `今日天气贼好我哋吃完饭一起去海边行下啦` |
| 示例 3B | 粤语录音保持 `language=None` | 推荐（效果更好） | 同上 | 自动标为 `粤语`，完整保留 `今日天气几好我哋食完饭一齐去海边行下啦` |

+++

### 3.4 轻声录音与带噪声录音的预处理

遇到音量偏小或背景有噪声的录音时，不要盲目套用 `ffmpeg` 的响度归一化或传统频谱降噪滤镜，可以按实际情况选择：

- 单纯音量偏低的轻声耳语：模型本身适应性已经较好（即使把耳语音量再调低 22 dB 也能准确转写），直接送原声即可，不需要额外增益。
- 避免对带噪录音使用单遍 `ffmpeg loudnorm`：单遍响度归一化会把静音段和背景底噪一起动态拉大，在 BF16 全精度版本与 4-bit 量化版本上都会明显提高错误率，还会让整条处理耗时翻倍；更糟的是，放大后的底噪容易触发模型内部的 `<noise>` 或 `<other>` 标签，直接把整句话丢掉。
- 不要把 `afftdn` 等传统频谱降噪设为默认前端：传统频谱降噪虽然在个别平稳高底噪片段上有效，但在不同音色（例如童声、轻声）与背景音乐混音上表现极不稳定，容易把人声高频辅音一起削弱，平均识别效果往往不如原声直接送入模型。
- 实用做法：
  - 常见环境宽带噪声或背景音乐混杂：在没有引入专门神经语音增强工具的前提下，优先直接送原声识别；如果业务对强噪精度要求较高，先用专门的神经语音增强或人声分离模型处理，再送入转写。
  - 确认录音里主要是 50/60 Hz 交流电低频轰鸣：可以单独用轻量高通滤波 `ffmpeg -i in.m4a -ac 1 -ar 16000 -af "highpass=f=85" out.wav` 滤掉低频轰鸣，不要叠加 `loudnorm`。

+++

### 3.5 量化版本选择与同系列模型分工

- 4-bit 与 BF16 精度取舍：在干净中英文、77 秒中文科普长文、50 词词汇表纠偏、轻声耳语和粤语上，`Ming-3.0-asr-tiny (~8.6B–9B)` 的 4-bit 量化版本与 BF16 全精度版本的转写结果几乎一致，且速度更快、内存占用约降为三分之一；只有在噪音较重的英文录音等困难样本上，BF16 全精度版本的错误率更低。
- 与 `Ming-3.0-audio-tiny (9.3B)` 的分工：只做纯文字转写、批量整理录音、需要原生 `hotwords=[...]` 列表或 OpenAI 兼容 `/v1/audio/transcriptions` 服务时，优先用 `Ming-3.0-asr-tiny (~8.6B–9B)`；如果需要自带标点输出、长录音内容摘要、语气情绪分析、多段音频对比或语音问答，则选用 `Ming-3.0-audio-tiny (9.3B)`。

---

## 第四部分：FAQ（按现象查询如何控制）

| 遇到的现象 | 可能的原因 | 建议的调整方法 |
| :--- | :--- | :--- |
| 超过 1 分钟的录音转写到一半就停了，或者 3 到 5 分钟录音漏掉大半且结尾重复 | 触及 Python SDK 默认 `max_tokens=256`，或单次送入超过 90 秒导致后半段提前停住、反复重复；少停顿长录音切出 45 到 65 秒也可能在段尾漏句 | 常规长录音按静音切段并设 `max_tokens=512` 与 `no_repeat_ngram_size=10`；少停顿连续长录音按第 3.2 节控制在 29 秒以内，配合 2.5 秒重叠去重拼接 |
| 送入 6 分钟以上音频直接报 `Audio prompt exceeds the Ming ASR context budget` | 模型每 1 秒音频约占 25 个上下文位置，超过约 5.4 分钟就会超出 8192 的单次处理长度上限 | 必须先在外部按不超过 29 秒到 60 秒分段，再循环转写拼接 |
| 转写带噪录音或长录音某一段时，结果只返回 `<noise>` 或 `<other>` 并丢掉整句 | 用 `ffmpeg loudnorm` 放大了背景底噪，或长录音切分起点刚好落在轻声起句与停顿处，让模型把这段判成了非人声并直接跳过 | 去掉 `loudnorm` 直接送原声（见第 3.4 节）；长录音切段遇到正常音量却返回 `<other>` 时，把起点往前移 4 秒带入前一段清晰说话声重跑，或对半切开重试（见第 3.2 节） |
| 英文转写结果里偶尔夹杂 `<period>`、`<comma>` 等尖括号标签 | 在语气起伏较强的英文录音上，模型偶尔会输出口语标点占位标签 | 在下游用正则移除 `<[a-z_]+>` 即可；做英文长录音重叠拼接前务必先过滤这类标签，以免对齐错位 1 个词导致重复 |
| 传入 `language="yue"` 或自定义中文 `prompt` 报 `ValueError` | `language` 只接受 `en` 和 `zh`；`prompt` 必须以 `ASR_INSTRUCTION` 开头且不含换行符 | 方言任务留空 `language=None`；词汇表通过 `hotwords=[...]` 传入，不要改写 `prompt` 前缀 |
| 中英混杂录音加上 `hotwords` 后，被识别成其他方言并且丢掉后半句 | 未指定主语种时，混杂词汇表让模型把语种误判成了其他方言 | 显式传入 `language="zh"`（见第 3.1 节） |
| 粤语录音里的口语词被改写成了普通话 | 对粤语音频强制传入了 `language="zh"` | 删掉 `language` 参数，保持 `language=None` 自动检测 |
| 传 NumPy 数组时结果变成乱码或无关英文 | 音频数组原本是 44.1 kHz 或 48 kHz，但未传 `sample_rate=` 导致被按 16 kHz 错误解析 | 显式传入 `sample_rate=<真实采样率>`，或直接传入音频文件路径 |
| 识别结果没有任何逗号和句号 | `Ming-3.0-asr-tiny (~8.6B–9B)` 的默认输出风格是不带标点的连续文字 | 如需带标点输出，可在下游交给文本模型补标点，或改用 `Ming-3.0-audio-tiny (9.3B)` 配合自定义中文提示词 |

---

## 参考音频许可与相关文档

- `cc0-ref-zh-edmund.mp3`：CC0 1.0，来源 [File:Edmund Yeo - voice - ch 150127 1828.wav](https://commons.wikimedia.org/wiki/File:Edmund_Yeo_-_voice_-_ch_150127_1828.wav)
- `sample-en-context.mp3`：CC0 1.0（来自 Nicky Case 开源语音片段）
- 本地部署指南：[Ming-3.0-asr-tiny (~8.6B–9B) 在 Apple Silicon Mac 上的部署指南](../../local-deploy/ming-3.0-asr/mac-mlx-ming-3-0-asr-tiny-zh.ipynb)
- 同系列其他模型指南：[Ming-3.0-audio-tiny (9.3B) 使用与提示词指南](../ming-3.0-audio/ming-3-0-audio-tiny-zh.ipynb) · [Ming-3.0-tts-tiny (7.9B) 使用与提示词指南](../ming-3.0-tts-tiny/ming-3-0-tts-tiny-zh.ipynb) · [Ming-3.0-tts-0.5B 使用与提示词指南](../ming-3.0-tts-0.5b/ming-3-0-tts-0-5b-zh.ipynb)
