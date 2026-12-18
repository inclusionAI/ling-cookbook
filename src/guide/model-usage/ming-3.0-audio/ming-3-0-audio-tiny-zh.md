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

# Ming-3.0-audio-tiny (9.3B) 使用与提示词指南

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
> 在 GitHub 网页端浏览 `.ipynb` 文件时，内嵌的 `<audio>` 播放器会被自动过滤。如果希望在网页端直接播放全部试听音频，可以通过 [nbviewer 在线查看本指南](https://nbviewer.org/github/inclusionAI/ling-cookbook/blob/main/guide/model-usage/ming-3.0-audio/ming-3-0-audio-tiny-zh.ipynb)，或者在本地 JupyterLab 中打开。

> [!TIP]
> 本指南记录的是一些常见的使用技巧与经验，并非适用于所有场景的唯一最佳实践。如果计划在正式工作中使用，可以在 [ant-ling.com](https://www.ant-ling.com/) 或 [maas.antdigital.com/models](https://maas.antdigital.com/models/) 获取 API，并结合实际工作任务做评测，验证不同方案的效果。

本指南面向已经部署好 `Ming-3.0-audio-tiny (9.3B)` 的开发者，整理了它在音频理解、语音问答、多轮对话、语音转写以及语音合成上的实用技巧和注意点。如果你还没有完成环境安装，请先阅读 [Ming-3.0-audio-tiny (9.3B) 在 Apple Silicon Mac 上的部署指南](../../local-deploy/ming-3.0-audio/mac-mlx-ming-3-0-audio-tiny-zh.ipynb)。

---

## 第一部分：问题和背景

和纯文本大语言模型相比，音频语言模型的接口和输出行为没有那么统一。`Ming-3.0-audio-tiny (9.3B)` 总参数量约 9.3B（每次推理实际参与计算的参数约 2.7B），它同时负责听懂音频、文字回复和语音播报。

因为同一个调用入口要处理语音转写、内容分析、思考推理和语音合成等多种任务，不同参数能影响的范围并不一样；同一个提示词，在不同长度的录音上或者开关思考模式后，表现也可能差别很大。为了在具体任务上拿到稳定效果，通常需要针对任务类型和参数多试几次。

本指南基于以下模型与框架编写：

- 模型：`Ming-3.0-audio-tiny (9.3B)` 的 8-bit 量化版本（关闭思考低延迟方案同时在 4-bit 量化版本上完成复核）
- 框架：`mlx-audio 0.6.11`（下文涉及 `mlx-audio` 专属接口或特殊调用方式的地方会单独说明）

---

## 第二部分：速览

### 推荐做法（Do's）与应该避免的做法（Don'ts）对照

| 场景 | 推荐做法（Do's） | 应该避免的做法（Don'ts） | 影响 |
| :--- | :--- | :--- | :--- |
| 只需要文字回复，不需要模型开口说话 | 选用 `task="audio_understanding"`、`task="speech_to_text"` 或 `task="asr"` | 只需要文字结果却使用 `task="spoken_dialogue"` | 模型内部的语音合成部分（Talker）只有在请求 `spoken_dialogue` 或 `tts` 时才会载入，会多占约 3.0 GB 内存并增加合成耗时。如果只需要文字回答却调用 `spoken_dialogue`，会白白多占内存并拖慢响应 |
| 分析 2 到 4 秒短录音的语种、语气、情绪或意图 | 优先通过 `messages` 把音频放在文字指令前面（先 `audio` 后 `text`），保持 `thinking=False`、`no_repeat_ngram_size=10`，且默认不传中文 `system_prompt`；需要深入推理时再开启 `thinking=True` 并设 `max_new_tokens=1024` | 在 `thinking=False` 下沿用默认的 `model.generate(audio, text=...)`（文本在前、音频在后），或只靠追加一段中文 `system_prompt` 来阻止退化 | `mlx-audio` 快捷接口默认把文字放在音频前面，生成起点紧挨着音频结尾，容易直接输出 `<语种>\t<原话>`。把音频调到文字前面后，关闭思考就能稳定完成多语种和方言分析，且耗时比开启思考快约 4 倍；如果额外塞入中文 `system_prompt`，处理外语短录音时反而容易漏报语种 |
| 总结较长的外语录音（如 5 分钟英文会议），并翻译成中文 | 优先通过 `messages` 把音频放在文字指令前面，保持 `thinking=False` 与 `no_repeat_ngram_size=10`；如果开启 `thinking=True`，需留足 `max_new_tokens >= 1024` 并在代码里检查空输出 | 在 `thinking=False` 下沿用默认的文本在前、音频在后调用；或在 `thinking=True` 下使用偏小的 `max_new_tokens`（如 512 或 1024）且不做空输出检查 | 5 分钟录音约占近两千个上下文位置，默认调用会把文字指令隔在很前面，模型容易退化成英文逐字转写；把音频放前、文字放后，关闭思考即可稳定输出中文总结，还能避开开启思考在长会议上耗尽长度上限返回空结果的风险 |
| 接收语音输入，并回答需要思考的复杂推理问题 | 把 `max_new_tokens` 调大到至少 `1024`；如果要语音回复（`spoken_dialogue`），在 `system_prompt` 里要求输出简明纯口语（不要使用 Markdown、编号和公式），并在代码里检查 `result.text` 是否为空 | 沿用默认 `max_new_tokens=512`（或更低）跑复杂推理，或在语音回复中放任模型输出带星号和公式的 Markdown | 如果思考过程用完了 `max_new_tokens` 仍未输出 `</think>`，`result.text` 会变成空字符串，语音回复也会直接跳过；另外如果回复文本里带了大段 Markdown 排版和算式，语音合成模块会把这些符号和步骤逐一读出来，原本几秒钟的回答可能被拉长到八十多秒 |
| 处理长音频摘要或转写时，防止模型重复输出相同内容 | 显式传入 `no_repeat_ngram_size=10` | 沿用默认值 `no_repeat_ngram_size=0` 处理长录音或步骤较多的推理 | 与专用语音识别模型默认开启重复抑制不同，`Ming-3.0-audio-tiny (9.3B)` 在 `mlx-audio` 中默认关闭该设置。如果处理长录音摘要或容易兜圈的推理时不开启，模型可能会不断重复同一段话直到达到输出上限 |
| 希望在语音转写时提供词汇表，或调整内置语音合成模块的风格与采样参数 | 在 `task="asr"` 中把词汇表写进 `text` 参数；需要调整语音合成的风格指令或采样参数时，通过 `BailingModel.generate(model._get_talker(), ...)` 调用 | 直接把 `hotwords=[...]`、`cfg_scale=`、`ddpm_steps=`、`instruct=` 传给 `model.generate()` | `mlx-audio` 中 `model.generate()` 的 `**kwargs` 不会把额外参数往下传，而是直接忽略且不报错。如果直接传这些参数，程序不会抛出异常，但设置完全不会生效 |
| 在语音对话中引导回复语气 | 在 `spoken_dialogue` 模式下使用中文 `system_prompt`，明确列出允许使用的 14 个官方标签，并要求纯口语简洁回复 | 在 `spoken_dialogue` 模式下使用没有标签限制的英文 `system_prompt`，或允许模型输出舞台指示和表情符号 | 如果不限制标签范围，模型（尤其是用英文提示词时）容易自己编造 `[chuckles warmly]`、`[pauses dramatically]` 这类动作说明或表情符号，随后被语音合成模块直接念出来或拖长音频 |
| 绕过对话阶段，直接让模型按文字风格描述合成语音 | 不需要锁定特定人的声音时，显式传入 `use_zero_spk_emb=True`，并优先使用英文风格描述或英文 JSON 模板 | 绑定 `灵小柔` 或 `皮六` 等固定声纹后再要求大幅度情绪变化，或使用把音高设得很高的中文 JSON 模板 | 绑定固定声纹后再直接调用内置语音合成模块，大幅度情绪指令往往很难起作用；如果使用把音高设得很高的中文 JSON 模板，还容易把声音推得过尖 |
| 克隆参考音色并朗读长文章 | 准备 5 到 10 秒、44.1 kHz 干净参考（保留原录音自带的自然静音或保持紧裁，不要在末尾补纯静音），保持默认 `raw_text=False` 直接传入全文与原始参考 | 把上一段刚生成的音频拼回 `ref_audio` 里再次输入，或者把纯文字风格描述与几百字长文一起传入 | 默认模式会自动把长文拆成约 24 字的短句并始终使用原始参考。如果把上一段音频拼回参考，后半段容易越说越快、声音逐渐变样；如果把风格指令和长文一起传入，会跳过自动切分，后半段容易出现乱码或重复 |

### 按任务选型速览

| 你的任务 | 建议的方案 |
| :--- | :--- |
| 分析 2 到 4 秒短录音的语种、语气、情绪、方言或发声方式（如轻声耳语、叹气、笑声）。 | 选择任务：`task="audio_understanding"`<br>消息结构：通过 `messages` 先放 `audio`、后放 `text`，默认不传 `system_prompt`<br>参数设置：优先 `thinking=False`、`no_repeat_ngram_size=10`（低延迟）；如果需要更长、更细的分点分析，在用户问题末尾附一句分点作答要求，或开启 `thinking=True`、`max_new_tokens=1024` |
| 总结几分钟的中文播客、把外语长会议总结并翻译成中文，或分析歌曲的乐器编排和风格。 | 选择任务：`task="audio_understanding"`<br>消息结构：通过 `messages` 先放 `audio`、后放 `text`，让中文总结指令紧贴生成起点<br>参数设置：`thinking=False`、`max_new_tokens=512`、`no_repeat_ngram_size=10`（低延迟且不会出现思考超长返回空输出） |
| 同时对比两段录音的听感差异，或判断第二段录音是否在回答第一段的问题。 | 选择任务：`task="audio_understanding"`<br>输入方式：通过 `messages` 在同一条 `user` 消息里按顺序放入 `text` 和多个 `audio` 项，配合 `thinking=True` |
| 用语音直接提问并获取纯文字回答（单轮或多轮，省内存）。 | 选择任务：`task="speech_to_text"`（不会载入语音合成模块）<br>多轮输入：通过 `messages` 传入 `user` 音频、`assistant` 文字与下一轮 `user` 音频<br>复杂计算与推理：开启 `thinking=True`、`temperature=0.0`、`max_new_tokens=1024` |
| 实现一问一答的语音对话，并在需要时先思考再开口回答。 | 选择任务：`task="spoken_dialogue"`<br>提示词：中文 `system_prompt` 明确要求纯口语、不要使用 Markdown 和公式，并给出 14 个官方标签白名单<br>参数设置：需要思考时开 `thinking=True`、`max_new_tokens=1024`，选 `悟空` 或 `灵小柔` 等预置音色 |
| 顺带做短录音转写，并希望用词汇表提高专有名词准确度。 | 选择任务：`task="asr"`，配 `no_repeat_ngram_size=10`<br>词汇表：在 `text` 中拼接 `Hotwords: 词1, 词2`，或用中文转写提示词附带专有名词（可同时带出中文标点）<br>批量专用转写：建议改用 [Ming-3.0-asr-tiny (~8.6B–9B) 使用与提示词指南](../ming-3.0-asr-tiny/ming-3-0-asr-tiny-zh.ipynb) |
| 绕过对话阶段，直接让内置语音合成模块按文字描述自由发挥语气。 | 调用方式：通过 `BailingModel.generate(model._get_talker(), ...)` 传入风格与采样参数<br>参数设置：开启 `use_zero_spk_emb=True`，优先使用英文风格描述 |
| 克隆参考音频，稳定朗读一篇中文长文章。 | 参考音频：5 到 10 秒、44.1 kHz 干声，峰值 -6 至 -3 dBFS，保留原录音自然静音或保持紧裁<br>参数设置：保持默认 `raw_text=False`，直接传入全文，交付前抽听检查换气声 |

---

## 第三部分：分节叙述

在看具体用法前，先了解一下 `Ming-3.0-audio-tiny (9.3B)` 内部的两个组成部分，后面的很多参数和内存表现都和这个分工有关：

- Thinker（理解与文字生成部分）：负责听懂输入的录音、完成语音转写、分析内容、思考推理并生成文字回复。加载模型时，程序默认只把这一部分放进内存。
- Talker（语音合成部分）：负责把 Thinker 写出来的文字（或者你直接传入的文字）读成 44.1 kHz 的声音。只有在你调用需要输出音频的任务（`spoken_dialogue` 或 `tts`）时，程序才会把这一部分载入内存，此时内存占用会增加约 3.0 GB。

下面的代码示例都基于 `Ming-3.0-audio-tiny (9.3B)` 的 8-bit 量化版本。运行前请先加载模型（此时只载入了 Thinker，Talker 还没有占用内存）。

```{code-cell}
# 用途：加载 Ming-3.0-audio-tiny (9.3B) 的 8-bit 量化版本并准备输出目录。
# 关注点：加载后 model._talker 为 None，只有在调用 spoken_dialogue 或 tts 任务时才会按需载入约 3.0 GB 的 Talker（语音合成部分）。
from pathlib import Path
import numpy as np
import soundfile as sf
from mlx_audio.sts import load
from mlx_audio.sts.models.ming_v3_audio.ming_v3_audio import ASR_INSTRUCTION

MODEL_ID = "mlx-community/Ming-3.0-audio-tiny-8bit"  # 可替换为本地权重目录
OUT_DIR = Path("outputs/ming_3_0_audio_tiny_usage")
OUT_DIR.mkdir(parents=True, exist_ok=True)

model = load(MODEL_ID, strict=True)
print("Talker loaded:", model._talker is not None)
```

+++

### 3.1 六种任务模式与不会生效的参数

`Ming-3.0-audio-tiny (9.3B)` 在 `mlx-audio 0.6.11` 中通过 `task` 参数切换 6 种工作模式：

- 只用 Thinker（不载入 Talker，省内存）：`asr`（语音转写，会自动去掉结果开头的语种标记）、`audio_understanding`（按你的文字指令分析录音内容）、`speech_to_text`（听懂语音提问后直接用文字回答）和 `text`（纯文字对话与推理）。
- 会自动载入 Talker（输出语音）：`spoken_dialogue`（Thinker 先写出回答，再交给 Talker 读出来；开启思考模式时，只朗读最终回答 `result.text`，不会把思考过程 `result.reasoning` 读出来）和 `tts`（跳过 Thinker，直接把你给的文字交给 Talker 读出来）。

调用接口时有两个容易排查很久的注意点：

- `model.generate()` 虽然能接收额外的关键字参数（`**kwargs`），但内部并不会把它们传给 Thinker 或 Talker。如果你直接传入 `hotwords=[...]`、`cfg_scale=`、`ddpm_steps=`、`instruct=` 或命令行里的 `--audio-temperature`，程序不会报错，而是直接忽略，导致设置看起来毫无作用。
- 用 `messages` 传入多轮对话或多段音频时，不要再同时传 `audio` 或 `text`；如果 `messages[0]` 已经是 `system` 角色，也不要再额外传 `system_prompt`，否则会直接报 `ValueError`。

+++

### 3.2 短录音与外语长录音理解：调换音频与文字顺序，在关闭思考下避免退化成转写

在 `task="audio_understanding"` 中，如果按 `mlx-audio` 默认的快捷写法 `model.generate(audio, text=..., thinking=False)` 调用，模型在两类场景下很容易把「分析理解」做成「逐字转写」：

- 2 到 4 秒的短录音（普通话、粤语、轻声耳语或英语、日语、德语、法语等外语）：只要提示词里带有「判断语种」这类词，模型常常直接输出 `<语种>\t<原话转写>`（例如把粤语整句写成 `粤语\t今日天气几好……`），或者只答一句「这段语音的语种是：中文」就结束，漏掉后面要求的语气与意图分析。
- 把较长的外语录音总结并翻译成中文（例如 5 分钟英文会议要求输出中文摘要）：即使提示词里写了不要逐字转写，模型仍可能从头逐字转写英文，直到达到输出长度上限。

出现这个现象的直接原因藏在输入顺序里：`mlx-audio` 的快捷接口在 `audio_understanding` 下默认把文字放在前面、音频放在后面。等模型开始生成回答时，前面紧挨着的是整段音频的结尾标记（5 分钟录音会把文字指令隔在近两千个位置之前），模型就会顺着语音转写的习惯直接复述原话。

要解决这个问题，最直接且响应最快的方法不是硬开思考模式，而是改用显式 `messages` 调换顺序：

- 把 `{"type": "audio", ...}` 放在前面、把 `{"type": "text", ...}` 放在后面，并保持 `thinking=False`、`no_repeat_ngram_size=10`。这样不需要改动任何提示词，就能让文字指令紧贴在生成起点前，在 8-bit 和 4-bit 量化版本上都稳定消除短录音与 5 分钟英文会议的转写退化。相比开启 `thinking=True`，平均单条耗时可从约 6.6 秒降到约 1.5 秒（快约 4 倍），同时避开了 5 分钟长会议在开启思考时容易用完 `max_new_tokens=1024` 导致返回空结果的问题。
- 不要只靠写一段 `system_prompt` 来阻止退化：如果仍然保持文字在前、音频在后的默认顺序，即使加上要求不要逐字转写的 `system_prompt`，短录音语种分析仍有超过一半会退化。
- 调换为音频在前、文字在后之后，默认也不要额外传入中文 `system_prompt`：附加中文系统提示词后，模型在处理英语、法语、西班牙语等外语短录音时反而更容易漏写语种判断。
- 按需选择输出详略：默认音频在前、文字在后的回答偏精炼；如果业务上希望回答展开得更详细、逐项分点说明，可以在用户问题末尾附上一句简短要求（例如「请按提问涉及的每个方面逐项分点作答，不要遗漏要点」），缺点是输出字数和耗时大约会翻倍。只有任务本身需要多步逻辑推理时，再开启 `thinking=True` 并留足 `max_new_tokens >= 1024`。

```{code-cell}
# 用途：对比短粤语录音和 5 分钟英文长录音在三种调用方式下的理解效果：
#       1) 基线：默认 model.generate(audio, text=...)（文本在前、音频在后，thinking=False）；
#       2) 推荐（低延迟）：显式 messages 把 audio 放前、text 放后，保持 thinking=False 且不加 system_prompt；
#       3) 备选（深入推理）：开启 thinking=True 并设 max_new_tokens=1024。
# 关注点：观察把 audio 放到 text 之前如何不改提示词就直接消除「粤语\t原话」退化，同时保持约 1 秒以内的响应速度。
short_cantonese = "../../../resources/assets/ming-3.0-tts/dialect-cantonese.mp3"
prompt_short = "请用中文判断这段语音的语种，并分析说话人的语气、情绪和表达意图。"

# 对应下方对比表【示例 1A / 基线】：默认快捷接口（文本在前、音频在后），容易退化成「语种\t原话」
res_short_base = model.generate(
    short_cantonese,
    task="audio_understanding",
    text=prompt_short,
    thinking=False,
    max_new_tokens=256,
    no_repeat_ngram_size=10,
)
print("[短录音 基线]", res_short_base.text)

# 对应下方对比表【示例 1B / 推荐（低延迟）】：改用 messages 先放 audio、后放 text，保持 thinking=False
messages_audio_first = [
    {
        "role": "user",
        "content": [
            {"type": "audio", "audio": short_cantonese},
            {"type": "text", "text": prompt_short},
        ],
    }
]
res_short_fast = model.generate(
    messages=messages_audio_first,
    task="audio_understanding",
    thinking=False,
    max_new_tokens=384,
    no_repeat_ngram_size=10,
)
print("[短录音 推荐-低延迟]", res_short_fast.text)

# 对应下方对比表【示例 1C / 备选】：需要多步推理时再开启 thinking=True，并留足 1024 以上输出长度
res_short_think = model.generate(
    short_cantonese,
    task="audio_understanding",
    text=prompt_short,
    thinking=True,
    max_new_tokens=1024,
    no_repeat_ngram_size=10,
)
print("[短录音 备选-思考模式]", res_short_think.text[:200])

# 把 5 分钟英文会议录音总结并翻译成中文时，同样推荐用 messages 把 audio 放在 text 前面（低延迟且避免思考超长返空）：
# res_long_fast = model.generate(
#     messages=[{
#         "role": "user",
#         "content": [
#             {"type": "audio", "audio": "meeting_300s.mp3"},
#             {"type": "text", "text": "请用中文分点详细总结这段长录音讨论的各个主题、发言人身份、关键信息和主要结论。"},
#         ],
#     }],
#     task="audio_understanding",
#     thinking=False,
#     max_new_tokens=512,
#     no_repeat_ngram_size=10,
# )
```

| 编号 | 场景与方案 | 对比定位 | 典型输出表现 |
| :--- | :--- | :--- | :--- |
| 示例 1A | 短粤语录音配默认快捷调用（`text` 在前、`audio` 在后，`thinking=False`） | 基线（容易变成转写） | 直接输出 `粤语\t今日天气几好，我哋食完饭，一齐去海边行下啦。`，丢失语气和意图分析 |
| 示例 1B | 短粤语录音改用 `messages`（`audio` 在前、`text` 在后，`thinking=False`，不加 `system_prompt`） | 推荐（低延迟、效果稳定） | 约 0.4 秒即完整输出粤语语种判断、热情友好的语气与邀约意图分析 |
| 示例 1C | 短粤语录音配 `thinking=True`、`max_new_tokens=1024` | 备选（适合需深入推理时） | 分析更展开，但耗时约为低延迟方案的 4 倍以上 |
| 示例 1D | 5 分钟英文会议总结并翻译为中文（默认快捷调用，`thinking=False`） | 基线（容易变成转写） | 容易直接输出数百词英文逐字转写，直到触及输出上限 |
| 示例 1E | 5 分钟英文会议总结并翻译为中文（`messages` 先 `audio` 后 `text`，`thinking=False`，`no_repeat_ngram_size=10`） | 推荐（低延迟，避免返回空结果） | 稳定输出分点中文摘要，同时避开 `thinking=True` 在长会议上耗尽 1024 token 导致返回空结果的问题 |

+++

### 3.3 思考模式的长度设置、多段音频对比与多轮对话

开启 `thinking=True` 时，Thinker 内部思考的内容和最终回答共用同一个 `max_new_tokens` 长度上限。接收语音提问并做复杂推理时，有两个必须处理的细节：

- 留足输出长度并做好空值检查：一旦思考过程用完了 `max_new_tokens` 还没有闭合 `</think>`，`mlx-audio` 会把 `result.text` 设为空字符串；在 `spoken_dialogue` 模式下，Talker 会直接跳过语音合成（`result.audio` 为 `None`）。建议把 `max_new_tokens` 设在 `1024` 以上，数值计算类问题保持默认 `temperature=0.0`（不加随机采样），并在代码里检查 `finish_reason == "length" and not result.text` 做兜底。
- 语音回复时必须要求纯口语输出：如果不限制格式，Thinker 开启思考后往往会写出带 `**加粗**`、编号列表、等号与百分号的 Markdown 解答。把这种文字直接交给 Talker 读出来，会把原本几秒钟的回答拉长到八十多秒。只要在 `system_prompt` 里写明「用一两句纯口语中文直接说出步骤和结论，不要使用 Markdown 符号和公式」，Talker 就能输出干净简短的语音回复。

如果要对比两段录音或进行多轮语音问答，可以通过标准的 `messages` 列表组织输入（不需要语音播报时，优先选 `task="audio_understanding"` 或 `task="speech_to_text"`，不载入 Talker）。

```{code-cell}
# 用途：演示两项常用能力：
#       1) 接收语音数学提问并开启 thinking=True 时，不限制口语格式（导致 88.5 秒冗长朗读）与限制纯口语格式（6.7 秒清晰回复）的对照；
#       2) 通过 messages 传入多段音频做听感风格对比。
# 关注点：试听下方示例 2A 与示例 2B 的明显时长差异，并留意代码中对 finish_reason 与空文本的检查。
math_q = "../../../resources/assets/model-usage/ming-3.0-speech/audio-02-input-math-q.mp3"

# 对应下方对比表【示例 2A / 基线】：不限制口语格式，Thinker 输出 Markdown 算式导致 Talker 冗长朗读（试听：audio-02-dont-markdown-reply.mp3）
res_md = model.generate(
    math_q,
    task="spoken_dialogue",
    thinking=True,
    max_new_tokens=512,
    temperature=0.0,
    voice="灵小柔",
    seed=42,
)
if res_md.audio is not None:
    sf.write(OUT_DIR / "audio_02_dont_markdown.wav", np.array(res_md.audio, dtype=np.float32), res_md.sample_rate)

# 对应下方对比表【示例 2B / 推荐】：思考模式配 1024 长度上限 + 纯口语 system_prompt 约束（试听：audio-02-do-thinking-reply.mp3）
res_clean = model.generate(
    math_q,
    task="spoken_dialogue",
    thinking=True,
    max_new_tokens=1024,
    temperature=0.0,
    system_prompt="请简明口语化给出最终计算步骤和结果，控制在两句话以内，不要使用 Markdown、星号、编号或数学符号。",
    voice="灵小柔",
    seed=42,
)
if res_clean.finish_reason == "length" and not res_clean.text:
    print("警告：思考过程用完了 max_new_tokens，请调大长度上限或重试。")
elif res_clean.audio is not None:
    sf.write(OUT_DIR / "audio_02_do_thinking.wav", np.array(res_clean.audio, dtype=np.float32), res_clean.sample_rate)
    print("口语回答:", res_clean.text)

# 多段音频对比示例（不载入 Talker）：比较轻声耳语与带叹气笑声录音的听感差异
multi_messages = [{
    "role": "user",
    "content": [
        {"type": "text", "text": "请对比两段中文录音在音量、发声方式、语速节奏和情绪上的差异。"},
        {"type": "audio", "audio": "../../../resources/assets/ming-3.0-tts/whisper-zh-female-v2.mp3"},
        {"type": "audio", "audio": "../../../resources/assets/ming-3.0-tts/paralinguistic-zh.mp3"},
    ],
}]
res_cmp = model.generate(
    messages=multi_messages,
    task="audio_understanding",
    thinking=True,
    max_new_tokens=1024,
    no_repeat_ngram_size=10,
)
print("\n[多音频对比]", res_cmp.text[:220])
```

提问原声试听（`audio-02-input-math-q.mp3`：「书店搞活动，满两百元减三十元，减完之后还可以再打九折。小明挑了三本书，原价分别是八十五元、七十五元和六十元，折后实际要付多少钱？」）：

<audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/audio-02-input-math-q.mp3"></audio><br>[audio-02-input-math-q.mp3](../../../resources/assets/model-usage/ming-3.0-speech/audio-02-input-math-q.mp3)

| 编号 | 方案 | 对比定位 | 试听与文件 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| 示例 2A | `thinking=True`，未限制口语格式 | 基线（格式导致语音过长） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/audio-02-dont-markdown-reply.mp3"></audio><br>[audio-02-dont-markdown-reply.mp3](../../../resources/assets/model-usage/ming-3.0-speech/audio-02-dont-markdown-reply.mp3) | Thinker 输出带星号和编号的 Markdown 算式，Talker 连续朗读长达 88.5 秒 |
| 示例 2B | `thinking=True`、`max_new_tokens=1024` 配纯口语 `system_prompt` | 推荐（效果更好） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/audio-02-do-thinking-reply.mp3"></audio><br>[audio-02-do-thinking-reply.mp3](../../../resources/assets/model-usage/ming-3.0-speech/audio-02-do-thinking-reply.mp3) | 思考过程在后台完成计算，语音仅用 6.7 秒清晰说出 220 → 190 → 171 元的完整过程 |

+++

### 3.4 在语音转写时提供词汇表

在 `task="asr"` 中，如果想提高人名、地名或专有名词的识别准确度，不要传入 `hotwords=[...]` 关键字参数（它会被 `**kwargs` 直接忽略，结果与不传一样）。正确写法有两种：

- 标准无标点格式：在 `ASR_INSTRUCTION` 后拼接 `Hotwords: 词1, 词2, 词3.`，输出风格与专用识别模型一致（不含标点）。
- 带中文标点格式：直接传入中文转写指令并附带参考专有名词（例如 `请准确转写这段中文语音，参考专有名词：……`），模型不仅能纠正同音专有名词，还会补全书名号、问号和句号。

如果你的主要需求是批量音频转写、长录音字幕生成或搭建 OpenAI 兼容的 `/v1/audio/transcriptions` 服务，建议优先使用更轻量的专用语音识别模型，详见 [Ming-3.0-asr-tiny (~8.6B–9B) 使用与提示词指南](../ming-3.0-asr-tiny/ming-3-0-asr-tiny-zh.ipynb)。

```{code-cell}
# 用途：对比 task="asr" 中直接传 hotwords 参数（被忽略）与把词汇表写进 text 参数的实际效果差异。
# 关注点：示例音频包含易混淆片名「同囚」（不加词汇表易识别成「铜球」）；留意三种写法在专有名词和标点上的区别。
ctx_wav = "../../../resources/assets/ming-3.0-asr/sample-context.mp3"

# 基线（无效写法）：传 hotwords=[...] 不会报错，但完全不起作用，仍输出「铜球」
r_ignored = model.generate(ctx_wav, task="asr", no_repeat_ngram_size=10, hotwords=["同囚", "黄国权", "游学修"])
print("[hotwords 参数被忽略]", r_ignored.text)

# 推荐 1（标准无标点）：在 ASR_INSTRUCTION 后拼接 Hotwords，准确纠正为「同囚」
r_std = model.generate(
    ctx_wav, task="asr", no_repeat_ngram_size=10,
    text=f"{ASR_INSTRUCTION} Hotwords: 同囚, 黄国权, 游学修.",
)
print("[text 拼接 Hotwords]", r_std.text)

# 推荐 2（带自然标点）：自定义中文转写指令附带专有名词，同时输出《同囚》与问号句号
r_punc = model.generate(
    ctx_wav, task="asr", no_repeat_ngram_size=10,
    text="请准确转写这段中文语音，参考专有名词：同囚、黄国权、游学修。",
)
print("[自定义中文指令]", r_punc.text)
```

+++

### 3.5 语音对话中的停顿与发声标签

`Ming-3.0-audio-tiny (9.3B)` 可以让 Thinker 根据你的要求，在生成回复文本时主动加入停顿标点和叹气、笑声等发声标签，再直接交给 Talker 念出来。配合中文 `system_prompt` 和 `悟空` 等表现力较强的音色，回复的语气起伏会自然很多。

关键在于：**必须在中文 `system_prompt` 里明确写出允许使用的 14 个官方标签白名单**，不要让模型自己编造新的动作描述标签。

官方 14 个有效标签（半角方括号，区分大小写）：`[Breathing]`、`[Cough]`、`[Sigh]`、`[Laughter]`、`[Uhm]`、`[Surprise-ah]`、`[Surprise-oh]`、`[Dissatisfaction-hnn]`、`[Confirmation-en]`、`[Question-ei]`、`[Question-ah]`、`[Question-en]`、`[Question-oh]`、`[Question-huh]`。

```{code-cell}
# 用途：对比 spoken_dialogue 模式下「英文无白名单提示词」与「中文 14 标签白名单提示词」的语音回复差异。
# 关注点：试听下方示例 3A 如何把自造的动作说明 [chuckles warmly] 直接念出来，而示例 3B 正确触发了官方标签并保持简洁自然。
question_wav = "../../../resources/assets/ming-3.0-audio/input-question-rainbow.mp3"

# 对应下方对比表【示例 3A / 基线】：英文无白名单系统提示词（试听：audio-01-dont-en-bracket-leak.mp3）
sys_en_bad = (
    "You are a lively host. Reply in one short English sentence, and include bracketed "
    "performance directions like [chuckles warmly] and [pauses dramatically] inside your reply."
)
res_bad_tag = model.generate(
    question_wav, task="spoken_dialogue", system_prompt=sys_en_bad,
    voice="US_Emma", max_new_tokens=120, seed=42,
)
sf.write(OUT_DIR / "audio_01_dont_bracket.wav", np.array(res_bad_tag.audio, dtype=np.float32), res_bad_tag.sample_rate)
print("[无白名单文本]", res_bad_tag.text)

# 对应下方对比表【示例 3B / 推荐】：中文系统提示词明确列出 14 个官方标签白名单（试听：audio-01-do-zh-whitelist.mp3）
sys_zh_ok = (
    "你是一位轻松幽默的科普讲解员，请用自然口语在两三句话内回答问题。"
    "可以在合适的位置使用逗号、句号和省略号，并且只能从下面这 14 个标签中挑选 1 到 2 个使用（不要自造任何其他括号或标签）："
    "[Breathing]、[Cough]、[Sigh]、[Laughter]、[Uhm]、[Surprise-ah]、[Surprise-oh]、"
    "[Dissatisfaction-hnn]、[Confirmation-en]、[Question-ei]、[Question-ah]、[Question-en]、[Question-oh]、[Question-huh]。"
)
res_ok_tag = model.generate(
    question_wav, task="spoken_dialogue", system_prompt=sys_zh_ok,
    voice="悟空", max_new_tokens=160, seed=42,
)
sf.write(OUT_DIR / "audio_01_do_whitelist.wav", np.array(res_ok_tag.audio, dtype=np.float32), res_ok_tag.sample_rate)
print("[14标签白名单文本]", res_ok_tag.text)
```

| 编号 | 方案 | 对比定位 | 试听与文件 | 听感说明 |
| :--- | :--- | :--- | :--- | :--- |
| 示例 3A | 无白名单英文 `system_prompt` | 基线（错误写法） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/audio-01-dont-en-bracket-leak.mp3"></audio><br>[audio-01-dont-en-bracket-leak.mp3](../../../resources/assets/model-usage/ming-3.0-speech/audio-01-dont-en-bracket-leak.mp3) | 模型自造 `[chuckles warmly]`、`[pauses dramatically]` 并直接念出括号内英文 |
| 示例 3B | 中文 `system_prompt` + 14 个官方标签白名单 + `悟空` | 推荐（效果更好） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/audio-01-do-zh-whitelist.mp3"></audio><br>[audio-01-do-zh-whitelist.mp3](../../../resources/assets/model-usage/ming-3.0-speech/audio-01-do-zh-whitelist.mp3) | 正常触发官方标签，语气自然且时长紧凑（7.7 秒） |

+++

### 3.6 绕过对话阶段，直接调用内置语音合成模块

因为外层 `model.generate()` 会忽略 `cfg_scale`、`ddpm_steps` 和 `instruct` 等合成参数，而且 `model._get_talker().generate()` 自身也会传一次 `instruct`（直接再传 `instruct=` 会报参数重复的 `TypeError`），所以在 `mlx-audio 0.6.11` 中，如果你想跳过对话阶段、直接用文字风格描述来控制内置 Talker 的语气，需要调用它的父类方法 `BailingModel.generate(talker, ...)`。

直接调用时有两个注意点：

- 不需要固定某一个人的声音时，显式开启 `use_zero_spk_emb=True` 并优先使用英文风格描述，语气起伏会明显强于绑定 `灵小柔` 等固定声纹（如果使用多属性 JSON 控制，也优先用英文模板，避免把音高设得很高的中文模板把声音推得过尖）。
- 如果需要「保留固定声纹的同时做细腻的情绪调节」，内置 Talker 响应偏弱，建议改用 [Ming-3.0-tts-tiny (7.9B) 使用与提示词指南](../ming-3.0-tts-tiny/ming-3-0-tts-tiny-zh.ipynb)。

```{code-cell}
# 用途：演示跳过对话阶段，通过 BailingModel.generate(model._get_talker(), ...) 传入风格与采样参数，对比「绑定灵小柔声纹」与「use_zero_spk_emb=True」在同条英文风格描述下的起伏差异。
# 关注点：注意这里调用的是父类 BailingModel.generate（仅适用于 mlx-audio 0.6.11）；试听下方示例 4A 与 4B 对比语气起伏幅度。
from mlx_audio.tts.models.bailingmm.bailingmm import Model as BailingModel, ming3_instruction
from mlx_audio.tts.models.lingv3_tts.speaker import SpeakerEncoder

talker = model._get_talker()
if talker._speaker_encoder is None:
    talker._speaker_encoder = SpeakerEncoder(talker._speaker_path)

# 生成一段中性参考并提取灵小柔声纹
anc = next(talker.generate("傍晚的风从山口吹过来，远处的云慢慢染成了金色。", voice="灵小柔", seed=42))
anc_wav = OUT_DIR / "lxr_anchor.wav"
sf.write(anc_wav, np.array(anc.audio, dtype=np.float32), anc.sample_rate)
lxr_emb = talker._speaker_encoder(str(anc_wav), anc.sample_rate)

demo_text = "推开那扇老旧的木门，屋里静得出奇，只有墙角那座挂钟还在慢悠悠地滴答作响。"
inst_en = ming3_instruction(
    style="An expressive Chinese storyteller voice with dramatic pitch rises and falls, pausing for suspense."
)

# 对应下方对比表【示例 4A / 基线】：绑定灵小柔声纹叠加风格描述（试听：audio-03-dont-talker-bound.mp3）
r_bound = next(BailingModel.generate(
    talker, text=demo_text, instruct=inst_en, spk_emb=lxr_emb,
    cfg_scale=2.0, ddpm_steps=20, temperature=0.3, seed=42,
))
sf.write(OUT_DIR / "audio_03_dont_bound.wav", np.array(r_bound.audio, dtype=np.float32), r_bound.sample_rate)

# 对应下方对比表【示例 4B / 推荐】：开启 use_zero_spk_emb=True 释放语气起伏（试听：audio-03-do-talker-zero-en.mp3）
r_zero = next(BailingModel.generate(
    talker, text=demo_text, instruct=inst_en, use_zero_spk_emb=True,
    cfg_scale=2.0, ddpm_steps=20, temperature=0.3, seed=42,
))
sf.write(OUT_DIR / "audio_03_do_zero.wav", np.array(r_zero.audio, dtype=np.float32), r_zero.sample_rate)
```

| 编号 | 方案 | 对比定位 | 试听与文件 | 听感说明 |
| :--- | :--- | :--- | :--- | :--- |
| 示例 4A | 绑定 `灵小柔` 声纹 + 英文风格描述 | 基线（起伏受限） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/audio-03-dont-talker-bound.mp3"></audio><br>[audio-03-dont-talker-bound.mp3](../../../resources/assets/model-usage/ming-3.0-speech/audio-03-dont-talker-bound.mp3) | 语气被固定声纹拉回平稳朗读，停顿与重音变化较弱（5.7 秒） |
| 示例 4B | `use_zero_spk_emb=True` + 英文风格描述 | 推荐（效果更好） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/audio-03-do-talker-zero-en.mp3"></audio><br>[audio-03-do-talker-zero-en.mp3](../../../resources/assets/model-usage/ming-3.0-speech/audio-03-do-talker-zero-en.mp3) | 语速放慢，停顿与悬念起伏明显增强（8.0 秒） |

+++

### 3.7 长文本语音合成与跨语种克隆

使用内置 Talker 做长文本和跨语种克隆时，有几处需要注意：

- 克隆中文长文（提供 5 到 10 秒、44.1 kHz 干净 `ref_audio` 与 `ref_text`，保留原录音自然静音或保持紧裁、不要在末尾补纯静音，保持默认 `raw_text=False`）：模型会自动把长文拆成约 24 字的短句，并且每一段都始终使用最初的原始参考音频，整体比较稳定。需要注意的是，个别句段偶尔会出现偏重的换气声，正式使用前建议抽听检查。
- 不要把上一段生成的音频拼回 `ref_audio`：否则容易出现前半段稳定、后半段越说越快且声音逐渐变样。
- 不要把纯文字风格描述和几百字长文一起传入：检测到风格指令时会跳过约 24 字自动切分，在长文下容易出现乱码或反复重复。这类场景请改用 `Ming-3.0-tts-tiny (7.9B)` 先生成第一句固定参考的做法。
- 跨语种复刻音色：和同系列其他模型一样，中文参考音转英文或日语表现稳定；英文或日语参考音转中文虽然能保留音色，但通常会带有比较明显的口音（适合允许异国口音的场景）。

+++

### 3.8 内置预置音色一览

在 `spoken_dialogue` 或 `tts` 模式下，如果不提供 `ref_audio` 和 `spk_emb`，可以通过 `voice` 参数指定预置音色（在 `mlx-audio` 中默认使用 `US_James`）。`Ming-3.0-audio-tiny (9.3B)` 内置的 Talker 沿用与 `Ming-3.0-tts-0.5B` 相同的预置音色目录；下表先列出部分常用音色，其余目录音色可按相同名称传入。

#### 常用音色

| 性别 | 风格分类 | 语种 / 口音 | 调用名称 | 常见场景 |
| :--- | :--- | :--- | :--- | :--- |
| 女声 | 通用 / 助手 | 中文 | `灵小柔` | 语音助手、客服、日常对话 |
| 男声 | 旁白 / 讲述 | 中文 | `灵楷` | 纪录片旁白、电台、有声书 |
| 男声 | 角色配音 | 中文 | `悟空` | 语气起伏较大的对话、故事讲述 |
| 男声 | 角色配音 | 中文 | `皮六` | 广告旁白、解说 |
| 女声 | 通用 / 助手 | 英文（美式） | `US_Emma` | 语音助手、旁白、产品对话 |
| 男声 | 播报 / 讲解 | 英文（英式） | `UK_George` | 有声书、正式播报 |
| 男声 | 通用 / 助手 | 英文（美式） | `US_James` | 日常对话、英文朗读（`mlx-audio` 默认） |

<details>
<summary>展开查看完整共用音色目录（英文补充、33 个常规中文音色、49 组带情感后缀音色）</summary>

完整官方说明请参阅上游 [instructions.md](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/cookbooks/instructions.md)。

- 英文音色另含 `UK_Charlotte`（女声，英式，旁白 / 讲述，适合有声书与慢节奏旁白）。

#### 常规中文音色（33 个）

**女声（22 个）**

| 风格分类 | 调用名称 | 音色特点 | 常见场景 |
| :--- | :--- | :--- | :--- |
| 通用 / 助手 | `灵小柔` | 音色清晰，发音标准，语调平和 | 语音助手、客服、日常播报 |
| 通用 / 助手 | `灵小萌` | 音色偏亮，语速干练 | 有声读物、电台、常规朗读 |
| 通用 / 助手 | `灵韵` | 音色偏亮，语速干练 | 客服播报、问答交互 |
| 通用 / 助手 | `灵小雅` | 音色清晰偏亮，语调明快 | 资讯播报、有声书 |
| 日常对话 | `灵小安` | 音色偏亮，语气轻快 | 语音助手、交互引导 |
| 日常对话 | `灵语汐` | 音色偏亮，语调活泼 | 娱乐内容、日常对话 |
| 日常对话 | `花小呗` | 音高偏高，语调轻快 | 轻松互动、儿童内容 |
| 日常对话 | `灵小月` | 音色偏亮，语调轻快自然 | 生活视频、导览、日常闲聊 |
| 日常对话 | `灵小汐` | 音色清晰，语气自然松弛 | 日常对话、轻松互动 |
| 日常对话 | `灵梦` | 音高偏高，语调柔和上扬 | 角色对话、有声小说、语音提醒 |
| 日常对话 | `灵恬` | 音色柔和偏亮，语气舒缓 | 剧情对话、日常互动 |
| 旁白 / 讲述 | `灵朵儿` | 音色温和，语调平稳从容 | 文化纪录片、散文朗读、电台 |
| 旁白 / 讲述 | `灵婉` | 音色清晰柔和，节奏较慢 | 有声书旁白、夜间电台 |
| 旁白 / 讲述 | `灵小棠` | 音色柔和，语速舒缓 | 旅行视频旁白、电台讲述 |
| 旁白 / 讲述 | `灵小梨` | 音色偏亮，兼顾叙述感与轻快度 | 有声书、电台、自然对话 |
| 旁白 / 讲述 | `灵小芸` | 音色柔和，语气平和细腻 | 播客、访谈、生活视频旁白 |
| 旁白 / 讲述 | `悲伤女声` | 音色偏低柔，语调克制舒缓 | 独白、文艺解说、情感朗读 |
| 播报 / 推广 | `灵小甄` | 音色偏亮，语速轻快 | 商品介绍、短视频解说 |
| 播报 / 推广 | `灵小知` | 音色明亮有力，语气干脆 | 广告配音、宣传片、活动广播 |
| 播报 / 推广 | `灵小惠` | 语速较快，节奏紧凑 | 直播讲解、短视频推广 |
| 播报 / 推广 | `灵小晴` | 语速较快，吐字清晰，音量饱满 | 促销播报、广告配音 |
| 角色配音 | `妩媚妲己` | 音色偏亮，语调轻盈上扬 | 有声书角色、娱乐配音 |

**男声（11 个）**

| 风格分类 | 调用名称 | 音色特点 | 常见场景 |
| :--- | :--- | :--- | :--- |
| 旁白 / 讲述 | `灵楷` | 音色偏低沉，节奏舒缓平稳 | 纪录片旁白、城市视频、散文朗读 |
| 旁白 / 讲述 | `灵小川` | 音色醇厚，语调舒缓细腻 | 纪录片解说、电台、产品评测 |
| 旁白 / 讲述 | `灵小锋` | 音色沉稳，语气自然笃定 | 日常对话、剧集旁白、解说 |
| 旁白 / 讲述 | `灵江` | 音色温和沉稳，语速偏慢 | 回忆录、电台、宣传片旁白 |
| 旁白 / 讲述 | `灵旭` | 音色清晰干净，语调平缓 | 有声书、电台、个人视频旁白 |
| 播报 / 推广 | `灵小琪` | 音色明亮，语调轻快 | 探店视频、内容推荐、生活视频 |
| 角色配音 | `灵空` | 音色低沉，带轻声气音，节奏慢 | 低声独白、夜间播报、剧情对话 |
| 角色配音 | `灵宇` | 音色偏中低，语气轻松自然 | 广播剧、有声小说、角色互动 |
| 角色配音 | `灵朗` | 音色低沉，语速沉稳 | 角色配音、语音留言、广播剧 |
| 角色配音 | `悟空` | 语气起伏明显，节奏变化丰富 | 故事讲述、动画旁白、有声小说 |
| 角色配音 | `皮六` | 音色明亮干脆，节奏张力强 | 广告旁白、反转解说、预告片 |

#### 带情感后缀的中文音色（49 组，共 197 个调用名称）

调用时请按 `<基础音色>_<情感>` 拼接传入（例如 `灵惜梦_高兴`、`灵阅川_悲伤`），不要翻译或改动名称。

**女声（27 组）**

| 风格分类 | 基础音色 | 音色特点 | 可用情感后缀 |
| :--- | :--- | :--- | :--- |
| 播报 / 讲解 | `灵叙柔` | 吐字清晰，语调端庄平稳 | 高兴、惊讶 |
| 播报 / 讲解 | `灵语冰` | 咬字精准，语气客观清晰 | 高兴、悲伤、惊讶 |
| 播报 / 讲解 | `灵心恬` | 音色利落，语调冷静客观 | 中性、高兴、悲伤、生气、惊讶、恐惧、厌恶 |
| 播报 / 讲解 | `灵若虚` | 音色清晰，语调平稳客观 | 中性、高兴、悲伤、生气、惊讶、厌恶 |
| 播报 / 讲解 | `灵采薇` | 音色温和，吐字清晰平稳 | 高兴、生气、厌恶 |
| 播报 / 讲解 | `灵绮木` | 语气温和笃定，适合科普讲解 | 高兴、生气、厌恶 |
| 播报 / 讲解 | `灵惜蕊` | 音色清晰，发音标准，语调耐心 | 高兴、悲伤、生气、惊讶、恐惧、厌恶 |
| 旁白 / 讲述 | `灵风信` | 音色偏亮柔和，语调平缓 | 中性、高兴、悲伤、生气、厌恶 |
| 旁白 / 讲述 | `灵语恬` | 音色清晰温和，语气平稳 | 中性、高兴、悲伤、生气、惊讶、恐惧 |
| 旁白 / 讲述 | `灵语萱` | 音色柔和清晰，语调舒缓 | 高兴、悲伤、生气、恐惧、厌恶 |
| 旁白 / 讲述 | `灵妩月` | 音色温和沉稳，语气平和 | 高兴、悲伤、生气、惊讶、恐惧、厌恶 |
| 旁白 / 讲述 | `灵汐月` | 音色柔和，语速偏慢 | 高兴、悲伤 |
| 旁白 / 讲述 | `灵黛嗔` | 音色温和，语气平实肯定 | 高兴、厌恶 |
| 旁白 / 讲述 | `灵熙婉` | 音色偏亮，语调轻快自然 | 高兴、悲伤、恐惧 |
| 日常对话 | `灵悦澜` | 音色偏亮，语气轻松活泼 | 中性、高兴、悲伤、生气、恐惧、厌恶 |
| 日常对话 | `灵未央` | 音色偏亮，语调偏上扬 | 中性、高兴、悲伤、生气、惊讶、恐惧 |
| 日常对话 | `灵雨汐` | 音色柔和，语速偏轻缓 | 中性、高兴、悲伤、惊讶、恐惧 |
| 日常对话 | `灵素心` | 音色偏亮，语调轻快 | 悲伤、厌恶 |
| 日常对话 | `灵语烟` | 音色明亮，语速轻快 | 高兴、悲伤、生气、恐惧、厌恶 |
| 日常对话 | `灵梦瑶` | 音高偏高，吐字清晰柔和 | 中性、高兴、悲伤、生气、惊讶 |
| 职场 / 沟通 | `灵惜梦` | 音色清晰，语气干脆自然 | 中性、高兴、悲伤、生气、惊讶、恐惧、厌恶 |
| 职场 / 沟通 | `灵御心` | 音色明亮，语调直接利落 | 中性、高兴、生气 |
| 职场 / 沟通 | `灵悦兮` | 音色明亮，语速轻快 | 中性、高兴、悲伤、生气、惊讶、恐惧、厌恶 |
| 职场 / 沟通 | `灵慈萱` | 音色清晰，语气自然直接 | 悲伤、生气、恐惧 |
| 职场 / 沟通 | `灵律雅` | 语调克制平稳，偏日常口语 | 高兴、生气、恐惧 |
| 角色配音 | `灵妙音` | 音色偏低沉，语气果断 | 高兴、悲伤、惊讶、恐惧、厌恶 |
| 角色配音 | `灵心澜` | 音色沉稳，语速偏慢，语气笃定 | 高兴、悲伤 |

**男声（22 组）**

| 风格分类 | 基础音色 | 音色特点 | 可用情感后缀 |
| :--- | :--- | :--- | :--- |
| 播报 / 讲解 | `灵阅川` | 音色浑厚低沉，语调庄重平稳 | 高兴、悲伤、生气、恐惧、厌恶 |
| 播报 / 讲解 | `灵卓然` | 音色醇厚，发音标准，语调客观 | 悲伤、恐惧 |
| 播报 / 讲解 | `灵犀言` | 音色低沉浑厚，吐字稳重 | 悲伤、生气 |
| 播报 / 讲解 | `灵决冥` | 咬字精准，语调冷静平直 | 生气、恐惧、厌恶 |
| 播报 / 讲解 | `灵嘉肴` | 音色明亮，发音标准，语调理性 | 中性、恐惧 |
| 播报 / 讲解 | `灵浅忧` | 音色偏亮，咬字清晰客观 | 高兴、悲伤、恐惧、厌恶 |
| 播报 / 讲解 | `灵妙声` | 发音标准，音色偏清亮（官方目录归为男声） | 中性、悲伤 |
| 旁白 / 讲述 | `灵亦尘` | 音色温和，偏日常自然口语 | 中性、恐惧 |
| 旁白 / 讲述 | `灵言澈` | 音色温和，叙述平稳 | 中性、高兴 |
| 旁白 / 讲述 | `灵孤影` | 音色沉稳，语调平实 | 中性 |
| 旁白 / 讲述 | `灵信远` | 音色清晰温和，语气轻松 | 高兴、悲伤、生气、惊讶、恐惧 |
| 旁白 / 讲述 | `灵思齐` | 音色偏亮，语气亲切平稳 | 高兴、悲伤、惊讶、恐惧、厌恶 |
| 旁白 / 讲述 | `灵旭扬` | 音色温和，语调偏柔 | 高兴、悲伤、生气、惊讶、恐惧、厌恶 |
| 旁白 / 讲述 | `灵昭野` | 音色偏亮，语气轻松 | 高兴、悲伤、厌恶 |
| 日常对话 | `灵逸风` | 音色清爽，语调随意松弛 | 中性、高兴、悲伤、惊讶、恐惧 |
| 日常对话 | `灵渊霆` | 语气自然松弛，偏日常口语 | 高兴、悲伤、生气、惊讶、恐惧、厌恶 |
| 日常对话 | `灵断尘` | 语调轻快，表达干脆 | 高兴、悲伤、惊讶、恐惧、厌恶 |
| 日常对话 | `灵寒陌` | 音色偏亮，语速偏快 | 高兴、厌恶 |
| 职场 / 沟通 | `灵惊鸿` | 语气干脆随和，偏沟通场景 | 高兴、悲伤、生气、惊讶、厌恶 |
| 角色配音 | `灵晓声` | 音色偏低沉，语气从容笃定 | 中性、高兴、悲伤、惊讶、厌恶 |
| 角色配音 | `灵语尘` | 音色低沉略沙哑，适合独白与悬疑 | 中性、高兴、悲伤、惊讶、恐惧、厌恶 |
| 角色配音 | `灵惊涛` | 带南宁地域口音，偏日常口语 | 恐惧 |

</details>
---

## 第四部分：FAQ（按现象查询如何控制）

| 遇到的现象 | 可能的原因 | 建议的调整方法 |
| :--- | :--- | :--- |
| 让模型分析短录音的情绪和意图，它却只输出了 `<语种>\t<原话转写>` | 默认快捷调用把文字放在音频前面，在 `thinking=False` 下模型顺着音频结尾继续做语音转写 | 改用 `messages` 把 `audio` 放在 `text` 前面并保持默认不加 `system_prompt`（低延迟首选），或开启 `thinking=True` 并设 `max_new_tokens=1024`（见第 3.2 节） |
| 让模型把 5 分钟英文会议总结并翻译为中文，结果它一直在逐字转写英文原话，或者开思考后返回空 | 默认快捷调用在长音频下容易退化成原文转写；而开启 `thinking=True` 时，长会议思考过程可能用完 `max_new_tokens=1024` 导致返回空 | 改用 `messages` 先放 `audio`、后放 `text`，保持 `thinking=False`、`max_new_tokens=512` 与 `no_repeat_ngram_size=10`（见第 3.2 节）；如必须开思考，把 `max_new_tokens` 进一步调大 |
| 换成音频在前、文字在后之后，分析外语短录音时漏写了语种，或回答过于简短 | 额外传入了中文 `system_prompt` 容易干扰外语语种判断；关闭思考默认回复偏精炼 | 去掉额外的中文 `system_prompt`；若需要更详细的分点回答，把「按提问逐项分点作答」简短附在用户文字末尾（见第 3.2 节） |
| 开启 `thinking=True` 后 `result.text` 为空，且 `spoken_dialogue` 返回 `audio=None` | 思考过程用完了 `max_new_tokens`（默认 `512`）仍未闭合 `</think>` | 把 `max_new_tokens` 调大到 `1024` 以上，并在代码里检查 `finish_reason == "length" and not result.text` |
| 语音问答本来只需要两句话，结果生成了八十多秒的冗长语音 | `spoken_dialogue` 下未限制回复格式，Thinker 输出了带星号、编号和公式的 Markdown 文本 | 在 `system_prompt` 中明确要求纯口语简洁回复，不要使用 Markdown 符号和数学公式（见第 3.3 节） |
| 传了 `hotwords=[...]`、`cfg_scale=` 或 `ddpm_steps=` 没报错，但完全不起作用 | `model.generate()` 的 `**kwargs` 不会向下传递，而是直接忽略 | `asr` 词汇表改写进 `text` 参数（见第 3.4 节）；Talker 的合成参数改通过 `BailingModel.generate(model._get_talker(), ...)` 传入（见第 3.6 节） |
| 直接调用 `model._get_talker().generate(..., instruct=...)` 报 `TypeError` | `Talker.generate()` 内部已经构造并传递了一次 `instruct` 参数导致冲突 | 改用父类 `BailingModel.generate(model._get_talker(), ...)` 传入自定义 `instruct` |
| 对话回复里把 `[chuckles warmly]` 或 `（笑着说）` 念了出来 | 使用了没有白名单限制的系统提示词，Thinker 自己编造了未登记的标签 | 改用中文 `system_prompt`，并在里面明确列出 14 个官方标签白名单，要求不要自造标签（见第 3.5 节） |
| 绑定某个声纹直接调用内置合成模块，情绪指令没有变化，或声音偏尖细 | 绑定固定声纹限制了语气变化幅度，把音高设得很高的中文模板容易让声音发尖 | 不需要固定声纹时改为 `use_zero_spk_emb=True` 并优先用英文风格描述；必须固定声纹调情绪时换用 `Ming-3.0-tts-tiny (7.9B)` |
| 用纯文字风格描述读长文章时，后半段出现乱码或反复重复 | 风格指令跳过了约 24 字的自动切分，超出单次处理长度上限 | 先在外部按短句切分再调用，或者换用 `Ming-3.0-tts-tiny (7.9B)` 的两步参考做法 |
| 克隆中文长文时，偶尔听到比较明显的吸气或换气声 | 个别短句起止处的换气声偏重 | 对个别异常句段更换随机种子重新生成，或改用 `Ming-3.0-tts-tiny (7.9B)` 的短句切分方案 |

---

## 相关文档

- 本地部署指南：[Ming-3.0-audio-tiny (9.3B) 在 Apple Silicon Mac 上的部署指南](../../local-deploy/ming-3.0-audio/mac-mlx-ming-3-0-audio-tiny-zh.ipynb)
- 同系列其他模型指南：[Ming-3.0-tts-tiny (7.9B) 使用与提示词指南](../ming-3.0-tts-tiny/ming-3-0-tts-tiny-zh.ipynb) · [Ming-3.0-tts-0.5B 使用与提示词指南](../ming-3.0-tts-0.5b/ming-3-0-tts-0-5b-zh.ipynb) · [Ming-3.0-asr-tiny (~8.6B–9B) 使用与提示词指南](../ming-3.0-asr-tiny/ming-3-0-asr-tiny-zh.ipynb)
