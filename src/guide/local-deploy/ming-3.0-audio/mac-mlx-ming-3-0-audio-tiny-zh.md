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

# Ming-3.0-audio-tiny on Apple Silicon Mac (MLX-Audio) 部署指南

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
> 在 GitHub 网页端浏览 `.ipynb` 时，`<audio>` 内嵌播放器会被自动过滤；如需在网页端直接播放全部试听样本，可通过 [nbviewer 在线阅览本指南](https://nbviewer.org/github/inclusionAI/ling-cookbook/blob/main/guide/local-deploy/ming-3.0-audio/mac-mlx-ming-3-0-audio-tiny-zh.ipynb) 或在本地 JupyterLab 中打开。

> [!TIP]
> 如果你已经完成部署，想查看跨硬件的语音对话、语音合成、长文本朗读与 Do's / Don'ts，请参阅 [Ming-3.0-audio-tiny (9.3B) 使用与提示词指南](../../model-usage/ming-3.0-audio/ming-3-0-audio-tiny-zh.ipynb)。

Ming-3.0-audio-tiny 是 9.3B 总参 / 2.7B 激活的端到端音频语言模型，单套权重同时支持语音转写、音频理解问答、长音频赏析、思考推理、纯文本对话以及 44.1 kHz 语音回复。内置的 Qwen2 Talker 语音合成模块仅在需要时加载，只有在请求 `spoken_dialogue` 或 `tts` 任务时才会载入内存。

本指南以自然科学问答、生活对话与音乐赏析为示例场景，演示在 Apple Silicon Mac 上通过 `mlx-audio`（`mlx_audio.sts` 模块）部署并验证 `Ming-3.0-audio-tiny` 的 6 种任务模式与参数边界。权重内置原生 MLX CAMPPlus 声纹编码器（`talker/speaker_encoder/campplus.safetensors`），参考音频音色克隆不依赖 PyTorch、FLA 或 ONNX Runtime。

---

### 设备内存门槛与量化选型矩阵

全精度版本置顶列出。8-bit 与 4-bit 量化仅压缩 Thinker 语言主干与文本输出头，Whisper 音频编码器、MoE 路由器以及内置 Talker（磁盘占约 3.0 GB，载入后内存增加约 3.0 GB）均保持浮点精度。

| 部署规格 | MLX 权重仓库 | 磁盘体积 | 实测峰值内存（仅 Thinker / 含 Talker） | 适用 Mac 设备 |
| :--- | :--- | :---: | :---: | :--- |
| BF16 全精度 | `mlx-community/Ming-3.0-audio-tiny-bf16` | 19 GB | 17.29 GB / 20.30 GB | MacBook Pro 36GB / 48GB+ |
| 8-bit 量化 | `mlx-community/Ming-3.0-audio-tiny-8bit` | 12 GB | 9.90 GB / 12.91 GB | MacBook Pro 24GB / 36GB / 48GB |
| 4-bit 量化 | `mlx-community/Ming-3.0-audio-tiny-4bit` | 8.2 GB | 5.95 GB / 8.95 GB | MacBook Air / Pro 16GB+ |

> [!TIP]
> 环境要求与能力边界：
> - macOS + Apple Silicon 芯片，Python 3.11 或 3.12（本文档实测环境为 Apple M5 Pro 48GB，macOS 27.0，Python 3.12.14，`mlx 0.32.5`，`mlx-audio 0.6.11`）。
> - 如国内网络直连 Hugging Face 较慢或超时，可使用 `modelscope download --model mlx-community/Ming-3.0-audio-tiny-8bit --local_dir ./models/Ming-3.0-audio-tiny-8bit` 下载到本地后，将本地目录路径直接传给 `--model` 或 `load()`。
> - `mlx-audio` 当前仅支持离线生成（`stream=True` 会抛出 `ValueError`），不支持 MTP 投机解码，且仅适配 Tiny（9.3B），不包含 126B Flash。

---

### 任务模式选择与参数生效范围

`Ming-3.0-audio-tiny` 通过同一个调用入口提供 6 种 `task` 模式，底层由 Thinker（多模态理解与文本生成）和 Talker（声学合成）两个阶段组成。理清任务路由与参数生效范围，可以避免多数调用误区。

#### 6 种任务模式对照

| `task` 取值 | 典型输入 | 输出形态 | 是否加载 Talker | 内部消息拼装与适用场景 |
| :--- | :--- | :--- | :---: | :--- |
| `asr` | `audio`（可选自定义 `text`） | 纯文本转写 | 否 | 构造 `[audio, text or ASR_INSTRUCTION]`，输出时自动剥离 `<语种>\t` 前缀；支持在 `text` 中拼接 `Hotwords: ...` 来提高专有名词的识别准确度 |
| `audio_understanding` | `audio` + `text`，或 `messages` | 文本分析与摘要 | 否 | 构造 `[text, audio]`；适合音乐编排分析、多说话人播客总结、副语言与情绪理解、多音频对比 |
| `speech_to_text` | 仅 `audio`（或 `messages`） | 文本回答 | 否 | 语音提问直接转文本回复，无需额外 `text` 指令，且省去约 3.0 GB 的 Talker 内存占用 |
| `text` | 仅 `text`（或纯文本 `messages`） | 文本回答 | 否 | 纯文本对话或开启 `thinking=True` 进行分步推理，不触发音频编码器 |
| `spoken_dialogue` | `audio`（可选 `text`）或 `messages` | 文本 + 44.1 kHz 语音 | 是（按需加载） | Thinker 生成回复文本后交由 Talker 合成语音；开启 `thinking=True` 时思考过程留在 `result.reasoning`，仅朗读 `result.text` |
| `tts` | 仅非空 `text`（禁止传入 `audio`/`messages`） | 44.1 kHz 语音 | 是（按需加载） | 完全跳过 Thinker（`prompt_tokens=0`），将 `text` 直接送入内置 Talker 合成语音；适合模型已载入内存时的直接配音 |

#### 参数作用范围与实测边界

`model.generate(...)` 的参数按作用阶段分为三类，实机测试中有几项容易踩坑的默认行为需要注意：

- Thinker 解码参数（仅影响文本生成，不作用于 Talker）：
  - `thinking`（默认 `False`）：开启后在 `<think>...</think>` 内输出推理链并拆分为 `result.reasoning` 与 `result.text`。如果推理耗尽了 `max_new_tokens` 仍未输出 `</think>`，`result.text` 会为空字符串，在 `spoken_dialogue` 下也不会合成语音（`result.audio` 为 `None`）。开启思考模式时建议将 `max_new_tokens` 设为 `1024`。
  - `temperature`（默认 `0.0`）与 `top_p`（默认 `1.0`）：在 2.7B 激活参数的 MoE 规模下，开启 `thinking=True` 进行数值或逻辑推算时，默认贪婪解码（`temperature=0.0`）的事实稳定性显著高于随机采样。
  - `no_repeat_ngram_size`（默认 `0`）：与专用转写模型 `ming_v3_asr` 默认 `10` 不同，`ming_v3_audio` 默认关闭重复抑制。在 `thinking=False` 下的长音频摘要或详细声学描述中，关闭该参数可能出现整段复读直至触顶 `max_new_tokens`；建议在 `asr` 和长音频理解场景显式传入 `no_repeat_ngram_size=10`。
  - `max_new_tokens`（默认 `512`）与 `max_tokens`（默认 `None`）：若同时传入，以 `max_tokens` 为准。
  - `system_prompt`：为单轮或 `messages` 前置系统提示词（若 `messages[0]` 已为 `system` 角色则会报错冲突）。
- Talker 合成参数（仅在 `spoken_dialogue` 与 `tts` 阶段生效）：
  - `voice`（默认 `"US_James"`）：未提供 `ref_audio` 和 `spk_emb` 时，内部通过 `ming3_instruction(ip=voice)` 指定角色音色，实测中文可用 `灵小柔`、`灵楷`，英文可用 `US_James`。
  - `ref_audio`、`ref_text`、`spk_emb`：传入 `ref_audio` 时自动调用内置 CAMPPlus 提取声纹向量实现零样本克隆；配合 `ref_text` 可提升语气和停顿与参考音频的接近程度（仅传 `ref_text` 不传 `ref_audio` 会抛出 `ValueError`）。
  - `max_talker_steps`（默认 `1000`）：限制 Talker 声学生成步数上限，回复文字较长导致语音尾音截断时调大此值。
- 不会被 `model.generate(...)` 透传的参数（源码级注意项）：
  - `ming_v3_audio.Model.generate()` 签名包含 `**kwargs` 但内部未将其转发给 Thinker 或 Talker。通过通用 CLI `mlx_audio.sts.generate` 传入的 `--instruct`、`--audio-temperature`、`--top-k`，或在 Python 中传入 `hotwords=`、`cfg_scale=`、`ddpm_steps=`，均会被直接忽略且不报错。
  - 若需要精细调节 Talker 的 `cfg_scale`、`ddpm_steps`、方言或情感指令，可直接访问 `model._get_talker()`（见步骤 5.3），或在独立配音场景改用专用的 `Ming-3.0-tts` 模型。
- 短音频下的提示词注意项：
  - 在 2 至 3 秒的极短语音上，若 `audio_understanding` 在 `thinking=False` 下使用含「判断语种」或过于宽泛的提示词，模型可能只输出简短的语音转写结果。对短语音做意图或语气分析时建议开启 `thinking=True`；如果只需要直接回答语音中的问题，应直接选用 `task="speech_to_text"` 或 `task="spoken_dialogue"`。

+++

### 步骤 1: 准备 Python 虚拟环境与安装 mlx-audio

创建独立 Python 3.12 虚拟环境并安装 `mlx-audio` 与音频读写库：

```{code-cell}
!brew install uv 2>/dev/null || pip3 install -U uv
!uv venv --python 3.12 .venv
!source .venv/bin/activate && uv pip install -U mlx-audio soundfile
```

检查当前安装版本（`mlx` 模块不暴露 `__version__`，需通过 `importlib.metadata` 读取）：

```{code-cell}
!source .venv/bin/activate && python -c "import importlib.metadata, platform; print('Python:', platform.python_version(), '| mlx:', importlib.metadata.version('mlx'), '| mlx-audio:', importlib.metadata.version('mlx-audio'))"
```

实测运行输出：

```text
Python: 3.12.14 | mlx: 0.32.5 | mlx-audio: 0.6.11
```

+++

### 步骤 2: 准备测试音频与 CLI 快速验证

先利用模型自带的 `tts` 模式生成一条清晰的自然科学提问音频「为什么雨后的天空经常会出现彩虹？」（也可替换为手机录制的任意生活提问 WAV/MP3 文件，模型会自动重采样至 16 kHz），并下载一段 2 分半的流行歌曲用于后续音乐编排理解测试：

```{code-cell}
!mkdir -p outputs/ming_audio_samples outputs/ming_audio_verify
!source .venv/bin/activate && python -m mlx_audio.sts.generate \
  --model mlx-community/Ming-3.0-audio-tiny-8bit \
  --task tts \
  --text "为什么雨后的天空经常会出现彩虹？" \
  --voice 灵小柔 \
  --seed 42 \
  --output-path outputs/ming_audio_samples/sample_rainbow.wav
!curl -fsSL https://raw.githubusercontent.com/inclusionAI/Ming-3.0-audio-flash/main/examples/audio/music.mp3 -o outputs/ming_audio_samples/music.mp3
!ls -lh outputs/ming_audio_samples
```

示例提问原声试听（`sample_rainbow.wav`：「为什么雨后的天空经常会出现彩虹？」）：

<audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/input-question-rainbow.mp3"></audio> · [input-question-rainbow.mp3](../../../resources/assets/ming-3.0-audio/input-question-rainbow.mp3)

首次运行命令会自动下载权重（BF16 19 GB，8-bit 12 GB，4-bit 8.2 GB）。如果未指定 `--output-path`，CLI 会默认在 `--audio` 所在目录写出 `<原文件名>_output.txt`（使用 `--messages` 时默认写入当前目录 `sts_output.txt`）。

#### 选项 A：BF16 全精度版端到端语音回复（36GB / 48GB Mac）

```{code-cell}
!source .venv/bin/activate && python -m mlx_audio.sts.generate \
  --model mlx-community/Ming-3.0-audio-tiny-bf16 \
  --audio outputs/ming_audio_samples/sample_rainbow.wav \
  --task spoken_dialogue \
  --text "请用一两句通俗自然的中文回答这段提问。" \
  --voice 灵小柔 \
  --max-new-tokens 96 \
  --max-talker-steps 300 \
  --seed 42 \
  --output-path outputs/ming_audio_verify/cli_answer_bf16.wav
```

实测运行输出（同时生成 `.wav` 与同名 `.txt`）：

```text
Saved: outputs/ming_audio_verify/cli_answer_bf16.wav
因为雨后空气中充满小水滴，阳光照射时会发生折射和反射，把白光分解成七种颜色，就形成了彩虹。
Saved: outputs/ming_audio_verify/cli_answer_bf16.txt
```

#### 选项 B：8-bit 量化版多音频对比理解（24GB / 48GB Mac）

先准备包含提问与回复两段音频的 JSON 消息文件，再通过 `--messages` 与 `--thinking` 调用：

```{code-cell}
import json
from pathlib import Path

multi_messages = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "请分别概括以下两段音频各自说了什么，并说明第二段音频是否在回答第一段音频的问题。"},
            {"type": "audio", "audio": "outputs/ming_audio_samples/sample_rainbow.wav"},
            {"type": "audio", "audio": "outputs/ming_audio_verify/cli_answer_bf16.wav"},
        ],
    }
]
msg_path = Path("outputs/ming_audio_verify/multi_messages.json")
msg_path.parent.mkdir(parents=True, exist_ok=True)
msg_path.write_text(json.dumps(multi_messages, ensure_ascii=False, indent=2), encoding="utf-8")

!source .venv/bin/activate && python -m mlx_audio.sts.generate \
  --model mlx-community/Ming-3.0-audio-tiny-8bit \
  --messages outputs/ming_audio_verify/multi_messages.json \
  --task audio_understanding \
  --thinking \
  --max-new-tokens 1024
```

实测运行输出：

```text
第一段音频内容概括：
第一段音频提出了一个问题：为什么雨后的天空经常会出现彩虹？

第二段音频内容概括：
第二段音频解释了原因：雨后空气中充满小水滴，阳光照射时会发生折射和反射，把白光分解成七种颜色，从而形成了彩虹。

第二段音频是否在回答第一段音频的问题：
是的，第二段音频在回答第一段音频的问题。它详细说明了彩虹形成的物理机制（小水滴、折射、反射、白光分解），直接解答了“为什么雨后的天空经常会出现彩虹”这一疑问。
Saved: sts_output.txt
```

#### 选项 C：4-bit 量化版语音转写（16GB Mac）

```{code-cell}
!source .venv/bin/activate && python -m mlx_audio.sts.generate \
  --model mlx-community/Ming-3.0-audio-tiny-4bit \
  --audio outputs/ming_audio_samples/sample_rainbow.wav \
  --task asr
```

实测运行输出：

```text
为什么雨后的天空经常会出现彩虹
Saved: outputs/ming_audio_samples/sample_rainbow_output.txt
```

+++

### 步骤 3: 验证 6 种任务模式（Python SDK 全任务测试）

下面以 `mlx-community/Ming-3.0-audio-tiny-8bit` 为例（可按内存替换为 `-bf16` 或 `-4bit`，或直接填写本地目录路径），逐项验证 6 种 `task` 模式与关键参数效果。

#### 步骤 3.1: 语音转写（`asr`，支持传入词汇表）与语音问答（`speech_to_text`）

`asr` 模式不接收 `hotwords` 关键字参数，但可通过在 `ASR_INSTRUCTION` 后拼接 `Hotwords: ...` 传入科普术语或生僻词；`speech_to_text` 直接理解语音内容并以文本作答，不触发 Talker 加载。

```{code-cell}
from pathlib import Path
from mlx_audio.sts import load
from mlx_audio.sts.models.ming_v3_audio.ming_v3_audio import ASR_INSTRUCTION

MODEL_ID = "mlx-community/Ming-3.0-audio-tiny-8bit"
AUDIO_PATH = "outputs/ming_audio_samples/sample_rainbow.wav"
OUT_DIR = Path("outputs/ming_audio_verify")
OUT_DIR.mkdir(parents=True, exist_ok=True)

model = load(MODEL_ID, strict=True)

res_asr = model.generate(AUDIO_PATH, task="asr", no_repeat_ngram_size=10)
print(f"[asr] ({res_asr.processing_time:.2f}s) {res_asr.text}")

res_stt = model.generate(AUDIO_PATH, task="speech_to_text", max_new_tokens=128)
print(f"[speech_to_text] ({res_stt.processing_time:.2f}s) {res_stt.text}")
print("talker loaded:", model._talker is not None)

# 如需提高专有术语的识别准确度，可在 ASR_INSTRUCTION 后拼接 Hotwords 列表
hotword_prompt = f"{ASR_INSTRUCTION} Hotwords: 彩虹, 折射, 色散"
res_asr_hw = model.generate(AUDIO_PATH, task="asr", text=hotword_prompt, no_repeat_ngram_size=10)
print(f"[asr + hotwords] {res_asr_hw.text}")
```

实测运行结果：

```text
[asr] (0.42s) 为什么雨后的天空经常会出现彩虹
[speech_to_text] (0.28s) 雨后的天空经常会出现彩虹是因为雨后空气中充满了水滴，这些水滴会反射和折射阳光，形成彩虹。
talker loaded: False
[asr + hotwords] 为什么雨后的天空经常会出现彩虹
```

#### 步骤 3.2: 音频理解（短语音意图、双人生活播客与 2 分半歌曲赏析）

对短提问录音做意图与语气分析时开启 `thinking=True`；对完整 2 分半歌曲或双人生活讨论录音（如本仓库 `Ming-3.0-tts` 章节合成的「煎鸡蛋要做几分熟」双人播客）做编排与观点提炼时开启 `no_repeat_ngram_size=10` 防止重复循环：

```{code-cell}
import mlx.core as mx

res_short = model.generate(
    AUDIO_PATH,
    task="audio_understanding",
    text="请分析这段语音的说话内容、语气风格和表达意图，用中文回答。",
    thinking=True,
    max_new_tokens=1024,
)
print(f"[short + thinking] time={res_short.processing_time:.2f}s | gen_tok={res_short.generation_tokens}")
print(res_short.text)

mx.reset_peak_memory()
res_music = model.generate(
    "outputs/ming_audio_samples/music.mp3",
    task="audio_understanding",
    text="请用中文分点分析这首歌曲的曲风、主奏乐器编排、人声质感与情感走向。",
    max_new_tokens=320,
    no_repeat_ngram_size=10,
)
print(
    f"\n[music 153s] time={res_music.processing_time:.2f}s | "
    f"prompt_tok={res_music.prompt_tokens} | gen_tok={res_music.generation_tokens} | "
    f"peak_gb={mx.get_peak_memory() / 1e9:.2f}"
)
print(res_music.text)
```

实测运行结果：

```text
[short + thinking] time=5.40s | gen_tok=578
说话内容：
说话者提出了一个关于自然现象的疑问：“为什么雨后的天空经常会出现彩虹？”内容明确，直接指向了雨后天空出现彩虹这一视觉现象。

语气风格：
整体语气是好奇、探究且礼貌的。表达非常直接，没有复杂的修饰或情感起伏，呈现出一种求知欲和轻松自然的交流氛围。

表达意图：
说话者的主要意图是获取关于彩虹形成机制的科学解释或自然知识（涉及光的折射、反射和色散原理），属于科普性质的求知行为。

[music 153s] time=2.64s | prompt_tok=1003 | gen_tok=105 | peak_gb=10.52
一首温柔而富有电影感的抒情曲，以细腻的钢琴琶音和弦开场，铺陈出空灵而内省的氛围。清澈的女声进入，演唱轻柔而真挚，浸在混响之中。编曲逐渐推进，弦乐铺底增添情感深度，鼓组在副歌部分以轻柔的打击乐和轻柔的镲片声加入，带来动态提升。歌曲在主歌与副歌之间保持细腻的动态对比，最终在渐弱的钢琴与持续和弦中淡出。
```

说明：153 秒完整歌曲经 Whisper 编码器压缩为 1003 个 prompt token（约 6.5 token/秒），在 8-bit 规格下仅耗时 2.64 秒、峰值内存 10.52 GB。若输入双人日常播客（例如「煎鸡蛋要做几分熟」讨论音频），模型可在 0.91 秒内分别提炼两位说话人的全熟焦脆派与七分熟溏心派观点及清水焖锅做法。

#### 步骤 3.3: 纯文本思考推理（`task="text"` + `thinking=True`）

验证纯文本思考链分离输出（`result.reasoning` 与 `result.text`），以生活常见的雷声测距为例，使用默认 `temperature=0.0` 并给出 `max_new_tokens=1024` 预算：

```{code-cell}
res_think = model.generate(
    text="如果看到闪电后隔了 6 秒才听到雷声，雷暴大约离我们多远？请按声速 340 米每秒给出计算过程。",
    task="text",
    thinking=True,
    temperature=0.0,
    max_new_tokens=1024,
)
print(f"[text + thinking] time={res_think.processing_time:.2f}s | gen_tok={res_think.generation_tokens} | finish={res_think.finish_reason}")
print("[reasoning head]", (res_think.reasoning or "")[:120], "...")
print("[text]\n", res_think.text)
```

实测运行结果：

```text
[text + thinking] time=2.74s | gen_tok=294 | finish=stop
[reasoning head] 用户问的是：看到闪电后隔了6秒才听到雷声，雷暴大约离我们多远？声速340米每秒。这是一个简单的物理计算：距离 = 速度 × 时间。距离 = 340 m/s × 6 s = 2040 米 = 2.04 公里。 ...
[text]
 ## 计算过程
已知声速 v = 340 m/s，声传播时间 t = 6 s。
由公式 s = v × t，代入计算得：s = 340 × 6 = 2040 m = 2.04 km。
结论：雷暴大约距离我们 2040 米（约 2 公里）。
```

#### 步骤 3.4: 端到端语音回复（`spoken_dialogue`）与直接合成语音（`tts`）

请求 `spoken_dialogue` 或 `tts` 时，模型按需加载内置 Qwen2 Talker 并输出 44.1 kHz 语音。下面分别演示预置音色回复、开启 `thinking=True` 静默思考后口语回复、参考音频零样本克隆以及跳过 Thinker 的直接 `tts` 语音合成：

```{code-cell}
import numpy as np
import soundfile as sf
from mlx_audio.audio_io import write

def save_and_report(tag, result, out_path):
    if result.audio is None:
        print(f"[{tag}] audio=None | text={result.text}")
        return
    write(str(out_path), result.audio, result.sample_rate)
    data, sr = sf.read(out_path)
    rms = float(np.sqrt(np.mean(np.square(data))))
    print(
        f"[{tag}] time={result.processing_time:.2f}s | sr={sr} | "
        f"dur={len(data) / sr:.2f}s | rms={rms:.4f} | text={result.text}"
    )

# 1. 预置中文女声（灵小柔）端到端语音回复
res_dlg = model.generate(
    AUDIO_PATH,
    task="spoken_dialogue",
    text="请用一两句通俗自然的中文回答这段提问。",
    voice="灵小柔",
    max_new_tokens=96,
    max_talker_steps=300,
    seed=42,
)
save_and_report("spoken_dialogue_lingxiaorou", res_dlg, OUT_DIR / "dlg_lingxiaorou.wav")

# 2. 开启 thinking=True：思考链保留在 reasoning，仅朗读最终口语回答
res_think_dlg = model.generate(
    AUDIO_PATH,
    task="spoken_dialogue",
    text="请直接用一两句简洁口语化的中文向小朋友解释，不要输出标题或分点。",
    thinking=True,
    temperature=0.0,
    max_new_tokens=1024,
    voice="灵小柔",
    max_talker_steps=340,
    seed=42,
)
print(f"[thinking reasoning chars] {len(res_think_dlg.reasoning or '')}")
save_and_report("spoken_dialogue_thinking", res_think_dlg, OUT_DIR / "dlg_think_lingxiaorou.wav")

# 3. 零样本参考音色克隆（先生成一段男声参考音，再由内置原生 MLX CAMPPlus 声纹编码器克隆回复）
ref_male_wav = OUT_DIR / "ref_male_breakfast.wav"
ref_male_text = "早起做一顿热腾腾的早餐，是一天里最舒服的时刻。"
r_ref = model.generate(text=ref_male_text, task="tts", voice="灵楷", max_talker_steps=260, seed=42)
write(str(ref_male_wav), r_ref.audio, r_ref.sample_rate)

res_clone = model.generate(
    AUDIO_PATH,
    task="spoken_dialogue",
    text="请用一句简短自然的中文回答这段提问。",
    ref_audio=str(ref_male_wav),
    ref_text=ref_male_text,
    max_new_tokens=96,
    max_talker_steps=300,
    seed=42,
)
save_and_report("spoken_dialogue_zh_clone", res_clone, OUT_DIR / "dlg_zh_clone.wav")

# 4. 跳过 Thinker 直接合成语音（中文男声 灵楷 / 英文男声 US_James）
res_lk = model.generate(
    text="清晨的露珠挂在叶尖上，阳光照过来就像一颗小小的水晶球。",
    task="tts",
    voice="灵楷",
    max_talker_steps=300,
    seed=42,
)
save_and_report("tts_lingkai", res_lk, OUT_DIR / "tts_lingkai.wav")

res_en = model.generate(
    text="After a summer rain shower, sunlight bends through tiny water droplets to paint a rainbow across the sky.",
    task="tts",
    voice="US_James",
    max_talker_steps=320,
    seed=42,
)
save_and_report("tts_us_james", res_en, OUT_DIR / "tts_us_james.wav")
```

实测运行结果：

```text
[spoken_dialogue_lingxiaorou] time=3.21s | sr=44100 | dur=8.80s | rms=0.0641 | text=因为雨后空气中充满小水滴，阳光照射时会发生折射和反射，把白光分解成七种颜色，就形成了彩虹。
[thinking reasoning chars] 970
[spoken_dialogue_thinking] time=9.40s | sr=44100 | dur=9.90s | rms=0.0688 | text=因为雨后天上有很多小水滴，太阳一照，水滴就像小镜子一样，把光拆成了红橙黄绿青蓝紫七种颜色，就变成了彩虹！
[spoken_dialogue_zh_clone] time=2.16s | sr=44100 | dur=6.20s | rms=0.0902 | text=因为雨后空气中悬浮着大量小水滴，阳光照射时发生折射和反射。
[tts_lingkai] time=1.71s | sr=44100 | dur=5.80s | rms=0.0733 | text=清晨的露珠挂在叶尖上，阳光照过来就像一颗小小的水晶球。
[tts_us_james] time=1.69s | sr=44100 | dur=6.00s | rms=0.0499 | text=After a summer rain shower, sunlight bends through tiny water droplets to paint a rainbow across the sky.
```

实机合成样音试听（由本机 `Ming-3.0-audio-tiny-8bit` 生成并转码为 128 kbps MP3）：

| 模式与音色 | 试听与音频文件 |
| :--- | :--- |
| `spoken_dialogue`（预置女声 `灵小柔`） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/spoken-dialogue-lingxiaorou.mp3"></audio><br>[spoken-dialogue-lingxiaorou.mp3](../../../resources/assets/ming-3.0-audio/spoken-dialogue-lingxiaorou.mp3) |
| `spoken_dialogue` + `thinking=True`（静默思考后口语科普） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/spoken-dialogue-thinking-lingxiaorou.mp3"></audio><br>[spoken-dialogue-thinking-lingxiaorou.mp3](../../../resources/assets/ming-3.0-audio/spoken-dialogue-thinking-lingxiaorou.mp3) |
| `spoken_dialogue` + `ref_audio`（内置 CAMPPlus 中文男声克隆） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/spoken-dialogue-zh-clone.mp3"></audio><br>[spoken-dialogue-zh-clone.mp3](../../../resources/assets/ming-3.0-audio/spoken-dialogue-zh-clone.mp3) |
| `tts` 直接合成（预置中文男声 `灵楷`） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/direct-tts-lingkai.mp3"></audio><br>[direct-tts-lingkai.mp3](../../../resources/assets/ming-3.0-audio/direct-tts-lingkai.mp3) |
| `tts` 直接合成（预置英文男声 `US_James`） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/direct-tts-us-james.mp3"></audio><br>[direct-tts-us-james.mp3](../../../resources/assets/ming-3.0-audio/direct-tts-us-james.mp3) |

#### 步骤 3.5: 多音频对比输入（`messages` 格式）

通过结构化 `messages` 传入提问与回复两段音频（每轮支持 `system` / `user` / `assistant`，末尾须为 `user`），配合明确比较问题与 `thinking=True` 获取结构化对比结果：

```{code-cell}
res_multi = model.generate(
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "请分别概括以下两段音频各自说了什么，并说明第二段音频是否在回答第一段音频的问题。"},
                {"type": "audio", "audio": AUDIO_PATH},
                {"type": "audio", "audio": str(OUT_DIR / "dlg_lingxiaorou.wav")},
            ],
        }
    ],
    task="audio_understanding",
    thinking=True,
    max_new_tokens=1024,
)
print(f"[multi-audio] time={res_multi.processing_time:.2f}s | prompt_tok={res_multi.prompt_tokens} | gen_tok={res_multi.generation_tokens}")
print(res_multi.text)
```

实测运行结果：

```text
[multi-audio] time=6.76s | prompt_tok=119 | gen_tok=670
第一段音频内容概括：
第一段音频提出了一个问题：为什么雨后的天空经常会出现彩虹？

第二段音频内容概括：
第二段音频解释了原因：雨后空气中充满小水滴，阳光照射时会发生折射和反射，把白光分解成七种颜色，从而形成了彩虹。

第二段音频是否在回答第一段音频的问题：
是的，第二段音频在回答第一段音频的问题。它详细说明了彩虹形成的物理机制（小水滴、折射、反射、白光分解），直接解答了“为什么雨后的天空经常会出现彩虹”这一疑问。
```

+++

### 步骤 4: 性能测速与峰值内存基准

为避免进程内缓存干扰峰值统计，以下脚本通过独立子进程依次测试 BF16、8-bit 与 4-bit 三种规格，分别记录仅 Thinker 阶段（`speech_to_text`，Talker 未载入）、首次语音对话（冷启动懒加载 Talker）与第二次语音对话（Talker 已常驻）的耗时与峰值内存：

```{code-cell}
import json
import subprocess
import sys

TEST_MODELS = [
    ("BF16", "mlx-community/Ming-3.0-audio-tiny-bf16"),
    ("8-bit", "mlx-community/Ming-3.0-audio-tiny-8bit"),
    ("4-bit", "mlx-community/Ming-3.0-audio-tiny-4bit"),
]

WORKER = r"""
import json, sys, time
import mlx.core as mx
from mlx_audio.sts import load

repo = sys.argv[1]
audio_path = "outputs/ming_audio_samples/sample_rainbow.wav"

mx.reset_peak_memory()
t0 = time.perf_counter()
m = load(repo, strict=True)
load_s = time.perf_counter() - t0

# 1. 仅 Thinker 语音问答（Talker 尚未加载）
t1 = time.perf_counter()
r_stt = m.generate(audio_path, task="speech_to_text", max_new_tokens=128)
stt_s = time.perf_counter() - t1
peak_thinker_gb = mx.get_peak_memory() / 1e9

# 2. 端到端语音回复（冷启动，触发 Talker 懒加载）
t2 = time.perf_counter()
r_dlg1 = m.generate(
    audio_path,
    task="spoken_dialogue",
    text="请用一两句通俗自然的中文回答这段提问。",
    voice="灵小柔",
    max_new_tokens=96,
    max_talker_steps=300,
    seed=42,
)
dlg_cold_s = time.perf_counter() - t2
audio1_s = len(r_dlg1.audio) / r_dlg1.sample_rate if r_dlg1.audio is not None else 0.0
peak_full_gb = mx.get_peak_memory() / 1e9

# 3. 端到端语音回复（热启动，Talker 已常驻内存）
t3 = time.perf_counter()
r_dlg2 = m.generate(
    audio_path,
    task="spoken_dialogue",
    text="请用一两句通俗自然的中文回答这段提问。",
    voice="灵小柔",
    max_new_tokens=96,
    max_talker_steps=300,
    seed=42,
)
dlg_warm_s = time.perf_counter() - t3
audio2_s = len(r_dlg2.audio) / r_dlg2.sample_rate if r_dlg2.audio is not None else 0.0

print(json.dumps({
    "load_s": round(load_s, 2),
    "stt_s": round(stt_s, 2),
    "peak_thinker_gb": round(peak_thinker_gb, 2),
    "dlg_cold_s": round(dlg_cold_s, 2),
    "audio1_s": round(audio1_s, 2),
    "dlg_warm_s": round(dlg_warm_s, 2),
    "audio2_s": round(audio2_s, 2),
    "peak_full_gb": round(peak_full_gb, 2),
}))
"""

for label, repo in TEST_MODELS:
    out = subprocess.check_output([sys.executable, "-c", WORKER, repo], text=True).strip().splitlines()[-1]
    res = json.loads(out)
    print(
        f"[{label}] load_s={res['load_s']:.2f} | stt_s={res['stt_s']:.2f} | "
        f"peak_thinker_gb={res['peak_thinker_gb']:.2f} | dlg_cold_s={res['dlg_cold_s']:.2f} "
        f"(audio={res['audio1_s']:.2f}s) | dlg_warm_s={res['dlg_warm_s']:.2f} "
        f"(audio={res['audio2_s']:.2f}s) | peak_full_gb={res['peak_full_gb']:.2f}"
    )
```

实测运行输出（Apple M5 Pro 48GB，输入为 `sample_rainbow.wav`）：

```text
[BF16] load_s=3.94 | stt_s=5.17 | peak_thinker_gb=17.29 | dlg_cold_s=7.74 (audio=8.80s) | dlg_warm_s=4.63 (audio=8.90s) | peak_full_gb=20.30
[8-bit] load_s=1.95 | stt_s=0.56 | peak_thinker_gb=9.90 | dlg_cold_s=3.42 (audio=8.80s) | dlg_warm_s=2.99 (audio=8.90s) | peak_full_gb=12.91
[4-bit] load_s=1.51 | stt_s=0.43 | peak_thinker_gb=5.95 | dlg_cold_s=2.85 (audio=8.00s) | dlg_warm_s=2.45 (audio=7.80s) | peak_full_gb=8.95
```

实测基准汇总表（Apple M5 Pro 48GB，`mlx 0.32.5`，`mlx-audio 0.6.11`）：

| 量化规格 | 磁盘体积 | 加载耗时 (s) | 仅 Thinker 问答耗时 (s) | Thinker 峰值内存 (GB) | 首次语音回复耗时（含加载 Talker）(s) | 热态语音回复耗时 (s) | 含 Talker 峰值内存 (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BF16 全精度 | 19 GB | 3.94 | 5.17 | 17.29 | 7.74（输出 8.80s 音频） | 4.63（输出 8.90s 音频） | 20.30 |
| 8-bit 量化 | 12 GB | 1.95 | 0.56 | 9.90 | 3.42（输出 8.80s 音频） | 2.99（输出 8.90s 音频） | 12.91 |
| 4-bit 量化 | 8.2 GB | 1.51 | 0.43 | 5.95 | 2.85（输出 8.00s 音频） | 2.45（输出 7.80s 音频） | 8.95 |

说明：三种规格在加载 Talker 后内存均固定增加 3.00 至 3.01 GB；在 16 GB 统一内存的 Mac 上运行 4-bit 完整语音对话峰值仅 8.95 GB。

+++

### 步骤 5: 高级使用技巧与扩展用法

在完成这 6 种常规任务部署后，可以结合 `Ming-3.0-audio-tiny` 的多轮 `messages` 上下文、`system_prompt` 约束以及底层 `BailingTalker2` 接口，实现按固定格式输出文本、多轮语音问答，以及在克隆音色的同时调整说话风格等常见需求。

#### 步骤 5.1: 根据语音提问输出结构化 JSON 与多轮文本追问（`speech_to_text`，省约 3.0 GB 内存）

如果只需要根据语音提问返回文字结果，选用 `task="speech_to_text"` 可完全跳过 Talker 加载（8-bit 峰值 9.90 GB，4-bit 仅 5.95 GB）。配合 `system_prompt` 可将口语提问直接转成下游可解析的纯 JSON；配合 `messages` 交替传入 `user` 音频与 `assistant` 文本历史，即可实现多轮对话中的代词指代理解。

```{code-cell}
# 1. 用 system_prompt 约束模型只输出结构化 JSON（不加载 Talker）
res_json = model.generate(
    AUDIO_PATH,
    task="speech_to_text",
    system_prompt=(
        '你是一位自然科学知识整理员。无论用户语音问什么，只输出合法 JSON，'
        '包含字段 "topic"、"answer"、"keywords"（字符串数组），不要输出任何额外文字或代码块标记。'
    ),
    max_new_tokens=160,
)
print("[structured json]", res_json.text)

# 2. 两轮连续语音追问（第 2 轮语音只问「那它通常由哪几种颜色组成？一般出现在背对太阳还是面对太阳的一侧？」）
followup_wav = OUT_DIR / "query_rainbow_followup.wav"
q_follow = model.generate(
    text="那它通常由哪几种颜色组成？一般出现在背对太阳还是面对太阳的一侧？",
    task="tts",
    voice="灵小柔",
    max_talker_steps=300,
    seed=42,
)
write(str(followup_wav), q_follow.audio, q_follow.sample_rate)

res_mt_text = model.generate(
    messages=[
        {"role": "user", "content": [{"type": "audio", "audio": AUDIO_PATH}]},
        {"role": "assistant", "content": "雨后的天空经常会出现彩虹是因为雨后空气中充满了水滴，这些水滴会反射和折射阳光，形成彩虹。"},
        {"role": "user", "content": [{"type": "audio", "audio": str(followup_wav)}]},
    ],
    task="speech_to_text",
    max_new_tokens=128,
)
print("[multi-turn speech_to_text]", res_mt_text.text)
```

实测运行结果：

```text
[structured json] {"topic":"彩虹的形成原理","answer":"彩虹是阳光照射在空气中的小水滴上发生折射、反射和色散后形成的彩色光带。阳光进入水滴时发生折射，不同颜色的光因折射率不同而分开，随后在水滴内壁反射并再次折射出来，从而形成从红到紫的连续光谱。","keywords":["阳光","水滴","折射","反射","色散","彩虹","光的色散"]}
[multi-turn speech_to_text] 彩虹通常由七种颜色组成，分别是红、橙、黄、绿、蓝、靛、紫。它通常出现在背对太阳的一侧，因为阳光在经过水滴时会发生折射和反射，形成彩虹。
```

#### 步骤 5.2: 多轮连续语音一问一答（`spoken_dialogue` + `messages`）

在需要连续多轮语音追问时，只需将上一轮的 `user` 音频与模型生成的 `assistant` 文本依次写入 `messages`，把新录制的追问音频追加在末尾，并将 `task` 设为 `spoken_dialogue`，即可完成带上下文记忆的多轮语音续答（`assistant` 历史只需存文本，无需重编码历史回复音频）。

```{code-cell}
res_mt_dlg = model.generate(
    messages=[
        {"role": "user", "content": [{"type": "audio", "audio": AUDIO_PATH}]},
        {"role": "assistant", "content": "因为雨后空气中充满小水滴，阳光照射时会发生折射和反射，把白光分解成七种颜色，就形成了彩虹。"},
        {"role": "user", "content": [{"type": "audio", "audio": str(followup_wav)}]},
    ],
    task="spoken_dialogue",
    voice="灵小柔",
    max_new_tokens=128,
    max_talker_steps=320,
    seed=42,
)
write(str(OUT_DIR / "multiturn_reply_t2.wav"), res_mt_dlg.audio, res_mt_dlg.sample_rate)
print(f"[multi-turn spoken_dialogue] ({res_mt_dlg.processing_time:.2f}s) {res_mt_dlg.text}")
```

实测运行结果：

```text
[multi-turn spoken_dialogue] (2.45s) 彩虹通常由红、橙、黄、绿、蓝、靛、紫七种颜色组成。它一般出现在背对太阳的一侧。
```

#### 步骤 5.3: 直接调用内置 Talker 以使用更多控制参数（参考音色克隆叠加风格描述、角色 IP、副语言与流匹配调参）

审计 `mlx_audio/sts/models/ming_v3_audio/talker.py` 与基类 `bailingmm.py` 源码可以发现：内置 `BailingTalker2` 实际在提示词序列里将 CAMPPlus 声纹输入位置（`spk_prompt`）与风格指令输入位置（`instruction_prompt`）分开放置，且完整支持角色 IP（实测 `悟空`、`灵惜梦_高兴` 均原生生效）与副语言标签（`[Sigh]`、`[Laughter]` 会发出真实叹息与轻笑）。只是上层 `Talker.generate()` 用 `if/else` 将 `ref_audio` 与 `instruct` 写成了互斥，且 `Model.generate()` 未透传 `cfg_scale`、`ddpm_steps`、`temperature` 与 `sigma`。

如果需要用同一套模型同时完成语音理解和音色克隆，并按情绪、方言或轻声耳语动态切换语气，可以先由 Thinker 生成文本，再直接调用基类 `BailingModel.generate(model._get_talker(), ...)`：

- 在克隆参考音色的同时，再调整情绪、语速、方言或说话风格时，有一个必须注意的限制：只传 CAMPPlus 提取的 `spk_emb`，不要同时传 `ref_text`。实测对比表明，若同时传入低沉缓慢旁白的 `ref_audio + ref_text` 与「高兴+快速」指令，AudioVAE 的参考音频续写特征（`prompt_latent`）会盖过风格指令，甚至导致句首漏词；只传 `spk_emb` 再叠加 `instruct`，说话人声纹与说话风格就能分开控制，同一女声声纹既能欢快讲述彩虹、也能切为轻声耳语或粤语口音。
- 调低引导强度，减轻声音发尖、发刺的问题：内置 `TalkerFlowLoss` 的引导公式为 `cond + cfg * (cond - uncond)`，默认 `cfg_scale=2.0` 实际等效引导强度为 3.0。将其降至 `cfg_scale=0.8`（等效 1.8）、`ddpm_steps=20`、`temperature=0.25` 后，高频齿音与不自然的金属感明显减弱。

```{code-cell}
import mlx.core as mx
from mlx_audio.tts.models.bailingmm.bailingmm import Model as BailingModel, ming3_instruction
from mlx_audio.tts.models.lingv3_tts.speaker import SpeakerEncoder

tk = model._get_talker()
spk_enc = SpeakerEncoder(tk._speaker_path)
intro_emb = spk_enc(AUDIO_PATH, tk.sample_rate)

# 1. 同一参考声纹 spk_emb（不传 ref_text），分别配合三种风格或方言指令，并调低 cfg_scale
life_reply = "雨一停太阳出来，空气里的小水滴把阳光折射成七种颜色，抬头就能看见弯弯的彩虹挂在天边！"
combos = [
    ("adv_clone_happy.wav", life_reply, ming3_instruction(emotion="高兴", speed="快速")),
    ("adv_clone_whisper.wav", life_reply, "用极轻柔、缓慢、带轻微气声的温和语气说话"),
    ("adv_clone_yue.wav", "落完雨之后太阳一出来，空气入面嘅小水珠就会折射出七彩嘅彩虹啦。", ming3_instruction(dialect="cantonese")),
]
for fname, txt, inst in combos:
    mx.random.seed(42)
    gen = next(BailingModel.generate(
        tk,
        text=txt,
        voice=None,
        instruct=inst,
        spk_emb=intro_emb,
        cfg_scale=0.8,      # Talker 公式等效 CFG = 1 + 0.8 = 1.8
        ddpm_steps=20,
        temperature=0.25,
        sigma=0.25,
        max_tokens=360,
    ))
    write(str(OUT_DIR / fname), gen.audio, gen.sample_rate)
    print(f"saved {fname} | dur={gen.audio_duration}")

# 2. 内置 Talker 直接使用副语言标签（[Sigh] / [Laughter]）与角色 IP（如 悟空、灵惜梦_高兴）
res_para = model.generate(
    text="[Sigh]爬了两个小时山终于到了山顶，[Laughter]没想到刚抬头就撞见一整片云海和双层彩虹！",
    task="tts",
    voice="灵小柔",
    max_talker_steps=380,
    seed=42,
)
write(str(OUT_DIR / "adv_talker_paralinguistic.wav"), res_para.audio, res_para.sample_rate)
```

高级场景实机试听样本（均由 `Ming-3.0-audio-tiny-8bit` 合成）：

| 高级场景与调用组合 | 试听与音频文件 |
| :--- | :--- |
| 第 2 轮追问原声（「那它通常由哪几种颜色组成？…」） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/input-question-rainbow-t2.mp3"></audio><br>[input-question-rainbow-t2.mp3](../../../resources/assets/ming-3.0-audio/input-question-rainbow-t2.mp3) |
| 多轮语音一问一答（第 2 轮代词指代语音续答） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/multiturn-reply-t2.mp3"></audio><br>[multiturn-reply-t2.mp3](../../../resources/assets/ming-3.0-audio/multiturn-reply-t2.mp3) |
| 参考声纹 `spk_emb` + 结构化情绪与语速（高兴 + 快速） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/adv-clone-plus-happy.mp3"></audio><br>[adv-clone-plus-happy.mp3](../../../resources/assets/ming-3.0-audio/adv-clone-plus-happy.mp3) |
| 同声纹 `spk_emb` + 自由自然语言描述（轻柔缓慢气声） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/adv-clone-plus-whisper.mp3"></audio><br>[adv-clone-plus-whisper.mp3](../../../resources/assets/ming-3.0-audio/adv-clone-plus-whisper.mp3) |
| 普通话参考声纹 `spk_emb` + 粤语方言迁移（`dialect="cantonese"`） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/adv-clone-plus-cantonese.mp3"></audio><br>[adv-clone-plus-cantonese.mp3](../../../resources/assets/ming-3.0-audio/adv-clone-plus-cantonese.mp3) |
| 内置 Talker 原生副语言标签（`[Sigh]` + `[Laughter]`） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/adv-talker-paralinguistic.mp3"></audio><br>[adv-talker-paralinguistic.mp3](../../../resources/assets/ming-3.0-audio/adv-talker-paralinguistic.mp3) |

+++

### 步骤 6: 常见问题与运行调优

- 开启 `thinking=True` 时 `result.text` 为空且没有输出语音：思考过程耗尽了 `max_new_tokens` 预算，未及生成 `</think>` 闭合标签。将 `max_new_tokens` 调大至 `1024`，并保持默认 `temperature=0.0`，即可同时得到完整推理链、文本答案与语音回复。
- 长音频理解或细粒度描述出现整段复读：`ming_v3_audio` 默认 `no_repeat_ngram_size=0`。在 `asr` 和长音频理解任务中显式传入 `no_repeat_ngram_size=10` 可阻断精确重复循环；若仍希望控制输出长度，可在提示词中限定分点数量或开启 `thinking=True`。
- 传入 `--instruct`、`hotwords` 或 `cfg_scale` 没有生效：`model.generate()` 只读取接口中明确声明的参数，其余关键字参数会被直接忽略。如需通过词汇表提高专有名词识别准确度，请通过 `task="asr"` 的 `text` 参数拼接 `Hotwords: ...` 实现；需要精细控制语速、方言、副语言标签或流匹配 `cfg_scale` 时，可参考步骤 5.3 调用底层 `BailingModel.generate`，或直接使用独立的 `Ming-3.0-tts` 权重。
- 语音回复尾音被截断：通过 `max_talker_steps` 控制 Talker 声学生成步数上限，回复文本超过两三句话时同步调大该参数（默认上限为 `1000`）。
- 离线调用与服务化说明：`mlx_audio.server` 当前主要覆盖 `/v1/audio/speech`、`/v1/audio/transcriptions` 与 `/v1/realtime` 实时会话，`Ming-3.0-audio-tiny` 的 6 种离线多任务建议直接使用 Python SDK 或 `python -m mlx_audio.sts.generate`（支持通过 `--messages` 传入 JSON 文件）。
