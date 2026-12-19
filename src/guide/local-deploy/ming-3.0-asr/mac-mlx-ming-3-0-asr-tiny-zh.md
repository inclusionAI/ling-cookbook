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

# Ming-3.0-asr-tiny on Apple Silicon Mac (MLX-Audio) 部署指南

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
> 在 GitHub 网页端浏览 `.ipynb` 时，`<audio>` 内嵌播放器会被自动过滤；如需在网页端直接播放全部试听样本，可通过 [nbviewer 在线阅览本指南](https://nbviewer.org/github/inclusionAI/ling-cookbook/blob/main/guide/local-deploy/ming-3.0-asr/mac-mlx-ming-3-0-asr-tiny-zh.ipynb) 或在本地 JupyterLab 中打开。

> [!TIP]
> 如果你已经完成部署，想查看词汇表纠正专有名词、长录音切段转写、方言参数设置与常见注意点，请参阅 [Ming-3.0-asr-tiny (~8.6B–9B) 使用与提示词指南](../../model-usage/ming-3.0-asr-tiny/ming-3-0-asr-tiny-zh.ipynb)。

Ming-3.0-asr-tiny 是基于 Whisper 音频编码器与 7.9B 总参 / 1.3B 激活 MoE 语言主干（整模型总参数量约 8.6B–9B）的开源语音识别模型，支持中英文自动语种识别、方言转写以及基于词汇表的 Context ASR。

本指南演示在 Apple Silicon Mac 上通过 `mlx-audio` 运行 BF16、8-bit 与 4-bit 量化版 `Ming-3.0-asr-tiny`。推理过程不依赖 PyTorch、FLA 或远程模型代码。

---

### 设备内存门槛与量化选型矩阵

全精度版本置顶列出；量化版仅对语言主干做低比特压缩，音频编码器与 MoE 路由器保持浮点精度。

| 部署规格 | MLX 权重仓库 | 推荐统一内存 | 适用 Mac 设备 |
| :--- | :--- | :--- | :--- |
| BF16 全精度 | `mlx-community/Ming-3.0-asr-tiny-bf16` | ≥ 24 GB | MacBook Pro 24GB / 36GB / 48GB+ |
| 8-bit 量化 | `mlx-community/Ming-3.0-asr-tiny-8bit` | ≥ 16 GB | MacBook Pro 16GB / 24GB / 48GB |
| 4-bit 量化 | `mlx-community/Ming-3.0-asr-tiny-4bit` | ≥ 12 GB | MacBook Air / Pro 16GB+ |

> [!TIP]
> 环境要求：
> - macOS + Apple Silicon 芯片，Python 3.11 或 3.12，`mlx-audio >= 0.6.1`；
> - 如处于国内网络环境，可在终端设置 `export HF_ENDPOINT=https://hf-mirror.com`，或通过 `modelscope download --model mlx-community/Ming-3.0-asr-tiny-bf16 --local_dir ./models/Ming-3.0-asr-tiny-bf16`（`bf16` 与 `4bit` 已同步至 ModelScope）预先下载权重并传入本地路径；
> - `mlx_audio.server` 依赖可选扩展 `"mlx-audio[server]"`，默认监听端口 `8000`；
> - `mlx-audio` 当前不支持该模型的流式识别、词级时间戳与 MTP 投机解码。

+++

### 步骤 1: 准备 Python 虚拟环境与安装 mlx-audio

创建独立的 Python 3.12 虚拟环境，并安装 `"mlx-audio[server]"` 与测试客户端依赖：

```{code-cell}
!brew install uv 2>/dev/null || pip3 install -U uv
!uv venv --python 3.12 .venv
!source .venv/bin/activate && uv pip install -U "mlx-audio[server]" soundfile requests
```

检查安装版本（`mlx` 模块不暴露 `__version__` 属性，需通过 `importlib.metadata` 读取）：

```{code-cell}
!source .venv/bin/activate && python -c "import importlib.metadata as m; print('mlx:', m.version('mlx'), 'mlx-audio:', m.version('mlx-audio'))"
```

典型运行输出：

```text
mlx: 0.32.5 mlx-audio: 0.6.11
```

+++

### 步骤 2: 准备测试音频与 CLI 快速转写

先下载 `inclusionAI/Ming-3.0-asr` 仓库中的公开中英文与 Context ASR 示例 WAV 文件（或替换为本地任意 WAV/MP3 文件，`mlx-audio` 会自动重采样至 16 kHz）：

```{code-cell}
!mkdir -p outputs/ming_asr_samples
!curl -fsSL https://raw.githubusercontent.com/inclusionAI/Ming-3.0-asr/main/examples/cases/audio/chinese_common_voice.wav -o outputs/ming_asr_samples/zh_sample.wav
!curl -fsSL https://raw.githubusercontent.com/inclusionAI/Ming-3.0-asr/main/examples/cases/audio/english_common_voice.wav -o outputs/ming_asr_samples/en_sample.wav
!curl -fsSL https://raw.githubusercontent.com/inclusionAI/Ming-3.0-asr/main/examples/cases/audio/context_same_sentence_pcm16.wav -o outputs/ming_asr_samples/context_sample.wav
!ls -lh outputs/ming_asr_samples
```

首次执行转写命令会自动下载权重（实测磁盘占用：BF16 约 16 GB，4-bit 约 5.4 GB；8-bit 约 9–10 GB）。下载耗时较长，需要耐心等待。

#### 选项 A：BF16 全精度版（推荐 24GB / 48GB Mac）

```{code-cell}
!source .venv/bin/activate && python -m mlx_audio.stt.generate \
  --model mlx-community/Ming-3.0-asr-tiny-bf16 \
  --audio outputs/ming_asr_samples/zh_sample.wav \
  --output-path outputs/ming_asr_samples/out_bf16
!cat outputs/ming_asr_samples/out_bf16.txt
```

#### 选项 B：8-bit 量化版（推荐 16GB / 48GB Mac）

```{code-cell}
!source .venv/bin/activate && python -m mlx_audio.stt.generate \
  --model mlx-community/Ming-3.0-asr-tiny-8bit \
  --audio outputs/ming_asr_samples/zh_sample.wav \
  --output-path outputs/ming_asr_samples/out_8bit
!cat outputs/ming_asr_samples/out_8bit.txt
```

#### 选项 C：4-bit 量化版（16GB 内存受限设备）

```{code-cell}
!source .venv/bin/activate && python -m mlx_audio.stt.generate \
  --model mlx-community/Ming-3.0-asr-tiny-4bit \
  --audio outputs/ming_asr_samples/en_sample.wav \
  --output-path outputs/ming_asr_samples/out_4bit
!cat outputs/ming_asr_samples/out_4bit.txt
```

典型运行输出（选项 A 中文示例 / 选项 C 英文示例）：

```text
漓江和湘江有秦代开凿的灵渠沟通
same way you did
```

+++

### 步骤 3: 验证主要功能（中英识别、Context ASR 词汇表修正与 HTTP 服务）

#### 步骤 3.1: Python SDK 中英文自动语种识别与转写

```{code-cell}
from mlx_audio.stt import load

MODEL_ID = "mlx-community/Ming-3.0-asr-tiny-bf16"
model = load(MODEL_ID, strict=True)

for path in ["outputs/ming_asr_samples/zh_sample.wav", "outputs/ming_asr_samples/en_sample.wav"]:
    res = model.generate(path)
    print(f"audio={path} | language={res.language} | text={res.text}")
```

典型测试结果（除中英文外，实测自动语种识别还可识别 `粤语` 与 `西南官话`）：

```text
audio=outputs/ming_asr_samples/zh_sample.wav | language=Chinese | text=漓江和湘江有秦代开凿的灵渠沟通
audio=outputs/ming_asr_samples/en_sample.wav | language=English | text=same way you did
```

示例音频试听预览（可直接对照上方识别文本核对转写准确度）：

| 示例音频 | 试听与音频文件 |
| :--- | :--- |
| 中文普通话示例（`zh_sample.wav`） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-asr/sample-zh.mp3"></audio><br>[sample-zh.mp3](../../../resources/assets/ming-3.0-asr/sample-zh.mp3) |
| 英文示例（`en_sample.wav`） | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-asr/sample-en.mp3"></audio><br>[sample-en.mp3](../../../resources/assets/ming-3.0-asr/sample-en.mp3) |

#### 步骤 3.2: Context ASR 传入词汇表前后对照验证

对同一段含易混淆专有名词（`同囚` 易误识为 `铜球`）的音频，分别在不传词汇表与传入 `hotwords` 列表两种条件下执行转写，观察专有名词识别的变化：

```{code-cell}
ctx_audio = "outputs/ming_asr_samples/context_sample.wav"

res_plain = model.generate(ctx_audio, language="zh")
res_hotwords = model.generate(
    ctx_audio,
    language="zh",
    hotwords=["同囚", "黄国权", "游学修", "关楚耀", "赵永洪", "赵咏瑶"],
)

print(f"without_hotwords: {res_plain.text}")
print(f"with_hotwords:    {res_hotwords.text}")
```

典型测试结果（传入词汇表后，`铜球` 准确识别为 `同囚`）：

```text
without_hotwords: 你们看了黄国权那部铜球没我昨晚看完到现在还缓不过来
with_hotwords:    你们看了黄国权那部同囚没我昨晚看完到现在还缓不过来
```

词汇表对照原声试听预览（`context_sample.wav`）：

<audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-asr/sample-context.mp3"></audio> · [sample-context.mp3](../../../resources/assets/ming-3.0-asr/sample-context.mp3)

#### 步骤 3.3: 启动本地 OpenAI 兼容 HTTP 转录服务

在独立终端窗口启动 `mlx_audio.server`：

```bash
source .venv/bin/activate
python -m mlx_audio.server --host 127.0.0.1 --port 8000
```

使用 OpenAI 兼容端点 `POST /v1/audio/transcriptions` 提交音频文件（设置 `response_format=verbose_json` 返回完整语种与文本字段）：

```{code-cell}
import requests

with open("outputs/ming_asr_samples/zh_sample.wav", "rb") as f:
    resp = requests.post(
        "http://127.0.0.1:8000/v1/audio/transcriptions",
        files={"file": ("zh_sample.wav", f, "audio/wav")},
        data={
            "model": "mlx-community/Ming-3.0-asr-tiny-bf16",
            "language": "zh",
            "response_format": "verbose_json",
        },
        timeout=120,
    )
resp.raise_for_status()
print(resp.status_code, resp.json())
```

典型测试结果（冷启动加载模型首请求约 6.7 s，热态后续请求约 0.23 s）：

```text
200 {'text': '漓江和湘江有秦代开凿的灵渠沟通', 'segments': None, 'language': 'zh', 'prompt_tokens': 178, 'generation_tokens': 14, 'total_tokens': 192, 'prompt_tps': 85.67, 'generation_tps': 33.80, 'total_time': 2.49, 'unaligned_words': None, 'alignment_error': None}
```

+++

### 步骤 4: 性能测速与量化对比（RTF 与峰值内存）

在独立子进程中对相同音频样本（`context_sample.wav`，6.57 s，含词汇表）分别测量加载耗时、热态转写耗时（预热 1 次后连续测量 3 次取均值）、实时率（`RTF = transcribe_time_s / audio_duration_s`）、MLX 峰值内存（GiB）以及转写文本一致性：

```{code-cell}
import subprocess
import sys

TEST_MODELS = [
    "mlx-community/Ming-3.0-asr-tiny-bf16",
    "mlx-community/Ming-3.0-asr-tiny-4bit",
]

BENCH_SNIPPET = r'''
import sys, time
import mlx.core as mx
import soundfile as sf
from mlx_audio.stt import load

repo = sys.argv[1]
audio_path = "outputs/ming_asr_samples/context_sample.wav"
zh_path = "outputs/ming_asr_samples/zh_sample.wav"
hotwords = ["同囚", "黄国权", "游学修", "关楚耀"]

wav, sr = sf.read(audio_path)
audio_s = len(wav) / sr

mx.reset_peak_memory()
t0 = time.perf_counter()
m = load(repo, strict=True)
load_s = time.perf_counter() - t0

# 预热 1 次
_ = m.generate(zh_path, language="zh")
mx.synchronize()

runs = []
text = ""
for _ in range(3):
    t1 = time.perf_counter()
    res = m.generate(audio_path, language="zh", hotwords=hotwords)
    mx.synchronize()
    dt = time.perf_counter() - t1
    runs.append((dt, dt / audio_s))
    text = res.text

peak_gib = mx.get_peak_memory() / (1024 ** 3)
avg_t = sum(r[0] for r in runs) / len(runs)
avg_rtf = sum(r[1] for r in runs) / len(runs)
print(
    f"model={repo} | load_s={load_s:.2f} | transcribe_s={avg_t:.2f} | "
    f"audio_s={audio_s:.2f} | rtf={avg_rtf:.3f} | peak_mem_gib={peak_gib:.2f} | text={text}"
)
'''

for repo in TEST_MODELS:
    subprocess.run([sys.executable, "-c", BENCH_SNIPPET, repo], check=True)
```

典型运行输出（Apple M5 Pro / 48 GB 统一内存，`Python 3.12.14`，`mlx 0.32.5`，`mlx-audio 0.6.11`）：

```text
model=mlx-community/Ming-3.0-asr-tiny-bf16 | load_s=3.08 | transcribe_s=0.46 | audio_s=6.57 | rtf=0.069 | peak_mem_gib=16.21 | text=你们看了黄国权那部同囚没我昨晚看完到现在还缓不过来
model=mlx-community/Ming-3.0-asr-tiny-4bit | load_s=1.19 | transcribe_s=0.26 | audio_s=6.57 | rtf=0.039 | peak_mem_gib=5.73 | text=你们看了黄国权那部同囚没我昨晚看完到现在还缓不过来
```

实测基准汇总表（Apple M5 Pro 48 GB，预热后 3 次均值；`8-bit` 仓库因本轮实测网络镜像暂未同步，未列入本机实测数据）：

| 量化规格 | 磁盘占用 | 加载耗时 (s) | 转写耗时 (s) | 音频时长 (s) | RTF | 峰值内存 (GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BF16 全精度 | 16 GB | 3.08 | 0.46 | 6.57 | 0.069 | 16.21 |
| 4-bit 量化 | 5.4 GB | 1.19 | 0.26 | 6.57 | 0.039 | 5.73 |

+++

### 步骤 5: 高级使用技巧与场景实践

#### 步骤 5.1: 本地会议与播客目录批量转写（自动重采样 + JSONL 归档）

`Ming-3.0-asr-tiny` 直接接收 WAV、MP3、M4A 等常见音频文件路径，并自动按 30 秒一段切分编码。在整理多段访谈录音、播客素材或录屏音轨时，可一次加载模型后循环处理整个目录，并传入自定义词汇表，输出包含语种、时长与实时率的结构化 JSONL，便于后续检索或总结：

```{code-cell}
import json
import subprocess
import time
from pathlib import Path
import soundfile as sf
from mlx_audio.stt import load

def get_audio_duration(path: Path) -> float:
    try:
        return sf.info(path).duration
    except sf.LibsndfileError:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            text=True,
        ).strip()
        return float(out)

model = load("mlx-community/Ming-3.0-asr-tiny-4bit", strict=True)

# 可选：从项目词汇表文件按行读取专有名词（人名、地名、专业术语）
hotwords = ["同囚", "黄国权", "灵渠", "漓江"]

src_dir = Path("outputs/ming_asr_samples")
out_jsonl = src_dir / "batch_transcripts.jsonl"

records = []
audio_files = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in {".wav", ".mp3", ".m4a"})
for audio_file in audio_files:
    duration_s = get_audio_duration(audio_file)
    t0 = time.perf_counter()
    res = model.generate(
        str(audio_file),
        hotwords=hotwords,
        max_tokens=1024,
        no_repeat_ngram_size=10,
    )
    dt = time.perf_counter() - t0
    rec = {
        "file": audio_file.name,
        "duration_s": round(duration_s, 2),
        "transcribe_s": round(dt, 2),
        "rtf": round(dt / max(duration_s, 1e-6), 3),
        "language": getattr(res, "language", None),
        "text": res.text,
    }
    records.append(rec)
    print(f"{rec['file']} ({rec['duration_s']}s -> {rec['transcribe_s']}s, RTF={rec['rtf']}): {rec['text']}")

out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
```

#### 步骤 5.2: 低音量轻声耳语与嘈杂环境录音的预处理

实测 `Ming-3.0-asr-tiny` 对低音量轻声耳语已有较高识别率；若面对空调底噪大、手机远场录音或音量过低的会议录音，可在送入模型前用一行 `ffmpeg` 滤除 80 Hz 以下低频轰鸣并做响度归一化（16 kHz 单声道 WAV）：

```bash
ffmpeg -y -i raw_meeting.m4a -ac 1 -ar 16000 -af "highpass=f=80,loudnorm" clean_meeting_16k.wav
```

#### 步骤 5.3: 工程选型对比：`Ming-3.0-asr-tiny` 与 `Ming-3.0-audio-tiny`

两者采用同源 Whisper 音频编码器与 MoE 架构，其中 `Ming-3.0-asr-tiny` 语言主干为 7.9B（1.3B 激活），`Ming-3.0-audio-tiny` 为 9.3B（2.7B 激活），面向的部署场景不同：

| 对比维度 | `Ming-3.0-asr-tiny`（专用转写） | `Ming-3.0-audio-tiny`（多任务音频对话） |
| :--- | :--- | :--- |
| 4-bit 磁盘 / 峰值内存 | 5.4 GB / 5.73 GiB | 8.2 GB / 仅 Thinker 5.95 GB，含 Talker 8.95 GB |
| 词汇表接口 | 原生 `hotwords=[...]` 参数 | 无 `hotwords` 参数，需通过 `text` 拼接 `Hotwords: ...` |
| HTTP 服务支持 | 直接支持 OpenAI 兼容 `POST /v1/audio/transcriptions` | 离线多任务以 Python SDK 与 CLI 为主 |
| 典型适用场景 | 批量整理录音文字、生成字幕，或转写中英文和方言音频 | 除转写外，还需音频摘要、音乐与副语言理解、多轮语音问答与 44.1 kHz 语音回复 |

+++

### 步骤 6: 常见问题与运行调优

- 长录音转写被截断：`max_tokens` 默认为 256。长音频（包括 WAV / MP3 / M4A 等格式）会自动按 30 秒分段编码，若转写文本较长，需在 `model.generate(..., max_tokens=1024)` 中调大输出上限（实测 `4-bit` 转写 47 秒英文音频仅耗时 1.87 s，RTF 0.040）。
- HTTP 接口传入词汇表的差异：`mlx_audio.server` 的 `/v1/audio/transcriptions` 表单字段为 OpenAI 风格（含 `prompt` 与 `context`），暂未直接透传数组型 `hotwords` 参数；需要传入结构化词汇表时建议优先使用 Python SDK `model.generate(..., hotwords=[...])`。
- 传入内存数组而非文件路径：使用 NumPy / MLX 数组输入时默认按 16 kHz 处理，若原数组采样率不是 16 kHz，需显式传入 `sample_rate=`；直接传文件路径会自动重采样。
- 16GB Mac 选型：实测 BF16 峰值内存 16.21 GiB，在 16GB 机型上会触发大量 Swap；`4-bit` 峰值仅 5.73 GiB，在中英、粤语、川渝方言及传入词汇表的实测中与 BF16 转写结果一致，适合 16GB 设备日常部署。
- 启动 HTTP 服务提示缺少 `uvicorn` 或 `fastapi`：需执行 `uv pip install -U "mlx-audio[server]"` 补装 Web 服务可选依赖。
