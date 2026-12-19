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

# Ming-3.0-asr-tiny on Apple Silicon Mac (MLX-Audio) Deployment Guide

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
> GitHub's web viewer strips inline `<audio>` players inside `.ipynb` files. To play all embedded audio samples directly in the browser, open this guide in [nbviewer](https://nbviewer.org/github/inclusionAI/ling-cookbook/blob/main/guide/local-deploy/ming-3.0-asr/mac-mlx-ming-3-0-asr-tiny.ipynb) or run it locally in JupyterLab.

> [!TIP]
> If you have already completed deployment and want guidance on vocabulary lists for proper nouns, long-audio chunked transcription, dialect parameters, and input pitfalls, see the [Ming-3.0-asr-tiny (~8.6B–9B) Usage & Prompting Guide](../../model-usage/ming-3.0-asr-tiny/ming-3-0-asr-tiny.ipynb).

Ming-3.0-asr-tiny is an open-source speech recognition model combining a Whisper audio encoder with a 7.9B-total / 1.3B-active MoE language backbone (roughly 8.6B–9B total parameters). It supports automatic English/Chinese language identification, Chinese dialect transcription, and vocabulary-guided Context ASR.

This guide shows how to run BF16, 8-bit, and 4-bit quantized `Ming-3.0-asr-tiny` locally on Apple Silicon Macs using `mlx-audio`, with no dependency on PyTorch, FLA, or remote model code.

---

### Memory Requirements & Quantization Matrix

Full precision is listed first. Quantized checkpoints compress only the language backbone; the Whisper audio encoder and MoE routers remain in floating point.

| Deployment Profile | MLX Weight Repository | Recommended Unified Memory | Target Mac Hardware |
| :--- | :--- | :--- | :--- |
| BF16 Full Precision | `mlx-community/Ming-3.0-asr-tiny-bf16` | ≥ 24 GB | MacBook Pro 24GB / 36GB / 48GB+ |
| 8-bit Quantized | `mlx-community/Ming-3.0-asr-tiny-8bit` | ≥ 16 GB | MacBook Pro 16GB / 24GB / 48GB |
| 4-bit Quantized | `mlx-community/Ming-3.0-asr-tiny-4bit` | ≥ 12 GB | MacBook Air / Pro 16GB+ |

> [!TIP]
> Environment requirements:
> - macOS on Apple Silicon, Python 3.11 or 3.12, `mlx-audio >= 0.6.1`;
> - If downloading from Hugging Face is slow, set `export HF_ENDPOINT=https://hf-mirror.com` or download the weights in advance with `modelscope download --model mlx-community/Ming-3.0-asr-tiny-bf16 --local_dir ./models/Ming-3.0-asr-tiny-bf16` (`bf16` and `4bit` are mirrored on ModelScope) and pass the local directory path;
> - `mlx_audio.server` requires the optional `"mlx-audio[server]"` extra and listens on port `8000` by default;
> - `mlx-audio` does not currently support streaming recognition, word-level timestamps, or MTP speculative decoding for this model.

+++

### Step 1: Create a Python Virtual Environment and Install mlx-audio

Create an isolated Python 3.12 virtual environment and install `"mlx-audio[server]"` together with the audio I/O and HTTP client dependencies:

```{code-cell}
!brew install uv 2>/dev/null || pip3 install -U uv
!uv venv --python 3.12 .venv
!source .venv/bin/activate && uv pip install -U "mlx-audio[server]" soundfile requests
```

Verify the installed package versions (`mlx` does not expose `__version__`, so read it via `importlib.metadata`):

```{code-cell}
!source .venv/bin/activate && python -c "import importlib.metadata as m; print('mlx:', m.version('mlx'), 'mlx-audio:', m.version('mlx-audio'))"
```

Typical output:

```text
mlx: 0.32.5 mlx-audio: 0.6.11
```

+++

### Step 2: Prepare Sample Audio and Run Quick CLI Transcription

Download the public English and Mandarin sample WAV files from `inclusionAI/Ming-3.0-asr`, plus a 5.85-second `CC0 1.0` English proper-noun clip (`sample-en-context.mp3`, trimmed from Wikimedia Commons [File:Nicky Case Words.wav](https://commons.wikimedia.org/wiki/File:Nicky_Case_Words.wav)) for Context ASR testing. You can substitute any local WAV or MP3 recording; `mlx-audio` resamples automatically to 16 kHz:

```{code-cell}
!mkdir -p outputs/ming_asr_samples
!curl -fsSL https://raw.githubusercontent.com/inclusionAI/Ming-3.0-asr/main/examples/cases/audio/english_common_voice.wav -o outputs/ming_asr_samples/en_sample.wav
!curl -fsSL https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-asr/sample-en-context.mp3 -o outputs/ming_asr_samples/en_context_sample.mp3
!curl -fsSL https://raw.githubusercontent.com/inclusionAI/Ming-3.0-asr/main/examples/cases/audio/chinese_common_voice.wav -o outputs/ming_asr_samples/zh_sample.wav
!ls -lh outputs/ming_asr_samples
```

The first transcription command downloads weights automatically (measured disk size: BF16 ~16 GB, 4-bit ~5.4 GB, 8-bit ~9–10 GB).

#### Option A: BF16 Full Precision (24GB / 48GB Mac)

```{code-cell}
!source .venv/bin/activate && python -m mlx_audio.stt.generate \
  --model mlx-community/Ming-3.0-asr-tiny-bf16 \
  --audio outputs/ming_asr_samples/en_sample.wav \
  --output-path outputs/ming_asr_samples/out_bf16
!cat outputs/ming_asr_samples/out_bf16.txt
```

#### Option B: 8-bit Quantized (16GB / 48GB Mac)

```{code-cell}
!source .venv/bin/activate && python -m mlx_audio.stt.generate \
  --model mlx-community/Ming-3.0-asr-tiny-8bit \
  --audio outputs/ming_asr_samples/en_sample.wav \
  --output-path outputs/ming_asr_samples/out_8bit
!cat outputs/ming_asr_samples/out_8bit.txt
```

#### Option C: 4-bit Quantized (16GB Memory-Constrained Devices, Multilingual Example)

```{code-cell}
!source .venv/bin/activate && python -m mlx_audio.stt.generate \
  --model mlx-community/Ming-3.0-asr-tiny-4bit \
  --audio outputs/ming_asr_samples/zh_sample.wav \
  --output-path outputs/ming_asr_samples/out_4bit
!cat outputs/ming_asr_samples/out_4bit.txt
```

Typical output (Option A English sample / Option C Mandarin Chinese sample):

```text
same way you did
漓江和湘江有秦代开凿的灵渠沟通
```

+++

### Step 3: Verify Core Features (Language Detection, Vocabulary-Guided Context ASR, and HTTP Server)

#### Step 3.1: Python SDK Automatic Language Identification and Transcription

```{code-cell}
from mlx_audio.stt import load

MODEL_ID = "mlx-community/Ming-3.0-asr-tiny-bf16"
model = load(MODEL_ID, strict=True)

for path in ["outputs/ming_asr_samples/en_sample.wav", "outputs/ming_asr_samples/zh_sample.wav"]:
    res = model.generate(path)
    print(f"audio={path} | language={res.language} | text={res.text}")
```

Typical output (automatic language identification detects English, Mandarin Chinese, Cantonese, and Southwestern Mandarin without passing `language=`):

```text
audio=outputs/ming_asr_samples/en_sample.wav | language=English | text=same way you did
audio=outputs/ming_asr_samples/zh_sample.wav | language=Chinese | text=漓江和湘江有秦代开凿的灵渠沟通
```

Audio previews (compare directly against the transcripts above):

| Sample Audio | Preview & File |
| :--- | :--- |
| English sample (`en_sample.wav`: *"same way you did"*) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-asr/sample-en.mp3"></audio><br>[sample-en.mp3](../../../resources/assets/ming-3.0-asr/sample-en.mp3) |
| Multilingual sample — Mandarin Chinese (`zh_sample.wav`: *"The Li and Xiang rivers are connected by the Qin-dynasty Lingqu Canal"*) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-asr/sample-zh.mp3"></audio><br>[sample-zh.mp3](../../../resources/assets/ming-3.0-asr/sample-zh.mp3) |

#### Step 3.2: Context ASR Before/After Passing a Custom Vocabulary

Using a real English self-introduction clip (`en_context_sample.mp3`, where the speaker's name `"Nicky Case"` is spelled as `"nikki case"` by default), run transcription both without and with the `hotwords` custom vocabulary list to compare proper-noun spelling:

```{code-cell}
ctx_audio = "outputs/ming_asr_samples/en_context_sample.mp3"

res_plain = model.generate(ctx_audio, language="en")
res_vocab = model.generate(
    ctx_audio,
    language="en",
    hotwords=["Nicky Case", "Singapore", "Canadian"],
)

print(f"without_vocabulary: {res_plain.text}")
print(f"with_vocabulary:    {res_vocab.text}")
```

Measured output (passing the custom vocabulary corrects `"nikki case"` to `"nicky case"` on both BF16 and 4-bit):

```text
without_vocabulary: hello my name is nikki case i was born in nineteen ninety four in singapore and i'm now a canadian citizen
with_vocabulary:    hello my name is nicky case i was born in nineteen ninety four in singapore and i'm now a canadian citizen
```

Original audio preview (`sample-en-context.mp3`, license `CC0 1.0`, source Wikimedia Commons [File:Nicky Case Words.wav](https://commons.wikimedia.org/wiki/File:Nicky_Case_Words.wav)):

<audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-asr/sample-en-context.mp3"></audio> · [sample-en-context.mp3](../../../resources/assets/ming-3.0-asr/sample-en-context.mp3)

#### Step 3.3: Launch a Local OpenAI-Compatible HTTP Transcription Server

Start `mlx_audio.server` in a separate terminal window:

```bash
source .venv/bin/activate
python -m mlx_audio.server --host 127.0.0.1 --port 8000
```

Submit an audio file to the OpenAI-compatible `POST /v1/audio/transcriptions` endpoint (`response_format=verbose_json` returns language, token counts, and timing fields):

```{code-cell}
import requests

with open("outputs/ming_asr_samples/en_sample.wav", "rb") as f:
    resp = requests.post(
        "http://127.0.0.1:8000/v1/audio/transcriptions",
        files={"file": ("en_sample.wav", f, "audio/wav")},
        data={
            "model": "mlx-community/Ming-3.0-asr-tiny-bf16",
            "language": "en",
            "response_format": "verbose_json",
        },
        timeout=120,
    )
resp.raise_for_status()
print(resp.status_code, resp.json())
```

Typical output (first cold request including model loading takes a few seconds; subsequent warm requests complete in under 0.3 s):

```text
200 {'text': 'same way you did', 'segments': None, 'language': 'en', 'prompt_tokens': 168, 'generation_tokens': 5, 'total_tokens': 173, 'prompt_tps': 92.4, 'generation_tps': 41.2, 'total_time': 0.24, 'unaligned_words': None, 'alignment_error': None}
```

+++

### Step 4: Throughput & Peak Memory Benchmarks

Run each quantization profile in an isolated subprocess on the same English audio file (`en_context_sample.mp3`, 5.85 s, with a custom vocabulary list) to measure load time, warm transcription time (1 warmup + mean of 3 runs), Real-Time Factor (`RTF = transcribe_time_s / audio_duration_s`), peak MLX memory (GiB), and transcript consistency:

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
audio_path = "outputs/ming_asr_samples/en_context_sample.mp3"
warm_path = "outputs/ming_asr_samples/en_sample.wav"
hotwords = ["Nicky Case", "Singapore", "Canadian"]

info = sf.info(audio_path)
audio_s = info.duration

mx.reset_peak_memory()
t0 = time.perf_counter()
m = load(repo, strict=True)
load_s = time.perf_counter() - t0

# Warm up once
_ = m.generate(warm_path, language="en")
mx.synchronize()

runs = []
text = ""
for _ in range(3):
    t1 = time.perf_counter()
    res = m.generate(audio_path, language="en", hotwords=hotwords)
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

Measured output (Apple M5 Pro / 48 GB unified memory, `Python 3.12.14`, `mlx 0.32.5`, `mlx-audio 0.6.11`):

```text
model=mlx-community/Ming-3.0-asr-tiny-bf16 | load_s=3.34 | transcribe_s=0.46 | audio_s=5.85 | rtf=0.079 | peak_mem_gib=16.19 | text=hello my name is nicky case i was born in nineteen ninety four in singapore and i'm now a canadian citizen
model=mlx-community/Ming-3.0-asr-tiny-4bit | load_s=0.94 | transcribe_s=0.27 | audio_s=5.85 | rtf=0.047 | peak_mem_gib=5.69 | text=hello my name is nicky case i was born in nineteen ninety four in singapore and i'm now a canadian citizen
```

Benchmark summary (Apple M5 Pro 48 GB, mean of 3 warm runs; the `8-bit` checkpoint was not synced on the mirror during this benchmark pass and is omitted from measured numbers):

| Precision | Disk Size | Load Time (s) | Transcribe Time (s) | Audio Duration (s) | RTF | Peak Memory (GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BF16 Full Precision | 16 GB | 3.34 | 0.46 | 5.85 | 0.079 | 16.19 |
| 4-bit Quantized | 5.4 GB | 0.94 | 0.27 | 5.85 | 0.047 | 5.69 |

+++

### Step 5: Advanced Tips & Practical Workflows

#### Step 5.1: Batch Directory Transcription with JSONL Archiving

`Ming-3.0-asr-tiny` accepts common audio file paths (WAV, MP3, M4A) and automatically splits long audio into 30-second chunks for encoding. When processing folders of interviews, podcasts, or screen recordings, load the model once, pass a custom vocabulary list, and write structured JSONL records containing language, duration, and RTF:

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

# Optional: domain-specific proper nouns (names, places, terminology)
hotwords = ["Nicky Case", "Singapore", "Reykjavik", "Sequoia"]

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

#### Step 5.2: Preprocessing Soft Whispers and Noisy Recordings

In testing, `Ming-3.0-asr-tiny` already achieves strong accuracy on low-volume whispered speech. For recordings with heavy AC hum, far-field phone mics, or very low gain, apply a single `ffmpeg` pass to filter frequencies below 80 Hz and normalize loudness to 16 kHz mono WAV before transcription:

```bash
ffmpeg -y -i raw_interview.m4a -ac 1 -ar 16000 -af "highpass=f=80,loudnorm" clean_interview_16k.wav
```

#### Step 5.3: Choosing Between `Ming-3.0-asr-tiny` and `Ming-3.0-audio-tiny`

Both models share the same Whisper audio encoder family and MoE architecture, while `Ming-3.0-asr-tiny` uses a 7.9B (1.3B active) language backbone and `Ming-3.0-audio-tiny` uses a 9.3B (2.7B active) backbone. Pick based on your deployment scope:

| Dimension | `Ming-3.0-asr-tiny` (Dedicated Transcription) | `Ming-3.0-audio-tiny` (Multi-Task Audio Dialogue) |
| :--- | :--- | :--- |
| 4-bit Disk / Peak Memory | 5.4 GB / 5.69 GiB | 8.2 GB / 5.93 GB (Thinker only), 9.12 GB (with Talker) |
| Custom Vocabulary API | Native `hotwords=[...]` parameter | No `hotwords` parameter; append `Hotwords: ...` to `text` |
| HTTP Server Support | Direct OpenAI-compatible `POST /v1/audio/transcriptions` | Primarily Python SDK and CLI for offline multi-task calls |
| Typical Use Cases | Batch transcription of recordings, subtitle generation, English/Chinese and dialect speech-to-text | Audio summarization, music and paralinguistic understanding, multi-turn voice Q&A, and 44.1 kHz spoken replies |

+++

### Step 6: Troubleshooting & Tuning

- Long recordings truncated: `max_tokens` defaults to `256`. Long WAV/MP3/M4A files are automatically encoded in 30-second segments, so increase `max_tokens` (e.g., `model.generate(..., max_tokens=1024)`) when expecting long transcripts (a 47-second English recording took 1.87 s in `4-bit`, RTF 0.040).
- Passing custom vocabularies over HTTP: `mlx_audio.server`'s `/v1/audio/transcriptions` form follows OpenAI's schema (`prompt` and `context`) and does not forward an array-typed `hotwords` field directly. Use the Python SDK `model.generate(..., hotwords=[...])` when you need a structured vocabulary list.
- Passing in-memory arrays instead of file paths: NumPy or MLX arrays are assumed to be 16 kHz unless you pass `sample_rate=` explicitly; file paths are resampled automatically.
- Choosing a quantization on 16GB Macs: BF16 peaks at 16.19 GiB and triggers heavy swap on 16GB machines. The `4-bit` checkpoint peaks at 5.69 GiB and matched BF16 transcripts across English, Mandarin, Cantonese, Sichuanese, and custom-vocabulary test clips.
- Missing `uvicorn` or `fastapi` when starting the HTTP server: install the server extra via `uv pip install -U "mlx-audio[server]"`.
