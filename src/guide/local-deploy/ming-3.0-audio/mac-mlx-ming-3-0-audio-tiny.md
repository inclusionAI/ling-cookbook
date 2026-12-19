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

# Ming-3.0-audio-tiny on Apple Silicon Mac (MLX-Audio) Deployment Guide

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
> GitHub's web viewer strips inline `<audio>` players inside `.ipynb` files. To play all embedded audio samples directly in the browser, open this guide in [nbviewer](https://nbviewer.org/github/inclusionAI/ling-cookbook/blob/main/guide/local-deploy/ming-3.0-audio/mac-mlx-ming-3-0-audio-tiny.ipynb) or run it locally in JupyterLab.

> [!TIP]
> If you have already completed deployment and want hardware-agnostic guidance on audio understanding, spoken dialogue, built-in synthesis controls, long-form reading, and Do's / Don'ts, see the [Ming-3.0-audio-tiny (9.3B) Usage & Prompting Guide](../../model-usage/ming-3.0-audio/ming-3-0-audio-tiny.ipynb).

Ming-3.0-audio-tiny is a 9.3B-total / 2.7B-active end-to-end audio-language model. A single checkpoint supports speech transcription, audio understanding and Q&A, long-form music analysis, chain-of-thought reasoning, text-only chat, and 44.1 kHz spoken responses. Its built-in Qwen2 Talker speech synthesis module loads on demand and enters memory only when you invoke `spoken_dialogue` or `tts`.

Using English natural-science Q&A, everyday conversation, and music analysis examples (with Mandarin Chinese as a multilingual example), this guide walks through deploying and testing all 6 `task` modes and parameter boundaries of `Ming-3.0-audio-tiny` on Apple Silicon Macs with `mlx-audio` (`mlx_audio.sts`). The checkpoint bundles a native MLX CAMPPlus speaker encoder (`talker/speaker_encoder/campplus.safetensors`), so zero-shot voice cloning requires no PyTorch, FLA, or ONNX Runtime.

---

### Memory Requirements & Quantization Matrix

Full precision is listed first. The 8-bit and 4-bit checkpoints compress only the Thinker language backbone and LM head; the Whisper audio encoder, MoE routers, and built-in Talker (~3.0 GB on disk, adding ~3.1 GB to RAM when loaded) remain in floating point.

| Deployment Profile | MLX Weight Repository | Disk Size | Measured Peak Memory (Thinker Only / With Talker) | Target Mac Hardware |
| :--- | :--- | :---: | :---: | :--- |
| BF16 Full Precision | `mlx-community/Ming-3.0-audio-tiny-bf16` | 19 GB | 17.28 GB / 20.34 GB | MacBook Pro 36GB / 48GB+ |
| 8-bit Quantized | `mlx-community/Ming-3.0-audio-tiny-8bit` | 12 GB | 9.88 GB / 12.95 GB | MacBook Pro 24GB / 36GB / 48GB |
| 4-bit Quantized | `mlx-community/Ming-3.0-audio-tiny-4bit` | 8.2 GB | 5.93 GB / 9.12 GB | MacBook Air / Pro 16GB+ |

> [!TIP]
> Environment requirements and limits:
> - macOS on Apple Silicon, Python 3.11 or 3.12 (verified on Apple M5 Pro 48GB, macOS 27.0, Python 3.12.14, `mlx 0.32.5`, `mlx-audio 0.6.11`).
> - If direct Hugging Face downloads are slow, download locally with `modelscope download --model mlx-community/Ming-3.0-audio-tiny-8bit --local_dir ./models/Ming-3.0-audio-tiny-8bit` and pass the local directory path to `--model` or `load()`.
> - `mlx-audio` currently supports offline generation only (`stream=True` raises `ValueError`), does not support MTP speculative decoding, and covers only Tiny (9.3B), not the 126B Flash model.

---

### Task Modes & Parameter Scope

`Ming-3.0-audio-tiny` provides 6 `task` modes through one entry point, backed by two stages: Thinker (multimodal understanding and text generation) and Talker (acoustic synthesis). Knowing which stage owns each parameter avoids common mistakes.

#### Comparison of the 6 Task Modes

| `task` Value | Typical Input | Output | Loads Talker? | Internal Message Layout & Use Cases |
| :--- | :--- | :--- | :---: | :--- |
| `asr` | `audio` (optional custom `text`) | Plain transcript | No | Builds `[audio, text or ASR_INSTRUCTION]` and strips the `<lang>\t` prefix; append `Hotwords: ...` to `text` to improve proper-noun accuracy |
| `audio_understanding` | `audio` + `text`, or `messages` | Text analysis / summary | No | Builds `[text, audio]`; suitable for music arrangement analysis, multi-speaker podcast summaries, paralinguistic/emotion understanding, and multi-audio comparison |
| `speech_to_text` | `audio` only (or `messages`) | Text answer | No | Answers spoken questions directly in text without needing an extra `text` prompt, saving ~3.1 GB of Talker memory |
| `text` | `text` only (or text-only `messages`) | Text answer | No | Pure text dialogue or step-by-step reasoning with `thinking=True`, without invoking the audio encoder |
| `spoken_dialogue` | `audio` (optional `text`) or `messages` | Text + 44.1 kHz audio | Yes (on demand) | Thinker generates the reply text and passes it to Talker; with `thinking=True`, reasoning stays in `result.reasoning` and only `result.text` is spoken |
| `tts` | Non-empty `text` only (forbids `audio`/`messages`) | 44.1 kHz audio | Yes (on demand) | Bypasses Thinker completely (`prompt_tokens=0`) and synthesizes `text` directly through Talker when the model is already loaded in memory |

#### Parameter Scope & Observed Boundaries

Parameters in `model.generate(...)` fall into three groups, with several default behaviors worth noting:

- Thinker decoding parameters (affect text generation only, not Talker):
  - `thinking` (default `False`): emits `<think>...</think>` reasoning split into `result.reasoning` and `result.text`. If reasoning exhausts `max_new_tokens` before emitting `</think>`, `result.text` is empty and `spoken_dialogue` produces no audio (`result.audio` is `None`). Set `max_new_tokens=1024` when enabling thinking mode.
  - `temperature` (default `0.0`) and `top_p` (default `1.0`): at 2.7B active MoE parameters, greedy decoding (`temperature=0.0`) is noticeably more reliable for numerical or logical reasoning under `thinking=True`.
  - `no_repeat_ngram_size` (default `0`): unlike the dedicated `ming_v3_asr` model (default `10`), `ming_v3_audio` disables repetition blocking by default. Under `thinking=False`, long summaries or detailed acoustic descriptions can loop until hitting `max_new_tokens`; pass `no_repeat_ngram_size=10` explicitly for `asr` and long audio understanding.
  - `max_new_tokens` (default `512`) and `max_tokens` (default `None`): if both are passed, `max_tokens` takes precedence.
  - `system_prompt`: prepends a system message (raises a conflict error if `messages[0]` already has role `system`).
- Talker synthesis parameters (apply only to `spoken_dialogue` and `tts`):
  - `voice` (default `"US_James"`): when neither `ref_audio` nor `spk_emb` is provided, maps to `ming3_instruction(ip=voice)`; verified voices include `US_Emma`, `UK_George`, `US_James` (English) and `灵小柔`, `灵楷` (Chinese).
  - `ref_audio`, `ref_text`, `spk_emb`: passing `ref_audio` runs the built-in CAMPPlus encoder for zero-shot cloning; adding `ref_text` improves how closely pacing and prosody follow the reference clip (passing `ref_text` without `ref_audio` raises `ValueError`).
  - `max_talker_steps` (default `1000`): caps acoustic synthesis steps; raise this value if long spoken answers cut off near the end.
- Parameters NOT forwarded by `model.generate(...)` (verified from source):
  - `ming_v3_audio.Model.generate()` accepts `**kwargs` in its signature but does not forward them to Thinker or Talker. Flags like `--instruct`, `--audio-temperature`, `--top-k` via the generic `mlx_audio.sts.generate` CLI, or Python kwargs like `hotwords=`, `cfg_scale=`, `ddpm_steps=`, are ignored without raising an error.
  - To adjust Talker's `cfg_scale`, `ddpm_steps`, dialect, or emotion controls directly, call `model._get_talker()` (see Step 5.3), or use the standalone `Ming-3.0-tts` model for dedicated synthesis.
- Prompt note for short spoken questions:
  - On 2–3 second spoken questions, `audio_understanding` with `thinking=False` may fall back to a brief transcript, while `task="asr"` without `Hotwords:` can occasionally answer the question instead of transcribing it. Enable `thinking=True` for short-utterance tone or intent analysis, pass `Hotwords: ...` (or use a declarative clip) when strictly transcribing, or use `task="speech_to_text"` / `task="spoken_dialogue"` when you want the question answered.

+++

### Step 1: Create a Python Virtual Environment and Install mlx-audio

Create an isolated Python 3.12 virtual environment and install `mlx-audio` and `soundfile`:

```{code-cell}
!brew install uv 2>/dev/null || pip3 install -U uv
!uv venv --python 3.12 .venv
!source .venv/bin/activate && uv pip install -U mlx-audio soundfile
```

Check installed versions (`mlx` does not expose `__version__`, so read it via `importlib.metadata`):

```{code-cell}
!source .venv/bin/activate && python -c "import importlib.metadata, platform; print('Python:', platform.python_version(), '| mlx:', importlib.metadata.version('mlx'), '| mlx-audio:', importlib.metadata.version('mlx-audio'))"
```

Measured output:

```text
Python: 3.12.14 | mlx: 0.32.5 | mlx-audio: 0.6.11
```

+++

### Step 2: Prepare Test Audio and Run Quick CLI Checks

Generate a clean spoken English science question using the model's built-in `tts` mode (`"Why do rainbows often appear in the sky?"`; you can substitute any local WAV or MP3 recording, which is automatically resampled to 16 kHz), and download a 2.5-minute pop song for music analysis:

```{code-cell}
!mkdir -p outputs/ming_audio_samples outputs/ming_audio_verify
!source .venv/bin/activate && python -m mlx_audio.sts.generate \
  --model mlx-community/Ming-3.0-audio-tiny-8bit \
  --task tts \
  --text "Why do rainbows often appear in the sky?" \
  --voice US_Emma \
  --seed 42 \
  --output-path outputs/ming_audio_samples/en_sample_rainbow.wav
!curl -fsSL https://raw.githubusercontent.com/inclusionAI/Ming-3.0-audio-flash/main/examples/audio/music.mp3 -o outputs/ming_audio_samples/music.mp3
!ls -lh outputs/ming_audio_samples
```

Sample spoken question preview (`en_sample_rainbow.wav`, 2.90 s):

<audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/en-input-question-rainbow.mp3"></audio> · [en-input-question-rainbow.mp3](../../../resources/assets/ming-3.0-audio/en-input-question-rainbow.mp3)

The first command downloads weights automatically (BF16 19 GB, 8-bit 12 GB, 4-bit 8.2 GB). When `--output-path` is omitted, the CLI writes `<input_stem>_output.txt` next to `--audio` (or `sts_output.txt` in the working directory when using `--messages`).

#### Option A: BF16 Full-Precision Spoken Dialogue (36GB / 48GB Mac)

```{code-cell}
!source .venv/bin/activate && python -m mlx_audio.sts.generate \
  --model mlx-community/Ming-3.0-audio-tiny-bf16 \
  --audio outputs/ming_audio_samples/en_sample_rainbow.wav \
  --task spoken_dialogue \
  --text "Answer this question in one or two clear, natural English sentences." \
  --voice US_Emma \
  --max-new-tokens 96 \
  --max-talker-steps 320 \
  --seed 42 \
  --output-path outputs/ming_audio_verify/cli_answer_bf16.wav
```

Measured output (writes both `.wav` and matching `.txt`):

```text
Saved: outputs/ming_audio_verify/cli_answer_bf16.wav
Rainbows appear when sunlight enters raindrops, bends, and separates into different colors.
Saved: outputs/ming_audio_verify/cli_answer_bf16.txt
```

#### Option B: 8-bit Multi-Audio Comparison (24GB / 48GB Mac)

Create a JSON message list referencing both the question and reply recordings, then run with `--messages` and `--thinking`:

```{code-cell}
import json
from pathlib import Path

multi_messages = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Summarize each of the two audio clips below in English, and state whether the second clip answers the question asked in the first clip."},
            {"type": "audio", "audio": "outputs/ming_audio_samples/en_sample_rainbow.wav"},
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

Measured output:

```text
**Summary of Clip 1:** The first clip asks why rainbows are frequently seen in the sky.

**Summary of Clip 2:** The second clip explains that rainbows form when sunlight enters raindrops, bends, and separates into different colors.

**Answer:** Yes, the second clip answers the question asked in the first clip by explaining the scientific reason rainbows appear.
Saved: sts_output.txt
```

#### Option C: 4-bit Speech-to-Text Q&A (16GB Mac, Thinker Only)

```{code-cell}
!source .venv/bin/activate && python -m mlx_audio.sts.generate \
  --model mlx-community/Ming-3.0-audio-tiny-4bit \
  --audio outputs/ming_audio_samples/en_sample_rainbow.wav \
  --task speech_to_text
```

Measured output (answers directly in text without loading Talker, peaking at 5.93 GB):

```text
Rainbows appear in the sky when sunlight interacts with water droplets in the atmosphere. The light enters a droplet, bends, and separates into different colors, creating a rainbow.
Saved: outputs/ming_audio_samples/en_sample_rainbow_output.txt
```

+++

### Step 3: Verify All 6 Task Modes (Python SDK)

Using `mlx-community/Ming-3.0-audio-tiny-8bit` below (swap in `-bf16`, `-4bit`, or a local folder path as needed), test each of the 6 `task` modes and key parameters.

#### Step 3.1: Transcription (`asr`, with Custom Vocabulary) and Speech-to-Text Q&A (`speech_to_text`)

`asr` does not accept a `hotwords` keyword argument, but you can append `Hotwords: ...` after `ASR_INSTRUCTION` to guide proper nouns or scientific terms. `speech_to_text` answers the spoken question directly in text without loading Talker.

```{code-cell}
from pathlib import Path
from mlx_audio.sts import load
from mlx_audio.sts.models.ming_v3_audio.ming_v3_audio import ASR_INSTRUCTION

MODEL_ID = "mlx-community/Ming-3.0-audio-tiny-8bit"
AUDIO_PATH = "outputs/ming_audio_samples/en_sample_rainbow.wav"
OUT_DIR = Path("outputs/ming_audio_verify")
OUT_DIR.mkdir(parents=True, exist_ok=True)

model = load(MODEL_ID, strict=True)

# 1. Speech-to-text Q&A (Talker remains unloaded)
res_stt = model.generate(AUDIO_PATH, task="speech_to_text", max_new_tokens=128)
print(f"[speech_to_text] ({res_stt.processing_time:.2f}s) {res_stt.text}")
print("talker loaded:", model._talker is not None)

# 2. Append Hotwords after ASR_INSTRUCTION to guide domain terms and keep questions in transcription mode
hotword_prompt = f"{ASR_INSTRUCTION} Hotwords: rainbow, refraction, dispersion"
res_asr_hw = model.generate(AUDIO_PATH, task="asr", text=hotword_prompt, no_repeat_ngram_size=10)
print(f"[asr + hotwords] {res_asr_hw.text}")
```

Measured output:

```text
[speech_to_text] (0.41s) Rainbows appear in the sky when sunlight interacts with water droplets in the atmosphere. The light enters a droplet, bends, and separates into different colors, creating a rainbow.
talker loaded: False
[asr + hotwords] why do rainbows often appear in the sky
```

On declarative English audio (such as the `en_tts_uk_george.wav` clip generated in Step 3.4 below), bare `model.generate(path, task="asr", no_repeat_ngram_size=10)` transcribes verbatim in 0.40 s (`early morning dewdrops cling to the tips of the leaves catching the first rays of sunlight like tiny glass beads`).

#### Step 3.2: Audio Understanding (Short Utterance Intent and 2.5-Minute Music Analysis)

Enable `thinking=True` when analyzing tone and intent on short questions, and set `no_repeat_ngram_size=10` on long audio (such as a full 2.5-minute song or a two-speaker podcast like the fried-egg debate from the `Ming-3.0-tts` guide) to prevent repetition loops:

```{code-cell}
import mlx.core as mx

res_short = model.generate(
    AUDIO_PATH,
    task="audio_understanding",
    text="Analyze the spoken content, tone, and intent of this audio clip in English.",
    thinking=True,
    max_new_tokens=1024,
)
print(f"[short + thinking] time={res_short.processing_time:.2f}s | gen_tok={res_short.generation_tokens}")
print(res_short.text)

mx.reset_peak_memory()
res_music = model.generate(
    "outputs/ming_audio_samples/music.mp3",
    task="audio_understanding",
    text="Analyze this song's genre, main instrumentation, vocal quality, and emotional progression in English using concise bullet points.",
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

Measured output:

```text
[short + thinking] time=2.96s | gen_tok=297
The spoken content of the audio clip is a straightforward question: "Why do rainbows often appear in the sky?"

The tone is neutral, inquisitive, and objective. There is no discernible emotional inflection, suggesting the speaker is simply seeking information or an explanation.

The intent of the audio is to inquire about the scientific or natural phenomenon behind why rainbows occur in the sky.

[music 153s] time=2.82s | prompt_tok=1003 | gen_tok=102 | peak_gb=13.47
A gentle and emotional pop ballad beginning with delicate, arpeggiated piano chords that create an intimate atmosphere. A clear, breathy female lead vocal enters softly, delivering the lyrics with heartfelt sincerity. The arrangement gradually builds; subtle synth pads add warmth before swelling into a powerful chorus where lush string sections and layered vocals create a soaring, cinematic peak. The song follows a classic dynamic arc, moving from quiet introspection to a grand, hopeful climax before resolving back to the simple piano motif for a peaceful conclusion.
```

Note: The full 153-second track compresses to 1,003 prompt tokens (~6.5 tokens/s) through the Whisper encoder, completing in 2.82 s in 8-bit.

#### Step 3.3: Text-Only Reasoning (`task="text"` + `thinking=True`)

Verify separated reasoning output (`result.reasoning` vs. `result.text`) on a simple thunder-distance calculation using greedy decoding (`temperature=0.0`) and `max_new_tokens=1024`:

```{code-cell}
res_think = model.generate(
    text=(
        "If you hear thunder 6 seconds after seeing lightning, roughly how far away is the storm? "
        "Show your calculation using 340 meters per second for the speed of sound."
    ),
    task="text",
    thinking=True,
    temperature=0.0,
    max_new_tokens=1024,
)
print(f"[text + thinking] time={res_think.processing_time:.2f}s | gen_tok={res_think.generation_tokens} | finish={res_think.finish_reason}")
print("[reasoning head]", (res_think.reasoning or "")[:120], "...")
print("[text]\n", res_think.text)
```

Measured output:

```text
[text + thinking] time=4.11s | gen_tok=426 | finish=stop
[reasoning head] The user is asking me to calculate the distance to a storm based on the time delay between seeing lightning and hearing ...
[text]
 ## Calculating Storm Distance from Thunder

**Key Principle:** Light travels so fast (~300,000 km/s) that we see lightning almost instantly. The delay between seeing lightning and hearing thunder is caused by the **speed of sound**, which tells us how far the storm is.

### Calculation
Distance = 340 m/s × 6 s = 2,040 meters

### Result
The storm is approximately 2,040 meters, or about 2 kilometers away.
```

#### Step 3.4: End-to-End Spoken Replies (`spoken_dialogue`) and Direct Speech Synthesis (`tts`)

Requesting `spoken_dialogue` or `tts` loads the built-in Qwen2 Talker on demand and outputs 44.1 kHz audio. The cell below tests a preset English female voice reply (`US_Emma`), `thinking=True` silent reasoning followed by a child-friendly spoken reply, zero-shot voice cloning from a `UK_George` reference clip, and direct `tts` synthesis in English (`UK_George`) and Mandarin Chinese (`灵楷`, multilingual example):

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

# 1. Preset English female voice (US_Emma) spoken reply
res_dlg = model.generate(
    AUDIO_PATH,
    task="spoken_dialogue",
    text="Answer this question in one or two clear, natural English sentences.",
    voice="US_Emma",
    max_new_tokens=96,
    max_talker_steps=320,
    seed=42,
)
save_and_report("spoken_dialogue_us_emma", res_dlg, OUT_DIR / "en_dlg_emma.wav")

# 2. thinking=True: reasoning stays in result.reasoning; only result.text is spoken
res_think_dlg = model.generate(
    AUDIO_PATH,
    task="spoken_dialogue",
    text="Explain this to a child in one or two short, spoken English sentences without headings or bullet points.",
    thinking=True,
    temperature=0.0,
    max_new_tokens=1024,
    voice="US_Emma",
    max_talker_steps=360,
    seed=42,
)
print(f"[thinking reasoning chars] {len(res_think_dlg.reasoning or '')}")
save_and_report("spoken_dialogue_thinking", res_think_dlg, OUT_DIR / "en_dlg_think_emma.wav")

# 3. Zero-shot reference voice cloning via the built-in native MLX CAMPPlus encoder
ref_en_wav = OUT_DIR / "ref_uk_george.wav"
ref_en_text = "Making a warm cup of tea on a cool morning is my favorite way to start the day."
r_ref = model.generate(text=ref_en_text, task="tts", voice="UK_George", max_talker_steps=280, seed=42)
write(str(ref_en_wav), r_ref.audio, r_ref.sample_rate)

res_clone = model.generate(
    AUDIO_PATH,
    task="spoken_dialogue",
    text="Answer this question in one short, natural English sentence.",
    ref_audio=str(ref_en_wav),
    ref_text=ref_en_text,
    max_new_tokens=96,
    max_talker_steps=320,
    seed=42,
)
save_and_report("spoken_dialogue_clone", res_clone, OUT_DIR / "en_dlg_clone.wav")

# 4. Direct TTS bypassing Thinker (English UK_George + multilingual Mandarin 灵楷)
res_uk = model.generate(
    text="Early morning dewdrops cling to the tips of the leaves, catching the first rays of sunlight like tiny glass beads.",
    task="tts",
    voice="UK_George",
    max_talker_steps=340,
    seed=42,
)
save_and_report("tts_uk_george", res_uk, OUT_DIR / "en_tts_uk_george.wav")

res_zh = model.generate(
    text="清晨的露珠挂在叶尖上，阳光照过来就像一颗小小的水晶球。",
    task="tts",
    voice="灵楷",
    max_talker_steps=300,
    seed=42,
)
save_and_report("tts_zh_lingkai", res_zh, OUT_DIR / "tts_lingkai.wav")
```

Measured output:

```text
[spoken_dialogue_us_emma] time=2.10s | sr=44100 | dur=5.90s | rms=0.0550 | text=Rainbows appear when sunlight enters raindrops, bends, and separates into different colors.
[thinking reasoning chars] 186
[spoken_dialogue_thinking] time=2.90s | sr=44100 | dur=7.40s | rms=0.0509 | text=A rainbow appears in the sky when sunlight goes through raindrops and bends into different colors, like a big colorful hug from the sun!
[spoken_dialogue_clone] time=1.91s | sr=44100 | dur=5.20s | rms=0.0686 | text=Rainbows appear in the sky when sunlight passes through raindrops and separates into different colors.
[tts_uk_george] time=2.14s | sr=44100 | dur=7.40s | rms=0.0634 | text=Early morning dewdrops cling to the tips of the leaves, catching the first rays of sunlight like tiny glass beads.
[tts_zh_lingkai] time=1.71s | sr=44100 | dur=5.80s | rms=0.0733 | text=清晨的露珠挂在叶尖上，阳光照过来就像一颗小小的水晶球。
```

Audio samples (synthesized locally with `Ming-3.0-audio-tiny-8bit` and encoded as 128 kbps MP3):

| Mode & Voice | Preview & File |
| :--- | :--- |
| `spoken_dialogue` (preset English female `US_Emma`: rainbow explanation) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/en-spoken-dialogue-emma.mp3"></audio><br>[en-spoken-dialogue-emma.mp3](../../../resources/assets/ming-3.0-audio/en-spoken-dialogue-emma.mp3) |
| `spoken_dialogue` + `thinking=True` (silent reasoning, kid-friendly spoken reply) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/en-spoken-dialogue-thinking-emma.mp3"></audio><br>[en-spoken-dialogue-thinking-emma.mp3](../../../resources/assets/ming-3.0-audio/en-spoken-dialogue-thinking-emma.mp3) |
| `spoken_dialogue` + `ref_audio` (built-in CAMPPlus `UK_George` voice clone) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/en-spoken-dialogue-clone.mp3"></audio><br>[en-spoken-dialogue-clone.mp3](../../../resources/assets/ming-3.0-audio/en-spoken-dialogue-clone.mp3) |
| Direct `tts` (preset English male `UK_George`: morning dewdrops) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/en-direct-tts-uk-george.mp3"></audio><br>[en-direct-tts-uk-george.mp3](../../../resources/assets/ming-3.0-audio/en-direct-tts-uk-george.mp3) |
| Direct `tts` — multilingual Mandarin Chinese (`灵楷`) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/direct-tts-lingkai.mp3"></audio><br>[direct-tts-lingkai.mp3](../../../resources/assets/ming-3.0-audio/direct-tts-lingkai.mp3) |

#### Step 3.5: Multi-Audio Comparison (`messages` Format)

Pass both question and reply clips inside structured `messages` (supports `system`, `user`, `assistant`, ending on `user`) together with `thinking=True`:

```{code-cell}
res_multi = model.generate(
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Summarize each of the two audio clips below in English, and state whether the second clip answers the question asked in the first clip."},
                {"type": "audio", "audio": AUDIO_PATH},
                {"type": "audio", "audio": str(OUT_DIR / "en_dlg_emma.wav")},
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

Measured output:

```text
[multi-audio] time=2.45s | prompt_tok=107 | gen_tok=225
**Summary of Clip 1:** The first clip asks why rainbows are frequently seen in the sky.

**Summary of Clip 2:** The second clip explains that rainbows form when sunlight enters raindrops, bends, and separates into different colors.

**Answer:** Yes, the second clip answers the question asked in the first clip by explaining the scientific reason rainbows appear.
```

+++

### Step 4: Throughput & Peak Memory Benchmarks

To avoid cross-model memory cache interference, the script below benchmarks BF16, 8-bit, and 4-bit in isolated subprocesses on `en_sample_rainbow.wav`, measuring Thinker-only Q&A (`speech_to_text`, Talker unloaded), first spoken reply (cold Talker load), and second spoken reply (warm Talker):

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
audio_path = "outputs/ming_audio_samples/en_sample_rainbow.wav"

mx.reset_peak_memory()
t0 = time.perf_counter()
m = load(repo, strict=True)
load_s = time.perf_counter() - t0

# 1. Thinker-only speech-to-text Q&A (Talker not loaded)
t1 = time.perf_counter()
r_stt = m.generate(audio_path, task="speech_to_text", max_new_tokens=128)
stt_s = time.perf_counter() - t1
peak_thinker_gb = mx.get_peak_memory() / 1e9

# 2. First spoken reply (triggers on-demand Talker load)
t2 = time.perf_counter()
r_dlg1 = m.generate(
    audio_path,
    task="spoken_dialogue",
    text="Answer this question in one or two clear, natural English sentences.",
    voice="US_Emma",
    max_new_tokens=96,
    max_talker_steps=320,
    seed=42,
)
dlg_cold_s = time.perf_counter() - t2
audio1_s = len(r_dlg1.audio) / r_dlg1.sample_rate if r_dlg1.audio is not None else 0.0
peak_full_gb = mx.get_peak_memory() / 1e9

# 3. Second spoken reply (Talker already resident in memory)
t3 = time.perf_counter()
r_dlg2 = m.generate(
    audio_path,
    task="spoken_dialogue",
    text="Answer this question in one or two clear, natural English sentences.",
    voice="US_Emma",
    max_new_tokens=96,
    max_talker_steps=320,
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

Measured output (Apple M5 Pro 48GB, input `en_sample_rainbow.wav`):

```text
[BF16] load_s=4.47 | stt_s=2.68 | peak_thinker_gb=17.28 | dlg_cold_s=3.71 (audio=5.70s) | dlg_warm_s=3.83 (audio=5.90s) | peak_full_gb=20.34
[8-bit] load_s=1.91 | stt_s=0.44 | peak_thinker_gb=9.88 | dlg_cold_s=2.35 (audio=5.70s) | dlg_warm_s=2.06 (audio=5.90s) | peak_full_gb=12.95
[4-bit] load_s=1.54 | stt_s=0.33 | peak_thinker_gb=5.93 | dlg_cold_s=2.94 (audio=8.10s) | dlg_warm_s=2.56 (audio=8.10s) | peak_full_gb=9.12
```

Benchmark summary (Apple M5 Pro 48GB, `mlx 0.32.5`, `mlx-audio 0.6.11`):

| Precision | Disk Size | Load Time (s) | Thinker-Only Q&A (s) | Thinker Peak Memory (GB) | First Spoken Reply incl. Talker Load (s) | Warm Spoken Reply (s) | Full Peak Memory (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BF16 Full Precision | 19 GB | 4.47 | 2.68 | 17.28 | 3.71 (5.70 s audio) | 3.83 (5.90 s audio) | 20.34 |
| 8-bit Quantized | 12 GB | 1.91 | 0.44 | 9.88 | 2.35 (5.70 s audio) | 2.06 (5.90 s audio) | 12.95 |
| 4-bit Quantized | 8.2 GB | 1.54 | 0.33 | 5.93 | 2.94 (8.10 s audio) | 2.56 (8.10 s audio) | 9.12 |

Note: Loading Talker adds a fixed ~3.06–3.19 GB across all three precisions; on a 16 GB unified-memory Mac, full 4-bit spoken dialogue peaks at 9.12 GB.

+++

### Step 5: Advanced Usage & Extended Workflows

Beyond the 6 standard tasks, you can combine multi-turn `messages`, `system_prompt` constraints, and the underlying `BailingTalker2` interface to return structured text from voice queries, hold multi-turn spoken Q&A, or adjust speaking style on top of a cloned voice.

#### Step 5.1: Structured JSON Output and Multi-Turn Follow-Up Questions (`speech_to_text`, Saves ~3.1 GB RAM)

When you only need text answers to spoken queries, `task="speech_to_text"` skips loading Talker altogether (9.88 GB peak in 8-bit, 5.93 GB in 4-bit). Combine `system_prompt` to force clean JSON output, or alternate `user` audio clips with `assistant` text replies in `messages` so follow-up pronouns resolve across turns:

```{code-cell}
# 1. Constrain output to valid JSON via system_prompt (Talker stays unloaded)
res_json = model.generate(
    AUDIO_PATH,
    task="speech_to_text",
    system_prompt=(
        'You are a natural science note-taker. Regardless of what the user asks, output ONLY valid JSON '
        'with keys "topic", "answer", and "keywords" (list of strings). Do not output any extra text or markdown fences.'
    ),
    max_new_tokens=160,
)
print("[structured json]", res_json.text)

# 2. Two-turn follow-up ("What colors does it usually have, and do you see it facing the sun or with the sun behind you?")
followup_wav = OUT_DIR / "en_query_rainbow_followup.wav"
q_follow = model.generate(
    text="What colors does it usually have, and do you see it facing the sun or with the sun behind you?",
    task="tts",
    voice="US_Emma",
    max_talker_steps=320,
    seed=42,
)
write(str(followup_wav), q_follow.audio, q_follow.sample_rate)

res_mt_text = model.generate(
    messages=[
        {"role": "user", "content": [{"type": "audio", "audio": AUDIO_PATH}]},
        {"role": "assistant", "content": res_stt.text},
        {"role": "user", "content": [{"type": "audio", "audio": str(followup_wav)}]},
    ],
    task="speech_to_text",
    max_new_tokens=128,
)
print("[multi-turn speech_to_text]", res_mt_text.text)
```

Measured output:

```text
[structured json] {"topic": "Rainbows", "answer": "Rainbows form when sunlight enters a raindrop, reflects off the back of the drop, and exits, separating into its component colors due to refraction. This happens when the observer is positioned with the sun behind them and rain in front of them.", "keywords": ["sunlight", "raindrop", "refraction", "reflection", "colors"]}
[multi-turn speech_to_text] A rainbow typically displays red, orange, yellow, green, blue, indigo, and violet. You see it with the sun behind you and the rain in front of you.
```

#### Step 5.2: Multi-Turn Spoken Dialogue (`spoken_dialogue` + `messages`)

For multi-turn voice follow-ups, place earlier `user` audio clips and `assistant` text replies in `messages`, append the new spoken question at the end, and set `task="spoken_dialogue"` (`assistant` turns only need text, without re-encoding prior synthesized audio):

```{code-cell}
res_mt_dlg = model.generate(
    messages=[
        {"role": "user", "content": [{"type": "audio", "audio": AUDIO_PATH}]},
        {"role": "assistant", "content": res_dlg.text},
        {"role": "user", "content": [{"type": "audio", "audio": str(followup_wav)}]},
    ],
    task="spoken_dialogue",
    voice="US_Emma",
    max_new_tokens=128,
    max_talker_steps=340,
    seed=42,
)
write(str(OUT_DIR / "en_multiturn_reply_t2.wav"), res_mt_dlg.audio, res_mt_dlg.sample_rate)
print(f"[multi-turn spoken_dialogue] ({res_mt_dlg.processing_time:.2f}s) {res_mt_dlg.text}")
```

Measured output:

```text
[multi-turn spoken_dialogue] (2.22s) It usually has red, orange, yellow, green, blue, indigo, and violet. You see it with the sun behind you.
```

#### Step 5.3: Calling the Built-In Talker Directly for Extra Controls (Voice Cloning + Style Control, Cross-Lingual Transfer, Paralinguistic Tags, and Flow-Matching Parameters)

Inspecting `mlx_audio/sts/models/ming_v3_audio/talker.py` and the base class `bailingmm.py` shows that the embedded `BailingTalker2` places the CAMPPlus speaker embedding (`spk_prompt`) and style instruction (`instruction_prompt`) in separate prompt positions, and natively supports paralinguistic tags (`[Sigh]`, `[Laughter]`). The high-level `Talker.generate()` wrapper simply treats `ref_audio` and `instruct` as mutually exclusive, and `Model.generate()` does not forward `cfg_scale`, `ddpm_steps`, `temperature`, or `sigma`.

When you want one loaded checkpoint to handle both speech understanding and voice cloning with dynamic emotion, whispers, or cross-lingual transfer, generate text with Thinker first and then invoke `BailingModel.generate(model._get_talker(), ...)` directly:

- Important restriction when adjusting emotion, speed, or style on top of a cloned voice: pass only the CAMPPlus `spk_emb` and do NOT pass `ref_text`. In side-by-side tests, passing both `ref_audio` + `ref_text` from a slow narrator alongside a "happy + fast" instruction causes AudioVAE's acoustic continuation (`prompt_latent`) to override the style instruction and even drop opening words. Passing only `spk_emb` with `instruct` separates speaker identity from delivery style, letting the same English voice speak brightly, whisper softly, or switch into Mandarin Chinese.
- Lowering guidance strength to reduce harsh high frequencies: the built-in `TalkerFlowLoss` uses `cond + cfg * (cond - uncond)`, so the default `cfg_scale=2.0` corresponds to an effective guidance weight of `3.0`. Lowering it to `cfg_scale=0.8` (effective `1.8`) with `ddpm_steps=20` and `temperature=0.25` noticeably reduces sibilance and metallic artifacts.

```{code-cell}
import mlx.core as mx
from mlx_audio.tts.models.bailingmm.bailingmm import Model as BailingModel, ming3_instruction
from mlx_audio.tts.models.lingv3_tts.speaker import SpeakerEncoder

tk = model._get_talker()
spk_enc = SpeakerEncoder(tk._speaker_path)
en_emb = spk_enc(AUDIO_PATH, tk.sample_rate)

# 1. Same English speaker embedding spk_emb (no ref_text) paired with three styles / languages and lower cfg_scale
en_line = "Right after the rain stops and the sun breaks through, tiny water droplets split sunlight into a bright rainbow across the sky!"
combos = [
    ("en_adv_clone_happy.wav", en_line, ming3_instruction(emotion="高兴", speed="快速")),
    ("en_adv_clone_whisper.wav", en_line, "Speak in a very soft, slow, gentle, slightly breathy whisper."),
    ("en_adv_clone_zh.wav", "雨一停太阳出来，空气里的小水滴把阳光折射成七种颜色，抬头就能看见弯弯的彩虹！", "自然清晰、温和舒缓的普通话讲述"),
]
for fname, txt, inst in combos:
    mx.random.seed(42)
    gen = next(BailingModel.generate(
        tk,
        text=txt,
        voice=None,
        instruct=inst,
        spk_emb=en_emb,
        cfg_scale=0.8,      # Effective Talker CFG = 1 + 0.8 = 1.8
        ddpm_steps=20,
        temperature=0.25,
        sigma=0.25,
        max_tokens=360,
    ))
    write(str(OUT_DIR / fname), gen.audio, gen.sample_rate)
    print(f"saved {fname} | dur={gen.audio_duration}")

# 2. Native paralinguistic tags ([Sigh] / [Laughter]) through built-in Talker
res_para = model.generate(
    text="[Sigh] We hiked for two hours in the rain. [Laughter] Good thing the clouds cleared right in time for a double rainbow!",
    task="tts",
    voice="US_Emma",
    max_talker_steps=420,
    seed=42,
)
write(str(OUT_DIR / "en_adv_talker_paralinguistic.wav"), res_para.audio, res_para.sample_rate)
```

Advanced sample previews (synthesized with `Ming-3.0-audio-tiny-8bit`):

| Advanced Scenario & Call Setup | Preview & File |
| :--- | :--- |
| Turn 2 follow-up input audio (*"What colors does it usually have, and do you see it facing the sun or with the sun behind you?"*) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/en-input-question-rainbow-t2.mp3"></audio><br>[en-input-question-rainbow-t2.mp3](../../../resources/assets/ming-3.0-audio/en-input-question-rainbow-t2.mp3) |
| Multi-turn spoken Q&A (Turn 2 pronoun-resolved spoken reply) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/en-multiturn-reply-t2.mp3"></audio><br>[en-multiturn-reply-t2.mp3](../../../resources/assets/ming-3.0-audio/en-multiturn-reply-t2.mp3) |
| English `spk_emb` + structured emotion & speed (happy + fast) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/en-adv-clone-plus-happy.mp3"></audio><br>[en-adv-clone-plus-happy.mp3](../../../resources/assets/ming-3.0-audio/en-adv-clone-plus-happy.mp3) |
| Same English `spk_emb` + free-text style prompt (soft, slow, breathy whisper) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/en-adv-clone-plus-whisper.mp3"></audio><br>[en-adv-clone-plus-whisper.mp3](../../../resources/assets/ming-3.0-audio/en-adv-clone-plus-whisper.mp3) |
| English `spk_emb` + cross-lingual Mandarin Chinese transfer | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/en-adv-clone-plus-zh.mp3"></audio><br>[en-adv-clone-plus-zh.mp3](../../../resources/assets/ming-3.0-audio/en-adv-clone-plus-zh.mp3) |
| Built-in Talker native paralinguistic tags (`[Sigh]` + `[Laughter]`) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-audio/en-adv-talker-paralinguistic.mp3"></audio><br>[en-adv-talker-paralinguistic.mp3](../../../resources/assets/ming-3.0-audio/en-adv-talker-paralinguistic.mp3) |

+++

### Step 6: Troubleshooting & Tuning

- Empty `result.text` and missing audio under `thinking=True`: the reasoning trace exhausted `max_new_tokens` before closing `</think>`. Increase `max_new_tokens` to `1024` while keeping `temperature=0.0` so the reasoning trace, final answer, and spoken reply all complete.
- Paragraph repetition on long audio understanding: `ming_v3_audio` defaults to `no_repeat_ngram_size=0`. Pass `no_repeat_ngram_size=10` in `asr` and long audio understanding calls to block exact loops, or cap the response length in your prompt / enable `thinking=True`.
- `--instruct`, `hotwords`, or `cfg_scale` appears to have no effect: `model.generate()` reads only its explicitly declared parameters and ignores extra kwargs. For custom vocabulary guidance, append `Hotwords: ...` to `text` under `task="asr"`; for fine control over speed, dialect, paralinguistic tags, or `cfg_scale`, call `BailingModel.generate` as shown in Step 5.3, or use the standalone `Ming-3.0-tts` checkpoint.
- Spoken reply cuts off near the end: raise `max_talker_steps` (default `1000`) when replies span more than a few sentences.
- Offline calls vs. HTTP server: `mlx_audio.server` currently targets `/v1/audio/speech`, `/v1/audio/transcriptions`, and `/v1/realtime`. For the 6 offline multi-task modes of `Ming-3.0-audio-tiny`, use the Python SDK or `python -m mlx_audio.sts.generate` (which supports JSON message files via `--messages`).
