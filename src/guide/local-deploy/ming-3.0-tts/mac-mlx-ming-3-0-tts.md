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

# Ming-3.0-tts on Apple Silicon Mac (MLX-Audio) Deployment Guide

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
> GitHub's web viewer strips inline `<audio>` players inside `.ipynb` files. To play all embedded audio samples directly in the browser, open this guide in [nbviewer](https://nbviewer.org/github/inclusionAI/ling-cookbook/blob/main/guide/local-deploy/ming-3.0-tts/mac-mlx-ming-3-0-tts.ipynb) or run it locally in JupyterLab.

Ming-3.0-tts is an open-source multilingual speech synthesis family comprising a 0.5B Dense model (`Ming-3.0-tts-0.5b`) and a 7.9B-total / 1.3B-active MoE model (`Ming-3.0-tts-tiny`). It supports English, Chinese, and multilingual synthesis, zero-shot voice cloning, natural-language style control, emotion and Chinese dialect control, and—in the `tiny` variant—multi-speaker podcast generation.

This guide walks through deploying and running `Ming-3.0-tts` locally on Apple Silicon Macs with `mlx-audio` (44.1 kHz mono output). The `Ming-3.0-tts-tiny` MLX checkpoints include a native CAMPPlus speaker encoder (`0.5B` clones directly from reference audio and transcript), and inference requires no PyTorch, FLA, or ONNX Runtime.

---

### Memory Requirements & Quantization Matrix

Full precision is listed first. Quantized checkpoints compress only the language backbone; the acoustic decoder and MoE routers remain in floating point.

| Model & Precision | MLX Weight Repository | Recommended Unified Memory | Target Mac Hardware |
| :--- | :--- | :--- | :--- |
| Ming-3.0-tts-tiny BF16 | `mlx-community/Ming-3.0-tts-tiny-bf16` | ≥ 24 GB | MacBook Pro 24GB / 36GB / 48GB+ |
| Ming-3.0-tts-tiny 8-bit | `mlx-community/Ming-3.0-tts-tiny-8bit` | ≥ 16 GB | MacBook Pro 16GB / 24GB / 48GB |
| Ming-3.0-tts-tiny 4-bit | `mlx-community/Ming-3.0-tts-tiny-4bit` | ≥ 12 GB | MacBook Air / Pro 16GB+ |
| Ming-3.0-tts-0.5B BF16 | `mlx-community/Ming-3.0-tts-0.5B-bf16` | ≥ 8 GB | All Apple Silicon Macs (incl. 16GB) |

> [!TIP]
> Environment requirements:
> - macOS on Apple Silicon, Python 3.11 or 3.12, `mlx-audio >= 0.6.1`;
> - Use `uv` to create an isolated virtual environment and avoid system Python PEP 668 conflicts;
> - If Hugging Face downloads are slow, set `export HF_ENDPOINT=https://hf-mirror.com` or download in advance with `modelscope download --model mlx-community/Ming-3.0-tts-tiny-8bit --local_dir ./models/Ming-3.0-tts-tiny-8bit` and pass the local directory path to `--model`, `load()`, and HTTP requests;
> - `mlx_audio.server` requires the optional `mlx-audio[server]` extra and listens on port `8000` by default.

+++

### Step 1: Create a Python Virtual Environment and Install mlx-audio

Install `uv` if needed, create a Python 3.12 virtual environment, and install `mlx-audio[server]`, `soundfile`, and `requests`:

```{code-cell}
!brew install uv 2>/dev/null || pip3 install -U uv
!uv venv --python 3.12 .venv
!source .venv/bin/activate && uv pip install -U "mlx-audio[server]" soundfile requests
```

Verify the installed `mlx` and `mlx-audio` versions (`mlx` does not expose `__version__`, so read it via `importlib.metadata`):

```{code-cell}
!source .venv/bin/activate && python -c "import importlib.metadata as m; print('mlx:', m.version('mlx'), 'mlx-audio:', m.version('mlx-audio'))"
```

Typical output:

```text
mlx: 0.32.5 mlx-audio: 0.6.11
```

+++

### Step 2: Choose a Quantization Profile and Run a Quick CLI Test

The first run downloads model weights automatically (measured disk size: `tiny` BF16 ~17 GB, 8-bit ~9.9 GB, 4-bit ~6.2 GB, `0.5B` BF16 ~2.8 GB). Pass `--output_path` for the output directory and `--file_prefix` for the filename prefix to write `<output_path>/<file_prefix>_000.wav`.

#### Option A: Ming-3.0-tts-tiny BF16 Full Precision (24GB / 48GB Mac)

```{code-cell}
!source .venv/bin/activate && python -m mlx_audio.tts.generate \
  --model mlx-community/Ming-3.0-tts-tiny-bf16 \
  --text "The evening breeze moved through the pine trees and turned the clouds gold." \
  --voice US_Emma \
  --output_path outputs \
  --file_prefix tts_tiny_bf16
```

#### Option B: Ming-3.0-tts-tiny 8-bit Quantized (16GB–48GB Mac, Balancing Memory and Audio Quality)

```{code-cell}
!source .venv/bin/activate && python -m mlx_audio.tts.generate \
  --model mlx-community/Ming-3.0-tts-tiny-8bit \
  --text "The evening breeze moved through the pine trees and turned the clouds gold." \
  --voice US_Emma \
  --output_path outputs \
  --file_prefix tts_tiny_8bit
```

#### Option C: Ming-3.0-tts-tiny 4-bit Quantized (16GB Memory-Constrained Devices, Multilingual Example)

```{code-cell}
!source .venv/bin/activate && python -m mlx_audio.tts.generate \
  --model mlx-community/Ming-3.0-tts-tiny-4bit \
  --text "傍晚的风从山口吹过来，远处的云慢慢染成了金色。" \
  --voice 灵小柔 \
  --output_path outputs \
  --file_prefix tts_tiny_4bit
```

#### Option D: Ming-3.0-tts-0.5B BF16 Lightweight (Lowest Memory Footprint, No Multi-Speaker Podcast)

```{code-cell}
!source .venv/bin/activate && python -m mlx_audio.tts.generate \
  --model mlx-community/Ming-3.0-tts-0.5B-bf16 \
  --text "The evening breeze moved through the pine trees and turned the clouds gold." \
  --voice US_Emma \
  --output_path outputs \
  --file_prefix tts_05b_bf16
```

Typical output (Option B):

```text
Text: The evening breeze moved through the pine trees and turned the clouds gold.
Voice: US_Emma
Speed: 1.0x
Language: en
Audio successfully generated and saving as: outputs/tts_tiny_8bit_000.wav
```

+++

### Step 3: Verify Main Features (Python SDK & Local HTTP Server)

The examples below use `mlx-community/Ming-3.0-tts-tiny-8bit` (swap in `-bf16` or `-4bit` based on available memory) to test preset voices, zero-shot voice cloning, natural-language style control, multi-speaker podcast synthesis, and the OpenAI-compatible HTTP endpoint. If you use `Ming-3.0-tts-0.5B-bf16`, preset voices, paralinguistic tags (`[Sigh]`, `[Laughter]`), and cloning from `ref_audio` + `ref_text` are supported, while dialect control and two-speaker podcast mode are `tiny`-only.

#### Step 3.1: Preset Voices and Built-In Voice Categories

Built-in voices (`ip` task, without binding a reference speaker embedding and forbidding `ref_audio`) fall into four groups (full list in the upstream [instructions.md](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/cookbooks/instructions.md)):

- English voices: `US_Emma`, `US_James`, `UK_George`, `UK_Charlotte`, `US_Stella`.
- Standard Chinese voices (33): e.g., female `灵小柔`, `灵小安`, `灵小萌`, `灵朵儿`, `灵小棠`, `灵小芸`; male `灵楷`, `灵小锋`, `灵小川`, `灵宇`, `灵朗`, `悟空`, `皮六`.
- Character voices (8): e.g., `康熙王朝_康熙`, `西游记_唐僧`, `水浒传_武松`, `雍正王朝_雍正`.
- Emotion-suffixed Chinese voices (49 base voices, 200+ `<name>_<emotion>` variants): suffixes cover `高兴` (happy), `悲伤` (sad), `生气` (angry), `惊讶` (surprised), `恐惧` (fearful), `厌恶` (disgusted), and `中性` (neutral), such as `灵惜梦_高兴`, `灵晓声_悲伤`, `灵阅川_生气`, `灵妙音_惊讶`, `灵心恬_中性`.

Load the model, test English presets alongside a Mandarin Chinese preset, and verify sample rate and duration with `soundfile`:

```{code-cell}
from pathlib import Path
import numpy as np
import soundfile as sf
from mlx_audio.tts import load
from mlx_audio.audio_io import write

MODEL_ID = "mlx-community/Ming-3.0-tts-tiny-8bit"
OUT_DIR = Path("outputs/ming_tts_verify")
OUT_DIR.mkdir(parents=True, exist_ok=True)

model = load(MODEL_ID, strict=True)

cases = [
    ("en_us_emma.wav", "The evening breeze moved through the pine trees and turned the clouds gold.", "US_Emma"),
    ("en_uk_george.wav", "All tests passed smoothly, and the local voice service is ready to share!", "UK_George"),
    ("en_uk_charlotte.wav", "Welcome everyone. Today we will walk through running speech synthesis locally on a Mac.", "UK_Charlotte"),
    ("zh_lingxiaorou.wav", "傍晚的风从山口吹过来，远处的云慢慢染成了金色。", "灵小柔"),
]

for filename, text, voice in cases:
    result = next(model.generate(text, voice=voice, seed=42))
    out_path = OUT_DIR / filename
    write(str(out_path), result.audio, result.sample_rate)
    data, sr = sf.read(out_path)
    rms = float(np.sqrt(np.mean(np.square(data))))
    duration_s = len(data) / sr
    print(f"file={out_path} | sample_rate={sr} | duration_s={duration_s:.2f} | rms={rms:.4f}")
```

Measured output:

```text
file=outputs/ming_tts_verify/en_us_emma.wav | sample_rate=44100 | duration_s=4.32 | rms=0.0721
file=outputs/ming_tts_verify/en_uk_george.wav | sample_rate=44100 | duration_s=5.20 | rms=0.0725
file=outputs/ming_tts_verify/en_uk_charlotte.wav | sample_rate=44100 | duration_s=5.60 | rms=0.0583
file=outputs/ming_tts_verify/zh_lingxiaorou.wav | sample_rate=44100 | duration_s=4.48 | rms=0.0723
```

Built-in voice previews (playable inline in JupyterLab / nbviewer, or click the `.mp3` links on GitHub):

| Voice & Category | Preview & File |
| :--- | :--- |
| English female (`US_Emma`, US accent, 193.4 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-preset-us-emma.mp3"></audio><br>[en-preset-us-emma.mp3](../../../resources/assets/ming-3.0-tts/en-preset-us-emma.mp3) |
| English male (`UK_George`, UK accent, 103.3 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-preset-uk-george.mp3"></audio><br>[en-preset-uk-george.mp3](../../../resources/assets/ming-3.0-tts/en-preset-uk-george.mp3) |
| English female (`UK_Charlotte`, UK accent, 199.6 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-preset-uk-charlotte.mp3"></audio><br>[en-preset-uk-charlotte.mp3](../../../resources/assets/ming-3.0-tts/en-preset-uk-charlotte.mp3) |
| Multilingual preset — Mandarin Chinese female (`灵小柔`) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/preset-zh-lingxiaorou.mp3"></audio><br>[preset-zh-lingxiaorou.mp3](../../../resources/assets/ming-3.0-tts/preset-zh-lingxiaorou.mp3) |

#### Step 3.2: Voice Cloning, Paralinguistic Tags, and Style Control

When loading reference audio, `mlx-audio` accepts WAV, MP3, FLAC, OGG, and any format decodable by `ffmpeg`. Stereo input is mixed to mono and resampled automatically to 44.1 kHz (for AudioVAE) and 16 kHz (for CAMPPlus). You can also pass a 44.1 kHz `mx.array` / NumPy array or a precomputed 192-D `spk_emb`.

To extract a clean 5–8 second dry vocal clip from a local video using `ffmpeg` (trim trailing silence and write an accurate `ref_text`):

```bash
ffmpeg -y -i input.mp4 -ss 00:00:05 -t 6 -vn -ac 1 -ar 44100 outputs/ming_tts_verify/ref_clip.wav
```

Each task enforces strict mutual-exclusion rules on reference audio, reference transcript, and control arguments:

| Task (`task`) | Reference Audio (`ref_audio` / `spk_emb`) | Reference Transcript (`ref_text`) | Control Arguments & Allowed Values |
| :--- | :--- | :--- | :--- |
| `ip` (default) | Forbidden | Forbidden | `voice` (built-in voice name) |
| `seed` / `clone` | Required | Required (must match audio) | `lang_code="en"` or `"zh"` (supports cross-lingual cloning) |
| `multilingual` | Required | Required | `lang_code`: `de`, `es`, `fr`, `ko`, `ja` |
| `paralinguistic` | Required on `tiny`; optional on `0.5B` | Required on `tiny` | `lang_code="en"` / `"zh"` + 14 inline paralinguistic tags |
| `emotion` | Required | Forbidden | `emotion`: `happy`, `sad`, `angry`, `neutral`, `surprised`, `fearful`, `disgusted` |
| `dialect` | Required | Forbidden | `dialect`: `cantonese`, `sichuanese` (Chinese dialects) |
| `basic` | Required | Forbidden | Must pass all three: `speed` (`慢速/中速/快速`), `pitch` (`低/中/高`), `volume` (`低/中/高`) |
| `voice_design` | Forbidden | Forbidden | `style` (voice description; Chinese descriptors give the most consistent vocal-tract control even when synthesizing English `text`) |
| `freeform` | Optional on `tiny`; omitted by default | Forbidden | `instruct` (English or Chinese natural-language style instruction) |
| `podcast` (`tiny` only) | Required equal-length list (≥ 2 speakers) | Required equal-length list | Each script line begins with `speaker_1:`, `speaker_2:` |

Supported inline paralinguistic tags (14 total; case-sensitive, brackets required, insertable anywhere in English or Chinese text):

`[Breathing]`, `[Cough]`, `[Sigh]`, `[Laughter]`, `[Uhm]`, `[Surprise-ah]`, `[Surprise-oh]`, `[Dissatisfaction-hnn]`, `[Confirmation-en]`, `[Question-ei]`, `[Question-ah]`, `[Question-en]`, `[Question-oh]`, `[Question-huh]`

The cell below demonstrates English voice cloning, paralinguistic tags, emotion and prosody control, `voice_design`, `freeform`, and a multilingual Cantonese dialect example (replace `ref_wav` and `ref_text` with your own reference clip and transcript as needed):

```{code-cell}
ref_wav = str(OUT_DIR / "en_us_emma.wav")
ref_text = "The evening breeze moved through the pine trees and turned the clouds gold."

# 1. Zero-shot voice cloning (seed / clone; supports same-language or cross-lingual lang_code="en"/"zh")
res_clone = next(model.generate(
    "We are planning to pick strawberries out in the valley this weekend and grab a pour-over coffee on the way home.",
    ref_audio=ref_wav,
    ref_text=ref_text,
    lang_code="en",
    seed=42,
))
write(str(OUT_DIR / "en_clone.wav"), res_clone.audio, res_clone.sample_rate)

# 2. Inline paralinguistic tags (paralinguistic; tiny requires ref_audio and ref_text)
res_para = next(model.generate(
    "[Sigh] My legs are tired from walking around the morning market, [Laughter] but finding fresh cinnamon rolls right out of the oven made it completely worth it.",
    task="paralinguistic",
    ref_audio=ref_wav,
    ref_text=ref_text,
    lang_code="en",
    seed=42,
))
write(str(OUT_DIR / "en_paralinguistic.wav"), res_para.audio, res_para.sample_rate)

# 3. Emotion control (emotion; do not pass ref_text)
res_emotion = next(model.generate(
    "Good news! The gardenia on the balcony finally opened its very first bloom this morning!",
    ref_audio=ref_wav,
    emotion="happy",
    seed=42,
))
write(str(OUT_DIR / "en_emotion_happy.wav"), res_emotion.audio, res_emotion.sample_rate)

# 4. Speed / pitch / volume control (basic; must pass all three, do not pass ref_text)
res_basic = next(model.generate(
    "Grab an umbrella quickly! The blanket we just hung out on the balcony is about to get soaked by the thunderstorm!",
    task="basic",
    ref_audio=ref_wav,
    speed="快速",
    pitch="中",
    volume="高",
    seed=42,
))
write(str(OUT_DIR / "en_basic_fast.wav"), res_basic.audio, res_basic.sample_rate)

# 5. Voice design from text description (voice_design; no ref_audio)
res_design = next(model.generate(
    "In the quiet of late autumn, thin mist lifts slowly across the valley as the pine forest wakes in the first sunlight.",
    style="成熟沉稳的英文男性纪录片旁白，吐字清晰，节奏舒缓，语气理性而有厚度。",
    cfg_scale=1.8,
    ddpm_steps=20,
    temperature=0.2,
    sigma=0.2,
    max_tokens=220,
    seed=108,
))
write(str(OUT_DIR / "en_voice_design_narrator.wav"), res_design.audio, res_design.sample_rate)

# 6. Free-text style control (freeform)
res_freeform = next(model.generate(
    "Today feels like a clear and quiet morning by the harbor.",
    instruct="A calm young woman speaking clear English at a steady pace.",
    seed=42,
))
write(str(OUT_DIR / "en_freeform.wav"), res_freeform.audio, res_freeform.sample_rate)

# 7. Multilingual Chinese dialect control (dialect; do not pass ref_text)
res_dialect = next(model.generate(
    "今日天气几好，我哋食完饭一齐去海边行下啦。",
    ref_audio=str(OUT_DIR / "zh_lingxiaorou.wav"),
    dialect="cantonese",
    seed=42,
))
write(str(OUT_DIR / "dialect_yue.wav"), res_dialect.audio, res_dialect.sample_rate)

for name in [
    "en_clone.wav",
    "en_paralinguistic.wav",
    "en_emotion_happy.wav",
    "en_basic_fast.wav",
    "en_voice_design_narrator.wav",
    "en_freeform.wav",
    "dialect_yue.wav",
]:
    data, sr = sf.read(OUT_DIR / name)
    print(f"file={name} | sample_rate={sr} | duration_s={len(data) / sr:.2f}")
```

Measured output:

```text
file=en_clone.wav | sample_rate=44100 | duration_s=5.28
file=en_paralinguistic.wav | sample_rate=44100 | duration_s=7.84
file=en_emotion_happy.wav | sample_rate=44100 | duration_s=5.12
file=en_basic_fast.wav | sample_rate=44100 | duration_s=5.28
file=en_voice_design_narrator.wav | sample_rate=44100 | duration_s=8.88
file=en_freeform.wav | sample_rate=44100 | duration_s=3.04
file=dialect_yue.wav | sample_rate=44100 | duration_s=4.48
```

Voice cloning, paralinguistic, emotion, voice-design, and multilingual previews:

| Feature | Preview & File |
| :--- | :--- |
| Zero-shot voice cloning (English: strawberry picking & pour-over coffee) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-clone.mp3"></audio><br>[en-clone.mp3](../../../resources/assets/ming-3.0-tts/en-clone.mp3) |
| Paralinguistic tags (`[Sigh]` / `[Laughter]`: morning market & cinnamon rolls) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-paralinguistic.mp3"></audio><br>[en-paralinguistic.mp3](../../../resources/assets/ming-3.0-tts/en-paralinguistic.mp3) |
| Emotion control (`emotion="happy"`: balcony gardenia bloom) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-emotion-happy.mp3"></audio><br>[en-emotion-happy.mp3](../../../resources/assets/ming-3.0-tts/en-emotion-happy.mp3) |
| Voice design (calm male English documentary narrator, 103.3 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-voice-design-narrator.mp3"></audio><br>[en-voice-design-narrator.mp3](../../../resources/assets/ming-3.0-tts/en-voice-design-narrator.mp3) |
| Multilingual dialect control (Cantonese: walk by the sea after dinner) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/dialect-cantonese.mp3"></audio><br>[dialect-cantonese.mp3](../../../resources/assets/ming-3.0-tts/dialect-cantonese.mp3) |

##### Multilingual & Wide-Timbre Real-Human Cloning (Verified CC0 / Public Domain References)

To test `Ming-3.0-tts-tiny` across genders, ages, pitch registers, and languages, the samples below use real human recordings from Wikimedia Commons whose licenses were verified via the Commons API as `CC0 1.0` or `Public Domain` (including LibriVox). They span 9 distinct timbres from a 107 Hz German bass to a 231 Hz bright German female voice—plus a speaker born in 1933—across 7 languages (English, German, Mandarin, Spanish, French, Catalan, and Japanese).

For same-language German, Spanish, French, or Japanese output, pass `task="multilingual"` with `lang_code` (`de`, `es`, `fr`, `ja`); for English, Chinese, or cross-lingual cloning into English/Chinese, pass `task="seed"` with `lang_code` (`en` / `zh`). Recommended settings are `cfg_scale=1.8`, `ddpm_steps=20`, `temperature=0.25`, `sigma=0.20`, trimming reference clips on clean sentence boundaries without trailing silence:

```{code-cell}
import urllib.request

def get_cc0_ref(asset_name: str) -> str:
    for candidate in (
        Path("../../../resources/assets/ming-3.0-tts") / asset_name,
        Path("resources/assets/ming-3.0-tts") / asset_name,
    ):
        if candidate.exists():
            return str(candidate)
    dst = OUT_DIR / asset_name
    if not dst.exists():
        url = f"https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/{asset_name}"
        urllib.request.urlretrieve(url, dst)
    return str(dst)

# Example: Mandarin male reference (CC0 1.0) cloned cross-lingually into English, plus German bass cloned in German
ref_zh_edmund = get_cc0_ref("cc0-ref-zh-edmund.mp3")
ref_zh_text = "你好，我叫杨毅恒，我是一名电影导演。"

res_zh_en = next(model.generate(
    "Late autumn evenings in the valley feel wonderfully quiet, with crisp pine air drifting down the stone steps.",
    task="seed",
    ref_audio=ref_zh_edmund,
    ref_text=ref_zh_text,
    lang_code="en",
    cfg_scale=1.8,
    ddpm_steps=20,
    temperature=0.25,
    sigma=0.20,
    seed=42,
))
write(str(OUT_DIR / "clone_zh_edmund_en.wav"), res_zh_en.audio, res_zh_en.sample_rate)

ref_de_bass = get_cc0_ref("cc0-ref-de-bass.mp3")
ref_de_text = "Abschiedskomplimente der Chineser, von Georg Christoph Lichtenberg."

res_de_de = next(model.generate(
    "Im Herbst färben sich die Ahornblätter am Waldrand tiefrot und golden.",
    task="multilingual",
    ref_audio=ref_de_bass,
    ref_text=ref_de_text,
    lang_code="de",
    cfg_scale=1.8,
    ddpm_steps=20,
    temperature=0.25,
    sigma=0.20,
    seed=42,
))
write(str(OUT_DIR / "clone_de_bass_de.wav"), res_de_de.audio, res_de_de.sample_rate)
```

Side-by-side reference and cloned outputs across 9 voices (ordered from lowest to highest reference F0):

| Voice Timbre & Reference F0 | Reference Audio (CC0 / PD) | Cloned Output (Same / Cross-Lingual) | Task & Target Language |
| :--- | :--- | :--- | :--- |
| Deep German bass male (107 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-de-bass.mp3"></audio><br>[cc0-ref-de-bass.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-de-bass.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-de-bass-de.mp3"></audio><br>[cc0-clone-de-bass-de.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-de-bass-de.mp3)<br><audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-de-bass-zh.mp3"></audio><br>[cc0-clone-de-bass-zh.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-de-bass-zh.mp3) | Top: `multilingual` German (107 Hz)<br>Bottom: `seed` cross-lingual Chinese (101 Hz) |
| Warm Mandarin male (116 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-zh-edmund.mp3"></audio><br>[cc0-ref-zh-edmund.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-zh-edmund.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-zh-edmund-en.mp3"></audio><br>[cc0-clone-zh-edmund-en.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-zh-edmund-en.mp3) | `seed` cross-lingual English (131 Hz) |
| Resonant Spanish baritone narrator (121 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-es-deep.mp3"></audio><br>[cc0-ref-es-deep.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-es-deep.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-es-deep-es.mp3"></audio><br>[cc0-clone-es-deep-es.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-es-deep-es.mp3) | `multilingual` Spanish (122 Hz) |
| Clear mid-register French male (136 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-fr-benoit.mp3"></audio><br>[cc0-ref-fr-benoit.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-fr-benoit.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-fr-benoit-fr.mp3"></audio><br>[cc0-clone-fr-benoit-fr.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-fr-benoit-fr.mp3) | `multilingual` French (142 Hz) |
| Elderly raspy male (born 1933, Catalan) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-ca-elder.mp3"></audio><br>[cc0-ref-ca-elder.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-ca-elder.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-ca-elder-zh.mp3"></audio><br>[cc0-clone-ca-elder-zh.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-ca-elder-zh.mp3) | `seed` cross-lingual Chinese (retains elderly rasp) |
| Soft, calm Japanese female (195 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-ja-udhr-female.mp3"></audio><br>[cc0-ref-ja-udhr-female.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-ja-udhr-female.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-ja-udhr-ja.mp3"></audio><br>[cc0-clone-ja-udhr-ja.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-ja-udhr-ja.mp3)<br><audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-ja-udhr-zh.mp3"></audio><br>[cc0-clone-ja-udhr-zh.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-ja-udhr-zh.mp3) | Top: `multilingual` Japanese (192 Hz)<br>Bottom: `seed` cross-lingual Chinese (207 Hz) |
| Bright young English voice (220 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-en-nicky.mp3"></audio><br>[cc0-ref-en-nicky.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-en-nicky.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-en-nicky-zh.mp3"></audio><br>[cc0-clone-en-nicky-zh.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-en-nicky-zh.mp3) | `seed` cross-lingual Chinese (232 Hz) |
| Expressive English storybook female (220 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-en-pooh.mp3"></audio><br>[cc0-ref-en-pooh.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-en-pooh.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-en-pooh-zh.mp3"></audio><br>[cc0-clone-en-pooh-zh.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-en-pooh-zh.mp3) | `seed` cross-lingual Chinese (216 Hz) |
| Crisp high-register German female (231 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-ref-de-rebekka.mp3"></audio><br>[cc0-ref-de-rebekka.mp3](../../../resources/assets/ming-3.0-tts/cc0-ref-de-rebekka.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/cc0-clone-de-rebekka-de.mp3"></audio><br>[cc0-clone-de-rebekka-de.mp3](../../../resources/assets/ming-3.0-tts/cc0-clone-de-rebekka-de.mp3) | `multilingual` German (256 Hz) |

Source and license attribution for all 9 reference clips (free for redistribution and reproduction):

- `cc0-ref-de-bass.mp3`: Public Domain (LibriVox), source [File:LibriVox - Lichtenberg Abschieds Complimente der Chineser.ogg](https://commons.wikimedia.org/wiki/File:LibriVox_-_Lichtenberg_Abschieds_Complimente_der_Chineser.ogg)
- `cc0-ref-zh-edmund.mp3`: CC0 1.0, source [File:Edmund Yeo - voice - ch 150127 1828.wav](https://commons.wikimedia.org/wiki/File:Edmund_Yeo_-_voice_-_ch_150127_1828.wav)
- `cc0-ref-es-deep.mp3`: CC0 1.0, source [File:Intro Gran Colombia spanish article.wav](https://commons.wikimedia.org/wiki/File:Intro_Gran_Colombia_spanish_article.wav)
- `cc0-ref-fr-benoit.mp3`: CC0 1.0, source [File:Voix de Benoît Prieur.ogg](https://commons.wikimedia.org/wiki/File:Voix_de_Beno%C3%AEt_Prieur.ogg)
- `cc0-ref-ca-elder.mp3`: CC0 1.0, source [File:ArturBlascoGiné(veu).ogg](https://commons.wikimedia.org/wiki/File:ArturBlascoGin%C3%A9%28veu%29.ogg)
- `cc0-ref-ja-udhr-female.mp3`: Public Domain, source [File:Universal Declaration of Human Rights-jpn-Art1.ogg](https://commons.wikimedia.org/wiki/File:Universal_Declaration_of_Human_Rights-jpn-Art1.ogg)
- `cc0-ref-en-nicky.mp3`: CC0 1.0, source [File:Nicky Case Words.wav](https://commons.wikimedia.org/wiki/File:Nicky_Case_Words.wav)
- `cc0-ref-en-pooh.mp3`: Public Domain (LibriVox), source [File:LibriVox - Winnie-the-Pooh (1926) 01.mp3](https://commons.wikimedia.org/wiki/File:LibriVox_-_Winnie-the-Pooh_%281926%29_01.mp3)
- `cc0-ref-de-rebekka.mp3`: CC0 1.0, source [File:Rebekka Reinhard - voice - de.flac](https://commons.wikimedia.org/wiki/File:Rebekka_Reinhard_-_voice_-_de.flac)

#### Step 3.3: Two-Speaker Podcast Dialogue (`Ming-3.0-tts-tiny` Only)

Generate a second reference speaker (`UK_George`), then synthesize a 6-turn English podcast debating how well-done a fried egg should be (runny yolk vs. crispy fully-set edges) with `task="podcast"`. Prefix each line with `speaker_1:` or `speaker_2:` in the same order as `ref_audio` and `ref_text`:

```{code-cell}
ref_wav_2 = str(OUT_DIR / "en_uk_george_ref.wav")
ref_text_2 = "Making a warm cup of tea on a cool morning is my favorite way to start the day."
res_spk2 = next(model.generate(ref_text_2, voice="UK_George", seed=42))
write(ref_wav_2, res_spk2.audio, res_spk2.sample_rate)

podcast_script = (
    " speaker_1:How do you usually like your fried eggs in the morning?\n"
    " speaker_2:Definitely fully set, with crispy golden lace around the edges and a firm yolk.\n"
    " speaker_1:Oh, a runny yolk is the best part! Break it right over hot buttered toast and it makes its own sauce.\n"
    " speaker_2:True, though if the white is still slightly glossy it always makes me nervous.\n"
    " speaker_1:Try adding a spoonful of water to the pan and covering it with a lid for twenty seconds. The white sets completely while the yolk stays jammy.\n"
    " speaker_2:That actually sounds smart. I will give it a try tomorrow morning and see if you convert me.\n"
)

res_podcast = next(model.generate(
    podcast_script,
    task="podcast",
    ref_audio=[ref_wav, ref_wav_2],
    ref_text=[ref_text, ref_text_2],
    lang_code="en",
    cfg_scale=1.8,
    ddpm_steps=20,
    temperature=0.2,
    max_tokens=750,
    seed=108,
))
write(str(OUT_DIR / "en_podcast_duo.wav"), res_podcast.audio, res_podcast.sample_rate)
data, sr = sf.read(OUT_DIR / "en_podcast_duo.wav")
print(f"file=en_podcast_duo.wav | sample_rate={sr} | duration_s={len(data) / sr:.2f}")
```

Measured output:

```text
file=en_podcast_duo.wav | sample_rate=44100 | duration_s=28.24
```

Two-speaker podcast preview (`US_Emma` + `UK_George`, 6-turn English conversation debating fried egg doneness):

<audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-podcast-duo.mp3"></audio> · [en-podcast-duo.mp3](../../../resources/assets/ming-3.0-tts/en-podcast-duo.mp3)

#### Step 3.4: Launch a Local OpenAI-Compatible HTTP Server

`mlx_audio.server` runs in the foreground and loads models on demand according to the `model` field in each request. Start it in a separate terminal:

```bash
source .venv/bin/activate
python -m mlx_audio.server --host 127.0.0.1 --port 8000
```

Send a request to `POST /v1/audio/speech` (`response_format="wav"` returns lossless 44.1 kHz audio):

```{code-cell}
import requests
import soundfile as sf
from pathlib import Path

resp = requests.post(
    "http://127.0.0.1:8000/v1/audio/speech",
    json={
        "model": "mlx-community/Ming-3.0-tts-tiny-8bit",
        "input": "The local speech synthesis server is ready and returning lossless audio.",
        "voice": "US_Emma",
        "response_format": "wav",
        "seed": 42,
    },
    timeout=180,
)
resp.raise_for_status()

http_wav = Path("outputs/ming_tts_verify/http_speech.wav")
http_wav.write_bytes(resp.content)
data, sr = sf.read(http_wav)
print(f"status={resp.status_code} | bytes={len(resp.content)} | sample_rate={sr} | duration_s={len(data) / sr:.2f}")
```

Typical output:

```text
status=200 | bytes=388140 | sample_rate=44100 | duration_s=4.40
```

#### Step 3.5: Parameter Tuning and Removing Unnatural Metallic Artifacts

`Ming-3.0-tts` combines continuous-latent autoregressive prediction with DiT Flow Matching. Its defaults are `cfg_scale=2.0, temperature=0.0, sigma=0.25, ddpm_steps=10`. When `temperature=0.0`, the SDE noise term `sigma * sqrt(temperature) * sqrt(|dt|) * noise` is strictly zero, turning sampling into a deterministic ODE—stable by default, but restrained in cross-take variation and emotional range.

Different synthesis goals require adjusting `cfg_scale` and `temperature` in opposite directions:

| Target Style | Recommended Parameters | Practical Notes & Observed Limits |
| :--- | :--- | :--- |
| Everyday narration / steady reading | `cfg_scale=2.0, temperature=0.0, sigma=0.25, ddpm_steps=10` | Deterministic ODE, RTF ~0.53–0.60, balanced speed and stability |
| Expressive emotion / dramatic delivery | `cfg_scale=2.8~3.5, temperature=0.8~1.2, sigma=0.30~0.35, ddpm_steps=20~25` | Prefer `freeform` + `ref_audio` over the fixed 7-label `emotion` mode (`emotion` relies only on the static 192-D speaker vector); `cfg_scale >= 4.5` oversaturates into harsh high-frequency ringing |
| Soft whispers / breathy speech (removing metallic artifacts) | `BF16` + `cfg_scale=1.6~1.8, temperature=0.0~0.3, sigma=0.20, ddpm_steps=20` | Keep `cfg_scale` low so quiet breathy frames do not drift outside AudioVAE's normal acoustic distribution; insert ellipses (`...`) where you want slow pauses |

To add `[Breathing]` / `[Sigh]` / `[Laughter]` tags to a soft whisper or synthesize whispers in another language (Japanese, Korean, French, Mandarin), use a two-step workflow: first generate a clean, artifact-free soft whisper with `voice_design` at low guidance (`cfg_scale=1.8, temperature=0.0`), trim the final 0.35 s of silence, and pass that clip plus its transcript as `ref_audio` and `ref_text` into `task="paralinguistic"` or cross-lingual mode. Never feed audio synthesized at high `cfg_scale` (`>= 2.7`) back in as `ref_audio`, because subtle sharp noise around 8 kHz gets amplified across subsequent acoustic continuation steps and sounds distinctly metallic.

Quiet whispered audio can occasionally cause `stop_head` to miss the end of speech and leave trailing silence or hiss. Applying a light tail trim with a 0.35 s cosine fade-out keeps outputs clean:

```{code-cell}
import numpy as np
import soundfile as sf

def save_clean_whisper(path, audio, sr=44100, max_gap_s=1.8):
    wav = np.asarray(audio, dtype=np.float32).reshape(-1)
    win = int(sr * 0.1)
    nf = len(wav) // win
    if nf > 10:
        rms_arr = np.array([np.sqrt(np.mean(wav[i*win:(i+1)*win]**2)) for i in range(nf)])
        act = rms_arr > 0.004
        speech_seen = silent_run = 0
        cut = nf
        for i, is_active in enumerate(act):
            if is_active:
                speech_seen += 1
                silent_run = 0
            elif speech_seen >= 20:
                silent_run += 1
                if silent_run >= int(max_gap_s / 0.1):
                    cut = i - silent_run + 4
                    break
        last_act = np.where(act[:cut])[0]
        if len(last_act) > 0:
            wav = wav[:min(cut, int(last_act[-1]) + 5) * win]
    fade = min(int(sr * 0.35), len(wav) // 4)
    if fade > 0:
        wav[-fade:] *= 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, fade, dtype=np.float32)))
    sf.write(str(path), wav, sr)
    return len(wav) / sr

# 1. Generate a clean English female whisper at low cfg_scale as reference (BF16 preserves finer breath texture)
whisper_style = (
    "一位年轻女性在安静的图书馆里用很轻的英文耳语声说话，音量压低、带柔和气音、语速偏慢，"
    "避免打扰周围看书的人。"
)
master_text = "Shh... everyone in the library is reading quietly... let's keep our voices low... that botany field guide is on the third-floor shelf by the window..."
res_master = next(model.generate(
    master_text,
    style=whisper_style,
    cfg_scale=1.8,
    temperature=0.0,
    sigma=0.20,
    ddpm_steps=20,
    max_tokens=280,
    seed=42,
))
master_path = OUT_DIR / "en_whisper_master.wav"
dur_master = save_clean_whisper(master_path, res_master.audio, res_master.sample_rate)

# Trim trailing silence to form a tight reference clip for paralinguistic & cross-lingual whispers
d_m, sr_m = sf.read(master_path)
tight_ref = OUT_DIR / "en_whisper_master_tight.wav"
sf.write(str(tight_ref), d_m[:-int(0.35 * sr_m)], sr_m)

# 2. Soft English whisper + paralinguistic tags (quiet used bookstore)
res_breath = next(model.generate(
    "[Breathing] Keep your voice down... [Sigh] we finally found this tucked-away used bookstore in the alley... listen to the rain tapping on the window...",
    task="paralinguistic",
    ref_audio=str(tight_ref),
    ref_text=master_text,
    lang_code="en",
    cfg_scale=1.8,
    temperature=0.25,
    sigma=0.20,
    ddpm_steps=20,
    max_tokens=300,
    seed=108,
))
dur_breath = save_clean_whisper(OUT_DIR / "en_whisper_para_breath.wav", res_breath.audio, res_breath.sample_rate)

# 3. Soft English male museum gallery whisper
male_style = "一位年轻男性在安静的美术馆展厅里用很轻的英文耳语声说话，音量压低、带柔和气音、语速偏慢。"
res_male = next(model.generate(
    "Look closely at the brushstrokes near the horizon... the painter layered soft blue right over warm ochre...",
    style=male_style,
    cfg_scale=1.6,
    temperature=0.0,
    sigma=0.20,
    ddpm_steps=20,
    max_tokens=260,
    seed=42,
))
dur_male = save_clean_whisper(OUT_DIR / "en_whisper_male.wav", res_male.audio, res_male.sample_rate)

print(f"master={dur_master:.2f}s | breath={dur_breath:.2f}s | male={dur_male:.2f}s")
```

Measured output (`Ming-3.0-tts-tiny-bf16`):

```text
master=9.10s | breath=7.60s | male=7.40s
```

Soft whisper and metallic-artifact comparison previews:

| Setting & Comparison | Preview & File |
| :--- | :--- |
| Before tuning: Japanese birdwatching whisper (`cfg=2.8, temp=0.9, steps=10`, noticeable metallic ring) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/whisper-demetal-before-v1.mp3"></audio><br>[whisper-demetal-before-v1.mp3](../../../resources/assets/ming-3.0-tts/whisper-demetal-before-v1.mp3) |
| After tuning: Japanese birdwatching whisper (`cfg=1.8, temp=0.25, steps=20`, metallic artifact removed) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/whisper-ja-v2.mp3"></audio><br>[whisper-ja-v2.mp3](../../../resources/assets/ming-3.0-tts/whisper-ja-v2.mp3) |
| English female whisper (reference clip, quiet library, `cfg=1.8, temp=0.0, steps=20`) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-whisper-female-v2.mp3"></audio><br>[en-whisper-female-v2.mp3](../../../resources/assets/ming-3.0-tts/en-whisper-female-v2.mp3) |
| English male museum gallery whisper (`cfg=1.6, temp=0.0, steps=20`) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-whisper-male-v2.mp3"></audio><br>[en-whisper-male-v2.mp3](../../../resources/assets/ming-3.0-tts/en-whisper-male-v2.mp3) |
| Quiet used-bookstore English whisper + paralinguistic tags (`[Breathing]` + `[Sigh]`) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-whisper-para-breath-v2.mp3"></audio><br>[en-whisper-para-breath-v2.mp3](../../../resources/assets/ming-3.0-tts/en-whisper-para-breath-v2.mp3) |
| English woodland squirrel whisper (`cfg=1.8, temp=0.25, steps=20`) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/whisper-en-nature-v2.mp3"></audio><br>[whisper-en-nature-v2.mp3](../../../resources/assets/ming-3.0-tts/whisper-en-nature-v2.mp3) |

+++

### Step 4: Throughput & Peak Memory Benchmarks

Benchmark all 4 profiles in isolated subprocesses using the same English text prompt (`US_Emma`) to measure load time, warm synthesis time (1 warmup + mean of 3 runs), audio duration, Real-Time Factor (`RTF = generation_time_s / audio_duration_s`, where `< 1.0` is faster than real time), and peak MLX memory (GiB):

```{code-cell}
import subprocess
import sys

TEST_MODELS = [
    "mlx-community/Ming-3.0-tts-tiny-bf16",
    "mlx-community/Ming-3.0-tts-tiny-8bit",
    "mlx-community/Ming-3.0-tts-tiny-4bit",
    "mlx-community/Ming-3.0-tts-0.5B-bf16",
]

BENCH_SNIPPET = r'''
import sys, time
import mlx.core as mx
import numpy as np
from mlx_audio.tts.utils import load_model

repo = sys.argv[1]
prompt = "The evening breeze moved through the pine trees, turning the clouds gold as the harbor lights came on one by one."

mx.reset_peak_memory()
t0 = time.perf_counter()
model = load_model(repo)
load_s = time.perf_counter() - t0

# Warm up once to exclude first-compile latency
_ = list(model.generate(text="Warmup test.", voice="US_Emma"))
mx.synchronize()

runs = []
for _ in range(3):
    t1 = time.perf_counter()
    res = list(model.generate(text=prompt, voice="US_Emma"))[0]
    mx.synchronize()
    gen_s = time.perf_counter() - t1
    wav = np.asarray(res.audio, dtype=np.float32)
    audio_s = len(wav) / res.sample_rate
    runs.append((gen_s, audio_s, gen_s / audio_s))

peak_gib = mx.get_peak_memory() / (1024 ** 3)
avg_gen = sum(r[0] for r in runs) / len(runs)
avg_aud = sum(r[1] for r in runs) / len(runs)
avg_rtf = sum(r[2] for r in runs) / len(runs)
print(
    f"model={repo} | load_s={load_s:.2f} | gen_s={avg_gen:.2f} | "
    f"audio_s={avg_aud:.2f} | rtf={avg_rtf:.3f} | peak_mem_gib={peak_gib:.2f}"
)
'''

for repo in TEST_MODELS:
    subprocess.run([sys.executable, "-c", BENCH_SNIPPET, repo], check=True)
```

Measured output (Apple M5 Pro / 48 GB unified memory, `Python 3.12.14`, `mlx 0.32.5`, `mlx-audio 0.6.11`):

```text
model=mlx-community/Ming-3.0-tts-tiny-bf16 | load_s=3.20 | gen_s=4.27 | audio_s=6.91 | rtf=0.618 | peak_mem_gib=17.08
model=mlx-community/Ming-3.0-tts-tiny-8bit | load_s=1.99 | gen_s=4.13 | audio_s=6.88 | rtf=0.600 | peak_mem_gib=10.19
model=mlx-community/Ming-3.0-tts-tiny-4bit | load_s=1.75 | gen_s=3.56 | audio_s=6.72 | rtf=0.530 | peak_mem_gib=6.49
model=mlx-community/Ming-3.0-tts-0.5B-bf16 | load_s=1.08 | gen_s=1.85 | audio_s=6.30 | rtf=0.294 | peak_mem_gib=3.04
```

Benchmark summary (Apple M5 Pro 48 GB, mean of 3 warm runs, 44.1 kHz output):

| Model & Precision | Disk Size | Load Time (s) | Generation Time (s) | Audio Duration (s) | RTF | Peak Memory (GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ming-3.0-tts-tiny BF16 | 17 GB | 3.20 | 4.27 | 6.91 | 0.618 | 17.08 |
| Ming-3.0-tts-tiny 8-bit | 9.9 GB | 1.99 | 4.13 | 6.88 | 0.600 | 10.19 |
| Ming-3.0-tts-tiny 4-bit | 6.2 GB | 1.75 | 3.56 | 6.72 | 0.530 | 6.49 |
| Ming-3.0-tts-0.5B BF16 | 2.8 GB | 1.08 | 1.85 | 6.30 | 0.294 | 3.04 |

+++

### Step 5: Advanced Voice Creation & Control Techniques

> [!TIP]
> For hardware-agnostic prosody control, prompt writing, paralinguistic tags, stable long-form synthesis, and Do's / Don'ts, see the dedicated usage guides: [Ming-3.0-tts-tiny (7.9B) Usage & Prompting Guide](../../model-usage/ming-3.0-tts-tiny/ming-3-0-tts-tiny.ipynb) and [Ming-3.0-tts-0.5B Usage & Prompting Guide](../../model-usage/ming-3.0-tts-0.5b/ming-3-0-tts-0-5b.ipynb).

Combining `Ming-3.0-tts-tiny`'s native MLX CAMPPlus speaker encoder (192-D vectors), the 7.9B MoE backbone's natural-language style control, and AudioVAE's acoustic continuation opens up four voice-creation workflows. For non-human or heavily stylized textures outside a neural human-voice model's range (such as metallic robots, vintage narrowband radio, or pitch-shifted forest sprites), you can generate a base voice, apply `ffmpeg` DSP effects, and feed the processed clip back into `task="seed"` to fix and reuse that texture on new lines.

| Goal | Recommended Workflow | Vocal Behavior |
| :--- | :--- | :--- |
| Shift acting style on the same voice (energetic animated, cool villainess, playful breathy) | Preset reference `spk_emb` (no `ref_text`) + `task="freeform"` or `emotion`/`basic` | Preserves recognizable voice identity while changing emotion, breathiness, pacing, and delivery; age and gender stay stable |
| Blend multiple voices without fine-tuning | Norm-preserving linear interpolation between two 192-D `spk_emb` vectors + `task="freeform"` | Smoothly transitions gender or vocal texture along a slider, or creates a hybrid character voice |
| Create and save a brand-new cross-age or cross-gender voice | Omit `spk_emb`, design the voice from text via `task="voice_design"`, then save extracted `spk_emb` as `.npy` | Breaks free of any reference speaker's pitch or age (tested 76.4 Hz to 484.6 Hz in English); once saved, reusable like an official preset |
| Extend vocal range with DSP post-processing and fix the voice | Generate base voice → apply `ffmpeg` DSP (flanger / narrowband / pitch shift) → clone via `task="seed"` with `(ref_audio, ref_text)` | Transfers the DSP texture directly onto arbitrary new lines via AudioVAE continuation without re-running `ffmpeg` |

#### Step 5.1: Changing Persona & Delivery on a Preset Voice (`spk_emb` + `freeform`, without `ref_text`)

To keep a built-in speaker's core timbre (such as `US_Emma`, `UK_George`, or `US_James`) while dramatically changing tone or acting style, generate a neutral reference clip, pass only `ref_audio` / `spk_emb` (**without `ref_text`**, so AudioVAE does not carry over the reference clip's original pacing and emotion), and describe the desired style in `task="freeform"`.

On `US_Emma` (baseline median F0 193.4 Hz), keeping the same speaker vector lets the voice shift reliably across a high-energy animated persona (279.1 Hz), a cool composed villainess (225.0 Hz), and a soft playful voice with `[Sigh]` (227.9 Hz).

```{code-cell}
from pathlib import Path
from mlx_audio.tts.utils import load_model
from mlx_audio.audio_io import write

tts = load_model("mlx-community/Ming-3.0-tts-tiny-8bit")
OUT_ADV = Path("outputs/ming_tts_advanced")
OUT_ADV.mkdir(parents=True, exist_ok=True)

# 1. Generate a neutral reference clip for the preset voice
anchor_text = "The evening breeze moved through the pine trees and turned the clouds gold."
anchor = next(tts.generate(text=anchor_text, task="ip", voice="US_Emma", cfg_scale=1.7, ddpm_steps=20, temperature=0.25, seed=42))
anchor_wav = OUT_ADV / "en_base_emma.wav"
write(str(anchor_wav), anchor.audio, anchor.sample_rate)

# 2. Same speaker vector + different freeform persona prompts (pass ref_audio only, omit ref_text)
personas = [
    (
        "en_morph_tsundere.wav",
        "Hmph! I wasn't waiting for you or anything, I just happened to buy an extra iced tea on the way. Take it if you want!",
        "Energetic animated young woman speaking with a bright high pitch, brisk pace, playfully defensive at first and slightly shy at the end.",
    ),
    (
        "en_morph_queen.wav",
        "Oh? With such modest tricks, you still dared to step into my courtyard? How delightfully naive.",
        "A cool, composed villainess speaking slowly in a deliberately lowered pitch with calm arrogance and a teasing rise at the end.",
    ),
    (
        "en_morph_playful.wav",
        "[Sigh] Why are you home so late today? I fell asleep waiting in the sunbeam by the window. Come make dinner already!",
        "A soft, playful, affectionate young voice with gentle breathiness and a warm upward lilt.",
    ),
]
for fname, line, style_desc in personas:
    res = next(tts.generate(
        text=line,
        task="freeform",
        ref_audio=str(anchor_wav),
        instruct=style_desc,
        cfg_scale=1.7,
        ddpm_steps=20,
        temperature=0.35,
        sigma=0.30,
        seed=42,
    ))
    write(str(OUT_ADV / fname), res.audio, res.sample_rate)
    print(f"saved {fname} | dur={res.audio_duration}")
```

Persona comparison previews (all sharing the same `US_Emma` speaker vector, synthesized on `Ming-3.0-tts-tiny-8bit`):

| Persona Adjustment | Preview & File |
| :--- | :--- |
| `US_Emma` vector + energetic animated persona (279.1 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-morph-tsundere.mp3"></audio><br>[en-morph-tsundere.mp3](../../../resources/assets/ming-3.0-tts/en-morph-tsundere.mp3) |
| `US_Emma` vector + cool composed villainess (225.0 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-morph-queen.mp3"></audio><br>[en-morph-queen.mp3](../../../resources/assets/ming-3.0-tts/en-morph-queen.mp3) |
| `US_Emma` vector + soft playful breathy voice with `[Sigh]` (227.9 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-morph-playful.mp3"></audio><br>[en-morph-playful.mp3](../../../resources/assets/ming-3.0-tts/en-morph-playful.mp3) |

#### Step 5.2: Advanced Usage: Blending Multiple Voices

CAMPPlus outputs a 192-D floating-point `spk_emb`. Interpolating two preset vectors while preserving L2 norm (`alpha * v1 + (1 - alpha) * v2`) lets you smoothly shift gender presentation or blend two speakers into a brand-new character voice without any fine-tuning.

Blending `US_Emma` (193.4 Hz) and `UK_George` (103.3 Hz) shifts smoothly from a soft bright female voice at `alpha=0.75` (211.0 Hz) into a warm light British male voice at `alpha=0.25` (92.4 Hz); blending `0.5 UK_George + 0.5 US_James` with a fireside storyteller prompt creates a weathered 97.7 Hz narrator.

```{code-cell}
import numpy as np
from mlx_audio.tts.models.lingv3_tts.speaker import SPEAKER_SUBPATH, SpeakerEncoder

# Extract 192-D speaker vectors using the native MLX CAMPPlus encoder bundled in the model directory
spk_enc = SpeakerEncoder(tts._speaker_path if hasattr(tts, "_speaker_path") else Path(tts.config.model_path) / SPEAKER_SUBPATH)

# Generate neutral reference clips for UK_George and US_James (reusing en_base_emma.wav above)
for vname, fname in [("UK_George", "en_base_george.wav"), ("US_James", "en_base_james.wav")]:
    r_base = next(tts.generate(text=anchor_text, task="ip", voice=vname, cfg_scale=1.7, ddpm_steps=20, temperature=0.25, seed=42))
    write(str(OUT_ADV / fname), r_base.audio, r_base.sample_rate)

emb_emma = spk_enc(str(OUT_ADV / "en_base_emma.wav"), 44100)
emb_george = spk_enc(str(OUT_ADV / "en_base_george.wav"), 44100)
emb_james = spk_enc(str(OUT_ADV / "en_base_james.wav"), 44100)

def l2_blend(e1, e2, alpha: float):
    v1 = np.asarray(e1, dtype=np.float32).reshape(-1)
    v2 = np.asarray(e2, dtype=np.float32).reshape(-1)
    v = alpha * v1 + (1.0 - alpha) * v2
    norm = np.linalg.norm(v)
    if norm > 1e-8:
        target_norm = alpha * np.linalg.norm(v1) + (1.0 - alpha) * np.linalg.norm(v2)
        v = v / norm * target_norm
    return v.tolist()

# 1. Continuous slider: US_Emma <-> UK_George (0.75 / 0.25)
slider_text = "At half past six, the smell of roasted chestnuts drifted down the block while sunset warmed the whole lane."
for alpha in (0.75, 0.25):
    res_s = next(tts.generate(
        text=slider_text,
        task="freeform",
        spk_emb=l2_blend(emb_emma, emb_george, alpha),
        instruct="Natural, steady, clear and warm English narration.",
        cfg_scale=1.7, ddpm_steps=20, temperature=0.25, sigma=0.25, seed=42,
    ))
    write(str(OUT_ADV / f"en_blend_slider_{int(alpha * 100)}.wav"), res_s.audio, res_s.sample_rate)

# 2. Cross-character hybrid: 0.5 UK_George + 0.5 US_James + fireside storyteller
res_story = next(tts.generate(
    text="Gather close, travelers! On a snow-swept night long ago, a lone watchman climbed the stone tower and lit the signal beacon!",
    task="freeform",
    spk_emb=l2_blend(emb_george, emb_james, 0.50),
    instruct="A weathered, slightly raspy fireside storyteller with dramatic cadence and expressive rises and falls.",
    cfg_scale=1.7, ddpm_steps=20, temperature=0.35, sigma=0.30, seed=42,
))
write(str(OUT_ADV / "en_blend_storyteller.wav"), res_story.audio, res_story.sample_rate)
```

Blended voice previews:

| Interpolation Ratio & Combination | Preview & File |
| :--- | :--- |
| Slider 75% `US_Emma` + 25% `UK_George` (warm bright female, 211.0 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-blend-slider-75.mp3"></audio><br>[en-blend-slider-75.mp3](../../../resources/assets/ming-3.0-tts/en-blend-slider-75.mp3) |
| Slider 25% `US_Emma` + 75% `UK_George` (light British male, 92.4 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-blend-slider-25.mp3"></audio><br>[en-blend-slider-25.mp3](../../../resources/assets/ming-3.0-tts/en-blend-slider-25.mp3) |
| Hybrid 50% `UK_George` + 50% `US_James` + fireside storyteller (97.7 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-blend-storyteller.mp3"></audio><br>[en-blend-storyteller.mp3](../../../resources/assets/ming-3.0-tts/en-blend-storyteller.mp3) |

#### Step 5.3: Advanced Usage: Creating and Saving a Custom Voice

Controlled tests show that when a `spk_emb` reference vector is supplied, vocal-tract age rarely changes fundamentally. To create a speaker of a very different age or gender—such as an elderly speaker or a young child far outside any preset speaker's pitch range—omit `spk_emb`, design a reference clip from scratch with `task="voice_design"`, extract its CAMPPlus vector to a `.npy` file, and reuse that saved vector on any new line. Because `voice_design` was trained primarily on Chinese style descriptions, pairing concise Chinese `style` descriptors with English `text` produces the widest vocal-tract shift (76.4 Hz elderly narrator to 484.6 Hz young child):

```{code-cell}
# 1. Design new English voices without a speaker-vector constraint (low temperature and bounded max_tokens avoid trailing drift)
res_elder = next(tts.generate(
    text="My dear children, after all these years, I can still picture the old oak tree standing by the village gate.",
    task="voice_design",
    style="八十多岁极度苍老的英文老年男性，嗓音沙哑干涩、声音微微颤抖、语速缓慢",
    cfg_scale=1.7, ddpm_steps=20, temperature=0.2, sigma=0.2, max_tokens=220, seed=42,
))
write(str(OUT_ADV / "en_design_elder.wav"), res_elder.audio, res_elder.sample_rate)

res_child = next(tts.generate(
    text="Look, look! That big cloud up in the sky looks just like a giant cotton candy! Let's go down the slide!",
    task="voice_design",
    style="四岁天真可爱的英文小朋友幼儿，音调很高、稚嫩清脆的童声",
    cfg_scale=1.7, ddpm_steps=20, temperature=0.2, sigma=0.2, max_tokens=220, seed=42,
))
write(str(OUT_ADV / "en_design_child.wav"), res_child.audio, res_child.sample_rate)

# 2. Extract and save the custom speaker vector for reuse
child_emb = spk_enc(str(OUT_ADV / "en_design_child.wav"), res_child.sample_rate)
np.save(OUT_ADV / "custom_en_child_spk.npy", np.asarray(child_emb, dtype=np.float32))

# 3. Reuse the saved custom voice with a new emotion prompt
reused = next(tts.generate(
    text="Yay, let's head out to the park right now!",
    task="freeform",
    spk_emb=np.load(OUT_ADV / "custom_en_child_spk.npy").tolist(),
    instruct="Cheerful, excited, and full of curiosity.",
    cfg_scale=1.7, ddpm_steps=20, temperature=0.25, seed=42,
))
write(str(OUT_ADV / "custom_en_child_reuse.wav"), reused.audio, reused.sample_rate)
```

Custom English voices created with `voice_design`:

| Created Voice & Measured F0 | Preview & File |
| :--- | :--- |
| Elderly male voice (median F0 76.4 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-design-elder.mp3"></audio><br>[en-design-elder.mp3](../../../resources/assets/ming-3.0-tts/en-design-elder.mp3) |
| Young child voice (median F0 484.6 Hz) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-design-child.mp3"></audio><br>[en-design-child.mp3](../../../resources/assets/ming-3.0-tts/en-design-child.mp3) |

#### Step 5.4: Advanced Usage: Extending Voice Range with Post-Processing and Fixing the Voice

For non-human or heavily stylized textures outside a neural human-voice model's range (such as a sci-fi metallic robot, a vintage narrowband radio announcer, or a pitch-shifted forest sprite), use a three-step workflow: generate a base voice → add the acoustic effect with `ffmpeg` DSP (and trim trailing silence) → pass the processed clip and its transcript as `(ref_audio, ref_text)` into `task="seed"`.

Because `task="seed"` encodes the reference audio directly into AudioVAE's acoustic latent context, the model carries metallic flanger resonance, narrowband AM radio filtering, and 1.28× pitch-shifted sprite timbre straight onto brand-new English lines—effectively fixing the processed clip as a reusable reference voice without running `ffmpeg` again:

```{code-cell}
import subprocess
import numpy as np
import soundfile as sf

def trim_tail(in_wav, out_wav, thresh=0.008):
    data, sr = sf.read(in_wav)
    if data.ndim > 1:
        data = data.mean(axis=1)
    idx = np.where(np.abs(data) > thresh)[0]
    if len(idx) > 0:
        data = data[: min(len(data), int(idx[-1]) + int(0.08 * sr))]
    sf.write(str(out_wav), data, sr)

# Example 1: Sci-fi metallic robot (flat monotone -> FFmpeg flanger/bandpass -> task="seed" cloning on new line)
rob_ref_text = "Weather station one reporting. Barometric pressure is steady, with light rain expected this evening."
r_rob_base = next(tts.generate(
    text=rob_ref_text,
    task="freeform",
    spk_emb=emb_george,
    instruct="Cold, emotionless, mechanical synthetic voice speaking with a flat monotone and robotic syllable rhythm.",
    cfg_scale=1.7, ddpm_steps=20, temperature=0.25, sigma=0.25, seed=42,
))
write(str(OUT_ADV / "en_dsp_robot_raw.wav"), r_rob_base.audio, r_rob_base.sample_rate)
subprocess.check_call([
    "ffmpeg", "-y", "-v", "error", "-i", str(OUT_ADV / "en_dsp_robot_raw.wav"),
    "-af", "highpass=f=220,lowpass=f=3600,flanger=delay=4:depth=2:speed=2.5:regen=45,aecho=0.8:0.88:18:0.45",
    str(OUT_ADV / "en_dsp_robot_ref.wav"),
])
trim_tail(OUT_ADV / "en_dsp_robot_ref.wav", OUT_ADV / "en_dsp_robot_ref_tight.wav")
r_rob_cloned = next(tts.generate(
    text="Greenhouse two reminder. Succulent soil moisture is low. Watering is advised tomorrow morning.",
    task="seed",
    lang_code="en",
    ref_audio=str(OUT_ADV / "en_dsp_robot_ref_tight.wav"),
    ref_text=rob_ref_text,
    cfg_scale=1.8, ddpm_steps=20, temperature=0.2, sigma=0.2, seed=42,
))
write(str(OUT_ADV / "en_dsp_robot_cloned.wav"), r_rob_cloned.audio, r_rob_cloned.sample_rate)

# Example 2: Vintage radio announcer (broadcaster voice -> FFmpeg narrowband compression -> task="seed" cloning)
rad_ref_text = "Good evening listeners, and welcome back to the coastal weather and harbor forecast."
r_rad_base = next(tts.generate(
    text=rad_ref_text,
    task="voice_design",
    style="沉稳清晰的老式英文电台新闻播音男声，咬字端正、语速适中",
    cfg_scale=1.7, ddpm_steps=20, temperature=0.2, sigma=0.2, seed=42,
))
write(str(OUT_ADV / "en_dsp_radio_raw.wav"), r_rad_base.audio, r_rad_base.sample_rate)
subprocess.check_call([
    "ffmpeg", "-y", "-v", "error", "-i", str(OUT_ADV / "en_dsp_radio_raw.wav"),
    "-af", "highpass=f=450,lowpass=f=2400,acompressor=threshold=-20dB:ratio=4,volume=1.3",
    str(OUT_ADV / "en_dsp_radio_ref.wav"),
])
trim_tail(OUT_ADV / "en_dsp_radio_ref.wav", OUT_ADV / "en_dsp_radio_ref_tight.wav")
r_rad_cloned = next(tts.generate(
    text="Tomorrow morning brings a light sea breeze and clear visibility along the entire shoreline.",
    task="seed",
    lang_code="en",
    ref_audio=str(OUT_ADV / "en_dsp_radio_ref_tight.wav"),
    ref_text=rad_ref_text,
    cfg_scale=1.8, ddpm_steps=20, temperature=0.2, sigma=0.2, seed=42,
))
write(str(OUT_ADV / "en_dsp_radio_cloned.wav"), r_rad_cloned.audio, r_rad_cloned.sample_rate)

# Example 3: Pitch-shifted forest sprite (bright female -> FFmpeg 1.28x pitch shift + trim -> task="seed" cloning)
elf_ref_text = "Look over there! There is a glowing acorn hidden right behind the oak hollow!"
r_elf_base = next(tts.generate(
    text=elf_ref_text,
    task="voice_design",
    style="活泼俏皮、清脆明亮的年轻英文女声，语调灵动欢快",
    cfg_scale=1.7, ddpm_steps=20, temperature=0.2, sigma=0.2, seed=42,
))
write(str(OUT_ADV / "en_dsp_elf_raw.wav"), r_elf_base.audio, r_elf_base.sample_rate)
subprocess.check_call([
    "ffmpeg", "-y", "-v", "error", "-i", str(OUT_ADV / "en_dsp_elf_raw.wav"),
    "-af", "asetrate=44100*1.28,aresample=44100,atempo=0.78125",
    str(OUT_ADV / "en_dsp_elf_ref.wav"),
])
trim_tail(OUT_ADV / "en_dsp_elf_ref.wav", OUT_ADV / "en_dsp_elf_ref_tight.wav")
r_elf_cloned = next(tts.generate(
    text="Shh, keep your voice down, or you will wake the little hedgehog napping in the clover!",
    task="seed",
    lang_code="en",
    ref_audio=str(OUT_ADV / "en_dsp_elf_ref_tight.wav"),
    ref_text=elf_ref_text,
    cfg_scale=1.8, ddpm_steps=20, temperature=0.25, sigma=0.2, max_tokens=160, seed=42,
))
write(str(OUT_ADV / "en_dsp_elf_cloned.wav"), r_elf_cloned.audio, r_elf_cloned.sample_rate)
```

Three DSP-reference to direct-cloning comparisons (right-hand clips were synthesized directly by the model with no additional `ffmpeg` processing):

| Voice Style & DSP Chain | Post-Processed Reference Clip | Direct Model Clone on a New Line |
| :--- | :--- | :--- |
| Sci-fi metallic robot (metal `flanger` + bandpass) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-dsp-robot-ref.mp3"></audio><br>[en-dsp-robot-ref.mp3](../../../resources/assets/ming-3.0-tts/en-dsp-robot-ref.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-dsp-robot-cloned.mp3"></audio><br>[en-dsp-robot-cloned.mp3](../../../resources/assets/ming-3.0-tts/en-dsp-robot-cloned.mp3) |
| Vintage radio announcer (450–2400 Hz narrowband + compression) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-dsp-radio-ref.mp3"></audio><br>[en-dsp-radio-ref.mp3](../../../resources/assets/ming-3.0-tts/en-dsp-radio-ref.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-dsp-radio-cloned.mp3"></audio><br>[en-dsp-radio-cloned.mp3](../../../resources/assets/ming-3.0-tts/en-dsp-radio-cloned.mp3) |
| Pitch-shifted forest sprite (1.28× pitch shift + tail trim) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-dsp-elf-ref.mp3"></audio><br>[en-dsp-elf-ref.mp3](../../../resources/assets/ming-3.0-tts/en-dsp-elf-ref.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-tts/en-dsp-elf-cloned.mp3"></audio><br>[en-dsp-elf-cloned.mp3](../../../resources/assets/ming-3.0-tts/en-dsp-elf-cloned.mp3) |

+++

### Step 6: Troubleshooting & Tuning

- Long text truncated early: `model.generate()` caps output at 250 acoustic steps (~20 s) by default. Raise `max_tokens` (or `max_decode_steps`) for long paragraphs or multi-turn podcasts while staying within the 4096-position budget.
- Voice cloning stops near 1 second: trailing silence or breath at the end of `ref_audio` can trigger `stop_head` at the minimum step count (13 steps, ~1.04 s). Trim trailing silence with `ffmpeg` (or change `seed`) to restore full-length synthesis.
- Background music in reference audio: `seed` / `clone` and `podcast` continue acoustic latents, so music in `ref_audio` often bleeds into the output. Use dry vocals or run vocal separation first.
- Numbers and abbreviations pronounced unexpectedly: `mlx-audio` passes raw text directly to the model without an FST text normalizer. Spell out dates, decimals, symbols, or acronyms when exact pronunciation matters.
- Conflicting task parameters: structured controls are strictly mutually exclusive per `task` (for example, `dialect`, `emotion`, and `basic` forbid `ref_text`). Pass only the fields allowed for the active task.
- Memory pressure on 16GB Macs: `tiny-bf16` peaks at 17.08 GiB and swaps heavily on 16GB machines. Use `tiny-8bit` (~10.19 GiB), `tiny-4bit` (~6.49 GiB), or `0.5B-bf16` (~3.04 GiB).
- Missing `uvicorn` or `fastapi` when starting the HTTP server: install the server extra via `uv pip install -U "mlx-audio[server]"`.
- `transformers` warning when loading `0.5B-bf16`: `You are using a model of type 'dense' to instantiate a model of type ''` is a benign config-field message and does not affect synthesis.
- Metallic ringing or harsh high-frequency sibilance: spectral analysis and `BF16` vs. `FP32` AudioVAE checks show this comes not from AudioVAE itself, but from raising both `cfg_scale` (`>= 2.7`) and `temperature` (`>= 0.8`)—pushing quiet breathy speech outside AudioVAE's normal distribution—or feeding high-`cfg_scale` synthetic audio back as `ref_audio`, which amplifies sharp noise around 8 kHz across continuation steps. Lower settings to `cfg_scale=1.6~1.8, temperature=0.0~0.3, ddpm_steps=20` and use a dry human recording or low-`cfg_scale` reference clip.
- Zero-shot cloning smoothing out idiosyncratic consonant articulation (such as heavy plosive aspiration or strong regional accents): AudioVAE operates at 12.5 Hz (80 ms/frame) and CAMPPlus pools 192-D speaker vectors over time, so zero-shot mode captures timbre and macro rhythm well while smoothing 15–40 ms consonant details toward standard pronunciation. To capture fine individual articulation habits, fine-tune `Ming-3.0-tts-0.5b` on CUDA using the LoRA/SFT scripts in `sft/` of the upstream `inclusionAI/Ming-3.0-tts` repository.
- Port conflict: `mlx_audio.server` listens on `8000` by default; pass `--port 8081` and update the client URL if port `8000` is in use.
