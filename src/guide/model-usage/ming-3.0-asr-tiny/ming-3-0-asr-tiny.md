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

# Ming-3.0-asr-tiny (~8.6B–9B) Usage & Prompting Guide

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
> GitHub's web viewer strips inline `<audio>` players inside `.ipynb` files. To play embedded audio samples directly in the browser, open this guide in [nbviewer](https://nbviewer.org/github/inclusionAI/ling-cookbook/blob/main/guide/model-usage/ming-3.0-asr-tiny/ming-3-0-asr-tiny.ipynb) or in local JupyterLab.

> [!TIP]
> This guide documents practical usage patterns and observed limits rather than a single universal recipe. For production workloads, you can obtain API access at [ant-ling.com](https://www.ant-ling.com/) or [maas.antdigital.com/models](https://maas.antdigital.com/models/) and run evaluations against your own tasks to compare options.

This guide is for developers who already have `Ming-3.0-asr-tiny (~8.6B–9B)` deployed. Short single-sentence transcription works out of the box with default parameters, so this guide focuses on practical pitfalls: correcting proper nouns and technical jargon with a vocabulary list, chunking recordings longer than 1 minute, handling regional English accents and `language` hints, passing in-memory NumPy audio arrays, preprocessing noisy audio, and choosing between BF16 and 4-bit checkpoints. If you have not set up the environment yet, read the [Ming-3.0-asr-tiny on Apple Silicon Mac (MLX-Audio) Deployment Guide](../../local-deploy/ming-3.0-asr/mac-mlx-ming-3-0-asr-tiny.ipynb) first.

---

## Part 1: Problem & Background

`Ming-3.0-asr-tiny (~8.6B–9B)` is a dedicated speech recognition model (~8.6B–9B total parameters) targeting English and Chinese (including regional accents and dialects). Its default settings are tuned for short clips under 1 minute. Once you move to multi-minute meetings, domain-heavy technical terms, regional locale tags like `en-GB` or `en-AU`, or in-memory NumPy audio arrays, you can hit truncation, dropped tails, or parameter validation errors unless inputs are prepared properly.

This guide is based on the following models and framework:

- Models: BF16 full-precision `Ming-3.0-asr-tiny (~8.6B–9B)` and 4-bit quantized `Ming-3.0-asr-tiny (~8.6B–9B)`
- Framework: `mlx-audio 0.6.11` (`mlx-audio`-specific validation rules are noted where relevant)

---

## Part 2: Quick Reference

### Do's and Don'ts

| Scenario | Do | Don't | Impact |
| :--- | :--- | :--- | :--- |
| Transcribing meetings or podcasts longer than 1 minute | Split at quiet pauses into short segments and set `max_tokens=512` per segment; for fast, continuous speech with few pauses, keep each segment under 29 s with 2.5 s overlap and fuzzy text deduplication, shifting the start back by 4 s to retry if a voiced segment returns `<other>` or `<noise>` | Pass a 2–5+ minute recording in a single `model.generate()` call, leave default `max_tokens=256`, or slice continuous speech into 45–65 s non-overlapping chunks | The model uses about 25 context positions per second of audio against an 8,192-position single-call limit, raising an error past ~5.4 minutes. Underneath, the audio encoder processes 30 s blocks: passing over 90 s at once risks early stopping or tail repetition, and 45–65 s chunks on dense speech can quietly drop two or three sentences near the end. Keeping segments under 29 s with overlap deduplication and empty-segment retries reduces missed sentences and boundary word loss |
| Correcting proper nouns and technical terms with a vocabulary list (`hotwords`) | Pass 5–50 domain-relevant terms via `hotwords=[...]` (personal names, acronyms, product names) together with `language="en"` for English audio | Stuff unrelated homophones of everyday words into `hotwords`, or overwrite `prompt` with arbitrary custom instructions | Targeted terms reliably fix misheard names and acronyms (for example, `nikki case` → `nicky case`, `m l x` / `pi torch` / `bailing mode` → `mlx` / `pytorch` / `bailingmoe`), whereas exact homophones of common words can override normal phrasing. In `mlx-audio`, custom `prompt` values must start with `ASR_INSTRUCTION` and contain no newlines, or a `ValueError` is raised |
| Transcribing US, UK, Australian, or Singaporean English | Use `language="en"` or leave `language=None` for automatic detection across all regional English varieties | Pass BCP-47 region subtags such as `language="en-US"`, `language="en-GB"`, `language="en-AU"`, or `language="en-SG"` | `mlx-audio` validates `language` strictly against `"en"` and `"zh"`, raising `ValueError: ASR language hints support en or zh` on any region-tagged locale string. Both `language="en"` and `language=None` transcribe US, UK, Australian, and Singaporean English accents cleanly |
| Passing an in-memory NumPy audio array | Pass the array's true `sample_rate=` explicitly, or pass an audio file path so the framework resamples automatically | Pass a 44.1 kHz or 48 kHz NumPy array into `model.generate(arr)` without specifying `sample_rate` | In-memory arrays default to 16 kHz. Reading a 44.1 kHz array as 16 kHz slows the speech down by ~2.75× and returns `<noise>` or garbled output |
| Handling quiet whispers or noisy recordings | Pass low-volume whispers and typical noisy recordings directly without preprocessing; if the recording is dominated by 50/60 Hz mains hum, apply only `highpass=f=85`; for heavy broadband noise or loud music, use a dedicated neural speech enhancement or vocal-separation tool | Run single-pass `ffmpeg loudnorm` on noisy audio, or enable classic spectral denoisers like `afftdn` by default | The model handles quiet whispers well on its own. Single-pass `loudnorm` boosts silent pauses and background noise, doubles processing time, and triggers `<noise>` or `<other>` outputs that drop entire sentences across both BF16 and 4-bit checkpoints; `afftdn` often strips high-frequency speech consonants on soft voices or music mixes, degrading average accuracy |
| Choosing between 4-bit and BF16 checkpoints | Default to 4-bit quantized `Ming-3.0-asr-tiny (~8.6B–9B)` for clean regional English, chunked long audio, and vocabulary lists; use BF16 full precision for heavily noisy English or hard acoustic samples | Force BF16 full precision on memory-constrained devices for every task | On clean speech and standard vocabulary tasks, 4-bit accuracy closely matches BF16 while loading faster and cutting memory roughly by two-thirds; BF16 retains a clear edge mainly on heavily noisy English recordings |

### Choosing an Approach by Task

| Your Task | Recommended Approach |
| :--- | :--- |
| Transcribe English clips containing personal names, acronyms, or technical terminology | Parameters: pass `hotwords=["Term 1", "Term 2", ...]` (keep scoped to 5–50 actual domain terms)<br>Language hint: set `language="en"` |
| Transcribe multi-minute meetings, podcasts, or lectures | Audio chunking: split at pauses into 30–60 s clips when pauses are frequent; for continuous fast speech, cap segments at 29 s with 2.5 s overlap and fuzzy text deduplication<br>Parameters: set `max_tokens=512` and `no_repeat_ngram_size=10`; strip occasional `<period>` / `<comma>` tags before merging, and retry `<other>`/`<noise>` voiced segments shifted 4 s earlier |
| Transcribe US, British, Australian, or Singaporean English recordings | Language hint: pass `language="en"` or leave `language=None` (never pass `en-GB`, `en-AU`, or `en-SG`) |
| Transcribe recordings with 50/60 Hz hum, fan noise, or background music | Default: pass raw audio directly when no neural speech enhancer is available; avoid single-pass `ffmpeg loudnorm` and default `afftdn`<br>Pure 50/60 Hz mains hum: apply `ffmpeg -af "highpass=f=85"` alone without `loudnorm` |
| Pass audio already decoded into a NumPy array | Parameters: always pass `sample_rate=<actual_sr>` (for example, `sample_rate=44100`) |
| Transcribe with natural punctuation, summarize a meeting, or run spoken Q&A | Model choice: switch to the [Ming-3.0-audio-tiny (9.3B) Usage & Prompting Guide](../ming-3.0-audio/ming-3-0-audio-tiny.ipynb) |

---

## Part 3: Detailed Walkthrough

The examples below load BF16 full-precision `Ming-3.0-asr-tiny (~8.6B–9B)` (on 16 GB devices, replace `MODEL_ID` with `mlx-community/Ming-3.0-asr-tiny-4bit`).

```{code-cell}
# Purpose: Load BF16 full-precision Ming-3.0-asr-tiny (~8.6B-9B) and import the default ASR instruction constant.
# Focus: Switch MODEL_ID to mlx-community/Ming-3.0-asr-tiny-4bit on 16 GB devices; reuse the loaded model across sections below.
import subprocess
from pathlib import Path
import numpy as np
import soundfile as sf
from mlx_audio.stt import load
from mlx_audio.stt.models.ming_v3_asr.ming_v3_asr import ASR_INSTRUCTION

MODEL_ID = "mlx-community/Ming-3.0-asr-tiny-bf16"  # Use mlx-community/Ming-3.0-asr-tiny-4bit on 16 GB Macs
model = load(MODEL_ID, strict=True)
```

+++

### 3.1 Correcting Proper Nouns and Technical Terms with a Vocabulary List

`Ming-3.0-asr-tiny (~8.6B–9B)` supports `hotwords=[...]` natively by appending vocabulary terms after the transcription instruction. Keep three practical points in mind:

- Targeted vocabulary lists reliably fix names, acronyms, and technical jargon: on English clips containing uncommon names or model/framework terms (`Nicky Case`, `BailingMoe`, `MLX`, `PyTorch`), passing 5–50 domain terms corrects misspellings (`nikki case` → `nicky case`, `bailing mode` → `bailingmoe`, `m l x` → `mlx`, `pi torch` → `pytorch`). Larger lists up to ~200 terms also work with a modest latency increase.
- Avoid putting exact homophones of common everyday words into `hotwords`: while unrelated terms rarely disrupt clean speech, adding an exact homophone of an ordinary English word (for example, putting `"Same Whey"` in `hotwords` for a clip saying `"same way you did"`) can bias the transcript toward the homophone. Scope the list to genuine proper nouns and domain jargon. Also, when transcribing mixed-language recordings with `hotwords`, pass the dominant `language` explicitly so language detection does not drift.
- Custom `prompt` strings must begin with `ASR_INSTRUCTION` and contain no newlines (`mlx-audio 0.6.11` check): passing `prompt="Please transcribe this meeting"` raises `ValueError` immediately. Use `hotwords=[...]` for normal vocabulary biasing.

```{code-cell}
# Purpose: Demonstrate vocabulary biasing on English personal names and technical acronyms/model names.
# Focus: Compare Example 1A vs 1B (Nicky Case spelling) and Example 2A vs 2B (BailingMoe / MLX / PyTorch).
ctx_en = "../../../resources/assets/ming-3.0-asr/sample-en-context.mp3"
ctx_tech = "../../../resources/assets/model-usage/ming-3.0-speech/en-asr-hotwords-tech.mp3"

# Matches [Example 1A / Baseline] and [Example 1B / Recommended] below: personal name spelling (nikki -> nicky)
r_name_plain = model.generate(ctx_en, language="en")
r_name_hw = model.generate(ctx_en, language="en", hotwords=["Nicky Case", "Singapore", "Canadian"])
print("[Name without hotwords]", r_name_plain.text)
print("[Name with hotwords]   ", r_name_hw.text)

# Matches [Example 2A / Baseline] and [Example 2B / Recommended] below: technical jargon & acronyms
r_tech_plain = model.generate(ctx_tech, language="en")
r_tech_hw = model.generate(ctx_tech, language="en", hotwords=["Qwen", "Llama", "BailingMoe", "MLX", "PyTorch"])
print("[Tech without hotwords]", r_tech_plain.text)
print("[Tech with hotwords]   ", r_tech_hw.text)
```

| ID | Audio & Configuration | Role | Source Audio Preview | Recognition Result |
| :--- | :--- | :--- | :--- | :--- |
| Example 1A | English self-introduction, no `hotwords` | Baseline | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/ming-3.0-asr/sample-en-context.mp3"></audio><br>[sample-en-context.mp3](../../../resources/assets/ming-3.0-asr/sample-en-context.mp3) | Misspells the name as `nikki case` |
| Example 1B | Same clip + `hotwords=["Nicky Case", ...]` | Recommended (better) | Same as above | Accurately corrects the spelling to `nicky case` |
| Example 2A | Engineering update clip, no `hotwords` | Baseline | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-asr-hotwords-tech.mp3"></audio><br>[en-asr-hotwords-tech.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-asr-hotwords-tech.mp3) | Outputs `bailing mode`, `m l x`, and `pi torch` |
| Example 2B | Same clip + `hotwords=["Qwen", "Llama", "BailingMoe", "MLX", "PyTorch"]` | Recommended (better) | Same as above | Accurately outputs `bailingmoe`, `mlx`, and `pytorch` |

+++

### 3.2 Recordings Longer Than 1 Minute: Chunk Before Transcribing

Although the model reads longer files internally across audio encoder windows, transcribing audio past 1 minute exposes three practical limits:

- Default Python SDK cap of `max_tokens=256`: forgetting to raise `max_tokens` truncates fast speech past ~1 minute (the CLI defaults to 8,192, unlike the Python SDK).
- Single-call audio context limit (~5 minutes): the model uses roughly 25 context positions per second of audio against a hard cap of 8,192 positions. A 5-minute clip consumes ~7,530 positions, and anything past ~5.4 minutes immediately raises `ValueError: Audio prompt exceeds the Ming ASR context budget`.
- Early stopping or tail repetition past 90 seconds: even below 5 minutes and with `max_tokens=1024`, feeding 90 s, 150 s, or 300 s English conference calls in one shot can stop early or loop at the end (for example, a 300 s recording yielded only 1,364 characters with a repeating tail in one shot, versus 4,463 clean characters in ~15.8 s once split at pauses).

For recordings with clear pauses, splitting into 30–60 s segments at quiet intervals is usually enough. For dense, continuous speech with few pauses, add three safeguards to avoid dropped tails and seam errors:

- Cap each segment under 29 s (for example, target 24 s, max 29 s): the underlying audio encoder processes 30 s blocks. On continuous speech without clear pauses, 43–62 s chunks can still drop two or three sentences near the end; staying inside a single 30 s encoder block cuts down tail drops noticeably.
- Keep 2.5 s of overlap around each cut and deduplicate text fuzzily: even if a cut lands mid-word, the overlap recovers split words without duplicating them. Strip occasional `<period>` or `<comma>` placeholder tags before matching so alignment does not shift by one word.
- Shift backward and retry voiced segments that return `<other>` or `<noise>`: if a segment begins on a soft onset or brief room noise, the model can label the entire segment as non-speech (`<other>`). Verify the segment is not truly silent, shift the start 4 seconds earlier (pulling in clear speech from the prior window while staying ≤ 29 s), or split it in half and retry.

One known boundary remains: if the speaker or recording channel switches abruptly mid-segment and the model stops halfway through with non-empty text (neither blank nor `<other>`), an empty-output retry will not fire. For multi-channel or heavily edited recordings, add a speaking-rate check that splits and reruns any voiced segment whose recognized words per second falls well below normal.

```{code-cell}
# Purpose: Split recordings longer than 29 s at quiet pauses into <= 29 s overlapping chunks (default 2.5 s overlap)
#          without extra speech libraries, merge transcripts with fuzzy prefix/suffix deduplication (stripping <period> tags),
#          and shift-back / split-retry voiced chunks that return <other> or <noise>.
# Focus:
#   1) target_chunk_s=24.0 / max_chunk_s=29.0 keeps each call within one 30 s audio encoder block to avoid tail drops;
#   2) Non-silent chunks returning <other> or <noise> shift 4 s earlier first, then bisect if needed.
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

    # Character-level fuzzy overlap deduplication for non-space-delimited scripts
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
    language: str | None = "en",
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
    win = int(sr * 0.05)  # Measure energy in 50 ms windows
    n_win = max(1, len(x) // win)
    rms = np.sqrt(np.mean(x[: n_win * win].reshape(n_win, win) ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)

    # Place nominal cut points at quiet pauses, then expand each window by half overlap (staying <= 29 s)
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

    is_en = not (language or "").lower().startswith("zh")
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
        # Retry only voiced segments (not true silence) that returned <other> or <noise>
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

# Usage example: transcribe a 5+ minute meeting or podcast recording
# full_text = transcribe_long_audio(model, "long_meeting.mp3", language="en")
```

+++

### 3.3 Regional English Accents, Language Parameters, and In-Memory Audio Arrays

Watch three input-format details when calling `model.generate()`:

- Do not pass BCP-47 region subtags for regional English accents: `mlx-audio` validates `language` (or `lang_code`) strictly against `"en"` / `"english"` and `"zh"` / `"chinese"`. Passing `"en-US"`, `"en-GB"`, `"en-AU"`, or `"en-SG"` immediately raises `ValueError: ASR language hints support en or zh`. Simply pass `language="en"` (or leave `language=None` for automatic detection)—both transcribe US, British, Australian, and Singaporean English accents cleanly (including regional place names such as `Edinburgh Waverley`, `Gloucestershire`, `Worcestershire`, `Circular Quay`, `Changi Airport`, and `Tanah Merah`).
- Language scope: `Ming-3.0-asr-tiny (~8.6B–9B)` targets English and Chinese (including regional dialects, which should leave `language=None`). Do not route unsupported languages such as French, German, or Japanese to it.
- Always pass `sample_rate` for NumPy arrays: passing a file path resamples automatically to 16 kHz, whereas passing a 44.1 kHz NumPy array without `sample_rate=44100` parses it as 16 kHz, stretching the audio 2.75× slower and returning `<noise>` or garbled output.

```{code-cell}
# Purpose: Demonstrate two common input pitfalls:
#          1) Regional English varieties (UK, Australian, Singaporean, US) with language="en" / None vs invalid BCP-47 tags;
#          2) A 44.1 kHz NumPy array without sample_rate (returns <noise>) vs explicit sample_rate=44100 (accurate).
# Focus: Pass language="en" (or None) rather than "en-GB"/"en-AU"/"en-SG", and always specify sample_rate for NumPy inputs.
accent_clips = {
    "UK English": "../../../resources/assets/model-usage/ming-3.0-speech/en-asr-accent-uk.mp3",
    "Australian English": "../../../resources/assets/model-usage/ming-3.0-speech/en-asr-accent-au.mp3",
    "Singaporean English": "../../../resources/assets/model-usage/ming-3.0-speech/en-asr-accent-sg.mp3",
}

# Matches [Examples 3A-3C / Recommended] below: language="en" or None handles regional English cleanly
for label, clip in accent_clips.items():
    res = model.generate(clip)  # language=None auto-detects "English"; language="en" works identically
    print(f"[{label}] lang={res.language} | {res.text}")

# Avoid: BCP-47 region subtags raise ValueError immediately
for bad_tag in ("en-GB", "en-AU", "en-SG"):
    try:
        model.generate(accent_clips["UK English"], language=bad_tag)
    except ValueError as err:
        print(f"[language={bad_tag!r}] raised ValueError: {err}")

# In-memory NumPy array sample_rate demo: decode sample-en.mp3 into a 44.1 kHz NumPy array
en_mp3 = "../../../resources/assets/ming-3.0-asr/sample-en.mp3"
tmp44 = Path("tmp_en44k.wav")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", en_mp3, "-ac", "1", "-ar", "44100", str(tmp44)], check=True)
arr44, sr44 = sf.read(tmp44, dtype="float32")
tmp44.unlink(missing_ok=True)

# Avoid: 44.1 kHz array without sample_rate (misinterpreted as 16 kHz -> "<noise>")
print("[Omitted sample_rate]", model.generate(arr44).text)
# Recommended: pass the true 44100 Hz sample rate explicitly -> "same way you did"
print("[Explicit sample_rate=44100]", model.generate(arr44, sample_rate=sr44).text)
```

| ID | Setup | Role | Source Audio Preview | Recognition Result |
| :--- | :--- | :--- | :--- | :--- |
| Example 3A | British English place names (`language=None` or `"en"`) | Recommended | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-asr-accent-uk.mp3"></audio><br>[en-asr-accent-uk.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-asr-accent-uk.mp3) | Auto-detects `English`; accurately transcribes `edinburgh waverley`, `gloucestershire`, `worcestershire`, and `bristol` |
| Example 3B | Australian English transit notice (`language=None` or `"en"`) | Recommended | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-asr-accent-au.mp3"></audio><br>[en-asr-accent-au.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-asr-accent-au.mp3) | Auto-detects `English`; accurately transcribes `circular quay`, `manly`, and `wharf` |
| Example 3C | Singaporean English transit notice (`language=None` or `"en"`) | Recommended | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-asr-accent-sg.mp3"></audio><br>[en-asr-accent-sg.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-asr-accent-sg.mp3) | Auto-detects `English`; accurately transcribes `changi airport`, `marina bay`, and `tanah merah` |

+++

### 3.4 Preprocessing Quiet and Noisy Recordings

Avoid blindly putting `ffmpeg` loudness normalization or classic spectral denoisers in front of `Ming-3.0-asr-tiny (~8.6B–9B)`:

- Quiet soft whispers: the model already tolerates very low levels well (even attenuating a soft whisper by another 22 dB still transcribes accurately). Send the raw audio without artificial gain.
- Avoid single-pass `ffmpeg loudnorm` on noisy recordings: single-pass loudness normalization boosts silent intervals and background noise dynamically, raising error rates on both BF16 and 4-bit checkpoints while doubling preprocessing latency. Worse, amplified background noise frequently triggers `<noise>` or `<other>`, dropping entire sentences.
- Do not enable `afftdn` spectral denoising by default: while it can help occasional stationary high-noise clips, it behaves inconsistently across voice types (such as child or soft voices) and music mixes, often cutting out high-frequency speech consonants so average accuracy drops below raw input.
- Practical baseline:
  - Typical broadband ambient noise or background music: pass raw audio first when no dedicated neural enhancer is in place; when high accuracy under heavy noise is critical, run a dedicated neural speech enhancement or vocal-separation model before ASR.
  - Recordings dominated by 50/60 Hz AC mains hum: apply a lightweight high-pass filter alone (`ffmpeg -i in.m4a -ac 1 -ar 16000 -af "highpass=f=85" out.wav`), without stacking `loudnorm`.

+++

### 3.5 Quantization Selection and Model Roles

- 4-bit vs BF16 trade-off: across clean US/UK/Australian/Singaporean English, long chunked passages, 50-term vocabulary biasing, and soft whispers, 4-bit quantized `Ming-3.0-asr-tiny (~8.6B–9B)` matches BF16 full precision closely while running faster and using roughly one-third the memory. BF16 full precision pulls ahead mainly on heavily noisy English and other difficult acoustic inputs.
- Choosing between `Ming-3.0-asr-tiny (~8.6B–9B)` and `Ming-3.0-audio-tiny (9.3B)`: pick `Ming-3.0-asr-tiny (~8.6B–9B)` for pure transcription, batch processing, native `hotwords=[...]` lists, or an OpenAI-compatible `/v1/audio/transcriptions` endpoint. Switch to `Ming-3.0-audio-tiny (9.3B)` when you need punctuated transcripts, meeting summaries, tone/emotion analysis, multi-audio comparison, or spoken Q&A.

---

## Part 4: FAQ (Symptom-Based Troubleshooting)

| Observed Symptom | Likely Cause | Recommended Fix |
| :--- | :--- | :--- |
| Recordings over 1 minute stop halfway, or 3–5 minute clips miss half the transcript and loop at the end | Hit Python SDK default `max_tokens=256`, or passed > 90 s in a single shot; 45–65 s chunks on dense continuous speech can also drop tail sentences | Split at pauses with `max_tokens=512` and `no_repeat_ngram_size=10`; for continuous speech with few pauses, cap chunks at 29 s with 2.5 s overlap and fuzzy deduplication (Section 3.2) |
| Audio longer than ~5.4 minutes immediately raises `Audio prompt exceeds the Ming ASR context budget` | Each second of audio takes ~25 context positions against an 8,192-position single-call ceiling | Split externally into ≤ 29–60 s segments before calling `model.generate()` |
| A noisy clip or one chunk of a long recording returns only `<noise>` or `<other>` and drops the sentence | `ffmpeg loudnorm` boosted background noise, or a cut point landed on a quiet onset/pause | Remove `loudnorm` and pass raw audio (Section 3.4); for long-audio chunks with normal speech energy returning `<other>`, shift the start 4 s earlier or bisect and retry (Section 3.2) |
| English transcripts occasionally include angle-bracket tags like `<period>` or `<comma>` | Expressive English recordings occasionally emit spoken punctuation placeholder tags | Strip `<[a-z_]+>` via regex downstream; always strip these tags before overlap deduplication so merging does not shift by one word |
| Passing `language="en-GB"`, `"en-AU"`, `"en-SG"`, or a custom `prompt` raises `ValueError` | `language` accepts only `"en"` and `"zh"`; custom `prompt` must begin with `ASR_INSTRUCTION` and contain no newlines | Use `language="en"` or `language=None` for all regional English accents; pass vocabulary terms via `hotwords=[...]` instead of replacing the prompt prefix |
| Common words get replaced by a strange spelling when using `hotwords` | An exact homophone of a normal word was included in `hotwords` | Scope `hotwords` strictly to genuine proper nouns, acronyms, and domain terms that actually appear in the recording (Section 3.1) |
| Passing a NumPy array returns `<noise>` or unrelated words | A 44.1 kHz or 48 kHz array was passed without `sample_rate=`, so it was decoded as 16 kHz | Pass `sample_rate=<actual_sr>` explicitly, or pass a file path instead |
| Transcripts contain no commas or periods | `Ming-3.0-asr-tiny (~8.6B–9B)` outputs unpunctuated text by design | Add punctuation downstream with a text LLM, or use `Ming-3.0-audio-tiny (9.3B)` with a custom transcription prompt |

---

## Reference Audio Licenses & Related Guides

- `sample-en-context.mp3`: CC0 1.0, trimmed from [File:Nicky Case Words.wav](https://commons.wikimedia.org/wiki/File:Nicky_Case_Words.wav)
- Local deployment guide: [Ming-3.0-asr-tiny on Apple Silicon Mac (MLX-Audio) Deployment Guide](../../local-deploy/ming-3.0-asr/mac-mlx-ming-3-0-asr-tiny.ipynb)
- Related guides in this series: [Ming-3.0-audio-tiny (9.3B) Usage & Prompting Guide](../ming-3.0-audio/ming-3-0-audio-tiny.ipynb) · [Ming-3.0-tts-tiny (7.9B) Usage & Prompting Guide](../ming-3.0-tts-tiny/ming-3-0-tts-tiny.ipynb) · [Ming-3.0-tts-0.5B Usage & Prompting Guide](../ming-3.0-tts-0.5b/ming-3-0-tts-0-5b.ipynb)
