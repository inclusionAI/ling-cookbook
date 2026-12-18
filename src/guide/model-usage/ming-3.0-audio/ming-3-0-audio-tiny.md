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

# Ming-3.0-audio-tiny (9.3B) Usage & Prompting Guide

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
> GitHub's web viewer strips inline `<audio>` players inside `.ipynb` files. To play embedded audio samples directly in the browser, open this guide in [nbviewer](https://nbviewer.org/github/inclusionAI/ling-cookbook/blob/main/guide/model-usage/ming-3.0-audio/ming-3-0-audio-tiny.ipynb) or in local JupyterLab.

> [!TIP]
> This guide documents practical usage patterns and observed limits rather than a single universal recipe. For production workloads, you can obtain API access at [ant-ling.com](https://www.ant-ling.com/) or [maas.antdigital.com/models](https://maas.antdigital.com/models/) and run evaluations against your own tasks to compare options.

This guide is for developers who already have `Ming-3.0-audio-tiny (9.3B)` deployed and covers audio understanding, spoken Q&A, multi-turn dialogue, speech transcription, and built-in speech synthesis. If you have not set up the environment yet, read the [Ming-3.0-audio-tiny on Apple Silicon Mac (MLX-Audio) Deployment Guide](../../local-deploy/ming-3.0-audio/mac-mlx-ming-3-0-audio-tiny.ipynb) first.

---

## Part 1: Problem & Background

Compared with text-only LLMs, audio-language models have less uniform interfaces and output behavior. `Ming-3.0-audio-tiny (9.3B)` has about 9.3B total parameters (~2.7B active per step) and handles audio understanding, text replies, and spoken responses in one checkpoint.

Because a single entry point serves transcription, content analysis, reasoning, and speech synthesis, different parameters only take effect in specific stages, and the same prompt can behave very differently across clip lengths or with thinking mode toggled on and off. Getting reliable results usually requires matching the task mode, message order, and token budget to the job.

This guide is based on the following model and framework:

- Model: 8-bit quantized `Ming-3.0-audio-tiny (9.3B)` (the low-latency non-thinking audio-first pattern was also verified on 4-bit quantized `Ming-3.0-audio-tiny (9.3B)`)
- Framework: `mlx-audio 0.6.11` (`mlx-audio`-specific entry points and caveats are called out where relevant)

---

## Part 2: Quick Reference

### Do's and Don'ts

| Scenario | Do | Don't | Impact |
| :--- | :--- | :--- | :--- |
| You only need a text response, not spoken audio | Use `task="audio_understanding"`, `task="speech_to_text"`, or `task="asr"` | Use `task="spoken_dialogue"` when you only need text | The built-in speech synthesizer (Talker) loads on demand only for `spoken_dialogue` and `tts`, adding ~3.0 GB of memory and synthesis time. Calling `spoken_dialogue` for text-only tasks wastes memory and latency |
| Analyzing language, tone, emotion, or intent on 2–4 s short clips | Pass explicit `messages` with `audio` before `text`, keep `thinking=False`, `no_repeat_ngram_size=10`, and omit extra `system_prompt`; enable `thinking=True` with `max_new_tokens=1024` only when deeper reasoning is needed | Keep the default shortcut `model.generate(audio, text=...)` (text before audio) with `thinking=False`, or rely solely on adding a generic `system_prompt` to stop transcription fallback | The `mlx-audio` shortcut places text before audio, so generation starts right after the audio end token and often falls back to `<language>\t<transcript>`. Moving audio ahead of text resolves short-clip fallback cleanly with `thinking=False` at roughly 4× lower latency than `thinking=True`; adding an extra `system_prompt` can interfere with language identification on short multilingual clips |
| Summarizing a long recording (such as a 5-minute English meeting or multi-minute foreign-language talk) | Pass explicit `messages` with `audio` before `text`, `thinking=False`, and `no_repeat_ngram_size=10`; if you enable `thinking=True`, allocate `max_new_tokens >= 1024` and check for empty `result.text` | Keep the default text-before-audio shortcut under `thinking=False`, or use a small `max_new_tokens` (512–1024) under `thinking=True` without checking for empty output | A 5-minute recording takes nearly 2,000 context positions, leaving the instruction far behind under the default layout so the model falls back to verbatim transcription. Putting audio before text keeps the instruction right next to generation and avoids exhausting the thinking budget |
| Answering a spoken reasoning or math question | Raise `max_new_tokens` to at least `1024`; for `spoken_dialogue`, instruct concise plain spoken output (no Markdown, numbering, or math symbols) in `system_prompt` and check whether `result.text` is empty | Keep default `max_new_tokens=512` (or lower) for complex reasoning, or let Talker read unformatted Markdown formulas aloud | If thinking exhausts `max_new_tokens` before closing `</think>`, `result.text` becomes empty and spoken synthesis is skipped; meanwhile, Markdown formatting and math symbols cause Talker to garble the symbols and break down into trailing mumbling and noise until hitting the 80 s step ceiling |
| Preventing repetitive loops on long summaries or transcripts | Pass `no_repeat_ngram_size=10` explicitly | Leave the default `no_repeat_ngram_size=0` on long audio or multi-step reasoning | Unlike dedicated ASR (`Ming-3.0-asr-tiny`), `Ming-3.0-audio-tiny (9.3B)` disables n-gram repetition blocking by default in `mlx-audio`. Leaving it at `0` allows long summaries or looping reasoning to repeat until hitting `max_new_tokens` |
| Supplying a vocabulary list during ASR, or tuning built-in Talker style and sampling parameters | Append vocabulary terms inside `text` under `task="asr"`; pass custom Talker style or sampling parameters via `BailingModel.generate(model._get_talker(), ...)` | Pass `hotwords=[...]`, `cfg_scale=`, `ddpm_steps=`, or `instruct=` directly into `model.generate()` | `model.generate()` accepts `**kwargs` in `mlx-audio` but ignores extra arguments silently without raising an error, so those settings have zero effect |
| Guiding expressive tone in `spoken_dialogue` | Include an explicit 14-tag whitelist in `system_prompt`, forbidding invented brackets and emojis and requesting concise spoken replies | Use an open-ended `system_prompt` without a tag whitelist, or invite stage directions and emojis | Without a strict whitelist, Thinker readily invents stage directions like `[chuckles warmly]` or `[pauses dramatically]`, which Talker reads aloud literally |
| Bypassing Thinker to synthesize speech directly from a text style description | Set `use_zero_spk_emb=True` when no fixed speaker identity is required, and prefer English style descriptions or English JSON templates | Bind a neutral preset speaker embedding before asking for dramatic swings, or set pitch controls too high in multi-attribute JSON templates | Binding a speaker embedding limits the built-in Talker's prosodic range, and overly high pitch settings in structured templates can push the voice too sharp |
| Cloning a reference voice to read a long article | Prepare a clean 5–10 s 44.1 kHz reference clip (keep original natural room tone or tight crop; do not pad trailing digital zeros) and keep default `raw_text=False` with the full article and original reference | Feed previously generated audio back into `ref_audio`, or combine a text style prompt with a long article | Default mode auto-splits into ~24-unit fragments anchored to the original reference. Cascading generated audio causes speedup and voice drift; combining a style prompt with long text skips auto-chunking and leads to garbled or looping endings |

### Choosing an Approach by Task

| Your Task | Recommended Approach |
| :--- | :--- |
| Analyze language, tone, emotion, regional accent, or vocal style (soft whisper, sighs, laughter) on a 2–4 s short clip | Task: `task="audio_understanding"`<br>Message order: use `messages` with `audio` first and `text` second; omit extra `system_prompt`<br>Parameters: start with `thinking=False` and `no_repeat_ngram_size=10` for low latency; append a brief bullet-point request at the end of the user prompt for more detail, or enable `thinking=True` with `max_new_tokens=1024` |
| Summarize a multi-minute English meeting or podcast, translate and summarize a foreign-language talk, or analyze a song's instrumentation and style | Task: `task="audio_understanding"`<br>Message order: use `messages` with `audio` first and `text` second so the summary instruction sits right before generation<br>Parameters: `thinking=False`, `max_new_tokens=512`, `no_repeat_ngram_size=10` (low latency without risking empty output from long thinking) |
| Compare two audio clips side by side, or check whether Clip 2 answers Clip 1 | Task: `task="audio_understanding"`<br>Input: place `text` and multiple `audio` entries in a single `user` message via `messages`, with `thinking=True` |
| Ask spoken questions and get text-only answers (single- or multi-turn, lower memory) | Task: `task="speech_to_text"` (never loads Talker)<br>Multi-turn: pass `user` audio, `assistant` text, and follow-up `user` audio in `messages`<br>Complex math or logic: enable `thinking=True`, `temperature=0.0`, `max_new_tokens=1024` |
| Run spoken Q&A dialogue, optionally thinking before speaking | Task: `task="spoken_dialogue"`<br>Prompt: use `system_prompt` to enforce concise plain speech (no Markdown or formulas) and list the 14 official tags as a strict whitelist<br>Parameters: when reasoning is needed, set `thinking=True`, `max_new_tokens=1024`, and choose a preset such as `US_Emma` or `UK_George` |
| Transcribe short clips occasionally with a vocabulary list for proper nouns | Task: `task="asr"` with `no_repeat_ngram_size=10`<br>Vocabulary list: append `Hotwords: term1, term2.` to `text`, or pass a custom transcription prompt with reference terms<br>Dedicated batch transcription: prefer the [Ming-3.0-asr-tiny (~8.6B–9B) Usage & Prompting Guide](../ming-3.0-asr-tiny/ming-3-0-asr-tiny.ipynb) |
| Bypass dialogue and synthesize directly from a text style prompt on the built-in Talker | Entry point: `BailingModel.generate(model._get_talker(), ...)` to pass style and sampling settings<br>Parameters: set `use_zero_spk_emb=True` and prefer English style prompts |
| Clone a reference voice to read a long article | Reference audio: 5–10 s clean 44.1 kHz dry recording, peak -6 to -3 dBFS, natural room tone or tight crop<br>Parameters: keep default `raw_text=False` and pass the full text; spot-check breathing sounds before delivery |

---

## Part 3: Detailed Walkthrough

Before diving into individual tasks, note that `Ming-3.0-audio-tiny (9.3B)` consists of two internal modules, which explains its memory profile and parameter behavior:

- Thinker (audio understanding and text generation): listens to input audio, transcribes speech, analyzes content, performs step-by-step reasoning, and generates text responses. Loading the model brings only Thinker into memory by default.
- Talker (speech synthesis): renders text from Thinker (or text you pass directly) into 44.1 kHz speech. Talker is loaded on demand only when you call `spoken_dialogue` or `tts`, adding roughly 3.0 GB of memory usage.

The examples below target 8-bit quantized `Ming-3.0-audio-tiny (9.3B)`. Load the model first (only Thinker is in memory at this point):

```{code-cell}
# Purpose: Load 8-bit quantized Ming-3.0-audio-tiny (9.3B) and prepare the output directory.
# Focus: Right after load(), model._talker is None; the ~3.0 GB Talker loads only on the first spoken_dialogue or tts call.
from pathlib import Path
import numpy as np
import soundfile as sf
from mlx_audio.sts import load
from mlx_audio.sts.models.ming_v3_audio.ming_v3_audio import ASR_INSTRUCTION

MODEL_ID = "mlx-community/Ming-3.0-audio-tiny-8bit"  # Replace with local model directory if downloaded
OUT_DIR = Path("outputs/ming_3_0_audio_tiny_usage")
OUT_DIR.mkdir(parents=True, exist_ok=True)

model = load(MODEL_ID, strict=True)
print("Talker loaded:", model._talker is not None)
```

+++

### 3.1 Six Task Modes and Silently Ignored Parameters

In `mlx-audio 0.6.11`, `Ming-3.0-audio-tiny (9.3B)` switches among 6 modes via `task`:

- Thinker only (Talker stays unloaded, saving ~3.0 GB): `asr` (speech transcription; strips the leading `<lang>\t` prefix automatically), `audio_understanding` (analyzes audio according to your text prompt), `speech_to_text` (answers spoken questions in text), and `text` (text-only chat and reasoning).
- Loads Talker on demand (outputs 44.1 kHz speech): `spoken_dialogue` (Thinker writes the answer and Talker speaks it; under `thinking=True`, only `result.text` is spoken while `result.reasoning` stays text-only) and `tts` (bypasses Thinker and sends your text straight to Talker).

Keep two interface caveats in mind:

- `model.generate()` accepts `**kwargs` in its signature, but does not forward extra keys to Thinker or Talker. Passing `hotwords=[...]`, `cfg_scale=`, `ddpm_steps=`, `instruct=`, or CLI `--audio-temperature` raises no error—the parameters are simply ignored.
- When passing `messages` for multi-turn dialogue or multi-audio inputs, do not also pass `audio` or `text`; and if `messages[0]` already has `"role": "system"`, do not also pass `system_prompt`, or a `ValueError` is raised.

+++

### 3.2 Short-Clip and Long-Audio Understanding: Put Audio Before Text

Under `task="audio_understanding"`, calling the default `mlx-audio` shortcut `model.generate(audio, text=..., thinking=False)` frequently falls back from analysis to verbatim transcription in two cases:

- 2–4 s short clips (such as a soft English whisper, a regional English clip, or short French, Japanese, German, or Spanish speech): prompts asking to identify the language and vocal delivery often trigger `<language>\t<transcript>` verbatim transcription or stop after stating only the language while skipping tone and intent analysis.
- Summarizing a long recording (such as a 5-minute English meeting recording): even when told not to transcribe verbatim, the model may transcribe the speech word for word until hitting `max_new_tokens`.

The cause is input ordering: the `mlx-audio` shortcut builds `[text, audio]` internally. By the time generation begins, the token immediately preceding the output is the end of the audio block (for a 5-minute clip, the text instruction is nearly 2,000 positions back), nudging the model into transcription mode.

The fastest and cleanest fix is to pass explicit `messages` with audio first and text second:

- Place `{"type": "audio", ...}` before `{"type": "text", ...}` and keep `thinking=False` and `no_repeat_ngram_size=10`. Without rewriting your prompt, the instruction now sits right next to the generation start, reliably eliminating transcription fallback on both short clips and 5-minute meetings across 8-bit and 4-bit checkpoints. Compared with `thinking=True`, average latency drops roughly 4× while avoiding empty outputs when long-meeting reasoning exhausts `max_new_tokens=1024`.
- Do not rely on adding a `system_prompt` alone while keeping the default `[text, audio]` order: more than half of short-clip language analyses still fall back to transcription.
- Once audio is placed before text, omit an extra `system_prompt` by default: adding a generic system prompt can interfere with language identification on short multilingual clips.
- Control output length on demand: audio-first non-thinking replies are concise by default. If you want itemized detail, append a brief instruction at the end of the user prompt (such as `"Cover each requested aspect in concise bullet points without omitting items"`), which roughly doubles output length and latency. Reserve `thinking=True` (with `max_new_tokens >= 1024`) for tasks that genuinely require multi-step reasoning.

```{code-cell}
# Purpose: Compare three call patterns on a short French clip (and a 5-minute English meeting recording):
#          1) Baseline: default model.generate(audio, text=...) (text before audio, thinking=False);
#          2) Recommended (low latency): explicit messages with audio before text, thinking=False, no system_prompt;
#          3) Optional (deep reasoning): thinking=True with max_new_tokens=1024.
# Focus: Putting audio before text eliminates "<lang>\t<transcript>" fallback on short multilingual clips without rewriting the prompt.
short_clip = "../../../resources/assets/model-usage/ming-3.0-speech/en-vc-05-cross-en2fr.mp3"
prompt_short = "Identify the language of this audio clip, and analyze the speaker's tone, emotion, and intent."

# Matches [Example 1A / Baseline] below: default shortcut (text before audio), falls back to "French\tle ferry du matin..."
res_short_base = model.generate(
    short_clip,
    task="audio_understanding",
    text=prompt_short,
    thinking=False,
    max_new_tokens=256,
    no_repeat_ngram_size=10,
)
print("[Short clip baseline]", res_short_base.text)

# Matches [Example 1B / Recommended (low latency)] below: audio first, text second, thinking=False
messages_audio_first = [
    {
        "role": "user",
        "content": [
            {"type": "audio", "audio": short_clip},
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
print("[Short clip recommended - low latency]", res_short_fast.text)

# Matches [Example 1C / Optional] below: enable thinking=True with >= 1024 tokens for multi-step reasoning
res_short_think = model.generate(
    short_clip,
    task="audio_understanding",
    text=prompt_short,
    thinking=True,
    max_new_tokens=1024,
    no_repeat_ngram_size=10,
)
print("[Short clip optional - thinking]", res_short_think.text[:200])

# For summarizing a 5-minute recording, put audio before text as well (clean stop and avoids thinking overhead):
# res_long_fast = model.generate(
#     messages=[{
#         "role": "user",
#         "content": [
#             {"type": "audio", "audio": "meeting_300s.mp3"},
#             {"type": "text", "text": "Summarize the main topics, speaker roles, key figures, and conclusions of this recording in concise bullet points in English."},
#         ],
#     }],
#     task="audio_understanding",
#     thinking=False,
#     max_new_tokens=512,
#     no_repeat_ngram_size=10,
# )
```

| ID | Scenario & Call Pattern | Role | Typical Output Behavior |
| :--- | :--- | :--- | :--- |
| Example 1A | Short French clip (`en-vc-05-cross-en2fr.mp3`) with default shortcut (`text` before `audio`, `thinking=False`) | Baseline (transcription fallback) | Outputs `French\tle ferry du matin part à sept heures précises alors prenez un manteau chaud avant d'aller au quai` directly in 0.36 s, dropping all tone, emotion, and intent analysis |
| Example 1B | Short French clip via `messages` (`audio` before `text`, `thinking=False`, no `system_prompt`) | Recommended (low latency, reliable) | Returns complete language identification, calm/informative tone, neutral practical emotion, and ferry-departure intent in 1.79 s |
| Example 1C | Short French clip with `thinking=True`, `max_new_tokens=1024` | Optional (for deeper reasoning) | Similar analysis at higher latency (3.05 s on this clip; ~3–4× slower on short English whisper clips such as `en-whisper-female-v2.mp3`: 3.59 s vs 0.96 s) |
| Example 1D | 5-minute English meeting summarized into bullet points (default shortcut, `thinking=False`, `max_new_tokens=512`) | Baseline (truncation / fallback risk) | Hits `finish_reason="length"` at 7.13 s (and on cross-lingual summary prompts frequently falls back to verbatim transcription) |
| Example 1E | 5-minute English meeting summarized into bullet points (`messages` audio before text, `thinking=False`, `no_repeat_ngram_size=10`) | Recommended (low latency, clean stop) | Completes cleanly (`finish_reason="stop"`) in 6.14 s with structured bullet points, faster than `thinking=True` (9.87 s) without risking empty output |

+++

### 3.3 Thinking Token Budget, Multi-Audio Comparison, and Multi-Turn Dialogue

When `thinking=True` is enabled, Thinker's internal reasoning and its final answer share the same `max_new_tokens` budget. Handle two details when answering spoken reasoning questions:

- Allocate enough tokens and check for empty output: if reasoning uses up `max_new_tokens` before emitting `</think>`, `mlx-audio` returns an empty `result.text`, and `spoken_dialogue` skips Talker completely (`result.audio` is `None`). Set `max_new_tokens` to at least `1024`, keep `temperature=0.0` for numerical reasoning, and check `finish_reason == "length" and not result.text` in application code.
- Enforce plain spoken output and spelled-out amounts for voice replies: without formatting guidance, Thinker under `thinking=True` often outputs `**bold**` headings, bullet lists, `$`, `−`, and `%` symbols. Passing that Markdown directly to Talker causes it to garble the symbols and collapse into trailing mumbling and high-frequency noise until hitting the 80.0 s `max_talker_steps` ceiling, and currency digits like `$190` or `$171` can be misread as `"one hundred dollars"`. Instructing Thinker in `system_prompt` to reply in two short plain spoken sentences and spell out dollar amounts in words keeps spoken replies concise and accurate. (For short math reasoning under `thinking=True`, leave `no_repeat_ngram_size=0` so arithmetic self-checking is not disrupted when repeating an equation.)

To compare multiple clips or run multi-turn voice Q&A, organize turns in `messages` (and choose `task="audio_understanding"` or `task="speech_to_text"` whenever you do not need spoken output, keeping Talker unloaded).

```{code-cell}
# Purpose: Demonstrate two workflows:
#          1) Spoken math Q&A with thinking=True: unformatted Markdown reply (80.0 s) vs plain-speech system_prompt (10.6 s);
#          2) Multi-audio comparison via messages without loading Talker.
# Focus: Check finish_reason and empty result.text when thinking=True, and spell out dollar amounts in words so Talker reads numbers accurately.
math_q = "../../../resources/assets/model-usage/ming-3.0-speech/en-audio-02-input-math-q.mp3"

# Matches [Example 2A / Baseline] below: no plain-speech constraint, so Markdown equations stretch speech to 80.0 s
res_md = model.generate(
    math_q,
    task="spoken_dialogue",
    thinking=True,
    max_new_tokens=1024,
    temperature=0.0,
    voice="US_Emma",
    seed=42,
)
if res_md.audio is not None:
    sf.write(OUT_DIR / "audio_02_dont_markdown.wav", np.array(res_md.audio, dtype=np.float32), res_md.sample_rate)

# Matches [Example 2B / Recommended] below: max_new_tokens=1024 + plain-speech system_prompt with spelled-out currency
res_clean = model.generate(
    math_q,
    task="spoken_dialogue",
    thinking=True,
    max_new_tokens=1024,
    temperature=0.0,
    system_prompt=(
        "Reply in plain spoken English in two short sentences, without Markdown or bullet points. "
        "Spell out dollar amounts in words without using currency symbols."
    ),
    voice="US_Emma",
    seed=42,
)
if res_clean.finish_reason == "length" and not res_clean.text:
    print("Warning: reasoning exhausted max_new_tokens; increase the limit or retry.")
elif res_clean.audio is not None:
    sf.write(OUT_DIR / "audio_02_do_thinking.wav", np.array(res_clean.audio, dtype=np.float32), res_clean.sample_rate)
    print("Spoken reply:", res_clean.text)

# Multi-audio comparison (Talker stays unloaded): compare a soft whisper clip and a paralinguistic clip
multi_messages = [{
    "role": "user",
    "content": [
        {"type": "text", "text": "Compare the two English audio clips in terms of volume, vocal style, pacing, and emotion."},
        {"type": "audio", "audio": "../../../resources/assets/ming-3.0-tts/en-whisper-female-v2.mp3"},
        {"type": "audio", "audio": "../../../resources/assets/ming-3.0-tts/en-paralinguistic.mp3"},
    ],
}]
res_cmp = model.generate(
    messages=multi_messages,
    task="audio_understanding",
    thinking=True,
    max_new_tokens=1024,
    no_repeat_ngram_size=10,
)
print("\n[Multi-audio comparison]", res_cmp.text[:220])
```

Spoken math question preview (a bookstore offers \$30 off orders over \$200, followed by an extra 10% discount; three books cost \$85, \$75, and \$60—how much is the final total? 17.05 s):

<audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-audio-02-input-math-q.mp3"></audio><br>[en-audio-02-input-math-q.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-audio-02-input-math-q.mp3)

| ID | Setup | Role | Preview & File | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Example 2A | `thinking=True`, no plain-speech format constraint | Baseline (Markdown breaks Talker) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-audio-02-dont-markdown-reply.mp3"></audio><br>[en-audio-02-dont-markdown-reply.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-audio-02-dont-markdown-reply.mp3) | Thinker outputs Markdown (`**Step 1**`, bullet dashes, `$`, `−`, `%`); Talker garbles the opening symbols and collapses into ~65 s of trailing mumbling and noise until hitting the 80.0 s step ceiling |
| Example 2B | `thinking=True`, `max_new_tokens=1024`, plain-speech `system_prompt` (numbers spelled out) | Recommended (better) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-audio-02-do-thinking-reply.mp3"></audio><br>[en-audio-02-do-thinking-reply.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-audio-02-do-thinking-reply.mp3) | Reasoning runs silently in `result.reasoning`, and Talker speaks the 220 → 190 → 171 steps cleanly in 10.6 s with exact spoken numbers |

+++

### 3.4 Supplying a Vocabulary List During Transcription

In `task="asr"`, do not pass `hotwords=[...]` as a keyword argument—`model.generate()` ignores `**kwargs` silently, leaving the output identical to calling without vocabulary hints. Use one of two working patterns instead:

- Standard unpunctuated format: append `Hotwords: term1, term2, term3.` after `ASR_INSTRUCTION`, matching the dedicated ASR model's unpunctuated output style.
- Custom transcription instruction with punctuation: pass a custom instruction string listing reference proper nouns (for example, `"Transcribe this English recording accurately with natural punctuation. Reference proper nouns: Nicky Case, Singapore, Canadian."`, which guides proper-noun spelling while adding natural punctuation).

For dedicated batch transcription, long-audio subtitling, or an OpenAI-compatible `/v1/audio/transcriptions` server, prefer the lighter dedicated recognition model covered in the [Ming-3.0-asr-tiny (~8.6B–9B) Usage & Prompting Guide](../ming-3.0-asr-tiny/ming-3-0-asr-tiny.ipynb).

```{code-cell}
# Purpose: Show that hotwords=[...] is silently ignored on Ming-3.0-audio-tiny (9.3B),
#          whereas embedding Hotwords inside text corrects proper nouns.
# Focus: sample-en-context.mp3 contains "Nicky Case" (often spelled "nikki case" without vocabulary hints).
ctx_en = "../../../resources/assets/ming-3.0-asr/sample-en-context.mp3"

# Baseline (ineffective): hotwords=[...] raises no error but has no effect
r_ignored = model.generate(ctx_en, task="asr", no_repeat_ngram_size=10, hotwords=["Nicky Case", "Singapore", "Canadian"])
print("[hotwords kwarg ignored]", r_ignored.text)

# Recommended 1 (standard unpunctuated): append Hotwords after ASR_INSTRUCTION
r_std = model.generate(
    ctx_en, task="asr", no_repeat_ngram_size=10,
    text=f"{ASR_INSTRUCTION} Hotwords: Nicky Case, Singapore, Canadian.",
)
print("[Hotwords inside text]", r_std.text)

# Recommended 2 (custom prompt with punctuation): useful when you also want natural punctuation
r_punc = model.generate(
    ctx_en, task="asr", no_repeat_ngram_size=10,
    text="Transcribe this English recording accurately with natural punctuation. Reference proper nouns: Nicky Case, Singapore, Canadian.",
)
print("[Custom instruction]", r_punc.text)
```

+++

### 3.5 Pauses and Paralinguistic Tags in Spoken Dialogue

In `spoken_dialogue`, Thinker can insert punctuation and paralinguistic tags directly into its reply text so Talker renders natural sighs, laughs, and pauses.

The critical guardrail is to explicitly list the 14 official tags as a strict whitelist in `system_prompt` and forbid inventing any other bracketed text. Without a whitelist, Thinker readily invents stage directions like `[chuckles warmly]` or `[pauses dramatically]`, which Talker reads out verbatim.

Official 14 case-sensitive ASCII bracket tags: `[Breathing]`, `[Cough]`, `[Sigh]`, `[Laughter]`, `[Uhm]`, `[Surprise-ah]`, `[Surprise-oh]`, `[Dissatisfaction-hnn]`, `[Confirmation-en]`, `[Question-ei]`, `[Question-ah]`, `[Question-en]`, `[Question-oh]`, `[Question-huh]`.

```{code-cell}
# Purpose: Compare an unrestrained English system_prompt against a strict 14-tag whitelist system_prompt in spoken_dialogue.
# Focus: Listen to Example 3A reading invented stage directions ([chuckles warmly], [pauses dramatically]) aloud verbatim.
question_wav = "../../../resources/assets/ming-3.0-audio/en-input-question-rainbow.mp3"

# Matches [Example 3A / Baseline] below: open-ended English prompt without whitelist (audio-01-dont-en-bracket-leak.mp3)
sys_en_bad = (
    "You are a lively host. Reply in one short English sentence, and include bracketed "
    "performance directions like [chuckles warmly] and [pauses dramatically] inside your reply."
)
res_bad_tag = model.generate(
    question_wav, task="spoken_dialogue", system_prompt=sys_en_bad,
    voice="US_Emma", max_new_tokens=120, seed=42,
)
sf.write(OUT_DIR / "audio_01_dont_bracket.wav", np.array(res_bad_tag.audio, dtype=np.float32), res_bad_tag.sample_rate)
print("[No-whitelist text]", res_bad_tag.text)

# Matches [Example 3B / Recommended] below: explicit 14-tag whitelist forbidding invented brackets (en-audio-01-do-en-whitelist.mp3)
sys_en_ok = (
    "You are a warm, lively science explainer. Answer in two short spoken English sentences. "
    "Use standard punctuation for pauses, and naturally include 1 or 2 expressive tags (such as [Surprise-oh], [Laughter], or [Uhm]) "
    "ONLY from this exact 14-tag whitelist (never invent any other bracketed text or stage directions): "
    "[Breathing], [Cough], [Sigh], [Laughter], [Uhm], [Surprise-ah], [Surprise-oh], "
    "[Dissatisfaction-hnn], [Confirmation-en], [Question-ei], [Question-ah], [Question-en], [Question-oh], [Question-huh]."
)
res_ok_tag = model.generate(
    question_wav, task="spoken_dialogue", system_prompt=sys_en_ok,
    voice="US_Emma", max_new_tokens=160, temperature=0.0, seed=42,
)
sf.write(OUT_DIR / "audio_01_do_whitelist.wav", np.array(res_ok_tag.audio, dtype=np.float32), res_ok_tag.sample_rate)
print("[14-tag whitelist text]", res_ok_tag.text)
```

| ID | Setup | Role | Preview & File | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Example 3A | Open-ended English `system_prompt` without whitelist | Baseline (avoid) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/audio-01-dont-en-bracket-leak.mp3"></audio><br>[audio-01-dont-en-bracket-leak.mp3](../../../resources/assets/model-usage/ming-3.0-speech/audio-01-dont-en-bracket-leak.mp3) | Model invents `[chuckles warmly]` and `[pauses dramatically]` and speaks the bracket text aloud verbatim |
| Example 3B | Explicit 14-tag whitelist `system_prompt` (`US_Emma`) | Recommended (better) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-audio-01-do-en-whitelist.mp3"></audio><br>[en-audio-01-do-en-whitelist.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-audio-01-do-en-whitelist.mp3) | Emits `[Question-oh]` and `[Laughter]` cleanly in 9.8 s with zero invented brackets or spoken stage directions |

+++

### 3.6 Bypassing Thinker to Call the Built-In Talker Directly

Because outer `model.generate()` ignores `cfg_scale`, `ddpm_steps`, and `instruct`, and `model._get_talker().generate()` already supplies its own `instruct` internally (passing `instruct=` raises a duplicate-argument `TypeError`), `mlx-audio 0.6.11` requires calling the parent class method `BailingModel.generate(talker, ...)` to pass custom style or sampling controls directly to the built-in Talker.

Keep two points in mind:

- When you do not need to lock onto a specific speaker, set `use_zero_spk_emb=True` and prefer English style descriptions: prosodic range is noticeably wider than when binding a flat speaker embedding. If using a multi-attribute JSON template, prefer English templates to avoid overly sharp pitch.
- If you need subtle emotional shifts while strictly preserving a fixed speaker identity, the built-in Talker responds weakly; use `Ming-3.0-tts-tiny (7.9B)` instead (see the [Ming-3.0-tts-tiny (7.9B) Usage & Prompting Guide](../ming-3.0-tts-tiny/ming-3-0-tts-tiny.ipynb)).

```{code-cell}
# Purpose: Bypass Thinker via BailingModel.generate(model._get_talker(), ...) to pass custom style and sampling parameters,
#          comparing a bound preset speaker embedding against use_zero_spk_emb=True under the same style prompt.
# Focus: Uses parent class BailingModel.generate (specific to mlx-audio 0.6.11); compare prosodic range between Example 4A and 4B.
from mlx_audio.tts.models.bailingmm.bailingmm import Model as BailingModel, ming3_instruction
from mlx_audio.tts.models.lingv3_tts.speaker import SpeakerEncoder

talker = model._get_talker()
if talker._speaker_encoder is None:
    talker._speaker_encoder = SpeakerEncoder(talker._speaker_path)

# Generate a neutral reference clip and extract the US_Emma speaker embedding
anc = next(talker.generate("The evening breeze drifted across the ridge, slowly turning the distant clouds gold.", voice="US_Emma", seed=42))
anc_wav = OUT_DIR / "emma_anchor.wav"
sf.write(anc_wav, np.array(anc.audio, dtype=np.float32), anc.sample_rate)
emma_emb = talker._speaker_encoder(str(anc_wav), anc.sample_rate)

demo_text = "Pushing open the heavy wooden door, the room stood dead silent, with only the old wall clock ticking slowly in the corner."
inst_en = ming3_instruction(
    style="An expressive classic storyteller voice with dramatic pitch rises and falls, pausing for suspense."
)

# Matches [Example 4A / Baseline] below: bound speaker embedding + style instruction (en-audio-03-dont-talker-bound.mp3)
r_bound = next(BailingModel.generate(
    talker, text=demo_text, instruct=inst_en, spk_emb=emma_emb,
    cfg_scale=1.8, ddpm_steps=20, temperature=0.3, seed=7,
))
sf.write(OUT_DIR / "audio_03_dont_bound.wav", np.array(r_bound.audio, dtype=np.float32), r_bound.sample_rate)

# Matches [Example 4B / Recommended] below: use_zero_spk_emb=True frees up prosodic variation (en-audio-03-do-talker-zero-en.mp3)
r_zero = next(BailingModel.generate(
    talker, text=demo_text, instruct=inst_en, use_zero_spk_emb=True,
    cfg_scale=1.7, ddpm_steps=20, temperature=0.25, seed=105,
))
sf.write(OUT_DIR / "audio_03_do_zero.wav", np.array(r_zero.audio, dtype=np.float32), r_zero.sample_rate)
```

| ID | Setup | Role | Preview & File | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Example 4A | Bound preset speaker embedding (`US_Emma`) + English style prompt | Baseline (constrained prosody) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-audio-03-dont-talker-bound.mp3"></audio><br>[en-audio-03-dont-talker-bound.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-audio-03-dont-talker-bound.mp3) | Speaker embedding keeps delivery steady and compact (7.0 s), with restrained pauses and smaller pitch swings |
| Example 4B | `use_zero_spk_emb=True` + English style prompt | Recommended (better) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-audio-03-do-talker-zero-en.mp3"></audio><br>[en-audio-03-do-talker-zero-en.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-audio-03-do-talker-zero-en.mp3) | Slower suspenseful pacing (8.1 s) with longer dramatic pauses (nearly 2× the pause share of Example 4A) and wider dynamic range |

+++

### 3.7 Long-Form Speech Synthesis and Cross-Lingual Cloning

When using the built-in Talker for long-form or cross-lingual synthesis:

- Long-form cloning (5–10 s clean 44.1 kHz `ref_audio` + `ref_text`, keeping natural room tone or tight crop without zero-padding, default `raw_text=False`): Talker auto-splits into ~24-unit fragments anchored to the original reference and remains generally stable. Spot-check outputs before delivery because occasional fragments can contain heavier intake breaths.
- Never feed previously generated audio back into `ref_audio`: doing so causes the second half of a long passage to speed up and drift off-voice.
- Never combine a text style prompt with a full long article: style instructions bypass auto-chunking and cause garbled or looping output on long text. Use the two-step first-sentence anchor workflow on `Ming-3.0-tts-tiny (7.9B)` instead.
- Cross-lingual cloning: quality is asymmetric across language pairs—for example, built-in `UK_George` speaking Japanese (as well as Chinese references speaking English or Japanese) performs reliably, whereas English or Japanese references speaking Chinese preserve timbre with a noticeable foreign accent.

+++

### 3.8 Built-In Preset Voice Catalog

In `spoken_dialogue` or `tts` mode, omit `ref_audio` and `spk_emb` and pass `voice="<name>"` (`mlx-audio` defaults to `US_James`). The built-in Talker of `Ming-3.0-audio-tiny (9.3B)` shares the same preset catalog as `Ming-3.0-tts-0.5B`. Pass all call names verbatim without translation.

#### English Voices

| Gender | Style Category | Accent | Call Name | Common Use Cases |
| :--- | :--- | :--- | :--- | :--- |
| Female | General / Assistant | American | `US_Emma` | Voice assistant, narration, product dialogue |
| Female | Narration / Storytelling | British | `UK_Charlotte` | Audiobooks, slower-paced narration |
| Male | Broadcast / Explanation | British | `UK_George` | Audiobooks, formal announcements |
| Male | General / Assistant | American | `US_James` | Everyday dialogue, English reading (`mlx-audio` default) |

<details>
<summary>Expand Chinese preset voice catalog (33 standard Chinese voices and 49 emotion-suffixed Chinese voice groups)</summary>

For full upstream details, see [instructions.md](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/cookbooks/instructions.md).

#### Standard Chinese Voices (33)

**Female (22)**

| Style Category | Call Name | Vocal Characteristics | Common Use Cases |
| :--- | :--- | :--- | :--- |
| General / Assistant | `灵小柔` | Clear timbre, standard pronunciation, even intonation | Voice assistant, customer support, everyday announcements |
| General / Assistant | `灵小萌` | Bright timbre, crisp pace | Audiobooks, radio, general reading |
| General / Assistant | `灵韵` | Bright timbre, crisp pace | Customer support, Q&A interaction |
| General / Assistant | `灵小雅` | Clear and bright timbre, lively intonation | News briefs, audiobooks |
| Everyday Dialogue | `灵小安` | Bright timbre, light and upbeat tone | Voice assistant, interactive guidance |
| Everyday Dialogue | `灵语汐` | Bright timbre, lively intonation | Entertainment, everyday dialogue |
| Everyday Dialogue | `花小呗` | Higher pitch, light intonation | Casual interaction, children's content |
| Everyday Dialogue | `灵小月` | Bright timbre, light natural intonation | Lifestyle videos, guides, casual chat |
| Everyday Dialogue | `灵小汐` | Clear timbre, natural relaxed tone | Everyday dialogue, casual interaction |
| Everyday Dialogue | `灵梦` | Higher pitch, soft rising intonation | Character dialogue, audio fiction, reminders |
| Everyday Dialogue | `灵恬` | Soft and bright timbre, unhurried tone | Dramatic dialogue, everyday interaction |
| Narration / Storytelling | `灵朵儿` | Warm timbre, steady calm intonation | Cultural documentaries, prose reading, radio |
| Narration / Storytelling | `灵婉` | Clear soft timbre, slower pace | Audiobook narration, late-night radio |
| Narration / Storytelling | `灵小棠` | Soft timbre, gentle pace | Travel narration, radio storytelling |
| Narration / Storytelling | `灵小梨` | Bright timbre, balanced narrative and lively feel | Audiobooks, radio, natural dialogue |
| Narration / Storytelling | `灵小芸` | Soft timbre, calm nuanced tone | Podcasts, interviews, lifestyle narration |
| Narration / Storytelling | `悲伤女声` | Lower soft timbre, restrained gentle intonation | Monologues, literary commentary, emotional reading |
| Broadcast / Promotion | `灵小甄` | Bright timbre, brisk pace | Product overviews, short-video voiceover |
| Broadcast / Promotion | `灵小知` | Bright strong timbre, crisp delivery | Ads, promos, event broadcasts |
| Broadcast / Promotion | `灵小惠` | Fast pace, tight rhythm | Live product explanations, short-video promos |
| Broadcast / Promotion | `灵小晴` | Fast pace, crisp articulation, full volume | Promotional announcements, ads |
| Character Voice | `妩媚妲己` | Bright timbre, light upward inflection | Audiobook characters, entertainment voice acting |

**Male (11)**

| Style Category | Call Name | Vocal Characteristics | Common Use Cases |
| :--- | :--- | :--- | :--- |
| Narration / Storytelling | `灵楷` | Deeper timbre, steady unhurried pace | Documentary narration, city videos, prose |
| Narration / Storytelling | `灵小川` | Rich timbre, smooth nuanced intonation | Documentaries, radio, product reviews |
| Narration / Storytelling | `灵小锋` | Steady timbre, natural assured tone | Everyday dialogue, series narration, commentary |
| Narration / Storytelling | `灵江` | Warm steady timbre, slower pace | Memoirs, radio, promo narration |
| Narration / Storytelling | `灵旭` | Clear clean timbre, even intonation | Audiobooks, radio, personal video narration |
| Broadcast / Promotion | `灵小琪` | Bright timbre, light intonation | Store visits, recommendations, lifestyle videos |
| Character Voice | `灵空` | Deep timbre with light breathiness, slow pace | Quiet monologues, late-night broadcasts, drama |
| Character Voice | `灵宇` | Mid-low timbre, relaxed natural tone | Audio drama, fiction, character interaction |
| Character Voice | `灵朗` | Deep timbre, steady pace | Character voice acting, voice messages, audio drama |
| Character Voice | `悟空` | Wide prosodic range, varied rhythm | Storytelling, animation narration, audio fiction |
| Character Voice | `皮六` | Bright crisp timbre, strong rhythmic punch | Commercial voiceover, plot-twist commentary, trailers |

#### Chinese Voices with Emotion Suffixes (49 groups, 197 call names)

Pass `<base_voice>_<emotion>` verbatim in Chinese (for example, `灵惜梦_高兴` or `灵阅川_悲伤`). Suffix legend: `中性` (neutral), `高兴` (happy), `悲伤` (sad), `生气` (angry), `惊讶` (surprised), `恐惧` (fearful), `厌恶` (disgusted).

**Female (27 groups)**

| Style Category | Base Voice | Vocal Characteristics | Available Emotion Suffixes |
| :--- | :--- | :--- | :--- |
| Broadcast / Explanation | `灵叙柔` | Clear articulation, composed even intonation | `高兴`, `惊讶` |
| Broadcast / Explanation | `灵语冰` | Crisp diction, objective clear tone | `高兴`, `悲伤`, `惊讶` |
| Broadcast / Explanation | `灵心恬` | Clean crisp timbre, calm objective intonation | `中性`, `高兴`, `悲伤`, `生气`, `惊讶`, `恐惧`, `厌恶` |
| Broadcast / Explanation | `灵若虚` | Clear timbre, steady objective intonation | `中性`, `高兴`, `悲伤`, `生气`, `惊讶`, `厌恶` |
| Broadcast / Explanation | `灵采薇` | Warm timbre, clear steady articulation | `高兴`, `生气`, `厌恶` |
| Broadcast / Explanation | `灵绮木` | Warm assured tone, well suited to explainers | `高兴`, `生气`, `厌恶` |
| Broadcast / Explanation | `灵惜蕊` | Clear timbre, standard pronunciation, patient tone | `高兴`, `悲伤`, `生气`, `惊讶`, `恐惧`, `厌恶` |
| Narration / Storytelling | `灵风信` | Bright soft timbre, even intonation | `中性`, `高兴`, `悲伤`, `生气`, `厌恶` |
| Narration / Storytelling | `灵语恬` | Clear warm timbre, steady tone | `中性`, `高兴`, `悲伤`, `生气`, `惊讶`, `恐惧` |
| Narration / Storytelling | `灵语萱` | Soft clear timbre, gentle intonation | `高兴`, `悲伤`, `生气`, `恐惧`, `厌恶` |
| Narration / Storytelling | `灵妩月` | Warm steady timbre, calm tone | `高兴`, `悲伤`, `生气`, `惊讶`, `恐惧`, `厌恶` |
| Narration / Storytelling | `灵汐月` | Soft timbre, slower pace | `高兴`, `悲伤` |
| Narration / Storytelling | `灵黛嗔` | Warm timbre, plain affirming tone | `高兴`, `厌恶` |
| Narration / Storytelling | `灵熙婉` | Bright timbre, light natural intonation | `高兴`, `悲伤`, `恐惧` |
| Everyday Dialogue | `灵悦澜` | Bright timbre, relaxed lively tone | `中性`, `高兴`, `悲伤`, `生气`, `恐惧`, `厌恶` |
| Everyday Dialogue | `灵未央` | Bright timbre, slightly rising intonation | `中性`, `高兴`, `悲伤`, `生气`, `惊讶`, `恐惧` |
| Everyday Dialogue | `灵雨汐` | Soft timbre, unhurried gentle pace | `中性`, `高兴`, `悲伤`, `惊讶`, `恐惧` |
| Everyday Dialogue | `灵素心` | Bright timbre, light intonation | `悲伤`, `厌恶` |
| Everyday Dialogue | `灵语烟` | Bright timbre, brisk pace | `高兴`, `悲伤`, `生气`, `恐惧`, `厌恶` |
| Everyday Dialogue | `灵梦瑶` | Higher pitch, clear soft articulation | `中性`, `高兴`, `悲伤`, `生气`, `惊讶` |
| Workplace / Communication | `灵惜梦` | Clear timbre, crisp natural tone | `中性`, `高兴`, `悲伤`, `生气`, `惊讶`, `恐惧`, `厌恶` |
| Workplace / Communication | `灵御心` | Bright timbre, direct crisp intonation | `中性`, `高兴`, `生气` |
| Workplace / Communication | `灵悦兮` | Bright timbre, brisk pace | `中性`, `高兴`, `悲伤`, `生气`, `惊讶`, `恐惧`, `厌恶` |
| Workplace / Communication | `灵慈萱` | Clear timbre, natural direct tone | `悲伤`, `生气`, `恐惧` |
| Workplace / Communication | `灵律雅` | Restrained steady intonation, conversational | `高兴`, `生气`, `恐惧` |
| Character Voice | `灵妙音` | Deeper timbre, decisive tone | `高兴`, `悲伤`, `惊讶`, `恐惧`, `厌恶` |
| Character Voice | `灵心澜` | Steady timbre, slower pace, assured tone | `高兴`, `悲伤` |

**Male (22 groups)**

| Style Category | Base Voice | Vocal Characteristics | Available Emotion Suffixes |
| :--- | :--- | :--- | :--- |
| Broadcast / Explanation | `灵阅川` | Deep resonant timbre, formal steady intonation | `高兴`, `悲伤`, `生气`, `恐惧`, `厌恶` |
| Broadcast / Explanation | `灵卓然` | Rich timbre, standard pronunciation, objective tone | `悲伤`, `恐惧` |
| Broadcast / Explanation | `灵犀言` | Deep resonant timbre, measured diction | `悲伤`, `生气` |
| Broadcast / Explanation | `灵决冥` | Precise articulation, calm flat intonation | `生气`, `恐惧`, `厌恶` |
| Broadcast / Explanation | `灵嘉肴` | Bright timbre, standard pronunciation, measured tone | `中性`, `恐惧` |
| Broadcast / Explanation | `灵浅忧` | Bright timbre, clear objective diction | `高兴`, `悲伤`, `恐惧`, `厌恶` |
| Broadcast / Explanation | `灵妙声` | Standard pronunciation, clear bright timbre (listed as male in upstream catalog) | `中性`, `悲伤` |
| Narration / Storytelling | `灵亦尘` | Warm timbre, natural conversational style | `中性`, `恐惧` |
| Narration / Storytelling | `灵言澈` | Warm timbre, steady narrative delivery | `中性`, `高兴` |
| Narration / Storytelling | `灵孤影` | Steady timbre, plain even intonation | `中性` |
| Narration / Storytelling | `灵信远` | Clear warm timbre, relaxed tone | `高兴`, `悲伤`, `生气`, `惊讶`, `恐惧` |
| Narration / Storytelling | `灵思齐` | Bright timbre, friendly steady tone | `高兴`, `悲伤`, `惊讶`, `恐惧`, `厌恶` |
| Narration / Storytelling | `灵旭扬` | Warm timbre, softer intonation | `高兴`, `悲伤`, `生气`, `惊讶`, `恐惧`, `厌恶` |
| Narration / Storytelling | `灵昭野` | Bright timbre, relaxed tone | `高兴`, `悲伤`, `厌恶` |
| Everyday Dialogue | `灵逸风` | Crisp timbre, casual relaxed intonation | `中性`, `高兴`, `悲伤`, `惊讶`, `恐惧` |
| Everyday Dialogue | `灵渊霆` | Natural relaxed tone, conversational | `高兴`, `悲伤`, `生气`, `惊讶`, `恐惧`, `厌恶` |
| Everyday Dialogue | `灵断尘` | Light intonation, crisp delivery | `高兴`, `悲伤`, `惊讶`, `恐惧`, `厌恶` |
| Everyday Dialogue | `灵寒陌` | Bright timbre, brisk pace | `高兴`, `厌恶` |
| Workplace / Communication | `灵惊鸿` | Crisp easygoing tone, conversational | `高兴`, `悲伤`, `生气`, `惊讶`, `厌恶` |
| Character Voice | `灵晓声` | Deeper timbre, calm assured tone | `中性`, `高兴`, `悲伤`, `惊讶`, `厌恶` |
| Character Voice | `灵语尘` | Deep slightly raspy timbre, suited to monologues and suspense | `中性`, `高兴`, `悲伤`, `惊讶`, `恐惧`, `厌恶` |
| Character Voice | `灵惊涛` | Nanning regional accent, everyday spoken style | `恐惧` |

</details>

---

## Part 4: FAQ (Symptom-Based Troubleshooting)

| Observed Symptom | Likely Cause | Recommended Fix |
| :--- | :--- | :--- |
| Asked to analyze emotion and intent on a short clip, but output is only `<language>\t<transcript>` | Default shortcut puts text before audio, so under `thinking=False` the model continues transcribing after the audio end token | Switch to `messages` with `audio` before `text` and no `system_prompt` (low-latency default), or enable `thinking=True` with `max_new_tokens=1024` (Section 3.2) |
| Summarizing a 5-minute recording falls back to verbatim transcription, or returns empty under `thinking=True` | Default layout drifts into transcription on long audio, while `thinking=True` can exhaust `max_new_tokens=1024` | Use `messages` with `audio` before `text`, `thinking=False`, `max_new_tokens=512`, and `no_repeat_ngram_size=10` (Section 3.2); if thinking is required, raise `max_new_tokens` further |
| After switching to audio-first layout, short multilingual clips omit language ID or replies feel too brief | An extra generic `system_prompt` interferes with language detection; non-thinking replies are terse by default | Remove the extra `system_prompt`; append a short bullet-point instruction to the user text if more detail is needed (Section 3.2) |
| `result.text` is empty under `thinking=True` and `spoken_dialogue` returns `audio=None` | Reasoning exhausted `max_new_tokens` (default `512`) before emitting `</think>` | Raise `max_new_tokens` to at least `1024` and check `finish_reason == "length" and not result.text` |
| A two-sentence spoken Q&A answer turns into an overly long clip | No plain-speech constraint in `spoken_dialogue`, so Thinker emitted Markdown with asterisks, lists, and formulas | Add a plain-speech instruction in `system_prompt` forbidding Markdown and math symbols (Section 3.3) |
| Passing `hotwords=[...]`, `cfg_scale=`, or `ddpm_steps=` raises no error yet changes nothing | `model.generate()` accepts `**kwargs` without forwarding them | Embed ASR vocabulary inside `text` (Section 3.4), and pass Talker parameters via `BailingModel.generate(model._get_talker(), ...)` (Section 3.6) |
| Calling `model._get_talker().generate(..., instruct=...)` raises `TypeError` | `Talker.generate()` already constructs and passes `instruct` internally | Call the parent method `BailingModel.generate(model._get_talker(), ...)` instead |
| Spoken reply reads `[chuckles warmly]` or `(smiling)` aloud verbatim | `system_prompt` lacked a strict whitelist, so Thinker invented unregistered tags | List the 14 official tags explicitly in `system_prompt` and forbid inventing other brackets (Section 3.5) |
| Direct Talker call with a bound speaker embedding ignores style shifts or sounds overly sharp | Bound speaker embeddings restrict prosodic range; overly high pitch settings in structured templates push pitch too high | Use `use_zero_spk_emb=True` with an English style prompt; if fixed-speaker nuanced control is required, switch to `Ming-3.0-tts-tiny (7.9B)` |
| Reading a long article with a text style description garbles or loops near the end | Style instructions skip the ~24-unit auto-chunker and hit the single-call context ceiling | Split into short sentences externally, or use the two-step anchor workflow on `Ming-3.0-tts-tiny (7.9B)` |
| Cloned long-form audio occasionally has loud intake breaths | Heavy breathing at individual fragment boundaries | Re-run affected fragments with a different seed, or switch to `Ming-3.0-tts-tiny (7.9B)` with gentle edge trimming and room-tone bedding |

---

## Reference Audio Licenses & Related Guides

- `sample-en-context.mp3`: CC0 1.0, trimmed from [File:Nicky Case Words.wav](https://commons.wikimedia.org/wiki/File:Nicky_Case_Words.wav)
- Local deployment guide: [Ming-3.0-audio-tiny on Apple Silicon Mac (MLX-Audio) Deployment Guide](../../local-deploy/ming-3.0-audio/mac-mlx-ming-3-0-audio-tiny.ipynb)
- Related guides in this series: [Ming-3.0-tts-tiny (7.9B) Usage & Prompting Guide](../ming-3.0-tts-tiny/ming-3-0-tts-tiny.ipynb) · [Ming-3.0-tts-0.5B Usage & Prompting Guide](../ming-3.0-tts-0.5b/ming-3-0-tts-0-5b.ipynb) · [Ming-3.0-asr-tiny (~8.6B–9B) Usage & Prompting Guide](../ming-3.0-asr-tiny/ming-3-0-asr-tiny.ipynb)
