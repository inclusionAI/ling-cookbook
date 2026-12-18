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

# Ming-3.0-tts-tiny (7.9B) Usage & Prompting Guide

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
> GitHub's web viewer strips inline `<audio>` players inside `.ipynb` files. To play all embedded audio samples directly in the browser, open this guide in [nbviewer](https://nbviewer.org/github/inclusionAI/ling-cookbook/blob/main/guide/model-usage/ming-3.0-tts-tiny/ming-3-0-tts-tiny.ipynb) or in local JupyterLab.

> [!TIP]
> This guide documents practical usage patterns and observed limits rather than a single universal recipe. For production workloads, you can obtain API access at [ant-ling.com](https://www.ant-ling.com/) or [maas.antdigital.com/models](https://maas.antdigital.com/models/) and run evaluations against your own tasks to compare options.

This guide is for developers who already have `Ming-3.0-tts-tiny (7.9B)` running and covers practical ways to control voice identity, prosody, pauses, cross-lingual cloning, and long-form synthesis. If you have not set up the environment yet, read the [Ming-3.0-tts on Apple Silicon Mac (MLX-Audio) Deployment Guide](../../local-deploy/ming-3.0-tts/mac-mlx-ming-3-0-tts.ipynb) first.

---

## Part 1: Problem & Background

Compared with text-only LLMs, speech synthesis models have less uniform interfaces, prompting habits, and output behavior. Even on the same model, switching speakers, changing a control mode, or stretching a passage from 20 words to 200 words can shift audio quality noticeably. Reaching consistent output usually takes a few iterations across reference audio preparation, prompt wording, and sampling settings.

`Ming-3.0-tts-tiny (7.9B)` is a Mixture-of-Experts (MoE) speech synthesis model with roughly 7.9B total parameters and ~1.3B active parameters per inference step. It supports multilingual synthesis, zero-shot voice cloning, natural-language voice design, emotion and basic prosody controls, and two-speaker podcast dialogue.

This guide is based on the following model and framework:

- Model: 8-bit quantized `Ming-3.0-tts-tiny (7.9B)` (precision notes also reference BF16 full-precision `Ming-3.0-tts-tiny (7.9B)`)
- Framework: `mlx-audio 0.6.11` (`mlx-audio`-specific interfaces and defaults are called out where relevant)

---

## Part 2: Quick Reference

### Do's and Don'ts

The table below pairs common tasks side by side for quick troubleshooting.

| Scenario | Do | Don't | Impact |
| :--- | :--- | :--- | :--- |
| Preparing reference audio for voice cloning | Use a 5–10 s dry single-speaker clip at 44.1 kHz or higher, with complete sentences, no clipping, no internal pauses longer than 1 s, peak level between -6 and -3 dBFS, and ~300 ms of natural room tone at both ends (do not pad pure digital zeros) | Use low-sample-rate clips with background music, mid-sentence cuts, clipped or very quiet recordings, or trailing silence longer than 1 s | Noise, clipping, incomplete phrasing, and silence padding directly affect continuation quality. Trailing silence over 1 s can cut generation off around ~1 s; background music or low sample rates increase harshness; 0 ms tight crops occasionally leak onset artifacts, whereas ~300 ms of natural room tone is safer |
| Producing strong prosodic contrast without locking onto one specific person's voice | Omit `ref_audio` and `spk_emb`, and describe the style directly in natural language | Bind a relatively flat preset speaker (such as `US_Emma` or `灵小柔`) first and then try to force dramatic `freeform` shifts on top | Speaker embeddings constrain the prosodic range. Binding a flat preset pulls dramatic instructions back toward even reading; omitting speaker vectors yields much wider pitch, pause, and stress contrast |
| Preserving a specific voice while adjusting sentence-level emotion and tone | Pass only `spk_emb` (or `ref_audio`) without `ref_text`, and test which control channel works best for that speaker | Keep passing `ref_text` in `emotion`, `basic`, or `freeform` modes, or assume every speaker reacts identically to one control mode | `ref_text` locks the model onto the reference clip's original pacing and emotion, and speakers differ in how strongly they respond to `freeform` vs structured controls. Keeping `ref_text` often cancels out new emotion prompts, and picking the wrong control mode weakens the shift |
| Cloning a recording while keeping its original emotion and pace | Prepare a clean 5–10 s clip that already carries the target emotion and pace, then continue with `task="seed"` | Feed a fast, high-energy clip and try to push it into a slow, gentle bedtime tone with text instructions alone | The model follows strong acoustic traits in reference audio closely. Pushing a high-energy reference in the opposite direction via text usually snaps back toward the source delivery and sounds strained |
| Writing style prompts | Test plain synthesis without a style prompt first; when tuning, write short concrete descriptions, and try English prompts even for Chinese target text | Stuff long multi-sentence paragraphs into a prompt, or write meta-rules like "keep the same voice and do not change speakers" | Short, concrete phrasing is followed more reliably, and English style prompts are often more stable even when speaking Chinese. Long rules and meta-instructions tend to interfere with generation |
| Controlling pauses and local vocalizations | Use standard commas, periods, and ellipses (`...` / `……`) for pauses, and use only the 14 official case-sensitive ASCII bracket tags | Invent custom tags like `[Pause]`, `(lowering voice)`, `(laughter)`, or SSML markup | Unregistered tags are not in the model vocabulary. Custom bracket notes are frequently read aloud verbatim or silently ignored |
| Handling line breaks and paragraphs in input text | Strip all newline characters (`\n`) and replace them with periods or commas before synthesis | Leave newline characters inside the input text | Newlines interfere with the stop detector in `Ming-3.0-tts-tiny (7.9B)` and can cut audio off around ~1.2 s |
| Cloning a voice to read a long article | Split on periods and commas into short clauses (~7–16 English words, or ~16–38 Chinese characters) and pass only the original reference clip to every chunk | Pass a full multi-paragraph article to `task="seed"` in one call, or feed the previous generated chunk back into `ref_audio` | Single calls hit a default ~20 s length ceiling, and cascading generated audio amplifies tiny acoustic errors at every step. One-shot input truncates around ~20 s or drags trailing silence; cascading generated tails causes speedup, voice drift, or repetition loops |
| Reading a long article from a text description without reference audio | Generate the first sentence with `voice_design`, verify its quality, and anchor every remaining short chunk to that first clip via `task="seed"` | Pass only a text style description for every chunk without fixing an audio reference | Without an audio anchor, the model samples a different speaker voice on each call, making a long passage sound like speakers are changing every sentence |
| Cross-lingual voice cloning | Prefer Chinese references speaking English or Japanese; when reading multi-sentence Chinese from a foreign reference, generate one clean Chinese anchor sentence first and clone from it | Feed a Japanese or English reference directly into dozens of Chinese chunks without an intermediate anchor | Cross-lingual quality is asymmetric, and the language transition at the reference tail repeats on every chunk. Direct chunking from a foreign reference introduces odd onset artifacts on Chinese segments |
| Reducing sharp metallic high-frequency artifacts | Use `cfg_scale=1.6–1.8`, or apply runtime cosine CFG decay from 2.4 down to 1.2 | Push both `cfg_scale` (≥ 2.7) and `temperature` (≥ 0.8) high at once, or repeatedly reuse high-CFG outputs as new references | High guidance and temperature distort soft breathy sounds, and feeding high-CFG audio back as reference compounds harsh 6–10 kHz metallic spikes |

### Choosing an Approach by Task

| Your Task | Recommended Approach |
| :--- | :--- |
| Design a brand-new voice from scratch and add emotional variation | Reference audio: omit `ref_audio` and `spk_emb`<br>Task: `task="freeform"` or `task="voice_design"`<br>Prompt: state gender, vocal texture, and pacing clearly |
| Read everyday text with a preset voice and insert sighs, laughter, or pauses | Reference audio: none required<br>Task: `task="ip"`<br>Text: use standard punctuation and the 14 official bracket tags |
| Preserve a preset voice while producing noticeable emotional or prosodic shifts | Voice choice: pick an expressive voice (for example, `UK_George`, `US_James`, `悟空`, or `皮六`)<br>Reference: pass `spk_emb` without `ref_text`<br>Task: test one sentence with both `freeform` and low-level multi-attribute JSON, then use whichever responds better |
| Craft a brand-new character voice without an existing recording, then deliver multiple consistent lines | Batch crafting: omit reference audio and run `task="voice_design"` across 6–8 `seed` values<br>Anchor prep: pick the best 5–10 s complete-sentence candidate and normalize it per Section 3.3<br>Consistent delivery: switch to `task="seed"` anchored to that single clip for all subsequent lines |
| Clone a recording to read a multi-hundred-word article cleanly | Reference prep: 5–10 s clean 44.1 kHz dry audio, peak -6 to -3 dBFS, ~300 ms natural room tone at edges<br>Text prep: remove `\n`, split at periods and commas into short clauses (~7–16 English words / 16–38 Chinese chars)<br>Reference audio: pass only the original reference clip to every chunk<br>Task: `task="seed"` with dynamic `max_tokens`<br>Post-processing: gentle edge trimming and a continuous spectral-matched room-tone bed |
| Clone a recording while shifting the emotion of a single line | Primary option: record or select a clean 5–10 s clip already carrying the target emotion and run `task="seed"`<br>Fallback option: pass only `spk_emb` (omit `ref_text`) and test `freeform` vs low-level multi-attribute JSON |
| Read multi-sentence or long-form Chinese using a Japanese or English reference clip | Step 1: synthesize one clean Chinese sentence from the foreign reference<br>Audio prep: trim any soft onset transition noise from that Chinese clip<br>Task: run `task="seed"` on all remaining Chinese chunks anchored to that first Chinese clip |
| Guide specific pronunciation habits (such as crisper English `/t/` releases or particular stress patterns) | Prompt: describe the articulation concisely (prefer English prompts for English text)<br>Audio post-processing: if voiceless consonants still sound soft, add mild 5.5–8.5 kHz transient enhancement |

---

## Part 3: Detailed Walkthrough

All code examples below run on 8-bit quantized `Ming-3.0-tts-tiny (7.9B)`. Load the model once and prepare neutral speaker anchors for reuse across Sections 3.1 and 3.2:

```{code-cell}
# Purpose: Load 8-bit quantized Ming-3.0-tts-tiny (7.9B) and prepare reusable speaker embeddings for preset voices.
# Focus: Load the model and speaker encoder once, then store US_Emma, US_James, and 悟空 embeddings in anchors for Sections 3.1 and 3.2.
from pathlib import Path
import json
import math
import re
import mlx.core as mx
import numpy as np
import soundfile as sf
from mlx_audio.tts.utils import load_model
from mlx_audio.tts.models.lingv3_tts.speaker import SPEAKER_SUBPATH, SpeakerEncoder

SR = 44100
OUT_DIR = Path("outputs/ming_3_0_tts_tiny_usage")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "mlx-community/Ming-3.0-tts-tiny-8bit"  # Replace with local model directory if downloaded
tts = load_model(MODEL_ID)
spk_enc = SpeakerEncoder(Path(tts.config.model_path) / SPEAKER_SUBPATH)

# Generate short neutral clips for preset voices and extract reusable speaker embeddings
neutral_en = "The evening breeze drifted across the ridge, slowly turning the distant clouds gold."
neutral_zh = "傍晚的风从山口吹过来，远处的云慢慢染成了金色。"
anchors = {}
for key, voice_name, sample_txt in [
    ("emma", "US_Emma", neutral_en),
    ("james", "US_James", neutral_en),
    ("wk", "悟空", neutral_zh),
]:
    res = next(tts.generate(
        sample_txt, task="ip", voice=voice_name,
        cfg_scale=2.0, ddpm_steps=15, temperature=0.0, seed=42,
    ))
    wav_path = OUT_DIR / f"anchor_{key}.wav"
    sf.write(wav_path, np.array(res.audio, dtype=np.float32), res.sample_rate)
    anchors[key] = spk_enc(str(wav_path), res.sample_rate)
```

+++

### 3.1 Separating Voice Identity from Line-Level Delivery

Splitting "who is speaking" from "how this line is delivered" makes prompts easier to control:

- Who is speaking (timbre): traits such as gender, vocal warmth, brightness, or rasp. Define this once during voice design or fix it with a reference clip.
- How this line is delivered (prosody): traits such as excitement, lowered suspense, slow pacing, or playful inflection. Keep these in line-level instructions so they can change from sentence to sentence.

When you do not need to lock onto one fixed person's voice, simply omit `ref_audio` and `spk_emb`. Removing speaker constraints allows much larger pitch, pause, and emphasis variation.

```{code-cell}
# Purpose: Compare binding a flat preset speaker embedding (US_Emma) vs omitting speaker embeddings under the same style prompt.
# Focus: Only spk_emb differs between the two calls; listen for the wider pacing, pause, and pitch contrast in Example 1B.
text = "Pushing open the heavy wooden door, the room stood dead silent, with only the old wall clock ticking slowly in the corner."
inst_story = "An expressive classic storyteller voice with dramatic pitch rises and falls, slowing down and dropping low for suspense before emphasizing the turn."

# Matches [Example 1A / Baseline] below: bound US_Emma embedding + freeform (en-vc-01-dont-bound-emma.mp3)
res_dont = next(tts.generate(
    text, task="freeform", spk_emb=anchors["emma"], instruct=inst_story, lang_code="en",
    cfg_scale=2.1, ddpm_steps=20, temperature=0.3, seed=42,
))
sf.write(OUT_DIR / "en_vc_01_dont_bound.wav", np.array(res_dont.audio, dtype=np.float32), SR)

# Matches [Example 1B / Recommended] below: omit spk_emb and ref_audio (en-vc-01-do-unconstrained-freeform.mp3)
res_do = next(tts.generate(
    text, task="freeform", instruct=inst_story, lang_code="en",
    cfg_scale=2.1, ddpm_steps=20, temperature=0.3, seed=42,
))
sf.write(OUT_DIR / "en_vc_01_do_unconstrained.wav", np.array(res_do.audio, dtype=np.float32), SR)
```

| ID | Setup | Role | Preview & File | Listening Notes |
| :--- | :--- | :--- | :--- | :--- |
| Example 1A | Bound `US_Emma` speaker embedding + `freeform` | Baseline (weaker) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-vc-01-dont-bound-emma.mp3"></audio><br>[en-vc-01-dont-bound-emma.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-vc-01-dont-bound-emma.mp3) | Pulled back toward neutral reading by the speaker embedding (6.6 s) |
| Example 1B | No speaker embedding + same `freeform` prompt | Recommended (better) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-vc-01-do-unconstrained-freeform.mp3"></audio><br>[en-vc-01-do-unconstrained-freeform.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-vc-01-do-unconstrained-freeform.mp3) | Noticeably slower suspenseful pacing (8.7 s), deeper pauses, and stronger emphasis |

+++

### 3.2 Choosing Control Modes and Prompt Language per Speaker

When you must keep a specific speaker's voice while changing sentence-level emotion, follow three rules:

- Omit `ref_text`: pass only `spk_emb` (or `ref_audio`) without `ref_text`, or the model will continue the source clip's original pacing and emotion.
- Match the control mode to the speaker: the high-level `generate()` API in `mlx-audio 0.6.11` treats `emotion`, `basic`, `dialect`, `freeform`, and `voice_design` as mutually exclusive tasks. Different speakers react differently: for example, `悟空` and the CC0 Mandarin speaker `Edmund` respond well to `freeform`, whereas voices such as `US_James` or `皮六` respond more weakly to `freeform` suspense prompts and show a clearer shift when using low-level multi-attribute JSON (specifying emotion, speed, pitch, and volume together). Test one line on both channels whenever onboarding a new voice.
- Try English style prompts even for Chinese text: when reading Chinese sentences, writing `freeform` style descriptions in English is often more stable and produces clearer prosodic swings than equivalent Chinese prompts.

```{code-cell}
# Purpose: Demonstrate two controlled comparisons while preserving speaker identity (no ref_text):
#          1) Same Chinese voice (悟空) on Chinese text with a Chinese prompt vs an English prompt;
#          2) Same English voice (US_James) with freeform vs low-level multi-attribute JSON (mlx-audio specific).
# Focus: Omit ref_text in every call so original pacing is not locked; notice how multi-attribute JSON slows and lowers US_James more clearly.
zh_door_text = "推开那扇老旧的木门，屋里静得出奇，只有墙角那座挂钟还在慢悠悠地滴答作响。"
inst_story_zh = "传统评书说书人口吻，抑扬顿挫明显，先放慢压低制造悬念，在转折处加重语气。"
inst_story_en = "An expressive Chinese storyteller voice with dramatic pitch rises and falls, pausing for suspense before emphasizing the reveal."

# Matches [Example 2A / Baseline] below: 悟空 with Chinese freeform prompt (vc-02-compare-wukong-zh-prompt.mp3)
res_wk_zh = next(tts.generate(
    zh_door_text, task="freeform", spk_emb=anchors["wk"], instruct=inst_story_zh,
    cfg_scale=2.1, ddpm_steps=20, temperature=0.3, seed=42,
))
# Matches [Example 2B / Recommended] below: 悟空 with English freeform prompt (vc-02-do-wukong-en-prompt.mp3)
res_wk_en = next(tts.generate(
    zh_door_text, task="freeform", spk_emb=anchors["wk"], instruct=inst_story_en,
    cfg_scale=2.1, ddpm_steps=20, temperature=0.3, seed=42,
))
sf.write(OUT_DIR / "vc_02_wk_zh.wav", np.array(res_wk_zh.audio, dtype=np.float32), SR)
sf.write(OUT_DIR / "vc_02_wk_en.wav", np.array(res_wk_en.audio, dtype=np.float32), SR)

# Matches [Example 3A / Baseline] below: US_James with freeform suspense prompt (en-vc-03-dont-james-freeform.mp3)
inst_susp_en = "Lowered voice, restrained articulation, slow pace, building tense suspense."
res_james_ff = next(tts.generate(
    text, task="freeform", spk_emb=anchors["james"], instruct=inst_susp_en, lang_code="en",
    cfg_scale=2.1, ddpm_steps=20, temperature=0.3, seed=42,
))
sf.write(OUT_DIR / "en_vc_03_james_freeform.wav", np.array(res_james_ff.audio, dtype=np.float32), SR)


def generate_multi_attr_json(model, text, spk_emb, assistant_json, lang="English", cfg_scale=2.1, ddpm_steps=20, temperature=0.3, sigma=0.25, max_tokens=240, seed=42):
    """Bypass high-level single-task mutex in mlx-audio to pass combined attributes."""
    mx.random.seed(int(seed))
    enc = lambda s: model.tokenizer.encode(s, add_special_tokens=False)
    cfg = model.config.tts_config
    prefix = "<role>HUMAN</role>Please generate speech based on the following description.\n"
    if lang:
        prefix += f"Target language: {lang}.\n"
    prefix += "  speaker_1:"
    ids = enc(prefix)
    ids.append(cfg["speaker_start_token_id"])
    spk_pos = len(ids)
    ids += [cfg["audio_patch_token_id"], cfg["speaker_end_token_id"]]
    ids += enc("\n Text input:\n") + enc(text) + enc("<role>ASSISTANT</role>")
    ids += enc(json.dumps(assistant_json, ensure_ascii=False)) + [model.tokenizer.eos_token_id, cfg["audio_start_token_id"]]

    embeds = model.model.model.word_embeddings(mx.array([ids], dtype=mx.int32))
    embeds[0, spk_pos] = model._speaker_embeddings([], spk_emb)[0].astype(embeds.dtype)

    cache = model.model.make_cache()
    history = mx.zeros((1, model.history_size, model.latent_dim), mx.float32)
    latents = []
    minimum = int(cfg.get("minimum_decode_steps", 13))
    threshold = float(cfg.get("stop_threshold", 0.5))
    for _ in range(max_tokens):
        hidden = model.model.model(inputs_embeds=embeds, cache=cache)[:, -1:]
        sampled = model.flowloss.sample(
            hidden, history, cfg=cfg_scale, patch_size=model.patch_size,
            sigma=sigma, temperature=temperature, steps=ddpm_steps,
        )
        latents.append(sampled)
        if len(latents) >= minimum and bool(mx.softmax(model.stop_head(hidden).astype(mx.float32), axis=-1)[0, 0, 1] > threshold):
            break
        embeds = model.linear_proj_audio(sampled.astype(hidden.dtype))
        history = mx.concatenate([history[:, model.patch_size:], sampled], axis=1)
        mx.eval(embeds, history, [s.state for s in cache])

    speech, _, _ = model.audio.decode(
        mx.concatenate(latents, axis=1).astype(model.audio.decoder.fc1.weight.dtype),
        use_cache=False, last_chunk=True,
    )
    mx.eval(speech)
    return np.array(speech[0].astype(mx.float32), dtype=np.float32)


# Matches [Example 3B / Recommended] below: US_James with low-level multi-attribute JSON (en-vc-03-do-james-json.mp3)
# Note: The trained structured schema uses Chinese attribute keys and enum values even when generating English speech.
js_suspense = {
    "audio_sequence": [{
        "序号": 1, "说话人": "speaker_1", "方言": None,
        "情感": "恐惧", "风格": "Lowered voice, restrained articulation, deliberately holding pauses at commas to build tense suspense.",
        "语速": "慢速", "基频": "低", "音量": "低",
        "BGM": {"Genre": None, "Mood": None, "Instrument": None, "Theme": None, "ENV": None, "SNR": None},
        "IP": None,
    }]
}
sf.write(OUT_DIR / "en_vc_03_james_json.wav", generate_multi_attr_json(tts, text, anchors["james"], js_suspense, lang="English"), SR)
```

| ID | Setup | Role | Preview & File | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Example 2A | `悟空` + Chinese `freeform` prompt (Chinese text) | Baseline (ZH prompt) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/vc-02-compare-wukong-zh-prompt.mp3"></audio><br>[vc-02-compare-wukong-zh-prompt.mp3](../../../resources/assets/model-usage/ming-3.0-speech/vc-02-compare-wukong-zh-prompt.mp3) | Chinese storytelling prompt driving a Chinese sentence |
| Example 2B | `悟空` + English `freeform` prompt (Chinese text) | Recommended (better) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/vc-02-do-wukong-en-prompt.mp3"></audio><br>[vc-02-do-wukong-en-prompt.mp3](../../../resources/assets/model-usage/ming-3.0-speech/vc-02-do-wukong-en-prompt.mp3) | Equivalent English prompt driving the same Chinese sentence with steadier prosodic contrast |
| Example 3A | `US_James` + `freeform` suspense prompt | Baseline (weaker) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-vc-03-dont-james-freeform.mp3"></audio><br>[en-vc-03-dont-james-freeform.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-vc-03-dont-james-freeform.mp3) | Faster pace (5.0 s) and normal volume; tension stays mild |
| Example 3B | `US_James` + low-level multi-attribute JSON | Recommended (better) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-vc-03-do-james-json.mp3"></audio><br>[en-vc-03-do-james-json.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-vc-03-do-james-json.mp3) | Combining emotion, slow speed, low pitch, and low volume slows delivery (6.0 s) and lowers level while keeping the same speaker |

+++

### 3.3 Preparing and Preprocessing Reference Audio

Many cloning artifacts—noise, dropped opening words, style drift, and early cutoffs—come from the reference audio rather than the prompt. Before cloning with `Ming-3.0-tts-tiny (7.9B)`, prepare reference clips against this checklist:

- Length and completeness: 5–10 s containing complete sentences; do not slice mid-word or mid-clause.
- Sample rate and cleanliness: 44.1 kHz or higher, dry single speaker, free of background music, room noise, or overlapping voices.
- Level and clipping: no clipping; normalize peak level to -6 to -3 dBFS (for example, -4.5 dBFS) and avoid overly quiet clips.
- Silence edges: no internal pauses longer than 1 s, and especially no trailing silence longer than 1 s (which triggers early cutoff around ~1 s). Leave ~300 ms of natural room tone at the start and end (prefer keeping 300 ms of original room tone when trimming; if the clip is already tight-cropped, pad with matched low-level room tone rather than pure digital zeros).

```{code-cell}
# Purpose: Convert raw reference audio to 44.1 kHz mono, trim excess silence, normalize peak to -4.5 dBFS,
#          and pad 300 ms of matched low-level room tone at the start and end.
# Focus: Never concatenate pure zeros; matched low-level room tone avoids both 0 ms onset artifacts and > 1 s early cutoffs.
import subprocess

def prepare_ref_audio(
    src_path: str,
    dst_path: str,
    target_sr: int = SR,
    target_peak_dbfs: float = -4.5,
    pad_ms: int = 300,
) -> None:
    tmp = Path(dst_path).with_suffix(".tmp44k.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", src_path, "-ac", "1", "-ar", str(target_sr), "-c:a", "pcm_f32le", str(tmp)],
        check=True,
    )
    x, sr = sf.read(tmp, dtype="float32")
    tmp.unlink(missing_ok=True)
    if x.ndim > 1:
        x = x.mean(axis=1)

    # Trim excess leading/trailing silence down to active speech
    win = int(sr * 0.01)
    n = (len(x) // win) * win
    db = 20.0 * np.log10(np.sqrt(np.mean(x[:n].reshape(-1, win) ** 2, axis=1) + 1e-12))
    active = np.where(db > -48.0)[0]
    if len(active):
        s0 = max(0, int(active[0] * win) - int(sr * 0.015))
        s1 = min(len(x), int((active[-1] + 1) * win) + int(sr * 0.015))
        x = x[s0:s1].copy()

    # Normalize peak into the -6 to -3 dBFS range
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 1e-9:
        x = np.clip(x * ((10.0 ** (target_peak_dbfs / 20.0)) / peak), -0.99, 0.99).astype(np.float32)

    # Pad 300 ms of low-level matched room tone (never pure digital zeros)
    pad_n = int(sr * pad_ms / 1000.0)
    rng = np.random.default_rng(42)
    quiet_rms = float(np.percentile(np.abs(x), 8)) if len(x) else 1e-4
    noise_level = float(np.clip(quiet_rms * 0.25, 1e-5, 10.0 ** (-52.0 / 20.0)))
    lead = rng.standard_normal(pad_n).astype(np.float32) * noise_level
    tail = rng.standard_normal(pad_n).astype(np.float32) * noise_level
    fn = min(len(x) // 4, int(sr * 0.015))
    if fn > 4:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fn, dtype=np.float32)))
        x[:fn] *= ramp
        x[-fn:] *= ramp[::-1]

    out = np.concatenate([lead, x, tail]).astype(np.float32)
    sf.write(dst_path, out, sr, subtype="PCM_16")
    dur = len(out) / sr
    print(f"Saved prepared reference: {dst_path} | sr={sr} Hz | dur={dur:.2f}s (recommended 5-10 s)")

# Matches [Example 4B / Recommended] (en-ref-01-do-pad-300ms.mp3), [Example 5B / Recommended] (en-ref-02-do-44k-dry.mp3),
# and [Example 6B / Recommended] (en-ref-03-do-fullspec-44k-lf.mp3) below.
# prepare_ref_audio("raw_speaker.wav", str(OUT_DIR / "ref_clean_44k.wav"))
```

| ID | Comparison | Role | Preview & File | Listening Notes |
| :--- | :--- | :--- | :--- | :--- |
| Example 4A | Reference with 1.5 s trailing silence | Baseline (problematic ref) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-ref-01-dont-longtail-1500ms.mp3"></audio><br>[en-ref-01-dont-longtail-1500ms.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-ref-01-dont-longtail-1500ms.mp3) | Terminates prematurely at ~1.0 s with silence |
| Example 4B | Reference with 300 ms room-tone padding (44.1 kHz, -4.5 dBFS) | Recommended (clean ref) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-ref-01-do-pad-300ms.mp3"></audio><br>[en-ref-01-do-pad-300ms.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-ref-01-do-pad-300ms.mp3) | Reads the full sentence cleanly (6.1 s) with crisp start and stop |
| Example 5A | 16 kHz low-sample-rate reference with mild background music | Baseline (problematic ref) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-ref-02-dont-16k-bgm.mp3"></audio><br>[en-ref-02-dont-16k-bgm.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-ref-02-dont-16k-bgm.mp3) | Drops the opening word ("By") and carries low-bandwidth coloration and background tone into speech |
| Example 5B | 44.1 kHz clean dry reference | Recommended (clean ref) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-ref-02-do-44k-dry.mp3"></audio><br>[en-ref-02-do-44k-dry.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-ref-02-do-44k-dry.mp3) | Clean voice texture, full high-frequency detail, every word intact |
| Example 6A | ~134-word passage: legacy 24 kHz 0 ms tight-cropped reference | Baseline (legacy ref) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-ref-03-dont-legacy-24k-lf.mp3"></audio><br>[en-ref-03-dont-legacy-24k-lf.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-ref-03-dont-legacy-24k-lf.mp3) | Leaks stray onset syllables at the start and shows slightly lower speaker consistency across segments |
| Example 6B | ~134-word passage: 44.1 kHz full-spec reference | Recommended (clean ref) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-ref-03-do-fullspec-44k-lf.mp3"></audio><br>[en-ref-03-do-fullspec-44k-lf.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-ref-03-do-fullspec-44k-lf.mp3) | Clean opening, steadier timbre and pacing across the whole passage (40.6 s) |

+++

### 3.4 Crafting a Distinctive, Consistent Character Voice

When neither preset voices nor external recordings match your target character, `Ming-3.0-tts-tiny (7.9B)` supports three ways to build and anchor a custom voice (for speaker blending, `.npy` saving, and `ffmpeg` DSP scripts, see [Step 5 of the deployment guide](../../local-deploy/ming-3.0-tts/mac-mlx-ming-3-0-tts.ipynb)):

- Batch-design, select, and anchor as a cloning reference: omit reference audio, run `task="voice_design"` with a concise description across 6–8 `seed` values to generate 5–10 s complete-sentence candidates. Pick the best take, normalize it per Section 3.3, and anchor all later lines to that single clip via `task="seed"` (or save its 192-D `spk_emb` as `.npy`). This lets you explore unique timbres without switching speakers between lines.
- Blend two preset voices: extract two 192-D `spk_emb` vectors and apply norm-preserving linear interpolation (for example, 50/50) to create an intermediate timbre without training.
- Apply DSP effects first, then clone: for non-human textures (metallic robot, vintage radio, pitch-shifted sprite), generate a base clip, apply `ffmpeg` filtering or pitch-shifting once, and feed that processed clip plus `ref_text` into `task="seed"` so new lines inherit the texture automatically.

```{code-cell}
# Purpose: Demonstrate batch multi-seed voice crafting -> normalizing the chosen anchor -> stable multi-line continuation via task="seed",
#          compared against running voice_design independently on every line.
# Focus: Without an anchor (Example 7A), the voice shifts noticeably between lines; anchoring to one normalized take (Example 7B) keeps the speaker consistent.
style_lazy = "A relaxed young woman with a lazy, unhurried pace, gentle breathiness, and casual trailing inflection, like chatting with a close friend on a warm afternoon."
anchor_txt = "Honestly, it is way too sunny out there today, so let's just stay inside, pour some iced tea, and slowly pick out an old movie to watch."

# 1. Batch-generate 6 candidate seeds and listen to select the best take
for s in [11, 23, 37, 42, 64, 88]:
    cand = next(tts.generate(
        anchor_txt, task="voice_design", style=style_lazy, lang_code="en",
        cfg_scale=1.9, ddpm_steps=20, temperature=0.40, sigma=0.25, seed=s,
    ))
    sf.write(OUT_DIR / f"lazy_cand_seed{s}.wav", np.array(cand.audio, dtype=np.float32), SR)

# 2. Normalize the selected candidate per Section 3.3 as a reusable reference clip
crafted_ref = str(OUT_DIR / "lazy_crafted_ref.wav")
prepare_ref_audio(str(OUT_DIR / "lazy_cand_seed11.wav"), crafted_ref)

lines = [
    "Honestly, it is way too bright outside to move today, so I am making an iced coffee, sinking into the couch, and finally finishing that old movie.",
    "Let's not bother cooking a big dinner either. There are still some tomatoes and eggs in the fridge, so a quick bowl of noodles and an early night sounds perfect.",
]

# Matches [Example 7A / Baseline] below: run voice_design independently per line (en-craft-01-dont-unanchored-vd.mp3)
for idx, line in enumerate(lines):
    r_un = next(tts.generate(
        line, task="voice_design", style=style_lazy, lang_code="en",
        cfg_scale=1.9, ddpm_steps=20, temperature=0.35, sigma=0.25, seed=42 + idx * 7,
    ))
    sf.write(OUT_DIR / f"craft_unanchored_{idx}.wav", np.array(r_un.audio, dtype=np.float32), SR)

# Matches [Example 7B / Recommended] below: anchor both lines to the prepared reference via task="seed" (en-craft-01-do-crafted-clone.mp3)
for idx, line in enumerate(lines):
    r_an = next(tts.generate(
        line, task="seed", ref_audio=crafted_ref, ref_text=anchor_txt, lang_code="en",
        cfg_scale=1.8, ddpm_steps=20, temperature=0.25, sigma=0.20, seed=42 + idx,
    ))
    sf.write(OUT_DIR / f"craft_anchored_{idx}.wav", np.array(r_an.audio, dtype=np.float32), SR)
```

| ID | Setup | Role | Preview & File | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Example 7A | Independent `voice_design` per line (no audio anchor) | Baseline (speaker drifts) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-craft-01-dont-unanchored-vd.mp3"></audio><br>[en-craft-01-dont-unanchored-vd.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-craft-01-dont-unanchored-vd.mp3) | Audible speaker shift between the two lines |
| Example 7B | Batch craft → normalize selected take → `task="seed"` continuation | Recommended (better) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-craft-01-do-crafted-clone.mp3"></audio><br>[en-craft-01-do-crafted-clone.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-craft-01-do-crafted-clone.mp3) | Both lines keep the same relaxed afternoon voice and consistent timbre |

+++

### 3.5 Pauses, Paralinguistic Tags, and Pronunciation Habits

`Ming-3.0-tts-tiny (7.9B)` has no dedicated pause tokens, emphasis tags, or SSML markup. To control pauses and non-speech vocalizations inside a sentence, rely strictly on two verified mechanisms:

- Standard punctuation: commas, periods, and ellipses (`...` / `……`) are the most reliable pause controls without side effects. Em-dashes and lone exclamation marks produce weaker contrast. Never leave newline characters (`\n`) in the text.
- The 14 official case-sensitive ASCII bracket tags (triggered directly in `paralinguistic`, `ip`, or `freeform` modes without extra reference audio):
  - `[Breathing]`, `[Cough]`, `[Sigh]`, `[Laughter]`, `[Uhm]`
  - `[Surprise-ah]`, `[Surprise-oh]`
  - `[Dissatisfaction-hnn]`, `[Confirmation-en]`
  - `[Question-ei]`, `[Question-ah]`, `[Question-en]`, `[Question-oh]`, `[Question-huh]`

To describe specific pronunciation habits (such as crisper English `/t/` releases or particular linking), write a short, concrete description in the prompt (prefer English prompts for English text). If voiceless consonants still sound slightly soft, apply mild 5.5–8.5 kHz transient enhancement during post-processing.

One boundary to note: `Ming-3.0-tts-tiny (7.9B)` cannot enforce single-word or delimiter-scoped rules in a single pass—asking it to "stress only the word *I*" or "whisper only inside quotation marks" usually spreads across the whole sentence or has no effect. When exact timing is required, split at 2–3 natural pause points and stitch the clips (avoid splitting into 6+ tiny fragments, which makes seams audible).

```{code-cell}
# Purpose: Compare unregistered custom brackets against the 14 official tags plus ellipsis on a preset voice.
# Focus: No reference audio is needed under task="ip"; listen to Example 8A speaking "lowering voice" and "laughter" aloud verbatim,
#        whereas Example 8B produces natural sigh, hesitation, and laughter.

# Matches [Example 8A / Baseline (incorrect)] below: unregistered bracket markup (en-vc-04-dont-invalid-brackets.mp3)
s_bad = "[Pause] Just barely caught the last subway train tonight, (lowering voice) I thought for sure I would get soaked in the storm, (laughter) and then the rain stopped right as I stepped out."
res_bad = next(tts.generate(s_bad, task="ip", voice="UK_George", cfg_scale=2.0, ddpm_steps=15, temperature=0.2, seed=42))
sf.write(OUT_DIR / "en_vc_04_dont_brackets.wav", np.array(res_bad.audio, dtype=np.float32), SR)

# Matches [Example 8B / Recommended] below: standard punctuation + official 14 tags (en-vc-04-do-tags-and-punc.mp3)
s_ok = "[Sigh] Just barely caught the last subway train tonight... [Uhm] I thought for sure I would get soaked in the storm, [Laughter] and then the rain stopped right as I stepped out."
res_ok = next(tts.generate(s_ok, task="ip", voice="UK_George", cfg_scale=2.0, ddpm_steps=15, temperature=0.2, seed=42))
sf.write(OUT_DIR / "en_vc_04_do_tags.wav", np.array(res_ok.audio, dtype=np.float32), SR)
```

| ID | Setup | Role | Preview & File | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Example 8A | Unregistered `[Pause]`, `(lowering voice)`, `(laughter)` | Baseline (incorrect) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-vc-04-dont-invalid-brackets.mp3"></audio><br>[en-vc-04-dont-invalid-brackets.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-vc-04-dont-invalid-brackets.mp3) | Reads `"lowering voice"` and `"laughter"` aloud verbatim |
| Example 8B | Official tags with ellipsis `...` | Recommended (better) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-vc-04-do-tags-and-punc.mp3"></audio><br>[en-vc-04-do-tags-and-punc.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-vc-04-do-tags-and-punc.mp3) | Renders sigh, hesitation, and laughter cleanly without speaking tag names |

+++

### 3.6 Cross-Lingual Voice Cloning

When cloning a 5–10 s monolingual reference clip into a different target language, quality is asymmetric across directions:

- Chinese reference speaking English or Japanese: reliable, natural pronunciation while preserving the speaker's timbre well.
- English or Japanese reference speaking Chinese: preserves timbre and remains intelligible, but carries a noticeable foreign accent (suitable when a stylized or accented character voice is acceptable). For multi-sentence or long-form Chinese from a foreign reference, direct chunk-by-chunk continuation also introduces odd transition noises at each chunk start; use the two-step Chinese anchor workflow in Section 3.7 instead.

```{code-cell}
# Purpose: Compare both cross-lingual cloning directions (Chinese reference -> English vs Japanese reference -> Chinese).
# Focus: Pass lang_code for the target output language and lower cfg_scale to 1.8; compare accent naturalness across directions.
ref_zh = "../../../resources/assets/ming-3.0-tts/cc0-ref-zh-edmund.mp3"
ref_zh_txt = "大家好，我是杨一恒，Edmund Yeo，我是马来西亚的导演。"

ref_ja = "../../../resources/assets/ming-3.0-tts/cc0-ref-ja-udhr-female.mp3"
ref_ja_txt = "すべての人間は、生まれながらにして自由であり、かつ、尊厳と権利とについて平等である。"

# Matches [Example 9A / Recommended] below: Chinese reference (CC0) speaking English (vc-05-do-cross-zh2en-edmund.mp3)
res_zh2en = next(tts.generate(
    "The morning ferry leaves right at seven, so grab a warm coat before heading to the pier.",
    task="seed", ref_audio=ref_zh, ref_text=ref_zh_txt, lang_code="en",
    cfg_scale=1.8, ddpm_steps=20, temperature=0.25, sigma=0.20, seed=42,
))
sf.write(OUT_DIR / "vc_05_zh2en.wav", np.array(res_zh2en.audio, dtype=np.float32), SR)

# Matches [Example 9B / Comparison] below: Japanese reference (Public Domain) speaking Chinese (vc-05-warn-cross-ja2zh-udhr.mp3)
res_ja2zh = next(tts.generate(
    "清晨的渡轮七点准时出发，去码头之前记得多拿一件厚外套。",
    task="seed", ref_audio=ref_ja, ref_text=ref_ja_txt, lang_code="zh",
    cfg_scale=1.8, ddpm_steps=20, temperature=0.25, sigma=0.20, seed=42,
))
sf.write(OUT_DIR / "vc_05_ja2zh.wav", np.array(res_ja2zh.audio, dtype=np.float32), SR)
```

| ID | Setup | Role | Preview & File | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Example 9A | Chinese reference (CC0) → English | Recommended (better) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/vc-05-do-cross-zh2en-edmund.mp3"></audio><br>[vc-05-do-cross-zh2en-edmund.mp3](../../../resources/assets/model-usage/ming-3.0-speech/vc-05-do-cross-zh2en-edmund.mp3) | Natural speaker identity retention and fluent English pronunciation |
| Example 9B | Japanese reference (PD) → Chinese | Comparison (accented; use case dependent) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/vc-05-warn-cross-ja2zh-udhr.mp3"></audio><br>[vc-05-warn-cross-ja2zh-udhr.mp3](../../../resources/assets/model-usage/ming-3.0-speech/vc-05-warn-cross-ja2zh-udhr.mp3) | Preserves soft female timbre, with a noticeable Japanese accent in Mandarin |

+++

### 3.7 Long-Form Speech Synthesis

In `mlx-audio 0.6.11`, `Ming-3.0-tts-tiny (7.9B)` does not include automatic long-form chunking, and its default `max_tokens` yields roughly 20 seconds of speech (~60–75 English words, or ~100–120 Chinese characters). Passing an entire multi-paragraph article to `task="seed"` either truncates right at ~20 s or, if `max_tokens` is simply raised, drags long trailing silence or loops.

Also **never feed previously generated audio back into `ref_audio`** (neither the full clip nor its trailing few seconds). Even minor speedups or metallic artifacts compound across chunks, causing voice drift or repetition loops.

The reliable recipe is to **split the passage into short clauses and pass only the original reference clip to every chunk**, combined with six refinements:

- Split on periods and commas into short clauses (~7–16 English words, or 16–38 Chinese characters): splitting only on periods leaves long sentences that speed up or turn metallic near the end. Insert punctuation-aware pauses between chunks (~80 ms after commas, ~200 ms after periods, ~250 ms after question or exclamation marks).
- Compute `max_tokens` dynamically per chunk: budget conservatively for slow narration (down to ~1.3 English words/s, or ~2.2 Chinese chars/s, plus 40–50 tokens of headroom) so deliberate, slow narrators never clip the last few words.
- Quality-check the first sentence when starting without a reference clip: if the initial `voice_design` take truncates before finishing `ref_text` or has abnormal pacing/silence, every subsequent chunk anchored to it either stops prematurely (~1 s) or repeats the missing tail of `ref_text` on every chunk. Try up to 3 seeds and reject takes outside normal speaking rate, quieter than `-34 dBFS`, or with trailing silence over 3.5 s.
- Trim edges gently and lay a continuous spectral-matched room-tone bed: aggressive trimming (`-45 dBFS` with only 40 ms pad) clips soft leading consonants (`/s/`, `/h/`) and natural breaths, while fixed `-65 dBFS` white noise gaps sound like the room drops out between sentences. Trim with `-55 dBFS` and 100 ms lead padding, synthesize a continuous background bed from the quietest 8% frames of the reference clip, and gently align chunk loudness toward the median (clamped to `±4 dB`).
- Apply runtime cosine CFG decay from `2.4` down to `1.2` (no edits to `mlx-audio` source): higher CFG early preserves prosodic expressiveness, while decaying to 1.2 reduces 6–10 kHz metallic harshness.
- Use a Chinese intermediate anchor for cross-lingual long-form Chinese: when reading long Chinese from a Japanese or English reference, synthesize one clean Chinese sentence first, trim any soft onset noise, and anchor all subsequent Chinese chunks to that clip. This eliminates repetitive cross-lingual onset artifacts and improves pronunciation at the cost of a slight dip in similarity to the original foreign reference.

> [!NOTE]
> For very soft female voices, if cosine CFG starting at 2.4 feels slightly forceful, lower `cfg_start` from 2.4 to 2.0.

Below are the five core helper functions ready for direct use:

```{code-cell}
# Purpose: Provide the 5 core helpers for stable long-form English synthesis (clause splitting, dynamic token budget,
#          gentle edge trimming, runtime cosine CFG decay, and continuous spectral-matched room-tone synthesis).
# Focus: Drop these helpers straight into a long-form loop without modifying mlx-audio source; the "Recommended" clips below use this pipeline.
def split_clauses(text: str, min_words: int = 7, max_words: int = 16) -> list[str]:
    """Strip newlines, split on sentence endings, and split sentences > max_words at commas/semicolons."""
    clean = re.sub(r"\s+", " ", text).strip()
    pieces = []
    for sent in [p.strip() for p in re.split(r"(?<=[.!?])\s+", clean) if p.strip()]:
        if len(sent.split()) <= max_words:
            pieces.append(sent)
            continue
        clauses = [p.strip() for p in re.split(r"(?<=[,;:])\s+", sent) if p.strip()]
        buf = ""
        for cl in clauses:
            if not buf or len((buf + " " + cl).split()) <= max_words:
                buf = (buf + " " + cl).strip()
            else:
                pieces.append(buf)
                buf = cl
        if buf:
            pieces.append(buf)
    chunks, buf = [], ""
    for part in pieces:
        if not buf or len((buf + " " + part).split()) <= max_words:
            buf = (buf + " " + part).strip()
        else:
            chunks.append(buf)
            buf = part
    if buf:
        if chunks and len(buf.split()) < min_words:
            chunks[-1] = chunks[-1] + " " + buf
        else:
            chunks.append(buf)
    return chunks


def dynamic_max_tokens(text: str) -> int:
    """Compute per-chunk token budget assuming slow English narration down to 1.3 words/s."""
    n_words = len(re.findall(r"[A-Za-z0-9']+", text))
    return max(160, min(360, int(n_words / 1.3 * 12.5) + 50))


def trim_edges(arr: np.ndarray, sr: int = SR, lead_db: float = -55.0, tail_db: float = -48.0, lead_pad: float = 0.10, tail_pad: float = 0.10, fade_s: float = 0.025) -> np.ndarray:
    """Trim silence gently without clipping soft leading consonants or breaths."""
    win = max(1, int(sr * 0.02))
    n = (len(arr) // win) * win
    if n == 0:
        return arr.copy()
    rms = np.sqrt(np.mean(arr[:n].reshape(-1, win) ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)
    lead_act = np.where(db > lead_db)[0]
    tail_act = np.where(db > tail_db)[0]
    if len(tail_act) == 0:
        return arr[: int(0.1 * sr)].copy()
    s0 = max(0, int((int(lead_act[0] if len(lead_act) else tail_act[0]) * win / sr - lead_pad) * sr))
    s1 = min(len(arr), int(((int(tail_act[-1]) + 1) * win / sr + tail_pad) * sr))
    out = arr[s0:s1].copy()
    fn = min(len(out) // 4, int(fade_s * sr))
    if fn > 4:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fn, dtype=np.float32)))
        out[:fn] *= ramp
        out[-fn:] *= ramp[::-1]
    return out


def install_cosine_cfg(model, cfg_start: float = 2.4, cfg_end: float = 1.2) -> None:
    """Wrap model.flowloss.sample at runtime with cosine CFG decay (no site-packages edits)."""
    from mlx_audio.tts.models.bailingmm.bailingmm import get_epss_timesteps

    fl = model.flowloss

    def sample_dynamic(hidden, history, *, cfg=2.0, patch_size=1, sigma=0.25, temperature=0.0, steps=16):
        state = mx.random.normal((hidden.shape[0], fl.latent_dim, patch_size), dtype=mx.float32).transpose(0, 2, 1)
        times = get_epss_timesteps(steps, mx.float32)
        times = times - (mx.cos(math.pi / 2 * times) - 1 + times)
        embedder = fl.cfm.model.x_embedder
        dtype = getattr(embedder, "scales", embedder.weight).dtype
        if not mx.issubdtype(dtype, mx.floating):
            dtype = embedder.bias.dtype
        for i in range(steps):
            frac = i / max(1, steps - 1)
            cfg_t = cfg_end + 0.5 * (cfg_start - cfg_end) * (1.0 + math.cos(math.pi * frac))
            current, cond, past = state.astype(dtype), hidden.astype(dtype), history.astype(dtype)
            t_arr = mx.full((current.shape[0],), times[i], dtype=dtype)
            outputs = fl.cfm.model.forward_with_cfg(current, t_arr, cond, cfg_t, past, patch_size)
            pred, uncond = mx.split(outputs, 2, axis=0)
            pred = uncond + cfg_t * (pred - uncond)
            dt = times[i + 1] - times[i]
            state = state + dt * pred.astype(mx.float32)
            if i < steps - 1:
                noise = mx.random.normal(state.shape, dtype=mx.float32)
                state = state + sigma * math.sqrt(temperature) * mx.sqrt(mx.abs(dt)) * noise
        return state

    fl.sample = sample_dynamic


def synthesize_matched_roomtone(source_audio: np.ndarray, total_samples: int, sr: int = SR) -> np.ndarray:
    """Build a continuous spectral-matched room-tone bed from the quietest 8% frames."""
    rng = np.random.default_rng(1234)
    n_fft, hop = 2048, 512
    win = np.hanning(n_fft).astype(np.float32)
    frames = [source_audio[s : s + n_fft] for s in range(0, len(source_audio) - n_fft, hop)]
    valid = [(float(np.sqrt(np.mean(f * f) + 1e-12)), f) for f in frames]
    valid = [(e, f) for e, f in valid if e > 1e-5]
    if not valid:
        return rng.standard_normal(total_samples).astype(np.float32) * (10.0 ** (-62.0 / 20.0))
    valid.sort(key=lambda x: x[0])
    quiet = valid[: max(3, int(len(valid) * 0.08))]
    mag = np.mean([np.abs(np.fft.rfft(f * win)) for _, f in quiet], axis=0)
    target_db = float(np.clip(20.0 * math.log10(float(np.median([e for e, _ in quiet]))), -66.0, -49.0))
    tile_n = sr * 2
    tile = np.zeros(tile_n + n_fft, dtype=np.float32)
    norm = np.zeros(tile_n + n_fft, dtype=np.float32)
    for s in range(0, tile_n, hop):
        seg = np.fft.irfft(mag * np.exp(1j * rng.uniform(0, 2 * math.pi, len(mag))), n=n_fft).astype(np.float32) * win
        tile[s : s + n_fft] += seg
        norm[s : s + n_fft] += win * win
    core = tile[n_fft // 2 : n_fft // 2 + tile_n] / np.maximum(norm[n_fft // 2 : n_fft // 2 + tile_n], 1e-6)
    core *= (10.0 ** (target_db / 20.0)) / max(float(np.sqrt(np.mean(core * core) + 1e-12)), 1e-9)
    return np.tile(core, int(math.ceil(total_samples / tile_n)) + 1)[:total_samples].astype(np.float32)
```

Long-form synthesis comparison previews (all using original passages and CC0 / Public Domain references):

| Comparison | Baseline (Unoptimized / Avoid) | Recommended (Better) | Listening Difference |
| :--- | :--- | :--- | :--- |
| Full article in one shot vs short clauses with fixed reference | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-lf-01-dont-tiny-full-direct.mp3"></audio><br>[en-lf-01-dont-tiny-full-direct.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-lf-01-dont-tiny-full-direct.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-lf-03-do-tiny-short-refonly.mp3"></audio><br>[en-lf-03-do-tiny-short-refonly.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-lf-03-do-tiny-short-refonly.mp3) | One-shot input truncates abruptly at 20.0 s; short clauses anchored to the original reference complete the entire passage (~69.4 s) |
| Feeding previous generated tail back into `ref_audio` | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-lf-02-dont-tiny-cascade-prevtail.mp3"></audio><br>[en-lf-02-dont-tiny-cascade-prevtail.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-lf-02-dont-tiny-cascade-prevtail.mp3) | See recommended clip above | Cascading generated tails causes severe degradation and a repetition loop midway through the passage (49.2 s, stops intelligible speech early) |
| Unanchored text design per chunk vs two-step first-sentence anchor | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-lf-05-dont-tiny-textdesign-unanchored.mp3"></audio><br>[en-lf-05-dont-tiny-textdesign-unanchored.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-lf-05-dont-tiny-textdesign-unanchored.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-lf-05-do-tiny-textdesign-twostep.mp3"></audio><br>[en-lf-05-do-tiny-textdesign-twostep.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-lf-05-do-tiny-textdesign-twostep.mp3) | Unanchored chunks change speaker voices repeatedly; anchoring to a verified first clip keeps one calm male documentary narrator throughout (~94.1 s) |
| Unchecked truncated first sentence vs QC-checked first sentence | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-hc-lf-base-suspense-fail.mp3"></audio><br>[en-hc-lf-base-suspense-fail.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-hc-lf-base-suspense-fail.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-hc-lf-v4-suspense.mp3"></audio><br>[en-hc-lf-v4-suspense.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-hc-lf-v4-suspense.mp3) | A truncated first sentence leaves trailing words in `ref_text` unspoken, causing every later chunk to repeat that missing tail (85.9 s corrupted); a QC-checked anchor delivers all 11 chunks cleanly (58.0 s) |
| Fixed `-65 dBFS` white noise & tight trim vs continuous room tone & cosine CFG | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-hc-lf-v1-science.mp3"></audio><br>[en-hc-lf-v1-science.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-hc-lf-v1-science.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-hc-lf-v4-science.mp3"></audio><br>[en-hc-lf-v4-science.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-hc-lf-v4-science.mp3) | Removes abrupt edge cuts and background dropouts between chunks while smoothing high-frequency harshness (~71.6 s) |
| Cross-lingual long Chinese: direct Japanese ref vs intermediate Chinese anchor | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/hc-lf-v1-cross-ja.mp3"></audio><br>[hc-lf-v1-cross-ja.mp3](../../../resources/assets/model-usage/ming-3.0-speech/hc-lf-v1-cross-ja.mp3) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/hc-lf-v4-cross-ja.mp3"></audio><br>[hc-lf-v4-cross-ja.mp3](../../../resources/assets/model-usage/ming-3.0-speech/hc-lf-v4-cross-ja.mp3) | Eliminates odd language-transition onset noise on every Chinese chunk and improves Mandarin clarity, with slightly lower similarity to the original Japanese clip |

+++

### 3.8 Built-In Preset Voice Catalog

`Ming-3.0-tts-tiny (7.9B)` includes built-in English and Chinese preset voices (pass `task="ip"` and `voice="<name>"` without reference audio; pass call names verbatim without translating or modifying them). Official documentation recommends starting with `US_Emma`, `UK_George`, `灵小柔`, or `灵楷`. For full upstream details, see [instructions.md](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/cookbooks/instructions.md).

#### English Voices

| Gender | Style Category | Accent | Call Name | Common Use Cases |
| :--- | :--- | :--- | :--- | :--- |
| Female | General / Assistant | American | `US_Emma` | Voice assistant, narration, product dialogue |
| Female | Narration / Storytelling | British | `UK_Charlotte` | Audiobooks, slower-paced narration |
| Male | Broadcast / Explanation | British | `UK_George` | Audiobooks, formal announcements |
| Male | General / Assistant | American | `US_James` | Everyday dialogue, English reading (`mlx-audio` default and examples) |

Note: the first three appear in the official catalog; `US_James` is available in `mlx-audio` examples and runtime calls.

#### Standard Chinese Voices (33)

Pass these call names verbatim in Chinese.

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

<details>
<summary>Expand all 49 Chinese voice groups with emotion suffixes (197 call names total, grouped by gender and style)</summary>

Pass `<base_voice>_<emotion>` verbatim in Chinese (for example, `灵惜梦_高兴` or `灵阅川_悲伤`). Do not translate the call name or suffix.

Emotion suffix legend: `中性` (neutral), `高兴` (happy), `悲伤` (sad), `生气` (angry), `惊讶` (surprised), `恐惧` (fearful), `厌恶` (disgusted).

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

<details>
<summary>Expand 8 film and animation character voice names (gender and style unannotated upstream)</summary>

These names are taken from the upstream catalog without gender or style annotations. Check copyright and compliance requirements before public or commercial use:

`蜡笔小新_野原美伢 (美伢)`, `小猪佩奇_佩奇`, `康熙王朝_康熙`, `西游记_唐僧`, `甄嬛传_四郎`, `水浒传_武松`, `水浒传_潘金莲`, `雍正王朝_雍正`

</details>

---

## Part 4: FAQ (Symptom-Based Troubleshooting)

| Observed Symptom | Likely Cause | Recommended Fix |
| :--- | :--- | :--- |
| Detailed style prompt produces almost no prosodic variation | Bound to a flat speaker embedding or mismatched control channel (such as `US_Emma` / `US_James` / `灵小柔` / `皮六` on `freeform`), or `ref_text` was also passed | Omit `spk_emb` if no fixed voice is needed; otherwise drop `ref_text`, try an expressive voice, or use low-level multi-attribute JSON (Section 3.2) |
| Bracketed stage directions are read aloud verbatim | Unregistered tags were used (such as `[Pause]`, `(lowering voice)`, `(laughter)`) | Stick strictly to the 14 official case-sensitive ASCII bracket tags in Section 3.5 |
| Audio cuts off abruptly around ~1 second | Input text contains newline characters `\n`, or reference audio has trailing silence longer than 1 s | Replace `\n` with commas or periods; trim trailing silence on reference audio to ~300 ms of natural room tone (Section 3.3) |
| Cloned audio starts with a slight noise burst, drops opening words, or sounds rough | Reference was 0 ms tight-cropped, too quiet, clipped, low sample rate, or mixed with background music | Normalize reference audio to 44.1 kHz dry speech at -6 to -3 dBFS peak with ~300 ms natural room tone at both ends (Section 3.3) |
| Output trails 10+ seconds of silence at the end | Low-volume, slow-pace multi-attribute JSON delays the stop detector | Run `trim_edges()` in post-processing with a 20–25 ms fade-out |
| Noticeable metallic or electronic harshness near the end of long chunks | Single chunks are too long, or `cfg_scale` and `temperature` are set too high | Split into ~7–16 English words (or 16–38 Chinese chars), lower `cfg_scale` to 1.6–1.8, or apply `install_cosine_cfg(tts, 2.4, 1.2)` (Section 3.7) |
| Chunk boundaries sound abruptly clipped, soft openings are cut off, or background noise drops out between sentences | Leading trim threshold is too tight (`-45 dBFS` / 40 ms), or fixed `-65 dBFS` white noise sits below real room tone | Switch to `-55 dBFS` with 100 ms lead padding and add a continuous `synthesize_matched_roomtone()` bed |
| Long articles speed up, drift off-voice, or loop halfway through | Previously generated audio was fed back into `ref_audio` | Never feed generated audio back into `ref_audio`; anchor every chunk strictly to the original reference clip |
| Long text-designed passages sound like a different speaker on every chunk | Each chunk ran `voice_design` with text alone and no audio anchor | Generate and quality-check the first sentence with `voice_design`, then anchor all remaining chunks to it with `task="seed"` |
| Subsequent chunks after a first-sentence anchor stop around ~1 s or repeat the end of the first sentence | The initial `voice_design` clip truncated before finishing `ref_text` or failed quality checks | Quality-check the first sentence across up to 3 seeds and size `max_tokens` with `dynamic_max_tokens()` |
| Cross-lingual long Chinese from a Japanese or English reference has odd onset noise on every chunk | The foreign-tail to Chinese-onset transition repeats on every chunk | Synthesize one clean Chinese sentence first (trimming any soft onset noise), then anchor all remaining Chinese chunks to that clip |

---

## Reference Audio Licenses & Related Guides

- `cc0-ref-en-nicky.mp3`: CC0 1.0, trimmed from [File:Nicky Case Words.wav](https://commons.wikimedia.org/wiki/File:Nicky_Case_Words.wav)
- `cc0-ref-zh-edmund.mp3`: CC0 1.0, source [File:Edmund Yeo - voice - ch 150127 1828.wav](https://commons.wikimedia.org/wiki/File:Edmund_Yeo_-_voice_-_ch_150127_1828.wav)
- `cc0-ref-ja-udhr-female.mp3`: Public Domain, source [File:Universal Declaration of Human Rights-jpn-Art1.ogg](https://commons.wikimedia.org/wiki/File:Universal_Declaration_of_Human_Rights-jpn-Art1.ogg)
- Local deployment guide: [Ming-3.0-tts on Apple Silicon Mac (MLX-Audio) Deployment Guide](../../local-deploy/ming-3.0-tts/mac-mlx-ming-3-0-tts.ipynb)
- Related guides in this series: [Ming-3.0-tts-0.5B Usage & Prompting Guide](../ming-3.0-tts-0.5b/ming-3-0-tts-0-5b.ipynb) · [Ming-3.0-audio-tiny (9.3B) Usage & Prompting Guide](../ming-3.0-audio/ming-3-0-audio-tiny.ipynb)
