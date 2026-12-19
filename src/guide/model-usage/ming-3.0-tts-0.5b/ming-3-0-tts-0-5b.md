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

# Ming-3.0-tts-0.5B Usage & Prompting Guide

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
> GitHub's web viewer strips inline `<audio>` players inside `.ipynb` files. To play embedded audio samples directly in the browser, open this guide in [nbviewer](https://nbviewer.org/github/inclusionAI/ling-cookbook/blob/main/guide/model-usage/ming-3.0-tts-0.5b/ming-3-0-tts-0-5b.ipynb) or in local JupyterLab.

> [!TIP]
> This guide documents practical usage patterns and observed limits rather than a single universal recipe. For production workloads, you can obtain API access at [ant-ling.com](https://www.ant-ling.com/) or [maas.antdigital.com/models](https://maas.antdigital.com/models/) and run evaluations against your own tasks to compare options.

This guide is for developers who already have `Ming-3.0-tts-0.5B` deployed and covers its suitable tasks, prompting and parameter habits, and known boundaries. If you have not set up the environment yet, read the [Ming-3.0-tts on Apple Silicon Mac (MLX-Audio) Deployment Guide](../../local-deploy/ming-3.0-tts/mac-mlx-ming-3-0-tts.ipynb) first.

---

## Part 1: Problem & Background

`Ming-3.0-tts-0.5B` is a dense speech synthesis model of roughly 0.5B parameters. Its main advantages are a small footprint (about 2.8 GB on disk and ~3 GB peak memory), fast loading, and low latency, making it suitable for memory-constrained devices or latency-sensitive workloads.

Compared with text-only LLMs, speech synthesis outputs depend heavily on the task mode and input format. Getting consistent results usually takes a few iterations across reference audio, prompt phrasing, and sampling settings. When you need subtle prosodic transitions or cleaner handling of breathy voices, consider switching to `Ming-3.0-tts-tiny (7.9B)`.

This guide is based on the following model and framework:

- Model: BF16 full-precision `Ming-3.0-tts-0.5B`
- Framework: `mlx-audio 0.6.11`

---

## Part 2: Quick Reference

### Do's and Don'ts

| Scenario | Do | Don't | Impact |
| :--- | :--- | :--- | :--- |
| Preparing reference audio for voice cloning | Use a clean, single-speaker dry clip of 5–10 s at 44.1 kHz or higher, containing complete sentences, no clipping, peak level between -6 and -3 dBFS, and ~300 ms of natural room tone at the start and end (if the original recording is already tight-cropped, leave it tight-cropped) | Use clipped clips or recordings with background music, or append pure digital zeros at the end of the reference clip | `Ming-3.0-tts-0.5B` continues directly from the acoustic state at the end of the reference audio. Clipping causes harsh distortion, and appending pure digital zeros at the end introduces high-frequency noise and lowers overall quality; keeping natural room tone or a tight crop is noticeably cleaner |
| Cloning a voice to read a long article | Keep the default `raw_text=False` and pass the full article together with the original `ref_audio` and `ref_text` | Concatenate the previous generated clip back into `ref_audio`, or manually split into chunks longer than ~100 words/characters | The default mode automatically splits text into ~24-unit short fragments (words in English, characters in Chinese) while anchoring every fragment to the original reference. Feeding generated audio back as `ref_audio` causes voice drift or repetition loops; long manual chunks tend to develop metallic artifacts near the end |
| Reading a long article from a text style description without reference audio | Use `Ming-3.0-tts-tiny (7.9B)` with the two-step workflow (design and anchor the first sentence, then clone it for the rest) | Pass a style instruction together with a full long article directly to `Ming-3.0-tts-0.5B` | Style instructions bypass the built-in automatic chunker and hit the single-call context ceiling. Passing a long article with a style instruction usually truncates around 10 seconds |
| Breathy character voices, noise-sensitive output, or designing a new voice from scratch | Prefer `Ming-3.0-tts-tiny (7.9B)`; if you want a custom voice for long-form reading on `Ming-3.0-tts-0.5B`, transfer only a clean, non-breathy narrator reference | Design heavy breathy characters directly on `Ming-3.0-tts-0.5B`, or feed a breathy reference into it for cloning | `Ming-3.0-tts-0.5B` tends to amplify high-frequency noise on soft breathiness and trailing sighs. Switching to `Ming-3.0-tts-tiny (7.9B)` reduces this noise, while transferring a clean narrator reference to `Ming-3.0-tts-0.5B` stays stable for long-form reading |
| Controlling emotion and style | Pass a style description via `instruct=ming3_instruction(style=...)` with `use_zero_spk_emb=True` for broad, distinct emotions (such as dramatic storytelling, anger, or high energy) | Use it for subtle suspense whispers, late-night gentle radio delivery, or dry sarcasm | At ~0.5B parameters, the model handles large prosodic swings better than delicate nuances. Pushing it toward subtle transitions or irony often sounds unnatural |
| Controlling pauses and local vocalizations | Use standard punctuation and the 14 official case-sensitive ASCII bracket tags directly in the text (no reference audio required) | Invent custom tags like `[Pause]`, `(laughter)`, or ask the model to stress only one specific word | Unregistered tags are not in the vocabulary and word-level emphasis rules are unsupported. Custom bracket notes are often read aloud verbatim, and single-word stress rules rarely take effect |
| Cross-lingual voice cloning | Use built-in `UK_George` (or other clean references) to speak Japanese or English across supported directions | Expect identical accent neutrality across every language direction (for example, English or Japanese references speaking Chinese carry a heavy accent) | Cross-lingual quality is asymmetric across language pairs; for heavier cross-lingual needs or accented target languages, `Ming-3.0-tts-tiny (7.9B)` holds up better |

### Choosing an Approach by Task

| Your Task | Recommended Approach |
| :--- | :--- |
| Clone a reference voice to read a long article cleanly with simple code and low memory | Reference prep: 5–10 s clean 44.1 kHz dry recording, no clipping, peak -6 to -3 dBFS, natural room tone at edges (do not pad with pure zeros)<br>Parameters: keep default `raw_text=False` and pass the full article without manual splitting |
| Read long-form content with a custom narrator voice on low-memory hardware using `Ming-3.0-tts-0.5B` | Step 1 (voice crafting): batch-design a clean, non-breathy 5–10 s narrator clip on `Ming-3.0-tts-tiny (7.9B)` and normalize it<br>Step 2 (cross-model cloning): pass that reference clip to `Ming-3.0-tts-0.5B` with default `raw_text=False` and the full article |
| Clone a voice for subtle suspense, gentle delivery, or a breathy character | Model choice: switch to `Ming-3.0-tts-tiny (7.9B)` to reduce high-frequency noise on breathy material and improve prosodic smoothness |
| Quickly generate high-energy or strongly emotional speech without a reference clip | Parameters: set `use_zero_spk_emb=True` and pass `instruct=ming3_instruction(style=...)`<br>Prompt: write a short, concrete emotion description |
| Guide specific pronunciation habits (such as crisper English `/t/` releases) or everyday English synthesis | Prompt: describe the desired articulation concisely in English |

---

## Part 3: Detailed Walkthrough

### 3.1 Producing Strong Emotional Shifts from Text Descriptions

In `mlx-audio 0.6.11`, `Ming-3.0-tts-0.5B` supports `use_zero_spk_emb=True`. When you do not need to lock onto a specific speaker, passing a style description via `instruct=ming3_instruction(style=...)` with this flag gives the model direct responsiveness to broad style instructions such as anger or high-energy storytelling.

Note that `Ming-3.0-tts-0.5B` takes `instruct=ming3_instruction(...)` rather than the `task=` or `style=` keyword arguments used by `Ming-3.0-tts-tiny (7.9B)`. Passing `task=`, `style=`, or `seed=` directly to `generate()` is ignored without raising an error; call `mx.random.seed(...)` before `generate()` when you need repeatable sampling.

```{code-cell}
# Purpose: Demonstrate BF16 full-precision Ming-3.0-tts-0.5B producing an energetic storytelling delivery via instruct=ming3_instruction(style=...) and use_zero_spk_emb=True.
# Focus: Do not pass task=, style=, or seed= (they are ignored without error); call mx.random.seed(42) beforehand for reproducible output.
import mlx.core as mx
import numpy as np
import soundfile as sf
from mlx_audio.tts.models.bailingmm.bailingmm import ming3_instruction
from mlx_audio.tts.utils import load_model

tts_05b = load_model("mlx-community/Ming-3.0-tts-0.5B-bf16")

demo_text = "Pushing open the heavy wooden door, the room stood dead silent, with only the old wall clock ticking slowly in the corner."
inst = ming3_instruction(style="An expressive classic storyteller voice with bold pitch rises and energetic pacing.")

mx.random.seed(42)
res_style = next(tts_05b.generate(
    demo_text,
    instruct=inst,
    use_zero_spk_emb=True,
    lang_code="en",
    cfg_scale=2.0,
    ddpm_steps=15,
    temperature=0.3,
))
sf.write("05b_style_storyteller.wav", np.array(res_style.audio, dtype=np.float32), res_style.sample_rate)
```

Keep its boundary in mind: although pitch and volume swings can be wide, vocal texture, articulation smoothness, and subtle emotional shading (such as soft late-night narration, quiet suspense, or ironic tone) lag behind `Ming-3.0-tts-tiny (7.9B)`. Treat `Ming-3.0-tts-0.5B` as a lightweight, low-latency option rather than a drop-in replacement for nuanced acting.

+++

### 3.2 Pauses, Paralinguistic Tags, and Pronunciation Habits

`Ming-3.0-tts-0.5B` can trigger the 14 official case-sensitive ASCII bracket tags directly in text without needing reference audio:

`[Breathing]`, `[Cough]`, `[Sigh]`, `[Laughter]`, `[Uhm]`, `[Surprise-ah]`, `[Surprise-oh]`, `[Dissatisfaction-hnn]`, `[Confirmation-en]`, `[Question-ei]`, `[Question-ah]`, `[Question-en]`, `[Question-oh]`, `[Question-huh]`.

Pauses rely on standard punctuation (commas, periods, and ellipses `...`). To guide specific pronunciation habits (for example, crisper `/t/` releases in English), stating the target articulation plainly in an English prompt is usually more effective.

+++

### 3.3 Long-Form Speech Synthesis

In `mlx-audio 0.6.11`, passing `ref_audio` and `ref_text` to `Ming-3.0-tts-0.5B` with the default `raw_text=False` automatically splits long text into short fragments (up to 24 words in English or 24 characters in Chinese, aligned on sentence and clause boundaries) and reuses the original reference clip for every fragment. This default behavior is both simpler and cleaner than manually splitting into long 100+ unit chunks, which tend to develop electronic or metallic artifacts near the end of each chunk.

```{code-cell}
# Purpose: Demonstrate BF16 full-precision Ming-3.0-tts-0.5B reading a long English passage using default auto-chunking (raw_text=False).
# Focus: Pass the full article directly without manual splitting, and never feed previously generated audio back into ref_audio.
from mlx_audio.tts.utils import load_model
import mlx.core as mx
import numpy as np
import soundfile as sf

tts_05b = load_model("mlx-community/Ming-3.0-tts-0.5B-bf16")

article = (
    "Miles beneath the ocean surface, where sunlight never reaches, the icy seafloor mostly looks like a silent desert. "
    "Yet along the volcanic rifts where tectonic plates pull apart, scientists discovered remarkable geological structures known as deep-sea hydrothermal vents. "
    "Cold seawater seeps down through cracks in the crust, and once it nears molten magma chambers, its temperature climbs past three hundred degrees Celsius. "
    "Under crushing abyssal pressure, this superheated water does not boil; instead, it dissolves iron, copper, and sulfide minerals from the surrounding rock. "
    "When the mineral-rich fluid surges back out and meets near-freezing bottom water, those minerals precipitate almost instantly. "
    "Over centuries of steady buildup, towering chimney-like spires grow around each vent, pouring out plumes of dark smoke. "
    "Most astonishing of all, thriving communities of life crowd around these toxic, pitch-black oases. "
    "Rather than relying on plants and sunlight, the base of this ecosystem consists of specialized bacteria and archaea that harvest energy from hydrogen sulfide through chemosynthesis. "
    "Giant tube worms, blind shrimp, and pale crabs feed on these microbes, forming a complete food web independent of the sun. "
    "For astrobiologists, these vents also offer vital clues about how life might survive in the subsurface oceans of icy moons like Europa."
)

ref_wav = "../../../resources/assets/ming-3.0-tts/cc0-ref-en-nicky.mp3"
ref_txt = "Hello, my name is Nicky Case. I was born in 1994 in Singapore, and I'm now a Canadian citizen."

# Matches [Example 1 / Recommended] below: default raw_text=False with full passage (preview: en-lf-04-do-05b-full-auto.mp3)
mx.random.seed(42)
res = next(tts_05b.generate(
    article, ref_audio=ref_wav, ref_text=ref_txt, lang_code="en",
    cfg_scale=1.8, ddpm_steps=15, temperature=0.2,
))
sf.write("05b_longform_auto.wav", np.array(res.audio, dtype=np.float32), res.sample_rate)
```

| ID | Setup | Role | Preview & File | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Example 1 | Default `raw_text=False` with full passage directly (~207 words) | Recommended (default) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-lf-04-do-05b-full-auto.mp3"></audio><br>[en-lf-04-do-05b-full-auto.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-lf-04-do-05b-full-auto.mp3) | Complete 66.8 s output; auto-splits into ~24-word fragments anchored to the original reference, with stable timbre and a clean ending |

Avoid two failure modes:

- Never feed the previous generated segment back into `ref_audio`: doing so causes mid-passage voice drift or extended repetition loops.
- Never combine a text style instruction with a full long article: detecting a style instruction skips the automatic ~24-unit chunker, causing truncation around 10 seconds.

+++

### 3.4 Reference Audio Preparation and Cross-Model Voice Transfer

When preparing reference audio for `Ming-3.0-tts-0.5B`, follow the standard baseline (5–10 s, 44.1 kHz or higher, no background music, no clipping, complete sentences, peak level -6 to -3 dBFS), with one important caveat:

- Do not append pure digital zeros to the end of the reference audio: `Ming-3.0-tts-0.5B` continues directly from the acoustic tail of the reference clip. Padding 300 ms of `np.zeros()` at the end increases high-frequency noise and lowers long-form audio quality. Keep ~300 ms of natural room tone from the original recording, pad with matched low-level room tone, or keep the clip tight-cropped if the source already has no trailing room tone.
- Cross-model voice transfer boundaries: if you want to create a brand-new voice from text, batch-design candidates on `Ming-3.0-tts-tiny (7.9B)` first. If the selected clip is a clean, articulate, non-breathy narrator voice, normalizing and passing it to `Ming-3.0-tts-0.5B` for long-form reading combines custom timbre with low memory usage. If the crafted voice relies on heavy breathiness or soft trailing sighs, keep synthesis on `Ming-3.0-tts-tiny (7.9B)` to avoid elevated high-frequency noise.

```{code-cell}
# Purpose: Pad a reference clip with 300 ms of matched low-level room tone (instead of pure digital zeros)
#          and show how a clean narrator clip crafted on Ming-3.0-tts-tiny (7.9B) transfers to Ming-3.0-tts-0.5B.
# Focus: Compare Example 2A (zero-padded tail) vs Example 2B (matched room-tone padding), and Example 3 (cross-model transfer).
def pad_with_roomtone(x: np.ndarray, sr: int = 44100, pad_ms: int = 300, peak_dbfs: float = -4.5) -> np.ndarray:
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 1e-9:
        x = np.clip(x * ((10.0 ** (peak_dbfs / 20.0)) / peak), -0.99, 0.99).astype(np.float32)
    pad_n = int(sr * pad_ms / 1000.0)
    rng = np.random.default_rng(42)
    quiet = float(np.clip(np.percentile(np.abs(x), 8) * 0.25, 1e-5, 10.0 ** (-52.0 / 20.0)))
    lead = rng.standard_normal(pad_n).astype(np.float32) * quiet
    tail = rng.standard_normal(pad_n).astype(np.float32) * quiet
    return np.concatenate([lead, x, tail]).astype(np.float32)

# Matches [Example 2B / Recommended] below: 44.1 kHz reference with matched room-tone padding (preview: en-ref-04-do-05b-roomtone-pad.mp3)
# Matches [Example 3 / Recommended] below: clean calm narrator crafted on Ming-3.0-tts-tiny (7.9B) fed to Ming-3.0-tts-0.5B (preview: en-craft-02-do-tiny-narrator-to-05b.mp3)
# mx.random.seed(42)
# res_transfer = next(tts_05b.generate(article, ref_audio="tiny_narrator_clean.wav", ref_text=narrator_txt, lang_code="en", cfg_scale=1.8, ddpm_steps=20, temperature=0.25))
```

| ID | Setup | Role | Preview & File | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Example 2A | Reference padded with 300 ms of pure digital zeros (~134-word passage) | Baseline (avoid) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-ref-04-dont-05b-zero-pad.mp3"></audio><br>[en-ref-04-dont-05b-zero-pad.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-ref-04-dont-05b-zero-pad.mp3) | Pure zeros at the tail enter continuation history, reducing reference consistency and raising noise risk on sources with natural room tone (39.0 s) |
| Example 2B | Reference padded with 300 ms of matched natural room tone (~134-word passage) | Recommended (better) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-ref-04-do-05b-roomtone-pad.mp3"></audio><br>[en-ref-04-do-05b-roomtone-pad.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-ref-04-do-05b-roomtone-pad.mp3) | Matched room tone keeps continuation edges smooth with higher timbre consistency (40.6 s) |
| Example 3 | Clean calm male narrator crafted on `Ming-3.0-tts-tiny (7.9B)` fed into `Ming-3.0-tts-0.5B` for long-form reading (~134 words) | Recommended (cross-model) | <audio controls preload="metadata" src="https://raw.githubusercontent.com/inclusionAI/ling-cookbook/main/resources/assets/model-usage/ming-3.0-speech/en-craft-02-do-tiny-narrator-to-05b.mp3"></audio><br>[en-craft-02-do-tiny-narrator-to-05b.mp3](../../../resources/assets/model-usage/ming-3.0-speech/en-craft-02-do-tiny-narrator-to-05b.mp3) | Clean, non-breathy narrator reference transfers reliably across models with strong timbre stability across 44.5 s |

+++

### 3.5 Cross-Lingual Cloning and Model Boundaries

- The built-in British English voice `UK_George` speaking Japanese (`lang_code="ja"`), as well as Chinese references speaking English or Japanese, perform reliably.
- Cross-lingual quality is asymmetric across language pairs (for instance, English or Japanese references speaking Chinese carry a heavy accent on `Ming-3.0-tts-0.5B`); for broader cross-lingual workloads, switch to `Ming-3.0-tts-tiny (7.9B)`.
- `Ming-3.0-tts-0.5B` does not support regional Chinese dialects or multi-speaker podcast dialogue.

+++

### 3.6 Built-In Preset Voice Catalog

`Ming-3.0-tts-0.5B` includes built-in English and Chinese preset voices (pass `voice="<name>"` without reference audio; pass call names verbatim without translating or modifying them). For full upstream details, see [instructions.md](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/cookbooks/instructions.md).

#### English Voices

| Gender | Style Category | Accent | Call Name | Common Use Cases |
| :--- | :--- | :--- | :--- | :--- |
| Female | General / Assistant | American | `US_Emma` | Voice assistant, narration, product dialogue |
| Female | Narration / Storytelling | British | `UK_Charlotte` | Audiobooks, slower-paced narration |
| Male | Broadcast / Explanation | British | `UK_George` | Audiobooks, formal announcements |
| Male | General / Assistant | American | `US_James` | Everyday dialogue, English reading (`mlx-audio` default and examples) |

Note: the first three appear in the official catalog; `US_James` is available in `mlx-audio` examples and runtime calls.

<details>
<summary>Expand standard Chinese preset voices (33 voices, grouped by gender and style)</summary>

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

</details>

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
| Long-form synthesis from a text style description cuts off around 10 seconds | Style instructions skip the built-in short-fragment splitter and hit the 512-position cache limit | Split into short sentences externally, or use `Ming-3.0-tts-tiny (7.9B)` with the two-step first-sentence anchor workflow |
| Voice suddenly drifts mid-article, speeds up, or loops repeatedly | Previously generated audio was fed back into `ref_audio` | Never feed generated audio back as `ref_audio`; pass the full text with default `raw_text=False` and keep only the original reference clip |
| Manually split paragraphs sound metallic or electronic near the end of each chunk | Individual chunks are too long (over ~100 words/characters) | Remove manual long-chunk splitting and rely on default `raw_text=False` (~24-unit auto-chunking) |
| Cloned output has sporadic noise, or breathy voices sound rough | Clipped reference audio, pure digital zeros padded onto the tail, or breathy material beyond the lightweight model's clean range | Remove clipping and replace zero-padding with natural room tone (or keep tight-cropped); switch to `Ming-3.0-tts-tiny (7.9B)` for breathy or quality-critical tasks |
| Subtle suspense or gentle delivery sounds unnatural | Expression boundary of the ~0.5B dense parameter size | Switch to `Ming-3.0-tts-tiny (7.9B)` |
| Cross-lingual transfer carries a noticeable foreign accent in some directions | Asymmetric cross-lingual transfer, amplified on the smaller model | Use a native-language reference for the target language or switch to `Ming-3.0-tts-tiny (7.9B)` |
| Bracketed stage directions are spoken aloud verbatim | Unregistered tags (such as `[Pause]` or `(laughter)`) were used | Stick strictly to the 14 official case-sensitive ASCII bracket tags listed in Section 3.2 |

---

## Reference Audio Licenses & Related Guides

- `cc0-ref-en-nicky.mp3`: CC0 1.0, source [File:Nicky Case Words.wav](https://commons.wikimedia.org/wiki/File:Nicky_Case_Words.wav)
- Local deployment guide: [Ming-3.0-tts on Apple Silicon Mac (MLX-Audio) Deployment Guide](../../local-deploy/ming-3.0-tts/mac-mlx-ming-3-0-tts.ipynb)
- Related guides in this series: [Ming-3.0-tts-tiny (7.9B) Usage & Prompting Guide](../ming-3.0-tts-tiny/ming-3-0-tts-tiny.ipynb) · [Ming-3.0-audio-tiny (9.3B) Usage & Prompting Guide](../ming-3.0-audio/ming-3-0-audio-tiny.ipynb)
