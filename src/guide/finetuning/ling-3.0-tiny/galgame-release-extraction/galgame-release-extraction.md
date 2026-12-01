---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.6
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Ling-3.0-tiny recipe for Galgame release announcement extraction

The extractor turns Chinese or Japanese announcements into version-specific release records with the original evidence quote. Release events describe platform, region, language, edition, status, previous date, current date, and precision. The task also covers unrelated posts and announcements whose text is insufficient.

Inference takes JSONL with a unique `id`, a `published_at` date in `YYYY-MM-DD` format, and the announcement `text`. Training and scoring also require an `expected` object with `status` and `events`. The [scorer](score.py) contains the schema and the shared system prompt.

## Dataset and environment

The [dataset](data/) contains original fictional announcements. It has 500 training, 60 development, 60 standard test, and 60 challenge test examples. The splits use distinct fictional works and template families. The challenge set mixes release statements with dates for demos, reservations, or other announcements. [build_dataset.py](build_dataset.py) recreates the dataset using seed 42. Production weekly-report records are evaluated locally and omitted from the public datasets and traces.

Use Linux and one NVIDIA GPU with BF16 support. Training used Python 3.11.15, PyTorch 2.9.1+cu128, and an RTX 5880 Ada 48 GB. Install the dependencies and download the pinned official model revision. [Model card](https://huggingface.co/inclusionAI/Ling-3.0-tiny)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('inclusionAI/Ling-3.0-tiny', revision='9a98e35fe1c9ee255f78dd64771c7ae15a799481', local_dir='model', allow_patterns=['*.json','*.jinja','*.py','*.safetensors'])"
```

This experiment pins flash-linear-attention 0.4.2. On the same machine, a BF16 forward pass with 0.4.1 produced NaNs. The [training configuration](train-config.json) uses NF4 double quantization, BF16 compute, eager attention, and thinking mode disabled. The loss covers answer tokens and the terminator. The formal run took about 16.3 minutes, with about 19.7 GiB peak CUDA allocated memory and 21.5 GiB peak reserved.

## Train and infer

```bash
python build_dataset.py --output data --seed 42
python score.py data/train.jsonl
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python recipe.py train --model model --data data/train.jsonl --output runs/galgame-adapter --steps 160 --batch-size 4 --rank 8 --lr 0.0002 --max-length 768 --seed 42
```

Pass local directories or Hugging Face repository IDs to `--model` and `--adapter`. Loading can fetch Hub files by default. Use `--local-files-only` or the offline environment variables above to restrict loading to local files and caches.

The fifth development example mentions a demo, a rescheduled Windows edition, and a Traditional Chinese edition with an undecided date. The reference has two release events. Windows moved from 2026-12-08 to 2027-03-21, and Traditional Chinese remained `tbd` with a `null` date.

```bash
mkdir -p rerun
sed -n '5p' data/dev.jsonl > rerun/example-input.jsonl
python recipe.py infer --model model --data rerun/example-input.jsonl --batch-size 1 --adapter runs/galgame-adapter --output rerun/example.jsonl
```

The v2 asset bundle includes the trained LoRA adapter, public data, and evaluation results. Save the ZIP in this directory and verify its SHA-256 before extracting it. To use the published weights, pass `--adapter runs/galgame-release-v2/adapter` to the inference command above. [Download the v2 asset bundle](https://github.com/kasumi-ppp/ling-galgame-release-assets/releases/download/v2.0.0/ling-galgame-release-v2-assets.zip) · [File checksums](asset-manifest.json)

```bash
bundle=ling-galgame-release-v2-assets.zip
printf '%s  %s\n' '22a218791600077750d5717c0a9e54e0ea64dcae3f83f3c636fdb58d6262b185' "$bundle" | sha256sum -c - &&
  python -m zipfile -e "$bundle" runs/galgame-release-v2
```

## Recompute public scores

Event F1 uses micro-averaged exact matching over platform, region, language, edition, status, previous and current dates, and precision. Document exact match also requires the correct top-level status and event set. Evidence quotes are checked separately for presence in the announcement. Schema-invalid responses contribute missed events to recall and are counted separately.

| Public synthetic test | Examples | Event F1 (base → LoRA) | Exact documents (base → LoRA) |
| --- | ---: | ---: | ---: |
| Standard | 60 | 0.000 → 0.849 | 6 → 50 |
| Challenge | 60 | 0.000 → 0.632 | 6 → 33 |
| Pooled | 120 | 0.000 → 0.736 | 12 → 83 |

The base produced eight schema-valid events with zero exact event matches. LoRA produced 112, with 81 exact event matches. The count of events that assigned a known release date to the wrong version fell from five to three. LoRA supplied a concrete date for three of the 30 versions without a stated new date, and reported a release for five of the 12 non-release posts. Schema-invalid responses increased from 4/120 to 9/120. The training set uses one negative template per language. Results on real weekly-report posts are reported below. [Full metrics](results/public-summary.json) · [Training log](results/training.json)

In the earlier left-padded run, the base returned no release event for 114 examples. The unpadded rerun reduced this to 105 and changed 87 of the 120 raw base outputs. The table and included predictions use the unpadded rerun.

Run the following cell from the notebook directory with Python 3.10+. It scores the saved predictions on CPU and prints results for each split and all 120 announcements combined.

```{code-cell} ipython3
from score import evaluate, read_rows

for label, splits in (
    ("test-id", ("test-id",)),
    ("test-hard", ("test-hard",)),
    ("pooled", ("test-id", "test-hard")),
):
    gold = [row for split in splits for row in read_rows(f"data/{split}.jsonl")]
    for run in ("base", "lora"):
        predictions = [row for split in splits for row in read_rows(f"results/{split}-{run}.jsonl")]
        result = evaluate(gold, predictions)
        print(f"{label} {run}: event F1 {result['event_f1']:.3f}, exact {result['exact_cases']}/{len(gold)}")
```

To regenerate the formal predictions under the same Linux setup, run one example at a time. Use greedy decoding and the same NF4 base with and without the PEFT adapter. The pinned KDA implementation clears its incoming attention mask, so left padding from mixed-length batches can enter the convolutional and recurrent paths. [Pinned model implementation](https://huggingface.co/inclusionAI/Ling-3.0-tiny/blob/9a98e35fe1c9ee255f78dd64771c7ae15a799481/modeling_bailing_moe_v3.py#L785)

```bash
mkdir -p rerun
cat data/test-id.jsonl data/test-hard.jsonl > rerun/test-all.jsonl
python recipe.py infer --model model --data rerun/test-all.jsonl --batch-size 1 --output rerun/all-base.jsonl
python recipe.py infer --model model --data rerun/test-all.jsonl --batch-size 1 --adapter runs/galgame-adapter --output rerun/all-lora.jsonl
python score.py rerun/test-all.jsonl rerun/all-base.jsonl
python score.py rerun/test-all.jsonl rerun/all-lora.jsonl
```

### Failure example with an unannounced release date

Public synthetic challenge example `test-hard-0024` was published on `2026-11-10`. The third column shows the saved LoRA output from the single-example run with line breaks for readability. [Announcement and reference](data/test-hard.jsonl) · [Recorded predictions](results/test-hard-lora.jsonl)

| Original announcement | Reference answer | Actual model output (LoRA) |
| --- | --- | --- |
| 『雪凪の旋律』お問い合わせの多い件について<br>体験版の公開日は2027年6月14日です。<br>他言語の発売日とは別に、繁体字中国語版の日取りは公表していません。 | <code>{</code><br><code>&#160;&#160;"status": "extracted",</code><br><code>&#160;&#160;"events": [</code><br><code>&#160;&#160;&#160;&#160;{</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"game": "雪凪の旋律",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"platform": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"region": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"language": "zh-Hant",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"edition": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"state": "tbd",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"old_date": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"date": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"precision": "unknown",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"evidence": "他言語の発売日とは別に、繁体字中国語版の日取りは公表していません。"</code><br><code>&#160;&#160;&#160;&#160;}</code><br><code>&#160;&#160;]</code><br><code>}</code> | <code>{</code><br><code>&#160;&#160;"status": "extracted",</code><br><code>&#160;&#160;"events": [</code><br><code>&#160;&#160;&#160;&#160;{</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"game": "雪凪の旋律",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"platform": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"region": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"language": "zh-Hant",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"edition": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"state": "unchanged",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"old_date": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"date": "2027-06-14",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"precision": "day",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"evidence": "体験版の公開日は2027年6月14日です。"</code><br><code>&#160;&#160;&#160;&#160;},</code><br><code>&#160;&#160;&#160;&#160;{</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"game": "雪凪の旋律",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"platform": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"region": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"language": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"edition": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"state": "tbd",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"old_date": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"date": null,</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"precision": "unknown",</code><br><code>&#160;&#160;&#160;&#160;&#160;&#160;"evidence": "他言語の発売日とは別に、繁体字中国語版の日取りは公表していません。"</code><br><code>&#160;&#160;&#160;&#160;}</code><br><code>&#160;&#160;]</code><br><code>}</code> |

The announcement gives **2027-06-14** as the demo release date and leaves the official Traditional Chinese release date unannounced. The model assigns the demo date to the Traditional Chinese release, marks it `unchanged`, and adds a pending event with `null` for language. The scorer records **one concrete date on an undated version and zero exact event matches**.

## Local GGUF check

Directly loading the GGUF adapter in llama.cpp b12809 yielded byte-identical outputs to the base model on 20 development examples. The BailingMoE3 KDA graph uses direct matrix multiplication for the targeted projections. For local inference, export the adapter to F16 GGUF, then apply scales 0 and 1 to create a matched pair. The helper writes the same targeted projections as F16 in both files and preserves the remaining quantized tensors byte for byte.

```bash
python /path/to/llama.cpp/convert_lora_to_gguf.py --base model --outtype f16 --outfile adapter-f16.gguf runs/galgame-adapter
export PYTHONPATH=/path/to/llama.cpp/gguf-py
python merge_gguf_lora.py Ling-3.0-tiny-Q4_K_M.gguf adapter-f16.gguf matched-base.gguf --scale 0
python merge_gguf_lora.py Ling-3.0-tiny-Q4_K_M.gguf adapter-f16.gguf matched-lora.gguf --scale 1
```

Serve each output in turn with `llama-server -m <merged-model.gguf> --host 127.0.0.1 --port 28087 --alias ling-compare -ngl 99 -c 4096 -np 1 --jinja`. Reuse the same input for both runs and write to separate prediction files.

```bash
python infer_gguf.py --data examples/three-versions.jsonl --model ling-compare --output rerun/local-predictions.jsonl
```

The [three-version example](examples/three-versions.jsonl) contains a demo date, a Steam postponement, an unchanged Japanese date, and a pending Simplified Chinese date. The tuned GGUF extracted all three release records and left the pending date `null`. The base output was invalid JSON. This one-example check is reported separately.

The Windows check used an RTX 4080 Laptop GPU with 12 GB of VRAM. The rules-based reference covered seven release announcements, five posts that required image review, and ten non-release posts. Event F1 rose from 0.00 to 0.52 and document exact matches rose from 2/22 to 7/22. False positives on non-release posts increased from 2/10 to 7/10. Real-world postponements and pending dates require separate validation. The source posts, labels, and item-level outputs were kept local. [Official Q4_K_M checkpoint](https://huggingface.co/inclusionAI/Ling-3.0-tiny-GGUF/tree/01b850e29ed5b44e2b810160ff980a9bb353296f) · [llama.cpp b12809](https://github.com/ggml-org/llama.cpp/releases/tag/b12809)

## AI assistance

AI assisted with original announcement templates, implementation, scoring checks, and debugging Linux kernels and Windows adapter conversion. The generator, scorer, and commands are included. Results are derived from generated traces and separately replayed scores.
