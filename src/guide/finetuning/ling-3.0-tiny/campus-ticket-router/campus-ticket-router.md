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

# Routing campus IT tickets with Ling-3.0-tiny and MLX LoRA

**English** · [简体中文](campus-ticket-router-zh.ipynb) · [Issue #11](https://github.com/inclusionAI/ling-cookbook/issues/11)

One student in the library cannot connect to Wi-Fi. A second student connects to the university VPN but still hits a paywall for a journal the library subscribes to. The first ticket belongs to the network team. The second belongs to library services. Can a small adapter help assign the right team when both tickets mention a network and a library?

On 96 held-out synthetic Chinese tickets, the base model routed **32** correctly and the first validation-selected adapter routed **65** correctly. The adapter corrected 38 mistakes and introduced five.

| Test subset | Base accuracy | Adapted accuracy | Change (percentage points) | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| All | 32/96 (33.33%) | 65/96 (67.71%) | +34.38 | 0.3103 → 0.6681 |
| Direct | 20/48 (41.67%) | 34/48 (70.83%) | +29.17 | 0.3971 → 0.6957 |
| Distracting context | 12/48 (25.00%) | 31/48 (64.58%) | +39.58 | 0.2171 → 0.6322 |

## 1. Review the saved results

Run the cells or commands from `guide/finetuning/ling-3.0-tiny/campus-ticket-router/` in the repository. Reviewing the saved results uses only the standard library, tested with Python 3.9 and 3.12. Model inference and training require an Apple silicon Mac.

```bash
python3 review.py
python3 -m unittest discover -v
```

[The review script](review.py) checks file hashes, regenerates the main data in memory, verifies checkpoint selection and recalculates scores from the paired predictions. Run `python3 explore.py` to rebuild the [offline comparison](results/explore.html). Open it locally to filter corrected and newly incorrect cases.

| Resource | Files |
| --- | --- |
| Base | [Original model](https://huggingface.co/inclusionAI/Ling-3.0-tiny) · [Pinned Xylolabs MLX snapshot](https://huggingface.co/Xylolabs/Ling-3.0-tiny-MLX-4bit/tree/f145e70205256225406a82993f3f0081334fbd46) · [Hashes](model_sha256.json) |
| LoRA adapter | [Asset manifest and SHA-256](release.json) · [Download adapter and data](https://github.com/Markel0ffZzz1337/ling-cookbook/releases/download/campus-ticket-router-v1.0.0/campus-ticket-router-assets-v1.0.0.zip) · [Checksum](https://github.com/Markel0ffZzz1337/ling-cookbook/releases/download/campus-ticket-router-v1.0.0/campus-ticket-router-assets-v1.0.0.zip.sha256) · [Release notes](https://github.com/Markel0ffZzz1337/ling-cookbook/releases/tag/campus-ticket-router-v1.0.0). Section 5 also covers training without this package. |
| Data | [Train, 288](data/train.jsonl) · [Validation, 36](data/valid.jsonl) · [Test, 96](data/test.jsonl) · [15 additional pairs](data/contrast.jsonl) |
| Implementation | [Configuration](config.json) · [Training](train.py) · [Inference](infer.py) · [Evaluation](evaluate.py) · [Scoring](report.py) |
| Evidence | [Training history](results/training.json) · [Per-ticket scores](results/predictions.jsonl) · [Confusion matrices](results/summary.json) · [Independent training runs](results/repeats.json) |

+++

## 2. Define the decision

Each ticket has one destination. Only the queue descriptions and ticket text go into the [prompt](build_data.py). IDs, reference labels, template names and grouping fields stay out of the model input.

| Code | Queue | Example boundary |
| --- | --- | --- |
| A | Identity, campus cards and access | Missing access rights go here. Damaged readers go to E. |
| B | Network access, fees and VPN | A VPN connection failure goes here. Journal entitlements go to F. |
| C | Academic records, teaching platforms and classrooms | A timetable error goes here. Missing notifications go to D. |
| D | Campus email and notifications | A broken forwarding rule goes here. |
| E | Shared equipment | A broken keyboard goes here even in the library. |
| F | Library resources and spaces | Library study rooms go here. Regular classrooms go to C. |

The main dataset contains 420 original synthetic tickets. Issue families represent specific problems, such as wireless coverage, bandwidth limits and network certificates. Training, validation and test contain 48, 12 and 24 distinct families respectively. They share no family or greeting template. Each split has equal counts per queue, half direct and half with distracting context. Run `python build_data.py` to regenerate the three files with seed 20261217.

```{code-cell} ipython3
import json
from pathlib import Path
from collections import Counter
from itertools import combinations

def records(name):
    return [json.loads(line) for line in Path(name).read_text(encoding="utf-8").splitlines()]

splits = {s: records(f"data/{s}.jsonl") for s in ("train", "valid", "test")}
for name, rows in splits.items():
    counts = Counter((r["label"], r["kind"]) for r in rows)
    assert len(counts) == 12 and len(set(counts.values())) == 1
    print(name, len(rows), "tickets,", len({r["family"] for r in rows}), "families")
for a, b in combinations(splits.values(), 2):
    for key in ("family", "template", "text"):
        assert {r[key] for r in a}.isdisjoint(r[key] for r in b)
```

## 3. Compare six-way decisions

Both passes use the same tokenizer, chat template with thinking disabled, prompt, batching and right padding. The score is the next-token logit at the last valid position for each letter A through F (IDs 32 through 37). The highest score wins, with ties resolved in alphabetical order. Training minimizes cross-entropy across those six choices. Prompts in the main experiment span 78–91 tokens without truncation. This measures forced-choice classification. Free-form generation and abstention are outside its scope.

Macro F1 gives each queue equal weight. The 95% paired bootstrap interval for the accuracy change is +22.92 to +46.88 percentage points. We resample whole families within queues 10,000 times, preserving paired outputs. Each class has four test families. This interval describes sampling variation on this set and excludes training variation.

```{code-cell} ipython3
from report import load_pairs, summary_for
from review import contrast_summary, check_training

rows = load_pairs(Path("data/test.jsonl"), Path("results/predictions.jsonl"))
scores = summary_for(rows)
assert scores == json.loads(Path("results/summary.json").read_text())
for model in ("base", "tuned"):
    m = scores[model]
    print(model, m["correct"], "/", m["n"], f"{m['accuracy']:.2%}", f"Macro F1 {m['macro_f1']:.4f}")
print("Corrected", scores["paired"]["wins"], "Newly wrong", scores["paired"]["losses"])
for change in (1, -1):
    r = next(r for r in rows if (r["tuned"] == r["label"]) - (r["base"] == r["label"]) == change)
    print(r["id"], r["text"], r["base"], "→", r["tuned"], "expected", r["label"])
```

**Failure analysis.** The base model routed all 16 hardware cases to library services. The adapter corrected seven, but still sent seven to networking. Both systems got only six of 16 academic cases right, and the adapter introduced errors on textbook orders. A deployment would need human review and testing on actual class frequencies, multiple issues and out-of-scope cases.

## 4. Change the problem while keeping the setting

After the initial training and evaluation, we wrote 15 more pairs, one per unordered queue combination. Two tickets share a setting but require different teams. A pair passes only when both assignments are correct. These examples were excluded from training, checkpoint selection and the 96-ticket headline metric.

The base model got 12/30 tickets and 2/15 pairs right. The original adapter got 24/30 tickets and 9/15 pairs right. It separated door permissions from reader damage in pair 4. In pair 9 it routed both the VPN issue and the journal access problem to networking. Inspect the [scores](results/contrast_predictions.jsonl) and [summary](results/contrast_summary.json).

```{code-cell} ipython3
pairs = load_pairs(Path("data/contrast.jsonl"), Path("results/contrast_predictions.jsonl"), contrast=True)
diagnostic = contrast_summary(pairs)
print(diagnostic)
for row in pairs:
    if row["pair"] in (4, 9):
        print(row["id"], row["text"], row["base"], "→", row["tuned"], "expected", row["label"])
```

## 5. Reproduce on a Mac

We used an M4 Pro with 24 GB unified memory, macOS 26.1, Python 3.12.13, MLX 0.32.5 and MLX-LM 0.32.2. The two weight shards total about 5.52 GB. The model mixes 4-, 6- and 8-bit tensors with BF16 parameters and uses MLX-LM's built-in Bailing MoE V3 implementation. Skip the download if `MODEL` already points to the pinned snapshot.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export MODEL="$PWD/models/ling-3-tiny-mlx"
hf download Xylolabs/Ling-3.0-tiny-MLX-4bit \
  --revision f145e70205256225406a82993f3f0081334fbd46 \
  --include '*.json' --include '*.jinja' --include '*.safetensors' \
  --include 'LICENSE*' --include 'NOTICE' --local-dir "$MODEL"
python verify_model.py --model "$MODEL"
export HF_HUB_OFFLINE=1
```

### Choose one adapter path

**Replay the original adapter.** Save the asset ZIP in Downloads. The command checks the archive and data against the manifest, then writes only two adapter files to a new directory. If the adapter is already installed, set `ADAPTER` to its directory.

```bash
python review.py --bundle "$HOME/Downloads/campus-ticket-router-assets-v1.0.0.zip" \
  --install-to work/released
export ADAPTER="$PWD/work/released"
```

**Train from scratch.** The small random model in the first command only checks the implementation. Training uses the train and validation splits. New runs write under `work/` to preserve the reference results.

```bash
python check_mlx.py
python train.py --model "$MODEL" --output work/adapters --results-dir work/results
export ADAPTER="$PWD/work/adapters"
```

### Try two examples and evaluate

```bash
python infer.py --model "$MODEL" --adapter "$ADAPTER" \
  '在图书馆看网课，手机一直连不上学校无线网。' \
  '连上了学校的 VPN，数据库仍然不让我下载全文。'
```

The original adapter returns B and F. Omit `--adapter` and its path to run the base model. Omit the ticket arguments for interactive mode.

```bash
python evaluate.py --model "$MODEL" --adapter "$ADAPTER" --results-dir work/results
python review.py --replay work/results
python report.py --predictions work/results/predictions.jsonl \
  --summary work/results/summary.json --report work/RESULTS.md
```

The replay check prints matching label counts and maximum score differences. To require identical scores on the original environment and weights, append `--exact` to the replay command. Fresh training runs can differ. For the main test alone, add `--split test` to the evaluation command and use the report command alone for scoring.

## 6. Reproduce the selection rule

We freeze the first 23 blocks and load one at a time. Each block processes all batches before its weights are released. Its successor consumes the cached outputs. Block 24 reads the whole context. During training the token-wise MoE and normalization run only at the final real position. Evaluation runs a full forward pass from text. The first training script took about 43 seconds, with a peak MLX allocation of 1.54 GB. That figure excludes system memory and other applications.

Both recipes use rank 8, scale 8, zero dropout, AdamW, 0.01 weight decay and a global gradient norm limit of 1. Each runs for six epochs of 24 updates at batch size 12. One targets the last block's `attention.q_b_proj`, `attention.kv_a_proj_with_mqa` and `attention.dense` at 0.0004. The other adds `lm_head` and uses 0.00025. This comparison cannot isolate the effect of adding the head because learning rates differ.

Select the highest validation macro F1 among 12 checkpoints, breaking ties by lower validation loss. The original adapter has 72,192 trainable parameters. Cached and full validation assignments agreed on 36/36 tickets for each model, with a maximum logit difference of 0.125. With identical batching, the main test scores matched the native MLX-LM forward pass for all six candidates and both models.

| Run | Selected epoch | Validation macro F1 | Test accuracy | Test macro F1 | Extra pairs correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original adapter | 6 | 0.7391 | 65/96 (67.71%) | 0.6681 | 9/15 |
| [Repeat 02](results/repeats/02/training.json) | 6 | 0.7720 | 74/96 (77.08%) | 0.7532 | 6/15 |
| [Repeat 03](results/repeats/03/training.json) | 5 | 0.7451 | 61/96 (63.54%) | 0.6327 | 8/15 |

All three runs selected attention-only LoRA. Repeated training with the same seed and configuration produced different weights. The package retains the original checkpoint. A fresh environment reproduced the saved scores for all 192 main test decisions using that checkpoint.

```{code-cell} ipython3
config = json.loads(Path("config.json").read_text())
for folder in ("results", "results/repeats/02", "results/repeats/03"):
    log = json.loads((Path(folder) / "training.json").read_text())
    best = check_training(log, config)
    run = load_pairs(Path("data/test.jsonl"), Path(folder) / "predictions.jsonl")
    m = summary_for(run)["tuned"]
    print(folder, best["name"], best["epoch"], f"val F1 {best['valid']['macro_f1']:.4f}",
          f"test accuracy {m['accuracy']:.2%}")
```

## AI assistance

Codex helped define queue boundaries, write synthetic tickets and implement training and evaluation. Tests check family and template separation, duplicate text and class balance. Shared assumptions behind generation and labeling can still bias this benchmark. The additional pairs probe dependence on location and keywords.

Loading the full model initially caused memory pressure. After switching to layer-by-layer processing, we checked gradients and reload behavior with a small random model, then compared real-model scores with a full forward pass. Keeping candidate logits and independent run records makes the difference between replay and retraining inspectable.
