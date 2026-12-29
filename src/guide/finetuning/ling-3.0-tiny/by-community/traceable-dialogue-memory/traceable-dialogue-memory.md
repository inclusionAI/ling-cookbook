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

- Thanks to [@QuantumHW](https://github.com/QuantumHW) for providing this fine-tuning recipe.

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

# Traceable Dialogue Memory Update Engine: Single-GPU QLoRA Fine-Tuning for Ling-3.0-tiny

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
</table>

<br><br>

+++

## 1. What This Task Does

In the memory-write stage of a Chinese personal assistant, a background updater receives recent multi-turn dialogue messages (with message IDs and timestamps) alongside the existing stored memories for a given topic. Instead of chatting directly with the user, the model decides whether the memory store should change, specifies how to update it, and links every proposed change back to the exact supporting user message ID. This recipe applies single-GPU NF4 4-bit QLoRA fine-tuning to [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) with thinking disabled (`enable_thinking=False`) so the model performs three structured tasks reliably:

- Emit strictly formatted JSON update proposals conforming to a fixed schema, leaving validation and state application to deterministic Python code (`memory.py`).
- Separate long-term durable facts (`durable`) from time-bounded exceptions (`interval` with `valid_from` and `valid_until`), adding temporary overrides without overwriting the underlying durable record while citing exact user `evidence_ids`.
- Abstain cleanly with `noop` or `defer` when faced with repeated confirmations, counterfactual hypotheticals, third-party statements, unconfirmed assistant guesses, or undecided requests.

Using a single NVIDIA RTX 4090 (24 GB), 400 steps of NF4 QLoRA training peak at 10.67 GiB CUDA reserved memory and produce a 10.7 MiB adapter. On the 450-case held-out test set spanning 18 unseen topics, post-apply memory state accuracy rises from 8.0% to 80.0%, strict JSON and schema validity rises from 13.8% to 99.8%, and 50-chain 5-turn replay probe accuracy improves from 14.0% to 81.4%.

![Ling-3.0-tiny Traceable Dialogue Memory Evaluation Before and After Fine-Tuning](../../../../../resources/assets/traceable-dialogue-memory/evaluation-before-after.png)

+++

## 2. Important Notes

- Consider the precision-versus-latency tradeoff inherent to NF4 QLoRA on this architecture. Under 4-bit NF4 quantization on `Ling-3.0-tiny`, enabling `use_cache=True` triggers incremental logit divergence on a subset of samples, so `model_runtime.py` enforces `use_cache=False`. While this preserves 99.8% schema validity, dequantizing all 2,944 MoE routed expert layers while recomputing the full prefix at every step takes 101 to 345 seconds per 40–137 token proposal on an NVIDIA L4, making the original NF4 path unsuitable for interactive serving. Conversely, mounting this NF4-trained QLoRA directly onto a native BF16 base with FusedMoE and `use_cache=True` cuts latency to 1–8 seconds per request (20–29× faster), but introduces QLoRA quantization-residual shift that causes roughly 18% schema key omissions (`value`, `target_id`, or `reason`). For low-latency interactive deployment, retraining in native BF16 with FusedMoE (see Section 8) is recommended.
- Calendar interval arithmetic across month or year boundaries remains a weakness. Independent zero-overlap stress testing shows that when utterance timestamps fall mid-week near month-end or year-end boundaries, or when slot names deviate from the training suffix pattern, the model frequently shifts half-open Monday-to-Monday intervals by one day or one week. In production pipelines, having the model output relative time intents and computing exact ISO dates deterministically in code is substantially more reliable.
- In `results/independent-comparison.json`, `acceptance_met` evaluates to `false` due to a denominator artifact in `evaluate.py` rather than an actual regression. Because `evaluate.py` records `unsupported = 0` whenever a model output fails JSON/schema parsing, the base model's 86.2% parse-failure rate artificially lowers its overall unsupported rate to 8.44% (38/450). Evaluated among valid JSON outputs only, the unsupported change rate drops sharply from 61.3% (38/62) for the base model to 18.0% (81/449) with the adapter.
- All training and evaluation dialogues are synthetic Chinese conversations with no real personal data. Production assistant deployments should always keep deterministic schema validation and human-review previews before mutating persistent memory stores.

+++

## 3. Model and Fine-Tuning Framework

`Ling-3.0-tiny` has 7.9B total parameters and 1.3B active parameters per token, combining 1 dense MLP layer, 23 MoE layers (128 routed experts with Top-8 activation plus 1 shared expert), and hybrid attention (18 KDA linear attention layers and 6 MLA latent attention layers). This recipe uses `Transformers + PEFT + bitsandbytes` for 4-bit NF4 double-quantized QLoRA supervised fine-tuning:

- LoRA targets strictly 102 attention projection modules: `q_proj`, `k_proj`, `v_proj`, and `o_proj` across all 18 KDA layers (72 modules), plus `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, and `dense` across all 6 MLA layers (30 modules).
- All 128 routed experts and router gate weights remain frozen with zero LoRA parameters attached, preventing small-dataset updates from destabilizing MoE routing.
- The adapter uses `rank=8`, `alpha=16`, and `dropout=0.0`, totaling 2,804,736 trainable parameters (2.80M) and 10.7 MiB (11,246,024 bytes) on disk. Supervised loss is computed strictly over assistant JSON completion tokens and EOS, masking out the prompt.

Public release assets are licensed under MIT and mirrored with identical SHA-256 checksums on Hugging Face and ModelScope:

| Asset | Hugging Face (Pinned Revision) | ModelScope Mirror |
| :--- | :--- | :--- |
| Base Model | [inclusionAI/Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) | [inclusionAI/Ling-3.0-tiny](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| LoRA Adapter (10.7 MiB) | [CullenYap/traceable-dialogue-memory-adapter](https://huggingface.co/CullenYap/traceable-dialogue-memory-adapter) (`3628713e`) | [QuantumCloud/traceable-dialogue-memory-adapter](https://modelscope.cn/models/QuantumCloud/traceable-dialogue-memory-adapter) |
| Chinese Dataset & Raw Traces | [CullenYap/traceable-dialogue-memory-zh](https://huggingface.co/datasets/CullenYap/traceable-dialogue-memory-zh) (`bd753aea`) | [QuantumCloud/traceable-dialogue-memory-zh](https://modelscope.cn/datasets/QuantumCloud/traceable-dialogue-memory-zh) |

+++

## 4. Hardware and Software Requirements

| Item | Verified Configuration |
| :--- | :--- |
| GPU | Single NVIDIA RTX 4090 (24 GB); also reproducible on single 16 GB+ GPUs such as NVIDIA L4 (22 GB) |
| VRAM Usage | ~4.5 GiB static for NF4 4-bit inference; 7.44 GiB peak allocated and 10.67 GiB peak reserved CUDA memory during QLoRA training |
| Training Runtime | ~3.1 hours (11,154.6 s) on a single RTX 4090 for 400 steps (2 epochs, `max_length=1024`, gradient accumulation 8) |
| Software Stack | Linux x86-64, Python 3.11, PyTorch 2.7.1 (CUDA 12.6 wheel), `transformers==4.57.6`, `peft==0.18.1`, `bitsandbytes==0.49.2` (full lockfile in [`requirements.lock.txt`](requirements.lock.txt)) |

The table above reflects the author's original experimental environment. If you want to run experiments on smaller consumer GPUs or cloud notebooks, see the lightweight hardware and acceleration guidance in Section 8.

+++

## 5. Task Analysis

### Dataset Splits and Provenance Integrity

The dataset consists of four splits verified via SHA-256 checksums in `data/manifest.json`, with the held-out test set evaluating 18 topics never seen during training:

| Split | Size | Purpose |
| :--- | ---: | :--- |
| Train (`train.jsonl`) | 1,600 cases | Supervised learning of traceable structured memory proposals from Chinese dialogue |
| Validation (`dev.jsonl`) | 250 cases | Checkpoint selection by validation loss (best dev loss 0.00983 at step 400) |
| Held-Out Test (`test.jsonl`) | 450 cases | Covers all 16 `case_type` categories comparing base vs adapter on identical prompts |
| Multi-Turn Replay (`replay.jsonl`) | 50 chains × 5 turns | Feeds applied memory state into each subsequent turn and queries effective values on target dates (500 probes) |

### Input/Output Walkthrough

Using the bundled [`examples/temporary.json`](examples/temporary.json), the input provides a topic, recent messages with IDs and timestamps, and current stored `memories`:

```json
{
  "topic": "晨间签到日期",
  "timezone": "Asia/Shanghai",
  "messages": [
    {"id": "ctx-01", "role": "assistant", "text": "晨间签到这次也放周六？", "timestamp": "2027-08-06T09:00:00+08:00"},
    {"id": "u178", "role": "user", "text": "这周得提前到周五签到，但只提前这一次，下周起照常周六。", "timestamp": "2027-08-06T09:01:00+08:00"}
  ],
  "memories": [
    {"id": "m50", "slot": "晨间签到日期", "value": "周六", "scope": "durable", "valid_from": null, "valid_until": null}
  ]
}
```

Before fine-tuning, the base model frequently violates protocol constraints on this task, such as issuing an `update` that mutates `scope` from `durable` to `interval` or attaching `valid_from` dates to durable facts. After fine-tuning, the adapter produces a valid traceable addition (full preview in [`examples/temporary.output.json`](examples/temporary.output.json)):

```json
{
  "status": "propose",
  "operations": [
    {
      "kind": "add",
      "reason": "temporary_exception",
      "target_id": "m50",
      "evidence_ids": ["u178"],
      "memory": {
        "slot": "晨间签到日期",
        "value": "周五",
        "scope": "interval",
        "valid_from": "2027-08-02",
        "valid_until": "2027-08-09"
      }
    }
  ]
}
```

Once `memory.py` validates and applies the proposal, durable record `m50` (Saturday) stays intact while a half-open interval exception (Friday, `2027-08-02` through `2027-08-09` exclusive) is added and linked back to message `u178`. For duplicates, hypotheticals, third-party reports, or unconfirmed assistant guesses, the model returns `{"operations":[],"status":"noop"}`; for undecided intents, it returns `{"operations":[],"status":"defer"}`.

### Directory Structure

```text
traceable-dialogue-memory/
├── traceable-dialogue-memory.ipynb      # English compiled notebook
├── traceable-dialogue-memory-zh.ipynb   # Chinese compiled notebook
├── recipe.py                            # Asset fetch, SHA-256 verify, train & rescore CLI
├── memory.py                            # Prompt template, strict schema validator & state applier
├── data.py                              # Synthetic dataset utilities and row loaders
├── model_runtime.py                     # Transformers + PEFT NF4 runtime and GPU watch guard
├── train.py                             # QLoRA SFT training script (completion-only loss)
├── evaluate.py                          # Single-turn infer, batch eval, multi-turn replay & compare
├── gpu.sh                               # Exclusive GPU flock wrapper
├── project-env.sh                       # Offline cache paths and environment isolation
├── training-config.json                 # Hyperparameters and pinned asset SHA-256 digests
├── model-files.json                     # Official Ling-3.0-tiny snapshot file checksums
├── requirements.lock.txt                # Locked Python package versions
├── examples/                            # Sample inputs and reference outputs (temporary/correction/no-change)
└── results/                             # Reference test, replay, protocol and training metrics
```

+++

## 6. Step-by-Step Guide

Run all commands below from `guide/finetuning/ling-3.0-tiny/by-community/traceable-dialogue-memory/`.

### Step 1: Create Virtual Environment and Install Locked Dependencies

```{code-cell} ipython3
%%bash
# Create Python 3.11 virtual environment and install pinned CUDA 12.6 dependencies
python3.11 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r requirements.lock.txt
```

### Step 2: Fetch and Verify the Base Model and Release Assets

`recipe.py` verifies both the base model checksum manifest [`model-files.json`](model-files.json) and the SHA-256 hashes of the dataset manifest and LoRA adapter. If you already have a local `Ling-3.0-tiny` snapshot, place it under `models/Ling-3.0-tiny/` and run `verify-model`.

```{code-cell} ipython3
%%bash
# Download and verify the official Ling-3.0-tiny snapshot (ModelScope by default)
.venv/bin/python recipe.py fetch-model

# Fetch pinned LoRA adapter, dataset, and reference traces from Hugging Face
.venv/bin/python recipe.py fetch-assets --assets assets

# Alternative: fetch identical SHA-256 verified assets from ModelScope mirror
# .venv/bin/python recipe.py fetch-assets --assets assets --source modelscope
```

### Step 3: Run Single-Case Traceable Inference

`evaluate.py infer` simulates applying the model proposal on a copy of the input and prints the before-state, structured proposal, after-state, and supporting message text. You can also try `examples/correction.json` and `examples/no-change.json`:

```{code-cell} ipython3
%%bash
# Run single-case traceable inference on the temporary exception example
bash gpu.sh .venv/bin/python evaluate.py infer \
  --adapter assets/adapter \
  --input examples/temporary.json
```

### Step 4: Rescore Published Predictions (CPU) or Rerun Evaluation (GPU)

To verify the reported 450-case scores without a GPU, run `recipe.py score` against the downloaded traces. Full GPU regeneration under NF4 `use_cache=False` is available via the second cell (expect long runtime due to full-prefix NF4 decoding):

```{code-cell} ipython3
%%bash
# Rescore published 450-case base and adapter predictions on CPU
.venv/bin/python recipe.py score --assets assets
```

```{code-cell} ipython3
%%bash
# Optional: regenerate 450-case test traces and compare base vs adapter on GPU
bash gpu.sh .venv/bin/python evaluate.py evaluate \
  --data assets/data/test.jsonl \
  --traces runs/base.jsonl \
  --output runs/base.json

bash gpu.sh .venv/bin/python evaluate.py evaluate \
  --adapter assets/adapter \
  --data assets/data/test.jsonl \
  --traces runs/adapter.jsonl \
  --output runs/adapter.json

.venv/bin/python evaluate.py compare --base runs/base.json --adapter runs/adapter.json

# Optional: rerun 50-chain 5-turn multi-turn replay evaluation
bash gpu.sh .venv/bin/python evaluate.py replay \
  --data assets/data/replay.jsonl \
  --traces runs/replay-adapter.jsonl
```

### Step 5: Reproduce 400-Step QLoRA Fine-Tuning

`recipe.py train` verifies the dataset manifest digest before launching `train.py` with the hyperparameters in [`training-config.json`](training-config.json) (2 epochs / 400 steps, checkpointing every 25 steps and selecting the lowest validation-loss adapter):

```{code-cell} ipython3
%%bash
# Verify data manifest and reproduce 400-step NF4 QLoRA training
.venv/bin/python recipe.py train --assets assets --output runs/recipe-train
```

+++

## 7. Typical Results

### 7.1 Author 450-Case Held-Out Test & 50-Chain Replay (NF4 4-bit, `use_cache=False`)

Both arms share the identical NF4 base, prompt format, and greedy decoding settings (raw artifacts in [`results/independent-comparison.json`](results/independent-comparison.json) and [`results/replay-comparison.json`](results/replay-comparison.json)):

| Metric | Base Model (NF4) | With LoRA Adapter (NF4) | Delta |
| :--- | ---: | ---: | ---: |
| Post-Apply Memory State Accuracy (450 cases) | 8.0% (36/450) | 80.0% (360/450) | +72.0 pp |
| Exact Status & Operation Set Match (450 cases) | 5.3% (24/450) | 79.6% (358/450) | +74.2 pp |
| Strict JSON & Schema Validity Rate (450 cases) | 13.8% (62/450) | 99.8% (449/450) | +86.0 pp |
| Evidence ID Exact Recall (312 gold operations) | 7.7% (24/312) | 68.3% (213/312) | +60.6 pp |
| Unsupported Change Rate Among Valid Outputs (lower is better) | 61.3% (38/62) | 18.0% (81/449) | -43.3 pp |
| 50-Chain 5-Turn Replay Probe Accuracy (500 probes) | 14.0% (70/500) | 81.4% (407/500) | +67.4 pp |
| Chains Passing All 5 Turns (50 chains) | 0/50 | 22/50 | +22 chains |

### 7.2 Independent Zero-Overlap Verification & 4-Mode Precision Ablation (NVIDIA L4)

On a single NVIDIA L4 (22.0 GB), in addition to verifying the adapter tensor fingerprint (102 attention modules, 2.80M parameters, 0 routed experts, all `lora_B` tensors non-zero), we ran two independent evaluation suites:

- 72-case stress suite (32 stratified author test cases covering all 16 `case_type` values plus 40 newly synthesized zero-overlap Chinese adversarial cases, evaluated under BF16 eager + FusedMoE + `use_cache=True`): even with QLoRA NF4-to-BF16 precision shift, overall memory state accuracy rose from 26.4% (19/72) to 58.3% (42/72), exact operation accuracy rose from 18.1% to 58.3%, pure-negative false-write rate dropped from 39.3% (11/28) to 7.1% (2/28, and from 78.6% to 14.3% on the 14 synthetic refusal cases), and valid-output unsupported rate dropped from 58.1% to 16.0%.
- 13-case live API walkthrough spanning L1 CRUD through L5 temporary intervals: the base model achieved 2/13 exact operation matches (mean latency 5.57 s), while the fine-tuned adapter achieved 13/13 exact matches (mean latency 4.26 s, with refusal cases completing in 1.34 s).

Four-mode precision and KV-cache ablation measured on the same NVIDIA L4 (across the 8 BF16-failing subset cases plus 5 measured NF4 `use_cache=False` queries):

| Runtime Mode | Static VRAM | Schema Validity & Accuracy | Measured Latency per Query (L4) |
| :--- | :--- | :--- | :--- |
| NF4 4-bit Eager + `use_cache=False` (author default) | 4.5 GB | 3/3 valid & 3/3 state-correct (matches 450-case 99.8% validity) | 22.8 s – 344.7 s (~167 s for 66 tok) |
| NF4 4-bit Eager + `use_cache=True` | 4.5 GB | 6/8 valid, 3/8 state-correct (NF4 incremental cache drift on some cases) | 4.6 s – 40.7 s (~20 s for 66 tok) |
| BF16 Eager + FusedMoE + `use_cache=False` | 14.7 GB | 8/8 state match with BF16 `use_cache=True` | 2.0 s – 29.1 s (~14.6 s for 66 tok) |
| BF16 Eager + FusedMoE + `use_cache=True` | 14.7 GB | 69.4% valid / 58.3% state on 72 cases (~18% NF4-to-BF16 key omissions) | 1.0 s – 12.5 s (mean 5.5 s, 20–29× faster) |

+++

## 8. Troubleshooting and Further Exploration

### Lightweight Hardware Requirements and Low-Latency Serving

- Consumer 12 GB to 16 GB GPUs can run both NF4 QLoRA training (10.67 GiB peak reserved VRAM) and single-query NF4 inference (4.5 GiB static VRAM). On shared machines or cloud Colab runtimes where exclusive GPU locking and offline isolation are unnecessary, invoke `evaluate.py` directly with `MEMORY_BASE_MODEL_DIR` pointing to the downloaded `Ling-3.0-tiny` snapshot instead of wrapping commands with `gpu.sh`.
- If you need interactive serving latency (1–6 seconds per request) without cross-precision key omissions, combine this dataset with the `fused_moe_patch.py` utility from [`open-schema-tool-router`](../open-schema-tool-router/open-schema-tool-router.ipynb) and retrain the LoRA adapter in native BF16 on a single 24 GB GPU. Our ablation confirmed that native BF16 + FusedMoE matches `use_cache=True` and `use_cache=False` 8/8 on state accuracy while avoiding both the 100–345 s NF4 decode bottleneck and QLoRA quantization shift.

### Common Issues

- `YIELD_GPU` exit code 75 when running `evaluate.py`: `GPUWatch` in `model_runtime.py` requires at least 20,000 MiB of free GPU memory and no other active GPU processes. On 16 GB GPUs or desktop workstations, lower `free_min=20000` in `evaluate.py` (`load_with_gpu`) or call `load_runtime` directly.
- Network errors after sourcing `project-env.sh`: `project-env.sh` exports `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Run `recipe.py fetch-model` and `recipe.py fetch-assets` directly (without `gpu.sh`) during initial download, then use the offline wrappers for training and evaluation.
- Dependency version conflicts: `Ling-3.0-tiny` remote modeling code requires `transformers==4.57.6` (`<5.0`). If installing `flash-linear-attention` for KDA acceleration, pin `pip install --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2` so `transformers` is not upgraded inadvertently.

### Further Exploration

- Offload calendar arithmetic to deterministic code: instead of asking a compact MoE model to calculate ISO calendar dates across month and year boundaries, have the model emit relative temporal tags (`this_week`, `next_week`, `specific_date`) and resolve concrete `valid_from` / `valid_until` dates deterministically from the utterance timestamp and timezone.
- Expand to multi-slot real-world conversations: the current 1,600-example dataset focuses on single-topic updates with clean slot names; adding multi-slot utterances and colloquial naming variations will improve generalization in real assistant deployments.
