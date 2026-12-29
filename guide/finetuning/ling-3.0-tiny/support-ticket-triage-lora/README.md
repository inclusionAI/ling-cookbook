<p align="right">
  <b>English</b> | <a href="README-zh.md">简体中文</a>
</p>

# Support-Ticket Triage Assistant with Ling-3.0-tiny (Single-GPU QLoRA)

Turn a free-form e-commerce customer message into a structured after-sales ticket that can be routed directly: strict JSON with `intent`, `urgency`, `order_id`, `category`, `route`, and `need_human`.

This recipe provides reproducible synthetic data generation, QLoRA training, base/adapter inference, and offline evaluation. Validation/test splits use **wording templates and product vocabularies disjoint from training**, so scores measure rule learning and extraction rather than sentence memorisation.

> **Validation scope**: The author's submission environment has no CUDA GPU, so full QLoRA training was **not** executed here and no accuracy numbers are claimed. Dataset construction, label consistency, and the offline scorer pass 11 CPU unit tests (see below). On a single ≥ 24 GB GPU, run the commands to generate `results/base-report.json`, `results/adapter-report.json`, and `results/comparison.json` from real runs.

## Task schema

```json
{"intent":"退货","urgency":"中","order_id":"ORD-2026-123456","category":"服饰","route":"售后组","need_human":false}
```

| Field | Values / rule |
| :--- | :--- |
| `intent` | `退款` / `退货` / `换货` / `物流查询` / `发票` / `账户` / `投诉` / `咨询` |
| `urgency` | `低` / `中` / `高` (urgent wording such as “today”, “ASAP”, “this week” vs. relaxed phrasing) |
| `order_id` | Canonical `ORD-YYYY-NNNNNN` or `null`; ignore distractor old-order IDs and select the order for the current request |
| `category` | `服饰` / `数码` / `家电` / `美妆` / `食品` / `家居` / `其他`; test products are unseen during training |
| `route` | Complaints → `投诉升级组`; refund/return/exchange → `售后组`; logistics → `物流组`; invoice → `财务组`; account → `账户组`; inquiry → `售前组` |
| `need_human` | `true` when `urgency=="高"`, `intent=="投诉"`, or the user explicitly asks for a human agent |

## Data design

- Sizes: `train=1200`, `validation=150`, `test=150`, balanced across intents, urgency levels, and categories.
- No template overlap across splits; product vocabularies are disjoint across splits.
- Traps: ~21% of examples contain two order IDs (old-order distractor), ~15% have no order ID (target `null`), ~20% explicitly request a human agent even with low/medium urgency.
- `data/manifest.json` records SHA-256 checksums; `train_lora.py` verifies them before training.

## Layout

```text
support-ticket-triage-lora/
├── README.md / README-zh.md
├── requirements.txt
├── train_lora.py                 # Transformers + PEFT + bitsandbytes QLoRA SFT
├── infer.py                      # greedy base/adapter inference to JSONL
├── data/
│   ├── build_dataset.py          # deterministic generator (stdlib only)
│   ├── train.jsonl / validation.jsonl / test.jsonl
│   └── manifest.json
├── eval/evaluate.py              # scoring, per-intent breakdown, base-vs-adapter comparison
├── scripts/train.sh, scripts/eval.sh
└── tests/test_pipeline.py        # 11 CPU unit tests
```

## Quick start

```bash
# 1) Dependencies and model snapshot (Python 3.12 + CUDA 12.6 recommended)
pip install -r requirements.txt
huggingface-cli download inclusionAI/Ling-3.0-tiny --local-dir models/Ling-3.0-tiny

# 2) (Optional) regenerate the deterministic dataset
python data/build_dataset.py --output-dir data

# 3) QLoRA training on one ≥24 GB GPU (RTX 4090/A10 class)
bash scripts/train.sh
# = python train_lora.py --model-dir models/Ling-3.0-tiny --data-dir data \
#     --output-dir runs/support-ticket-qlora --precision nf4 --rank 8 --alpha 16 \
#     --dropout 0.05 --lr 1e-4 --epochs 3 --batch-size 1 --grad-accum 8 \
#     --max-length 1024 --save-steps 100 --seed 42

# 4) Base and adapter inference + offline evaluation
bash scripts/eval.sh
# Manual equivalent:
# python infer.py --model-dir models/Ling-3.0-tiny --precision nf4 \
#   --data data/test.jsonl --output results/base-predictions.jsonl
# python infer.py --model-dir models/Ling-3.0-tiny --precision nf4 \
#   --adapter runs/support-ticket-qlora/adapter-final \
#   --data data/test.jsonl --output results/lora-predictions.jsonl
# python eval/evaluate.py --data data/test.jsonl \
#   --base results/base-predictions.jsonl \
#   --adapter results/lora-predictions.jsonl --output-dir results
```

Training uses assistant-response-only loss (prompt tokens masked to `-100`), attention-projection LoRA targeting the Ling-3.0-tiny module names, `eager` attention, BF16 compute, and NF4 double-quantised base weights. Inference defaults to greedy decoding with `use_cache=False` (full-prefix decoding), matching the pinned-checkpoint regression note in `traceable-dialogue-memory`; pass `--use-cache` only after verifying your environment.

## Evaluation metrics

`eval/evaluate.py` reports:
- `valid_json_rate` (leading JSON object, optional fenced block, no trailing content after JSON);
- `schema_valid_rate` (exact 6 keys, valid enums/types);
- `exact_match_rate` and per-field `field_accuracy` (canonical order-ID normalisation);
- `by_intent` breakdown and `per_case` errors;
- `comparison.json` with deltas and acceptance checks (`exact_match_improves`, `schema_valid_rate ≥ 99%`, no regression on `order_id`/`need_human`).

## Local verification (CPU)

```bash
python -m unittest discover -s tests -p "test_*.py" -v
python -m py_compile train_lora.py infer.py data/build_dataset.py eval/evaluate.py
```

Verified: deterministic dataset, committed files match generator, disjoint split templates/products, label-rule assertions, register/scorer boundary cases, syntax compilation. **Not verified**: GPU training results (to be filled from real runs; do not invent numbers).

## Limitations

- Synthetic template data needs domain adaptation with desensitised real tickets before production use.
- LoRA only targets attention projections; multi-intent/ambiguous messages and schema-constrained decoding are natural extensions.
- Field-level exact match is the current metric; production evaluation should add business-cost weighted scoring and human sampling.

## AI Usage Strategy Report

AI coding assistant was used to draft data templates, scripts, unit tests, and documentation. All label rules are generated by code and asserted in tests; deterministic dataset checks and scorer edge cases were actually run locally on CPU. Suggestions to fabricate post-training metrics or duplicate the existing word-memory recipe were rejected. Full GPU training and real accuracy results remain to be run and recorded honestly by maintainers or follow-up contributors.
