#!/usr/bin/env bash
# Evaluate base vs LoRA adapter on the held-out test split.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_DIR="${LING_MODEL_DIR:-models/Ling-3.0-tiny}"
RUN_DIR="${1:-runs/support-ticket-qlora}"
RESULT_DIR="${2:-results}"
mkdir -p "$RESULT_DIR"

python infer.py \
  --model-dir "$MODEL_DIR" \
  --data data/test.jsonl \
  --output "$RESULT_DIR/base-predictions.jsonl" \
  --precision nf4

python infer.py \
  --model-dir "$MODEL_DIR" \
  --adapter "$RUN_DIR/adapter-final" \
  --data data/test.jsonl \
  --output "$RESULT_DIR/lora-predictions.jsonl" \
  --precision nf4

python eval/evaluate.py \
  --data data/test.jsonl \
  --base "$RESULT_DIR/base-predictions.jsonl" \
  --adapter "$RESULT_DIR/lora-predictions.jsonl" \
  --output-dir "$RESULT_DIR"
