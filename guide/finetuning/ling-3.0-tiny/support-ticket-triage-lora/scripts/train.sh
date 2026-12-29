#!/usr/bin/env bash
# Single-GPU QLoRA training for the support-ticket triage recipe.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_DIR="${LING_MODEL_DIR:-models/Ling-3.0-tiny}"
OUT_DIR="${1:-runs/support-ticket-qlora}"

python train_lora.py \
  --model-dir "$MODEL_DIR" \
  --data-dir data \
  --output-dir "$OUT_DIR" \
  --precision "${PRECISION:-nf4}" \
  --rank 8 \
  --alpha 16 \
  --dropout 0.05 \
  --lr 1e-4 \
  --epochs 3 \
  --batch-size 1 \
  --grad-accum 8 \
  --max-length 1024 \
  --eval-samples 64 \
  --save-steps 100 \
  --seed 42
