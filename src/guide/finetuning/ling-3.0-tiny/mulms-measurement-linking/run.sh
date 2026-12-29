#!/usr/bin/env bash
# Explicit, local stages. No package installs, downloads, uploads or polling.
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
model="${MODEL:-Ling-3.0-tiny}"
adapter="${ADAPTER:-adapter}"
mode="${PROMPT_MODE:-context}"
case "${1:-help}" in
  cpu)
    export CUDA_VISIBLE_DEVICES=""
    python tests.py
    python corpus.py --raw raw --out data
    python checks.py --prompt-mode "$mode"
    python baselines.py --split train
    python baselines.py --split validation
    python verify_results.py --split train
    python verify_results.py --split validation --methods logit
    python infer.py --nearest --out runs/example_nearest.jsonl
    ;;
  prepare)
    export CUDA_VISIBLE_DEVICES=""
    python download.py --verify-only --model "$model"
    python encode.py --model "$model" --prompt-mode "$mode"
    python audit.py --split validation --methods logit
    ;;
  probe)
    export CUDA_VISIBLE_DEVICES=""
    python probe.py
    ;;
  pilot)
    python -u experiment.py fit --model "$model" --recipe pilot.json --out runs/pilot
    ;;
  extract|fit)
    python -u experiment.py "$1" --model "$model"
    ;;
  domain-fit)
    python -u domain.py fit --model "$model"
    ;;
  seed-fit)
    python -u replica.py fit --model "$model"
    ;;
  seed-test)
    python -u replica.py test --model "$model"
    ;;
  test)
    test -s runs/frozen.json
    python baselines.py --split test
    python -u experiment.py test --model "$model"
    python audit.py --split validation
    python audit.py --split test
    python verify_results.py --split validation --methods base calibrated logit tuned random_drop no_competitors
    python verify_results.py --split test --methods base calibrated logit tuned random_drop no_competitors
    ;;
  domain-test)
    test -s runs/domain_frozen.json
    python domain.py cpu
    python -u domain.py test --model "$model"
    python audit.py --split test --methods base calibrated logit tuned random_drop no_competitors lodo lodo_logit
    python verify_results.py --split test --methods base calibrated logit tuned random_drop no_competitors lodo lodo_logit
    ;;
  demo)
    python -u infer.py --model "$model" --adapter "$adapter" --out direct/demo.jsonl --prompt-mode "$mode"
    ;;
  evaluate)
    python -u evaluate_adapter.py --model "$model" --adapter "$adapter" --out direct --prompt-mode "$mode"
    ;;
  compare)
    python -u evaluate_adapter.py --model "$model" --adapter runs/tuned/adapter --out direct --compare runs --prompt-mode "$mode" --contrast
    ;;
  *)
    printf '%s\n' 'bash run.sh cpu | prepare | extract | probe | pilot | fit | domain-fit | seed-fit | test | domain-test | seed-test | demo | evaluate | compare'
    exit 2
    ;;
esac
