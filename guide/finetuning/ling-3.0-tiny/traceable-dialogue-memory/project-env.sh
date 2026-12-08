#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
project="$PWD"
umask 077
mkdir -p .cache/tmp .cache/hf .cache/xdg .cache/triton .cache/cuda .cache/torch
export TMPDIR="$project/.cache/tmp" XDG_CACHE_HOME="$project/.cache/xdg" HF_HOME="$project/.cache/hf"
export MODELSCOPE_CACHE="$project/.cache/modelscope" PIP_CACHE_DIR="$project/.cache/pip"
export TRITON_CACHE_DIR="$project/.cache/triton" CUDA_CACHE_PATH="$project/.cache/cuda" TORCH_HOME="$project/.cache/torch"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
