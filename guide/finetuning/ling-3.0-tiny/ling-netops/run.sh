#!/usr/bin/env bash
# Run inside an isolated virtual environment. Does not upload anything.
set -euo pipefail
cd "$(dirname "$0")"
mode="${1:-check}"
case "$mode" in
  check|smoke|full) ;;
  *) echo "Usage: bash run.sh check|smoke|full"; exit 2 ;;
esac
python3 -m unittest -v
if [[ -n "${NETOPS_TEACHER_FILE:-}" ]]; then
  python3 recipe.py build --teacher-file "$NETOPS_TEACHER_FILE"
else
  python3 recipe.py build
fi
if [[ "$mode" == check ]]; then exit 0; fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv
df -h .
python3 -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,12), "Use Python 3.10–3.12"'
if [[ ! -x .venv/bin/python ]]; then python3 -m venv .venv; fi
py=.venv/bin/python
"$py" -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1
"$py" -m pip install -r requirements.txt
"$py" -m pip check
"$py" - <<'PY'
import torch
from fla.ops.kda import chunk_kda, fused_recurrent_kda
from transformers import DynamicLayer
from peft import PeftModel
assert torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
PY
mkdir -p runs
"$py" -m pip freeze >runs/environment.txt
"$py" recipe.py download
"$py" recipe.py smoke
"$py" recipe.py eval --split dev --groups 1
if [[ "$mode" == smoke ]]; then exit 0; fi
"$py" recipe.py train
"$py" recipe.py eval --split dev --groups 1 --tuned
"$py" recipe.py report --split dev --groups 1
"$py" recipe.py eval --split test
"$py" recipe.py eval --split test --tuned
"$py" recipe.py report --split test
