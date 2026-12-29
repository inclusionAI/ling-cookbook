#!/usr/bin/env bash
# Usage: serve.sh <model_path> <gpus> <port> <log> [extra areno serve args...]
# Starts areno serve detached; returns once the server is ready.
set -u
orig_pwd=$(pwd)
abs_path() {
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    *)  printf '%s/%s\n' "$orig_pwd" "$1" ;;
  esac
}
model=$1 gpus=$2 port=$3 log=$(abs_path "$4")
shift 4
if [ -e "$model" ] || [[ "$model" == ./* ]] || [[ "$model" == ../* ]]; then
  model=$(abs_path "$model")
fi
resolved_args=()
while [ $# -gt 0 ]; do
  case "$1" in
    --lora-adapter-path|--decision-checkpoint)
      resolved_args+=("$1")
      if [ $# -ge 2 ]; then
        resolved_args+=("$(abs_path "$2")")
        shift 2
        continue
      fi
      ;;
    --lora-adapter-path=*)
      resolved_args+=("--lora-adapter-path=$(abs_path "${1#--lora-adapter-path=}")")
      shift
      continue
      ;;
    --decision-checkpoint=*)
      resolved_args+=("--decision-checkpoint=$(abs_path "${1#--decision-checkpoint=}")")
      shift
      continue
      ;;
    *)
      resolved_args+=("$1")
      ;;
  esac
  shift
done
AR=${ARENO_VENV:+$ARENO_VENV/bin/}areno  # set ARENO_VENV, or have `areno` on PATH
ngpu=$(echo "$gpus" | tr ',' '\n' | wc -l)

# Run outside any AReno source checkout so the installed (compiled) package is imported.
mkdir -p "$(dirname "$log")"
cd /tmp
CUDA_VISIBLE_DEVICES=$gpus HF_HUB_OFFLINE=1 setsid nohup "$AR" serve \
  --model-path "$model" --tp-size "$ngpu" --world-size "$ngpu" \
  --host 127.0.0.1 --port "$port" --attn-backend flash \
  --max-running-prompts 16 ${resolved_args[@]+"${resolved_args[@]}"} > "$log" 2>&1 < /dev/null &
pid=$!
for _ in $(seq 1 90); do
  grep -q "Uvicorn running" "$log" && { echo "ready port=$port pid=$pid"; exit 0; }
  kill -0 "$pid" 2>/dev/null || { echo "server exited"; tail -20 "$log"; exit 1; }
  sleep 10
done
echo "timeout waiting for server"; exit 1
