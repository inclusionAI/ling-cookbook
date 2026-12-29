#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/project-env.sh"
mkdir -p runs
if test -e "${MEMORY_PAUSE_FILE:-runs/pause}"; then echo "Pause requested by runs/pause"; exit 75; fi
exec flock -n -E 75 "${MEMORY_GPU_LOCK:-runs/gpu.lock}" "$@"
