#!/usr/bin/env bash
# Run a command inside a disposable ROCm container with persistent project files.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
IMAGE="${ASTRA_IMAGE:-epikd-astra:1.1}"
if (($# == 0)); then
  echo "Usage: bash run_rocm.sh python -u astra.py [arguments...]" >&2
  exit 2
fi
command -v docker >/dev/null || { echo "Docker not found on this host" >&2; exit 1; }
[[ -e /dev/kfd && -e /dev/dri ]] || { echo "ROCm devices /dev/kfd and /dev/dri are missing" >&2; exit 1; }
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "Build image $IMAGE first; see RUNBOOK.md" >&2; exit 1; }
exec docker run --rm \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --ipc=host --ulimit nofile=1048576:1048576 \
  -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" \
  -v "$ROOT:/workspace/epikd" -w /workspace/epikd \
  "$IMAGE" "$@"
