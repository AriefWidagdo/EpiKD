#!/usr/bin/env bash
# =============================================================================
#  setup_epikd_container.sh — create the EpiKD container on the MI300X droplet.
#
#  This mirrors the verified container discipline from the GPU Droplet project
#  (build_container.sh / Log.md), adapted for EpiKD:
#
#   1. NO expandable_segments. PYTORCH_*_ALLOC_CONF must stay unset — on ROCm
#      7.14 it breaks the allocator (OOM with >170 GiB free).
#   2. --ulimit nofile=1048576:1048576 (default 1024 starves mmap-heavy loads).
#   3. GPU devices: --device=/dev/kfd --device=/dev/dri --group-add video.
#   4. A SEPARATE container named `epikd`. Do NOT reuse the `comfy` container:
#      ComfyUI's dependency stack is unrelated and recreating containers wipes
#      pip installs. EpiKD needs only the ROCm PyTorch image + light deps.
#   5. No published ports. EpiKD is a batch job; nothing needs to listen.
#
#  Usage (on the droplet, as root):
#     EPIKD_HOST_DIR=/root/EpiKDv1.1Wonder bash setup_epikd_container.sh
#
#  EPIKD_HOST_DIR is the droplet-side path of this folder (uploaded by scp).
#  It is mounted at /workspace/epikd inside the container.
# =============================================================================
set -euo pipefail

IMAGE="${IMAGE:-rocm/pytorch:rocm7.14_ubuntu24.04_py3.12_pytorch_release_2.12.0}"
CONTAINER="${CONTAINER:-epikd}"
HOST_DIR="${EPIKD_HOST_DIR:-/root/EpiKDv1.1Wonder}"

[ "$(id -u)" = 0 ] || { echo "FATAL: run as root" >&2; exit 1; }
command -v docker >/dev/null || { echo "FATAL: docker missing on this droplet" >&2; exit 1; }
[ -f "$HOST_DIR/epikd_experiment.py" ] || {
  echo "FATAL: $HOST_DIR/epikd_experiment.py not found." >&2
  echo "Upload this folder to the droplet first (see RUNBOOK.md section 3)." >&2
  exit 1
}
if [ -n "${PYTORCH_CUDA_ALLOC_CONF:-}" ] && \
   printf '%s' "$PYTORCH_CUDA_ALLOC_CONF" | grep -q expandable_segments; then
  echo "FATAL: PYTORCH_CUDA_ALLOC_CONF contains expandable_segments; unset it first." >&2
  exit 1
fi
if [ -n "${PYTORCH_HIP_ALLOC_CONF:-}" ] && \
   printf '%s' "$PYTORCH_HIP_ALLOC_CONF" | grep -q expandable_segments; then
  echo "FATAL: PYTORCH_HIP_ALLOC_CONF contains expandable_segments; unset it first." >&2
  exit 1
fi

# The PyTorch preinstall on DigitalOcean caches this exact image. Pull only if absent.
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo ">>> image not cached locally; pulling $IMAGE (large, one-time)"
  docker pull "$IMAGE"
fi

echo ">>> (re)creating container $CONTAINER from $IMAGE"
echo ">>> host mount: $HOST_DIR -> /workspace/epikd"
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
docker run -d --name "$CONTAINER" \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --ipc=host \
  --ulimit nofile=1048576:1048576 \
  -v "$HOST_DIR":/workspace/epikd \
  -w /workspace/epikd \
  "$IMAGE" sleep infinity

echo ">>> container up:"
docker ps --filter name="$CONTAINER" --format '    {{.Names}}  {{.Status}}'
echo ">>> nofile limit: $(docker exec "$CONTAINER" bash -lc 'ulimit -n')"

echo ">>> installing non-torch dependencies (torch comes from the image)"
docker exec -i "$CONTAINER" bash -lc '
set -euo pipefail
cd /workspace/epikd
pip install --no-cache-dir -q -r requirements-rocm.txt
python3 - <<PY
import sys
import torch
print("    torch:", torch.__version__, "| hip:", torch.version.hip,
      "| cuda available:", torch.cuda.is_available())
if not torch.version.hip:
    sys.exit("FATAL: torch inside the container is not a ROCm build")
if not torch.cuda.is_available():
    sys.exit("FATAL: GPU not visible inside the container (device flags wrong)")
print("    device:", torch.cuda.get_device_name(0))
PY
'

echo ">>> running EpiKD preflight inside the container"
docker exec -i "$CONTAINER" bash -lc 'cd /workspace/epikd && python3 check_rocm.py'

echo
echo ">>> done. Next steps (see RUNBOOK.md):"
echo "    docker exec -i $CONTAINER bash -lc 'cd /workspace/epikd && python3 run_full_suite.py --stage smoke'"
echo "    # then, under tmux on the droplet host:"
echo "    #   tmux new-session -d -s epikd \"docker exec epikd bash -lc 'cd /workspace/epikd && python3 run_full_suite.py --stage full' 2>&1 | tee /root/epikd_full.log\""
