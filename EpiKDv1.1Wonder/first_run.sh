#!/usr/bin/env bash
# =============================================================================
#  first_run.sh — EpiKD v1.1 first run on the MI300X droplet, end to end.
#
#  Run this ON THE DROPLET, as root, from inside this folder, under tmux:
#
#     cd /root/EpiKDv1.1Wonder
#     tmux new-session -d -s epikd \
#       "bash /root/EpiKDv1.1Wonder/first_run.sh 2>&1 | tee /root/epikd_first_run.log"
#
#  Sequence (stops loudly at the first failure — nothing is skipped silently):
#     1. sha256sum -c SHA256SUMS.txt     (hash guard on code + data)
#     2. setup_epikd_container.sh        (creates the `epikd` ROCm container,
#                                         installs non-torch deps, preflight)
#     3. Smoke stage                     (preflight + naive/KDA, 2 epochs)
#     4. Smoke verification              (DONE marker, scores present, and the
#                                         run really used ROCm/HIP on the GPU)
#     5. Full suite                      (tuning -> rolling -> sample
#                                         efficiency -> locked test run)
#
#  The full stage takes hours. Because this script is meant to run under
#  tmux, a dropped SSH connection does not kill it. Monitor with:
#     tail -f /root/epikd_first_run.log
#  or the per-stage log at logs/full.log inside this folder.
#
#  Do NOT run this on anything except the droplet: step 2 needs root+docker,
#  and the smoke verification in step 4 requires a ROCm/HIP backend.
# =============================================================================
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONTAINER="${CONTAINER:-epikd}"
cd "$DIR"

ts() { printf '\n[%s] === %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf '\n!!! FIRST RUN ABORTED: %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" = 0 ] || die "run as root on the droplet"
command -v docker >/dev/null || die "docker missing on this droplet"
[ -f "$DIR/SHA256SUMS.txt" ] || die "SHA256SUMS.txt missing — wrong folder?"

# -----------------------------------------------------------------------------
ts "1/5 hash guard (code + data must match SHA256SUMS.txt)"
# -----------------------------------------------------------------------------
sha256sum -c SHA256SUMS.txt || die "hash mismatch — re-upload the package, do not run a mismatched copy"

# -----------------------------------------------------------------------------
ts "2/5 container setup (ROCm image, deps, preflight)"
# -----------------------------------------------------------------------------
EPIKD_HOST_DIR="$DIR" CONTAINER="$CONTAINER" bash setup_epikd_container.sh

# -----------------------------------------------------------------------------
ts "3/5 smoke stage (proves the ROCm path in minutes)"
# -----------------------------------------------------------------------------
docker exec -i "$CONTAINER" bash -lc \
  'cd /workspace/epikd && python3 run_full_suite.py --stage smoke'

# -----------------------------------------------------------------------------
ts "4/5 smoke verification"
# -----------------------------------------------------------------------------
[ -f outputs/smoke.DONE.json ] || die "smoke DONE marker missing"
[ -s outputs/00_smoke/scores_test.csv ] || die "smoke scores_test.csv missing/empty"
grep -q "kda" outputs/00_smoke/scores_test.csv || die "smoke scores contain no kda rows"
grep -q '"backend": "ROCm/HIP"' outputs/00_smoke/split_manifest.json \
  || die "smoke run did not use ROCm/HIP (wrong torch/device) — check split_manifest.json"
grep -q "MI300X" outputs/00_smoke/split_manifest.json \
  || die "smoke run did not see an MI300X — check split_manifest.json"
echo "smoke verified: ROCm/HIP on MI300X, scores present"

# -----------------------------------------------------------------------------
ts "5/5 full suite (tuning -> rolling -> sample efficiency -> locked test)"
# -----------------------------------------------------------------------------
echo "This stage takes hours. Cost accrues at the droplet rate while it runs."
echo "Progress: tail -f logs/full.log   (inside this folder, via the mount)"
docker exec -i "$CONTAINER" bash -lc \
  'cd /workspace/epikd && python3 run_full_suite.py --stage full'

[ -f outputs/full.DONE.json ] || die "full DONE marker missing after full stage"
echo
cat outputs/full.DONE.json

ts "FIRST RUN COMPLETE"
echo "Outputs: $DIR/outputs/10_full_suite"
echo "Next: verify with RUNBOOK.md Section 8, download outputs+logs (Section 9),"
echo "then discuss teardown with the user — idle droplets bill at full rate."
