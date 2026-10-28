#!/usr/bin/env bash
# Main validation suite plus the reference sensitivity/control runs. Sequential.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$ROOT"
delay=""
out=""
resume=0
plan=0
usage() {
  echo 'Usage: bash run_complete_suite.sh --oni-publication-delay-months N [--output-root outputs/NAME] [--resume] [--plan]'
  echo 'N is an assumed number of months AFTER the centered season ends, not a measured delay.'
}
while (($#)); do
  case "$1" in
    --oni-publication-delay-months) (($# >= 2)) || { usage >&2; exit 2; }; delay="$2"; shift 2 ;;
    --output-root) (($# >= 2)) || { usage >&2; exit 2; }; out="$2"; shift 2 ;;
    --resume) resume=1; shift ;;
    --plan) plan=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done
[[ "$delay" =~ ^[0-9]+$ ]] || { echo "Supply a nonnegative integer ONI publication-delay assumption" >&2; exit 2; }
out="${out:-outputs/complete_oni${delay}}"
# Keep results inside the bind-mounted project; prevent path traversal and absolute paths.
[[ "$out" == outputs/* && "$out" != *..* ]] || { echo "output-root must be a relative path under outputs/" >&2; exit 2; }
extra=()
((resume)) && extra+=(--resume)
((plan)) && extra+=(--plan)
run_one() {
  local label="$1"; shift
  echo "=== ${label} ==="
  bash ./run_rocm.sh python -u astra.py "$@" --oni-publication-delay-months "$delay" \
    --output-dir "$out/$label" "${extra[@]}"
}
run_one main --suite full --spatial on
run_one spatial_off --suite baseline --spatial off
run_one spatial_knn5 --suite baseline --spatial knn5
run_one delay1 --suite baseline --spatial on --case-delay-months 1
run_one delay2 --suite baseline --spatial on --case-delay-months 2
run_one population_offset --suite baseline --spatial on --population-offset
run_one bce01 --suite baseline --spatial on --models kda,gru,kda_bce,gru_bce --aux-bce-weight 0.1
run_one bce03 --suite baseline --spatial on --models kda,gru,kda_bce,gru_bce --aux-bce-weight 0.3
run_one lookback12 --suite baseline --spatial on --lookback 12
run_one lookback36 --suite baseline --spatial on --lookback 36
printf '\nAll requested validation scenarios completed. Results are in %s.\n' "$out"
