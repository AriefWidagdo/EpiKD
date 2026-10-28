#!/usr/bin/env python3
"""EpiKD v1.1 staged runner for the full suite on the ROCm MI300X droplet.

This orchestrator does NOT reimplement the experiment. It calls the verified
reference implementation (`epikd_experiment.py`, a byte-identical copy of the
original EpiKD_Experiment.py — see SHA256SUMS.txt) as a subprocess per stage,
streams output to per-stage log files, and writes a completion marker after
each stage so an interrupted session can resume without redoing finished work.

Stages
------
preflight : `check_rocm.py` — ROCm torch, GPU compute, deps, dataset.
            Runs automatically before smoke/full unless --skip-preflight.
smoke     : Short real-data pilot (naive + KDA, 2 epochs, spatial on).
            Purpose: prove the ROCm path end-to-end (data load, windows,
            correctness tests, training, scoring, file export) in minutes
            before committing GPU-hours to the full suite.
full      : The full suite exactly as specified in EpiKD.txt Sections 7-8:
              python3 epikd_experiment.py --preset full --spatial on \
                  --run-tuning --run-rolling --run-sample-efficiency
            The `full` preset means: models = last_obs_naive, seasonal_naive,
            tree, gru, transformer, scalar_decay, kda, kda_noconv; seeds =
            17/42/2026; max epochs 100 with patience 12; rolling validation
            on; paired bootstrap on. The flags add the 8-config tuning grid
            per neural family and the 25/50/75/100% sample-efficiency runs.
            Inside the run the order is: correctness tests -> tuning ->
            rolling validation -> sample efficiency -> locked test run.

Usage (inside the `epikd` container on the droplet, under tmux for `full`):
    python3 run_full_suite.py --stage smoke
    python3 run_full_suite.py --stage full
    python3 run_full_suite.py --stage all          # preflight + smoke + full

Local validation only (NOT the droplet protocol):
    python3 run_full_suite.py --dry-run
    python3 run_full_suite.py --stage smoke --allow-non-rocm
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT = os.path.join(HERE, "epikd_experiment.py")
CHECKER = os.path.join(HERE, "check_rocm.py")
OUTPUTS = os.path.join(HERE, "outputs")
LOGS = os.path.join(HERE, "logs")
DROPLET_USD_PER_HOUR = 2.59  # MI300X on-demand price recorded in GPU Droplet/HANDOFF.md


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _allocator_guard() -> None:
    """Droplet lesson #1: expandable_segments breaks this ROCm allocator."""
    for var in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF"):
        val = os.environ.get(var, "")
        if "expandable_segments" in val:
            print(
                f"FATAL: {var} contains expandable_segments ({val!r}).\n"
                "On ROCm 7.14 / torch 2.12 this breaks the allocator "
                "(OOM with >170 GiB free; see GPU Droplet/Log.md).\n"
                f"Fix: unset {var}, then start a fresh shell/container.",
                file=sys.stderr,
            )
            raise SystemExit(2)


def _stage_commands(args: argparse.Namespace) -> dict[str, list[str]]:
    py = sys.executable
    smoke = [
        py,
        EXPERIMENT,
        "--preset", "pilot",
        "--mode", "real",
        "--spatial", "on",
        "--models", "last_obs_naive,kda",
        "--epochs", "2",
        "--output-dir", os.path.join(OUTPUTS, "00_smoke"),
    ]
    full = [
        py,
        EXPERIMENT,
        "--preset", "full",
        "--spatial", "on",
        "--run-tuning",
        "--run-rolling",
        "--run-sample-efficiency",
        "--output-dir", os.path.join(OUTPUTS, "10_full_suite"),
    ]
    if args.batch_size:
        smoke += ["--batch-size", str(args.batch_size)]
        full += ["--batch-size", str(args.batch_size)]
    if args.full_models:
        full = _replace_models(full, args.full_models)
    return {"smoke": smoke, "full": full}


def _replace_models(cmd: list[str], models: str) -> list[str]:
    """Recovery helper: restrict the full stage to a comma-separated model list."""
    return cmd + ["--models", models]


def _marker_path(stage: str) -> str:
    return os.path.join(OUTPUTS, f"{stage}.DONE.json")


# NOTE: _run_stage(stage, ...) uses `stage` as the record name for the marker
# and log files. Callers pass "full_subset" as the record name when the full
# stage is restricted to a model subset via --full-models.


def _run_stage(stage: str, cmd: list[str], args: argparse.Namespace) -> float:
    marker = _marker_path(stage)
    if os.path.isfile(marker) and not args.force:
        print(f"[{stage}] already complete (marker {marker}); skipping. Use --force to redo.")
        return 0.0
    os.makedirs(OUTPUTS, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    log_path = os.path.join(LOGS, f"{stage}.log")
    print(f"\n{'=' * 72}\n[{stage}] starting {_now()}\n[{stage}] log: {log_path}")
    print(f"[{stage}] command: {' '.join(cmd)}")
    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n# stage={stage} started={_now()}\n# cmd={' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        print(
            f"[{stage}] FAILED with exit code {proc.returncode} after {elapsed / 60:.1f} min.\n"
            f"[{stage}] Inspect the log: {log_path} (tail it; do not restart blindly).",
            file=sys.stderr,
        )
        raise SystemExit(proc.returncode)
    record = {
        "stage": stage,
        "finished_at": _now(),
        "elapsed_seconds": round(elapsed, 1),
        "elapsed_hours": round(elapsed / 3600, 3),
        "estimated_cost_usd_at_droplet_rate": round(elapsed / 3600 * DROPLET_USD_PER_HOUR, 2),
        "command": cmd,
        "log": log_path,
    }
    with open(marker, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    print(f"[{stage}] DONE in {elapsed / 60:.1f} min. Marker: {marker}")
    return elapsed


def main() -> int:
    ap = argparse.ArgumentParser(description="EpiKD v1.1 staged full-suite runner (ROCm).")
    ap.add_argument("--stage", choices=["smoke", "full", "all"], default="smoke")
    ap.add_argument("--force", action="store_true", help="Redo a stage even if its DONE marker exists.")
    ap.add_argument("--dry-run", action="store_true", help="Print stage commands and exit.")
    ap.add_argument("--skip-preflight", action="store_true", help="Skip check_rocm.py (not recommended).")
    ap.add_argument(
        "--allow-non-rocm",
        action="store_true",
        help="Local validation only: allow CUDA/CPU torch. Never use on the droplet.",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size (default: experiment preset value 256; changing it changes the run).",
    )
    ap.add_argument(
        "--full-models",
        default=None,
        help="Recovery only: comma-separated model subset for the full stage, e.g. kda,gru.",
    )
    args = ap.parse_args()

    _allocator_guard()
    commands = _stage_commands(args)

    if args.dry_run:
        print("DRY RUN — no commands will be executed.\n")
        print("preflight:", sys.executable, CHECKER, "(--allow-non-rocm)" if args.allow_non_rocm else "")
        for name in ("smoke", "full"):
            print(f"{name:9s}:", " ".join(commands[name]))
        return 0

    total = 0.0
    if not args.skip_preflight:
        print("=" * 72)
        print("preflight: running check_rocm.py")
        check_cmd = [sys.executable, CHECKER]
        if args.allow_non_rocm:
            check_cmd.append("--allow-non-rocm")
        proc = subprocess.run(check_cmd, check=False)
        if proc.returncode != 0:
            print(
                "Preflight failed; refusing to start any training stage. "
                "Fix the reported problem first (see RUNBOOK.md troubleshooting).",
                file=sys.stderr,
            )
            return proc.returncode

    stages = ["smoke", "full"] if args.stage == "all" else [args.stage]
    for stage in stages:
        # A subset recovery run must never stamp the real "full" stage as
        # complete: it gets its own marker/log name (full_subset).
        record_name = "full_subset" if (stage == "full" and args.full_models) else stage
        total += _run_stage(record_name, commands[stage], args)

    print(f"\nAll requested stages complete. Total stage time: {total / 3600:.2f} h "
          f"(~${total / 3600 * DROPLET_USD_PER_HOUR:.2f} at ${DROPLET_USD_PER_HOUR}/GPU-hour, "
          "excluding idle droplet time).")
    print(f"Outputs: {OUTPUTS}")
    print(f"Logs   : {LOGS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
