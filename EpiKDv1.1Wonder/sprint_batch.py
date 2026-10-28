#!/usr/bin/env python3
"""EpiKD Sprint (expanded batch) — BACKBONE ONLY. Does not train anything yet.

Purpose
-------
Prepare everything for the 5-hour expanded validation batch designed in
SPRINT_DESIGN.md (phases B'-G') *without* second-guessing hyperparameters.
The executor is deliberately not wired up: it must be built only after the
Wonder full suite finishes, because the fixed model configs are read from
Wonder's final `outputs/10_full_suite/tuning.csv` (best config per family
by validation macro scaled WIS). Until then this module can:

  * load/validate Wonder-style tuning results (or explicit fallback configs),
  * build the full deduplicated job list for phases B'-G',
  * print a fit/time/cost plan (the planning numbers below are measured
    MI300X unit costs from 2026-10-28, not guarantees),
  * write the job plan as JSON for the future executor.

Usage
-----
    # Plan with fallback defaults (before Wonder finishes; planning only):
    python3 sprint_batch.py --plan

    # Plan with the live tuning snapshot observed on the droplet
    # (gru/transformer/scalar_decay/kda bests from the running suite log):
    python3 sprint_batch.py --plan --use-live-tuning-snapshot

    # The real plan, once Wonder is done:
    python3 sprint_batch.py --plan \
        --tuning-csv outputs/10_full_suite/tuning.csv \
        --winners kda,gru

    # Write the job list for the executor:
    python3 sprint_batch.py --write-plan sprint_plan.json \
        --tuning-csv outputs/10_full_suite/tuning.csv --winners kda,gru

Executor status
---------------
`--execute` intentionally refuses to run. Wiring it up is the post-Wonder
task described in sprint/README.md: reuse Astra's prepare_fold/run_job
machinery (EpiKDv1.1Astra) with this module's job list and fixed configs.
Do not improvise a training loop inside this file.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass, field

# ---------------------------------------------------------------------------
# Design constants (SPRINT_DESIGN.md, budget update 2026-10-28)
# ---------------------------------------------------------------------------

NEURAL_MAIN = [
    "gru",
    "transformer",
    "scalar_decay",
    "kda",
    "kda_noconv",
    "kda_quantile",
    "kda_persistence",
    "gru_persistence",
]
CLAIM_TRIO = ["kda", "scalar_decay", "gru"]
OUTER_FOLDS = [1, 2, 3]          # Astra outer years 2019, 2020, 2021
EXTRA_OUTER_FOLDS = [4, 5]       # outer ends 2018, 2017 (trio only)
RECENT_FOLD = 3
SEED_MAIN = 17
SEEDS_CONFIRM = [42, 2026]
FRACTIONS = [0.25, 0.5, 0.75]    # fraction 1.0 comes from the main phase
NON_NEURAL = ["last_obs_naive", "seasonal_naive", "tree"]  # tree counted apart

# Challenger/BCE heads inherit the tuned config of their base backbone.
CONFIG_INHERITS = {
    "kda_quantile": "kda",
    "kda_persistence": "kda",
    "gru_persistence": "gru",
    "kda_bce": "kda",
    "gru_bce": "gru",
}

DEFAULT_CONFIG = {"layers": 2, "lr": 0.001, "dropout": 0.10}

# Fallback configs used only for --plan before Wonder's tuning.csv exists.
FALLBACK_CONFIGS = {
    "gru": dict(DEFAULT_CONFIG),
    "transformer": dict(DEFAULT_CONFIG),
    "scalar_decay": dict(DEFAULT_CONFIG),
    "kda": dict(DEFAULT_CONFIG),
    "kda_noconv": dict(DEFAULT_CONFIG),
}

# Observed in the live Wonder run log on the MI300X (2026-10-28). Used ONLY
# by --use-live-tuning-snapshot for planning; the authoritative source is
# Wonder's finished tuning.csv.
LIVE_TUNING_SNAPSHOT = {
    "gru": {"layers": 1, "lr": 0.001, "dropout": 0.05},
    "transformer": {"layers": 2, "lr": 0.001, "dropout": 0.10},
    "scalar_decay": {"layers": 1, "lr": 0.001, "dropout": 0.10},
    "kda": {"layers": 1, "lr": 0.001, "dropout": 0.05},
    # kda_noconv tuning was still running when the snapshot was taken.
    "kda_noconv": dict(DEFAULT_CONFIG),
}

# Measured MI300X unit costs (seconds), 2026-10-28. Estimates, not promises.
UNIT_SECONDS = {
    # Droplet (ROCm) unit costs — neural work only (hybrid execution, see
    # SPRINT_DESIGN.md "Execution placement"): the droplet stage is purely
    # neural so paid GPU time is never spent on CPU-only models.
    "neural_fit_outer": 60.0,    # outer-fold window set
    "neural_fit_full": 90.0,     # full window set
    "neural_fit_fraction": 35.0,  # reduced-fraction window set (average)
    "window_build": 90.0,
    "overhead_flat": 900.0,      # preflight, correctness, analytics, bootstrap
}
# Local (operator laptop CPU) unit costs — tree/naive work runs here, free,
# concurrently with the droplet. Local anchor: the full local tree pipeline
# (48 LightGBM fits + overhead) took 637 s on a Ryzen 5 5600H (12 threads).
LOCAL_UNIT_SECONDS = {
    "tree_fit": 240.0,
}
DROPLET_USD_PER_HOUR = 2.59


# ---------------------------------------------------------------------------
# Config loading (the anti-second-guessing part)
# ---------------------------------------------------------------------------

def load_tuned_configs(tuning_csv: str) -> dict[str, dict]:
    """Best config per family from a Wonder-style tuning.csv.

    Expected columns (as written by epikd_experiment.run_tuning_grid):
    family, layers, lr, dropout, best_val_scaled_wis. The winner per family
    is the row with the lowest best_val_scaled_wis. Challenger heads inherit
    their base family's config (see resolve_config).
    """
    best: dict[str, dict] = {}
    with open(tuning_csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"tuning.csv has no rows: {tuning_csv}")
    for row in rows:
        fam = row["family"]
        score = float(row["best_val_scaled_wis"])
        cfg = {
            "layers": int(row["layers"]),
            "lr": float(row["lr"]),
            "dropout": float(row["dropout"]),
        }
        if fam not in best or score < best[fam][0]:
            best[fam] = (score, cfg)
    return {fam: cfg for fam, (_, cfg) in best.items()}


def resolve_config(model: str, tuned: dict[str, dict]) -> tuple[dict, str]:
    """Return (config, source) for a model, following head inheritance."""
    if model in tuned:
        return tuned[model], f"tuned:{model}"
    base = CONFIG_INHERITS.get(model)
    if base and base in tuned:
        return tuned[base], f"inherited:{base}"
    if model in FALLBACK_CONFIGS:
        return FALLBACK_CONFIGS[model], "fallback-default"
    raise KeyError(f"No config available for model {model!r}")


# ---------------------------------------------------------------------------
# Job list
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Job:
    phase: str
    model: str
    seed: int
    fold: int
    fraction: float = 1.0
    layers: int = 2
    lr: float = 0.001
    dropout: float = 0.10
    config_source: str = "fallback-default"
    scenario: str = "main"  # main | delay1 | delay2 | lookback12 | lookback36 | spatial_off | spatial_knn5 | pop_offset | bce
    case_delay_months: int = 0
    lookback: int = 24
    spatial: str = "on"
    population_offset: bool = False
    aux_bce_weight: float = 0.0

    def key(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def build_jobs(tuned: dict[str, dict], winners: list[str] | None) -> list[Job]:
    """Build the deduplicated expanded-batch job list (phases B'-G').

    `winners` (top-2 backbones from Phase B') is required for Phase G';
    without it, G' is omitted and the caller must say so. Configs for every
    job are resolved at build time so the written plan is self-contained.
    """
    jobs: dict[str, Job] = {}

    def add(phase, model, seed, fold, fraction=1.0, **kw):
        cfg, source = resolve_config(model, tuned)
        job = Job(
            phase=phase, model=model, seed=int(seed), fold=int(fold),
            fraction=float(fraction), layers=cfg["layers"], lr=cfg["lr"],
            dropout=cfg["dropout"], config_source=source, **kw,
        )
        jobs[job.key()] = job

    # B' main outer comparison: 8 neural x 3 folds, seed 17.
    for fold in OUTER_FOLDS:
        for model in NEURAL_MAIN:
            add("B_main_outer", model, SEED_MAIN, fold)

    # C' seed robustness: all neural x {42,2026} on recent fold;
    #    claim trio x {42,2026} on folds 1-2.
    for model in NEURAL_MAIN:
        for seed in SEEDS_CONFIRM:
            add("C_seed_robustness", model, seed, RECENT_FOLD)
    for model in CLAIM_TRIO:
        for seed in SEEDS_CONFIRM:
            for fold in OUTER_FOLDS:
                if fold != RECENT_FOLD:
                    add("C_seed_robustness", model, seed, fold)

    # D' sample-efficiency curves: trio x fractions on recent fold;
    #    {kda, gru} x fractions on fold 2. (Fraction 1.0 already in B'.)
    for model in CLAIM_TRIO:
        for frac in FRACTIONS:
            add("D_sample_efficiency", model, SEED_MAIN, RECENT_FOLD, fraction=frac)
    for model in ["kda", "gru"]:
        for frac in FRACTIONS:
            add("D_sample_efficiency", model, SEED_MAIN, 2, fraction=frac)

    # E' extra outer folds (earlier years) for the trio.
    for model in CLAIM_TRIO:
        for fold in EXTRA_OUTER_FOLDS:
            add("E_extra_folds", model, SEED_MAIN, fold)

    # F' sensitivities on the recent fold, trio only; plus BCE heads.
    scenario_kw = {
        "delay1": {"scenario": "delay1", "case_delay_months": 1},
        "delay2": {"scenario": "delay2", "case_delay_months": 2},
        "lookback12": {"scenario": "lookback12", "lookback": 12},
        "lookback36": {"scenario": "lookback36", "lookback": 36},
        "spatial_off": {"scenario": "spatial_off", "spatial": "off"},
        "spatial_knn5": {"scenario": "spatial_knn5", "spatial": "knn5"},
        "pop_offset": {"scenario": "pop_offset", "population_offset": True},
    }
    for kw in scenario_kw.values():
        for model in CLAIM_TRIO:
            add("F_sensitivities", model, SEED_MAIN, RECENT_FOLD, **kw)
    for model in ["kda_bce", "gru_bce"]:
        for weight in (0.1, 0.3):
            add("F_sensitivities", model, SEED_MAIN, RECENT_FOLD,
                scenario="bce", aux_bce_weight=weight)

    # G' winner deep-dive: needs Phase B' winners; omitted until supplied.
    if winners:
        for model in winners[:2]:
            for kw in ({"scenario": "delay1", "case_delay_months": 1},
                       {"scenario": "lookback36", "lookback": 36}):
                for seed in SEEDS_CONFIRM:
                    add("G_winner_deep_dive", model, seed, RECENT_FOLD, **kw)

    order = {"B_main_outer": 0, "C_seed_robustness": 1, "D_sample_efficiency": 2,
             "E_extra_folds": 3, "F_sensitivities": 4, "G_winner_deep_dive": 5}
    return sorted(jobs.values(), key=lambda j: (order[j.phase], j.fold, j.model, j.seed))


# ---------------------------------------------------------------------------
# Planning / estimates
# ---------------------------------------------------------------------------

def estimate(jobs: list[Job], tree_fits: int, window_builds: int) -> dict:
    neural_seconds = 0.0
    for job in jobs:
        if job.fraction < 1.0:
            neural_seconds += UNIT_SECONDS["neural_fit_fraction"]
        elif job.fold in OUTER_FOLDS + EXTRA_OUTER_FOLDS:
            neural_seconds += UNIT_SECONDS["neural_fit_outer"]
        else:
            neural_seconds += UNIT_SECONDS["neural_fit_full"]
    droplet_seconds = (
        neural_seconds
        + window_builds * UNIT_SECONDS["window_build"]
        + UNIT_SECONDS["overhead_flat"]
    )
    local_seconds = tree_fits * LOCAL_UNIT_SECONDS["tree_fit"]
    # The two hosts run concurrently; wall-clock is the max, droplet billing
    # only accrues on droplet_seconds.
    wall_seconds = max(droplet_seconds, local_seconds)
    return {
        "neural_jobs": len(jobs),
        "tree_fits": tree_fits,
        "tree_execution_host": "local (operator laptop CPU, concurrent)",
        "window_builds": window_builds,
        "estimated_droplet_hours": round(droplet_seconds / 3600, 2),
        "estimated_cost_usd": round(droplet_seconds / 3600 * DROPLET_USD_PER_HOUR, 2),
        "estimated_local_hours": round(local_seconds / 3600, 2),
        "estimated_wall_hours": round(wall_seconds / 3600, 2),
        "note": ("Hybrid execution: neural on droplet, tree/naive locally and "
                 "concurrently (merge only after the paired-key check in "
                 "SPRINT_README.md). Unit costs measured 2026-10-28; "
                 "estimates, not guarantees."),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true", help="Print the job/time/cost plan (no training).")
    ap.add_argument("--write-plan", metavar="PATH", help="Write the deduplicated job list as JSON.")
    ap.add_argument("--tuning-csv", help="Wonder's finished tuning.csv (authoritative configs).")
    ap.add_argument("--use-live-tuning-snapshot", action="store_true",
                    help="Planning only: use the bests observed in the live Wonder log.")
    ap.add_argument("--winners", help="Top-2 backbones from Phase B', comma-separated (enables Phase G').")
    ap.add_argument("--execute", action="store_true", help="Not implemented yet; refuses with instructions.")
    args = ap.parse_args(argv)

    if args.execute:
        print(
            "EXECUTOR NOT WIRED (by design).\n"
            "Build it only after the Wonder suite finishes, per SPRINT_README.md:\n"
            "read configs from Wonder's tuning.csv, then run these jobs through\n"
            "Astra's prepare_fold/run_job machinery with per-job resume.",
            file=sys.stderr,
        )
        return 3

    if not args.plan and not args.write_plan:
        ap.error("Nothing to do: pass --plan and/or --write-plan.")

    if args.tuning_csv:
        tuned = load_tuned_configs(args.tuning_csv)
        origin = f"tuning.csv: {args.tuning_csv}"
    elif args.use_live_tuning_snapshot:
        tuned = {k: dict(v) for k, v in LIVE_TUNING_SNAPSHOT.items()}
        origin = "live tuning snapshot from the running Wonder log (planning only)"
    else:
        tuned = {k: dict(v) for k, v in FALLBACK_CONFIGS.items()}
        origin = "fallback defaults (planning only; Wonder tuning.csv not supplied)"
    print(f"Config origin: {origin}")

    winners = [w.strip() for w in args.winners.split(",")] if args.winners else None
    jobs = build_jobs(tuned, winners)
    if not winners:
        print("NOTE: --winners not supplied; Phase G' (winner deep-dive, 8 jobs) omitted.")

    # Tree fits: 3 outer folds + 2 extra folds + ~8 sensitivity/baseline calls.
    est = estimate(jobs, tree_fits=13, window_builds=16)
    report_models = {m: resolve_config(m, tuned)[0] for m in NEURAL_MAIN}
    if args.plan:
        # config_report is (configs-by-model, unused) — kept simple for the printer.
        print("\nFixed configs in force:")
        for model in NEURAL_MAIN + ["kda_bce", "gru_bce"]:
            cfg, source = resolve_config(model, tuned)
            print(f"  {model:18s} layers={cfg['layers']} lr={cfg['lr']} "
                  f"dropout={cfg['dropout']}  ({source})")
        print("\nJobs by phase:")
        phases: dict[str, int] = {}
        for job in jobs:
            phases[job.phase] = phases.get(job.phase, 0) + 1
        for phase, n in phases.items():
            print(f"  {phase:22s} {n}")
        print(f"\nTotal neural jobs: {est['neural_jobs']} (+ {est['tree_fits']} tree fits, "
              f"{est['window_builds']} window builds; naive models are free)")
        print(f"Estimated droplet time: {est['estimated_droplet_hours']} h "
              f"(~${est['estimated_cost_usd']} at ${DROPLET_USD_PER_HOUR}/GPU-hour); "
              f"local tree time: {est['estimated_local_hours']} h (concurrent, free); "
              f"wall-clock ~{est['estimated_wall_hours']} h")
        print(est["note"])

    if args.write_plan:
        payload = {
            "config_origin": origin,
            "configs": {m: resolve_config(m, tuned)[0] for m in NEURAL_MAIN + ["kda_bce", "gru_bce"]},
            "winners": winners,
            "estimate": est,
            "jobs": [asdict(j) for j in jobs],
        }
        with open(args.write_plan, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"Wrote {len(jobs)} jobs to {args.write_plan}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
