#!/usr/bin/env python3
"""Run leakage-aware EpiKD Astra validation studies on a ROCm GPU.

The full validation suite never scores the already-inspected 2023-2024 test period.
A separately acknowledged descriptive test is available. See RUNBOOK.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import astra_data
import astra_experiment
import astra_models
import check_rocm
import epikd_base as base

HERE = Path(__file__).resolve().parent
CODE_FILES = ["astra.py", "astra_data.py", "astra_models.py", "astra_experiment.py", "epikd_base.py", "check_rocm.py"]
GRID_MODELS = set(astra_models.NEURAL_MODELS) - astra_models.BCE_MODELS
SMOKE_MODELS = list(astra_models.ALL_MODELS)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_jobs(suite, selected=None, fixed=None):
    allowed = list(selected or astra_models.ALL_MODELS)
    unknown = set(allowed) - set(astra_models.AVAILABLE_MODELS)
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")
    if suite == "smoke" and selected is None:
        allowed = SMOKE_MODELS
    if suite == "inspected-test" and selected is None:
        allowed = ["tree", "kda"]
    folds = [3] if suite == "smoke" else ([1] if suite == "inspected-test" else [1, 2, 3])
    job_map = {}

    def add(fold, model, seed, fraction=1.0, layers=2, lr=0.001, dropout=0.1):
        job = {"fold": int(fold), "model": model, "seed": int(seed),
               "fraction": float(fraction), "layers": int(layers), "lr": float(lr), "dropout": float(dropout)}
        key = json.dumps(job, sort_keys=True, separators=(",", ":"))
        job_map[key] = job

    for fold in folds:
        for model in allowed:
            seeds = [17] if suite == "smoke" else ([17, 42, 2026] if model in astra_models.NEURAL_MODELS else [0])
            for seed in seeds:
                if suite == "inspected-test" and fixed:
                    add(fold, model, seed, fixed["fraction"], fixed["layers"], fixed["lr"], fixed["dropout"])
                else:
                    add(fold, model, seed)
        if suite == "full":
            # Reference tuning grid: two rates, two depths and two dropout values.
            # The separate fraction sweep compares all/recent history.
            for model in allowed:
                if model not in GRID_MODELS:
                    continue
                for seed in (17, 42, 2026):
                    for layers in (1, 2):
                        for lr in (0.0003, 0.001):
                            for dropout in (0.05, 0.1):
                                add(fold, model, seed, 1.0, layers, lr, dropout)
            # Learning curves, with all components fitted again for each fraction.
            for model in allowed:
                seeds = (17, 42, 2026) if model in astra_models.NEURAL_MODELS else (0,)
                for seed in seeds:
                    for frac in (0.25, 0.5, 0.75, 1.0):
                        add(fold, model, seed, frac)
    return sorted(job_map.values(), key=lambda j: (j["fold"], j["fraction"], j["model"], j["layers"], j["lr"], j["dropout"], j["seed"]))


def job_id(job):
    key = json.dumps(job, sort_keys=True, separators=(",", ":"))
    return f"fold{job['fold']}_{job['model']}_{hashlib.sha256(key.encode()).hexdigest()[:12]}"


def print_plan(args, jobs):
    print(f"suite={args.suite} mode={args.mode} models={','.join(sorted(set(j['model'] for j in jobs)))}")
    print(f"jobs={len(jobs)} folds={sorted(set(j['fold'] for j in jobs))} "
          f"fractions={sorted(set(j['fraction'] for j in jobs))}")
    print("roles: inner validation selects checkpoints; later calibration freezes alarms")
    if args.suite == "inspected-test":
        print("2023-2024 is an INSPECTED test, for descriptive reporting only, not model selection")
        print("fixed configuration:", {key: jobs[0][key] for key in ("fraction", "layers", "lr", "dropout")})
    else:
        print("outer folds select experiments; 2023-2024 inspected test is NOT evaluated")
    print(f"ONI assumed release: {args.oni_publication_delay_months} month(s) after season end; "
          f"center-label lag={args.oni_publication_delay_months + 1} month(s)")
    if args.suite == "full":
        print("FULL SUITE IS LARGE: 100-epoch ceilings and three seeds. Measure a smoke run and budget before launching.")


def read_panel(args, cfg):
    if args.mode == "synthetic":
        # Enough fitting history for the 25% fraction with a 24-month lookback.
        panel = base.make_synthetic_panel(seed=17, n_regions=8, years=22)
    else:
        panel = base.load_and_validate_data(cfg["DATA_PATH"], None, cfg)
    return astra_data.apply_oni_clock(panel, args.oni_publication_delay_months)


def make_identity(args, cfg, jobs):
    return {
        "suite": args.suite, "mode": args.mode,
        "models": sorted(set(j["model"] for j in jobs)),
        "fixed_configuration": {key: jobs[0][key] for key in ("fraction", "layers", "lr", "dropout")} if args.suite == "inspected-test" else None,
        "oni_publication_delay_months": args.oni_publication_delay_months,
        "case_delay_months": args.case_delay_months, "spatial": args.spatial,
        "population_offset": args.population_offset, "aux_bce_weight": args.aux_bce_weight,
        "lookback": args.lookback, "epochs": cfg["EPOCHS"], "patience": cfg["PATIENCE"],
        "batch_size": cfg["BATCH_SIZE"], "max_train_windows": cfg["MAX_TRAIN_WINDOWS"],
        "max_eval_windows": cfg["MAX_EVAL_WINDOWS"], "persistence_floor": cfg["PERSISTENCE_FLOOR"],
        "bootstrap_iterations": args.bootstrap_iterations, "device": args.device, "threads": args.threads,
        "allow_local": args.allow_local, "python": platform.python_version(),
        "torch": torch.__version__, "hip": torch.version.hip,
        "gpu_name": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": __import__("scipy").__version__, "sklearn": __import__("sklearn").__version__,
        "lightgbm": __import__("lightgbm").__version__,
        "platform": platform.platform(),
        "runtime_environment": {key: os.environ.get(key) for key in
                                ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")},
        "code_sha256": {name: file_sha256(HERE / name) for name in CODE_FILES},
        "panel_sha256": file_sha256(HERE / "data" / "epikd_monthly_panel_21y.csv") if args.mode == "real" else "synthetic_seed_17",
        "adjacency_sha256": file_sha256(HERE / "data" / "epikd_adjacency_matrix.npz") if args.mode == "real" and args.spatial == "on" else None,
        "geodata_sha256": file_sha256(HERE / "data" / "epikd_geodata_static.csv") if args.mode == "real" else None,
        "selection_role": cfg["OUTER_ROLE"],
    }


def initialize_output(path, identity, resume):
    path = Path(path).resolve()
    manifest = path / "run_manifest.json"
    if manifest.exists():
        if not resume:
            raise FileExistsError(f"Output already exists: {path}. Use --resume or choose a new directory.")
        old = json.loads(manifest.read_text(encoding="utf-8"))
        if old != identity:
            raise ValueError("Resume refused: code, data, environment, or run settings differ from run_manifest.json")
    else:
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(f"Output directory is not empty and has no run manifest: {path}")
        path.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(identity, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    (path / "jobs").mkdir(exist_ok=True)
    return path


def _read_csv(path):
    try:
        return pd.read_csv(path, dtype={"region": str})
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def aggregate(out, jobs, bootstrap_iterations, role):
    scores, stratified, episodes, peaks, core_predictions = [], [], [], [], []
    for job in jobs:
        d = out / "jobs" / job_id(job)
        if not astra_experiment.job_is_complete(d, job):
            raise RuntimeError(f"Cannot aggregate incomplete job: {d}")
        scores.append(_read_csv(d / "scores_outer.csv"))
        s = _read_csv(d / "scores_stratified.csv")
        if len(s):
            stratified.append(s)
        e = _read_csv(d / "episode_lead_time.csv")
        peak = _read_csv(d / "peak_timing_height.csv")
        if len(e):
            episodes.append(e)
        if len(peak):
            peaks.append(peak)
        if role == "inspected_test_descriptive_not_selection" or (job["fraction"] == 1.0 and job["layers"] == 2 and job["lr"] == 0.001 and job["dropout"] == 0.1):
            core_predictions.append(_read_csv(d / "predictions_outer.csv"))
    prefix = "inspected_test" if role == "inspected_test_descriptive_not_selection" else "validation"
    score_df = pd.concat(scores, ignore_index=True) if scores else pd.DataFrame()
    score_df.to_csv(out / f"{prefix}_scores.csv", index=False)
    (pd.concat(stratified, ignore_index=True) if stratified else pd.DataFrame()).to_csv(out / f"{prefix}_stratified.csv", index=False)
    (pd.concat(episodes, ignore_index=True) if episodes else pd.DataFrame()).to_csv(out / f"{prefix}_episodes.csv", index=False)
    (pd.concat(peaks, ignore_index=True) if peaks else pd.DataFrame()).to_csv(out / f"{prefix}_peaks.csv", index=False)
    if len(score_df):
        cols = ["model", "train_fraction", "layers", "lr", "dropout", "horizon"]
        summary = score_df.groupby(cols, as_index=False).agg(
            mean_scaled_wis=("wis_scaled", "mean"), n_fold_seed_scores=("wis_scaled", "count"))
        summary["role"] = role
        summary.to_csv(out / f"{prefix}_summary.csv", index=False)
    if core_predictions:
        p = pd.concat(core_predictions, ignore_index=True)
        if prefix == "validation":
            weights, blend = astra_experiment.point_blend(p)
            weights.to_csv(out / "blend_crossfit_weights.csv", index=False)
            blend.to_csv(out / "blend_crossfit_predictions.csv", index=False)
        boot = base.paired_block_bootstrap(p, reference_model="kda", n_boot=bootstrap_iterations, block_months=6)
        if len(boot):
            boot["role"] = role
        boot.to_csv(out / f"{prefix}_bootstrap.csv", index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", choices=["smoke", "baseline", "full", "inspected-test"], default="smoke")
    ap.add_argument("--acknowledge-inspected-test", action="store_true",
                    help="Required for descriptive scoring of the already-inspected 2023-2024 period")
    ap.add_argument("--fixed-layers", type=int, choices=[1, 2], default=None)
    ap.add_argument("--fixed-lr", type=float, choices=[0.0003, 0.001], default=None)
    ap.add_argument("--fixed-dropout", type=float, choices=[0.05, 0.1], default=None)
    ap.add_argument("--fixed-fraction", type=float, choices=[0.25, 0.5, 0.75, 1.0], default=None)
    ap.add_argument("--mode", choices=["real", "synthetic"], default="real")
    ap.add_argument("--oni-publication-delay-months", type=int, required=True,
                    help="Assumed delay AFTER the end of the centered ONI season; must be stated explicitly")
    ap.add_argument("--case-delay-months", type=int, choices=[0, 1, 2], default=0)
    ap.add_argument("--spatial", choices=["off", "on", "knn5"], default="on")
    ap.add_argument("--lookback", type=int, default=24)
    ap.add_argument("--population-offset", action="store_true", help="Population offset for scale-NB heads; other heads unchanged")
    ap.add_argument("--aux-bce-weight", type=float, default=0.0, help="Positive weight required for kda_bce or gru_bce")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--bootstrap-iterations", type=int, default=200)
    ap.add_argument("--models", type=lambda s: [x.strip() for x in s.split(",") if x.strip()], default=None,
                    help="Explicit model subset; default is the entire suite")
    ap.add_argument("--output-dir", help="New output directory; required except with --plan")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--plan", action="store_true", help="Print the plan without creating files or requiring a GPU")
    ap.add_argument("--allow-local", action="store_true", help="Development only; allow non-ROCm device")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)
    if args.oni_publication_delay_months < 0 or not np.isfinite(args.aux_bce_weight) or args.aux_bce_weight < 0 or args.lookback < 12 or args.batch_size < 1 or args.bootstrap_iterations < 1 or args.threads < 1:
        ap.error("delays and BCE weight must be nonnegative; lookback >= 12; batch size, bootstrap iterations and threads >= 1")
    if args.models == []:
        ap.error("--models cannot be empty")
    fixed_values = (args.fixed_layers, args.fixed_lr, args.fixed_dropout, args.fixed_fraction)
    if args.suite != "inspected-test" and any(value is not None for value in fixed_values):
        ap.error("--fixed-* options are only for a preselected inspected-test configuration")
    fixed = {"layers": args.fixed_layers if args.fixed_layers is not None else 2,
             "lr": args.fixed_lr if args.fixed_lr is not None else 0.001,
             "dropout": args.fixed_dropout if args.fixed_dropout is not None else 0.1,
             "fraction": args.fixed_fraction if args.fixed_fraction is not None else 1.0}
    jobs = build_jobs(args.suite, args.models, fixed)
    if not jobs:
        ap.error("No jobs selected")
    if any(j["model"] in astra_models.BCE_MODELS for j in jobs) and args.aux_bce_weight <= 0:
        ap.error("kda_bce and gru_bce require --aux-bce-weight greater than zero")
    print_plan(args, jobs)
    if args.plan:
        return 0
    if not args.output_dir:
        ap.error("--output-dir is required when running")
    if args.suite == "inspected-test" and (not args.acknowledge_inspected_test or args.mode != "real"):
        ap.error("inspected-test requires --acknowledge-inspected-test and --mode real")
    if args.mode == "synthetic" and not args.allow_local:
        ap.error("Synthetic mode is for local development only")
    check_rocm.preflight(args.allow_local, args.device)
    torch.set_num_threads(args.threads)
    cfg = base.apply_preset({"PRESET": "full" if args.suite in ("baseline", "full", "inspected-test") else "pilot", "MODE": args.mode,
                             "SPATIAL": args.spatial, "CASE_DELAY_MONTHS": args.case_delay_months,
                             "LOOKBACK": args.lookback, "BATCH_SIZE": args.batch_size,
                             "POPULATION_OFFSET": args.population_offset, "AUX_BCE_WEIGHT": args.aux_bce_weight})
    cfg.update({"PERSISTENCE_FLOOR": 0.1,
                "OUTER_ROLE": "inspected_test_descriptive_not_selection" if args.suite == "inspected-test" else "outer_validation_used_for_selection",
                "SOURCE_MODE": f"retrospective_final_assumed_case_delay_{args.case_delay_months}_oni_release_delay_{args.oni_publication_delay_months}"})
    if args.mode == "synthetic":
        cfg["ADJACENCY_PATH"] = ""
    if args.suite == "smoke":
        cfg.update({"EPOCHS": 1, "PATIENCE": 1, "MAX_TRAIN_WINDOWS": 160, "MAX_EVAL_WINDOWS": 64})
    identity = make_identity(args, cfg, jobs)
    out = initialize_output(args.output_dir, identity, args.resume)
    # A failed or interrupted resume must not retain a stale run-level success marker.
    (out / "completion.json").unlink(missing_ok=True)
    print(f"output_dir={out}", flush=True)
    base.run_correctness_tests()
    panel = read_panel(args, cfg)
    ends = [int(panel["ordinal"].max())] if args.suite == "inspected-test" else astra_data.outer_ends(panel)
    print("outer_period_ends=" + ",".join(str(base.ordinal_to_month_start(x).date()) for x in ends), flush=True)
    grouped = defaultdict(list)
    for job in jobs:
        grouped[(job["fold"], job["fraction"])].append(job)
    t0 = time.time()
    for (fold_number, fraction), group in sorted(grouped.items()):
        pending = [j for j in group if not astra_experiment.job_is_complete(out / "jobs" / job_id(j), j)]
        if not pending:
            print(f"fold={fold_number} fraction={fraction}: already complete", flush=True)
            continue
        print(f"Preparing fold={fold_number} fraction={fraction}; pending_jobs={len(pending)}", flush=True)
        fold = astra_data.prepare_fold(panel, ends[fold_number - 1], fraction, cfg,
                                       outer_months=24 if args.suite == "inspected-test" else 12)
        for job in pending:
            dest = out / "jobs" / job_id(job)
            print(f"Starting job={job} output={dest}", flush=True)
            astra_experiment.run_job(job, fold, cfg, torch.device(args.device), dest)
        del fold
    aggregate(out, jobs, args.bootstrap_iterations, cfg["OUTER_ROLE"])
    complete = {"jobs": len(jobs), "elapsed_seconds": round(time.time() - t0, 2),
                "role": cfg["OUTER_ROLE"], "run_manifest": "run_manifest.json"}
    tmp = out / ".completion.tmp"
    tmp.write_text(json.dumps(complete, indent=2), encoding="utf-8")
    tmp.replace(out / "completion.json")
    print(f"SUITE COMPLETE ({cfg['OUTER_ROLE']}): {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
