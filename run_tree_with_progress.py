#!/usr/bin/env python3
"""Wonder-style tree (LightGBM) runner with live progress bar for CPU.

Replicates Wonder's full preset but restricted to tree on CPU:
  --preset full --spatial on --models tree --device cpu
Shows a bar here in the terminal for each LightGBM fit.

Output goes to outputs_epikd_tree_wonder_cpu (won't overwrite outputs_epikd).
"""
import os, sys, time, json

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "outputs_epikd_tree_wonder_cpu")

# Ensure we use the EpiKD_Experiment in this dir
sys.path.insert(0, HERE)

# Import experiment module (byte-identical to Wonder)
import importlib.util, pathlib
spec = importlib.util.spec_from_file_location("epikd_exp", os.path.join(HERE, "EpiKD_Experiment.py"))
epikd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(epikd)

from tqdm import tqdm
import numpy as np

# Patch predict_tree to show progress
_orig_predict_tree = epikd.predict_tree

QUANTILE_LEVELS = [0.025, 0.10, 0.25, 0.50, 0.75, 0.90, 0.975]

def predict_tree_with_bar(bundle, masks, prep, split_name, cfg):
    """Wraps original predict_tree but with tqdm per fit."""
    # Total fits: 3 horizons * (1 poisson + 1 dispersion + 7 quantiles) = 27 + 3 eval overhead
    total_fits = 3 * (1 + 7 + 1)  # poisson+quantiles+dispersion per horizon
    # We'll create a bar for this split
    pbar = tqdm(total=total_fits, desc=f"LightGBM tree [{split_name}]", unit="fit",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}",
                file=sys.stderr, mininterval=0.1, colour="green")
    start_t = time.time()

    # Monkey-patch inside: intercept the fit calls
    # Instead of patching LGBM, we wrap the loop manually by reproducing logic with bar updates
    # Copy-paste original logic but with pbar.update() after each fit
    try:
        import lightgbm as lgb
    except Exception:
        lgb = None
    from sklearn.ensemble import HistGradientBoostingRegressor

    train_idx_all, train_h = masks["train"]
    indices, _ = masks[split_name]
    train_idx = epikd.cap_indices(train_idx_all, cfg.get("MAX_TRAIN_WINDOWS"), 17)
    indices = epikd.cap_indices(indices, cfg.get("MAX_EVAL_WINDOWS"), 17)

    def flat(idx_arr, horizon):
        rows = []
        for idx in idx_arr:
            parts = [
                bundle["X"][idx].ravel(),
                bundle["future_cal"][idx, horizon].ravel(),
                [bundle["region_idx"][idx], bundle["province_idx"][idx], np.log1p(bundle["count_scale"][idx])],
            ]
            if bundle["static_cont"].shape[1]:
                parts.append(bundle["static_cont"][idx].ravel())
            rows.append(np.concatenate(parts))
        return np.stack(rows)

    def _make_poisson():
        if lgb is not None:
            return lgb.LGBMRegressor(objective="poisson", n_estimators=200, learning_rate=0.06, random_state=17, verbose=-1, n_jobs=-1)
        return HistGradientBoostingRegressor(loss="poisson", max_iter=200, learning_rate=0.06, random_state=17)

    def _make_quantile(alpha):
        if lgb is not None:
            return lgb.LGBMRegressor(objective="quantile", alpha=float(alpha), n_estimators=150, learning_rate=0.06, random_state=17, verbose=-1, n_jobs=-1)
        return HistGradientBoostingRegressor(loss="quantile", quantile=float(alpha), max_iter=150, learning_rate=0.06, random_state=17)

    mus = np.zeros((len(indices), 3), dtype=float)
    kappas = np.zeros((len(indices), 3), dtype=float)
    qs = np.zeros((len(indices), 3, 7), dtype=float)
    crossing_rates = {}

    for h in range(3):
        pbar.set_postfix_str(f"h{h+1}/3 Poisson")
        x_train = flat(train_idx, h)
        x_pred = flat(indices, h)
        ok = train_h[train_idx, h]
        ytr = bundle["y"][train_idx[ok], h]
        orig_tr = bundle["origin_ord"][train_idx[ok]]

        mean_model = _make_poisson()
        mean_model.fit(x_train[ok], ytr)
        mus[:, h] = np.maximum(1e-6, mean_model.predict(x_pred))
        pbar.update(1)

        # dispersion (OOF)
        pbar.set_postfix_str(f"h{h+1}/3 dispersion (6-fold OOF)")
        kappas[:, h] = epikd._fit_oof_dispersion(x_train[ok], ytr, orig_tr, _make_poisson)
        pbar.update(1)

        for qi, level in enumerate(epikd.QUANTILE_LEVELS):
            pbar.set_postfix_str(f"h{h+1}/3 quantile {level:.3f} ({qi+1}/7)")
            qm = _make_quantile(level)
            qm.fit(x_train[ok], ytr)
            qs[:, h, qi] = np.maximum(0.0, qm.predict(x_pred))
            pbar.update(1)

        crossed = np.any(np.diff(qs[:, h], axis=-1) < -1e-6, axis=-1)
        crossing_rates[f"h{h + 1}"] = float(np.mean(crossed)) if len(crossed) else 0.0
        qs[:, h] = np.sort(qs[:, h], axis=-1)

    pbar.set_postfix_str(f"done in {time.time()-start_t:.1f}s")
    pbar.close()
    engine = "lightgbm" if lgb is not None else "sklearn_hgb"
    print(f"tree_engine={engine} split={split_name} pre_rearrangement_crossing_rate={crossing_rates}", flush=True)
    return mus, kappas, qs, indices, crossing_rates

# Inject
epikd.predict_tree = predict_tree_with_bar

# Also add stage progress
orig_run_pipeline = epikd.run_pipeline

def run_pipeline_with_stages(user_cfg=None):
    stages = ["load & validate", "windows & masks", "preprocessor", "thresholds", "correctness tests", "tree fits (locked test)", "scoring & saving"]
    # We'll print stage progress via tqdm
    from tqdm import tqdm as tq
    stage_bar = tq(total=len(stages), desc="Pipeline", unit="stage", colour="cyan", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} {postfix}", file=sys.stderr)
    cfg = epikd.apply_preset(user_cfg)
    os.makedirs(cfg["OUTPUT_DIR"], exist_ok=True)
    device = epikd.get_device(cfg)
    env_info = epikd.log_environment(cfg, device)
    stage_bar.set_postfix_str(stages[0]); stage_bar.update(0)
    # We'll run original but with prints
    # Instead of fully reimplementing, patch key functions to update bar
    import pandas as pd
    orig_make_windows = epikd.make_windows
    orig_fit_prep = epikd.fit_preprocessor
    orig_fit_thresh = epikd.fit_event_thresholds
    orig_run_tests = epikd.run_correctness_tests
    orig_run_exps = epikd.run_experiments

    def wrapped_make_windows(*a, **kw):
        stage_bar.set_postfix_str(stages[1]); r=orig_make_windows(*a,**kw); stage_bar.update(1); return r
    def wrapped_fit_prep(*a, **kw):
        stage_bar.set_postfix_str(stages[2]); r=orig_fit_prep(*a,**kw); stage_bar.update(1); return r
    def wrapped_thresh(*a, **kw):
        stage_bar.set_postfix_str(stages[3]); r=orig_fit_thresh(*a,**kw); stage_bar.update(1); return r
    def wrapped_tests(*a, **kw):
        stage_bar.set_postfix_str(stages[4]); r=orig_run_tests(*a,**kw); stage_bar.update(1); return r
    def wrapped_exps(*a, **kw):
        stage_bar.set_postfix_str(stages[5]); r=orig_run_exps(*a,**kw); stage_bar.update(1); return r

    epikd.make_windows = wrapped_make_windows
    epikd.fit_preprocessor = wrapped_fit_prep
    epikd.fit_event_thresholds = wrapped_thresh
    epikd.run_correctness_tests = wrapped_tests
    epikd.run_experiments = wrapped_exps

    # Now call original logic manually step-by-step so we control stage_bar
    start = time.time()
    stage_bar.set_postfix_str(stages[0])
    if cfg["MODE"] == "synthetic":
        panel = epikd.make_synthetic_panel(seed=int(cfg["SEEDS"][0]))
    else:
        panel = epikd.load_and_validate_data(cfg["DATA_PATH"], None, cfg)
    stage_bar.update(1)

    split_spec = epikd.make_time_splits(panel, release_policy=cfg)
    adjacency = epikd.load_or_build_adjacency(panel, cfg)
    bundle = epikd.make_windows(panel, split_spec, None, cfg, adjacency=adjacency)
    masks = epikd.split_horizon_masks(bundle, split_spec)
    prep = epikd.fit_preprocessor(panel, cfg, bundle, masks, split_spec)
    bundle = epikd.transform_bundle(bundle, prep)
    thresholds = epikd.fit_event_thresholds(panel, cfg, split_spec)

    if cfg.get("RUN_TESTS", True):
        epikd.run_correctness_tests()

    tuning_table = pd.DataFrame()
    rolling_table = pd.DataFrame()
    sample_eff_table = pd.DataFrame()

    result = epikd.run_experiments(cfg, bundle, panel, split_spec, prep, thresholds, device)
    stage_bar.set_postfix_str(stages[6])
    # Save (copy from original)
    manifest = {
        "environment": env_info,
        "data_audit": panel.attrs.get("audit", {}),
        "split_spec": {
            "fit_start": str(epikd.ordinal_to_month_start(split_spec.fit_start).date()),
            "fit_end": str(epikd.ordinal_to_month_start(split_spec.fit_end).date()),
            "val_start": str(epikd.ordinal_to_month_start(split_spec.val_start).date()),
            "val_end": str(epikd.ordinal_to_month_start(split_spec.val_end).date()),
            "alarm_start": str(epikd.ordinal_to_month_start(split_spec.alarm_start).date()),
            "alarm_end": str(epikd.ordinal_to_month_start(split_spec.alarm_end).date()),
            "test_start": str(epikd.ordinal_to_month_start(split_spec.test_start).date()),
            "test_end": str(epikd.ordinal_to_month_start(split_spec.test_end).date()),
            "case_delay_months": int(split_spec.case_delay_months),
        },
        "window_counts": {k: int(len(v[0])) for k, v in masks.items()},
        "excluded_windows": int(bundle.get("excluded_windows", 0)),
        "excluded_districts": int(bundle.get("excluded_districts", 0)),
        "feature_names": list(bundle["feature_names"]),
        "static_feature_names": list(bundle.get("static_feature_names", [])),
        "threshold_coverage": thresholds.get("__coverage__", {}),
    }
    with open(os.path.join(cfg["OUTPUT_DIR"], "config.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, default=str)
    with open(os.path.join(cfg["OUTPUT_DIR"], "split_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    truth_snap = panel[panel["ordinal"] >= split_spec.val_start][["date", "region", "province", "cases"]].copy()
    truth_snap.to_csv(os.path.join(cfg["OUTPUT_DIR"], "truth_snapshot.csv"), index=False)
    result["predictions"].to_csv(os.path.join(cfg["OUTPUT_DIR"], "predictions_test.csv"), index=False)
    result["scores"].to_csv(os.path.join(cfg["OUTPUT_DIR"], "scores_test.csv"), index=False)
    result["stratified_scores"].to_csv(os.path.join(cfg["OUTPUT_DIR"], "scores_stratified.csv"), index=False)
    result["episodes"].to_csv(os.path.join(cfg["OUTPUT_DIR"], "episode_lead_time.csv"), index=False)
    result["peaks"].to_csv(os.path.join(cfg["OUTPUT_DIR"], "peak_timing_height.csv"), index=False)
    result["bootstrap"].to_csv(os.path.join(cfg["OUTPUT_DIR"], "bootstrap_comparisons.csv"), index=False)
    result["cutoffs"].to_csv(os.path.join(cfg["OUTPUT_DIR"], "alarm_cutoffs.csv"), index=False)
    result["infos"].to_csv(os.path.join(cfg["OUTPUT_DIR"], "model_info.csv"), index=False)
    result["curves"].to_csv(os.path.join(cfg["OUTPUT_DIR"], "learning_curves.csv"), index=False)
    tuning_table.to_csv(os.path.join(cfg["OUTPUT_DIR"], "tuning.csv"), index=False)
    rolling_table.to_csv(os.path.join(cfg["OUTPUT_DIR"], "rolling_validation.csv"), index=False)
    sample_eff_table.to_csv(os.path.join(cfg["OUTPUT_DIR"], "sample_efficiency.csv"), index=False)
    import pickle
    pd.DataFrame([{"region": k[0], "month": k[1], "threshold": v} for k, v in thresholds.items() if isinstance(k, tuple)]).to_csv(os.path.join(cfg["OUTPUT_DIR"], "event_thresholds.csv"), index=False)
    with open(os.path.join(cfg["OUTPUT_DIR"], "preprocessor.pkl"), "wb") as fh:
        pickle.dump(prep.__dict__, fh)
    epikd._save_diagnostic_plots(result, cfg["OUTPUT_DIR"])
    print("scores_by_model_horizon:", flush=True)
    if len(result["scores"]):
        cols = [c for c in ["model","seed","horizon","n","wis_scaled","wis_raw","mae_median","rmse_mean","sensitivity_at_cutoff","false_per_district_year"] if c in result["scores"].columns]
        print(result["scores"][cols].to_string(index=False), flush=True)
    print(f"outputs_dir={cfg['OUTPUT_DIR']} elapsed_sec={time.time() - start:.1f}", flush=True)
    stage_bar.update(1)
    stage_bar.close()
    return {"cfg": cfg, "panel": panel, "bundle": bundle, "prep": prep, "thresholds": thresholds, "result": result, "manifest": manifest}

if __name__ == "__main__":
    print(f"Starting Wonder-style tree (CPU) -> {OUT_DIR}", flush=True)
    print("Preset: full, Spatial: on, Models: [tree], Device: cpu, Tests: on", flush=True)
    t0 = time.time()
    res = run_pipeline_with_stages({
        "PRESET": "full",
        "MODE": "real",
        "SPATIAL": "on",
        "MODELS": ["tree"],
        "DEVICE": "cpu",
        "OUTPUT_DIR": OUT_DIR,
        "RUN_TESTS": True,
        "RUN_TUNING": False,
        "RUN_ROLLING_VAL": False,
        "RUN_SAMPLE_EFFICIENCY": False,
    })
    print(f"\nDone in {time.time()-t0:.1f}s. Outputs at {OUT_DIR}", flush=True)
