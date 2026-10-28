"""Fit one configuration and score its out-of-sample validation period."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import astra_data
import astra_models as models
import epikd_base as base


def fit_alarm_cutoffs_fast(calibration_predictions, budget=1.0):
    """Exact cutoff search with sorted cumulative counts, equivalent to the reference."""
    cutoffs = {}
    frame = calibration_predictions.dropna(subset=["event_prob", "event_threshold", "y"])
    for h, grp in frame.groupby("horizon"):
        probability = grp["event_prob"].to_numpy(dtype=float)
        if not np.isfinite(probability).all() or (probability < 0).any() or (probability > 1).any():
            raise ValueError("Alarm probabilities must be finite and within [0, 1]")
        event = (grp["y"].to_numpy() >= grp["event_threshold"].to_numpy()).astype(int)
        order = np.argsort(-probability, kind="stable")
        probability, event = probability[order], event[order]
        ends = np.flatnonzero(np.r_[probability[:-1] != probability[1:], True])
        tp = np.cumsum(event)[ends]
        false = ends + 1 - tp
        eligible = false / (len(grp) / 12.0) <= float(budget) + 1e-12
        eligible_tp = np.where(eligible, tp, -1)
        best_tp = int(eligible_tp.max(initial=-1))
        # The reference prefers the highest cutoff on tied sensitivity. If
        # sensitivity is zero, the highest cutoff is the no-alert option.
        if event.sum() == 0 or best_tp <= 0:
            cutoffs[int(h)] = float("inf")
        else:
            best = int(np.flatnonzero(eligible_tp == best_tp)[0])
            cutoffs[int(h)] = float(probability[ends[best]])
    print(f"alarm_cutoffs={cutoffs}", flush=True)
    return cutoffs


def _prediction(model_name, seed, split, bundle, masks, prep, thresholds, cfg, device, neural_model):
    idx = base.cap_indices(masks[split][0], cfg.get("MAX_EVAL_WINDOWS"), seed)
    classifier_prob, crossing_rates = None, None
    if model_name in ("last_obs_naive", "seasonal_naive"):
        mode = "last_obs" if model_name == "last_obs_naive" else "seasonal"
        mu, kappa, q = base.predict_naive(bundle, masks, prep, split, idx, mode=mode)
    elif model_name == "tree":
        mu, kappa, q, idx, crossing_rates = base.predict_tree(bundle, masks, prep, split, cfg)
    else:
        mu, kappa, q, classifier_prob = models.predict(neural_model, bundle, idx, device)
    frame = base.build_prediction_frame(
        bundle, idx, masks[split][1], mu, kappa, q, thresholds, model_name, seed, cfg,
        classifier_prob=classifier_prob,
    )
    if model_name == "kda_quantile":
        # Seven quantiles alone do not identify the event probability or mean.
        frame["event_prob"] = np.nan
        frame["alert"] = False
    if crossing_rates is not None:
        frame.attrs["tree_crossing_rates"] = crossing_rates
    return frame


def training_burden_cutoffs(prep):
    """Compute burden groups using one training-derived count scale per district."""
    scales = [float(prep.count_scale_map.get(region, 1.0)) for region in prep.region_to_idx]
    if not scales:
        raise ValueError("No training districts for burden strata")
    return tuple(float(x) for x in np.quantile(scales, [1.0 / 3.0, 2.0 / 3.0]))


def stratified_forecasts(predictions, prep):
    low, high = training_burden_cutoffs(prep)
    df = predictions.dropna(subset=["y"]).copy()
    if df.empty:
        return pd.DataFrame()
    qcols = [f"q{level}" for level in base.QUANTILE_LEVELS]
    df["wis"] = base.wis_per_row(df["y"].values, df[qcols].values.astype(float))
    df["wis_scaled"] = df["wis"] / np.maximum(1.0, df["count_scale"])
    df["stratum"] = np.where(df["count_scale"] <= low, "low_burden",
                             np.where(df["count_scale"] <= high, "medium_burden", "high_burden"))
    rows = []
    for (model, h, stratum), grp in df.groupby(["model", "horizon", "stratum"]):
        rows.append({"model": model, "horizon": int(h), "stratum_type": "training_count_scale",
                     "stratum": stratum, "n": len(grp), "n_districts": int(grp.region.nunique()),
                     "wis_scaled": float(grp.groupby("region")["wis_scaled"].mean().mean()),
                     "wis_raw": float(grp.groupby("region")["wis"].mean().mean()),
                     "mae_median": float(np.mean(np.abs(grp["y"] - grp["q0.5"]))),
                     "rmse_mean": float(np.sqrt(np.mean((grp["y"] - grp["mu"]) ** 2))),
                     "training_cutoff_low": low, "training_cutoff_high": high})
    return pd.DataFrame(rows)


def run_job(job, fold, cfg, device, directory):
    panel, spec, bundle, masks, prep, thresholds = fold
    model_name, seed = job["model"], int(job["seed"])
    local_cfg = dict(cfg, LAYERS=int(job["layers"]), LR=float(job["lr"]), DROPOUT=float(job["dropout"]))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # Never leave a stale success marker while an incomplete job is being retried.
    (directory / "done.json").unlink(missing_ok=True)
    model = None
    if model_name in models.NEURAL_MODELS:
        model, info, curves = models.fit(model_name, bundle, masks, prep, local_cfg, seed, device, thresholds=thresholds)
        torch.save({"state_dict": model.state_dict(), "info": info}, directory / "model.pt")
        curves.to_csv(directory / "learning_curve.csv", index=False)
    else:
        info = {"model": model_name, "seed": seed, "head_type": "baseline"}
        pd.DataFrame().to_csv(directory / "learning_curve.csv", index=False)
    alarm = _prediction(model_name, seed, "alarm", bundle, masks, prep, thresholds, local_cfg, device, model)
    outer = _prediction(model_name, seed, "test", bundle, masks, prep, thresholds, local_cfg, device, model)
    if model_name == "kda_quantile":
        cuts = {}
    else:
        cuts = fit_alarm_cutoffs_fast(alarm, budget=float(cfg["ALARM_BUDGET_PER_DISTRICT_YEAR"]))
        outer["alert"] = [bool(np.isfinite(p) and p >= cuts.get(int(h), np.inf))
                          for p, h in zip(outer["event_prob"], outer["horizon"])]
    classifier_cuts = {}
    if model_name in models.BCE_MODELS:
        classifier_alarm = alarm.copy()
        classifier_alarm["event_prob"] = classifier_alarm["classifier_prob"]
        classifier_cuts = fit_alarm_cutoffs_fast(classifier_alarm, budget=float(cfg["ALARM_BUDGET_PER_DISTRICT_YEAR"]))
        outer["classifier_alert"] = [bool(np.isfinite(p) and p >= classifier_cuts.get(int(h), np.inf))
                                      for p, h in zip(outer["classifier_prob"], outer["horizon"])]
    for frame in (alarm, outer):
        frame["fold"] = int(job["fold"])
        frame["train_fraction"] = float(job["fraction"])
        frame["layers"] = int(job["layers"])
        frame["lr"] = float(job["lr"])
        frame["dropout"] = float(job["dropout"])
        frame["role"] = cfg["OUTER_ROLE"]
    scores = base.evaluate_forecasts(outer)
    scores["fold"] = int(job["fold"])
    scores["train_fraction"] = float(job["fraction"])
    scores["layers"] = int(job["layers"])
    scores["lr"] = float(job["lr"])
    scores["dropout"] = float(job["dropout"])
    scores["role"] = cfg["OUTER_ROLE"]
    if model_name in models.BCE_MODELS:
        from sklearn.metrics import average_precision_score
        for h in sorted(outer["horizon"].unique()):
            g = outer[outer["horizon"] == h].dropna(subset=["y", "event_threshold", "classifier_prob"])
            if g.empty:
                continue
            event = (g["y"] >= g["event_threshold"]).astype(int)
            alert = g["classifier_alert"].astype(bool)
            i = scores["horizon"] == h
            scores.loc[i, "classifier_brier"] = float(np.mean((g["classifier_prob"] - event) ** 2))
            scores.loc[i, "classifier_average_precision"] = float(average_precision_score(event, g["classifier_prob"])) if event.nunique() > 1 else np.nan
            scores.loc[i, "classifier_sensitivity"] = float((alert & (event == 1)).sum() / event.sum()) if event.sum() else np.nan
            scores.loc[i, "classifier_false_per_district_year"] = float((alert & (event == 0)).sum() / (len(g) / 12.0))
    stratified = stratified_forecasts(outer, prep)
    if len(stratified):
        stratified["seed"] = seed
        stratified["fold"] = int(job["fold"])
        stratified["train_fraction"] = float(job["fraction"])
        stratified["layers"] = int(job["layers"])
        stratified["lr"] = float(job["lr"])
        stratified["dropout"] = float(job["dropout"])
        stratified["role"] = cfg["OUTER_ROLE"]
    if model_name == "kda_quantile":
        episodes, peaks = pd.DataFrame(), pd.DataFrame()
    else:
        episodes, peaks = base.evaluate_episodes_and_peaks(outer, panel, spec, thresholds)
    for table in (episodes, peaks):
        if len(table):
            table["fold"] = int(job["fold"])
            table["train_fraction"] = float(job["fraction"])
            table["layers"] = int(job["layers"])
            table["lr"] = float(job["lr"])
            table["dropout"] = float(job["dropout"])
            table["role"] = cfg["OUTER_ROLE"]
    episodes.to_csv(directory / "episode_lead_time.csv", index=False)
    peaks.to_csv(directory / "peak_timing_height.csv", index=False)
    outer.to_csv(directory / "predictions_outer.csv", index=False)
    alarm.to_csv(directory / "predictions_calibration.csv", index=False)
    scores.to_csv(directory / "scores_outer.csv", index=False)
    stratified.to_csv(directory / "scores_stratified.csv", index=False)
    with open(directory / "preprocessor.pkl", "wb") as fh:
        pickle.dump(prep.__dict__, fh)
    metadata = {
        "job": job, "info": info, "split": astra_data.split_manifest(spec, masks, cfg["OUTER_ROLE"]),
        "alarm_cutoffs": {str(k): (float(v) if np.isfinite(v) else None) for k, v in cuts.items()},
        "classifier_alarm_cutoffs": {str(k): (float(v) if np.isfinite(v) else None) for k, v in classifier_cuts.items()},
        "event_threshold_coverage": thresholds.get("__coverage__", {}),
        "input_policy": panel.attrs.get("oni_policy", {}),
        "training_burden_cutoffs": training_burden_cutoffs(prep),
        "tree_crossing_rates": {"alarm": alarm.attrs.get("tree_crossing_rates"),
                                "outer": outer.attrs.get("tree_crossing_rates")} if model_name == "tree" else None,
        "quantile_probability_policy": "unavailable" if model_name == "kda_quantile" else "model_or_baseline",
    }
    with open(directory / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, allow_nan=False)
    # Written last. Hashes detect a missing, partial or altered artifact on resume.
    required = required_artifacts(job)
    hashes = {name: artifact_hash(directory / name) for name in required}
    tmp = directory / ".done.tmp"
    tmp.write_text(json.dumps({"job": job, "sha256": hashes}, indent=2), encoding="utf-8")
    os.replace(tmp, directory / "done.json")
    return scores


def required_artifacts(job):
    required = ["predictions_outer.csv", "predictions_calibration.csv", "scores_outer.csv",
                "scores_stratified.csv", "episode_lead_time.csv", "peak_timing_height.csv",
                "learning_curve.csv", "preprocessor.pkl", "metadata.json"]
    if job["model"] in models.NEURAL_MODELS:
        required.append("model.pt")
    return required


def artifact_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def job_is_complete(directory, job):
    directory = Path(directory)
    marker = directory / "done.json"
    required = required_artifacts(job)
    if not marker.is_file() or not all((directory / p).is_file() for p in required):
        return False
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
        return (record["job"] == job and set(record["sha256"]) == set(required)
                and all(artifact_hash(directory / p) == record["sha256"][p] for p in required))
    except (ValueError, KeyError, OSError, TypeError):
        return False


def point_blend(predictions):
    """Cross-fit tree/KDA mean blends using only earlier validation folds.

    For each horizon, fit a district-balanced least-squares weight in [0,1].
    The first fold has no previous fold and gets no blend score. KDA means are
    averaged across its seeds. This is a point forecast, not a distribution.
    """
    keys = ["fold", "region", "origin_ord", "target_ord", "horizon"]
    d = predictions.copy()
    d = d[(d["train_fraction"] == 1.0) & (d["layers"] == 2) & np.isclose(d["lr"], 0.001)
          & np.isclose(d["dropout"], 0.1)]
    tree = d[d["model"] == "tree"][keys + ["y", "mu"]].rename(columns={"mu": "tree_mu"})
    kda = d[d["model"] == "kda"].groupby(keys, as_index=False)["mu"].mean().rename(columns={"mu": "kda_mu"})
    if tree.empty or kda.empty:
        return pd.DataFrame(), pd.DataFrame()
    pairs = tree.merge(kda, on=keys, how="inner", validate="one_to_one").dropna(subset=["y", "tree_mu", "kda_mu"])
    rows, weights = [], []
    for fold in sorted(pairs["fold"].unique()):
        prior = pairs[pairs["fold"] < fold]
        current = pairs[pairs["fold"] == fold]
        for horizon in sorted(current["horizon"].unique()):
            tr = prior[prior["horizon"] == horizon]
            te = current[current["horizon"] == horizon].copy()
            if tr.empty or te.empty:
                continue
            # Give each district equal total weight on earlier folds.
            w = 1.0 / tr.groupby("region")["y"].transform("size").to_numpy()
            diff = (tr["kda_mu"] - tr["tree_mu"]).to_numpy()
            residual = (tr["y"] - tr["tree_mu"]).to_numpy()
            denom = float(np.sum(w * diff * diff))
            weight = float(np.clip(np.sum(w * diff * residual) / denom, 0.0, 1.0)) if denom > 0 else 0.0
            te["blend_mu"] = (1.0 - weight) * te["tree_mu"] + weight * te["kda_mu"]
            te["weight_kda"] = weight
            te["error_sq"] = (te["blend_mu"] - te["y"]) ** 2
            rmse = float(np.sqrt(te.groupby("region")["error_sq"].mean().mean()))
            weights.append({"fold": int(fold), "horizon": int(horizon), "weight_kda": weight,
                            "training_folds": ",".join(map(str, sorted(tr["fold"].unique()))),
                            "macro_district_rmse": rmse, "n": int(len(te))})
            rows.append(te)
    return pd.DataFrame(weights), pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
