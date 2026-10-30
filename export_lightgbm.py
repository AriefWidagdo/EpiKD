"""Retrain the reference trees ONCE, persist estimators, and verify reload parity.

Original results are read-only. No test labels are used for training/selection.
The reference alarm cutoffs are reused only after test-prediction parity passes.
Run: python -u export_lightgbm.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy
import sklearn

import EpiKD_Experiment as base
from lightgbm_artifact import (
    FORMAT_VERSION, feature_code_sha256, flatten_inputs, flattened_feature_names,
    load_artifact, load_native, predict_prepared, save_artifact,
)

ROOT = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=ROOT / "outputs_epikd_tree_wonder_cpu")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs_epikd_tree_export")
    args = parser.parse_args(argv)
    out, reference = args.output_dir.resolve(), args.reference.resolve()
    if out == reference or out in reference.parents or reference in out.parents:
        parser.error("Output must be separate from the reference run")
    if out.exists() and any(out.iterdir()):
        parser.error(f"Output directory is not empty: {out}; use a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    def progress(stage, **details):
        status = {"stage": stage, "pid": os.getpid(), "elapsed_seconds": round(time.perf_counter() - started, 1), **details}
        (out / "progress.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(json.dumps(status), flush=True)

    progress("preparing_data")
    cfg = json.loads((reference / "config.json").read_text(encoding="utf-8"))
    recorded = json.loads((reference / "split_manifest.json").read_text(encoding="utf-8"))
    cfg.update(DATA_PATH=str(ROOT / "data/epikd_monthly_panel_21y.csv"),
               ADJACENCY_PATH=str(ROOT / "data/epikd_adjacency_matrix.npz"),
               GEODATA_PATH=str(ROOT / "data/epikd_geodata_static.csv"),
               OUTPUT_DIR=str(out), DEVICE="cpu")
    if sha256(cfg["DATA_PATH"]) != recorded["data_audit"]["data_sha256"]:
        raise ValueError("Dataset differs from the reference run")
    panel = base.load_and_validate_data(cfg["DATA_PATH"], None, cfg)
    spec = base.make_time_splits(panel, release_policy=cfg)
    adjacency = base.load_or_build_adjacency(panel, cfg)
    batch = base.make_windows(panel, spec, None, cfg, adjacency=adjacency)
    masks = base.split_horizon_masks(batch, spec)
    prep = base.fit_preprocessor(panel, cfg, batch, masks, spec)
    base.transform_bundle(batch, prep)
    thresholds = base.fit_event_thresholds(panel, cfg, spec)
    if list(batch["feature_names"]) != recorded["feature_names"]:
        raise ValueError("Feature order differs from reference")
    split = {key: str(base.ordinal_to_month_start(getattr(spec, key)).date()) for key in
             ("fit_start", "fit_end", "val_start", "val_end", "alarm_start", "alarm_end", "test_start", "test_end")}
    split["case_delay_months"] = spec.case_delay_months
    if split != recorded["split_spec"]:
        raise ValueError("Split dates differ from reference")
    event_table = pd.read_csv(reference / "event_thresholds.csv", dtype={"region": str})
    for row in event_table.itertuples(index=False):
        if thresholds[(str(row.region), int(row.month))] != row.threshold:
            raise ValueError("Recomputed training event thresholds differ from reference")
    train_idx = base.cap_indices(masks["train"][0], cfg.get("MAX_TRAIN_WINDOWS"), 17)
    test_idx = base.cap_indices(masks["test"][0], cfg.get("MAX_EVAL_WINDOWS"), 17)
    levels = [float(v) for v in base.QUANTILE_LEVELS]
    cuts_row = pd.read_csv(reference / "alarm_cutoffs.csv").iloc[0]
    cuts = {h: float(cuts_row[f"h{h}"]) for h in (1, 2, 3)}
    artifact = {
        "format_version": FORMAT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "versions": {"python": platform.python_version(), "lightgbm": lgb.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
        "schema": {"lookback": cfg["LOOKBACK"], "dynamic_features": list(batch["feature_names"]),
                   "static_features": list(batch["static_feature_names"]),
                   "flat_features": flattened_feature_names(cfg["LOOKBACK"], batch["feature_names"], batch["static_feature_names"])},
        "config": cfg, "split_spec": split,
        "data_sha256": recorded["data_audit"]["data_sha256"],
        "feature_code_sha256": sha256(ROOT / "EpiKD_Experiment.py"),
        "feature_code_canonical_sha256": feature_code_sha256((ROOT / "EpiKD_Experiment.py").read_bytes()),
        "quantile_levels": levels, "preprocessor": prep.__dict__,
        "event_thresholds": [{"region": k[0], "month": k[1], "threshold": float(v)}
                             for k, v in thresholds.items() if isinstance(k, tuple)],
        "alarm_cutoffs": {str(k): v for k, v in cuts.items()},
        "source_mode": cfg["SOURCE_MODE"], "horizons": [],
        "limitations": ["Inspected retrospective 2023-2024 evaluation, not prospective validation.",
                        "Original Wonder ONI handling and assumed zero case-reporting delay retained.",
                        "Quantile intervals and NB event tails are separate baseline outputs."],
    }

    def mean_factory():
        return lgb.LGBMRegressor(objective="poisson", n_estimators=200, learning_rate=0.06,
                                 random_state=17, verbose=-1, n_jobs=-1)

    mu = np.zeros((len(test_idx), 3))
    kappa = np.zeros_like(mu)
    qs = np.zeros((len(test_idx), 3, len(levels)))
    for h in range(3):
        progress("flattening", horizon=h + 1)
        flat_train = flatten_inputs(batch, train_idx, h)
        flat_test = flatten_inputs(batch, test_idx, h)
        ok = masks["train"][1][train_idx, h]
        x_train = flat_train[ok]
        y_train = batch["y"][train_idx[ok], h]
        origins = batch["origin_ord"][train_idx[ok]]
        del flat_train
        progress("fitting_mean", horizon=h + 1, training_rows=len(y_train))
        mean = mean_factory().fit(x_train, y_train)
        mu[:, h] = np.maximum(1e-6, mean.predict(flat_test))
        progress("fitting_dispersion_oof", horizon=h + 1)
        size = base._fit_oof_dispersion(x_train, y_train, origins, mean_factory)
        kappa[:, h] = size
        quantile_models = []
        for qi, level in enumerate(levels):
            progress("fitting_quantile", horizon=h + 1, quantile=level)
            model = lgb.LGBMRegressor(objective="quantile", alpha=level, n_estimators=150,
                                     learning_rate=0.06, random_state=17, verbose=-1, n_jobs=-1)
            model.fit(x_train, y_train)
            qs[:, h, qi] = np.maximum(0, model.predict(flat_test))
            quantile_models.append(model)
        qs[:, h] = np.sort(qs[:, h], axis=-1)
        artifact["horizons"].append({"mean_model": mean, "kappa": size, "quantile_models": quantile_models})
        # A partial pickle is explicitly not a complete/deployable artifact.
        import pickle
        with (out / f"partial_h{h + 1}.pkl").open("wb") as stream:
            pickle.dump(artifact, stream, protocol=5)
        progress("horizon_complete", horizon=h + 1)
        del x_train, flat_test

    progress("checking_reference_parity")
    predictions = base.build_prediction_frame(batch, test_idx, masks["test"][1], mu, kappa, qs,
                                               thresholds, "tree", 0, cfg, alarm_cutoffs=cuts)
    previous = pd.read_csv(reference / "predictions_test.csv", dtype={"region": str})
    keys = ["region", "origin_ord", "target_ord", "horizon"]
    merged = predictions.merge(previous, on=keys, how="outer", suffixes=("_new", "_old"),
                               indicator=True, validate="one_to_one")
    if not merged["_merge"].eq("both").all():
        raise AssertionError("Forecast keys differ from reference")
    checks = {}
    for name in ["y", "count_scale", "mu", "kappa", "event_threshold", "event_prob", *[f"q{v}" for v in levels]]:
        a, b = merged[name + "_new"].to_numpy(), merged[name + "_old"].to_numpy()
        np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-8, equal_nan=True, err_msg=name)
        checks[name] = float(np.nanmax(np.abs(a - b)))
    if not np.array_equal(merged.alert_new, merged.alert_old):
        raise AssertionError("Frozen alarm decisions differ")
    predictions.to_csv(out / "predictions_test.csv", index=False)
    base.evaluate_forecasts(predictions, cfg=cfg).to_csv(out / "scores_test.csv", index=False)

    progress("saving_and_reload_verification")
    pkl = save_artifact(artifact, out)
    reload_checks = {}
    for format_name, loaded in [("pickle", load_artifact(pkl, trusted=True)), ("native", load_native(out / "native"))]:
        actual = predict_prepared(loaded, batch, test_idx)
        errors = []
        for name, expected, found in zip(("mu", "kappa", "quantiles"), (mu, kappa, qs), actual):
            np.testing.assert_allclose(expected, found, rtol=1e-12, atol=1e-12, err_msg=f"{format_name}:{name}")
            errors.append(float(np.max(np.abs(expected - found))))
        reload_checks[format_name] = {"passed": True, "max_abs_errors_mu_kappa_quantiles": errors}
    shutil.copy2(ROOT / "EpiKD_Experiment.py", out / "feature_pipeline.py")
    shutil.copy2(cfg["ADJACENCY_PATH"], out / "adjacency.npz")
    shutil.copy2(ROOT / "lightgbm_artifact.py", out / "lightgbm_artifact.py")
    (out / "requirements.txt").write_text("\n".join([
        f"lightgbm=={lgb.__version__}", f"numpy=={np.__version__}", f"pandas=={pd.__version__}",
        f"scipy=={scipy.__version__}", f"scikit-learn=={sklearn.__version__}", "matplotlib", "tqdm", "",
    ]), encoding="utf-8")
    verification = {"reference_rows": len(merged), "reference_max_abs_errors": checks,
                    "frozen_alerts_match": True, "reload_checks": reload_checks,
                    "model_count": 24, "reference_directory": str(reference),
                    "elapsed_seconds": round(time.perf_counter() - started, 1)}
    (out / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    files = [pkl, out / "feature_pipeline.py", out / "adjacency.npz", out / "lightgbm_artifact.py",
             *sorted((out / "native").iterdir())]
    (out / "SHA256SUMS.txt").write_text("\n".join(f"{sha256(p)}  {p.relative_to(out).as_posix()}" for p in files) + "\n", encoding="utf-8")
    for path in out.glob("partial_h*.pkl"):
        path.unlink()
    # Completion is written only after BOTH reload formats and reference parity pass.
    progress("complete", model_bundle=str(pkl), model_count=24, verification_passed=True)
    (out / "COMPLETE.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
