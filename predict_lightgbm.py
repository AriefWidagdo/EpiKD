"""Forecast from an exported LightGBM artifact without fitting any model.

Example:
python predict_lightgbm.py --artifact-dir outputs_epikd_tree_export \
    --panel data/epikd_monthly_panel_21y.csv --issue 2024-12-31 --regions 31.73

Native text models are the default. Pickle requires --format pickle
--trusted-pickle and must only be used for your own trusted artifacts.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import nbinom

import EpiKD_Experiment as base
from lightgbm_artifact import feature_code_sha256, load_artifact, load_native, predict_prepared


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=Path("outputs_epikd_tree_export"))
    parser.add_argument("--format", choices=("native", "pickle"), default="native")
    parser.add_argument("--trusted-pickle", action="store_true")
    parser.add_argument("--panel", type=Path, required=True, help="Full district panel, including neighbors")
    parser.add_argument("--issue", required=True, help="Month-end issue date, YYYY-MM-DD")
    parser.add_argument("--regions", required=True, help="Comma-separated BPS district codes, e.g. 31.73,31.74")
    parser.add_argument("--output", type=Path, help="Output CSV; defaults to stdout")
    args = parser.parse_args(argv)
    directory = args.artifact_dir.resolve()
    if not (directory / "COMPLETE.json").is_file():
        parser.error("Artifact is incomplete/unverified: COMPLETE.json is missing")
    if args.format == "pickle":
        if not args.trusted_pickle:
            parser.error("Pickle can execute code. Pass --trusted-pickle only for your own trusted export")
        artifact = load_artifact(directory / "model_bundle.pkl", trusted=True)
    else:
        artifact = load_native(directory / "native")
    code_path = Path(base.__file__)
    if "feature_code_canonical_sha256" in artifact:
        code_hash = feature_code_sha256(code_path.read_bytes())
        expected_code_hash = artifact["feature_code_canonical_sha256"]
    else:
        # Backward compatibility with exports made before cross-platform hashes.
        code_hash = hashlib.sha256(code_path.read_bytes()).hexdigest()
        expected_code_hash = artifact["feature_code_sha256"]
    if code_hash != expected_code_hash:
        parser.error("Feature pipeline code differs from training; use the preserved version, not changed feature code")
    issue = pd.Timestamp(args.issue)
    if issue.tzinfo is not None or issue.normalize() != issue.to_period("M").end_time.normalize():
        parser.error("This artifact uses month-end issue dates, not an unvalidated mid-month forecast clock")
    region_ids = [s.strip() for s in args.regions.split(",") if s.strip()]
    if not region_ids or len(region_ids) != len(set(region_ids)):
        parser.error("Supply distinct district codes")
    cfg = dict(artifact["config"], ADJACENCY_PATH=str(directory / "adjacency.npz"))
    prep = base.FrozenPreprocessor(**artifact["preprocessor"])
    with redirect_stdout(sys.stderr):
        panel = base.load_and_validate_data(str(args.panel), None, cfg)
        if panel.attrs["climate_cols"] != [n for n in artifact["schema"]["dynamic_features"]
                                           if n in base.PRIMARY_CLIMATE_CANDIDATES + base.FALLBACK_CLIMATE_CANDIDATES]:
            parser.error("Panel climate columns differ from the trained input schema")
        issue_ord = issue.year * 12 + issue.month - 1
        for region in region_ids:
            if region not in prep.region_to_idx:
                parser.error(f"District {region} was not represented in training; cold-start behavior is not validated")
            series = panel.loc[(panel.region == region) & (panel.ordinal <= issue_ord)]
            if series.empty or series.ordinal.max() != issue_ord:
                parser.error(f"District {region}: panel must include the issue month, even if its case count is missing")
            if series.ordinal.min() > issue_ord - cfg["LOOKBACK"] + 1:
                parser.error(f"District {region}: insufficient calendar history")
        adjacency = base.load_or_build_adjacency(panel, cfg)
        batch = base.build_history_as_of(panel, region_ids, issue, prep, adjacency, cfg)
    if (batch["X_raw"][:, :, 2].sum(axis=1) < cfg["MIN_OBSERVED_IN_LOOKBACK"]).any():
        parser.error("At least one district fails the trained observed-case-history eligibility rule")
    batch["feature_names"] = artifact["schema"]["dynamic_features"]
    batch["static_feature_names"] = artifact["schema"]["static_features"]
    mu, kappa, quantiles = predict_prepared(artifact, batch)
    thresholds = {(r["region"], int(r["month"])): r["threshold"] for r in artifact["event_thresholds"]}
    rows = []
    for i, region in enumerate(region_ids):
        for h in range(3):
            target = (issue.to_period("M") + h + 1).start_time
            threshold = thresholds.get((region, target.month), np.nan)
            prob = float(nbinom.sf(threshold - 1, kappa[i, h], kappa[i, h] / (kappa[i, h] + mu[i, h]))) if np.isfinite(threshold) else np.nan
            cutoff = artifact["alarm_cutoffs"][str(h + 1)]
            rows.append({
                "region": region, "issue_time": str(issue.date()), "target_month": str(target.date()),
                "horizon": h + 1, "mu": mu[i, h], "kappa": kappa[i, h],
                **{f"q{level}": quantiles[i, h, qi] for qi, level in enumerate(artifact["quantile_levels"])},
                "event_threshold": threshold, "event_prob": prob, "alarm_cutoff": cutoff,
                "alert": bool(np.isfinite(prob) and prob >= cutoff), "source_mode": artifact["source_mode"],
            })
    frame = pd.DataFrame(rows)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.output, index=False)
        print(f"Saved {len(frame)} forecasts to {args.output}", file=sys.stderr)
    else:
        frame.to_csv(sys.stdout, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
