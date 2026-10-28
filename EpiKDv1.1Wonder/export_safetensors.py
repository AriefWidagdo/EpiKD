#!/usr/bin/env python3
"""Export EpiKD run checkpoints (.pt) to safetensors + self-describing JSON.

The experiment pipelines (Wonder's `epikd_experiment.py`, Astra's
`epikd_base.py`) save neural checkpoints as PyTorch files:

    torch.save({"state_dict": ..., "info": ...}, "model_<model>_<seed>.pt")

This exporter converts each such checkpoint in a *completed* run directory
into:

    exported_models/
    ├── model_<model>_<seed>.safetensors   weights only, safe to load
    ├── model_<model>_<seed>.json          sidecar: everything needed to
    │                                       rebuild and use the model
    └── index.json                         artifact list with SHA-256 hashes

The sidecar carries: inferred architecture shapes and constructor
arguments, the run config subset that affects inference, feature and
static-feature order, split dates and the panel hash, the full fitted
preprocessor contents as plain JSON (region/province vocabularies, count
scales, imputation medians/stds, seasonal medians — this replaces the
`preprocessor.pkl` pickle for portability), event thresholds per
district/month, frozen alarm cutoffs, and the model's own test scores.

Loading an exported model (on any host with the experiment code):

    import json, torch
    from safetensors.torch import load_file
    import epikd_experiment as ex

    sidecar = json.load(open("model_kda_17.json"))
    ctor = sidecar["architecture"]["constructor"]
    model = ex.EpiKD(**ctor)
    model.load_state_dict(load_file("model_kda_17.safetensors"))
    model.eval()

Notes and limits
----------------
* Run this only on a COMPLETED run directory. Checkpoints are written
  per model/seed during the run; exporting mid-run can read a partial
  set (the exporter does not lock anything).
* `--run-dir` contents are trusted local artifacts of your own runs: the
  preprocessor is unpickled and checkpoints are loaded (weights-only
  first, with a warned fallback). Do not point this at files from
  untrusted sources.
* Tree and naive models have no persisted estimators in either pipeline
  (only their predictions were saved), so there is nothing to export for
  them; they must be refitted to regenerate. This tool exports neural
  checkpoints only and says so in the index.
* Requires the `safetensors` package (see requirements-rocm.txt).

Usage:
    python3 export_safetensors.py --run-dir outputs/10_full_suite
    python3 export_safetensors.py --run-dir outputs/10_full_suite --models kda,gru
    python3 export_safetensors.py --run-dir outputs/10_full_suite --no-verify
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

CHECKPOINT_RE = re.compile(r"^model_(?P<model>.+)_(?P<seed>\d+)\.pt$")
CONFIG_KEYS = [
    "LOOKBACK", "HORIZONS", "WIDTH", "LAYERS", "HEADS", "DROPOUT",
    "SPATIAL", "USE_CLIMATE", "POPULATION_OFFSET", "AUX_BCE_WEIGHT",
    "CASE_DELAY_MONTHS", "SOURCE_MODE", "EVENT_QUANTILE", "EVENT_FLOOR",
    "EVENT_SHRINKAGE_N0", "ALARM_BUDGET_PER_DISTRICT_YEAR", "MODELS",
    "SEEDS", "PRESET",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonable(value):
    """Convert numpy/pickle artefacts into plain JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    return value


def tuple_keyed(mapping: dict) -> dict:
    """seasonal_median is keyed by (region_idx, month) tuples -> 'idx|month'."""
    out = {}
    for k, v in mapping.items():
        if isinstance(k, tuple) and len(k) == 2:
            out[f"{k[0]}|{k[1]}"] = jsonable(v)
        else:
            out[str(k)] = jsonable(v)
    return out


def read_csv_rows(path: Path) -> list[dict]:
    if not path.is_file() or path.stat().st_size <= 2:
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # older torch or non-weights-only payload
        print(f"  warning: weights-only load failed for {path.name} ({exc}); "
              "falling back to a full pickle load (trusted files only)",
              file=sys.stderr)
        return torch.load(path, map_location="cpu", weights_only=False)


def infer_architecture(state: dict, model_name: str, feature_dim_hint: int | None):
    """Infer constructor arguments for epikd_experiment.EpiKD from shapes."""
    def shape(key):
        return list(state[key].shape) if key in state else None

    input_w = shape("input_proj.weight")            # [width, feature_dim]
    region_w = shape("region_emb.weight")           # [num_regions+1, 8]
    province_w = shape("province_emb.weight")       # [num_provinces+1, 4]
    static_w = shape("static_proj.weight")          # [width, 8+4+static_cont]
    block_ids = sorted({int(m.group(1)) for k in state
                        for m in [re.match(r"blocks\.(\d+)\.", k)] if m})
    head_ids = sorted({int(m.group(1)) for k in state
                       for m in [re.match(r"heads\.(\d+)\.", k)] if m})
    width = int(input_w[0]) if input_w else None
    static_cont_dim = (int(static_w[1]) - 12) if static_w else 0
    return {
        "constructor": {
            "feature_dim": int(input_w[1]) if input_w else feature_dim_hint,
            "num_regions": int(region_w[0]) if region_w else None,
            "num_provinces": int(province_w[0]) if province_w else None,
            "static_cont_dim": static_cont_dim,
            "width": width,
            "heads": 2,
            "layers": len(block_ids) if block_ids else None,
            "dropout": 0.10,
            "backbone": model_name,
            "lookback": 24,
        },
        "shapes": {
            "input_proj.weight": input_w,
            "region_emb.weight": region_w,
            "province_emb.weight": province_w,
            "static_proj.weight": static_w,
            "encoder_blocks": len(block_ids),
            "horizon_heads": len(head_ids),
        },
        "note": ("heads/lookback/dropout in the constructor are the experiment "
                 "defaults (2 heads, 24 months); dropout is inactive at eval. "
                 "Verify against the run config in this sidecar before use."),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="Completed run output directory.")
    ap.add_argument("--out-dir", help="Default: <run-dir>/exported_models")
    ap.add_argument("--models", help="Comma-separated model names to export (default: all found).")
    ap.add_argument("--no-verify", action="store_true", help="Skip tensor-by-tensor reload verification.")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    if not run_dir.is_dir():
        print(f"Run directory not found: {run_dir}", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir).resolve() if args.out_dir else run_dir / "exported_models"
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = {m.strip() for m in args.models.split(",")} if args.models else None
    checkpoints = sorted(p for p in run_dir.glob("model_*.pt") if CHECKPOINT_RE.match(p.name))
    if wanted:
        checkpoints = [p for p in checkpoints if CHECKPOINT_RE.match(p.name).group("model") in wanted]
    if not checkpoints:
        print(f"No neural checkpoints (model_<model>_<seed>.pt) found in {run_dir}. "
              "Tree/naive models have no persisted estimators to export.", file=sys.stderr)
        return 1

    config_path = run_dir / "config.json"
    manifest_path = run_dir / "split_manifest.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    feature_names = manifest.get("feature_names", [])
    static_feature_names = manifest.get("static_feature_names", [])

    preprocessor = None
    prep_path = run_dir / "preprocessor.pkl"
    if prep_path.is_file():
        with open(prep_path, "rb") as fh:
            raw_prep = pickle.load(fh)  # trusted artifact of your own run
        preprocessor = {
            "region_to_idx": jsonable(raw_prep.get("region_to_idx", {})),
            "province_to_idx": jsonable(raw_prep.get("province_to_idx", {})),
            "count_scale_map": jsonable(raw_prep.get("count_scale_map", {})),
            "dynamic_median": jsonable(raw_prep.get("dynamic_median")),
            "dynamic_std": jsonable(raw_prep.get("dynamic_std")),
            "std_cols": jsonable(raw_prep.get("std_cols", [])),
            "static_median": jsonable(raw_prep.get("static_median")),
            "static_std": jsonable(raw_prep.get("static_std")),
            "static_std_cols": jsonable(raw_prep.get("static_std_cols", [])),
            "seasonal_median_by_regionIdx_month": tuple_keyed(raw_prep.get("seasonal_median", {})),
            "global_month_median": jsonable(raw_prep.get("global_month_median", {})),
            "fit_start_ordinal": raw_prep.get("fit_start"),
            "fit_end_ordinal": raw_prep.get("fit_end"),
        }

    thresholds: dict[str, dict[str, float]] = {}
    for row in read_csv_rows(run_dir / "event_thresholds.csv"):
        try:
            thresholds.setdefault(str(row["region"]), {})[str(row["month"])] = float(row["threshold"])
        except (KeyError, TypeError, ValueError):
            continue

    cutoff_rows = read_csv_rows(run_dir / "alarm_cutoffs.csv")
    scores_rows = read_csv_rows(run_dir / "scores_test.csv")
    info_rows = read_csv_rows(run_dir / "model_info.csv")

    artifacts = []
    for ckpt in checkpoints:
        match = CHECKPOINT_RE.match(ckpt.name)
        model_name, seed = match.group("model"), int(match.group("seed"))
        print(f"exporting {ckpt.name} ...")
        payload = load_checkpoint(ckpt)
        state = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
        info = payload.get("info", {}) if isinstance(payload, dict) else {}
        tensors = {k: v.detach().cpu().contiguous().clone() for k, v in state.items()}
        n_params = int(sum(t.numel() for t in tensors.values()))

        stem = f"model_{model_name}_{seed}"
        safe_path = out_dir / f"{stem}.safetensors"
        metadata = {
            "format": "epikd-safetensors-v1",
            "model": model_name,
            "seed": str(seed),
            "parameter_count": str(n_params),
            "source_checkpoint": ckpt.name,
            "source_checkpoint_sha256": sha256_file(ckpt),
        }
        if info.get("best_val_scaled_wis") is not None:
            metadata["best_val_scaled_wis"] = str(info["best_val_scaled_wis"])
        save_file(tensors, str(safe_path), metadata=metadata)

        if not args.no_verify:
            back = load_file(str(safe_path))
            if set(back) != set(tensors):
                print(f"  VERIFY FAIL: key mismatch for {stem}", file=sys.stderr)
                return 1
            for k in tensors:
                if not torch.equal(back[k], tensors[k]):
                    print(f"  VERIFY FAIL: tensor {k} differs for {stem}", file=sys.stderr)
                    return 1
            print(f"  verified: {len(tensors)} tensors round-trip exactly")

        sidecar = {
            "format_version": 1,
            "artifact_type": "epikd_neural_checkpoint",
            "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run_directory": run_dir.name,
            "model": {
                "name": model_name,
                "seed": seed,
                "checkpoint_file": ckpt.name,
                "checkpoint_sha256": metadata["source_checkpoint_sha256"],
                "safetensors_file": safe_path.name,
                "safetensors_sha256": sha256_file(safe_path),
                "parameter_count": n_params,
                "training_info": jsonable(info),
            },
            "architecture": infer_architecture(state, model_name, len(feature_names) or None),
            "features": {
                "dynamic_feature_order": feature_names,
                "static_feature_order": static_feature_names,
            },
            "run_config_subset": {k: jsonable(config.get(k)) for k in CONFIG_KEYS if k in config},
            "splits": manifest.get("split_spec", {}),
            "data": {
                "data_sha256": manifest.get("data_audit", {}).get("data_sha256"),
                "audit": {k: manifest.get("data_audit", {}).get(k)
                          for k in ("rows", "regions", "provinces", "date_min", "date_max", "months")},
            },
            "preprocessor": preprocessor,
            "event_thresholds_by_region_month": thresholds,
            "alarm_cutoffs": [r for r in cutoff_rows
                              if r.get("model") == model_name and str(r.get("seed")) == str(seed)],
            "test_scores": [r for r in scores_rows
                            if r.get("model") == model_name and str(r.get("seed")) == str(seed)],
            "model_info": [r for r in info_rows
                           if r.get("backbone") == model_name and str(r.get("seed")) == str(seed)],
            "loading": {
                "weights": "from safetensors.torch import load_file; model.load_state_dict(load_file(<file>))",
                "architecture_code": "epikd_experiment.EpiKD (Wonder) / epikd_base.EpiKD (Astra); constructor under architecture.constructor",
                "preprocessing": "Apply run_config_subset + preprocessor in this sidecar exactly as epikd_experiment.transform_bundle does (median imputation, then std scaling on std_cols / static_std_cols).",
                "outputs": "mu (expected counts) and kappa (NB size) per horizon 1..3; quantiles/event probabilities are derived with the experiment's nb_quantiles / distribution_summary.",
            },
        }
        sidecar_path = out_dir / f"{stem}.json"
        sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
        artifacts.append({
            "model": model_name, "seed": seed,
            "safetensors": safe_path.name, "sidecar": sidecar_path.name,
            "safetensors_sha256": sidecar["model"]["safetensors_sha256"],
            "parameter_count": n_params,
        })
        print(f"  -> {safe_path.name} + {sidecar_path.name} ({n_params:,} params)")

    index = {
        "format_version": 1,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_directory": str(run_dir),
        "artifacts": artifacts,
        "not_exported": ("last_obs_naive, seasonal_naive and tree have no persisted "
                         "estimators in either pipeline (predictions only); refit to regenerate."),
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"\nExported {len(artifacts)} model(s) to {out_dir} (index.json written).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
