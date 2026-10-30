"""Reloadable EpiKD LightGBM artifacts (trusted pickle or native text models).

No custom classes are stored in the pickle. Never unpickle an untrusted file.
The native loader reads JSON and LightGBM model text instead of Python pickle.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np

FORMAT_VERSION = 1
PREPROCESSOR_FIELDS = (
    "region_to_idx", "province_to_idx", "dynamic_median", "dynamic_std", "std_cols",
    "static_median", "static_std", "static_std_cols", "count_scale_map",
    "feature_names", "static_feature_names", "fit_end", "fit_start",
)


def feature_code_sha256(source):
    """Hash code bytes independently of Git's Windows/Unix line-ending choice."""
    if isinstance(source, str):
        source = source.encode("utf-8")
    return hashlib.sha256(source.replace(b"\r\n", b"\n")).hexdigest()


def flatten_inputs(batch, indices, horizon):
    """Exact reference order: history, future calendar, IDs/scale, static fields."""
    idx = np.asarray(indices, dtype=int)
    parts = [
        np.asarray(batch["X"])[idx].reshape(len(idx), -1),
        np.asarray(batch["future_cal"])[idx, horizon].reshape(len(idx), -1),
        np.column_stack([
            np.asarray(batch["region_idx"])[idx],
            np.asarray(batch["province_idx"])[idx],
            np.log1p(np.asarray(batch["count_scale"])[idx]),
        ]),
    ]
    static = np.asarray(batch["static_cont"])[idx]
    if static.shape[1]:
        parts.append(static)
    # The original per-row concatenate promotes the integer IDs to float64.
    return np.concatenate(parts, axis=1).astype(np.float64, copy=False)


def flattened_feature_names(lookback, dynamic_names, static_names):
    names = [f"t{step - lookback + 1}:{name}"
             for step in range(lookback) for name in dynamic_names]
    return names + ["target_month_sin", "target_month_cos", "region_idx", "province_idx",
                    "log1p_count_scale", *static_names]


def predict_prepared(artifact, batch, indices=None):
    """Predict from a batch ALREADY transformed by the saved preprocessor.

    Returns mean, NB size, and rearranged nonnegative quantiles. Quantile trees
    supply intervals; the mean + NB size supplies event tails. They are separate
    baseline forecasts, not one coherent fitted distribution.
    """
    if artifact.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported artifact format")
    if len(artifact.get("horizons", [])) != 3:
        raise ValueError("Expected three fitted horizons; partial checkpoints are not deployable")
    if len(artifact.get("quantile_levels", [])) != 7 or any(
        len(h.get("quantile_models", [])) != 7 for h in artifact["horizons"]
    ):
        raise ValueError("Expected seven fitted quantile models per horizon")
    schema = artifact["schema"]
    x = np.asarray(batch["X"])
    expected = (schema["lookback"], len(schema["dynamic_features"]))
    if x.ndim != 3 or x.shape[1:] != expected:
        raise ValueError(f"Expected history shape [N,{expected[0]},{expected[1]}], got {x.shape}")
    if "feature_names" in batch and list(batch["feature_names"]) != schema["dynamic_features"]:
        raise ValueError("Dynamic feature names/order differ from the trained schema")
    if "static_feature_names" in batch and list(batch["static_feature_names"]) != schema["static_features"]:
        raise ValueError("Static feature names/order differ from the trained schema")
    static = np.asarray(batch["static_cont"])
    if static.shape != (len(x), len(schema["static_features"])):
        raise ValueError("Static feature shape differs from the trained schema")
    if np.asarray(batch["future_cal"]).shape != (len(x), 3, 2):
        raise ValueError("Expected future calendar shape [N,3,2]")
    idx = np.arange(len(x)) if indices is None else np.asarray(indices, dtype=int)
    if len(idx) == 0:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3, 7))
    mu = np.empty((len(idx), 3))
    kappa = np.empty_like(mu)
    quantiles = np.empty((len(idx), 3, len(artifact["quantile_levels"])))
    for h, fitted in enumerate(artifact["horizons"]):
        flat = flatten_inputs(batch, idx, h)
        if flat.shape[1] != len(schema["flat_features"]):
            raise ValueError("Flattened feature count does not match the artifact")
        if not np.isfinite(flat).all():
            raise ValueError("Prepared model inputs must be finite; apply saved preprocessing first")
        mu[:, h] = np.maximum(1e-6, fitted["mean_model"].predict(flat))
        kappa[:, h] = fitted["kappa"]
        for qi, model in enumerate(fitted["quantile_models"]):
            quantiles[:, h, qi] = np.maximum(0, model.predict(flat))
    return mu, kappa, np.sort(quantiles, axis=-1)


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return value


def save_artifact(artifact, directory):
    """Write one pickle and 24 native LightGBM text models plus JSON metadata."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pkl = directory / "model_bundle.pkl"
    with (directory / "model_bundle.pkl.tmp").open("wb") as stream:
        pickle.dump(artifact, stream, protocol=5)
    (directory / "model_bundle.pkl.tmp").replace(pkl)
    native = directory / "native"
    native.mkdir(exist_ok=True)
    manifest = {k: v for k, v in artifact.items() if k not in ("horizons", "preprocessor")}
    # Only fields needed by the input transform; no tuple-keyed naive tables.
    manifest["preprocessor"] = {k: artifact["preprocessor"][k] for k in PREPROCESSOR_FIELDS}
    manifest["horizons"] = []
    for h, fitted in enumerate(artifact["horizons"], start=1):
        mean_name = f"h{h}_mean.txt"
        fitted["mean_model"].booster_.save_model(str(native / mean_name))
        quantile_names = []
        for level, model in zip(artifact["quantile_levels"], fitted["quantile_models"]):
            name = f"h{h}_q{level:g}.txt"
            model.booster_.save_model(str(native / name))
            quantile_names.append(name)
        manifest["horizons"].append({
            "mean_model": mean_name, "quantile_models": quantile_names,
            "kappa": fitted["kappa"],
        })
    (native / "manifest.json").write_text(json.dumps(_json_value(manifest), indent=2), encoding="utf-8")
    return pkl


def load_artifact(path, *, trusted=False):
    """Explicit opt-in is required because pickle can execute arbitrary code."""
    if not trusted:
        raise ValueError("Only load your own trusted pickle: pass trusted=True, or use load_native")
    with Path(path).open("rb") as stream:
        artifact = pickle.load(stream)
    if not isinstance(artifact, dict) or artifact.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported artifact")
    return artifact


def load_native(directory):
    """Load text-model + JSON export without unpickling Python objects."""
    directory = Path(directory)
    artifact = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if artifact.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported native artifact")
    for fitted in artifact["horizons"]:
        fitted["mean_model"] = lgb.Booster(model_file=str(directory / fitted["mean_model"]))
        fitted["quantile_models"] = [lgb.Booster(model_file=str(directory / f)) for f in fitted["quantile_models"]]
    for name in ("dynamic_median", "dynamic_std", "static_median", "static_std"):
        artifact["preprocessor"][name] = np.asarray(artifact["preprocessor"][name], dtype=np.float32)
    return artifact
