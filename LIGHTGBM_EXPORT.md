# LightGBM export and inference

The original CPU run saved forecasts but not fitted estimators. `export_lightgbm.py`
reconstructs the same training partition and fits the trees once, saves them, and
checks their forecasts against the finished CPU run. It never edits that run.

**An export is ready only when `outputs_epikd_tree_export/COMPLETE.json` exists.**
During training, inspect `progress.json`. Files named `partial_h*.pkl` are recovery
material, not complete deployment bundles; the inference CLI rejects incomplete
exports.

## Contents of a successful export

- `model_bundle.pkl`: 24 fitted LightGBM estimators, saved preprocessing, exact
  feature order, 3 dispersion parameters, training-derived event thresholds,
  frozen alarm cutoffs, configuration, versions, and provenance.
- `native/`: 24 LightGBM `.txt` model files and `manifest.json`. The manifest
  contains the preprocessing fields required for tree inference and the same
  forecast metadata. This format does **not** require unpickling Python objects.
- `feature_pipeline.py`: preserved reference feature-construction code.
- `adjacency.npz`: the fitted protocol's fixed geographic graph.
- `lightgbm_artifact.py`: inference helper snapshot.
- `requirements.txt`: resolved library versions (PyTorch/GPU not required).
- `verification.json`: paired reference checks and reload tests for both formats.
- `predictions_test.csv`, `scores_test.csv`: reproduction outputs, not a new test.
- `SHA256SUMS.txt`: hashes of weights, native metadata, preprocessing pipeline,
  geographic weights, and inference helper.

The 24 estimators are 3 Poisson mean models plus 7 quantile models for each of
3 horizons. Out-of-fold helper models used to estimate dispersion are discarded;
their fitted dispersion values are saved. Quantile intervals and NB alarm tails
are separate baseline forecasts, as in the original experiment.

Safetensors is for tensors, not LightGBM tree structures. Pickle and native
LightGBM text are the appropriate formats here.

## Export

From the repository root, with the existing Python 3.14 environment:

```powershell
python -u export_lightgbm.py
```

The default reference is `outputs_epikd_tree_wonder_cpu`; the new destination is
`outputs_epikd_tree_export`. A nonempty destination is refused, preventing a
partial rerun from inheriting an old success marker. To repeat, select a new
output directory. **This command retrains on CPU and may take several minutes.**

```powershell
python -u export_lightgbm.py --output-dir outputs_epikd_tree_export_v2
```

All training remains through December 2020. 2023-2024 labels are only used to
verify reproduced predictions/scores, not to fit or select the models. The
original 2022 alarm cutoffs are retained, not reoptimized using test outcomes.

## Forecast without retraining

Native model files are the default:

```powershell
python predict_lightgbm.py --artifact-dir outputs_epikd_tree_export --panel data/epikd_monthly_panel_21y.csv --issue 2024-12-31 --regions 31.73 --output forecasts.csv
```

Use the **full panel**, not a single district slice, because neighborhood features
need other districts. The example forecasts January-March 2025 from December
2024 history; it is not a current-date forecast. For current forecasts supply
updated, audited surveillance/weather history and preserve feature availability
assumptions. District codes must match the trained vocabulary.

To use your own trusted pickle:

```powershell
python predict_lightgbm.py --artifact-dir outputs_epikd_tree_export --format pickle --trusted-pickle --panel data/epikd_monthly_panel_21y.csv --issue 2024-12-31 --regions 31.73 --output forecasts.csv
```

**Never load an untrusted pickle: loading can execute arbitrary code.** A checksum
helps detect accidental changes but is not proof of a download's trustworthiness.
The CLI checks the reference feature-code hash (normalizing Windows/Unix line
endings) and requires the completed-export marker before forecasting. Exported
payloads are kept byte-for-byte in Git so their stored checksums remain valid.
Both formats require the trained feature order and
saved preprocessing; do not feed raw panel columns directly to the trees.

Programmatic usage for a batch already transformed by the saved preprocessor:

```python
from lightgbm_artifact import load_artifact, load_native, predict_prepared

artifact = load_native("outputs_epikd_tree_export/native")
# Or: artifact = load_artifact("outputs_epikd_tree_export/model_bundle.pkl", trusted=True)
mu, kappa, quantiles = predict_prepared(artifact, prepared_batch)
```

## Checks

```powershell
python -m unittest discover -s tests -p test_lightgbm_artifact.py -v
```

Small tests verify exact reference flattening order, both serialization formats,
feature schema checks, invalid/empty inputs, refusal of partial checkpoints, and
cross-platform code-hash consistency.
The full export separately verifies predictions after reloading **both formats
on every eligible test window**, and compares 35,364 keyed forecast rows with the
original run. A success marker is written only after those checks pass.

This packages the original inspected retrospective model; it does not fix its
ONI availability assumption, introduce trap inputs, establish prospective
accuracy, or improve calibration. Those are separate modeling changes.
