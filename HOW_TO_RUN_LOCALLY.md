# Epi-KD: Cold-Start Local Execution Runbook (Agent Handover Guide)

This document provides everything an autonomous agent or researcher needs to pick up and execute the **Epi-KD** dengue forecasting experiments cold on this local machine (`C:\Users\widag\Documents\Meta\EpiKD`).

---

## 1. Current State Summary (What Is Already Done)

1. **Audited 21-Year Panel Dataset (`data/`) — COMPLETE & VERIFIED**
   - Built via `build_audited_epikd_panel.py` and verified via `verify_dataset.py` (0 errors).
   - **Panel (`data/epikd_monthly_panel_21y.csv`):** `129,528` rows = `514` official 2025 BPS districts (`bps_kode_2025`) $\times$ `252` months (`2004-01-01` to `2024-12-01`), across all `38` modern Indonesian provinces.
   - **Data Integrity:** `0` duplicate `(bps_kode_2025, date)` rows, `0` negative or fractional case counts (`122,074` observed integer months, `7,454` missing months preserved as `NaN`), `0` non-positive population denominators, forward-only population carry (`ffill`), and raw unmeasured elevations kept as `NaN` (`elevation_observed=0`) so imputation happens strictly inside training splits.
   - **Spatial Graph (`data/epikd_adjacency_matrix.npz`):** $514 \times 514$ symmetric, zero-diagonal, row-normalized shared-border matrix $W$ (`482` connected districts with row sum `1.0`, `32` islands with row sum `0.0`).
2. **Experiment Code (`EpiKD_Experiment.py` & `EpiKD_Experiment.ipynb`) — COMPLETE & SYNCHRONIZED**
   - Implements all 16 cell groups (`00`–`15`) and all 15 mathematical/leakage correctness checks from `EpiKD.txt`.
   - `EpiKD_Experiment.py` and `EpiKD_Experiment.ipynb` contain identical code.

---

## 2. Directory & File Map

All files reside in `C:\Users\widag\Documents\Meta\EpiKD`:

```text
C:\Users\widag\Documents\Meta\EpiKD\
├── EpiKD.txt                           # Authoritative design specification (Sections 1-12)
├── EpiKD_Experiment.py                 # Primary CLI experiment runner (Cell Groups 00-15)
├── EpiKD_Experiment.ipynb              # Synchronized Jupyter notebook (Cell Groups 00-15)
├── build_audited_epikd_panel.py        # Reproducible builder for data/ assets
├── verify_dataset.py                   # Standalone audit script verifying data/ contracts
├── HOW_TO_RUN_LOCALLY.md               # This handover runbook
├── data\
│   ├── epikd_monthly_panel_21y.csv     # Default 514 x 252 balanced panel (129,528 rows)
│   ├── epikd_adjacency_matrix.npz      # Default 514 x 514 shared-border matrix W + codes
│   ├── epikd_adjacency_matrix.csv      # CSV mirror of W
│   ├── epikd_adjacency_districts.json  # Ordered list of 514 bps_kode_2025 codes
│   ├── epikd_geodata_static.csv        # District centroids, mean_mdpl, is_island, neighbor_count
│   ├── epikd_population_annual.csv     # 2004-2024 annual district populations (10,794 rows)
│   ├── epikd_district_crosswalk.csv    # 1,532 raw name variants -> 514 bps_kode_2025 codes
│   ├── epikd_audit_report.json         # Machine-readable dataset audit report
│   ├── epikd_audit_report.md           # Human-readable dataset audit report
│   └── dengue_climate_features_21y.csv # Legacy unmerged CSV (kept for reference only)
└── outputs_epikd\                      # Default output folder for experiment runs
```

---

## 3. Local Hardware & Python Environment Setup

### Hardware on This Machine
- **CPU:** AMD Ryzen 5 5600H (6 cores / 12 threads @ up to 4.2 GHz)
- **GPU:** NVIDIA GeForce RTX 3050 Ti Laptop GPU (2,560 CUDA cores, 4 GB VRAM)
- **RAM:** 16 GB
- **OS / Shell:** Windows / PowerShell
- **Python Executable:** `C:\Python313\python.exe` (`Python 3.13.6`)

### Step 3.1: Install Missing Python Packages (`torch` with CUDA + `lightgbm`)
Currently, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `shapely`, and `python_calamine` are installed, **but `torch` and `lightgbm` are not yet installed**.

Before running neural models (`kda`, `scalar_decay`, `gru`, `transformer`, `kda_noconv`) or the `lightgbm` tree engine, run:

```powershell
# 1. Install PyTorch with CUDA support for the local NVIDIA RTX 3050 Ti GPU
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2. Install LightGBM for fast multi-threaded tree baselines
python -m pip install lightgbm

# 3. (Optional) Pin NumPy < 2.5 if you want to silence the SciPy 1.15 UserWarning
python -m pip install "numpy<2.5"
```

### Step 3.2: Verify GPU Detection
Run this one-liner to confirm PyTorch sees the RTX 3050 Ti:

```powershell
python -c "import torch, lightgbm; print('PyTorch:', torch.__version__, 'CUDA available:', torch.cuda.is_available(), 'Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```
Expected output: `CUDA available: True`, `Device: NVIDIA GeForce RTX 3050 Ti Laptop GPU`.
*(Note: Keep `float32` precision as configured in `EpiKD_Experiment.py`; do not enable `float16`/`bfloat16`.)*

---

## 4. Step-by-Step Execution Runbook

Run all commands from `C:\Users\widag\Documents\Meta\EpiKD`.

### Phase 1: Sanity Check Dataset & 15 Correctness Tests (~1 min)
Verifies data contracts, spatial lookup, split cutoffs, and all 15 unit/leakage checks (including PyTorch gradient, causality, batch-order invariance, and checkpoint reload checks once `torch` is installed):

```powershell
cd C:\Users\widag\Documents\Meta\EpiKD
python verify_dataset.py
python EpiKD_Experiment.py --preset pilot --spatial on --models last_obs_naive,seasonal_naive
```
**Expected stdout markers:**
- `rows=129528 regions=514 provinces=38`
- `windows=111266 excluded_windows=4898 excluded_districts=0 features=19 static_features=9`
- `event_threshold_regions_eligible=514 ineligible=0`
- `correctness_tests=pass (all 15 specification checks verified)`

---

### Phase 2: Pilot Experiment Run (~3–4 mins on RTX 3050 Ti)
Trains and evaluates the core model ladder (`last_obs_naive`, `seasonal_naive`, `gru`, `scalar_decay`, `kda`) for 1 seed (`17`), 12 epochs, with shared-border spatial features enabled:

```powershell
python EpiKD_Experiment.py --preset pilot --spatial on --output-dir outputs_epikd_pilot
```

---

### Phase 3: Locked Main Benchmark + Ablation Run (~25–45 mins on RTX 3050 Ti)
Runs the full protocol from `EpiKD.txt` Section 8:
- **Models (`8`):** `last_obs_naive`, `seasonal_naive`, `tree`, `gru`, `transformer`, `scalar_decay`, `kda`, `kda_noconv`
- **Seeds (`3`):** `[17, 42, 2026]`
- **Training:** Up to `100` epochs with `PATIENCE=12` early stopping on validation macro scaled WIS (`2021-01`..`2021-12`), alarm cutoffs frozen on `2022-01`..`2022-12`, and locked test evaluation on `2023-01`..`2024-12`
- **Includes:** 3-fold expanding-window rolling validation (`RUN_ROLLING_VAL=True`) and 200-iteration paired 6-month calendar-block bootstrap (`RUN_BOOTSTRAP=True`).

```powershell
python EpiKD_Experiment.py --preset full --spatial on --output-dir outputs_epikd_full
```

---

### Phase 4: Hyperparameter Tuning & Sample-Efficiency Curves (~1.5–2 hours)
To run the declared 8-configuration tuning grid (`layers {1,2} x lr {0.0003, 0.001} x dropout {0.05, 0.10}`) and the `25% / 50% / 75% / 100%` recent-training-era sample-efficiency experiment (evaluated under both fraction-specific and common 100%-reference thresholds):

```powershell
python EpiKD_Experiment.py --preset full --spatial on --run-tuning --run-sample-efficiency --output-dir outputs_epikd_full_tuned
```

---

### Phase 5: Sensitivity & Control Runs (Section 8 of `EpiKD.txt`)
Run each sensitivity experiment into its own output directory so artifacts do not overwrite each other:

```powershell
# 1. Non-spatial ablation (SPATIAL = off)
python EpiKD_Experiment.py --preset full --spatial off --output-dir outputs_epikd_nospatial

# 2. 5-Nearest-Neighbor coordinate graph sensitivity (SPATIAL = knn5)
python EpiKD_Experiment.py --preset full --spatial knn5 --output-dir outputs_epikd_knn5

# 3. Surveillance publication delay sensitivity (d = 1 and d = 2 months)
python EpiKD_Experiment.py --preset full --spatial on --case-delay 1 --output-dir outputs_epikd_delay1
python EpiKD_Experiment.py --preset full --spatial on --case-delay 2 --output-dir outputs_epikd_delay2

# 4. Population-offset NB readout sensitivity (mu = (P / 1e5) * softplus(a_h))
python EpiKD_Experiment.py --preset full --spatial on --pop-offset --output-dir outputs_epikd_pop_offset

# 5. Auxiliary outbreak BCE classifier head control (lambda_BCE in {0.1, 0.3})
python EpiKD_Experiment.py --preset full --spatial on --models kda,gru,kda_bce,gru_bce --aux-bce-weight 0.1 --output-dir outputs_epikd_bce01
python EpiKD_Experiment.py --preset full --spatial on --models kda,gru,kda_bce,gru_bce --aux-bce-weight 0.3 --output-dir outputs_epikd_bce03

# 6. Lookback window length sensitivity (L in {12, 36})
python EpiKD_Experiment.py --preset full --spatial on --lookback 12 --output-dir outputs_epikd_L12
python EpiKD_Experiment.py --preset full --spatial on --lookback 36 --output-dir outputs_epikd_L36
```

---

## 5. CLI Arguments Reference (`EpiKD_Experiment.py`)

| Flag | Choices / Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--preset` | `pilot`, `full` | `pilot` | `pilot`: 1 seed, 12 epochs, capped windows. `full`: 3 seeds, 100 epochs, all windows, rolling val. |
| `--mode` | `real`, `synthetic` | `real` | `real` loads `data/epikd_monthly_panel_21y.csv`; `synthetic` builds a synthetic NB panel. |
| `--data` | path | `data/epikd_monthly_panel_21y.csv` | Override path to input CSV panel. |
| `--spatial` | `off`, `on`, `knn5` | `off` | `on` uses `data/epikd_adjacency_matrix.npz`; `knn5` uses 5-NN centroid graph. |
| `--case-delay` | `0`, `1`, `2` | `0` | Assumed surveillance publication delay $d$ in months at issue time $t$. |
| `--lookback` | int | `24` | Input window length $L$ (automatically sets `MIN_OBSERVED_IN_LOOKBACK = ceil(L/2)`). |
| `--pop-offset` | flag | `False` | Use population offset $P_{r,\text{avail}(t)} / 10^5$ instead of training count scale $s_r$. |
| `--aux-bce-weight` | float | `0.0` | Weight $\lambda_{\text{BCE}}$ for auxiliary outbreak binary cross-entropy head. |
| `--models` | comma-separated | preset-dependent | Any subset of: `last_obs_naive,seasonal_naive,tree,gru,transformer,scalar_decay,kda,kda_noconv,kda_bce,gru_bce`. |
| `--epochs` | int | `12` (`pilot`) / `100` (`full`) | Maximum training epochs. |
| `--batch-size` | int | `256` | Mini-batch size (fixed at 256 for primary runs per `EpiKD.txt` Section 7). |
| `--run-tuning` | flag | `False` | Run the 8-config hyperparameter grid per neural family before final training. |
| `--run-rolling` | flag | `False` (`pilot`) / `True` (`full`) | Run 3-fold expanding-window rolling validation prior to alarm/test splits. |
| `--run-sample-efficiency` | flag | `False` | Run 25%, 50%, 75%, 100% training-history learning curves. |
| `--device` | `auto`, `cpu`, `cuda` | `auto` | Selects `cuda` automatically when CUDA or ROCm GPU is available. |
| `--output-dir` | path | `outputs_epikd` | Directory where all CSVs, JSON manifests, checkpoints, and plots are saved. |
| `--no-tests` | flag | `False` | Skip `run_correctness_tests()` on startup. |

---

## 6. Output Artifacts Contract (`outputs_epikd*/`)

Every run populates its `--output-dir` with the following files:
1. `scores_test.csv` — Primary test metrics by `(model, seed, horizon)`: macro equal-district scaled WIS (`wis_scaled`, primary selection score), micro scaled WIS (`wis_scaled_micro`), raw WIS (`wis_raw`), `nb_nll`, `mae_median`, `mae_mean`, `rmse_mean`, `bias`, central `50%/80%/95%` interval coverage & widths, randomized PIT (`pit_mean`, `pit_std`, `pit_ks`), and outbreak alarm metrics (`brier`, `average_precision`, `sensitivity_at_cutoff`, `false_per_district_year`).
2. `scores_stratified.csv` — Test forecast scores stratified by low/medium/high district incidence burden (`count_scale`).
3. `episode_lead_time.csv` — Uncensored outbreak episode onset detection rate and mean lead time in months (`1..3`).
4. `peak_timing_height.csv` — 3-month window peak timing exact match rate, timing MAE (months), and peak height MAE/bias.
5. `bootstrap_comparisons.csv` — Paired 6-month calendar-block bootstrap mean scaled WIS differences and 95% CIs vs. `kda`.
6. `predictions_test.csv` — Row-level locked test forecasts (`region`, `issue_time`, `target_month`, `horizon`, `mu`, `kappa`, `q0.025`..`q0.975`, `event_threshold`, `event_prob`, `alert`, `y`, `source_mode`).
7. `alarm_cutoffs.csv` — Frozen per-horizon probability cutoffs $\tau_h$ fit on `2022`.
8. `event_thresholds.csv` — Training-derived district-month outbreak count thresholds $C_{r,m}$.
9. `model_info.csv` — Parameter counts (verifying GRU/Transformer are matched within ~2% of KDA), best validation WIS, epochs ran, wall-clock training seconds, and tree pre-rearrangement crossing rates.
10. `learning_curves.csv` & `learning_curves.png` — Epoch-by-epoch training NLL and validation macro scaled WIS.
11. `reliability_plot_h1.png` — Outbreak probability calibration diagram on the locked test set.
12. `rolling_validation.csv`, `sample_efficiency.csv`, `tuning.csv` — Populated when their respective runners are enabled.
13. `split_manifest.json`, `config.json`, `truth_snapshot.csv`, `preprocessor.pkl`, `model_<name>_<seed>.pt` — Complete provenance and reloadable checkpoints.
