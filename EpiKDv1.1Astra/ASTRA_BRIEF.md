# Astra design — brief

## What it is

Astra is a re-packaging of the original EpiKD experiment (`EpiKD.txt`
protocol) into a **leakage-hardened, rolling-validation job system**. It
does not change the encoders, the NB likelihood, the features, or the
event definition. It changes *how models are evaluated, scheduled, and
resumed* — and it refuses to treat 2023–2024 as a test set, because that
period has already been inspected. Its headline cost is **1,467 jobs**
for the complete suite.

## How it works (pipeline)

```text
astra.py  (CLI: --suite smoke|baseline|full|inspected-test, --plan, --resume)
  │
  ├─ 1. ONI clock          astra_data.apply_oni_clock()
  ├─ 2. Fold construction  astra_data.prepare_fold() per (outer fold, fraction)
  ├─ 3. Job execution      astra_experiment.run_job() per job → jobs/<job_id>/
  └─ 4. Aggregation        validation summary, stratified scores, episodes,
                           peaks, cross-fitted blend, 6-month block bootstrap
run_complete_suite.sh      main suite + 9 sensitivity scenarios, sequentially
run_rocm.sh / Dockerfile   disposable ROCm container (image epikd-astra:1.1)
```

1. **Suites and jobs.** `build_jobs()` expands a Cartesian job list over
   (fold × model × seed × config × fraction). Suites: `smoke` (fold 3,
   1 seed, 1 epoch, capped windows), `baseline` (default config only),
   `full` (baseline + 8-point tuning grid × 3 seeds + 4-point
   sample-efficiency fractions), and `inspected-test` (tree + kda on
   2023–2024, fixed config, requires an explicit
   `--acknowledge-inspected-test` flag and is labelled descriptive).
2. **Folds.** Three outer folds with outer years **2019, 2020, 2021**.
   Each fold nests: fit years → 12-month inner validation (checkpoint
   selection) → 12-month alarm-calibration year (frozen cutoffs) →
   12-month outer year (scoring). The panel is **truncated at the fold
   end** before windowing, so later rows are never read; additional
   masks drop origins that precede each freeze date, and (with a case
   delay) validation/alarm targets are restricted to what would have
   been published by the freeze.
3. **Jobs.** Each job trains one (model, seed, config, fraction) on one
   fold, predicts alarm + outer periods, fits alarm cutoffs on the
   alarm year, scores, and writes its own folder (`model.pt`,
   predictions, scores, stratified scores, learning curve, preprocessor,
   `metadata.json`, `done.json`). A hashed `run_manifest.json` (code,
   data, environment, settings) gates `--resume`: any mismatch refuses
   to resume. `completion.json` is written only after aggregation.
4. **Aggregation.** Mean scaled WIS by (model, fraction, config,
   horizon) over folds/seeds; stratified scores; episode/peak tables;
   a **cross-fitted point blend** (per-horizon tree↔KDA mean weight in
   [0,1] fitted on earlier folds only, applied to later folds — a point
   forecast, explicitly not a distribution); and the reference
   6-month-block paired bootstrap against `kda`.

## What is modified relative to the original EpiKD

`epikd_base.py` is a near-verbatim copy of `EpiKD_Experiment.py`
(26 diff lines): a header warning not to run it directly (it retains the
original ONI handling), one episode-scoring fix (onsets with no forecast
in any horizon are excluded from the denominator), a synthetic-test
adjacency fix, and the `__main__` entry replaced by a refusal message.
**All real changes live in the three new modules:**

| Modification | Where | Why it matters |
|---|---|---|
| **ONI availability clock** | `astra_data.apply_oni_clock` | Panel ONI is a centred 3-month season whose label month contains data through the *next* month — unlagged use leaks future information. Astra lags ONI by `1 + d` months, requires the operator to state the assumed publication delay `d` as a CLI argument, validates one global ONI value per month, never backfills, and records the policy in every job's metadata. |
| **Nested rolling folds + freeze masking** | `astra_data.rolling_spec`, `prepare_fold` | Replaces the single locked split as the *selection* mechanism: checkpoint, alarm cutoff and score each use a different, chronologically later year. Truncation + origin masks make leakage structurally hard rather than conventional. |
| **2023–2024 quarantined** | `astra.py` (`inspected-test` suite) | The inspected period can only be scored descriptively, with a fixed pre-chosen config and an explicit acknowledgement flag. Model selection never sees it. |
| **New head variants** | `astra_models.AstraModel` | `persistence_nb`: μ = last-observed count × exp(bounded learned correction), initialised to exactly persistence — a direct attack on peak under-prediction. `quantile`: free ordered quantiles (cumulative softplus increments) trained with a scaled pinball loss — a direct test of whether the NB tail shape causes the low-burden failure. `gru_bce`/`kda_bce`: the protocol's auxiliary-BCE controls, now requiring a positive weight and eligible labels. |
| **Training hardening** | `astra_models.fit` | Own balanced-weight variant (normalised per horizon), inner-validation WIS for checkpointing, and loud failures: non-finite loss/gradient/WIS raises instead of silently producing NaN scores. |
| **Job system + identity-gated resume** | `astra.py`, `astra_experiment.job_is_complete` | 1,467 individually resumable jobs replace one monolithic run; a stale `done.json` is deleted before any retry, and `completion.json` is removed at startup so an interrupted resume cannot inherit an old success marker. |
| **Cross-fitted blend + fold-aware aggregation** | `astra_experiment.point_blend`, `aggregate` | Blend weights are fitted only on earlier folds (no fold scores itself with its own weight). Note: the blend only uses default-config (layers 2, LR 0.001, dropout 0.1) tree/KDA predictions. |
| **Scenario runner** | `run_complete_suite.sh` | The full suite plus 9 sensitivities (spatial off/knn5, case-delay 1/2, population offset, BCE 0.1/0.3, lookback 12/36), each as a separate output tree; ONI delay is a required argument with no default. |

## What is *not* modified

The KDA/GRU/Transformer/scalar-decay blocks, tensor shapes, NB2 loss
and quantiles, feature set and spatial summaries, count scales, event
threshold rule, alarm budget rule, WIS definition, tree and naive
baselines (from the base module), and the 6-month block bootstrap
(already in the original). Checkpoints are saved with `torch.save` as
`model.pt` — **not** safetensors. Fitted tree estimators are not
persisted (predictions only). Tests live in `tests/test_astra.py`.

## Cost and limits (as designed, unmeasured on ROCm at build time)

1,467 jobs ≈ 1,368 neural fits — dominated by the tuning grid evaluated
at all 3 seeds and by every sweep being rerun per model × seed × fold.
Selection rests on 3 outer years (2019–2021, comparatively low-incidence
years), so many-configuration selection can overfit the validation
folds; the design acknowledges this in its runbook. There is no
untouched final test by construction — the inspected-test suite is a
descriptive companion, not a held-out estimate.
