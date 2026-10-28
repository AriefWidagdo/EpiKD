# EpiKD Sprint — a 1-hour batch that keeps the best of the Astra suite

Status: **design + backbone prepared 2026-10-28 (`sprint_batch.py`,
`SPRINT_README.md`); executor intentionally not wired until Wonder's
final `tuning.csv` exists (see SPRINT_README.md for the build steps).** Target: one MI300X (ROCm), same
frozen model config as the full suite (lookback 24, batch 256, max 100
epochs / patience 12, spatial on, NB head, float32). Nothing below speeds
the run up by shrinking the science. It speeds up by *deleting redundant
fits* and *reusing fits that already exist*.

## Budget update (operator, 2026-10-28): 5 hours, ~USD 40 initial budget

The operator can stomach **up to 5 hours** with an initial budget of
**~USD 40**. At the droplet rate of $2.59/GPU-hour, 5 hours costs
**$12.95** — time, not money, is the binding constraint, and ~$25 of the
budget stays in reserve for a second iteration or rerun jobs. The 1-hour
batch below remains the fallback. The recommended spend is the expanded
batch in this section (~3–3.5 h standalone, ~106 neural fits + trees):

| Phase | Contents (all fixed configs from Wonder tuning unless stated) | Neural fits |
|---|---|---:|
| B′. Main outer comparison | 3 outer folds × {gru, transformer, scalar_decay, kda, kda_noconv, kda_quantile, kda_persistence, gru_persistence}, seed 17 (+ naïve ×2 free, tree ×1 per fold) | 24 |
| C′. Seed robustness | All 8 neural models × seeds {42, 2026} on the most recent fold (16); claim trio {kda, scalar_decay, gru} × seeds {42, 2026} on folds 1–2 (12) | 28 |
| D′. Sample-efficiency curves | Trio × fractions {0.25, 0.5, 0.75} on the most recent fold (9; fraction 1.0 already in B′); {kda, gru} × same fractions on fold 2 (6) | 15 |
| E′. Extra outer folds | Trio + tree on two earlier outer years (outer ends 2017, 2018), seed 17 — five temporal folds for the claim-critical models | 6 |
| F′. Sensitivities (fold 3, seed 17) | {case-delay 1, case-delay 2, lookback 12, lookback 36, spatial off, spatial knn5, population offset} × {kda, scalar_decay, gru} (21); BCE {kda_bce, gru_bce} × weights {0.1, 0.3} (4) | 25 |
| G′. Winner deep-dive | Top-2 backbones from B′ (predeclared WIS rule) × {case-delay 1, lookback 36} × seeds {42, 2026} on fold 3 | 8 |
| **Total** | Plus ~13 tree fits, ~16 window builds, analytics (blend, 6-month block bootstrap, stratified/episode/peak tables) | **106** |

Estimated wall time at measured MI300X unit costs (capped fit ~55 s,
outer-fold fit ~60 s, full-window fit ~90 s, tree fit ~3 min, window
build ~1.5 min): **~3–3.5 hours (~$8–9)**. Contingency ladder if fits
run long, applied in order and logged: (1) drop G′; (2) drop E′;
(3) drop D′ fold-2 curves; (4) drop F′ lookback-12 and delay-2. Never
cut C′ for the claim trio. Cost accounting against the $40 budget:
Wonder (locked test, already running, est. 2–2.5 h ≈ $5–6.50) + this
batch (~$8–9) ≈ **$14–16 total, leaving ~$24 reserve** — enough for one
full follow-up iteration (e.g. a lookback-60 or hurdle-head variant)
without new approval.

## Why the two existing suites cost what they cost (measured, MI300X)

- Wonder full suite ≈ 90 neural fits. Live timing on 2026-10-28: the
  40-fit tuning grid alone took ~35–40 min (~55 s per capped fit; main
  fits with patience 12 run ~90 s each).
- Astra complete suite = 1,467 jobs ≈ 1,368 neural fits (~15× Wonder).
  Its cost drivers, in order: (1) tuning grid × 3 seeds, (2) every sweep
  (fractions, scenarios) rerun for every model × seed × fold, (3) nine
  sensitivity scenarios each rerunning the full model set.

## What we steal from Astra (its genuinely better ideas)

1. **Rolling outer validation as the selection evidence.** Three outer
   folds (outer years 2019, 2020, 2021; each with its own inner
   fit → inner validation → alarm-calibration years, per Astra's
   `rolling_spec`). Model claims are made on outer-validation scores,
   averaged over folds. The 2023–2024 period is **inspected** (we have
   already analysed it), so it is reported descriptively only, never
   used for selection.
2. **The ONI availability clock.** Panel ONI is a centred 3-month season
   whose label month contains data through the *following* month, so
   using it unlagged leaks up to a month of future information. Astra
   lags it by `1 + d` months with `d` an explicit operator-supplied
   publication-delay assumption. Sprint requires the operator to state
   `d` (recommended default for planning: `d = 1`) and records it in the
   run identity. This is the one deliberate deviation from the Wonder
   config, and it is a leakage fix, not a tuning choice.
3. **Challenger heads, cheaply:** `kda_quantile` (tests whether the NB
   tail shape, our diagnosed low-burden failure, is the problem) and
   `kda_persistence` (persistence-conditioned NB; tests peak
   under-prediction). Astra runs these everywhere; Sprint runs them in
   the main comparison only.
4. **Cross-fitted point blend** of the best neural model and the tree
   from outer predictions (Astra's `point_blend`) — pure post-processing,
   no extra fits, often a free accuracy gain and a good deployment story.
5. **6-month block bootstrap** on paired outer predictions (Astra)
   instead of row-wise resampling.
6. **Per-job resume + run identity** (Astra's `done.json` per job and
   hashed run manifest). A killed sprint resumes job-by-job, not
   stage-by-stage. Engineering only; no science change.

## What we cut, and why it loses nothing

| Cut | Saving | Why it is safe |
|---|---|---|
| No re-tuning in Sprint. Reuse Wonder's tuned configs (live result: gru 1-layer/LR 0.001/dropout 0.05; scalar_decay 1/0.001/0.10; kda 1/0.001/0.05; transformer 2/0.001/0.10) as fixed configs. | ~40 fits (~35 min) | Tuning on seed 17 then confirming on 3 seeds is the standard protocol (and Wonder's). Astra's grid×3-seeds triples cost to estimate the same hyperparameters. If Sprint must run standalone before Wonder finishes, use the fallback mini-grid in Phase A. |
| Seed 17 only in the main outer comparison; seeds 42/2026 only for the claim-critical trio (kda, scalar_decay, gru) on the most recent fold only. | ~28 fits | Seed robustness matters where the claim lives (does channel-wise decay beat scalar decay and a GRU?). It does not change the ranking of naïve/tree/transformer/challenger heads. |
| Fractions: only 0.25 vs 1.0, only kda vs gru, most recent fold only. | ~20 fits | Two endpoints establish the sample-efficiency slope. The 0.5/0.75 points are interpolation, purchasable later if the slope is interesting. |
| Sensitivity scenarios: winner-only. Take the best backbone from the main comparison (predeclared rule: lowest mean outer scaled WIS, horizons equally weighted) and run only case-delay 1 and lookback 36, on the most recent fold. | 7 of Astra's 9 scenarios, each a full model rerun | A sensitivity result for a losing backbone changes no decision. Delay-1 (reporting reality) and lookback-36 (the multi-annual memory hypothesis) are the two sensitivities with decision value. |
| No inspected-test refit. Reuse Wonder's locked-test outputs descriptively. | ~18 fits | Wonder already trained these exact models on the pre-2023 protocol. Sprint's outer folds are the *selection* evidence; Wonder's test table is the *descriptive* companion. Refitting duplicates it. |
| Transformer and kda_noconv run at fixed default config, no tuning, no extra seeds. | included above | They are controls/ablations. A control needs one honest run per fold, not a hyperparameter search. |

## The batch (fit budget)

Assumed unit costs on the MI300X (measured 2026-10-28): capped tuning fit
~55 s; main fit on a full window set ~90 s; main fit on an outer-fold
window set (fewer training windows) ~60 s; tree fit (24 LightGBM models)
~2–4 min on 20 CPU cores; window build per fold ~1–2 min.

| Phase | Contents | Neural fits | Est. time |
|---|---|---:|---:|
| 0. Preflight + correctness | `check_rocm.py`, 15 spec checks (as now) | — | ~3 min |
| A. (Fallback tuning — skip if Wonder configs are reused) | kda, scalar_decay, gru × 4 configs (layers {1,2} × LR {0.0003, 0.001}, dropout fixed per live evidence) on the most recent outer fold, seed 17, capped 15 epochs | 12 capped | ~11 min |
| B. Main outer comparison | 3 outer folds × {gru, transformer, scalar_decay, kda, kda_noconv, kda_quantile, kda_persistence} at fixed configs, seed 17; plus naïve ×2 (free) and tree ×1 per fold | 21 (+3 tree) | ~21 min + tree ~9 min |
| C. Seed confirmation | {kda, scalar_decay, gru} × seeds {42, 2026} × most recent fold | 6 | ~6 min |
| D. Sample-efficiency endpoints | {kda, gru} × fraction 0.25 × most recent fold (fraction 1.0 already in B) | 2 | ~2 min |
| E. Winner sensitivities | best backbone × {case-delay 1, lookback 36} × most recent fold | 2 | ~3 min |
| F. Analytics (no fits) | Stratified scoring (incl. high-burden h2/h3), cross-fitted neural+tree blend, 6-month block bootstrap vs kda, episode/peak tables | — | ~5 min |
| **Total (with Phase A)** | | **31 (+3 tree)** | **~60 min** |
| **Total (reusing Wonder tuning; skip A)** | | **19 (+3 tree)** | **~49 min** |

Contingency, predeclared (apply in this order, log every application):
1. Drop `transformer` from Phase B (−3 fits).
2. Drop Phase E lookback-36 (keep delay-1; reporting realism outranks the
   memory hypothesis for a first sprint).
3. Reduce Phase B to the two most recent outer folds.
Never cut Phase C to zero: an unseeded kda-vs-scalar comparison cannot
support the channel-wise-decay claim.


## Execution placement (hybrid, operator decision 2026-10-28)

LightGBM and the naive models never touch the GPU. Measured locally, the
complete tree-only pipeline (48 LightGBM fits plus data/window overhead)
finished in 637 s on the operator's laptop (Ryzen 5 5600H, 12 threads);
the droplet's 20 server vCores are only ~1.2-1.6x faster per tree fit,
while the droplet bills $2.59/hour with the GPU idle during CPU phases.
The neural fits are the opposite: ~5 s/epoch on the MI300X vs ~52 s on
the laptop GPU.

Therefore the batch executes **split by host, merged before scoring**:

| Work | Host | Rationale |
|---|---|---|
| All neural jobs (phases B'-G') | Droplet (ROCm) | ~10x epoch speed; the only work that needs the GPU |
| Tree jobs (every fold/fraction/scenario tree) and naive models | Operator laptop (local CPU) | CPU-only; comparable speed; zero GPU billing |
| Window builds for tree jobs | Laptop (same code + panel, hash-verified) | Deterministic; keeps droplet stage purely neural |
| Merge, stratified scoring, blend, bootstrap, export | Laptop | Cheap CPU post-processing on merged predictions |

The two sides run **concurrently** (independent given the same panel,
code and fold definitions), so wall-clock is roughly
max(droplet neural time, local tree time), not the sum. Expected effect
on the expanded batch: droplet time drops from ~3-3.5 h to ~2-2.5 h
(~$5-6.50), and total elapsed time drops similarly because the tree work
overlaps the neural work instead of serialising after it.

Merge discipline (mandatory, in this order):
1. Same `epikd_experiment.py` hash and same panel SHA-256 on both sides;
   LightGBM version recorded per job (4.7.0 on both at design time).
2. Paired-key check before any scoring: tree and neural prediction
   frames must share identical (region, target_month, horizon) keys per
   job with exactly equal `y` and `count_scale`. Any mismatch aborts
   the merge for that job. (This exact check was run by hand on the
   Wonder KDA/tree outputs on 2026-10-28 and passed on 35,364 rows.)
3. Every job records `execution_host` (droplet|local) in the run
   manifest. Mixed-host results are reported as one batch only after
   checks 1-2 pass; the split is an execution detail, never a
   selection variable.

## Outputs and how to read them

Per fold: `scores_outer.csv`, `scores_stratified.csv`,
`predictions_outer.csv` per job (Astra layout, one folder per job with
`done.json`). Aggregates: `validation_summary.csv` (mean scaled WIS by
model × horizon over folds/seeds), `validation_stratified.csv`,
`blend_crossfit_weights.csv` + `blend_crossfit_predictions.csv`,
`validation_bootstrap.csv` (6-month blocks, kda as reference),
`run_manifest.json` (code/data hashes, ONI delay assumption, configs,
library versions — including the ROCm image's pandas 3 / numpy 2.5).

Reading order for the report:
1. Outer-validation summary: does kda beat scalar_decay and gru, averaged
   over 3 folds, horizons equally weighted? (Phase C says whether that
   survives seeds.)
2. High-burden strata at horizons 2–3 (where the local analysis found
   KDA's calibration advantage).
3. `kda_quantile` vs `kda` in low-burden strata (is the NB tail the
   low-burden problem?).
4. Blend vs best single model (is the free lunch real?).
5. Phase D slope (sample-efficiency claim) and Phase E sensitivities,
   each labelled exploratory (single fold).

## Hard rules (inherited, unchanged)

- 2023–2024 is never used for selection in Sprint. Wonder's test outputs
  may be quoted alongside, labelled descriptive/inspected.
- The ONI delay `d` is stated by the operator before the run and frozen
  in the manifest. Changing `d` is a new run identity.
- Fixed configs come from Wonder's tuning output file, cited in the
  manifest. If they are absent, Phase A runs and its winners are frozen
  before Phase B starts. No config is ever chosen using outer-fold
  results (that would leak the selection folds into tuning).
- Per-job resume only with an identical run manifest (Astra's rule).

## Implementation sketch (for whoever builds this)

Reuse, do not rewrite: Wonder's `epikd_experiment.py` (training, heads
for scale-NB models, evaluation) and Astra's `astra_data.py`
(ONI clock, `rolling_spec`, `prepare_fold`), `astra_models.py`
(persistence/quantile heads, per-job `fit`), and `astra.py` (job
builder, per-job resume, aggregation, blend, bootstrap). The new code is
only: (a) a job-list builder emitting the Phase B–E job set above instead
of Astra's full Cartesian product, (b) fixed-config injection from
Wonder's `tuning.csv`, (c) the contingency ladder. Estimated build
effort: one focused editing session plus a synthetic smoke run; the
per-job machinery already exists and is tested by Astra's own tests.
