# Sprint backbone — status and the post-Wonder build steps

## What exists now (prepared 2026-10-28, while Wonder runs)

- `SPRINT_DESIGN.md` — the design: 1-hour fallback batch and the expanded
  ~5-hour batch (phases B′–G′) approved against a ~$40 initial budget.
- `sprint_batch.py` — the **backbone only**:
  - Loads fixed configs from a Wonder-style `tuning.csv` (best per family
    by `best_val_scaled_wis`), with challenger-head inheritance
    (quantile/persistence/BCE heads take their base backbone's config).
  - Builds the deduplicated Phase B′–G′ job list (`Job` records carry
    phase, model, seed, fold, fraction, config, and scenario overrides:
    case delay, lookback, spatial mode, population offset, BCE weight).
  - Prints a fit/time/cost plan from measured MI300X unit costs and can
    write the job list as JSON for the future executor.
  - `--execute` **refuses to run, by design.** No training loop exists in
    this file and none should be improvised here.

Verified: `sprint_batch.py --plan` (fallback configs), `--plan
--use-live-tuning-snapshot`, and `--plan --winners kda,gru` all produce
the design counts (98 neural jobs without winners; **106 with Phase G′**).

## Why the executor waits for Wonder

The batch's whole discipline is "no second-guessing": fixed configs come
from Wonder's **finished** `outputs/10_full_suite/tuning.csv`, not from
the partial log snapshot and not from outer-fold results. Wonder also
supplies the descriptive locked-test outputs the batch deliberately does
not refit. Building the executor before those exist invites exactly the
config-shopping the design forbids.

## Build steps once Wonder completes (for the implementing assistant)

1. Confirm Wonder is complete: `outputs/full.DONE.json` exists and the
   Section-8 checks in `RUNBOOK.md` pass (tuning/rolling/sample/bootstrap
   tables non-empty; 54 score rows).
2. Dry-plan against the real configs:
   `python3 sprint_batch.py --plan --tuning-csv outputs/10_full_suite/tuning.csv`
   and compare the printed configs against `tuning.csv` by eye.
3. Execute split by host (see SPRINT_DESIGN.md, Execution placement):
   neural jobs on the droplet via Astra's machinery; tree and naive jobs
   locally with the same code/panel (record `execution_host` and the
   LightGBM version per job). The two sides may run concurrently.
   Before any scoring, run the paired-key merge check (identical
   region/target/horizon keys, equal `y` and `count_scale` per job);
   abort the merge for any job that fails it.
4. Run Phase B′ only, through Astra's machinery
   (`EpiKDv1.1Astra/astra_data.py`: ONI clock with the operator-stated
   delay `d`, `prepare_fold`; `astra_experiment.run_job` for per-job
   training + `done.json` resume), consuming jobs from
   `sprint_batch.build_jobs`. Record the ONI delay in the run manifest.
   State `d` explicitly — recommended planning default is 1, but the
   operator confirms it before launch.
5. Pick the top-2 backbones from the Phase B′ outer summary (predeclared
   rule: lowest mean scaled WIS, horizons equally weighted). Only then
   generate Phase G′ jobs (`--winners <a>,<b>`) and run phases C′–G′.
6. Aggregate with Astra's approach (outer summary, stratified tables,
   cross-fitted neural+tree blend, 6-month block bootstrap vs kda) and
   apply the contingency ladder in `SPRINT_DESIGN.md` if wall time
   projects past ~4 hours mid-batch: drop G′, then E′, then D′ fold-2,
   then F′ lookback-12/delay-2. Never cut the claim trio's seeds.
7. Report outer-validation results as the selection evidence and quote
   Wonder's 2023–2024 test table alongside, labelled descriptive.

## Hard boundaries for the implementer

- Do not edit `epikd_experiment.py` (hash-guarded reference code).
- Do not choose any config, winner, or scenario using 2023–2024 results.
- Do not merge sprint outputs into `outputs/10_full_suite/`; use a new
  output root (e.g. `outputs/20_sprint/`).
- The droplet bills $2.59/hour while it exists, including idle time
  between Wonder finishing and the sprint launching. If the sprint build
  will take a while, say so and let the user decide about teardown —
  the sprint's per-job resume design makes a later relaunch cheap.
