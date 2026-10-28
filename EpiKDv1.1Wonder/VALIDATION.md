# Validation record — what was checked before handover

Date: 2026-10-28. Validation machine: local Windows laptop
(NVIDIA RTX 3050 Ti, torch 2.11.0+cu128). **This is not the droplet.**
Local runs used `--allow-non-rocm` where noted, which deliberately bypasses
the ROCm-build assertion so the code paths could be exercised. The droplet
smoke stage (RUNBOOK.md Section 6) is still required to prove the ROCm path.

## Checks performed

1. **Copy fidelity.** `epikd_experiment.py` in this package is byte-identical
   to the original `C:\Users\widag\Documents\Meta\EpiKD\EpiKD_Experiment.py`:
   sha256 `4ff777d5ff31b5aa1191d88377825e3121894493107ebb25a5977f167c080c73`
   for both. The panel CSV hash
   (`e4adc207ceca077564db521fb29ef024f125fcbe00c9184978cf156d591df280`)
   matches the `data_sha256` recorded in the original runs'
   `split_manifest.json`.

2. **Compilation.** `python -m py_compile` passes for `epikd_experiment.py`,
   `check_rocm.py`, and `run_full_suite.py`.

3. **Preflight checker.** `python check_rocm.py --allow-non-rocm` passes
   end to end locally: allocator guard, torch build report, GPU matmul +
   backward finiteness, numpy/pandas/scipy/lightgbm/matplotlib imports,
   panel columns, adjacency (`W` 514×514, 514 codes). Without
   `--allow-non-rocm` it correctly refuses the local CUDA torch.

4. **Orchestrator dry run.** `python run_full_suite.py --dry-run` prints the
   exact smoke and full commands:
   - smoke: `--preset pilot --mode real --spatial on
     --models last_obs_naive,kda --epochs 2`
   - full: `--preset full --spatial on --run-tuning --run-rolling
     --run-sample-efficiency`

5. **All-flags synthetic run** (exercises the code paths that were never run
   in the original local experiments — tuning grid, rolling validation,
   sample efficiency):
   `python epikd_experiment.py --mode synthetic --preset pilot --spatial on
   --models last_obs_naive,kda --epochs 2 --run-tuning --run-rolling
   --run-sample-efficiency` → **exit 0 in ~71 s**, correctness tests pass,
   and `tuning.csv`, `rolling_validation.csv`, `sample_efficiency.csv`, and
   `bootstrap_comparisons.csv` are all non-empty with sensible rows.
   (Local validation outputs were deleted afterwards to keep this package
   clean; the full log was inspected before deletion.)

6. **Real-data smoke through the orchestrator.**
   `python run_full_suite.py --stage smoke --allow-non-rocm` → **exit 0 in
   ~89 s**: preflight pass, correctness tests pass, naive + KDA (2 epochs)
   trained on the real audited panel, `outputs/00_smoke/scores_test.csv`
   populated for horizons 1–3, `outputs/smoke.DONE.json` written.
   (These local outputs/markers were also deleted; the droplet assistant
   regenerates them in the smoke stage.)

## Not validated locally (droplet must prove)

- ROCm/HIP torch path on the MI300X (preflight + smoke on the droplet).
- Full-suite wall time and cost on the MI300X (RUNBOOK.md Section 7 gives
  the extrapolation method; the 4–12 h planning range is an estimate).
- Any behaviour specific to the `rocm/pytorch:rocm7.14...2.12.0` image's
  bundled numpy/pandas versions (the container installs
  `requirements-rocm.txt`; preflight reports the resolved versions).

## Known package decisions

- `data/dengue_climate_features_21y.csv` (the legacy fallback panel) was
  deliberately **not** copied: the default data path resolves to
  `data/epikd_monthly_panel_21y.csv`, which is included and hash-checked.
- Local smoke/synthetic outputs were removed so that every file in
  `outputs/` on the droplet is unambiguously from the droplet run.

7. **First-run packaging pass (2026-10-28, after the move to
   `Meta/EpiKD/EpiKDv1.1Wonder`).** Added `first_run.sh` (droplet one-shot:
   hash guard, container setup, smoke, smoke verification, full suite) and
   `FIRST_RUN.md`. `bash -n` passes for `first_run.sh` and
   `setup_epikd_container.sh`. The upload archive
   `../EpiKDv1.1Wonder.tar.gz` was built, extracted into a clean temp
   directory, and the extracted copy passes `sha256sum -c`, `py_compile`,
   and the orchestrator `--dry-run`. The archive deliberately excludes
   `outputs/*` and `logs/*` contents so droplet results are unambiguous.

8. **Droplet smoke failure and fix (2026-10-28).** The first droplet smoke
   run failed immediately: the ROCm image does not ship `scikit-learn`,
   which `epikd_experiment.py` requires (`check_dependencies` demands
   numpy/pandas/scipy/sklearn), and `requirements-rocm.txt` had omitted it
   (the local validation machine had it installed, so local checks passed).
   Fix: `scikit-learn>=1.3` added to `requirements-rocm.txt`, and the
   preflight checker now also verifies `sklearn` so this class of miss
   fails before training. The ROCm preflight itself passed on the droplet
   (torch 2.12.0+rocm7.14.0, MI300X visible) before the failure.
