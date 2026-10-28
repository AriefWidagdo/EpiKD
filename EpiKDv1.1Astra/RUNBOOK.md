# EpiKDv1.1Astra — ROCm droplet runbook

This folder contains the code, audited panel and adjacency needed for the Astra experiment. The droplet was **not running** when this package was prepared. The ROCm image, container and GPU have not been tested for this package on the new droplet.

**Do not start the complete suite until the operator confirms the ONI delay assumption and the compute budget.** The complete suite schedules **1,467 jobs**, each with up to 100 epochs where applicable. Its runtime and cost on the MI300X are not yet measured. The full suite can consume substantial GPU time and disk space.

## 1. Scientific contract

- The panel ends in December 2024. The 2023–2024 test period was already inspected. It is **not** an untouched final test.
- The main suite selects experiments with earlier rolling validation. It does not score 2023–2024. Results used to select models are validation results, not independent test estimates.
- The ONI source labels a centered 3-month season by its middle month. A season labelled `m` ends in `m+1`. At month-end issue `t`, this runner uses the value labelled `t-(1+d)`, where `d` is the explicitly supplied assumed publication delay **after the season ends**. Missing earlier values stay missing. No future backfill is used.
- The supplied CSV contains neither historical publication timestamps nor historical ONI vintages. The example `d=1` below is an **assumption**, not a measured release schedule and not proof that every value was available at the time. If the operator cannot accept it, stop and obtain a documented assumption or release/vintage data before running.
- Cases, weather, population and climate are retrospective final-data snapshots. Case delays of 0, 1 and 2 months are assumptions. Apart from the ONI rule, monthly climate is assumed available at month-end. A lag does not recreate historical revisions. The geography is reconstructed on modern district boundaries; it is not a historical boundary-vintage reconstruction. The original audit report describes the data build; it does not establish these availability assumptions.
- The quantile head produces ordered quantiles, not a mean or outbreak probability. Its mean, NB likelihood, event probability, alarm and peak-mean metrics are intentionally unavailable. Do not interpret a missing metric as zero.
- Sample-efficiency thresholds are fitted separately within each training fraction. Alarm metrics across fractions can refer to different outbreak definitions. The code does not use a full-history threshold as if it were available to shorter-history conditions.

## 2. What the complete suite runs

`run_complete_suite.sh` executes these stages sequentially. It stops at the first failure.

1. **Main validation — 828 jobs.** The 11 models are last-observation naive, seasonal naive, tree, GRU, Transformer, scalar decay, KDA, KDA without short convolution, GRU with persistence correction, KDA with persistence correction, and KDA with a quantile head. Neural main runs use seeds 17, 42 and 2026. Up to 100 epochs and patience 12 apply. The stability grid tests learning rates 0.0003/0.001, 1/2 layers and dropout 0.05/0.10 for all 8 main neural variants. The history sweep uses the most recent 25%, 50%, 75% and 100% of the permitted fitting period for every main model. Duplicate configurations are not rerun.
2. **Spatial controls — 162 jobs.** Baseline configurations use spatial features off and a 5-nearest-neighbor graph. The main run uses the supplied shared-border graph.
3. **Case-delay controls — 162 jobs.** Baseline configurations use assumed case reporting delays of 1 and 2 months. The main run uses 0.
4. **Population-offset control — 81 jobs.** Scale-NB heads use the origin-known population offset where available. Persistence and quantile heads are unchanged. Missing populations fall back to the training count scale.
5. **Auxiliary event-head controls — 72 jobs.** `kda`, `gru`, `kda_bce` and `gru_bce` run with BCE weights 0.1 and 0.3. NB event probabilities and auxiliary classifier probabilities are saved separately.
6. **Lookback controls — 162 jobs.** Baseline configurations use 12 and 36 months. The main run uses 24.

The control stages use baseline hyperparameters; they do not repeat the full tuning and history grid under every control. Their outputs live in separate directories. To see the exact commands and counts without training, use the `--plan` command in section 5.

### Rolling protocol

For this panel, outer validation years are 2019, 2020 and 2021. For the 2019 fold, the model fits through 2016, selects its checkpoint on 2017, freezes alarm cutoffs on 2018, then scores 2019. Later folds advance each boundary by 1 year. Preprocessors, district scales, thresholds and model weights are fitted again for each fold and history fraction.

Alarm-calibration forecasts must originate after the checkpoint is selected. Outer forecasts must originate after the alarm period ends. This removes the first 1 or 2 target months for longer horizons at each boundary. It prevents the runner from using a cutoff before that cutoff could have been fitted. With a case delay `d`, the last `d` target months of inner validation and alarm calibration are also excluded, because their labels are not available at the respective freeze dates.

The persistence head starts at `max(last_available_count, 0.1)` and learns a log correction. Its correction is bounded to `[-15, 15]` before exponentiation for numerical safety. The same head is tested on GRU and KDA. The quantile head uses 7 nonnegative ordered quantiles and scaled pinball loss. Training weights give equal weight to each represented horizon, then each represented district within that horizon. Neural parameter counts are recorded per job; do not assume exact parameter matching across depths or heads.

The point blend averages KDA means over seeds, then fits a separate tree–KDA weight per horizon using **earlier** outer folds only. It uses the reference KDA head and default hyperparameters, not a validation-selected variant. Fold 1 has no earlier fold and has no blend score. Blend output contains point forecasts only; it does not invent a distribution or average NB parameters.

## 3. Files

- `astra.py` — suite planning, validation runner, resume and aggregation.
- `astra_data.py` — ONI availability and chronological folds.
- `astra_models.py` — reference encoders with NB, persistence and quantile heads.
- `astra_experiment.py` — per-job predictions, calibration, scores and point blend.
- `epikd_base.py` — copied reference support code. **Do not run it directly.** It retains the original uncorrected ONI pipeline and now refuses direct execution.
- `check_rocm.py` — strict ROCm and GPU preflight.
- `Dockerfile`, `requirements-rocm.txt`, `run_rocm.sh` — isolated ROCm environment.
- `run_complete_suite.sh` — main suite plus the controls in section 2.
- `tests/test_astra.py` — CPU regression tests.
- `data/` — the panel, adjacency, static geodata and source audit records.
- `SHA256SUMS.txt` — file hashes for checking transfer integrity.

## 4. After the operator starts the droplet

The historical droplet notes describe an AMD MI300X VF, Ubuntu 24.04 and this cached image:

`rocm/pytorch:rocm7.14_ubuntu24.04_py3.12_pytorch_release_2.12.0`

The notes say the DigitalOcean PyTorch preinstall was a **container image**, not a host Python environment. These are previous observations, not a live check. The IP changes when a droplet is rebuilt. Do not use an IP from an old handoff.

### 4.1 Upload from Windows PowerShell

Get the current IP from the operator. Use the configured encrypted SSH key and an interactive SSH agent. Do not copy a private key or passphrase into this package, a command line, a log or the droplet. Do not repeatedly try different keys: the earlier droplet used fail2ban.

```powershell
cd "$env:USERPROFILE\Documents\Meta\EpiKD"
$IP = Read-Host 'Current droplet IPv4'
# Load the operator-approved encrypted SSH key into the local agent if needed.
# ssh-add "$env:USERPROFILE\.ssh\gpu_key"
ssh "root@$IP" 'test ! -e /root/EpiKDv1.1Astra && echo destination_available'
if ($LASTEXITCODE -ne 0) { throw 'Destination exists or SSH failed. Stop.' }
scp -r ".\EpiKDv1.1Astra" "root@${IP}:/root/"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed. Stop.' }
ssh "root@$IP"
```

If the destination already exists, stop. Select a new destination or inspect it with the operator. Do not merge a new package into old results.

### 4.2 Verify the host and upload

On the droplet:

```bash
cd /root/EpiKDv1.1Astra
sha256sum -c SHA256SUMS.txt
ls -l /dev/kfd /dev/dri
docker --version
df -h /root/EpiKDv1.1Astra
docker image inspect rocm/pytorch:rocm7.14_ubuntu24.04_py3.12_pytorch_release_2.12.0 >/dev/null \
  && echo 'recorded ROCm base image is cached' \
  || echo 'base image is not cached; Docker build may need a large pull'
```

Stop if a hash fails, a GPU device is absent, or storage is insufficient. The full suite writes per-job predictions, checkpoints and metadata. Do not assume a 5 TB scratch volume is attached or mounted. Do not format, mount, remove or alter a disk without the operator's instruction. The project directory is bind-mounted into each container; copy the results off the droplet before its storage is destroyed.

### 4.3 Build and check the isolated image

```bash
docker build -t epikd-astra:1.1 .
bash run_rocm.sh python check_rocm.py
bash run_rocm.sh python -m unittest discover -s tests -v
```

The image installs the pinned non-torch packages. It does **not** pip-install PyTorch. The build checks that the base torch reports a HIP version. The runtime preflight checks `torch.version.hip`, GPU visibility and a finite float32 forward/backward operation. PyTorch uses the name `cuda` for ROCm devices.

The wrapper uses `/dev/kfd`, `/dev/dri`, the video group, host IPC and the recorded higher file limit. It publishes no network ports. It does not use or delete the unrelated `comfy` container. The preflight rejects an `expandable_segments` allocator setting, which the earlier droplet notes reported as problematic on that stack.

If this fails, stop and inspect the error. Do not install a CUDA or CPU torch wheel into the ROCm image. Do not bypass the check for a production run. `--allow-local` is only for local CPU/CUDA development.

## 5. Smoke, plan and full run

The following examples use an **assumed** ONI delay of 1 month after season-end. Replace `1` with the operator-approved assumption. Keep it identical across comparisons.

### 5.1 Real-data smoke test

```bash
bash run_rocm.sh python -u astra.py --suite smoke \
  --oni-publication-delay-months 1 \
  --output-dir outputs/smoke_oni1
```

This tests all 11 main models on the 2021 outer validation fold. It uses 1 seed, 1 epoch and capped windows. It is a path check, **not** a performance result. Confirm `PREFLIGHT PASS` and `SUITE COMPLETE`. Confirm `outputs/smoke_oni1/completion.json` exists. If it fails, inspect the error before starting the long run.

### 5.2 Preview every complete-suite stage

```bash
bash run_complete_suite.sh --oni-publication-delay-months 1 \
  --output-root outputs/run01 --plan
```

This starts short-lived containers to print the plans. It does not train or create run outputs. The default complete plan totals 1,467 jobs. It excludes the inspected 2023–2024 test.

### 5.3 Run in tmux after budget approval

```bash
mkdir -p logs
tmux new-session -d -s epikd-astra \
  'cd /root/EpiKDv1.1Astra; bash run_complete_suite.sh --oni-publication-delay-months 1 --output-root outputs/run01 >logs/run01.log 2>&1; code=$?; printf "%s\n" "$code" >logs/run01.exit; exit "$code"'
tmux attach -t epikd-astra
```

Detach with `Ctrl-B`, then `D`. In another SSH session:

```bash
tail -f /root/EpiKDv1.1Astra/logs/run01.log
# After the session ends, 0 means the complete shell script succeeded:
test -f /root/EpiKDv1.1Astra/logs/run01.exit && tail -1 /root/EpiKDv1.1Astra/logs/run01.exit
```

Check `completion.json` in every stage directory as well as the process exit code. A missing exit file or completion marker is not success. GPU provisioning and idle time can also incur charges; use the operator's current billing information rather than assuming an old rate.

To run **only the 828-job main validation suite** instead of the complete control suite:

```bash
bash run_rocm.sh python -u astra.py --suite full \
  --oni-publication-delay-months 1 --output-dir outputs/main_only
```

### 5.4 Resume after interruption

Use the same package, image, GPU, ONI assumption, options and output root:

```bash
bash run_complete_suite.sh --oni-publication-delay-months 1 \
  --output-root outputs/run01 --resume
```

Each job writes a completion marker only after its artifacts are saved. The marker includes their SHA-256 hashes. Completed, intact jobs are skipped; an interrupted or altered job restarts from the beginning. The run manifest includes hashes and environment/settings. Resume refuses a changed identity. It does not restore an optimizer in the middle of an epoch. Use a new output root after changing code, data, environment or assumptions.

## 6. Optional descriptive comparison on the inspected test

Only after locking the validation choices, an operator can request a descriptive rerun of the original tree and fixed KDA configuration. This uses 2021 for checkpoint selection, 2022 for alarm calibration and 2023–2024 for scoring. The scores remain **inspected-test results**, not a new independent test. Do not select models or hyperparameters from them.

```bash
bash run_rocm.sh python -u astra.py --suite inspected-test \
  --acknowledge-inspected-test \
  --oni-publication-delay-months 1 \
  --output-dir outputs/inspected_tree_kda_oni1
```

The default is tree and KDA with fixed reference hyperparameters. It does not automatically transfer the validation winner or tune on the test. A model subset can be supplied with `--models`. To apply a configuration already selected on validation, also specify `--fixed-layers`, `--fixed-lr`, `--fixed-dropout` and `--fixed-fraction`. The choices are the values listed in section 2. Record the fixed choices before this command. The suite refuses to run without the explicit acknowledgement. A genuinely independent final assessment needs new, uninspected data and a separately fixed protocol.

## 7. Outputs and interpretation

Each stage contains `run_manifest.json`, `completion.json` and `jobs/`. Each completed job contains its split and ONI policy in `metadata.json`, calibration and outer predictions, scores, stratified scores, event/peak diagnostics, training curves, fitted preprocessor and, for neural models, `model.pt`. Tree predictions and crossing rates are saved, but fitted tree estimators are not persisted.

`validation_summary.csv` contains scaled WIS by model, fraction, layer count, learning rate, dropout and horizon, averaged over the completed fold/seed scores. Compare the 3 horizons with equal weight. Use the paired validation predictions and the 6-month-block `validation_bootstrap.csv` as descriptive diagnostics. Selection across many configurations and only 3 validation years limits the strength of these estimates.

`blend_crossfit_weights.csv` and `blend_crossfit_predictions.csv` contain the point-only earlier-fold blend. No blend weights are fitted on the inspected test. `validation_episodes.csv` counts only uncensored onsets with at least one available forecast. `validation_peaks.csv` requires all 3 observed targets and predicted means. Burden cutoffs use one training-period scale per training district.

Inspect `metadata.json` and the prediction rows before reporting results. Never call a smoke score a benchmark or a selected validation score an independent test.

## 8. Checks completed before handoff

Local checks used Windows Python 3.13 and the CPU path of the installed PyTorch. All 20 regression tests passed. A reduced real-data smoke run produced scores for all 11 main models and all 3 horizons. It used 1 epoch, capped windows and a 2-month case-delay assumption. A separate real-data check covered the earliest fold, the 25% history fraction and a nondefault quantile configuration. Synthetic checks covered the other controls, fixed inspected-period configuration, all 3 folds and 4 fractions, and hash-checked resume. The copied data files matched the original files by SHA-256. The pinned LightGBM and scikit-learn versions also passed a local isolated smoke test.

These checks do not measure model performance. They did not execute the 1,467-job suite, build the Docker image, or test ROCm/MI300X. The droplet preflight and real-data smoke in sections 4–5 remain required.

## 9. Retrieve results before destroying the droplet

From Windows PowerShell, using the current IP:

```powershell
$IP = Read-Host 'Current droplet IPv4'
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$dest = Join-Path "$env:USERPROFILE\Documents\Meta\EpiKD" "EpiKDv1.1Astra-results-$stamp"
New-Item -ItemType Directory -Path $dest -ErrorAction Stop | Out-Null
scp -r "root@${IP}:/root/EpiKDv1.1Astra/outputs" "$dest"
if ($LASTEXITCODE -ne 0) { throw 'Output download failed. Do not destroy the droplet.' }
scp -r "root@${IP}:/root/EpiKDv1.1Astra/logs" "$dest"
if ($LASTEXITCODE -ne 0) { throw 'Log download failed. Do not destroy the droplet.' }
```

Verify the retrieved files and completion markers. Only the operator decides when to stop or destroy paid resources. No startup, deployment or teardown is performed by this package.
