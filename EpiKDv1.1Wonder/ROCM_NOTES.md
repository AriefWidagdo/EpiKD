# ROCm notes — new information from the first droplet run (2026-10-28)

Read this alongside `RUNBOOK.md`. Everything here was learned live on the
first EpiKD run and is **not** in the parent `GPU Droplet` docs
(`HANDOFF.md` / `SETUP.md` / `Log.md`), because that project ran ComfyUI,
not a PyTorch training pipeline. Dated facts may go stale on a rebuild —
the IP and the preinstalled image already differ from the old records.

## The droplet as provisioned (2026-10-28)

- Public IP at creation: `165.245.130.63`. **It will change on rebuild.**
  Never treat this as a permanent address.
- Ubuntu 24.04.5, Docker 29.8.2, 20 cores, 235 GiB RAM, 697 GB root disk.
- The droplet came up with a **different, newer ROCm image already cached**:
  `rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0`
  (37.2 GB), plus a pre-existing running container named `rocm` from the
  PyTorch preinstall. That container is **not ours — do not stop or reuse
  it for EpiKD.**
- This package pins the older verified image
  `rocm/pytorch:rocm7.14_ubuntu24.04_py3.12_pytorch_release_2.12.0`
  (torch `2.12.0+rocm7.14.0`). It was **not** cached; the first
  `first_run.sh` pulled and extracted it, then installed deps and passed
  preflight — roughly 5–6 minutes from launch to smoke start. The pinned
  image works correctly on this droplet. Do not casually switch the suite
  to the host's torch 2.14 image mid-project: the environment manifest,
  and potentially small numerical details, would change between runs.

## Inside the pinned ROCm image (measured)

- Python is `/opt/venv/bin/python3` (Python 3.12.3) — a venv inside the
  image, not the system python.
- Library versions are much newer than the local Windows laptop the
  package was validated on:

  | Package | Droplet (ROCm image + requirements) | Local validation laptop |
  |---|---|---|
  | torch | 2.12.0+rocm7.14.0 | 2.11.0+cu128 |
  | numpy | 2.5.1 | 2.1.3 |
  | pandas | **3.0.3** | 2.3.1 |
  | scipy | 1.18.1 | 1.15.3 |
  | scikit-learn | 1.9.1 (pip-installed by us) | (present locally) |
  | lightgbm | 4.7.0 | 4.7.0 |
  | matplotlib | 3.11.0 | 3.10.0 |

  The experiment runs under pandas 3 without code changes (smoke and
  tuning confirmed). Still, expect the run manifest to show these versions
  and do not be surprised by trivial numerical differences versus local
  laptop runs. `pip list` inside the image also shows many
  `amd-torch-device-gfx*` stub packages — that is normal ROCm packaging
  noise, not something we installed.

- **The image does not ship `scikit-learn`, and the experiment hard-requires
  it** (`check_dependencies` demands numpy/pandas/scipy/sklearn; the tree
  fallback and average-precision metric import it). This killed the first
  smoke run in under a minute. Fixed by adding `scikit-learn>=1.3` to
  `requirements-rocm.txt` and to the preflight checker. Lesson: the ROCm
  image's bundled scientific stack is *not* a superset of a typical local
  Anaconda/pip environment — a dependency that "obviously exists" locally
  may be absent here.

## GPU reporting quirks

- The GPU appears through the CUDA API: `device=cuda`, name
  `AMD Instinct MI300X VF`, `torch.version.hip = 7.14.60850`,
  backend logged as `ROCm/HIP`. All correct — AMD hardware, CUDA names.
- `torch.cuda.get_device_properties(0).total_memory` = 205,822,885,888
  bytes. The experiment log prints `gpu_memory_gb=205.8` (SI gigabytes);
  the parent docs quote **191.7 GiB**. Same memory, different units.
  Do not report this as a discrepancy or a different GPU.
- `rocm-smi` works on the **host** (`rocm-smi --showuse`,
  `--showmeminfo vram`). You do not need it inside the container.

## Monitoring a run (the important operational lesson)

- **Python stdout is block-buffered when redirected to a file.** Per-epoch
  lines (`model=... epoch=N val_scaled_wis=...`) appear in bursts of a
  hundred or more at once, while stderr warnings appear immediately. Two
  consequences:
  - Early in the run the log may show transformer-construction warnings
    before any GRU epoch lines, even though the GRU trains first. Log
    *order between stdout and stderr is not a reliable timeline.*
  - "No epoch lines yet" does **not** mean the run is hung. Judge
    liveness by `docker stats epikd` (we observed ~300% CPU — the
    24-step Python recurrence is partly CPU-bound feeding the GPU),
    `rocm-smi --showuse` (100% GPU use observed), the log file's size
    growth, and process elapsed time.
- If a `first_run.sh` tmux session's command fails, the tmux server may
  exit entirely (`no server running on /tmp/tmux-0/default`). That is
  expected after a failed/finished command — the `tee` log file is the
  record, not the tmux session.
- First-ever SSH contact with a freshly created droplet can fail with a
  host-key error and then a connection timeout while the droplet is still
  provisioning. One slow poll (`sleep 25`, single attempt) succeeded.
  Follow the fail2ban discipline in `RUNBOOK.md` Section 3: never retry
  in a tight loop.

## What did not change

- `expandable_segments` is absent by default in this image and must stay
  absent (preflight enforces it).
- No `PYTORCH_*_ALLOC_CONF` needed to be set for the training to allocate
  and run correctly at batch 256 on the MI300X.
- The harmless warning `enable_nested_tensor is True, but
  self.use_nested_tensor is False because encoder_layer.norm_first was
  True` comes from the experiment's Transformer factory on this torch
  version. It does not affect the run.
