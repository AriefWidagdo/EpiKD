# EpiKD v1.1 Wonder — full-suite package for the MI300X ROCm droplet

This folder is a self-contained, upload-ready package for running the
**full EpiKD experiment suite** (naive + tree + GRU / Transformer /
scalar-decay / KDA / KDA-no-conv, seeds 17/42/2026, tuning grid, rolling
validation, sample-efficiency runs, locked 2023–2024 test) on the
DigitalOcean AMD MI300X GPU droplet under ROCm.

**For the first droplet run, start with `FIRST_RUN.md`** (short path; it
defers to `RUNBOOK.md` for detail). The droplet IP is not stored in this
package and changes on every rebuild — see `RUNBOOK.md` Sections 2–3 and
`ROCM_NOTES.md` for what the provisioned droplet actually looked like on
2026-10-28.

Quick map:

| File | Role |
|---|---|
| `FIRST_RUN.md` | Ready checklist for the first run once the droplet IP exists |
| `RUNBOOK.md` | Authoritative how-to for the droplet run |
| `ROCM_NOTES.md` | ROCm-specific lessons from the first live droplet run (image versions, pandas 3, sklearn gap, log buffering) |
| `EpiKD.txt` | Frozen scientific protocol |
| `epikd_experiment.py` | Reference implementation (byte-identical copy of the original; see `SHA256SUMS.txt`) |
| `check_rocm.py` | ROCm/GPU/deps/data preflight — must pass before training |
| `run_full_suite.py` | Staged orchestrator: preflight, smoke, full, with resume markers |
| `setup_epikd_container.sh` | Creates the separate `epikd` Docker container from the verified ROCm image |
| `first_run.sh` | Droplet-side one-shot: hash guard, container, smoke, verify, full suite (run under tmux) |
| `requirements-rocm.txt` | Non-torch deps only (torch comes from the ROCm image) |
| `data/` | Audited 21-year panel (514 districts × 252 months), adjacency, provenance |
| `VALIDATION.md` | What was validated locally on Windows/CUDA before handover, plus the first droplet smoke failure and fix |
