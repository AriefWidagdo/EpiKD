# First run — ready checklist

Status: **package ready locally, waiting for the droplet IP.**
Everything below is prepared. When the droplet is online, the sequence is
upload → verify → one tmux command. Full detail lives in `RUNBOOK.md`;
this file is the short first-run path.

## Already done locally

- [x] Package built and validated (see `VALIDATION.md`): code compiles,
      preflight passes, synthetic all-flags run passes, real-data smoke
      passes through the orchestrator.
- [x] `epikd_experiment.py` hash matches the original EpiKD implementation.
- [x] Upload archive built next to this folder:
      `C:\Users\widag\Documents\Meta\EpiKD\EpiKDv1.1Wonder.tar.gz`
      (single file = single `scp` = fail2ban-safe).

## When the droplet is online (in order)

1. **Get the IP from the user / DigitalOcean panel.** It is not stored in
   this package and changes on every rebuild. Do not reuse an old IP
   without confirmation.
2. **SSH agent first** (passphrase keys + fail2ban rules):
   `RUNBOOK.md` Section 3, following
   `C:\Users\widag\Documents\GPU Droplet\SETUP.md` Section 2.
   Never print or copy the passphrase from `Secret.txt`.
3. **Upload (one scp, `SSH_AUTH_SOCK` exported in the same command):**
   ```bash
   export SSH_AUTH_SOCK=/tmp/h3agent/agent.sock
   scp -o BatchMode=yes \
     "C:/Users/widag/Documents/Meta/EpiKD/EpiKDv1.1Wonder.tar.gz" \
     root@<DROPLET_IP>:/root/
   ```
4. **Unpack + one-shot first run under tmux (one ssh):**
   ```bash
   cd /root && tar -xzf EpiKDv1.1Wonder.tar.gz
   tmux new-session -d -s epikd \
     "bash /root/EpiKDv1.1Wonder/first_run.sh 2>&1 | tee /root/epikd_first_run.log"
   ```
   `first_run.sh` does, in order: hash guard → container setup + ROCm
   preflight → smoke stage → smoke verification (including proof the run
   used ROCm/HIP on the MI300X) → full suite. It aborts loudly at the
   first failure and never launches the full suite on a failed smoke.
5. **Monitor** (sequential ssh only):
   `tail -f /root/epikd_first_run.log`
6. **When it finishes:** verify with `RUNBOOK.md` Section 8, download
   `outputs/` + `logs/` with Section 9, then tell the user the stage
   times/cost from `outputs/full.DONE.json` and that the idle droplet is
   still billing until they decide on teardown.

## Abort conditions (stop and report, don't improvise)

- Any `sha256sum -c` line says `FAILED`.
- Preflight says torch is not a ROCm build, or no GPU is visible.
- Smoke `split_manifest.json` does not say `ROCm/HIP` + MI300X.
- The early cost extrapolation (RUNBOOK.md Section 7) projects far beyond
  ~12 GPU-hours.
- SSH starts timing out after auth failures (fail2ban) — poll slowly,
  don't retry in a loop.
