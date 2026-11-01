# VectorDock capture: assistant handoff

VectorDock is a hackathon prototype for photographing mosquito traps and counting objects with the existing SAM3 service. The phone app, API, database and counter are connected. The current test uses the `BUCK1` QR label; it is not a registered field deployment.

This is a snapshot from 2026-11-01. Check the current repository and service state before making changes. The user prefers direct action and short, plain explanations.

## Start here

- App: https://vectordock-capture.pages.dev
- Sign-in username: `operator`. The user chose the password privately. Do not ask them to post it or attempt to recover it from a secret.
- Test trap: `BUCK1`, marked `is_test_fixture=True`, with a test-only deployment at `TEST-PLACEHOLDER`.
- Ready-to-select test sample: `HACKATHON-CARD`, an adult-card fixture with unknown exposure.
- Photo uploads and SAM3 counting were enabled in the deployed app. Each submitted photo can trigger a GPU job.
- The last live end-to-end check uploaded a synthetic image of the printed QR label. SAM3 completed the job and returned a candidate and annotation. The test did not contain a real mosquito photo.

To use the test: sign in, select **Photograph first**, take or upload one photo that includes the collection surface and `BUCK1` QR, confirm the trap, select `HACKATHON-CARD`, then select **Photograph selected sample** and **Confirm and upload**. The retained photo follows the user through sample selection. **Take picture** asks a supported phone browser for the rear camera; **Upload photo** opens a file picker. Some browsers may offer a different choice.

The printed `BUCK1` label also contains location and date text. Those values are snapshots, not verified field facts. Do not turn the test fixture into a field observation or infer an installation time or location from the label.

## System map

```text
Phone browser
  -> Cloudflare Pages and its same-origin /api relay
  -> Modal CPU capture API
  -> Neon PostgreSQL metadata + dedicated Modal capture Volume
  -> existing SAM3 Modal GPU counter
  -> candidate count and annotation -> human review
```

- `web/` contains the mobile page, local QR decoding and Cloudflare relay. See [web/README.md](web/README.md).
- `backend/` contains the FastAPI app, authentication, registry, image storage, job recovery and review. See [backend/README.md](backend/README.md) and [backend/openapi.json](backend/openapi.json).
- [../qr-labels/README.md](../qr-labels/README.md) describes the separate local label maker. Printing a label does not register a trap. Its local server was last available at http://127.0.0.1:8788/.
- [../PHONE_CAPTURE_SPEC.md](../PHONE_CAPTURE_SPEC.md) describes the identities and workflow. The fixed-camera designs remain reference material, not the selected phone-first setup.
- [../../SAM3/modal_counter.py](../../SAM3/modal_counter.py) defines the existing counter. The capture app calls `epikd-sam3-counter` / `ObjectCounter.count` with a retained Modal call ID. It does not redeploy the counter or move the checkpoint.

The broader project aims to use accepted trap measurements with EpiKD district forecasts and a decision-support game. The capture app does not add trap inputs to the existing trained forecast models. That integration is separate work.

## Current hosted resources

These resources already exist. Do not create duplicates or change them merely to get started.

- Cloudflare Pages: Direct Upload project `vectordock-capture`, production branch `main`. The production relay is configured; the preview relay is not.
- Modal environment `main`: CPU app `vectordock-capture`, dedicated capture Volume `vectordock-capture`, and runtime Secret `vectordock-capture-secrets`.
- Modal GPU app `epikd-sam3-counter`: reuses the read-only `sam3-checkpoint` Volume and writes its own results to `sam3-outputs/counter-tests/`.
- Neon Free: project `vectordock-capture`, project ID `delicate-fire-60377597`, Singapore region, PostgreSQL 17, database `vectordock`, role `vectordock_owner`.
- Last configured flags: `CAPTURE_MODAL_ENABLED=1` and `CAPTURE_ALLOW_LEGACY_COUNTER_ARCHIVE=1`. These are deployment settings, not proof that a later request will succeed.

Keep database URLs, passwords, relay tokens and Modal credentials out of chat, logs, files and client-side code. Do not rerun first-admin setup or reset the existing account without authorization. Do not redeploy or modify the existing SAM3 service, checkpoint or unrelated output data.

The user requested six months of retention. There is no automatic deletion. The capture Volume and the SAM3 archive each contain a copy of a live-count image/result; manual deletion must address both. No specific deletion owner was named. Never delete unrelated `sam3-outputs/counter-tests/` data.

## How records work

- A QR identifies the container, not the operator, sample or verified location. A signed-in operator needs access to the trap.
- `trap_id` identifies the housing; `deployment_id` identifies a placement; `sample_id` identifies a card or strip; `image_id` and `upload_id` identify a photo and upload. Keep these identities distinct.
- Adult cards and egg strips are separate sample types. Retakes belong to the same sample and are not summed. An upload retry uses the same idempotency key for the same photo.
- Original JPEG/PNG files are limited to 12 MiB and 16,000,000 decoded pixels. The app preserves the original and records inference-image transformations.
- The backend stores the photo and recoverable job before dispatch. The open status page polls an existing call; scheduled recovery runs every 30 minutes. A poll does not create a new inference job.
- A completed SAM3 count is a candidate. A reviewer accepts, corrects or rejects it; corrections create revisions. A failed job or unknown exposure is not a confirmed zero. Test fixtures must stay test-labeled.
- Detector prompts and thresholds are configurable. The code defaults to `mosquito` and `egg` at `0.5`; those defaults are not a field-accuracy result.

## Evidence and limits

The last complete local run reported 161 backend tests, 21 Worker checks, 13 logic checks, 15 QR checks, 8 image/build checks, 17 integration checks and 26 browser checks. These checks used local fixtures and fakes where appropriate. Cloud-preparation changes after the commit below did not receive an independent review.

The live synthetic check used mobile-emulated Chromium, the real `BUCK1` label image, the Pages relay, the capture API and one SAM3 GPU call. It reached **Pending human review**, and an authorized request retrieved the annotation. No measurement was accepted. The setup record is named `HACKATHON-SETUP-CHECK` and is test-only. A real phone camera, a real mosquito image, field counting accuracy and production PostgreSQL concurrency have not been verified by that check.

## Worktree and deployment safety

The workspace is `C:/Users/widag/Documents/Meta`; the Git repository is `EpiKD/`. Commit `a24ba03` added the first capture and QR-label workflows. Cloud preparation, deployment fixes and tests came later; the deployed app used those later changes. Check `git log` and `git status` before starting work.

The checkout also contains unrelated dirty and untracked work, including TimesFM/ensemble files, game work and `OVITRAP_DESIGN.md`. Preserve it. Do not stage, commit, push, reset or remove files without the user's authorization. Preserve existing forecast models, training files, weights, GameUI, trap drawings and SAM3 outputs.

For a future approved web deployment, build a fresh allowlisted Pages output with `web/scripts/build-pages.mjs`; it refuses to overwrite an existing output directory. Deploy only that verified output, not the whole source tree. See [web/README.md](web/README.md) for bindings and [backend/README.md](backend/README.md) for the CPU backend. Changes to capture deployment are separate from changes to the SAM3 GPU service.

## Local checks

Run these from the existing checkout. They do not require a live GPU. Use the detailed component READMEs for setup and the full command list.

```bash
# From EpiKD/VectorDock/capture/backend (Windows Git Bash)
.venv/Scripts/python.exe -m pytest tests -q

# From EpiKD/VectorDock/capture/web
node tests/worker.test.mjs
node tests/logic.test.mjs
node tests/qr.test.mjs
node --test tests/image-header.test.mjs tests/build-pages.test.mjs
node tests/integration.test.mjs
python tests/browser_flow.py

# From EpiKD/
node --test VectorDock/qr-labels/tests/labels.test.cjs
```

The browser check needs Playwright Chromium. The backend virtual environment is local and not committed; the component README lists the dependencies. Do not use real credentials or existing cloud data for local fixtures.
