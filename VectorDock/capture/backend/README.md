# VectorDock capture backend

A testable FastAPI backend for the phone-capture workflow in
[`VectorDock/PHONE_CAPTURE_SPEC.md`](../../PHONE_CAPTURE_SPEC.md): manual trap
with QR identification, distinct card/strip sample IDs, phone photo
confirmation, automatic upload, asynchronous Modal counting, and human
acceptance of candidate counts.

Boundary notes:

- QR identifies a trap; it never authenticates anyone.
- SAM3 outputs are candidate detections for human review. SAM3 is not used as
  OCR and no field accuracy is claimed anywhere in this code.
- **Existing model resources are reused as-is; no new model setup.** The
  trained SAM3 weights already exist in Modal storage on the read-only
  `sam3-checkpoint` Volume. The existing deployed GPU service
  `epikd-sam3-counter` / `ObjectCounter` (environment `main`,
  `SAM3/modal_counter.py`, unmodified) mounts it read-only at `/checkpoints`
  and loads `/checkpoints/sam3.pt` with `load_from_HF=False`. The production
  adapter only submits work to that deployed counter with `.spawn()` and
  retrieves results by retained call ID. This backend never uploads,
  downloads, duplicates, retrains, or redeploys weights or the GPU service,
  and never exposes weights or Modal credentials to the browser.
- Incoming phone photos and application results live on the separate dedicated
  capture Volume, never on the weight volume. Approved live counting jobs DO
  also archive a second image/result copy under `sam3-outputs/counter-tests/`
  (the existing counter service writes it); the capture backend itself never
  writes there, and the mandatory CAPTURE_ALLOW_LEGACY_COUNTER_ARCHIVE opt-in
  acknowledges that copy (see "Two data copies" below).
- This backend never touches the EpiKD models, training, weights, the SAM3
  production code, or the existing `sam3-outputs/counter-tests/` results.
- The capture app is deployed for the hackathon with photo uploads and SAM3
  counting enabled. `BUCK1` is a test fixture with a test-only deployment, not
  a field installation. One synthetic QR-label upload passed live counting and
  remains labeled as a test.

## Layout

```
app/
  config.py        env-driven settings; refuses insecure/incomplete production config
  db.py            engine/session setup (PostgreSQL in production, SQLite local only)
  models.py        durable metadata tables (SQLAlchemy 2.x)
  schemas.py       typed Pydantic API contracts
  security.py      scrypt passwords, server-side sessions, CSRF, relay credential
  deps.py          FastAPI dependencies
  images.py        JPEG/PNG allowlist, 12 MiB / 16 Mpx limits, EXIF normalization
  storage.py       FileStorage interface: LocalDirectoryStorage + ModalVolumeStorage
  adapter.py       counting adapters; unconfigured adapters fail explicitly
  service.py       uploads, dispatch, recovery, results, review
  routes.py        API routes
  main.py          app factory (no permissive CORS)
  cli.py           seed-fixtures, add-operator, grant, qr, export-openapi
  bootstrap.py     guarded empty-database and first-admin setup
  first_admin.py   private operator-run first-admin prompt for Neon
  modal_entry.py   Modal CPU ASGI + dispatch/poll/recovery entry points
openapi.json       exported API contract (regenerate with export-openapi)
tests/             offline pytest suite (no cloud network)
requirements.txt   pinned local runtime and test dependencies (.venv is not committed)
```

## Local setup

Use the already-present virtual environment in this directory (or recreate it):

```bash
cd VectorDock/capture/backend
# Windows Git Bash:
.venv/Scripts/python.exe -m venv .venv   # only if .venv is missing
.venv/Scripts/pip install -r requirements.txt

# 1. Create test-only fixtures (test identities, TEST district/site placeholders)
CAPTURE_ENV=test .venv/Scripts/python.exe -m app.cli seed-fixtures --show-passwords
# The command prints one-time passwords for test-worker / test-reviewer.

# 2. Export the OpenAPI contract
CAPTURE_ENV=test .venv/Scripts/python.exe -m app.cli export-openapi

# 3. Run the offline test suite
.venv/Scripts/python.exe -m pytest tests -q

# 4. Run the API locally
DATABASE_URL="sqlite:///$(pwd)/data/capture.sqlite3" \
CAPTURE_ENV=development \
CAPTURE_STORAGE_DIR="$(pwd)/data/storage" \
.venv/Scripts/python.exe -m uvicorn app.main:create_app --factory --port 8000
```

All local data (SQLite file, uploaded images) stays inside this directory under
`data/`, which is git-ignored. Tests never touch the network.

## QR labels

```bash
CAPTURE_PUBLIC_BASE_URL="https://YOUR-HOST" \
  .venv/Scripts/python.exe -m app.cli qr --trap-id VD-001 --out labels/VD-001.png
```

The base URL is required from `--base-url` or `CAPTURE_PUBLIC_BASE_URL`; no
public host is hardcoded. Plain `http://` is refused except localhost. The QR
encodes `{base}/capture?trap={trap_id}` and nothing else: no credential, no
token. A QR scan selects a trap; access still requires a signed-in operator
with a grant for that trap.

## Configuration (environment-driven)

| Variable | Purpose |
| --- | --- |
| `CAPTURE_ENV` | `test`, `development`, or `production` |
| `DATABASE_URL` | PostgreSQL URL in production; SQLite file on local disk for tests/dev only |
| `CAPTURE_STORAGE_BACKEND` | `local` (tests/dev) or `modal_volume` (production) |
| `CAPTURE_STORAGE_DIR` | local-disk storage root for the local backend |
| `CAPTURE_VOLUME_MOUNT` | in-container mount path of the capture volume (production) |
| `CAPTURE_VOLUME_NAME` | dedicated capture Modal Volume name; `sam3-checkpoint`/`sam3-outputs` are refused |
| `CAPTURE_SESSION_SECRET` | session secret, >= 32 chars in production |
| `CAPTURE_RELAY_TOKEN` | server-to-server credential for the Cloudflare Pages `/api` proxy, >= 32 chars |
| `CAPTURE_ALLOWED_ORIGINS` | comma-separated browser origins (the relay origin included) |
| `CAPTURE_COOKIE_SECURE` | forced on in production |
| `CAPTURE_PUBLIC_BASE_URL` | https base URL used in QR labels |
| `CAPTURE_PROMPT_ADULT_CARD` / `CAPTURE_PROMPT_EGG_STRIP` | versioned detector prompts; `car` is refused |
| `CAPTURE_THRESHOLD_ADULT_CARD` / `CAPTURE_THRESHOLD_EGG_STRIP` | strictly between 0 and 1 |
| `CAPTURE_DETECTOR_POLICY_VERSION` | policy version stored with each job |
| `CAPTURE_MODAL_ENABLED` | `1` enables the live Modal adapter; production photo uploads are refused while disabled |
| `CAPTURE_ALLOW_LEGACY_COUNTER_ARCHIVE` | required production opt-in before any live submission; see "Two data copies" below |
| `CAPTURE_MULTIPART_OVERHEAD_BYTES` | documented multipart overhead above the image limit for the total request-byte cap (default 2 MiB) |
| `CAPTURE_DISPATCH_MAX_ATTEMPTS` | bounded dispatch attempts before the truthful needs-attention state (default 5) |
| `CAPTURE_MODAL_APP_NAME` / `CAPTURE_MODAL_ENV` / `CAPTURE_MODAL_COUNTER_CLASS` | default `epikd-sam3-counter` / `main` / `ObjectCounter` |

### Additive schema changes in this stage (no destructive reset)

Existing local databases need three additive `ALTER TABLE` steps; nothing is
recreated and no local user data is deleted:

```sql
ALTER TABLE images ADD COLUMN inference_sha256 VARCHAR(64);          -- nullable
ALTER TABLE images ADD COLUMN transformations JSON;                  -- default []
ALTER TABLE processing_jobs ADD COLUMN dispatch_state VARCHAR(16) NOT NULL DEFAULT 'unclaimed';
ALTER TABLE processing_jobs ADD COLUMN claim_expires_at TIMESTAMP;   -- nullable
ALTER TABLE processing_jobs ADD COLUMN needs_attention BOOLEAN NOT NULL DEFAULT 0;

-- Stage B: one active review row per sample for ANY decision (replaces the
-- accepted-only index; drop the old one by name, create the new one).
DROP INDEX IF EXISTS uq_active_accepted_measurement;
CREATE UNIQUE INDEX uq_active_measurement ON measurements (sample_id) WHERE superseded_at IS NULL;
```

New rows always populate `inference_sha256` and `transformations`; legacy rows
leave them NULL and the publisher refuses to publish a result without
provenance rather than mislabeling the original hash as the inference hash.

Production startup refuses incomplete configuration (missing PostgreSQL URL,
SQLite URL, local storage, missing secrets, missing allowed origins, plain-http
base URL) and refuses to start against a database whose schema has not been
created/migrated. There is no default production password or credential.

## Authentication and CSRF flow

- Named operators sign in with `POST /api/auth/login`. Passwords use scrypt.
- The session cookie `vd_session` is HttpOnly, SameSite=Lax, Secure in
  production. The session is stored server-side; only its hash is persisted.
- The login response returns a CSRF token. Cookie-authenticated writes must
  send it as `X-CSRF-Token`.
- Browser `Origin` headers on writes must match `CAPTURE_ALLOWED_ORIGINS`.
  There is no permissive CORS middleware; the phone page and the Cloudflare
  Pages `/api` proxy are same-origin flows. No third-party cookies are used.
- The relay credential (`Authorization: Bearer <CAPTURE_RELAY_TOKEN>`)
  authenticates the proxy transport only. It is not an end-user identity:
  relayed calls must still carry the forwarded operator session cookie.
- Requests carrying forged identity headers (`X-Forwarded-User`,
  `X-Remote-User`, `X-Vd-Operator`, ...) are rejected with 400.

## Pre-review candidate preview (contract note)

`GET /api/uploads/{upload_id}` includes an optional `result` object
(`result_id`, immutable `candidate_count`, authorized `annotation_url`) once
the processing job is completed, and `review.measurement_revision` (the
revision of the active measurement, when one exists). This is the smallest
contract addition needed by the phone page so a reviewer can see the candidate
count and annotation before deciding, and can send the correct
`expected_measurement_revision` for a correcting review.

Exposing a candidate does not create a measurement, does not set
`available_at` and does not change review or revision semantics. The
annotation stays private: retrieval still requires a trap access grant. See
`tests/test_result_preview.py` (added in the frontend stage under a
sanctioned exception to the backend freeze).

## Trap sample listing (Stage B)

`GET /api/traps/{trap_id}` accepts bounded, backward-compatible query
parameters:

- `sample_state=active` (default): samples with no removal time; the response
  shape is unchanged from earlier versions.
- `sample_state=awaiting_image`: removed samples with no photo yet, so a
  worker can find them again after reload or trap navigation.
- `sample_state=awaiting_review`: removed samples with a completed candidate
  and no active review.
- `sample_state=all`: every sample, paginated with `limit` (1-200, default 50)
  and `offset`.
- The response adds `sample_state` (echo) and `sample_total` (count of
  matching rows). Work queues are naturally bounded; `all` is always paginated.

Stage C proxy note: the Cloudflare Pages `/api` worker must forward these
query parameters verbatim for `GET /api/traps/{trap_id}`; no new path is
added, but the relay must not strip query strings.

## Review state contract (Stage B)

Upload status (`GET /api/uploads/{upload_id}`) reports two distinct things in
`review`:

- `state`, `measurement_id`, `measurement_revision` describe THIS upload's
  image: `pending_review`/`null` while the image awaits human review, its own
  latest measurement otherwise (which may be superseded).
- `sample_active` describes the SAMPLE's currently active measurement (any
  image, any decision): `measurement_id`, `image_id`, `decision`, and
  `revision`. That revision is the `expected_measurement_revision` a reviewer
  supplies to supersede it explicitly.

So after photo 1 is accepted, completed photo 2 stays `pending_review` with
its own candidate, and the reviewer can replace the active measurement using
`sample_active.revision`. Concurrent reviews serialize: the sample revision is
CAS-guarded, the active measurement is superseded by a conditional UPDATE, and
a partial unique index allows exactly one active review row per sample for
accepted AND rejected decisions. The loser gets 409 with the current revision.

Confirmed-zero eligibility is enforced server-side: `accepted_count == 0`
requires `usable_exposure` from the reviewer AND sample truth (`exposure_known`
true AND a recorded `removed_at`). Unknown, incomplete or failed exposure never
becomes a usable zero. For nonzero accepts the recorded `usable_exposure` is
derived the same way (sample truth AND reviewer input).

## Saved upload queue and later corrections

`GET /api/traps/{trap_id}/uploads?limit=25&offset=0` returns an authorized image history. `items` contains `{sample, upload}` records, including closed samples, queued or failed jobs, reviewed images and unreviewed retakes. `total`, `limit` and `offset` support pagination; `limit` cannot exceed 50. Each upload uses the same private status contract as `GET /api/uploads/{id}`. This queue does not filter out a photo because another photo of its sample is already accepted.

`GET /api/samples/{sample_id}` returns the current sample revision under the same trap grant. The page uses this when it reopens or refreshes a review. `UploadOut.review.accepted_count` is this photo's latest reviewed count, separate from the immutable model candidate. Reviewers can create an explicit correction using the current sample and active measurement revisions; reading a queue or candidate creates no measurement.

The production app factory accepts the storage object built from the mounted capture Volume. The API, dispatcher and recovery use the corresponding mounted handle in their own containers. Storage reloads the volume before each access, so a container can see files committed by another container, and commits after each write. A process-wide lock prevents reloads while this storage layer has an open file. Set `CAPTURE_VOLUME_NAME` in the deployment environment and the runtime secret to the same dedicated Volume name. Local SDK-fake tests exercise the actual API entry point and cross-container snapshot behavior; no live Modal check is claimed. Startup verifies the required unique active-review index as well as tables and columns. Login counters use registered account IDs or one shared unknown-account bucket, and old windows expire on use.

`POST /api/uploads/{upload_id}/retake` records an authenticated, trap-authorized retake request for a job awaiting supervisor attention. The response contains the sample ID and audit ID. The route creates no image or job, makes no inference call, and does not clear the old job's attention flag or attempt budget. The page then requires a new photo and explicit upload confirmation. The new photo stays under the same sample with a new upload key.

## State model

- Upload: `receiving` -> `stored` or `failed`. The upload is reserved
  (committed) before the file is written; the stored image plus the pending
  processing job are committed in one transaction before the 202 response.
- Processing: `queued` -> `running` -> `completed` or `failed`, with a
  retained Modal call ID and an atomic dispatch claim (unclaimed -> claimed
  -> spawned) with a bounded attempt budget; an exhausted budget exposes a
  truthful `needs_attention` state in upload status. Exactly-once dispatch is
  not claimed: a spawn whose call-ID save crashes may be reclaimed after the
  lease and can cause redundant GPU work.
- Review: `pending_review` -> `accepted` or `rejected`, versioned by
  measurement revision; at most one accepted measurement is active per sample
  (partial unique index), and superseded measurements are retained.

An authorized phone can call `POST /api/uploads/{upload_id}/poll` while viewing
an upload. It checks only that image's already-retained Modal call with a zero
wait; it does not spawn an inference job. If the call has finished, the route
publishes its candidate result, not a human-accepted measurement. Checks are
rate-limited per operator. An image without a call ID or one needing attention
is not dispatched or retried by this route.

Recovery (`service.run_recovery`, `POST /api/admin/recovery`, and the
scheduled Modal function in `modal_entry.py`) completes or fails stale
reservations, rebuilds missing jobs, re-computes and persists the inference
image before marking anything stored, claims queued jobs atomically (sharing
the same claim as the upload route, with bounded attempts), dispatches, and
conditionally publishes finished calls by retained call ID. Exactly-once GPU
execution is not claimed; duplicate completion cannot create duplicate results
or measurements. The unattended schedule is 30 minutes. The longer interval
allows the Neon Free database to scale to zero between inactive checks; it
does not guarantee a particular monthly compute usage. Active phone result
checks do not wait for that schedule. An unattended failed dispatch may wait
up to the next recovery pass.

## Idempotency

- Retries of the same upload reuse the `client_key`; the same payload returns
  the same upload record (200 instead of 202).
- The same key with different content fails with 409.
- A deliberate retake uses a new key and gets a new `image_id` under the same
  `sample_id`.

## Images

- JPEG/PNG allowlist enforced by magic bytes plus decode; other formats are
  refused with a readable message (no HEIC assumption).
- Limits enforced before any dispatch: 12 MiB, 16,000,000 decoded pixels.
- The submitted original is preserved byte-for-byte with its SHA-256.
- EXIF orientation is normalized for inference; the normalized inference file
  and every transformation are recorded with their hashes. The existing SAM3
  counter also enforces 12 MiB on its input. If a normalized PNG exceeds that
  limit, the backend uses a high-quality RGB JPEG at quality 95, 90, 85 or 80
  (the first that fits; no chroma subsampling). It records the lossy conversion,
  quality and hash. It never silently resizes. If none fits, it refuses the
  upload before dispatch and asks for a smaller image. A JPEG conversion can
  affect tiny details; count accuracy remains unverified.
- Originals, annotations, and reports are private: retrieval routes require a
  trap access grant. A job or upload ID is not an access token.

## Two data copies (known behavior, not hidden)

The existing `ObjectCounter.count` method **always** stores `input.png`,
`annotated.png` and `result.json` under `sam3-outputs/counter-tests/` inside
the existing `sam3-outputs` volume. Reusing that deployed service therefore
creates a second copy of every submitted image and result in addition to the
dedicated capture Volume. This implementation does not pretend there is only
one copy.

Consequences and gate:

- Live submission is fail-closed without an explicit production opt-in:
  `CAPTURE_ALLOW_LEGACY_COUNTER_ARCHIVE=1` must be set in the production
  environment, and production startup also refuses to run with the live
  adapter enabled but the opt-in absent. Without the opt-in the adapter raises
  an explicit failure and no submission is made.
- The opt-in acknowledges the archive's existence only after an operator has
  confirmed the **access, retention and deletion rules for BOTH stores** (the
  dedicated capture volume and the legacy `counter-tests/` archive). Those
  rules are operator decisions and are not encoded or assumed here.
- Local development and all automated tests use local test doubles and the
  local storage backend; the gate never triggers and no legacy paths are hit.
- No image/result in either store is deleted or modified by this code.

## Initial production registry

`app.bootstrap` is an operator-run tool for a **new, dedicated PostgreSQL
database**. It confirms the default schema has no tables, views, materialized
views or sequences. It then creates the application schema, one administrator,
one trap and its active deployment in a single transaction. It refuses an
existing schema and performs no migration or deletion. It does not create a
sample, upload a photo, or call SAM3.

Use the exact ID on the printed label and the real deployment time with its UTC
offset. The database URL must use PostgreSQL with `sslmode=require`,
`verify-ca` or `verify-full`. The production psycopg driver must be installed
in the operator's local Python environment. Set `DATABASE_URL` privately in
the environment; do not enter it in chat, source files or command arguments.
Then run in an interactive terminal (the password prompt does not echo):

```bash
CAPTURE_ENV=production .venv/Scripts/python.exe -m app.bootstrap \
  --confirm-new-empty-database \
  --trap-id "<PRINTED-TRAP-ID>" --district-code "<ACTUAL-DISTRICT-CODE>" \
  --site-id "<ACTUAL-SITE-ID>" --placement "<ACTUAL-PLACEMENT>" \
  --deployed-at "<ACTUAL-ISO-8601-TIME-WITH-OFFSET>" \
  --username "<ADMIN-USERNAME>" --display-name "<ADMIN-DISPLAY-NAME>"
```

The first user has `admin` privileges and can capture and review that trap.
The tool will not print the database URL or password. Do not rerun it against
an initialized database.

The existing dedicated Neon database was initialized with `BUCK1` marked as a
QR-test placeholder. Its active deployment is labeled as a hackathon test,
not a real field location. The first operator
was created separately with `python -m app.first_admin`, which retrieves Neon
connection information privately and prompts for a password without echo. It
refuses to create a first administrator if any operator already exists.
Further users, real trap deployments and existing database migrations require
a separately planned administration path.

## Production deployment dependencies (partially prepared)

1. **No model setup is required.** The existing `epikd-sam3-counter`
   (`ObjectCounter.count`, environment `main`) and its read-only
   `sam3-checkpoint` weights are reused exactly as deployed. Do not create
   duplicate checkpoint storage and do not change the GPU service; only the
   new CPU capture app below is deployed.
2. Neon Free project `vectordock-capture` exists in Singapore
   (`aws-ap-southeast-1`) with PostgreSQL 17 and the application schema.
   `BUCK1` and its active deployment are test-only. The app verifies
   connectivity and required tables before startup.
3. The dedicated Modal Volume `vectordock-capture` exists in environment
   `main`; its name must match `CAPTURE_VOLUME_NAME`. The existing
   `sam3-checkpoint` volume stays read-only and is never mounted or
   written by this app. The capture backend itself never writes under
   `counter-tests/`; approved live counting jobs do archive a second copy
   there, which the mandatory opt-in acknowledges.
4. Modal Secret `vectordock-capture-secrets` holds the runtime configuration
   server-side. No Modal credential reaches the phone.
5. `app/modal_entry.py` is deployed as a CPU ASGI app with scheduled recovery.
   A synthetic upload completed through the existing SAM3 counter.
6. TLS in front of the CPU endpoint and the Cloudflare Pages relay origin in
   `CAPTURE_ALLOWED_ORIGINS`.

## Remaining blockers

- The Pages site, relay and first operator are configured. A mobile-emulated
  browser decoded the `BUCK1` label, created a test-only sample, uploaded a
  synthetic photo and received a candidate through the live SAM3 counter.
  The result annotation was retrieved through the relay. The temporary test
  identity was disabled. A real phone-camera capture was not tested.
- Automatic deletion is not implemented. Both capture and SAM3 archive copies
  have a requested retention period of six months and need manual deletion.
- The phone frontend and QR scanning have local tests. As-of forecast feature
  export and field validation are separate work.
