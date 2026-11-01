# VectorDock phone capture web app

The field capture page for the manual-trap workflow in
[`VectorDock/PHONE_CAPTURE_SPEC.md`](../../PHONE_CAPTURE_SPEC.md). The worker
signs in with a named operator account, resolves a trap from its QR URL
parameter or a typed ID, confirms the site, selects or creates an adult-card
or egg-strip sample, records removal metadata, photographs the collection
surface, confirms the preview, and the page uploads automatically with a
stable idempotency key. While the status page is open, it checks the existing counting call without
starting another job. A reviewer accepts, corrects or rejects the candidate
count.

Boundary notes:

- QR identifies a trap. It never signs anyone in. Unknown, unauthorized or
  closed traps fail loudly before any capture.
- The page shows saved status only after the server acknowledges the upload.
  A failed upload or failed count is never presented as a zero catch, and a
  completed count is always labeled "pending human review" until a reviewer
  decides.
- Nothing here claims offline persistence after the page closes.
- No Modal credential, relay token or backend host ever reaches the browser.
- No field-count accuracy is claimed anywhere in this app.

## Layout

```
_worker.js          Cloudflare Pages advanced-mode worker: /api proxy + assets
index.html          single-page capture interface
css/app.css         mobile-first styles (trap-concept palette, no external assets)
js/lib/api.js       same-origin /api client (login, CSRF, errors)
js/lib/status.js    upload/processing/review state mapping
js/lib/idempotency.js  client-key generation and capture-time formatting
js/lib/session.js   tab-scoped operator/CSRF/trap/sample state
js/app.js           page wiring
dev-server.mjs      local dev server that runs the same _worker.js logic
tests/              node test suites (see below)
```

The frontend uses plain browser ES modules and one hand-written stylesheet.
There is no framework, no bundler, no Babel in the browser and no runtime CDN
dependency. The only browser runtime dependency is the locally vendored,
pinned jsqr 1.4.0 QR decoder (`vendor/jsQR.js`, unmodified upstream artifact,
loaded as a classic script before the module code).

## One-photo container identification (QR_PAYLOAD.md)

One photograph contains the collection surface AND the container QR. The page
offers separate **Take picture** (rear-camera-preferred input with an honest
file-picker fallback) and **Upload photo** controls; both feed the same
preview/decode path. The selected image is decoded locally (EXIF orientation
applied, downscaled to a bounded scan size, real createImageBitmap/canvas
path). The decoded payload is resolved per `VectorDock/qr-labels/QR_PAYLOAD.md`:

- `VD1:TRAP:<id>` token, legacy `VECTORDOCK CONTAINER` details labels (the
  `ID:` line only; embedded location/date is never registry truth), and
  `{configured-origin}/capture?trap=<id>` URLs. Anything else (maps links,
  foreign URLs) identifies no container and is never opened.
- Any duplicate `trap` query parameter is refused, even with identical values
  (photo QR payloads and the page URL alike).
- Photo-first identification works without a pre-selected container: the
  resolved ID is shown with its registered site/location and requires
  explicit confirmation. Unknown/unauthorized IDs, no readable QR, multiple
  conflicting IDs, and disagreement with the confirmed container block
  automatic assignment and offer retake or an explicit manual fallback; a
  retained photo is never silently bound to a different container. Late
  async decodes/lookups cannot overwrite a newer photo decision.
- The container QR never identifies the sample: adult-card vs egg-strip
  selection, exposure metadata, retake identity (new key per photo),
  idempotent retry (same key same photo) and the review/`available_at`
  semantics are unchanged.

Before any preview or bitmap decode, the page checks JPEG/PNG dimension headers and refuses photos above 16 megapixels. Retake, file-picker cancel, invalid-file selection and navigation invalidate both decode and lookup work. A late scan cannot restore a discarded photo.

## Reopen saved work

The sample view includes **Saved uploads and reviews**. It reads the authorized, paginated `GET /api/traps/{trap_id}/uploads` queue. The queue includes closed samples, processing jobs, failed uploads, reviewed photos and retakes even when another photo is already accepted. It does not depend on a retained photo File or an upload ID in browser memory. `GET /api/samples/{sample_id}` provides the current sample revision for a reopened review.

While a status page is open, `POST /api/uploads/{id}/poll` checks only that upload's already-retained counting call. It may publish a completed candidate, but never spawns a new inference or accepts a measurement. Only one poll is in flight per page, and a late response cannot replace another upload's status. Unattended recovery runs separately every 30 minutes.

A reviewer can explicitly select **Correct or replace this review** on an accepted or rejected photo. A correction creates a new measurement revision. The model candidate stays unchanged. The page shows the reviewed count separately. A `processing.needs_attention` job stops polling and asks for supervisor action; resubmitting the image is not a safe way to bypass the dispatch limit. Its explicit retake action asks for confirmation and records `POST /api/uploads/{id}/retake`. It clears the old photo and requires a new photo and upload confirmation for the same sample. The stopped job and its attempt budget do not change. Review context distinguishes an active rejection from an accepted measurement.

Stage B backend contract usage: upload review status is per-image
(`review.state`) while `review.sample_active` carries the sample's active
measurement (its `revision` is the expected revision for an explicit
replacement review); removed samples still awaiting a photo are re-discovered
through `GET /api/traps/{trap_id}?sample_state=awaiting_image`; zero
acceptance is pre-checked against sample truth and derived server-side.

## The `/api` proxy seam (`_worker.js`)

Per the [Pages advanced mode
convention](https://developers.cloudflare.com/pages/functions/advanced-mode/),
`_worker.js` sits in the deploy directory and handles every request:

- Only the intended capture API routes are proxied (exact method + path
  allowlist). Everything else under `/api/*` gets a 404; there is no arbitrary
  URL proxy. `POST /api/admin/recovery` is deliberately not proxied.
- The backend host comes only from the `CAPTURE_BACKEND_ORIGIN` binding.
  Plain http is accepted only for localhost development. When
  `CAPTURE_ENVIRONMENT=production`, https is required, localhost is refused,
  and a relay token of at least 32 characters is required. Broken
  configuration answers 503 `backend_not_configured` with a readable message.
- The relay credential lives in the server-side `CAPTURE_RELAY_TOKEN`
  binding. It authenticates the Pages-to-backend transport only; the
  operator's session cookie is still required and forwarded. The token is
  never returned to the browser or written to responses.
- A total request byte cap is enforced while streaming the body (default
  14 MiB = the 12 MiB image limit plus documented multipart overhead;
  `CAPTURE_MAX_BODY_BYTES` overrides with a 64 KiB floor). Oversized bodies,
  lying Content-Length values and chunked bodies get a truthful 413 before
  anything is buffered whole.
- Spoofable identity headers (`x-vd-operator`, `x-forwarded-user`,
  `x-remote-user`, ...) and any client-supplied `Authorization` header are
  stripped before forwarding. Hop-by-hop headers are stripped in both
  directions.
- Session cookies and `X-CSRF-Token` pass through unchanged, so the backend's
  named-operator session and CSRF flow works same-origin from the Pages
  domain.
- All other paths are served with `env.ASSETS.fetch(request)`.

Note on CSRF: with the relay token configured, the backend exempts the relayed
transport from the CSRF token check but still enforces its `Origin`
allowlist on every write. The page still sends its CSRF token on every write,
which also covers a deployment that runs without the relay credential.

Note on absolute URLs: `UploadOut.status_url`, `original_url` and
`result.annotation_url` are absolute backend URLs built behind the proxy. The
page deliberately re-derives same-origin paths from the record IDs instead of
navigating to the backend host.

## Local checks

Prerequisites: Node 18+ (tested with Node 22) and the backend's local
environment (see `../backend/README.md`; its `.venv` and seeded fixtures are
reused, no new installs).

```bash
cd VectorDock/capture/web

# 1. Worker proxy rules, config rejection, header sanitization (offline)
node tests/worker.test.mjs

# 2. Status mapping, idempotency keys, capture-time formatting (offline)
node tests/logic.test.mjs

# 3. Real QR-photo fixtures, bounded image checks and a safe Pages build
node tests/qr.test.mjs
node --test tests/image-header.test.mjs tests/build-pages.test.mjs

# 4. Full local integration: real _worker.js against the real backend on
#    localhost (uvicorn, SQLite, local storage, backend's own fake adapter;
#    no Modal configuration, so counting jobs honestly end in failed state)
node tests/integration.test.mjs

# 5. Real-browser regression of the one-photo QR flow (Playwright Chromium,
#    loopback only, temp DB/storage, disabled counter; explicit synthetic
#    fixture results test review correction without real inference)
python tests/browser_flow.py
```

## Local browser check

```bash
# terminal 1: backend on 127.0.0.1:8765 (see ../backend/README.md local setup)
# terminal 2: the capture page through the worker seam
cd VectorDock/capture/web
CAPTURE_BACKEND_ORIGIN=http://127.0.0.1:8765 \
CAPTURE_RELAY_TOKEN=<32+ char local test token> \
node dev-server.mjs 8789
# open http://127.0.0.1:8789/?trap=VD-TEST-001  (seeded test fixture trap)
```

`dev-server.mjs` is a local-only aid: it serves the static assets through the
same `env.ASSETS` seam and routes `/api/*` through the same `_worker.js`
proxy logic, so the browser check exercises the real proxy behavior.

## Cloudflare Pages deployment

The `vectordock-capture` Direct Upload project is deployed at
`https://vectordock-capture.pages.dev`, with production branch `main`. Photo
uploads and SAM3 counting are enabled for the hackathon test. A mobile-emulated
browser passed sign-in, printed-label QR lookup and a synthetic test upload
through the live counter; it did not use a real phone camera. The configured
relay secret applies to production. A preview relay has not been configured.
Cloudflare does not allow switching a Direct Upload project to Git integration
in place; that would require a separate project.

Deployment configuration and steps:

1. **Backend and database.** Complete the prerequisites in the backend README.
   The current hackathon deployment has its backend and database configured.
2. **Build a minimal deploy directory.** Run `node scripts/build-pages.mjs`
   from this directory. It copies only the explicitly allowlisted runtime
   files to a new `dist/`. It excludes tests, fixtures, node_modules and local
   configuration. It refuses to overwrite an existing directory. For local
   tests, an alternate *new* output path can be given as the only argument.
   After configuration and explicit deployment approval, the Pages output
   directory is `dist/`, not the entire source folder.
3. **Public origin.** Use the project Pages domain, or bind a custom domain.
   The backend's `CAPTURE_PUBLIC_BASE_URL` and `CAPTURE_ALLOWED_ORIGINS` must
   match the chosen public origin.
4. **Bindings/variables on the Pages project** (production):
   - `CAPTURE_BACKEND_ORIGIN` = https origin of the deployed VectorDock
     capture backend (Modal CPU ASGI endpoint with TLS in front).
   - `CAPTURE_RELAY_TOKEN` = the same value as the backend's
     `CAPTURE_RELAY_TOKEN` secret, 32+ characters. Keep it as a Workers
     secret-type binding; it is a server-side credential.
   - `CAPTURE_ENVIRONMENT` = `production`.
   - `ASSETS` is the automatic Pages asset binding; no setup needed.
5. **Backend side.** The Pages origin must be listed in the backend's
   `CAPTURE_ALLOWED_ORIGINS` (Origin allowlist) and the relay token must
   match. See the backend README's production dependency list (PostgreSQL,
   capture Modal Volume, Modal secret, and CPU app).

## Variables (example values only)

```toml
# wrangler.toml excerpt; never commit real secrets.
name = "vectordock-capture"
pages_build_output_dir = "dist"
compatibility_date = "2026-01-01"

[vars]
CAPTURE_ENVIRONMENT = "production"
CAPTURE_BACKEND_ORIGIN = "https://<deployed-backend-host>"
# Set CAPTURE_RELAY_TOKEN separately as a server-side secret binding.
```

## Known limitations

- The photo File object and its idempotency key live in page memory. An
  in-page retry reuses them; a page reload before a successful upload loses
  the photo (the page says so and never claims otherwise).
- The completed-candidate preview and the review flow depend on the backend
  contract addition in this stage (UploadOut.result,
  ReviewStatusOut.measurement_revision). Both are covered by backend tests
  (`tests/test_result_preview.py`) and the local suites here.
- Live cloud sign-in, QR lookup and a synthetic counting request were checked
  with a mobile-emulated browser. A real-device camera and a real mosquito
  image have not been tested.
