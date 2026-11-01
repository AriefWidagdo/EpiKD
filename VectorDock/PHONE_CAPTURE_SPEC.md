# VectorDock: phone capture and automatic counting

**Decision:** use a manual trap with QR identification. A worker photographs each collection surface with a phone. After the worker confirms the photo, the app uploads it and requests a Modal counting job.

**Status:** agreed product direction; proposed software specification. The phone app, upload API, sample registry and review workflow are not implemented. The existing SAM3 service provides single-image counting, not this complete workflow.

**Boundary:** QR identifies the trap. SAM3 proposes object detections. A reviewer accepts the measurement. This workflow does not retrain EpiKD or establish forecast improvement.

```text
Manual trap + QR label
        |
        v
Phone: identify trap, select sample, photograph, confirm
        |
        v
CPU upload API: authorize, validate, save image and job record
        |
        +----> Modal Volume: original image and result files
        |
        v
Modal GPU job: run SAM3 and save candidate count + annotation
        |
        v
Review: accept, correct, reject or request a retake
        |
        v
Accepted sample records -> as-of monthly features
                           Existing EpiKD forecast stays separate
```

## 1. First-version scope

Use a passive trap with a removable adult sticky card and a separate egg strip where the physical design supports both. Photograph each surface separately. Keep the collection protocol and exposed area consistent.

The first version does not require an ESP32-CAM, a fixed camera, onboard power or a network connection at the trap. It does not collect continuous temperature or humidity. Those channels remain unavailable unless a separate, validated measurement system supplies them.

The phone needs a connection when it submits an upload. Full offline capture and background synchronization are outside the first version. The page must report a failed upload. It must not claim that it saves a photo after the browser closes.

Before field deployment, validate capture performance, specimen retention, emergence prevention and servicing. Removing electronics does not validate the trap or make it safe by itself.

## 2. Worker workflow

### Install a collection surface

1. Register the trap and its deployment location. Record its district code, site, placement and design version.
2. Attach a waterproof QR label and a readable trap ID to the housing.
3. Create a sample record for each new card or strip. Record its installation time and collection-surface type.
4. Give the card or strip a sample label. Keep the adult and egg records separate.

### Service the trap

1. Scan the housing QR code with the phone camera. Open the capture page and sign in if needed.
2. Confirm the displayed trap ID and site. Resolve an unknown or wrong trap before capture.
3. Select the installed adult-card or egg-strip sample. Record its removal time and physical condition.
4. Photograph the complete collection surface. Inspect the preview for blur, glare and missing edges.
5. Confirm the photo. The page starts the upload without a separate "Run SAM3" action.
6. Show a saved confirmation only after the server acknowledges the stored upload. Show processing status separately.
7. Install a replacement surface and create its new sample record. This does not need to wait for the counting job.
8. Review the annotated result when it is ready. A worker or assigned reviewer accepts, corrects or rejects the candidate count.

Record known installation and removal times. Do not substitute the photo time for the full sampling interval. If the installation time is unknown, keep the image for review but exclude the sample from exposure-normalized features.

## 3. Identification rules

- `trap_id` identifies the physical trap. A readable value such as `VD-001` stays with that trap.
- `deployment_id` identifies a placement interval. Moving a trap starts a new deployment record. It does not rewrite the location of old samples.
- `sample_id` identifies one physical card or strip exposure. Use the same `sample_id` for every photo of that exposure.
- `image_id` identifies one photo. A retake creates a new image under the same sample.
- `upload_id` identifies the server upload record. A network retry returns the existing upload when its idempotency key and payload match.

The QR contains an HTTPS capture URL with the public trap identifier. It contains no password, Modal credential or authorization token. A QR scan selects a trap; it does not authorize access to it.

The capture page resolves the identifier through the registry. The registry supplies the deployment, district and site. Do not infer these fields from insect images. Offer manual trap-ID entry if the label is damaged, then require confirmation of the resolved site.

The QR does not need to appear in the counting image. Scan the housing first, then take a close-up of the collection surface. SAM3 and OCR do not identify the trap in this workflow.

## 4. Photo protocol

- Use a repeatable phone position or a simple service jig. Keep the camera approximately perpendicular to the surface.
- Include the whole active collection area and a scale marker. Use a consistent backing and diffuse light.
- Photograph adult cards and egg strips separately. Do not place a label over the collection area.
- Keep enough detail to resolve the target objects. Do not assume that a full-card phone image resolves small eggs.
- Check focus, glare, overlap, debris, wet surfaces and missing edges. Retake a poor image before submission where possible.
- Use one complete image per sample for the initial counting method. Multiple views are alternatives, not counts to add together.

The current counter limits input to 12 MiB and 16 megapixels. The upload API must enforce these limits before it requests GPU work. Use an explicit JPEG/PNG allowlist for the first version. Reject unsupported formats with a readable message; do not assume HEIC support.

Preserve the submitted file and its hash. Normalize EXIF orientation for inference. Record any crop, conversion or resize and the hash of the inference image. Do not silently reduce image detail to meet an upload limit. Test the capture settings against labeled samples.

## 5. Minimum records

### Trap and deployment

Store `trap_id`, `deployment_id`, `site_id`, audited `district_code`, installed location, placement details, deployment start/end, `trap_design_version`, `lure_version` and collection-surface protocol.

The registered location is the sampling location. Optional phone coordinates describe the capture location. They do not silently move the trap in the registry.

### Sample

Store `sample_id`, `trap_id`, `deployment_id`, `sample_type`, `cartridge_id` or `strip_id`, `installed_at`, `removed_at`, exposed area, physical-condition checks, operator and record revision.

Use `sample_type` values `adult_card` and `egg_strip`. Keep unknown exposure or failed physical operation explicit. A failed measurement is not a zero catch.

### Image and processing job

Store `image_id`, `sample_id`, `upload_id`, client idempotency key, original-file hash, storage path, dimensions, media type, `captured_at`, server `received_at`, uploader, processing state and Modal call ID when assigned.

Save the detector/checkpoint version, prompt, confidence threshold, inference-image hash, candidate detections, candidate count, annotation path, processing times and failure reason. Treat model scores as uncalibrated scores, not measured probabilities of a correct count.

### Accepted measurement

Store the selected `image_id` and processing result, `accepted_count`, count method, reviewer, review time, usable exposure, quality flags, taxon verification level, `available_at`, revision and any superseded measurement reference.

`accepted_count` is a nonnegative integer. A reviewer can correct a candidate count without changing the saved model output. A confirmed zero is valid only with a usable image and known usable exposure. Store rejected samples and their reasons without an accepted count.

Store timestamps in UTC and retain the source timezone or offset. Keep the worker's exposure times separate from server receipt and review times. For this human-reviewed version, the server sets `available_at` when it accepts that measurement revision.

## 6. Storage and compute

### Files: Modal Volume

Use a dedicated capture Volume for source images and result files. Keep the existing `sam3-checkpoint` Volume read-only. Do not overwrite the current `sam3-outputs/counter-tests/` results.

Use server-generated paths under each `upload_id`. Preserve the original image. Put each processing attempt in its own result directory. Store annotations and machine-readable reports with the attempt that produces them.

### Metadata: a transactional database

Use a database for the registry, samples, permissions, job states and accepted measurements. It must support unique idempotency keys and conditional revision updates. The database product and hosting choice remain open; this specification does not provision one.

A Modal Volume stores files. It is not the metadata transaction system. Do not use concurrent edits to one JSON file as a substitute for that system.

### Trigger: the upload API

The CPU upload API validates the user, sample and image. It reserves an upload record and unique idempotency key before writing the file. That record retains the sample link, expected file hash and generated storage path. Only one writer owns that upload attempt.

The API saves the image and commits the Volume write. It then marks the upload stored and creates a pending processing request in one database transaction. If it stops between these steps, a recovery task checks the reserved record and saved file. It either completes the transition or leaves an explicit failed state for retry. It does not publish a saved confirmation for an incomplete upload.

A dispatcher starts pending requests with Modal `.spawn()`. It records the returned call ID. The API can dispatch immediately after the transaction. The recovery task also finds stored requests that have no completed dispatch.

Do not depend on a Volume file-change notification. The saved upload record requests the job. If a reused worker reads a newly committed Volume file, reload the mount before opening it. Do not reload while that container holds open files on the mount.

The GPU worker processes the saved image and persists its results. The phone receives an upload identifier and status URL without waiting for model startup or inference. It checks status through the application API.

Keep upload, processing and review states separate:

- Upload: `receiving`, `stored` or `failed`.
- Processing, after storage: `queued`, `running`, `completed` or `failed`.
- Review, after a result exists: `pending_review`, `accepted` or `rejected`.

A completed GPU job does not make a count accepted. The first version requires human review. Automatic acceptance needs a separately validated policy.

## 7. Proposed application API

These routes describe the new application. They are not existing endpoints.

- `GET /api/traps/{trap_id}` returns the authorized trap, deployment and active samples.
- `POST /api/traps/{trap_id}/samples` creates a card or strip exposure with its installation time.
- `PATCH /api/samples/{sample_id}` records removal time and service condition. Require the expected record revision and retain an audit record.
- `POST /api/samples/{sample_id}/images` accepts a multipart image, capture time and stable client idempotency key. Return `202 Accepted` with `upload_id`, processing state and a status URL after durable save and job-record creation.
- `GET /api/uploads/{upload_id}` returns processing state, failure details and authorized result links. Report review state separately.
- `POST /api/samples/{sample_id}/reviews` records the selected result, accepted or rejected decision, any corrected count, and the expected sample revision.

Reject an idempotency key reused with different content. Reject stale revisions instead of overwriting a later review. Enforce authorization on status and image retrieval as well as upload. A job ID is not an access token.

Select the detector prompt and threshold from a versioned server policy for each sample type. Do not inherit the existing counter's default `car` prompt. An `egg` or `mosquito` prompt is a candidate configuration, not validated counting accuracy.

## 8. Retries, failures and security

- Reuse a persisted client key for a retry of the same photo. A deliberate retake gets a new key and `image_id`, but keeps the same `sample_id`.
- An ordinary upload retry returns the existing processing record. It must not create another sample or request another GPU job.
- A dispatcher failure can occur between `.spawn()` and saving the Modal call ID. Do not claim exactly-once execution. Use processing leases and conditional result publication to prevent duplicate tasks from creating duplicate accepted measurements. A crash can still cause redundant GPU work.
- Retakes do not automatically replace accepted measurements. A reviewer selects the image and creates a new measurement revision. Keep old images and results for audit.
- Keep the same sample even if counting fails. Retry processing against the saved image or request a retake. A timeout or failed upload never becomes a zero catch.
- Validate file size, decoded dimensions and media content before GPU work. Use generated storage paths, not uploaded filenames.
- Keep Modal credentials server-side. Use authenticated, authorized application sessions. Add upload limits and request throttling. Protect cookie-authenticated writes against cross-site requests.
- Keep images private. Serve them through authorized routes or short-lived links. Do not expose permanent public collection-surface archives or unnecessary location metadata.
- Check TLS and browser cross-origin behavior before phone testing. Never disable certificate verification to make an upload work.

The first version needs a visible failed/queued state and a retry action. It does not promise a processing time. GPU capacity and cold starts can delay a result.

## 9. Counting and EpiKD boundary

Use one accepted count per physical sample exposure. Do not sum counts from retakes or repeated photographs of an unchanged card. The first protocol removes and replaces each surface at service. Intermediate photographs of an ongoing exposure are not additional independent samples.

Calculate rates from accepted counts and known usable exposure. Keep sampling coverage and quality with those rates. Do not interpret generic object detections as confirmed female Aedes, infected mosquitoes or district-wide mosquito density.

Only include completed sample intervals wholly inside the declared feature window and available by the forecast issue time. Exclude boundary-crossing intervals from the first aggregation method. Retain their excluded exposure in coverage records. Do not invent daily allocations from a final strip count.

For example, an egg strip installed on 28 October and collected on 4 November cannot supply its final count to a 31 October forecast. A later upload or review cannot backdate that count into an earlier forecast snapshot.

The capture app can display the unchanged EpiKD forecast beside field observations. New trap features require paired dengue outcomes, a separate `EpiKD-Vector` experiment and forward validation. An upload starts image processing, not model retraining or a new forecast clock.

See the [model integration design](designs/trap-concept/EpiKD-integration.md) for feature definitions and forecast evaluation.

## 10. Existing components and missing work

The [SAM3 service](../SAM3/README.md) supplies authenticated single-image counting and saved outputs. The [Python client](../SAM3/count_image.py) already submits a job with `counter.count.spawn(...)` and retrieves the same job by call ID.

The current `count_http` endpoint runs inference within the request. It is not the proposed CPU upload, durable-save and asynchronous job interface. Its documented HTTP authentication and inference checks remain unverified after a TLS certificate failure. Do not treat it as a tested phone API.

Reuse the counter's inference logic and checkpoint. Add the registry, phone capture page, upload API, durable job records, result/status routes and review workflow. No field-trap count accuracy is established by reusing the service.

The existing fixed-camera drawings remain reference material. They do not describe the selected phone-first capture workflow.

## 11. Acceptance checks before the pilot

- [ ] A QR scan resolves the correct registered trap and deployment. Manual-ID fallback shows the same confirmation.
- [ ] An unknown trap, unauthorized trap or closed deployment cannot silently accept a new sample.
- [ ] Adult cards and egg strips have separate sample IDs and exposure records.
- [ ] The phone uploads after photo confirmation and shows saved status only after server acknowledgment.
- [ ] Invalid, oversized and unsupported images fail before GPU work. EXIF orientation produces the intended inference view.
- [ ] Repeating an upload returns the same upload/job record. Reusing its key with different content fails.
- [ ] A crash after file save or before dispatch leaves recoverable work. Duplicate task completion cannot publish duplicate measurements.
- [ ] A retake retains the sample ID. Selecting it for review supersedes, rather than adds to, a previous accepted measurement.
- [ ] A failed count has no accepted count. A reviewed valid zero remains distinguishable from missing data.
- [ ] Source image, annotation, detector policy, correction and reviewer remain traceable for every accepted count.
- [ ] The phone contains no Modal secrets. Cross-user access to uploads and results fails. TLS verification stays enabled.
- [ ] Delayed uploads, reviews and corrections do not alter earlier as-of feature snapshots.
- [ ] Adult and egg count tests use independent human labels. Test phone models, lighting, overlap, debris and negative samples before claiming accuracy.
- [ ] Physical capture, emergence prevention and servicing pass separate field-safety checks.

## 12. Build sequence

1. Create the trap/deployment registry, sample records and QR labels.
2. Build the authenticated phone capture page and CPU upload path.
3. Add saved-job dispatch, recovery and result retrieval around the existing counter.
4. Add review, corrections and accepted-measurement history.
5. Validate image counts and service records. Export eligible measurements under the as-of policy.

This sequence stops at a tested measurement workflow. Forecast-model changes remain a separate experiment.

## Sources

- [VectorDock overview](README.md).
- [VectorDock model integration design](designs/trap-concept/EpiKD-integration.md).
- [Existing Modal counter implementation](../SAM3/modal_counter.py).
- [Modal Web Functions](https://modal.com/docs/guide/webhooks): HTTP applications, file uploads and authentication.
- [Modal job processing](https://modal.com/docs/guide/job-queue): `.spawn()` and call-result retrieval. Persist the measurement record separately from call-result retention.
- [Modal Volumes](https://modal.com/docs/guide/volumes): file persistence, commits and reloads.
- [SAM3](https://github.com/facebookresearch/sam3): text-prompted object segmentation. Trap identification here uses QR decoding, not OCR.
