# SAM3 counting test on Modal

A working single-image object counter using the existing `sam3-checkpoint`
volume. This does not change or retrain EpiKD.

## Deployment

- App: `epikd-sam3-counter`, environment `main`
- Dashboard: https://modal.com/apps/widagdo1994/main/deployed/epikd-sam3-counter
- Class: `ObjectCounter`; authenticated Python method: `count`
- HTTP POST: https://widagdo1994--epikd-sam3-counter-objectcounter-count-http.us-east.modal.run
- HTTP requires **Modal proxy authentication**, not an unauthenticated public URL.
- GPU preference: L4, with A10G fallback. Maximum one container, minimum zero;
  60-second idle scale-down window. Startup, inference, and the idle window can
  incur Modal charges; exact billed cost was not measured.
- Checkpoint mounted read-only. Outputs are new subdirectories under
  `sam3-outputs/counter-tests/`; existing files are not overwritten.

The local client needs the `modal` Python package and an authenticated profile.
On the current machine it is already installed under Python 3.14. Modal runs
Python 3.12, PyTorch 2.10.0, and CUDA 12.8 remotely; no local GPU is needed.

Run from the repository root:

```bash
python -m modal deploy SAM3/modal_counter.py --env main
python SAM3/count_image.py --image "path/to/your-image.jpg" --prompt car
```

Use your own image or another concept:

```bash
python SAM3/count_image.py --image "path/to/image.jpg" --prompt mosquito
```

The mosquito command is an available interface, **not a validated mosquito
counting result**. Neither species identification nor field-trap performance
has been established.

The client waits up to 45 seconds by default. If the GPU is still queued or
running, it prints a call ID and saves it in `SAM3/results/pending_*.json`.
Retrieve that SAME job rather than paying for duplicate submissions:

```bash
python SAM3/count_image.py --call-id fc-YOUR-CALL-ID
```

Local results are written to `SAM3/results/<run_id>/result.json` and
`annotated.png`. The remote volume also stores `input.png`.

## HTTP contract

Send JSON with `image_base64`, optional `prompt` (default `car`), and optional
`threshold` (default `0.5`). The response includes the report and
`annotated_png_base64`. Modal proxy auth uses `Modal-Key` and `Modal-Secret`
headers configured privately by the caller. Never commit those values.
The authenticated Python client above does not require creating proxy tokens.

Limits: 12 MiB input image, 16 megapixels, prompt length 1-120, threshold strictly
between 0 and 1. EXIF orientation is normalized before inference.

## Verified first inference

- Local test input: `examples/parking.jpg`, 1280 x 853 (not redistributed in this repository).
- Source: https://images.unsplash.com/photo-1506521781263-d8422e82f27a?auto=format&fit=crop&w=1280&q=90
- External sample image, not a field-surveillance image. Review the source's
  applicable licensing/attribution before redistributing or publishing it.
- Prompt `car`, threshold `0.5`: **21 predicted instances**.
- NVIDIA A10G; measured inference 1.372 seconds, excluding scheduling, cold
  startup/model load, upload/download, annotation, and persistence.
- Run: `20261029T020842Z_845dd237`.
- Stored at `sam3-outputs/counter-tests/20261029T020842Z_845dd237/`.
- Annotated output was inspected visually; some pickup trucks are unmarked.
  This is not independently verified ground truth, an accuracy benchmark, or
  a count of all vehicle categories.
- The initial L4 request was interrupted while waiting for capacity; the
  completed test used the A10G fallback.

SAM3 code is pinned to Meta's commit
`f1647e8d0c1d280991f4d1b7d974c2704537fe66` and uses your existing original
`sam3.pt` checkpoint. The count is the number of returned instance detections
above the model's confidence threshold. No additional NMS or temporal identity
tracking is applied. Model scores are not independently calibrated probabilities.

Deployment and real authenticated Python inference were tested. Saved JSON,
detection count, scores above threshold, and PNG signature passed consistency
checks. A separate HTTP check failed TLS certificate verification (an expired
certificate in the presented chain); verification was NOT disabled. Use the
working authenticated Python client for now. HTTP authentication behavior and
authenticated HTTP inference remain unverified. The `mosquito` prompt has also
been exercised on sample images; species identification and field-trap counting
performance have not been validated.
