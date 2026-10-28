#!/usr/bin/env python3
"""EpiKD v1.1 ROCm preflight checker for the DigitalOcean MI300X droplet.

Run this BEFORE any training. It fails loudly (non-zero exit) with a diagnosis
instead of letting a long job start in a broken environment.

Verified droplet facts this checker enforces (see GPU Droplet/HANDOFF.md and
SETUP.md in the parent folder):
  - GPU is an AMD Instinct MI300X (191.7 GiB) driven through ROCm.
  - PyTorch on ROCm exposes the GPU through the `torch.cuda` API, and a ROCm
    build reports `torch.version.hip` (e.g. torch 2.12.0+rocm7.14.0).
  - `PYTORCH_*_ALLOC_CONF=expandable_segments:True` BREAKS the ROCm allocator
    on this stack (OOM with >170 GiB free). It must be unset.
  - Inside Docker the GPU only appears if the container was started with
    --device=/dev/kfd --device=/dev/dri (see setup_epikd_container.sh).

Usage:
    python3 check_rocm.py                 # strict: ROCm build required
    python3 check_rocm.py --allow-non-rocm  # local CUDA/CPU validation only
    python3 check_rocm.py --skip-data     # skip dataset checks
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
PANEL = os.path.join(DATA_DIR, "epikd_monthly_panel_21y.csv")
ADJACENCY = os.path.join(DATA_DIR, "epikd_adjacency_matrix.npz")
REQUIRED_PANEL_COLUMNS = {
    "date",
    "bps_kode_2025",
    "province",
    "cases",
    "population",
    "rainfall",
    "tmin",
    "tmax",
    "dry_days",
    "oni",
    "latitude",
    "longitude",
    "mean_mdpl",
    "is_island",
}


def fail(msg: str) -> "SystemExit":
    print(f"\nPREFLIGHT FAIL: {msg}", file=sys.stderr)
    return SystemExit(1)


def main() -> int:
    ap = argparse.ArgumentParser(description="EpiKD ROCm preflight checker.")
    ap.add_argument(
        "--allow-non-rocm",
        action="store_true",
        help="Allow CUDA/CPU torch (local validation only; never for the droplet run).",
    )
    ap.add_argument("--skip-data", action="store_true", help="Skip dataset checks.")
    ap.add_argument(
        "--min-vram-gb",
        type=float,
        default=100.0,
        help="Warn if visible GPU memory is below this many GiB (MI300X = 191.7).",
    )
    args = ap.parse_args()

    print("=" * 72)
    print("EpiKD v1.1 ROCm preflight")
    print("=" * 72)

    # --- [1/5] allocator guard (droplet lesson #1) -------------------------
    print("\n[1/5] Allocator environment")
    for var in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF"):
        val = os.environ.get(var, "")
        print(f"  {var}={val!r}")
        if "expandable_segments" in val:
            raise fail(
                f"{var} contains expandable_segments. On this ROCm stack that "
                "breaks the allocator (OOM with >170 GiB free). Unset it: "
                f"`unset {var}` and start a fresh container/shell."
            )
    print("  OK: no expandable_segments")

    # --- [2/5] torch build --------------------------------------------------
    print("\n[2/5] PyTorch build")
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - report any import failure plainly
        raise fail(
            f"torch cannot be imported ({exc!r}). On the droplet, run inside "
            "the `epikd` container created by setup_epikd_container.sh; the "
            "host has no torch install."
        )
    hip = getattr(torch.version, "hip", None)
    print(f"  torch            : {torch.__version__}")
    print(f"  torch.version.hip: {hip}")
    print(f"  torch.version.cuda: {getattr(torch.version, 'cuda', None)}")
    if not hip and not args.allow_non_rocm:
        raise fail(
            "torch is NOT a ROCm build (torch.version.hip is empty). You are "
            "probably on the host python or a CUDA/CPU wheel. Use the pinned "
            "image rocm/pytorch:rocm7.14_ubuntu24.04_py3.12_pytorch_release_2.12.0 "
            "via setup_epikd_container.sh. For a deliberate local test only, "
            "re-run with --allow-non-rocm."
        )
    if not hip and args.allow_non_rocm:
        print("  WARNING: non-ROCm torch allowed by --allow-non-rocm (local test only)")

    # --- [3/5] GPU visibility + compute smoke -------------------------------
    print("\n[3/5] GPU visibility and compute")
    if not torch.cuda.is_available():
        raise fail(
            "torch.cuda.is_available() is False, so no GPU is visible. Inside "
            "Docker this means the container was started without "
            "--device=/dev/kfd --device=/dev/dri (see setup_epikd_container.sh). "
            "On the host, verify with: docker run --rm --device=/dev/kfd "
            "--device=/dev/dri rocm/pytorch:rocm7.14_ubuntu24.04_py3.12_"
            "pytorch_release_2.12.0 python3 -c \"import torch; "
            "print(torch.cuda.is_available())\""
        )
    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    total_gb = props.total_memory / (1024**3)
    name = torch.cuda.get_device_name(idx)
    print(f"  device           : cuda:{idx}  {name}")
    print(f"  total VRAM       : {total_gb:.1f} GiB")
    print(f"  device count     : {torch.cuda.device_count()}")
    if total_gb < args.min_vram_gb:
        print(
            f"  WARNING: only {total_gb:.1f} GiB visible, below the "
            f"{args.min_vram_gb:.0f} GiB expectation for an MI300X (191.7 GiB). "
            "Continuing, but check you are on the right droplet/GPU."
        )
    # Small float32 training-step smoke test: forward + backward must be finite.
    torch.manual_seed(17)
    x = torch.randn(512, 512, device="cuda", dtype=torch.float32, requires_grad=True)
    y = (x @ x).sum()
    y.backward()
    torch.cuda.synchronize()
    if not torch.isfinite(y.detach()):
        raise fail("GPU matmul produced a non-finite result.")
    if x.grad is None or not torch.isfinite(x.grad).all():
        raise fail("GPU backward pass produced non-finite gradients.")
    free_b, _ = torch.cuda.mem_get_info(idx)
    print(f"  compute smoke    : matmul + backward finite (free VRAM {free_b / 1024**3:.1f} GiB)")
    print("  OK: GPU compute works")

    # --- [4/5] Python dependencies ------------------------------------------
    print("\n[4/5] Python dependencies")
    for mod_name, attr in (
        ("numpy", "__version__"),
        ("pandas", "__version__"),
        ("scipy", "__version__"),
        ("sklearn", "__version__"),
        ("lightgbm", "__version__"),
        ("matplotlib", "__version__"),
    ):
        try:
            mod = __import__(mod_name)
            print(f"  {mod_name:12s}: {getattr(mod, attr, 'unknown')}")
        except Exception as exc:  # noqa: BLE001
            raise fail(
                f"{mod_name} cannot be imported ({exc!r}). Install the non-torch "
                "deps inside the container: pip install -r requirements-rocm.txt "
                "(never pip-install torch; the ROCm image provides it)."
            )
    print("  OK: dependencies import")

    # --- [5/5] Dataset --------------------------------------------------------
    if args.skip_data:
        print("\n[5/5] Dataset checks skipped by --skip-data")
    else:
        print("\n[5/5] Dataset")
        if not os.path.isfile(PANEL):
            raise fail(f"Panel not found: {PANEL}")
        if not os.path.isfile(ADJACENCY):
            raise fail(f"Adjacency file not found: {ADJACENCY}")
        sha = hashlib.sha256()
        with open(PANEL, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                sha.update(chunk)
        print(f"  panel            : {PANEL} ({os.path.getsize(PANEL) / 1e6:.1f} MB)")
        print(f"  panel sha256     : {sha.hexdigest()}")
        with open(PANEL, "r", encoding="utf-8") as fh:
            header = fh.readline().strip().split(",")
        missing = sorted(REQUIRED_PANEL_COLUMNS - set(header))
        if missing:
            raise fail(f"Panel is missing required columns: {missing}")
        print(f"  panel columns    : OK ({len(header)} columns)")
        import numpy as np

        with np.load(ADJACENCY, allow_pickle=True) as npz:
            keys = list(npz.keys())
            if "W" not in keys or "district_codes" not in keys:
                raise fail(f"Adjacency npz must contain W and district_codes, got {keys}")
            w_shape = npz["W"].shape
            n_codes = len(npz["district_codes"])
        print(f"  adjacency        : W shape {w_shape}, {n_codes} district codes")
        print("  OK: dataset present and well-formed")

    print("\nPREFLIGHT PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
