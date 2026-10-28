#!/usr/bin/env python3
"""Fail closed unless a working ROCm GPU and experiment dependencies are present."""
from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def preflight(allow_local=False, device="cuda"):
    for name in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        value = os.environ.get(name, "")
        if "expandable_segments" in value.lower():
            raise RuntimeError(f"{name} contains expandable_segments; unset it before launching")
    for name in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "matplotlib", "torch"):
        module = importlib.import_module(name)
        print(f"{name}={getattr(module, '__version__', 'unknown')}", flush=True)
    import torch
    hip = getattr(torch.version, "hip", None)
    if not allow_local and (not hip or device != "cuda"):
        raise RuntimeError("Full droplet runs require a ROCm PyTorch build and device=cuda")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("No GPU visible through torch.cuda; check ROCm and Docker device mounts")
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        print(f"device={props.name} vram_gib={props.total_memory / 1024**3:.1f} hip={hip}", flush=True)
        if hip and "MI300" not in props.name.upper():
            print("WARNING: visible ROCm device is not identified as MI300", flush=True)
        x = torch.randn(64, 64, device="cuda", requires_grad=True)
        y = (x @ x).square().mean()
        y.backward()
        torch.cuda.synchronize()
        if not torch.isfinite(y).item() or x.grad is None or not torch.isfinite(x.grad).all().item():
            raise RuntimeError("ROCm GPU forward/backward check returned nonfinite values")
    elif device == "cpu" and not allow_local:
        raise RuntimeError("CPU is permitted only with --allow-local")
    for p in (HERE / "data" / "epikd_monthly_panel_21y.csv", HERE / "data" / "epikd_adjacency_matrix.npz"):
        if not p.is_file() or p.stat().st_size == 0:
            raise RuntimeError(f"Required data file missing or empty: {p}")
    print("PREFLIGHT PASS" + (" (local mode; not ROCm validation)" if allow_local else ""), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-local", action="store_true", help="Allow local CPU/CUDA for development only")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = ap.parse_args()
    try:
        preflight(args.allow_local, args.device)
    except Exception as exc:
        print(f"PREFLIGHT FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
