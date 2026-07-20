"""
GPU detection and device selection.

Scans all GPUs via nvidia-smi, picks the one with most free memory,
and returns device strings for XGBoost (which has native CUDA support
in the standard pip install, unlike LightGBM which needs a custom build).

ETS and CrostonSBA have no GPU implementation — they always run on CPU.
XGBoost quantile models run on GPU when available.
"""
from __future__ import annotations

import subprocess
import time
from typing import Dict, List, Optional


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_gpu_stats() -> List[dict]:
    """Query nvidia-smi for all GPUs. Returns [] if not available."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return []
        gpus = []
        for line in out.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            gpus.append({
                "id":           int(parts[0]),
                "name":         parts[1],
                "mem_total_mb": int(parts[2]),
                "mem_free_mb":  int(parts[3]),
                "util_pct":     int(parts[4]),
            })
        return gpus
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        return []


def pick_best_gpu(min_free_mb: int = 500) -> Optional[int]:
    """Return GPU id with most free memory above the threshold, or None."""
    gpus = get_gpu_stats()
    eligible = [g for g in gpus if g["mem_free_mb"] >= min_free_mb]
    if not eligible:
        return None
    return max(eligible, key=lambda g: g["mem_free_mb"])["id"]


def print_gpu_status() -> None:
    gpus = get_gpu_stats()
    if not gpus:
        _log("GPU scan: no GPUs detected")
        return
    _log(f"{'─'*62}")
    _log(f"  {'GPU':<4} {'Name':<28} {'Free':>8} {'Total':>8} {'Util':>5}")
    _log(f"  {'─'*58}")
    for g in gpus:
        free_pct = g["mem_free_mb"] / g["mem_total_mb"] * 100
        bar = "█" * int(free_pct / 10) + "░" * (10 - int(free_pct / 10))
        _log(
            f"  [{g['id']}]  {g['name']:<28} "
            f"{g['mem_free_mb']:>6}MB {g['mem_total_mb']:>6}MB "
            f"{g['util_pct']:>4}%  [{bar}]"
        )
    _log(f"{'─'*62}")


def get_xgb_device(min_free_mb: int = 500) -> str:
    """
    Return XGBoost device string.
    XGBoost uses device='cuda' or device='cuda:N' for GPU,
    and device='cpu' for CPU. Native CUDA support in standard pip install.
    """
    print_gpu_status()
    gpu_id = pick_best_gpu(min_free_mb=min_free_mb)
    if gpu_id is not None:
        gpus   = get_gpu_stats()
        chosen = next(g for g in gpus if g["id"] == gpu_id)
        device = f"cuda:{gpu_id}"
        _log(
            f"Selected GPU {gpu_id}: {chosen['name']} "
            f"({chosen['mem_free_mb']}MB free / {chosen['mem_total_mb']}MB total) → device='{device}'"
        )
        return device
    else:
        _log("No GPU with sufficient free memory — running XGBoost on CPU")
        return "cpu"
