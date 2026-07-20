"""
Intermittent-demand forecasting methods for sparse / zero-inflated series.

Shared by Meta (sparse campaign types) and Bing (85% zero-revenue rows).
All are numpy — they run on CPU (no GPU implementation exists and these are
tiny computations; GPU would be pure overhead).
"""
from __future__ import annotations

import numpy as np


def tsb_forecast(series: np.ndarray, h: int, alpha: float = 0.1, beta: float = 0.05) -> np.ndarray:
    """
    TSB (Teunter-Syntetos-Babai). Updates demand PROBABILITY every period and
    demand SIZE on demand periods. Unlike Croston/SBA it decays the probability
    when demand stops → correct for paused / obsolescing campaigns (our case).
        forecast = p · z
    """
    nz = series[series > 0]
    if len(nz) == 0:
        return np.zeros(h)
    z = float(nz.mean())
    p = float((series > 0).mean())
    for y in series:
        if y > 0:
            z += alpha * (y - z)
            p += beta * (1.0 - p)
        else:
            p += beta * (0.0 - p)
    return np.full(h, max(p * z, 0.0))


def croston_sba_forecast(series: np.ndarray, h: int, alpha: float = 0.1) -> np.ndarray:
    """
    SBA (Syntetos-Boylan Approximation) — bias-corrected Croston.
        ŷ = (1 - α/2) · (demand_size / inter-demand_interval)
    """
    d_smooth = i_smooth = None
    last_t = None
    for t, y in enumerate(series):
        if y > 0:
            if last_t is None:
                d_smooth, i_smooth = float(y), 1.0
            else:
                interval = t - last_t
                d_smooth = alpha * y + (1 - alpha) * d_smooth
                i_smooth = alpha * interval + (1 - alpha) * i_smooth
            last_t = t
    if last_t is None:
        return np.zeros(h)
    rate = (1 - alpha / 2) * (d_smooth / max(i_smooth, 1e-6))
    return np.full(h, max(rate, 0.0))


def empirical_block_pi(
    train_daily: np.ndarray,
    h: int,
    coverage: float = 0.80,
    block: int = 7,
    n_boot: int = 1000,
    seed: int = 7,
) -> tuple:
    """
    Block-bootstrap prediction interval for an intermittent channel-daily series.
    Resamples contiguous BLOCKS of the training series (preserving the zero /
    non-zero clustering that point methods like Croston ignore), giving honest
    P10/P90 for zero-inflated demand. Returns (p10[h], p90[h]).
    """
    rng = np.random.RandomState(seed)
    n = len(train_daily)
    if n < block + 1:
        lo = np.full(h, np.percentile(train_daily, (1 - coverage) / 2 * 100))
        hi = np.full(h, np.percentile(train_daily, (1 + coverage) / 2 * 100))
        return lo.clip(0), hi.clip(0)

    paths = np.zeros((n_boot, h))
    n_blocks = int(np.ceil(h / block))
    for b in range(n_boot):
        chunks = []
        for _ in range(n_blocks):
            start = rng.randint(0, n - block)
            chunks.append(train_daily[start:start + block])
        paths[b] = np.concatenate(chunks)[:h]

    alpha = (1 - coverage) / 2
    p10 = np.percentile(paths, alpha * 100,       axis=0).clip(0)
    p90 = np.percentile(paths, (1 - alpha) * 100, axis=0).clip(0)
    return p10, p90
