"""
Evaluation metrics for probabilistic and point forecasts.

All functions accept numpy arrays. Zero-safe implementations throughout.
"""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Point-accuracy metrics
# ---------------------------------------------------------------------------

def smape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Symmetric MAPE. Robust to near-zero actuals unlike standard MAPE."""
    denom = (np.abs(actual) + np.abs(forecast)) / 2.0
    mask  = denom > 0
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs(actual[mask] - forecast[mask]) / denom[mask]) * 100)


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Weighted absolute % error — preferred over MAPE when series has zeros."""
    total = np.sum(np.abs(actual))
    if total == 0:
        return np.nan
    return float(np.sum(np.abs(actual - forecast)) / total * 100)


def rmsse(
    actual: np.ndarray,
    forecast: np.ndarray,
    train: np.ndarray,
    seasonality: int = 1,
) -> float:
    """
    Root-Mean-Squared Scaled Error (M5 competition metric).
    Scales MSE by the naive seasonal in-sample error to make it
    comparable across series of different scales.

    seasonality=1  → naive(t) = y(t-1)   (random-walk baseline)
    seasonality=7  → naive(t) = y(t-7)   (weekly seasonal naive)
    seasonality=365→ naive(t) = y(t-365) (annual seasonal naive)
    """
    mse_model = np.mean((actual - forecast) ** 2)
    naive_err = train[seasonality:] - train[:-seasonality]
    mse_naive = np.mean(naive_err ** 2)
    if mse_naive == 0:
        return np.nan
    return float(np.sqrt(mse_model / mse_naive))


def mae(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - forecast)))


def rmse(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


# ---------------------------------------------------------------------------
# Probabilistic metrics
# ---------------------------------------------------------------------------

def pinball_loss(actual: np.ndarray, forecast: np.ndarray, quantile: float) -> float:
    """
    Quantile / pinball loss at a single quantile level.
    Lower is better. Averaged across observations.
    """
    err = actual - forecast
    loss = np.where(err >= 0, quantile * err, (quantile - 1) * err)
    return float(np.mean(loss))


def crps_from_quantiles(
    actual: np.ndarray,
    quantile_forecasts: Dict[float, np.ndarray],
) -> float:
    """
    Approximate CRPS as the average pinball loss across quantile levels.
    quantile_forecasts: {0.1: array, 0.5: array, 0.9: array, ...}
    The more quantiles provided the better the approximation.
    """
    losses = [
        pinball_loss(actual, q_fcst, q)
        for q, q_fcst in quantile_forecasts.items()
    ]
    return float(np.mean(losses))


def interval_coverage(
    actual: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Empirical coverage: fraction of actuals inside [lower, upper]."""
    inside = (actual >= lower) & (actual <= upper)
    return float(inside.mean() * 100)


def mean_interval_width(lower: np.ndarray, upper: np.ndarray) -> float:
    """Sharpness: average width of the prediction interval."""
    return float(np.mean(upper - lower))


def winkler_score(
    actual: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
) -> float:
    """
    Winkler score for an (1-alpha) prediction interval.
    Penalises both wide intervals and misses.
    Lower is better.
    """
    width = upper - lower
    penalty_low  = 2 / alpha * (lower - actual) * (actual < lower)
    penalty_high = 2 / alpha * (actual - upper) * (actual > upper)
    return float(np.mean(width + penalty_low + penalty_high))


# ---------------------------------------------------------------------------
# Aggregate report
# ---------------------------------------------------------------------------

def evaluate_point(
    actual: np.ndarray,
    forecast_p50: np.ndarray,
    train: np.ndarray,
    label: str = "",
    seasonality: int = 1,
) -> Dict[str, float]:
    """Return all point metrics for a single forecast."""
    return {
        "label":   label,
        "n":       len(actual),
        "MAE":     mae(actual, forecast_p50),
        "RMSE":    rmse(actual, forecast_p50),
        "sMAPE":   smape(actual, forecast_p50),
        "WAPE":    wape(actual, forecast_p50),
        "RMSSE":   rmsse(actual, forecast_p50, train, seasonality),
    }


def evaluate_probabilistic(
    actual: np.ndarray,
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
    train: np.ndarray,
    label: str = "",
    seasonality: int = 1,
) -> Dict[str, float]:
    """Return full probabilistic + point metrics."""
    q_fcsts = {0.1: p10, 0.5: p50, 0.9: p90}
    base = evaluate_point(actual, p50, train, label, seasonality)
    base.update({
        "pinball_P10":    pinball_loss(actual, p10, 0.1),
        "pinball_P50":    pinball_loss(actual, p50, 0.5),
        "pinball_P90":    pinball_loss(actual, p90, 0.9),
        "CRPS_approx":    crps_from_quantiles(actual, q_fcsts),
        "coverage_80pct": interval_coverage(actual, p10, p90),
        "interval_width": mean_interval_width(p10, p90),
        "winkler_80":     winkler_score(actual, p10, p90, alpha=0.2),
    })
    return base


def print_metrics(metrics: Dict[str, float]) -> None:
    label = metrics.get("label", "")
    header = f"  {'─'*50}"
    if label:
        print(f"\n  [{label}]")
    print(header)
    skip = {"label", "n"}
    for k, v in metrics.items():
        if k in skip:
            continue
        if isinstance(v, float):
            print(f"  {k:<22s}: {v:>10.4f}")
        else:
            print(f"  {k:<22s}: {v}")
    print(f"  n={metrics.get('n','?')} observations")
