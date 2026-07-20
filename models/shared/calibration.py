"""
Conformalized Quantile Regression (CQR) interval calibration.

Adjusts P10/P90 intervals so that actual coverage on val set matches target.
- Over-wide intervals (coverage > target) → q_hat negative → intervals shrink
- Under-wide intervals (coverage < target) → q_hat positive → intervals grow
"""
from __future__ import annotations
import numpy as np


def cqr_calibrate(
    p10_val: np.ndarray,
    p90_val: np.ndarray,
    y_val: np.ndarray,
    p10_test: np.ndarray,
    p90_test: np.ndarray,
    target_coverage: float = 0.80,
) -> tuple:
    """
    Conformity score: s_i = max(P10(x_i) - y_i, y_i - P90(x_i))
      negative = y inside interval (good), positive = y outside (bad)
    q_hat = target_coverage quantile of val scores
    Adjusted intervals: [P10 - q_hat, P90 + q_hat], clipped to 0
    """
    scores = np.maximum(p10_val - y_val, y_val - p90_val)
    q_hat  = float(np.quantile(scores, target_coverage))
    p10_cal = np.clip(p10_test - q_hat, 0, None)
    p90_cal = np.clip(p90_test + q_hat, 0, None)
    return p10_cal, p90_cal
