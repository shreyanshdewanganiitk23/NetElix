"""
EnCQR — Ensemble Conformalized Quantile Regression.
(ref: Jensen et al. 2022, arXiv:2202.08756)

Two ingredients, both aimed at calibrated intervals for NON-STATIONARY series
(our val period Jan–Mar and test period Mar–Jun sit in different seasonal regimes,
which is exactly where plain split-CQR breaks):

  1. ENSEMBLE — train K quantile boosters on bootstrap resamples of the training
     rows and average their predictions in log space. Reduces the variance of the
     quantile estimates themselves (a single GPU quantile booster on a small,
     skewed series produces noisy / over-wide P10–P90 bands).

  2. CONFORMAL INTERVAL SCALING — instead of CQR's additive shift (which does not
     transfer across regimes when the miscalibration is multiplicative, i.e.
     "intervals are 2–3× too wide"), search a single scale `s` applied in units of
     the model's own half-width:
            p10' = p50 - s·(p50 - p10)
            p90' = p50 + s·(p90 - p50)
     `s` is chosen on a calibration set so empirical coverage hits the target.
     Because it scales relative to the model's uncertainty estimate, it adapts to
     heteroscedasticity and transfers across regimes far better than a fixed ±q_hat.

Everything is GPU-resident: boosters use whatever `device` is passed (cuda:N / cpu).
The conformal search is plain numpy (microseconds) so it stays on CPU.
"""
from __future__ import annotations

import numpy as np
import xgboost as xgb


# ---------------------------------------------------------------------------
# 1. Ensemble quantile training
# ---------------------------------------------------------------------------

def train_quantile_ensemble(
    X_train: np.ndarray,
    y_train_log: np.ndarray,
    eval_sets: dict,
    base_params: dict,
    quantiles=(0.1, 0.5, 0.9),
    num_boost_round: int = 400,
    n_boot: int = 5,
    seed_base: int = 100,
    early_stop_eval: str | None = None,
) -> dict:
    """
    Train an ensemble of `n_boot` quantile boosters per quantile on bootstrap
    resamples of the training rows, and return averaged RAW-scale predictions.

    Parameters
    ----------
    X_train, y_train_log : training design matrix and LOG1P target
    eval_sets            : {name: X_array}  design matrices to predict on
    base_params          : xgb.train params (must include device, tree_method,
                           eta, max_depth, etc.)  objective/quantile_alpha are
                           injected here per quantile.
    quantiles            : quantile levels to fit
    n_boot               : ensemble size (bootstrap resamples)
    early_stop_eval      : optional eval-set name to use for early stopping; if
                           None, trains the full num_boost_round (deterministic,
                           preferred for bootstrap members so they stay diverse).

    Returns
    -------
    {quantile: {eval_name: np.ndarray}}   raw-scale (expm1) averaged predictions
    plus key "_models" → {quantile: [boosters]}  (last-fit boosters, for saving)
    """
    n = len(X_train)
    rng = np.random.RandomState(seed_base)
    boot_idx = [rng.randint(0, n, size=n) for _ in range(n_boot)]

    # log-space accumulators
    acc = {q: {name: np.zeros(len(X)) for name, X in eval_sets.items()} for q in quantiles}
    dmats = {name: xgb.DMatrix(X) for name, X in eval_sets.items()}
    last_models = {}

    for q in quantiles:
        params = {**base_params, "objective": "reg:quantileerror", "quantile_alpha": q}
        for b, idx in enumerate(boot_idx):
            dtr = xgb.DMatrix(X_train[idx], label=y_train_log[idx])
            evals, callbacks = [], []
            if early_stop_eval and early_stop_eval in eval_sets:
                evals = [(dmats[early_stop_eval], "es")]
                callbacks = [xgb.callback.EarlyStopping(rounds=40, save_best=True, maximize=False)]
            bst = xgb.train(
                params, dtr,
                num_boost_round=num_boost_round,
                evals=evals, callbacks=callbacks, verbose_eval=False,
            )
            for name, dm in dmats.items():
                acc[q][name] += bst.predict(dm)   # accumulate in log space
            last_models[q] = bst

    out = {q: {name: np.expm1(acc[q][name] / n_boot).clip(0) for name in eval_sets}
           for q in quantiles}
    out["_models"] = last_models
    return out


# ---------------------------------------------------------------------------
# 2. Conformal interval scaling
# ---------------------------------------------------------------------------

def fit_interval_scale(
    p10_cal: np.ndarray,
    p50_cal: np.ndarray,
    p90_cal: np.ndarray,
    y_cal: np.ndarray,
    target_coverage: float = 0.80,
    s_grid: np.ndarray | None = None,
) -> dict:
    """
    Search a single multiplicative scale `s` (in units of model half-width) so
    that empirical coverage on the calibration set is as close as possible to
    target. Tie-break toward the SHARPER (smaller-width) interval.

    Returns {"s": float, "cov_cal": float, "target": float, "grid_lo": .., "grid_hi": ..}
    """
    if s_grid is None:
        s_grid = np.linspace(0.05, 3.0, 296)   # step ≈ 0.01

    half_lo = np.clip(p50_cal - p10_cal, 0, None)
    half_hi = np.clip(p90_cal - p50_cal, 0, None)

    best = None
    for s in s_grid:
        lo = np.clip(p50_cal - s * half_lo, 0, None)
        hi = np.clip(p50_cal + s * half_hi, 0, None)
        cov = float(np.mean((y_cal >= lo) & (y_cal <= hi)))
        width = float(np.mean(hi - lo))
        score = (abs(cov - target_coverage), width)   # primary: hit target, secondary: sharp
        if best is None or score < best[0]:
            best = (score, s, cov)

    return {
        "s":       float(best[1]),
        "cov_cal": float(best[2]),
        "target":  float(target_coverage),
        "grid_lo": float(s_grid[0]),
        "grid_hi": float(s_grid[-1]),
    }


def apply_interval_scale(
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
    s: float,
) -> tuple:
    """Apply a fitted scale to a P10/P50/P90 triple. P50 is unchanged."""
    half_lo = np.clip(p50 - p10, 0, None)
    half_hi = np.clip(p90 - p50, 0, None)
    p10_cal = np.clip(p50 - s * half_lo, 0, None)
    p90_cal = np.clip(p50 + s * half_hi, 0, None)
    return p10_cal, p90_cal


def encqr_calibrate(
    p10_cal: np.ndarray, p50_cal: np.ndarray, p90_cal: np.ndarray, y_cal: np.ndarray,
    p10_test: np.ndarray, p50_test: np.ndarray, p90_test: np.ndarray,
    target_coverage: float = 0.80,
) -> tuple:
    """
    Convenience wrapper: fit interval scale on calibration triple, apply to test.
    Returns (p10_test_cal, p90_test_cal, info_dict).
    """
    info = fit_interval_scale(p10_cal, p50_cal, p90_cal, y_cal, target_coverage)
    p10_t, p90_t = apply_interval_scale(p10_test, p50_test, p90_test, info["s"])
    return p10_t, p90_t, info
