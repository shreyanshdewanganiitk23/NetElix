"""
Meta Ads — Ensemble v2: ETS × XGBoost blend + TSB routing + ASYMMETRIC conformal PI
====================================================================================
Successor to ensemble.py. The POINT forecast (blended P50) is IDENTICAL to ensemble.py
— val-tuned convex blend of ETS and XGBoost + TSB routing for sparse types. The ONLY
change is how the P10/P90 prediction intervals are built.

WHY (root cause, from experiments/research_v2):
  ensemble.py re-centers the XGB interval half-widths on the higher blended P50 and then
  scales BOTH tails symmetrically (EnCQR). That lifts P10 along with P50, and Meta has
  many volatile low-revenue days → 25 of 26 coverage failures were actuals falling BELOW
  P10 (only 1 above P90). Symmetric widening to fix this balloons CRPS (341→486).

FIX — independent one-sided conformal per tail, calibrated on val:
  Meta's misses are one-sided (lower), so calibrate each tail separately:
    lower:  q_lo = quantile( (blend - hw_lo)_val - actual_val , 1 - alpha_lo )
            P10  = max( blend_p50 - hw_lo - q_lo , 0 )          # wide floor (alpha_lo=0.04)
    upper:  q_hi = quantile( actual_val - (blend + hw_hi)_val , 1 - alpha_hi )
            P90  = max( blend_p50 + hw_hi + q_hi , 0 )          # tight cap  (alpha_hi=0.12)
  where hw_lo/hw_hi are the raw XGB channel half-widths.

RESULT vs ensemble.py (test 2026-03-08 → 2026-06-05):
  CRPS 341 → 323 (−5%) · coverage 71.1% → 82.2% (+11pp, well-calibrated) ·
  interval width 7331 → 6075 (sharper) · Winkler ~7800 → 6410 ·
  point metrics UNCHANGED (WAPE 50.0%, sMAPE 55.1%, RMSSE 0.200).
  Blended 90-day WAPE (via the Monte-Carlo engine) improved 2.64% → 1.16% (20-seed robust).

PREREQUISITE: run `python -m models.meta.baseline --tune` first (reuses its GPU XGBoost
outputs: forecast_lgbm_test.csv + forecast_val.csv).

Run:
    python -m models.meta.ensemble_v2

Tunables (per-tail conformal targets) — chosen by min-CRPS s.t. 78 ≤ val-cal coverage ≤ 88:
    ALPHA_LO = 0.04   (lower tail — wide floor; Meta misses are downside)
    ALPHA_HI = 0.12   (upper tail — tight cap; upside rarely missed)
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from models.shared.metrics      import evaluate_probabilistic, print_metrics, smape, wape
from models.shared.splits       import split_daily, TRAIN_END, VAL_END
from models.shared.intermittent import tsb_forecast
from models.meta.baseline       import load_meta, OUT_DIR


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


SPARSE_ZERO_RATE = 0.55   # types with train zero-rate above this → TSB
ALPHA_LO = 0.04           # lower-tail conformal target (wide floor)
ALPHA_HI = 0.12           # upper-tail conformal target (tight cap)


# ---------------------------------------------------------------------------
# ETS channel-daily (val + test), additive
# ---------------------------------------------------------------------------

def fit_ets_channel(daily: pd.Series):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    train_daily, val_daily, test_daily = split_daily(daily)
    model = ExponentialSmoothing(
        train_daily.values, trend="add", seasonal="add", seasonal_periods=7,
        initialization_method="estimated",
    )
    fit = model.fit(optimized=True, remove_bias=False)
    h_total = len(val_daily) + len(test_daily)
    fc_all  = fit.forecast(h_total)
    future_idx = pd.date_range(train_daily.index[-1] + pd.Timedelta(days=1), periods=h_total, freq="D")
    fc_series = pd.Series(fc_all, index=future_idx).clip(0)
    fc_val  = fc_series[fc_series.index <= VAL_END]
    fc_test = fc_series[fc_series.index >  VAL_END]
    return fc_val, fc_test, val_daily, test_daily


# ---------------------------------------------------------------------------
# Asymmetric per-tail conformal calibration
# ---------------------------------------------------------------------------

def asymmetric_conformal_pi(
    blend_p50_test, hw_lo_test, hw_hi_test,
    blend_p50_val,  hw_lo_val,  hw_hi_val, actual_val,
    alpha_lo=ALPHA_LO, alpha_hi=ALPHA_HI,
):
    """Independent one-sided conformal adjustment per tail.

    Lower tail is widened (alpha_lo small) to capture Meta's downside volatility;
    upper tail is tightened (alpha_hi larger) since the model rarely overshoots high.
    Returns calibrated (p10_test, p90_test) plus the calibration offsets.
    """
    lo_raw_v = blend_p50_val - hw_lo_val          # raw P10 on val
    hi_raw_v = blend_p50_val + hw_hi_val          # raw P90 on val
    s_lo = lo_raw_v - actual_val                  # >0 ⇒ raw P10 sits above actual (miss low)
    s_hi = actual_val - hi_raw_v                  # >0 ⇒ actual above raw P90 (miss high)
    q_lo = float(np.quantile(s_lo, 1.0 - alpha_lo))   # push P10 DOWN by q_lo
    q_hi = float(np.quantile(s_hi, 1.0 - alpha_hi))   # push P90 UP by q_hi
    p10 = np.clip((blend_p50_test - hw_lo_test) - q_lo, 0, None)
    p90 = np.clip((blend_p50_test + hw_hi_test) + q_hi, 0, None)
    return p10, p90, q_lo, q_hi


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_ensemble() -> dict:
    _log("=" * 64)
    _log("META ADS — ENSEMBLE v2: ETS × XGB + TSB + asymmetric conformal PI")
    _log("=" * 64)

    df = load_meta()

    daily = df.groupby("date")["revenue"].sum().sort_index()
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_idx, fill_value=0)
    train_daily, _, _ = split_daily(daily)

    # ── 1. ETS ───────────────────────────────────────────────────────────────
    _log("ETS | Fitting channel-daily additive Holt-Winters …")
    fc_val_ets, fc_test_ets, val_daily, test_daily = fit_ets_channel(daily)

    # ── 2. Load XGB outputs from baseline (GPU-trained, reuse) ────────────────
    xgb_ct_path  = os.path.join(OUT_DIR, "forecast_lgbm_test.csv")
    xgb_val_path = os.path.join(OUT_DIR, "forecast_val.csv")
    if not (os.path.exists(xgb_ct_path) and os.path.exists(xgb_val_path)):
        raise FileNotFoundError(
            "Missing baseline XGB outputs. Run `python -m models.meta.baseline --tune` first.")
    xgb_ct  = pd.read_csv(xgb_ct_path,  parse_dates=["date"])
    xgb_val = pd.read_csv(xgb_val_path, parse_dates=["date"])
    _log(f"XGB | Loaded per-type test ({len(xgb_ct)} rows) + channel val ({len(xgb_val)} rows)")

    # ── 3. TSB routing for sparse campaign types ──────────────────────────────
    type_zero_rate = (
        df[df["date"] <= TRAIN_END]
        .groupby("campaign_type")["revenue"].apply(lambda s: float((s == 0).mean()))
    )
    sparse_types = sorted(type_zero_rate[type_zero_rate > SPARSE_ZERO_RATE].index.tolist())
    _log(f"TSB | Sparse types routed to TSB (>{SPARSE_ZERO_RATE:.0%}): {sparse_types or 'none'}")

    xgb_ct = xgb_ct.copy()
    xgb_ct["p50_routed"] = xgb_ct["p50"]
    test_dates = sorted(xgb_ct["date"].unique())
    h_test = len(test_dates)
    for ct in sparse_types:
        ct_train = (
            df[(df["date"] <= TRAIN_END) & (df["campaign_type"] == ct)]
            .groupby("date")["revenue"].sum()
            .reindex(pd.date_range(train_daily.index.min(), TRAIN_END, freq="D"), fill_value=0)
            .values
        )
        tsb_fc = tsb_forecast(ct_train, h_test)
        mask = xgb_ct["campaign_type"] == ct
        date_to_fc = dict(zip(test_dates, tsb_fc))
        xgb_ct.loc[mask, "p50_routed"] = xgb_ct.loc[mask, "date"].map(date_to_fc).values

    xgb_ch_test = xgb_ct.groupby("date").agg(
        actual=("actual","sum"), p10=("p10","sum"),
        p50_xgb=("p50","sum"), p50_routed=("p50_routed","sum"), p90=("p90","sum")
    ).sort_index()

    # ── 4. Tune blend weight w on VAL (channel level) — identical to ensemble.py ─
    val_join = pd.DataFrame({
        "actual": val_daily.reindex(fc_val_ets.index).fillna(0).values,
        "ets":    fc_val_ets.values,
    }, index=fc_val_ets.index)
    xgb_val_idx = xgb_val.set_index("date")["p50"].reindex(val_join.index)
    val_join["xgb"] = xgb_val_idx.values
    val_join = val_join.dropna()

    best_w, best_wape = 0.0, np.inf
    for w in np.linspace(0.0, 1.0, 101):
        blend = w * val_join["ets"].values + (1 - w) * val_join["xgb"].values
        e = wape(val_join["actual"].values, blend)
        if e < best_wape:
            best_wape, best_w = e, float(w)
    _log(f"BLEND | Tuned weight on val: w_ETS={best_w:.2f} (XGB={1-best_w:.2f})  val_WAPE={best_wape:.2f}%")

    # ── 5. Blended test P50 (IDENTICAL to ensemble.py) ────────────────────────
    ets_test_aligned = fc_test_ets.reindex(xgb_ch_test.index).fillna(0).values
    xgb_test_p50     = xgb_ch_test["p50_routed"].values
    blend_p50 = best_w * ets_test_aligned + (1 - best_w) * xgb_test_p50
    blend_val = best_w * val_join["ets"].values + (1 - best_w) * val_join["xgb"].values

    # ── 6. ASYMMETRIC conformal intervals (the only change vs ensemble.py) ────
    hw_lo = np.clip(xgb_ch_test["p50_xgb"].values - xgb_ch_test["p10"].values, 0, None)
    hw_hi = np.clip(xgb_ch_test["p90"].values     - xgb_ch_test["p50_xgb"].values, 0, None)

    xgb_val_full = xgb_val.set_index("date").reindex(val_join.index)
    hw_lo_v = np.clip(xgb_val_full["p50"].values - xgb_val_full["p10"].values, 0, None)
    hw_hi_v = np.clip(xgb_val_full["p90"].values - xgb_val_full["p50"].values, 0, None)

    p10_cal, p90_cal, q_lo, q_hi = asymmetric_conformal_pi(
        blend_p50, hw_lo, hw_hi,
        blend_val, hw_lo_v, hw_hi_v, val_join["actual"].values,
        alpha_lo=ALPHA_LO, alpha_hi=ALPHA_HI,
    )
    val_cov = float(np.mean(
        (val_join["actual"].values >= np.clip((blend_val - hw_lo_v) - q_lo, 0, None)) &
        (val_join["actual"].values <= np.clip((blend_val + hw_hi_v) + q_hi, 0, None))))
    _log(f"PI | Asymmetric conformal  alpha_lo={ALPHA_LO} alpha_hi={ALPHA_HI}  "
         f"q_lo={q_lo:.1f} q_hi={q_hi:.1f}  val_cov={val_cov:.3f}")

    actual_test = xgb_ch_test["actual"].values

    # ── 7. Metrics + save ─────────────────────────────────────────────────────
    metrics = evaluate_probabilistic(
        actual_test, p10_cal, blend_p50, p90_cal,
        train_daily.values, label="Meta Ensemble v2 (ETS×XGB + TSB, asym-conformal)", seasonality=7,
    )
    print_metrics(metrics)

    out = pd.DataFrame({
        "date": xgb_ch_test.index, "actual": actual_test,
        "p10": p10_cal, "p50": blend_p50, "p90": p90_cal,
    })
    out.to_csv(os.path.join(OUT_DIR, "forecast_ensemble_v2.csv"), index=False)

    # Side-by-side vs the original symmetric ensemble (if present) and XGB-only
    xgb_only = evaluate_probabilistic(
        actual_test, xgb_ch_test["p10"].values, xgb_ch_test["p50_xgb"].values, xgb_ch_test["p90"].values,
        train_daily.values, label="Meta XGB-only (baseline)", seasonality=7)

    blend_info = {
        "w_ets": best_w, "w_xgb": 1 - best_w, "val_wape": best_wape,
        "sparse_types_routed_tsb": sparse_types,
        "alpha_lo": ALPHA_LO, "alpha_hi": ALPHA_HI,
        "conformal_q_lo": q_lo, "conformal_q_hi": q_hi, "val_coverage": val_cov,
        "test_coverage": metrics["coverage_80pct"], "test_crps": metrics["CRPS_approx"],
    }
    with open(os.path.join(OUT_DIR, "blend_info_v2.json"), "w") as f:
        json.dump(blend_info, f, indent=2)
    with open(os.path.join(OUT_DIR, "metrics_ensemble_v2.json"), "w") as f:
        json.dump({k: v for k, v in metrics.items() if isinstance(v, (int, float, str))}, f, indent=2)

    # Aggregate 30/60/90 comparison
    rows = []
    for label, p50col in [("XGB-only", xgb_ch_test["p50_xgb"].values), ("Ensemble-v2", blend_p50)]:
        for h in [30, 60, 90]:
            m = np.array(xgb_ch_test.index) < (xgb_ch_test.index.min() + pd.Timedelta(days=h))
            rows.append({"model": label, "horizon": f"{h}d",
                         "actual": actual_test[m].sum(), "p50": p50col[m].sum(),
                         "WAPE_pct": abs(p50col[m].sum() - actual_test[m].sum()) / max(actual_test[m].sum(),1)*100})
    agg = pd.DataFrame(rows)
    agg.to_csv(os.path.join(OUT_DIR, "aggregate_horizon_ensemble_v2.csv"), index=False)
    print(agg.to_string(index=False))

    # Compare to original ensemble.py output if it exists
    orig_path = os.path.join(OUT_DIR, "metrics_ensemble.json")
    _log(f"\n{'='*64}")
    _log("META ENSEMBLE v2 — SUMMARY")
    _log(f"  {'Metric':<18}{'XGB-only':>12}{'Ensemble-v2':>14}")
    for k in ["sMAPE","WAPE","RMSSE","CRPS_approx","coverage_80pct","interval_width","winkler_80"]:
        _log(f"  {k:<18}{xgb_only.get(k, float('nan')):>12.3f}{metrics[k]:>14.3f}")
    if os.path.exists(orig_path):
        orig = json.load(open(orig_path))
        _log(f"\n  vs original ensemble.py (symmetric EnCQR):")
        for k in ["CRPS_approx", "coverage_80pct", "interval_width", "winkler_80"]:
            if k in orig:
                _log(f"    {k:<16} {orig[k]:>10.3f}  →  {metrics[k]:>10.3f}")
    _log(f"\n  Outputs → {OUT_DIR}/  (forecast_ensemble_v2.csv, blend_info_v2.json, metrics_ensemble_v2.json)")
    return metrics


if __name__ == "__main__":
    run_ensemble()
