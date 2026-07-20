"""
Bing Ads — Improvement 2: intermittent ensemble + weekly two-stage XGBoost
==========================================================================
NEW model file (does not modify baseline.py). Bing's core problem is data
sparsity (85% zero-revenue rows), not model choice — so this attacks the two
weakest baseline numbers directly:

  MODEL A — INTERMITTENT ENSEMBLE  (CPU; the likely channel winner)
    Baseline CrostonSBA wins on accuracy but its 80% interval covers only 36.7%
    because its bootstrap samples demand SIZES only, ignoring the zero/non-zero
    clustering. Here we:
      • forecast the channel with SBA, TSB, and ETS,
      • blend their P50 with weights tuned on val,
      • build intervals with a BLOCK bootstrap of the channel-daily series
        (preserves zero-inflation), then EnCQR interval-scale on val so 80%
        coverage actually holds.

  MODEL B — WEEKLY TWO-STAGE XGBOOST  (GPU)
    The daily two-stage model failed because only 5 non-zero val rows existed.
    Aggregating to campaign-type × WEEK roughly triples the non-zero density,
    making stage-2 trainable. Forecasts weekly, spreads flat to daily for a
    like-for-like channel-daily comparison.

PREREQUISITE: none (self-contained; reuses canonical data + shared helpers).
Run:  python -m models.bing.improved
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
from models.shared.encqr        import fit_interval_scale, apply_interval_scale
from models.shared.intermittent import tsb_forecast, croston_sba_forecast, empirical_block_pi
from models.shared.gpu          import get_xgb_device
from models.bing.baseline       import load_bing, OUT_DIR


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ===========================================================================
# MODEL A — intermittent ensemble (SBA + TSB + ETS) + block-bootstrap PI
# ===========================================================================

def _ets_channel(daily: pd.Series):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    train_daily, val_daily, test_daily = split_daily(daily)
    model = ExponentialSmoothing(
        train_daily.values + 1, trend="add", seasonal="add", seasonal_periods=7,
        initialization_method="estimated",
    )
    fit = model.fit(optimized=True, remove_bias=False)
    h = len(val_daily) + len(test_daily)
    fc = pd.Series(fit.forecast(h) - 1,
                   index=pd.date_range(train_daily.index[-1] + pd.Timedelta(days=1), periods=h, freq="D")).clip(0)
    return fc[fc.index <= VAL_END], fc[fc.index > VAL_END]


def _campaign_intermittent(df: pd.DataFrame, method, h_total: int) -> np.ndarray:
    """Sum a per-campaign flat intermittent forecast to channel level."""
    full_train_idx = pd.date_range(df["date"].min(), TRAIN_END, freq="D")
    total = np.zeros(h_total)
    for _, grp in df.groupby("campaign_id"):
        camp = grp.set_index("date")["revenue"].reindex(full_train_idx, fill_value=0).values
        total += method(camp, h_total)
    return total


def run_intermittent_ensemble(df: pd.DataFrame) -> dict:
    _log("─── MODEL A: Intermittent ensemble (SBA + TSB + ETS) ───")
    daily = df.groupby("date")["revenue"].sum().sort_index()
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_idx, fill_value=0)
    train_daily, val_daily, test_daily = split_daily(daily)
    h_total = len(val_daily) + len(test_daily)

    # Per-campaign SBA & TSB flat forecasts (cover val+test), then split
    sba_full = _campaign_intermittent(df, croston_sba_forecast, h_total)
    tsb_full = _campaign_intermittent(df, tsb_forecast,         h_total)
    n_val = len(val_daily)
    sba_val, sba_test = sba_full[:n_val], sba_full[n_val:n_val + len(test_daily)]
    tsb_val, tsb_test = tsb_full[:n_val], tsb_full[n_val:n_val + len(test_daily)]

    ets_val_s, ets_test_s = _ets_channel(daily)
    ets_val  = ets_val_s.reindex(val_daily.index).fillna(0).values
    ets_test = ets_test_s.reindex(test_daily.index).fillna(0).values

    act_val, act_test = val_daily.values, test_daily.values
    _log(f"A | SBA/TSB/ETS forecasts built — val={n_val}d test={len(test_daily)}d")

    # Tune convex blend weights on val — MAE instead of WAPE.
    # WAPE divides by sum(actual); Bing val (Jan-Mar 2026) is near-zero revenue
    # so WAPE explodes and the optimizer collapses to whichever model predicts 0.
    # MAE has no denominator so it handles near-zero actuals correctly.
    best = (np.inf, (1/3, 1/3, 1/3))
    grid = np.linspace(0, 1, 21)
    for w1 in grid:
        for w2 in grid:
            if w1 + w2 > 1.0:
                continue
            w3 = 1 - w1 - w2
            blend = w1 * sba_val + w2 * tsb_val + w3 * ets_val
            e = float(np.mean(np.abs(act_val - blend)))  # MAE — safe for near-zero
            if e < best[0]:
                best = (e, (float(w1), float(w2), float(w3)))
    val_mae, (w_sba, w_tsb, w_ets) = best
    _log(f"A | Blend weights (val-tuned, MAE): SBA={w_sba:.2f} TSB={w_tsb:.2f} ETS={w_ets:.2f}  val_MAE={val_mae:.2f}")

    p50_val  = w_sba * sba_val  + w_tsb * tsb_val  + w_ets * ets_val
    p50_test = w_sba * sba_test + w_tsb * tsb_test + w_ets * ets_test

    # Block-bootstrap PI from train daily (preserves zero-inflation)
    p10_b, p90_b = empirical_block_pi(train_daily.values, len(test_daily), coverage=0.80)
    half = (p90_b - p10_b) / 2.0
    p10_raw_test = np.clip(p50_test - half, 0, None)
    p90_raw_test = np.clip(p50_test + half, 0, None)

    # PI calibration on TRAINING TAIL (last 90 days) instead of val.
    # Val (Jan-Mar 2026) had near-zero Bing revenue → block-bootstrap trivially
    # covers 98.5% of val actuals → scale s stays at 1.0 → test coverage 91%.
    # Training tail (Oct-Dec 2025) had real demand, so calibration is meaningful.
    CAL_DAYS = 90
    train_arr  = train_daily.values
    train_fit  = train_arr[:-CAL_DAYS]   # used to fit models
    train_cal  = train_arr[-CAL_DAYS:]   # used to calibrate scale

    # Refit SBA/TSB/ETS on train_fit → forecast CAL_DAYS steps (channel-level)
    from statsmodels.tsa.holtwinters import ExponentialSmoothing as HW
    sba_cal_fc = croston_sba_forecast(train_fit, CAL_DAYS)
    tsb_cal_fc = tsb_forecast(train_fit, CAL_DAYS)
    ets_cal_fc = np.clip(
        HW(train_fit + 1, trend="add", seasonal="add", seasonal_periods=7,
           initialization_method="estimated")
        .fit(optimized=True, remove_bias=False).forecast(CAL_DAYS) - 1, 0, None)
    p50_cal = w_sba * sba_cal_fc + w_tsb * tsb_cal_fc + w_ets * ets_cal_fc

    p10_bc, p90_bc = empirical_block_pi(train_fit, CAL_DAYS, coverage=0.80, seed=11)
    half_c = (p90_bc - p10_bc) / 2.0
    p10_raw_cal = np.clip(p50_cal - half_c, 0, None)
    p90_raw_cal = np.clip(p50_cal + half_c, 0, None)
    scale = fit_interval_scale(p10_raw_cal, p50_cal, p90_raw_cal, train_cal, 0.80)
    p10_test, p90_test = apply_interval_scale(p10_raw_test, p50_test, p90_raw_test, scale["s"])
    _log(f"A | Block-PI + train-tail EnCQR  s={scale['s']:.3f}  train_cal_cov={scale['cov_cal']:.3f}")

    metrics = evaluate_probabilistic(
        act_test, p10_test, p50_test, p90_test,
        train_daily.values, label="Bing Intermittent Ensemble (SBA+TSB+ETS, block-PI+EnCQR)", seasonality=7)
    print_metrics(metrics)

    pd.DataFrame({"date": test_daily.index, "actual": act_test,
                  "p10": p10_test, "p50": p50_test, "p90": p90_test}
                 ).to_csv(os.path.join(OUT_DIR, "forecast_intermittent_ensemble.csv"), index=False)
    with open(os.path.join(OUT_DIR, "ensemble_info.json"), "w") as f:
        json.dump({"w_sba": w_sba, "w_tsb": w_tsb, "w_ets": w_ets, "val_mae": val_mae,
                   "encqr_scale_s": scale["s"], "train_cal_cov": scale["cov_cal"],
                   "test_coverage": metrics["coverage_80pct"]}, f, indent=2)
    with open(os.path.join(OUT_DIR, "metrics_intermittent_ensemble.json"), "w") as f:
        json.dump({k: v for k, v in metrics.items() if isinstance(v, (int, float, str))}, f, indent=2)
    return metrics


# ===========================================================================
# MODEL B — weekly two-stage XGBoost (GPU)
# ===========================================================================

def _build_weekly_type_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to campaign_type × ISO-week, with self-contained weekly features."""
    d = df.copy()
    d["week"] = d["date"].dt.to_period("W").dt.start_time
    agg = d.groupby(["week", "campaign_type"]).agg(
        revenue=("revenue", "sum"), spend=("spend", "sum"),
        clicks=("clicks", "sum"), impressions=("impressions", "sum"),
    ).reset_index().sort_values(["campaign_type", "week"])

    g = agg.groupby("campaign_type")
    agg["log_spend"]    = np.log1p(agg["spend"])
    agg["rev_lag1"]     = g["revenue"].shift(1)
    agg["rev_lag4"]     = g["revenue"].shift(4)
    agg["rev_roll4"]    = g["revenue"].shift(1).rolling(4).mean().reset_index(0, drop=True)
    agg["rev_ewm4"]     = g["revenue"].transform(lambda s: s.shift(1).ewm(span=4).mean())
    agg["roas_lag1"]    = (g["revenue"].shift(1) / g["spend"].shift(1).replace(0, np.nan)).fillna(0)
    woy = agg["week"].dt.isocalendar().week.astype(float)
    agg["sin_woy"] = np.sin(2 * np.pi * woy / 52.0)
    agg["cos_woy"] = np.cos(2 * np.pi * woy / 52.0)
    agg["type_enc"] = agg["campaign_type"].astype("category").cat.codes
    return agg.fillna(0)


def run_weekly_xgb(df: pd.DataFrame) -> dict:
    import xgboost as xgb
    _log("─── MODEL B: Weekly two-stage XGBoost (GPU) ───")
    device = get_xgb_device()

    agg = _build_weekly_type_features(df)
    feats = ["log_spend", "rev_lag1", "rev_lag4", "rev_roll4", "rev_ewm4",
             "roas_lag1", "sin_woy", "cos_woy", "type_enc"]

    tr = agg[agg["week"] <= TRAIN_END]
    vl = agg[(agg["week"] > TRAIN_END) & (agg["week"] <= VAL_END)]
    te = agg[agg["week"] > VAL_END]
    _log(f"B | Weekly rows — train={len(tr)} val={len(vl)} test={len(te)}  "
         f"train non-zero={(tr['revenue']>0).sum()} val non-zero={(vl['revenue']>0).sum()}")

    Xtr, Xvl, Xte = tr[feats].astype(np.float32), vl[feats].astype(np.float32), te[feats].astype(np.float32)
    ctr = (tr["revenue"] > 0).astype(int).values
    cvl = (vl["revenue"] > 0).astype(int).values

    # Stage 1 classifier
    clf_p = dict(device=device, tree_method="hist", eta=0.05, max_depth=3,
                 subsample=0.8, colsample_bytree=0.8, alpha=0.1,
                 objective="binary:logistic", eval_metric="logloss")
    clf_p["lambda"] = 0.1
    clf = xgb.train(clf_p, xgb.DMatrix(Xtr, label=ctr), num_boost_round=200,
                    evals=[(xgb.DMatrix(Xvl, label=cvl), "v")],
                    callbacks=[xgb.callback.EarlyStopping(rounds=25, save_best=True, maximize=False)],
                    verbose_eval=False)
    p_nz_test = clf.predict(xgb.DMatrix(Xte))
    _log(f"B | Classifier best_iter={clf.best_iteration}  test P(nz) mean={p_nz_test.mean():.3f}")

    # Stage 2 quantile on non-zero weekly rows
    nz = tr["revenue"] > 0
    Xtr_nz = tr.loc[nz, feats].astype(np.float32)
    ytr_nz = np.log1p(tr.loc[nz, "revenue"].astype(np.float32))
    nz_v = vl["revenue"] > 0
    base_q = dict(device=device, tree_method="hist", eta=0.05, max_depth=3,
                  min_child_weight=3, subsample=0.8, colsample_bytree=0.8, alpha=0.1)
    base_q["lambda"] = 0.1
    dnz = xgb.DMatrix(Xtr_nz, label=ytr_nz)
    dte = xgb.DMatrix(Xte)
    preds = {}
    for q, lab in [(0.1, "P10"), (0.5, "P50"), (0.9, "P90")]:
        es = [(xgb.DMatrix(vl.loc[nz_v, feats].astype(np.float32),
                           label=np.log1p(vl.loc[nz_v, "revenue"].astype(np.float32))), "v")] if nz_v.sum() >= 8 else []
        cb = [xgb.callback.EarlyStopping(rounds=30, save_best=True, maximize=False)] if es else []
        bst = xgb.train({**base_q, "objective": "reg:quantileerror", "quantile_alpha": q},
                        dnz, num_boost_round=300, evals=es, callbacks=cb, verbose_eval=False)
        preds[lab] = np.expm1(bst.predict(dte)).clip(0)

    # Mixture: gate weekly P50/P10 by P(non-zero)
    te = te.copy()
    te["p10"] = np.where(p_nz_test > 0.10, preds["P10"], 0.0) * p_nz_test
    te["p50"] = np.where(p_nz_test > 0.50, preds["P50"], 0.0)
    te["p90"] = preds["P90"]

    # Channel weekly → spread flat to daily for like-for-like comparison
    ch_week = te.groupby("week").agg(p10=("p10","sum"), p50=("p50","sum"), p90=("p90","sum")).sort_index()
    daily = df.groupby("date")["revenue"].sum().sort_index()
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    _, _, test_daily = split_daily(daily.reindex(full_idx, fill_value=0))

    rows = []
    for d in test_daily.index:
        wk = pd.Timestamp(d).to_period("W").start_time
        if wk in ch_week.index:
            r = ch_week.loc[wk]
            rows.append((r["p10"]/7, r["p50"]/7, r["p90"]/7))
        else:
            rows.append((0.0, 0.0, 0.0))
    arr = np.array(rows)
    p10_d, p50_d, p90_d = arr[:, 0], arr[:, 1], arr[:, 2]
    act_test = test_daily.values
    train_daily = daily.reindex(full_idx, fill_value=0)[lambda s: s.index <= TRAIN_END].values

    metrics = evaluate_probabilistic(
        act_test, p10_d, p50_d, p90_d, train_daily,
        label="Bing Weekly Two-Stage XGBoost (GPU)", seasonality=7)
    print_metrics(metrics)
    pd.DataFrame({"date": test_daily.index, "actual": act_test,
                  "p10": p10_d, "p50": p50_d, "p90": p90_d}
                 ).to_csv(os.path.join(OUT_DIR, "forecast_weekly_xgb.csv"), index=False)
    with open(os.path.join(OUT_DIR, "metrics_weekly_xgb.json"), "w") as f:
        json.dump({k: v for k, v in metrics.items() if isinstance(v, (int, float, str))}, f, indent=2)
    return metrics


# ===========================================================================
# Main
# ===========================================================================

def main():
    t0 = time.time()
    _log("=" * 60)
    _log("BING ADS — IMPROVEMENT 2")
    _log("=" * 60)
    df = load_bing()

    m_ens = run_intermittent_ensemble(df)
    m_wk  = run_weekly_xgb(df)

    _log(f"\n{'='*60}")
    _log("BING IMPROVEMENT 2 — SUMMARY")
    _log(f"  {'Metric':<18}{'IntEnsembleA':>14}{'WeeklyXGB-B':>14}")
    for k in ["sMAPE","WAPE","RMSSE","CRPS_approx","coverage_80pct"]:
        _log(f"  {k:<18}{m_ens[k]:>14.3f}{m_wk[k]:>14.3f}")
    _log(f"\n  Outputs → {OUT_DIR}/")
    _log(f"  Total wall time: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
