"""
Meta Ads — Baseline models
============================
Two models:

1. ETS  (Holt-Winters, channel-level daily aggregate)
   Meta-specific challenge: only 77% calendar coverage (gaps from paused campaigns).
   Strategy: resample to daily, fill gaps with 0 (true absence of spend/revenue),
   fit ETS with weekly seasonality, bootstrap residuals for intervals.

2. LightGBM-quantile  (campaign-type level global model)
   Meta-specific challenges:
     - `conversions` column is 100% NaN (revenue doubles as the conversion signal)
     - No lag-365 for campaign level (Meta campaigns short-lived, 50% are Lumpy)
     - Forecast at CAMPAIGN-TYPE level (16 campaigns → 7 types), not campaign level
     - lag-365 is replaced by channel-level lag-365 (more stable)

Key EDA facts:
  - ROAS 8.44× (highest of three channels)
  - 50% Lumpy, 37% Erratic campaigns → type-level aggregation is much smoother
  - revenue_ewm7 ρ=0.68, log_spend ρ=0.60, ch_rev_roll7 ρ=0.49
  - Prospecting_DPA + Remarketing_DPA drive the majority of revenue
  - 8 outliers (3σ) concentrated in Dec 2025 and May 2025

Run:
    cd /path/to/NetElix/NetElix
    pip install -r models/requirements.txt
    python models/meta/baseline.py

Outputs (models/meta/outputs/):
    metrics_ets.json
    metrics_lgbm.json
    forecast_ets.csv
    forecast_lgbm_test.csv          (campaign-type level)
    forecast_lgbm_channel.csv       (channel level, summed)
    cv_ets.csv / cv_lgbm.csv
    feature_importance_lgbm.csv
    aggregate_horizon_eval.csv
    plots/
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from models.shared.metrics  import evaluate_probabilistic, print_metrics
from models.shared.splits   import split_daily, rolling_origin_cv, TRAIN_END, VAL_END
from models.shared.features import build_features, available_features
from models.shared.gpu      import get_xgb_device


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

CAN_DIR  = os.path.join(ROOT, "data", "canonical")
OUT_DIR  = os.path.join(ROOT, "models", "meta", "outputs")
PLOT_DIR = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

CHANNEL = "meta"

# Meta campaign types from EDA regex inference
META_TYPES = [
    "Prospecting_Adv_Plus", "Prospecting_DPA", "Remarketing_DPA",
    "Prospecting_Brand", "Remarketing_Brand", "Prospecting",
    "Remarketing", "Generic_Brand", "Generic",
]


# ===========================================================================
# Load
# ===========================================================================

def load_meta() -> pd.DataFrame:
    path = os.path.join(CAN_DIR, "meta_canonical.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    df["revenue"] = df["revenue"].fillna(0)
    df["spend"]   = df["spend"].fillna(0)
    df["conversions"] = np.nan   # 100% NaN by design
    _log(f"Loaded Meta: {len(df):,} rows  {df['date'].min().date()} → {df['date'].max().date()}")
    _log(f"  Campaign types: {sorted(df['campaign_type'].dropna().unique())}")
    return df


# ===========================================================================
# ETS baseline
# ===========================================================================

def run_ets(df: pd.DataFrame) -> dict:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    daily = df.groupby("date")["revenue"].sum().sort_index()
    # Fill missing dates with 0 (campaigns paused = no revenue)
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily    = daily.reindex(full_idx, fill_value=0)

    train_daily, val_daily, test_daily = split_daily(daily)

    _log(f"ETS | Train: {len(train_daily)}d  Val: {len(val_daily)}d  Test: {len(test_daily)}d")
    _log(f"ETS | Zero-rev days in train: {(train_daily==0).sum()} ({(train_daily==0).mean()*100:.1f}%)")
    _log("ETS | Fitting additive Holt-Winters (period=7) …")
    t0 = time.time()
    model = ExponentialSmoothing(
        train_daily.values,
        trend="add",
        seasonal="add",
        seasonal_periods=7,
        initialization_method="estimated",
    )
    fit = model.fit(optimized=True, remove_bias=False)
    _log(f"ETS | Fit done in {time.time()-t0:.1f}s  AIC={fit.aic:.1f}")

    h_total = len(val_daily) + len(test_daily)
    fc_all  = fit.forecast(h_total)
    future_idx = pd.date_range(
        start=train_daily.index[-1] + pd.Timedelta(days=1),
        periods=h_total, freq="D",
    )
    fc_series = pd.Series(fc_all, index=future_idx).clip(0)
    fc_val    = fc_series[fc_series.index <= VAL_END]
    fc_test   = fc_series[fc_series.index >  VAL_END]

    # Bootstrap intervals from val errors
    val_errors = val_daily.values[:len(fc_val)] - fc_val.values[:len(val_daily)]
    val_errors = val_errors[~np.isnan(val_errors)]
    if len(val_errors) > 10:
        q10_err, q90_err = np.percentile(val_errors, 10), np.percentile(val_errors, 90)
    else:
        std = train_daily.std() * 0.2
        q10_err, q90_err = -std, std

    p50_test = fc_test.values
    p10_test = np.clip(p50_test + q10_err, 0, None)
    p90_test = np.clip(p50_test + q90_err, 0, None)
    act_test  = test_daily.reindex(fc_test.index).fillna(0).values

    folds = rolling_origin_cv(daily)
    cv_results = []
    _log(f"ETS | Starting {len(folds)}-fold rolling-origin CV …")
    for fold in folds:
        try:
            fm = ExponentialSmoothing(
                fold.train.values, trend="add", seasonal="add",
                seasonal_periods=7, initialization_method="estimated",
            )
            ff  = fm.fit(optimized=True, remove_bias=False)
            fc  = np.clip(ff.forecast(len(fold.actual)), 0, None)
            act = fold.actual.values
            from models.shared.metrics import smape, wape, rmsse
            r = {
                "fold": fold.fold_n, "origin": str(fold.origin.date()),
                "sMAPE": smape(act, fc[:len(act)]),
                "WAPE":  wape(act, fc[:len(act)]),
                "RMSSE": rmsse(act, fc[:len(act)], fold.train.values, seasonality=7),
            }
            cv_results.append(r)
            _log(f"ETS | CV fold {fold.fold_n} ({fold.origin.date()})  sMAPE={r['sMAPE']:.1f}%  RMSSE={r['RMSSE']:.3f}")
        except Exception as e:
            cv_results.append({"fold": fold.fold_n, "error": str(e)})
            _log(f"ETS | CV fold {fold.fold_n} ERROR: {e}")

    metrics = evaluate_probabilistic(
        act_test, p10_test, p50_test, p90_test,
        train_daily.values, label="ETS Meta Channel-Daily", seasonality=7
    )
    metrics["cv_mean_sMAPE"] = float(np.mean([r["sMAPE"] for r in cv_results if "sMAPE" in r]))
    metrics["cv_mean_RMSSE"] = float(np.mean([r["RMSSE"] for r in cv_results if "RMSSE" in r]))
    print_metrics(metrics)

    pd.DataFrame(cv_results).to_csv(os.path.join(OUT_DIR, "cv_ets.csv"), index=False)
    pd.DataFrame({
        "date": fc_test.index, "actual": act_test,
        "p10": p10_test, "p50": p50_test, "p90": p90_test,
    }).to_csv(os.path.join(OUT_DIR, "forecast_ets.csv"), index=False)

    _plot_ets(train_daily[-60:], val_daily, test_daily, fc_val, fc_test, p10_test, p90_test)
    return metrics


# ===========================================================================
# LightGBM baseline
# ===========================================================================

def run_lgbm(df: pd.DataFrame, tune: bool = False) -> dict:
    """
    XGBoost quantile regression — runs on GPU natively.
    Meta-specific: type-level lag365 replaces sparse campaign-level lag365.
    """
    import xgboost as xgb

    _log("XGB | Detecting GPU …")
    device = get_xgb_device()

    from models.shared.calibration import cqr_calibrate

    _log("XGB | Building features …")
    df_feat, type_vocab = build_features(df)   # deployed forecaster — pristine features (no saturation)
    df_feat["log_revenue"] = np.log1p(df_feat["revenue"])

    # type_rev_lag365 dropped — Meta starts May 2024, so lag365 is NaN for
    # almost all training rows and actively pulled aggregate forecasts too low
    base_feats = available_features(df_feat)
    base_feats = [f for f in base_feats if f != "revenue_lag365"]

    df_train = df_feat[df_feat["date"] <= TRAIN_END].copy()
    df_val   = df_feat[(df_feat["date"] > TRAIN_END) & (df_feat["date"] <= VAL_END)].copy()
    df_test  = df_feat[df_feat["date"] > VAL_END].copy()

    feats = [f for f in base_feats if f in df_train.columns]
    _log(f"XGB | Features: {len(feats)}  Train: {len(df_train):,}  Val: {len(df_val):,}  Test: {len(df_test):,}")

    X_train = df_train[feats].astype(np.float32)
    y_train = df_train["log_revenue"].astype(np.float32)
    X_val   = df_val[feats].astype(np.float32)
    y_val   = df_val["log_revenue"].astype(np.float32)
    X_test  = df_test[feats].astype(np.float32)

    # Use xgb.train() low-level API + DMatrix to avoid XGBoost 3.x CUDA
    # illegal-memory-access bug that occurs with XGBRegressor.predict() on GPU
    if tune:
        from models.shared.optuna_tune import run_study_quantile
        tuned = run_study_quantile(
            X_train.values, y_train.values, X_val.values, y_val.values,
            device=device, n_trials=60, num_boost_round=500,
            out_dir=OUT_DIR, channel="Meta",
        )
        BASE_PARAMS = {"device": device, "tree_method": "hist", **tuned}
    else:
        BASE_PARAMS = dict(
            device           = device,
            tree_method      = "hist",
            eta              = 0.03,
            max_depth        = 5,
            min_child_weight = 10,
            subsample        = 0.8,
            colsample_bytree = 0.75,
            alpha            = 0.1,
        )
        BASE_PARAMS["lambda"] = 0.1

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval   = xgb.DMatrix(X_val,   label=y_val)
    dtest  = xgb.DMatrix(X_test)

    models    = {}
    preds     = {}
    preds_val = {}

    for quantile, label in [(0.1, "P10"), (0.5, "P50"), (0.9, "P90")]:
        _log(f"XGB | Training {label} (quantile_alpha={quantile}) on {device} …")
        t0  = time.time()
        bst = xgb.train(
            {**BASE_PARAMS, "objective": "reg:quantileerror", "quantile_alpha": quantile},
            dtrain,
            num_boost_round = 500,
            evals           = [(dval, "validation_0")],
            callbacks       = [xgb.callback.EarlyStopping(rounds=50, save_best=True, maximize=False)],
            verbose_eval    = 50,
        )
        _log(f"XGB | {label} done — best_iter={bst.best_iteration}  time={time.time()-t0:.1f}s")
        preds[label]     = np.expm1(bst.predict(dtest)).clip(0)
        preds_val[label] = np.expm1(bst.predict(dval)).clip(0)
        models[label]    = bst

    # ── CQR calibration — fix over-wide intervals (baseline coverage 96.7%) ──
    p10_val_raw = preds_val["P10"]
    p90_val_raw = preds_val["P90"]
    df_val_cal  = df_val.copy()
    df_val_cal["p10_v"] = p10_val_raw
    df_val_cal["p90_v"] = p90_val_raw
    ch_val_cal = df_val_cal.groupby("date").agg(
        actual=("revenue", "sum"), p10=("p10_v", "sum"), p90=("p90_v", "sum")
    )

    df_test = df_test.copy()
    df_test["p10"] = preds["P10"]
    df_test["p50"] = preds["P50"]
    df_test["p90"] = preds["P90"]

    ct_test = (
        df_test.groupby(["date", "campaign_type"])
        .agg(actual=("revenue","sum"), p10=("p10","sum"), p50=("p50","sum"), p90=("p90","sum"))
        .reset_index()
    )
    ch_test = ct_test.groupby("date").agg(
        actual=("actual","sum"), p10=("p10","sum"), p50=("p50","sum"), p90=("p90","sum")
    )

    p10_cal, p90_cal = cqr_calibrate(
        ch_val_cal["p10"].values, ch_val_cal["p90"].values, ch_val_cal["actual"].values,
        ch_test["p10"].values,    ch_test["p90"].values,
    )
    ch_test = ch_test.copy()
    ch_test["p10"] = p10_cal
    ch_test["p90"] = p90_cal
    _log(f"XGB | CQR calibrated — target coverage 80%")

    ct_test["p10"] = p10_cal[ct_test.groupby("date").ngroup().values]
    ct_test["p90"] = p90_cal[ct_test.groupby("date").ngroup().values]
    ct_test.to_csv(os.path.join(OUT_DIR, "forecast_lgbm_test.csv"), index=False)
    ch_test.reset_index().to_csv(os.path.join(OUT_DIR, "forecast_lgbm_channel.csv"), index=False)

    train_arr = df_feat[df_feat["date"] <= TRAIN_END].groupby("date")["revenue"].sum().values
    metrics = evaluate_probabilistic(
        ch_test["actual"].values, ch_test["p10"].values,
        ch_test["p50"].values, ch_test["p90"].values,
        train_arr, label="XGBoost Meta Channel-Daily (GPU, CQR-calibrated)", seasonality=7,
    )

    fi_raw = models["P50"].get_score(importance_type="gain")
    fi = pd.Series({f: fi_raw.get(f, 0.0) for f in feats}).sort_values(ascending=False)
    fi.head(20).to_csv(os.path.join(OUT_DIR, "feature_importance_lgbm.csv"), header=["importance"])
    _log(f"XGB | Top 5 features: {list(fi.head(5).index)}")

    print_metrics(metrics)

    # ── Additional artifacts ──────────────────────────────────────────────────
    from models.shared.metrics import smape, wape

    # 1. Val predictions (pre-CQR, channel level)
    p50_val_raw = preds_val["P50"]
    df_val_cal["p50_v"] = p50_val_raw
    ch_val_p50 = df_val_cal.groupby("date")["p50_v"].sum()
    pd.DataFrame({
        "date":   ch_val_cal.index,
        "actual": ch_val_cal["actual"].values,
        "p10":    ch_val_cal["p10"].values,
        "p50":    ch_val_p50.values,
        "p90":    ch_val_cal["p90"].values,
    }).to_csv(os.path.join(OUT_DIR, "forecast_val.csv"), index=False)
    _log("XGB | Saved forecast_val.csv")

    # 2. Per-campaign-type test metrics
    type_rows = []
    for ct, grp in ct_test.groupby("campaign_type"):
        type_rows.append({
            "campaign_type":  ct,
            "sMAPE":          smape(grp["actual"].values, grp["p50"].values),
            "WAPE":           wape(grp["actual"].values,  grp["p50"].values),
            "coverage_80pct": float(np.mean((grp["actual"] >= grp["p10"]) & (grp["actual"] <= grp["p90"]))),
            "mean_actual":    float(grp["actual"].mean()),
            "mean_p50":       float(grp["p50"].mean()),
            "n_days":         len(grp),
        })
    pd.DataFrame(type_rows).to_csv(os.path.join(OUT_DIR, "metrics_by_type.csv"), index=False)
    _log("XGB | Saved metrics_by_type.csv")

    # 3. Residuals breakdown
    res = ch_test.reset_index().copy()
    res["error"]             = res["p50"] - res["actual"]
    res["abs_pct_error"]     = (res["error"].abs() / res["actual"].replace(0, np.nan)) * 100
    res["dow"]               = pd.to_datetime(res["date"]).dt.dayofweek
    res["month"]             = pd.to_datetime(res["date"]).dt.month
    res["in_80pct_interval"] = ((res["actual"] >= res["p10"]) & (res["actual"] <= res["p90"])).astype(int)
    res.to_csv(os.path.join(OUT_DIR, "residuals.csv"), index=False)
    _log("XGB | Saved residuals.csv")

    # 4. CQR calibration info
    scores_cqr = np.maximum(
        ch_val_cal["p10"].values - ch_val_cal["actual"].values,
        ch_val_cal["actual"].values - ch_val_cal["p90"].values,
    )
    q_hat_saved = float(np.quantile(scores_cqr, 0.80))
    pre_cov  = float(np.mean(
        (ch_val_cal["actual"].values >= ch_val_cal["p10"].values) &
        (ch_val_cal["actual"].values <= ch_val_cal["p90"].values)
    ))
    post_cov = float(np.mean(
        (ch_test["actual"].values >= ch_test["p10"].values) &
        (ch_test["actual"].values <= ch_test["p90"].values)
    ))
    with open(os.path.join(OUT_DIR, "calibration.json"), "w") as f:
        json.dump({"q_hat": q_hat_saved, "pre_cqr_val_coverage": pre_cov,
                   "post_cqr_test_coverage": post_cov, "target_coverage": 0.80}, f, indent=2)
    _log(f"XGB | CQR  q_hat={q_hat_saved:.1f}  pre_cov={pre_cov:.3f}  post_cov={post_cov:.3f}")

    # 5. Save trained model files
    for label, bst in models.items():
        bst.save_model(os.path.join(OUT_DIR, f"xgb_{label.lower()}.json"))
    _log("XGB | Models saved → xgb_p10.json / xgb_p50.json / xgb_p90.json")

    # 6. Feature importance for P10 and P90
    for label in ["P10", "P90"]:
        fi_raw_q = models[label].get_score(importance_type="gain")
        fi_q = pd.Series({f: fi_raw_q.get(f, 0.0) for f in feats}).sort_values(ascending=False)
        fi_q.head(20).to_csv(
            os.path.join(OUT_DIR, f"feature_importance_{label.lower()}.csv"), header=["importance"]
        )
    _log("XGB | Feature importance saved for P10, P50, P90")
    # ─────────────────────────────────────────────────────────────────────────

    _plot_lgbm(ch_test, ct_test, fi)
    return metrics


# ===========================================================================
# Plots
# ===========================================================================

def _plot_ets(train_tail, val, test, fc_val, fc_test, p10, p90):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(train_tail.index, train_tail.values, color="gray", lw=1, label="Train tail")
    ax.plot(val.index, val.values, color="steelblue", lw=1.5, label="Val actual")
    ax.plot(fc_val.index[:len(val)], fc_val.values[:len(val)],
            color="orange", lw=1, linestyle="--", label="Val forecast")
    ax.plot(test.index, test.values, color="navy", lw=1.5, label="Test actual")
    ax.plot(fc_test.index, fc_test.values, color="red", lw=1.5, label="Test P50")
    ax.fill_between(fc_test.index, p10, p90, alpha=0.2, color="red", label="P10–P90")
    ax.set_title("Meta ETS — Channel Daily Revenue")
    ax.set_ylabel("Revenue (₹)")
    ax.legend(fontsize=8, ncol=3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "meta_ets_forecast.png"), dpi=150, bbox_inches="tight")
    plt.close()


def _plot_lgbm(ch_test, ct_test, fi):
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    ax = axes[0]
    ax.plot(pd.to_datetime(ch_test.index), ch_test["actual"], color="navy", lw=1.5, label="Actual")
    ax.plot(pd.to_datetime(ch_test.index), ch_test["p50"],    color="red",  lw=1.5, label="P50")
    ax.fill_between(pd.to_datetime(ch_test.index), ch_test["p10"], ch_test["p90"],
                    alpha=0.2, color="red", label="P10–P90")
    ax.set_title("Meta LightGBM — Channel Level (Test)")
    ax.set_ylabel("Revenue (₹)")
    ax.legend(fontsize=8)

    ax = axes[1]
    fi_top = fi.head(15)
    ax.barh(fi_top.index[::-1], fi_top.values[::-1], color="#0082FB")
    ax.set_xlabel("Importance (gain)")
    ax.set_title("Top 15 Feature Importances")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "meta_lgbm_forecast.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Campaign-type breakdown
    types = ct_test["campaign_type"].unique()
    n = len(types)
    fig, axes = plt.subplots((n + 1) // 2, 2, figsize=(14, 3 * ((n + 1) // 2)))
    axes = axes.flatten()
    for i, ct in enumerate(types):
        sub = ct_test[ct_test["campaign_type"] == ct]
        axes[i].plot(pd.to_datetime(sub["date"]), sub["actual"], color="navy", lw=1.5)
        axes[i].plot(pd.to_datetime(sub["date"]), sub["p50"],    color="red",  lw=1.5)
        axes[i].fill_between(pd.to_datetime(sub["date"]), sub["p10"], sub["p90"], alpha=0.2, color="red")
        axes[i].set_title(ct, fontsize=8)
        axes[i].set_ylabel("Revenue", fontsize=7)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Meta LightGBM — by Campaign Type (Test)", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "meta_lgbm_by_type.png"), dpi=150, bbox_inches="tight")
    plt.close()


# ===========================================================================
# Aggregate horizon eval (reuse same helper concept)
# ===========================================================================

def eval_aggregate_horizons(fc_path: str, label: str) -> pd.DataFrame:
    fc = pd.read_csv(fc_path, parse_dates=["date"])
    test_start = fc["date"].min()
    rows = []
    for h in [30, 60, 90]:
        window = fc[fc["date"] < test_start + pd.Timedelta(days=h)]
        if len(window) == 0:
            continue
        rows.append({
            "model": label, "horizon": f"{h}d",
            "actual": window["actual"].sum(),
            "p10": window["p10"].sum(), "p50": window["p50"].sum(), "p90": window["p90"].sum(),
            "WAPE_pct": abs(window["p50"].sum() - window["actual"].sum())
                        / max(window["actual"].sum(), 1) * 100,
        })
    return pd.DataFrame(rows)


# ===========================================================================
# Main
# ===========================================================================

def main():
    t_start = time.time()
    _log("=" * 60)
    _log("META ADS — BASELINE MODELS")
    _log(f"Train → {TRAIN_END.date()}  |  Val → {VAL_END.date()}  |  Test → data end")
    _log("=" * 60)

    df = load_meta()

    _log("\n─── MODEL 1: ETS (Holt-Winters, channel-level) ───")
    ets_metrics = run_ets(df)
    with open(os.path.join(OUT_DIR, "metrics_ets.json"), "w") as f:
        json.dump({k: v for k, v in ets_metrics.items() if isinstance(v, (int, float, str))}, f, indent=2)

    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--tune", action="store_true")
    args, _ = parser.parse_known_args()

    _log("\n─── MODEL 2: XGBoost-Quantile (GPU-accelerated) ───")
    lgbm_metrics = run_lgbm(df, tune=args.tune)
    with open(os.path.join(OUT_DIR, "metrics_lgbm.json"), "w") as f:
        json.dump({k: v for k, v in lgbm_metrics.items() if isinstance(v, (int, float, str))}, f, indent=2)

    _log("\n─── 30 / 60 / 90 DAY AGGREGATE FORECAST ───")
    agg_ets  = eval_aggregate_horizons(os.path.join(OUT_DIR, "forecast_ets.csv"), "ETS")
    agg_lgbm = eval_aggregate_horizons(os.path.join(OUT_DIR, "forecast_lgbm_channel.csv"), "XGBoost")
    agg = pd.concat([agg_ets, agg_lgbm], ignore_index=True)
    print(agg.to_string(index=False))
    agg.to_csv(os.path.join(OUT_DIR, "aggregate_horizon_eval.csv"), index=False)

    total = time.time() - t_start
    _log(f"\n{'='*60}")
    _log("META BASELINE — FINAL SUMMARY")
    _log(f"  {'Metric':<25} {'ETS':>12} {'XGBoost':>12}")
    for key in ["sMAPE", "WAPE", "RMSSE", "coverage_80pct", "CRPS_approx"]:
        ev = ets_metrics.get(key, np.nan)
        lv = lgbm_metrics.get(key, np.nan)
        if isinstance(ev, float) and isinstance(lv, float):
            _log(f"  {key:<25} {ev:>12.3f} {lv:>12.3f}")
    _log(f"\n  Outputs → {OUT_DIR}/")
    _log(f"  Total wall time: {total/60:.1f} min")


if __name__ == "__main__":
    main()
