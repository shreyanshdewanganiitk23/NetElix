"""
Bing / Microsoft Ads — Baseline models
========================================
Three models (Bing needs special handling due to 85% zero-revenue rows):

1. CrostonSBA  (statsforecast)
   Intermittent-demand model — explicitly handles the zeros.
   Trained per campaign; aggregated to channel level.
   No native PI → bootstrap interval from in-sample residuals.

2. ETS  (Holt-Winters, channel-level)
   Fits on the aggregated channel daily series (much smoother at this level).
   Zero rate drops from 85% campaign-level to ~40% channel-level.
   Uses additive model (zeros make multiplicative unstable).

3. LightGBM-quantile  (Tweedie-friendly setup)
   Trains on campaign-type × day level (4 types: Search, Shopping, PerformanceMax, Audience).
   Bing Search = 99% of revenue → model effectively a Search-forecaster.
   Uses Tweedie-compatible log1p target.
   No lag-365 for Bing (only ~740 days, 365-day lag leaves only ~375 training points).

Key EDA facts:
  - ROAS 4.36× | 85% campaign-level zero-revenue rows
  - 67% Lumpy, 33% Intermittent campaigns (all non-Smooth)
  - Search = 99% of revenue; Audience = 0 revenue
  - SMA-28 is the best naive baseline (sMAPE 114%, RMSSE 0.45)
  - 17 outliers concentrated around Nov 19–27 (Black Friday week)
  - revenue_roll7_mean ρ=0.65, revenue_ewm7 ρ=0.61 (strongest predictors)

Run:
    cd /path/to/NetElix/NetElix
    pip install -r models/requirements.txt
    python models/bing/baseline.py

Outputs (models/bing/outputs/):
    metrics_sba.json
    metrics_ets.json
    metrics_lgbm.json
    forecast_sba.csv
    forecast_ets.csv
    forecast_lgbm_test.csv      (campaign-type level)
    forecast_lgbm_channel.csv
    cv_*.csv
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

from models.shared.metrics  import evaluate_probabilistic, evaluate_point, print_metrics
from models.shared.splits   import split_daily, rolling_origin_cv, TRAIN_END, VAL_END
from models.shared.features import build_features, available_features
from models.shared.gpu      import get_xgb_device


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

CAN_DIR  = os.path.join(ROOT, "data", "canonical")
OUT_DIR  = os.path.join(ROOT, "models", "bing", "outputs")
PLOT_DIR = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

CHANNEL = "bing"
BING_TYPES = ["Search", "Shopping", "PerformanceMax", "Audience"]
# Audience has zero revenue — included in training but not expected to forecast revenue


# ===========================================================================
# Load
# ===========================================================================

def load_bing() -> pd.DataFrame:
    path = os.path.join(CAN_DIR, "bing_canonical.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    df["revenue"] = df["revenue"].fillna(0)
    df["spend"]   = df["spend"].fillna(0)
    _log(f"Loaded Bing: {len(df):,} rows  {df['date'].min().date()} → {df['date'].max().date()}")
    _log(f"  Campaign types: {df['campaign_type'].value_counts().to_dict()}")
    _log(f"  Zero-revenue rows: {(df['revenue']==0).mean()*100:.1f}%")
    return df


# ===========================================================================
# 1. Croston SBA  (manual implementation — no statsforecast dependency)
# ===========================================================================

def croston_sba_forecast(series: np.ndarray, h: int) -> np.ndarray:
    """
    SBA (Syntetos-Boylan Approximation) — bias-corrected Croston.
    Returns a flat forecast of length h.

    SBA: ŷ = (1 - α/2) · (demand_size / inter-demand_interval)
    where demand_size and inter-demand_interval are estimated via
    separate exponential smoothing on non-zero demand occasions.
    """
    alpha = 0.1   # smoothing factor (low = stable on sparse series)

    demands  = []
    intervals = []
    last_demand_t = None

    # Initialise from first non-zero
    for t, y in enumerate(series):
        if y > 0:
            if last_demand_t is None:
                # First demand: initialise
                d_smooth = float(y)
                i_smooth = 1.0
            else:
                interval = t - last_demand_t
                d_smooth = alpha * y              + (1 - alpha) * d_smooth
                i_smooth = alpha * interval       + (1 - alpha) * i_smooth
            last_demand_t = t

    if last_demand_t is None:
        # All zeros — forecast zero
        return np.zeros(h)

    # SBA correction
    sba_rate = (1 - alpha / 2) * (d_smooth / max(i_smooth, 1e-6))
    sba_rate = max(sba_rate, 0)
    return np.full(h, sba_rate)


def croston_sba_pi(
    train: np.ndarray,
    forecast: np.ndarray,
    coverage: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Bootstrap prediction interval for Croston/SBA.
    Uses the empirical distribution of in-sample (non-zero) demand sizes.
    """
    demands = train[train > 0]
    if len(demands) < 5:
        # Default to ±50% around the point forecast
        lower = forecast * (1 - (1 - coverage))
        upper = forecast * (1 + (1 - coverage))
        return np.clip(lower, 0, None), np.clip(upper, 0, None)

    # Bootstrap
    n_boot = 500
    h = len(forecast)
    boots = np.zeros((n_boot, h))
    for b in range(n_boot):
        sampled = np.random.choice(demands, size=h, replace=True)
        boots[b] = sampled

    alpha = (1 - coverage) / 2
    lower = np.percentile(boots, alpha * 100,       axis=0).clip(0)
    upper = np.percentile(boots, (1 - alpha) * 100, axis=0).clip(0)
    return lower, upper


def run_sba(df: pd.DataFrame) -> dict:
    _log(f"SBA | Fitting CrostonSBA per campaign ({df['campaign_id'].nunique()} campaigns) …")
    t0 = time.time()

    daily = df.groupby("date")["revenue"].sum().sort_index()
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily    = daily.reindex(full_idx, fill_value=0)

    train_daily, val_daily, test_daily = split_daily(daily)
    test_dates = test_daily.index

    # Forecast at campaign level, sum to channel
    campaign_fc = {}
    for i, (cid, grp) in enumerate(df.groupby("campaign_id")):
        camp_rev   = grp.set_index("date")["revenue"].reindex(full_idx, fill_value=0)
        camp_train = camp_rev[camp_rev.index <= TRAIN_END].values
        fc = croston_sba_forecast(camp_train, len(test_daily))
        campaign_fc[cid] = fc
        if (i + 1) % 5 == 0 or (i + 1) == df["campaign_id"].nunique():
            _log(f"SBA | {i+1}/{df['campaign_id'].nunique()} campaigns fit")

    # Channel-level forecast = sum over campaigns
    if campaign_fc:
        p50_test = np.sum(list(campaign_fc.values()), axis=0)[:len(test_daily)]
    else:
        p50_test = np.zeros(len(test_daily))

    act_test = test_daily.values

    # Bootstrap PI on the channel-level forecast
    p10_test, p90_test = croston_sba_pi(train_daily.values, p50_test, coverage=0.8)

    metrics = evaluate_probabilistic(
        act_test, p10_test, p50_test, p90_test,
        train_daily.values, label="CrostonSBA Bing Channel-Daily", seasonality=1
    )
    print_metrics(metrics)

    pd.DataFrame({
        "date": test_dates, "actual": act_test,
        "p10": p10_test, "p50": p50_test, "p90": p90_test,
    }).to_csv(os.path.join(OUT_DIR, "forecast_sba.csv"), index=False)

    _plot_channel(train_daily[-60:], val_daily, test_daily, p50_test, p10_test, p90_test,
                  "Bing CrostonSBA — Channel Level", "bing_sba_forecast.png")
    return metrics


# ===========================================================================
# 2. ETS baseline
# ===========================================================================

def run_ets(df: pd.DataFrame) -> dict:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    daily = df.groupby("date")["revenue"].sum().sort_index()
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily    = daily.reindex(full_idx, fill_value=0)

    train_daily, val_daily, test_daily = split_daily(daily)
    _log(f"ETS | Train: {len(train_daily)}d  Val: {len(val_daily)}d  Test: {len(test_daily)}d")
    _log(f"ETS | Channel-level zero rate: {(train_daily==0).mean()*100:.1f}%  (much lower than campaign-level 85%)")
    _log("ETS | Fitting additive Holt-Winters (+1 shift, period=7) …")
    t0 = time.time()
    model = ExponentialSmoothing(
        train_daily.values + 1,   # +1 shift so multiplicative seasonal can work
        trend="add", seasonal="add", seasonal_periods=7,
        initialization_method="estimated",
    )
    fit = model.fit(optimized=True, remove_bias=False)
    _log(f"ETS | Fit done in {time.time()-t0:.1f}s  AIC={fit.aic:.1f}")

    h_total = len(val_daily) + len(test_daily)
    fc_all  = fit.forecast(h_total) - 1
    future_idx = pd.date_range(
        train_daily.index[-1] + pd.Timedelta(days=1), periods=h_total, freq="D"
    )
    fc_series = pd.Series(fc_all, index=future_idx).clip(0)
    fc_val    = fc_series[fc_series.index <= VAL_END]
    fc_test   = fc_series[fc_series.index >  VAL_END]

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
                fold.train.values + 1, trend="add", seasonal="add",
                seasonal_periods=7, initialization_method="estimated",
            )
            ff  = fm.fit(optimized=True, remove_bias=False)
            fc  = np.clip((ff.forecast(len(fold.actual)) - 1), 0, None)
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
        train_daily.values, label="ETS Bing Channel-Daily", seasonality=7
    )
    metrics["cv_mean_sMAPE"] = float(np.mean([r["sMAPE"] for r in cv_results if "sMAPE" in r]))
    metrics["cv_mean_RMSSE"] = float(np.mean([r["RMSSE"] for r in cv_results if "RMSSE" in r]))
    print_metrics(metrics)

    pd.DataFrame(cv_results).to_csv(os.path.join(OUT_DIR, "cv_ets.csv"), index=False)
    pd.DataFrame({
        "date": fc_test.index, "actual": act_test,
        "p10": p10_test, "p50": p50_test, "p90": p90_test,
    }).to_csv(os.path.join(OUT_DIR, "forecast_ets.csv"), index=False)

    _plot_channel(train_daily[-60:], val_daily, test_daily, p50_test, p10_test, p90_test,
                  "Bing ETS — Channel Level", "bing_ets_forecast.png")
    return metrics


# ===========================================================================
# 3. LightGBM baseline
# ===========================================================================

def _agg_to_type_level(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate campaign-level rows to campaign_type × day.
    Fixes train < val row imbalance caused by sparse campaign activity.
    4 types (Search, Shopping, PerformanceMax, Audience) instead of 28 campaigns.
    """
    agg = (
        df.groupby(["date", "campaign_type"])
        .agg(
            channel     = ("channel",     "first"),
            spend       = ("spend",       "sum"),
            revenue     = ("revenue",     "sum"),
            clicks      = ("clicks",      "sum"),
            impressions = ("impressions", "sum"),
            budget      = ("budget",      "sum"),
        )
        .reset_index()
    )
    agg["campaign_id"] = agg["campaign_type"]  # synthetic ID for feature builder
    return agg


def run_lgbm(df: pd.DataFrame, tune: bool = False) -> dict:
    """
    Two-stage XGBoost for Bing's 85% zero-revenue series.

    Stage 1: XGBClassifier  → P(revenue > 0) per campaign-type-day
    Stage 2: XGBRegressor quantile trained on non-zero rows only
             → P10 / P50 / P90 of revenue given revenue > 0

    Combination (mixture model):
      P10_final = 0                   if P(non_zero) <= 0.10
                  P10_nonzero         otherwise
      P50_final = 0                   if P(non_zero) <= 0.50
                  P50_nonzero         otherwise
      P90_final = P90_nonzero         (always show upper bound)

    Input is aggregated to campaign_type × day before feature building.
    """
    import xgboost as xgb
    from models.shared.calibration import cqr_calibrate

    _log("XGB | Detecting GPU …")
    device = get_xgb_device()

    # ── Aggregate to type level (4 types instead of 28 campaigns) ────────────
    _log("XGB | Aggregating to campaign_type × day …")
    df_type = _agg_to_type_level(df)

    _log("XGB | Building features …")
    df_feat, type_vocab = build_features(df_type)
    df_feat["log_revenue"] = np.log1p(df_feat["revenue"])
    df_feat["has_revenue"]  = (df_feat["revenue"] > 0).astype(np.int8)

    feats = [f for f in available_features(df_feat) if "lag365" not in f]

    df_train = df_feat[df_feat["date"] <= TRAIN_END].copy()
    df_val   = df_feat[(df_feat["date"] > TRAIN_END) & (df_feat["date"] <= VAL_END)].copy()
    df_test  = df_feat[df_feat["date"] > VAL_END].copy()

    feats = [f for f in feats if f in df_train.columns]
    _log(f"XGB | After type-agg — Train: {len(df_train):,}  Val: {len(df_val):,}  Test: {len(df_test):,}")

    X_train = df_train[feats].astype(np.float32)
    y_train = df_train["log_revenue"].astype(np.float32)
    c_train = df_train["has_revenue"]
    X_val   = df_val[feats].astype(np.float32)
    y_val_s = df_val["log_revenue"].astype(np.float32)
    c_val   = df_val["has_revenue"]
    X_test  = df_test[feats].astype(np.float32)

    # Use xgb.train() low-level API + DMatrix to avoid XGBoost 3.x CUDA
    # illegal-memory-access bug that occurs with XGBRegressor/XGBClassifier.predict() on GPU

    # ── Stage 1: Binary classifier (xgb.train, binary:logistic) ─────────────
    _log("XGB | Stage 1 — Training zero / non-zero classifier …")
    t0 = time.time()
    if tune:
        from models.shared.optuna_tune import run_study_classifier
        clf_params = run_study_classifier(
            X_train.values, c_train.values, X_val.values, c_val.values,
            device=device, n_trials=40, out_dir=OUT_DIR, channel="Bing-clf",
        )
        clf_params["device"] = device
        clf_params["tree_method"] = "hist"
    else:
        clf_params = dict(device=device, tree_method="hist", eta=0.05, max_depth=4,
                          subsample=0.8, colsample_bytree=0.8, alpha=0.1,
                          objective="binary:logistic", eval_metric="logloss")
        clf_params["lambda"] = 0.1
    dc_train = xgb.DMatrix(X_train, label=c_train)
    dc_val   = xgb.DMatrix(X_val,   label=c_val)
    dc_test  = xgb.DMatrix(X_test)
    clf_bst  = xgb.train(
        clf_params, dc_train,
        num_boost_round = 300,
        evals           = [(dc_val, "validation_0")],
        callbacks       = [xgb.callback.EarlyStopping(rounds=30, save_best=True, maximize=False)],
        verbose_eval    = 50,
    )
    p_nz_val  = clf_bst.predict(dc_val)    # binary:logistic → probabilities directly
    p_nz_test = clf_bst.predict(dc_test)
    _log(f"XGB | Classifier done — best_iter={clf_bst.best_iteration}  time={time.time()-t0:.1f}s")
    _log(f"XGB | Val P(non-zero): mean={p_nz_val.mean():.3f}  min={p_nz_val.min():.3f}  max={p_nz_val.max():.3f}")

    # ── Stage 2: Quantile regressors on non-zero rows only ────────────────────
    nz_tr = (df_train["revenue"] > 0).values
    nz_vl = (df_val["revenue"]   > 0).values
    X_train_nz = X_train[nz_tr];  y_train_nz = y_train[nz_tr]
    X_val_nz   = X_val[nz_vl];    y_val_nz   = y_val_s[nz_vl]
    _log(f"XGB | Non-zero rows — Train: {nz_tr.sum():,}  Val: {nz_vl.sum():,}")

    if tune and nz_vl.sum() >= 20:
        from models.shared.optuna_tune import run_study_quantile
        tuned_q = run_study_quantile(
            X_train_nz.values, y_train_nz.values, X_val_nz.values, y_val_nz.values,
            device=device, n_trials=50, num_boost_round=400,
            out_dir=OUT_DIR, channel="Bing-stage2",
        )
        BASE_Q = {"device": device, "tree_method": "hist", **tuned_q}
    else:
        if tune:
            _log("XGB | Stage 2 Optuna skipped — only "
                 f"{nz_vl.sum()} non-zero val rows (need ≥20 for reliable tuning)")
        BASE_Q = dict(device=device, tree_method="hist", eta=0.03, max_depth=4,
                      min_child_weight=5, subsample=0.8, colsample_bytree=0.8, alpha=0.15)
        BASE_Q["lambda"] = 0.15

    dnz_train = xgb.DMatrix(X_train_nz, label=y_train_nz)
    dnz_val   = xgb.DMatrix(X_val_nz,   label=y_val_nz)
    dtest_q   = xgb.DMatrix(X_test)
    dval_q    = xgb.DMatrix(X_val)   # full val for mixture combination

    models        = {}
    preds_raw     = {}
    preds_val_raw = {}

    for quantile, label in [(0.1, "P10"), (0.5, "P50"), (0.9, "P90")]:
        _log(f"XGB | Stage 2 — {label} (quantile_alpha={quantile}) on non-zero rows …")
        t0  = time.time()
        bst = xgb.train(
            {**BASE_Q, "objective": "reg:quantileerror", "quantile_alpha": quantile},
            dnz_train,
            num_boost_round = 400,
            evals           = [(dnz_val, "validation_0")],
            callbacks       = [xgb.callback.EarlyStopping(rounds=50, save_best=True, maximize=False)],
            verbose_eval    = 50,
        )
        _log(f"XGB | {label} done — best_iter={bst.best_iteration}  time={time.time()-t0:.1f}s")
        preds_raw[label]     = np.expm1(bst.predict(dtest_q)).clip(0)
        preds_val_raw[label] = np.expm1(bst.predict(dval_q)).clip(0)
        models[label]        = bst

    # ── Mixture combination ───────────────────────────────────────────────────
    preds = {
        "P10": np.where(p_nz_test > 0.10, preds_raw["P10"], 0.0),
        "P50": np.where(p_nz_test > 0.50, preds_raw["P50"], 0.0),
        "P90": preds_raw["P90"],   # always show upper bound
    }

    # ── CQR calibration on val ───────────────────────────────────────────────
    p10_val_full = np.where(p_nz_val > 0.10, preds_val_raw["P10"], 0.0)
    p90_val_full = preds_val_raw["P90"]
    df_val_cal   = df_val.copy()
    df_val_cal["p10_v"] = p10_val_full
    df_val_cal["p90_v"] = p90_val_full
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
        train_arr, label="XGBoost Bing Two-Stage (GPU, CQR-calibrated)", seasonality=7,
    )

    fi_raw = models["P50"].get_score(importance_type="gain")
    fi = pd.Series({f: fi_raw.get(f, 0.0) for f in feats}).sort_values(ascending=False)
    fi.head(20).to_csv(os.path.join(OUT_DIR, "feature_importance_lgbm.csv"), header=["importance"])
    _log(f"XGB | Top 5 features: {list(fi.head(5).index)}")
    print_metrics(metrics)

    # ── Additional artifacts ──────────────────────────────────────────────────
    from models.shared.metrics import smape, wape

    # 1. Val predictions (pre-CQR, channel level, mixture-combined)
    p50_val_full = np.where(p_nz_val > 0.50, preds_val_raw["P50"], 0.0)
    df_val_cal["p50_v"] = p50_val_full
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
            "zero_rate":      float((grp["actual"] == 0).mean()),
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
    res["actual_is_zero"]    = (res["actual"] == 0).astype(int)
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

    # 5. Save trained model files (classifier + 3 quantile models)
    clf_bst.save_model(os.path.join(OUT_DIR, "xgb_classifier.json"))
    for label, bst_q in models.items():
        bst_q.save_model(os.path.join(OUT_DIR, f"xgb_{label.lower()}.json"))
    _log("XGB | Models saved → xgb_classifier.json / xgb_p10.json / xgb_p50.json / xgb_p90.json")

    # 6. Feature importance for P10 and P90
    for label in ["P10", "P90"]:
        fi_q_raw = models[label].get_score(importance_type="gain")
        fi_q = pd.Series({f: fi_q_raw.get(f, 0.0) for f in feats}).sort_values(ascending=False)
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

def _plot_channel(train_tail, val, test, p50, p10, p90, title, filename):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(train_tail.index, train_tail.values, color="gray", lw=1, label="Train tail")
    ax.plot(val.index, val.values, color="steelblue", lw=1.5, label="Val actual")
    ax.plot(test.index, p50, color="red", lw=1.5, label="Test P50")
    ax.plot(test.index, test.values, color="navy", lw=1.5, label="Test actual")
    ax.fill_between(test.index, p10, p90, alpha=0.2, color="red", label="P10–P90")
    ax.set_title(title)
    ax.set_ylabel("Revenue (₹)")
    ax.legend(fontsize=8, ncol=3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()


def _plot_lgbm(ch_test, ct_test, fi):
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    ax = axes[0]
    ax.plot(pd.to_datetime(ch_test.index), ch_test["actual"], color="navy", lw=1.5, label="Actual")
    ax.plot(pd.to_datetime(ch_test.index), ch_test["p50"],    color="red",  lw=1.5, label="P50")
    ax.fill_between(pd.to_datetime(ch_test.index), ch_test["p10"], ch_test["p90"],
                    alpha=0.2, color="red", label="P10–P90")
    ax.set_title("Bing LightGBM — Channel (Test)")
    ax.set_ylabel("Revenue (₹)")
    ax.legend(fontsize=8)

    ax = axes[1]
    fi_top = fi.head(15)
    ax.barh(fi_top.index[::-1], fi_top.values[::-1], color="#00809D")
    ax.set_xlabel("Importance (gain)")
    ax.set_title("Top 15 Feature Importances")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "bing_lgbm_forecast.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Campaign-type breakdown
    types = ct_test["campaign_type"].unique()
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes = axes.flatten()
    for i, ct in enumerate(types[:4]):
        sub = ct_test[ct_test["campaign_type"] == ct]
        axes[i].plot(pd.to_datetime(sub["date"]), sub["actual"], color="navy", lw=1.5, label="Actual")
        axes[i].plot(pd.to_datetime(sub["date"]), sub["p50"],    color="red",  lw=1.5, label="P50")
        axes[i].fill_between(pd.to_datetime(sub["date"]), sub["p10"], sub["p90"],
                              alpha=0.2, color="red")
        axes[i].set_title(ct, fontsize=9)
        axes[i].set_ylabel("Revenue", fontsize=8)
        axes[i].legend(fontsize=7)
    for j in range(min(i + 1, 4), 4):
        axes[j].set_visible(False)
    fig.suptitle("Bing LightGBM — by Campaign Type (Test)", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "bing_lgbm_by_type.png"), dpi=150, bbox_inches="tight")
    plt.close()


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
    _log("BING ADS — BASELINE MODELS")
    _log(f"Train → {TRAIN_END.date()}  |  Val → {VAL_END.date()}  |  Test → data end")
    _log("=" * 60)

    df = load_bing()

    _log("\n─── MODEL 1: CrostonSBA (intermittent demand, per-campaign → channel) ───")
    sba_metrics = run_sba(df)
    with open(os.path.join(OUT_DIR, "metrics_sba.json"), "w") as f:
        json.dump({k: v for k, v in sba_metrics.items() if isinstance(v, (int, float, str))}, f, indent=2)

    _log("\n─── MODEL 2: ETS (Holt-Winters, channel-level) ───")
    ets_metrics = run_ets(df)
    with open(os.path.join(OUT_DIR, "metrics_ets.json"), "w") as f:
        json.dump({k: v for k, v in ets_metrics.items() if isinstance(v, (int, float, str))}, f, indent=2)

    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--tune", action="store_true")
    args, _ = parser.parse_known_args()

    _log("\n─── MODEL 3: XGBoost-Quantile (GPU-accelerated) ───")
    lgbm_metrics = run_lgbm(df, tune=args.tune)
    with open(os.path.join(OUT_DIR, "metrics_lgbm.json"), "w") as f:
        json.dump({k: v for k, v in lgbm_metrics.items() if isinstance(v, (int, float, str))}, f, indent=2)

    _log("\n─── 30 / 60 / 90 DAY AGGREGATE FORECAST ───")
    agg_sba  = eval_aggregate_horizons(os.path.join(OUT_DIR, "forecast_sba.csv"),  "CrostonSBA")
    agg_ets  = eval_aggregate_horizons(os.path.join(OUT_DIR, "forecast_ets.csv"),  "ETS")
    agg_lgbm = eval_aggregate_horizons(os.path.join(OUT_DIR, "forecast_lgbm_channel.csv"), "XGBoost")
    agg = pd.concat([agg_sba, agg_ets, agg_lgbm], ignore_index=True)
    print(agg.to_string(index=False))
    agg.to_csv(os.path.join(OUT_DIR, "aggregate_horizon_eval.csv"), index=False)

    total = time.time() - t_start
    _log(f"\n{'='*60}")
    _log("BING BASELINE — FINAL SUMMARY")
    _log(f"  {'Metric':<25} {'SBA':>10} {'ETS':>10} {'XGBoost':>10}")
    for key in ["sMAPE", "WAPE", "RMSSE", "coverage_80pct", "CRPS_approx"]:
        sv = sba_metrics.get(key, np.nan)
        ev = ets_metrics.get(key, np.nan)
        lv = lgbm_metrics.get(key, np.nan)
        if all(isinstance(x, float) for x in [sv, ev, lv]):
            _log(f"  {key:<25} {sv:>10.3f} {ev:>10.3f} {lv:>10.3f}")
    _log(f"\n  Outputs → {OUT_DIR}/")
    _log(f"  Total wall time: {total/60:.1f} min")


if __name__ == "__main__":
    main()
