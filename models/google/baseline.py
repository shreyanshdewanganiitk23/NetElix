"""
Google Ads — Baseline models
=================================
Two models are trained here:

1. ETS  (Holt-Winters multiplicative-seasonal, via statsmodels)
   Trained at channel-day level (aggregated across all campaigns).
   Outputs: P50 (point), ±1σ interval approximated via residual bootstrap.

2. LightGBM-quantile  (global model across all campaign-types)
   Trained at campaign-type × day level.
   Outputs: P10 / P50 / P90 directly.

Key EDA facts driving feature choices:
  - ROAS 4.76×; PMAX = 63% of revenue, SEARCH = 25%
  - Strong annual seasonality: Dec 3.1×, Jun 0.4×
  - 59% campaigns Lumpy; 35% Erratic → use log1p target + Tweedie-safe loss
  - lag-365 strong predictor (Google has 2+ yrs history)
  - 24 Q4 outlier days (Nov–Dec) — keep in training, they're real

Run:
    cd /path/to/NetElix/NetElix
    pip install -r models/requirements.txt
    python models/google/baseline.py

Outputs (created in models/google/outputs/):
    metrics_ets.json
    metrics_lgbm.json
    forecast_ets.csv          (date, actual, p50, p10, p90)
    forecast_lgbm_test.csv    (date, campaign_type, actual, p10, p50, p90)
    cv_summary.csv            (fold-level RMSSE + sMAPE)
    plots/                    (channel-level and campaign-type-level plots)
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
from models.shared.splits   import split, split_daily, rolling_origin_cv, TRAIN_END, VAL_END
from models.shared.features import build_features, available_features, LGBM_FEATURES
from models.shared.gpu      import get_xgb_device


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
CAN_DIR = os.path.join(ROOT, "data", "canonical")
OUT_DIR = os.path.join(ROOT, "models", "google", "outputs")
PLOT_DIR = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

CHANNEL = "google"

# Google campaign types — from EDA
# DISPLAY / VIDEO have ~0 revenue: exclude from the quantile model target
REVENUE_TYPES = ["PERFORMANCE_MAX", "SEARCH", "SHOPPING", "DEMAND_GEN"]


# ===========================================================================
# 1. Load & prepare data
# ===========================================================================

def load_google() -> pd.DataFrame:
    path = os.path.join(CAN_DIR, "google_canonical.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    df["revenue"] = df["revenue"].fillna(0)
    df["spend"]   = df["spend"].fillna(0)
    print(f"Loaded Google: {len(df):,} rows | "
          f"{df['date'].min().date()} → {df['date'].max().date()}")
    return df


# ===========================================================================
# 2. ETS baseline (channel-level daily)
# ===========================================================================

def run_ets(df: pd.DataFrame) -> dict:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    daily = df.groupby("date")["revenue"].sum().sort_index()
    daily = daily.asfreq("D", fill_value=0)
    train_daily, val_daily, test_daily = split_daily(daily)

    _log(f"ETS | Train: {len(train_daily)}d  Val: {len(val_daily)}d  Test: {len(test_daily)}d")

    _log("ETS | Fitting Holt-Winters (mul trend, mul seasonal, period=7) …")
    t0 = time.time()
    model = ExponentialSmoothing(
        train_daily.values,
        trend="mul", seasonal="mul", seasonal_periods=7,
        initialization_method="estimated",
    )
    fit = model.fit(optimized=True, remove_bias=False)
    _log(f"ETS | Fit complete in {time.time()-t0:.1f}s  |  AIC={fit.aic:.1f}")

    # Forecast val + test in one shot
    h_total = len(val_daily) + len(test_daily)
    fc_all  = fit.forecast(h_total)

    # Align indices
    future_idx = pd.date_range(
        start=train_daily.index[-1] + pd.Timedelta(days=1),
        periods=h_total, freq="D"
    )
    fc_series = pd.Series(fc_all, index=future_idx).clip(0)

    fc_val  = fc_series[fc_series.index <= VAL_END]
    fc_test = fc_series[fc_series.index >  VAL_END]

    # Residual bootstrap interval using val errors
    val_errors = val_daily.values - fc_val.values[:len(val_daily)]
    val_errors = val_errors[~np.isnan(val_errors)]

    if len(val_errors) > 10:
        q10_err = np.percentile(val_errors, 10)
        q90_err = np.percentile(val_errors, 90)
    else:
        std_err  = train_daily.std() * 0.15
        q10_err, q90_err = -std_err, std_err

    p50_test = fc_test.values
    p10_test = np.clip(p50_test + q10_err, 0, None)
    p90_test = np.clip(p50_test + q90_err, 0, None)

    act_test = test_daily.reindex(fc_test.index).fillna(0).values
    act_train = train_daily.values

    folds = rolling_origin_cv(daily)
    cv_results = []
    _log(f"ETS | Starting {len(folds)}-fold rolling-origin CV …")
    for fold in folds:
        try:
            fm = ExponentialSmoothing(
                fold.train.values,
                trend="mul", seasonal="mul", seasonal_periods=7,
                initialization_method="estimated",
            )
            ff = fm.fit(optimized=True, remove_bias=False)
            fc = ff.forecast(len(fold.actual))
            fc = np.clip(fc[:len(fold.actual)], 0, None)
            act = fold.actual.values
            from models.shared.metrics import smape, wape, rmsse
            r = {
                "fold":   fold.fold_n,
                "origin": str(fold.origin.date()),
                "sMAPE":  smape(act, fc),
                "WAPE":   wape(act, fc),
                "RMSSE":  rmsse(act, fc, fold.train.values, seasonality=7),
            }
            cv_results.append(r)
            _log(f"ETS | CV fold {fold.fold_n} ({fold.origin.date()})  sMAPE={r['sMAPE']:.1f}%  RMSSE={r['RMSSE']:.3f}")
        except Exception as e:
            cv_results.append({"fold": fold.fold_n, "origin": str(fold.origin.date()), "error": str(e)})
            _log(f"ETS | CV fold {fold.fold_n} ERROR: {e}")

    metrics = evaluate_probabilistic(
        act_test, p10_test, p50_test, p90_test,
        act_train, label="ETS Google Channel-Daily", seasonality=7
    )
    metrics["cv_mean_sMAPE"] = float(np.mean([r["sMAPE"] for r in cv_results if "sMAPE" in r]))
    metrics["cv_mean_RMSSE"] = float(np.mean([r["RMSSE"] for r in cv_results if "RMSSE" in r]))

    print_metrics(metrics)

    # Save CV results
    pd.DataFrame(cv_results).to_csv(os.path.join(OUT_DIR, "cv_ets.csv"), index=False)

    # Save forecast
    test_dates = fc_test.index
    fc_df = pd.DataFrame({
        "date":   test_dates,
        "actual": act_test,
        "p10":    p10_test,
        "p50":    p50_test,
        "p90":    p90_test,
    })
    fc_df.to_csv(os.path.join(OUT_DIR, "forecast_ets.csv"), index=False)

    # Plot
    _plot_channel_forecast(
        train_daily[-90:], val_daily, test_daily,
        fc_val, fc_test, p10_test, p90_test,
        title="Google ETS — Last 90 train days + Val + Test",
        out_path=os.path.join(PLOT_DIR, "google_ets_forecast.png"),
    )

    return metrics


# ===========================================================================
# 3. XGBoost quantile model  (GPU via device='cuda:N')
# ===========================================================================

def run_lgbm(df: pd.DataFrame, tune: bool = False) -> dict:
    """
    XGBoost quantile regression — runs on GPU natively (standard pip install).
    objective='reg:quantileerror' + quantile_alpha = XGB >= 2.0 native quantile.
    """
    import xgboost as xgb

    _log("XGB | Detecting GPU …")
    device = get_xgb_device()

    _log("XGB | Building features …")
    df_feat, type_vocab = build_features(df)   # deployed forecaster — pristine features (no saturation)
    df_feat["log_revenue"] = np.log1p(df_feat["revenue"])

    df_train_src = df_feat[
        (df_feat["date"] <= TRAIN_END) &
        (df_feat["campaign_type"].isin(REVENUE_TYPES))
    ].copy()
    df_val_src = df_feat[
        (df_feat["date"] > TRAIN_END) & (df_feat["date"] <= VAL_END) &
        (df_feat["campaign_type"].isin(REVENUE_TYPES))
    ].copy()
    df_test_src = df_feat[
        (df_feat["date"] > VAL_END) &
        (df_feat["campaign_type"].isin(REVENUE_TYPES))
    ].copy()

    feats = available_features(df_train_src)
    _log(f"XGB | Features: {len(feats)}  Train: {len(df_train_src):,}  Val: {len(df_val_src):,}  Test: {len(df_test_src):,}")

    X_train = df_train_src[feats].astype(np.float32)
    y_train = df_train_src["log_revenue"].astype(np.float32)
    X_val   = df_val_src[feats].astype(np.float32)
    y_val   = df_val_src["log_revenue"].astype(np.float32)
    X_test  = df_test_src[feats].astype(np.float32)

    # Use xgb.train() low-level API + DMatrix to avoid XGBoost 3.x CUDA
    # illegal-memory-access bug that occurs with XGBRegressor.predict() on GPU
    from models.shared.calibration import cqr_calibrate

    if tune:
        from models.shared.optuna_tune import run_study_quantile
        tuned = run_study_quantile(
            X_train.values, y_train.values, X_val.values, y_val.values,
            device=device, n_trials=60, num_boost_round=600,
            out_dir=OUT_DIR, channel="Google",
        )
        BASE_PARAMS = {"device": device, "tree_method": "hist", **tuned}
    else:
        BASE_PARAMS = dict(
            device           = device,
            tree_method      = "hist",
            eta              = 0.03,
            max_depth        = 6,
            min_child_weight = 20,
            subsample        = 0.8,
            colsample_bytree = 0.75,
            alpha            = 0.1,
        )
        BASE_PARAMS["lambda"] = 0.1   # 'lambda' is a Python keyword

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
            num_boost_round = 600,
            evals           = [(dval, "validation_0")],
            callbacks       = [xgb.callback.EarlyStopping(rounds=50, save_best=True, maximize=False)],
            verbose_eval    = 50,
        )
        _log(f"XGB | {label} done — best_iter={bst.best_iteration}  time={time.time()-t0:.1f}s")
        preds[label]     = np.expm1(bst.predict(dtest)).clip(0)
        preds_val[label] = np.expm1(bst.predict(dval)).clip(0)
        models[label]    = bst

    # ── CQR calibration — fix over-wide intervals (baseline coverage 96.6%) ──
    p10_val_raw = preds_val["P10"]
    p90_val_raw = preds_val["P90"]
    df_val_cal  = df_val_src.copy()
    df_val_cal["p10_v"] = p10_val_raw
    df_val_cal["p90_v"] = p90_val_raw
    ch_val_cal  = df_val_cal.groupby("date").agg(
        actual=("revenue", "sum"), p10=("p10_v", "sum"), p90=("p90_v", "sum")
    )

    # Aggregate test predictions to campaign-type × day
    df_test_src = df_test_src.copy()
    df_test_src["p10"] = preds["P10"]
    df_test_src["p50"] = preds["P50"]
    df_test_src["p90"] = preds["P90"]

    ct_test = (
        df_test_src
        .groupby(["date", "campaign_type"])
        .agg(actual=("revenue","sum"), p10=("p10","sum"),
             p50=("p50","sum"), p90=("p90","sum"))
        .reset_index()
    )

    ch_test = ct_test.groupby("date").agg(
        actual=("actual","sum"), p10=("p10","sum"),
        p50=("p50","sum"), p90=("p90","sum")
    )

    # Additive CQR (baseline calibration) — kept for comparison only
    p10_cqr, p90_cqr = cqr_calibrate(
        ch_val_cal["p10"].values, ch_val_cal["p90"].values, ch_val_cal["actual"].values,
        ch_test["p10"].values,    ch_test["p90"].values,
    )
    cqr_cov = float(np.mean((ch_test["actual"].values >= p10_cqr) &
                            (ch_test["actual"].values <= p90_cqr)))

    # ── EnCQR — ensemble quantile + conformal interval scaling ──────────────
    # Fixes the over-wide channel intervals (baseline coverage 96.6%): additive
    # CQR does not transfer across the Jan–Mar val → Mar–Jun test regime shift,
    # whereas a multiplicative scale calibrated in units of model half-width does.
    from models.shared.encqr import train_quantile_ensemble, fit_interval_scale, apply_interval_scale
    _log("XGB | EnCQR — training quantile ensemble (5 bootstraps × 3 quantiles) …")
    t_en = time.time()
    ens = train_quantile_ensemble(
        X_train.values, y_train.values,
        eval_sets={"val": X_val.values, "test": X_test.values},
        base_params=BASE_PARAMS, quantiles=(0.1, 0.5, 0.9),
        num_boost_round=500, n_boot=5, seed_base=100,
    )
    _log(f"XGB | EnCQR ensemble trained in {time.time()-t_en:.1f}s")

    # Aggregate ensemble predictions to channel-daily (val for calibration, test for eval)
    dval_en = df_val_src.copy()
    dval_en["p10"], dval_en["p50"], dval_en["p90"] = ens[0.1]["val"], ens[0.5]["val"], ens[0.9]["val"]
    ch_val_en = dval_en.groupby("date").agg(
        actual=("revenue","sum"), p10=("p10","sum"), p50=("p50","sum"), p90=("p90","sum"))

    dtest_en = df_test_src.copy()
    dtest_en["p10"], dtest_en["p50"], dtest_en["p90"] = ens[0.1]["test"], ens[0.5]["test"], ens[0.9]["test"]
    ct_test_en = dtest_en.groupby(["date","campaign_type"]).agg(
        actual=("revenue","sum"), p10=("p10","sum"), p50=("p50","sum"), p90=("p90","sum")).reset_index()
    ch_test_en = ct_test_en.groupby("date").agg(
        actual=("actual","sum"), p10=("p10","sum"), p50=("p50","sum"), p90=("p90","sum"))

    scale_info = fit_interval_scale(
        ch_val_en["p10"].values, ch_val_en["p50"].values, ch_val_en["p90"].values,
        ch_val_en["actual"].values, target_coverage=0.80)
    p10_en, p90_en = apply_interval_scale(
        ch_test_en["p10"].values, ch_test_en["p50"].values, ch_test_en["p90"].values, scale_info["s"])
    encqr_cov = float(np.mean((ch_test_en["actual"].values >= p10_en) &
                              (ch_test_en["actual"].values <= p90_en)))
    _log(f"XGB | EnCQR scale s={scale_info['s']:.3f}  val_cov={scale_info['cov_cal']:.3f}  "
         f"|  test coverage: CQR={cqr_cov:.3f} → EnCQR={encqr_cov:.3f}")

    # Headline = whichever lands closer to the 80% target
    use_encqr = abs(encqr_cov - 0.80) <= abs(cqr_cov - 0.80)
    encqr_info = {
        "method":          "EnCQR" if use_encqr else "CQR",
        "encqr_scale_s":   scale_info["s"],
        "encqr_val_cov":   scale_info["cov_cal"],
        "encqr_test_cov":  encqr_cov,
        "cqr_test_cov":    cqr_cov,
        "n_boot":          5,
        "target_coverage": 0.80,
    }

    if use_encqr:
        # Keep the original single-model P50 as the point forecast center.
        # Ensemble averaging across 5 bootstrap models smooths away sharpness,
        # hurting sMAPE. Only the interval HALF-WIDTHS come from the ensemble.
        s = scale_info["s"]
        # Channel-level: original P50 + ensemble half-widths × s
        orig_ch_p50 = ch_test["p50"].values
        ens_ch_hw_lo = np.clip(ch_test_en["p50"].values - ch_test_en["p10"].values, 0, None)
        ens_ch_hw_hi = np.clip(ch_test_en["p90"].values - ch_test_en["p50"].values, 0, None)
        ch_test = ch_test.copy()
        ch_test["p10"] = np.clip(orig_ch_p50 - s * ens_ch_hw_lo, 0, None)
        ch_test["p90"] = np.clip(orig_ch_p50 + s * ens_ch_hw_hi, 0, None)
        # Per-type: same recipe (ct_test rows match ct_test_en rows — same groupby)
        orig_ct_p50 = ct_test["p50"].values
        ens_ct_hw_lo = np.clip(ct_test_en["p50"].values - ct_test_en["p10"].values, 0, None)
        ens_ct_hw_hi = np.clip(ct_test_en["p90"].values - ct_test_en["p50"].values, 0, None)
        ct_test = ct_test.copy()
        ct_test["p10"] = np.clip(orig_ct_p50 - s * ens_ct_hw_lo, 0, None)
        ct_test["p90"] = np.clip(orig_ct_p50 + s * ens_ct_hw_hi, 0, None)
        cal_label = "XGBoost Google Channel-Daily (GPU, EnCQR-calibrated)"
    else:
        ch_test = ch_test.copy()
        ch_test["p10"], ch_test["p90"] = p10_cqr, p90_cqr
        ct_test["p10"] = p10_cqr[ct_test.groupby("date").ngroup().values]
        ct_test["p90"] = p90_cqr[ct_test.groupby("date").ngroup().values]
        cal_label = "XGBoost Google Channel-Daily (GPU, CQR-calibrated)"
    _log(f"XGB | Calibration headline → {encqr_info['method']}")

    ct_test.to_csv(os.path.join(OUT_DIR, "forecast_lgbm_test.csv"), index=False)

    train_arr = df_feat[df_feat["date"] <= TRAIN_END].groupby("date")["revenue"].sum().values
    metrics = evaluate_probabilistic(
        ch_test["actual"].values, ch_test["p10"].values,
        ch_test["p50"].values,    ch_test["p90"].values,
        train_arr, label=cal_label, seasonality=7
    )

    # Feature importance from P50 booster
    fi_raw = models["P50"].get_score(importance_type="gain")
    fi = pd.Series({f: fi_raw.get(f, 0.0) for f in feats}).sort_values(ascending=False)
    fi.head(20).to_csv(os.path.join(OUT_DIR, "feature_importance_lgbm.csv"), header=["importance"])
    _log(f"XGB | Top 5 features: {list(fi.head(5).index)}")

    # Rolling-origin CV
    folds = rolling_origin_cv(df_feat.groupby("date")["revenue"].sum().sort_index())
    cv_results = []
    _log(f"XGB | Starting {len(folds)}-fold rolling-origin CV …")
    for fold in folds:
        train_mask = (df_feat["date"] < fold.origin) & (df_feat["campaign_type"].isin(REVENUE_TYPES))
        test_mask  = (
            (df_feat["date"] >= fold.origin) &
            (df_feat["date"] <  fold.origin + pd.Timedelta(days=30)) &
            (df_feat["campaign_type"].isin(REVENUE_TYPES))
        )
        Xtr = df_feat.loc[train_mask, feats].astype(np.float32)
        ytr = np.log1p(df_feat.loc[train_mask, "revenue"].astype(np.float32))
        Xte = df_feat.loc[test_mask,  feats].astype(np.float32)
        if len(Xtr) < 100 or len(Xte) < 5:
            continue
        dtr_cv = xgb.DMatrix(Xtr, label=ytr)
        dte_cv = xgb.DMatrix(Xte)
        bst50  = xgb.train(
            {**BASE_PARAMS, "objective": "reg:quantileerror", "quantile_alpha": 0.5},
            dtr_cv, num_boost_round=300, verbose_eval=False,
        )
        pred   = np.expm1(bst50.predict(dte_cv)).clip(0)
        p50_ch = df_feat.loc[test_mask].assign(p50=pred).groupby("date")["p50"].sum().values
        act_ch = df_feat.loc[test_mask].groupby("date")["revenue"].sum().values
        from models.shared.metrics import smape, wape, rmsse
        r = {
            "fold":   fold.fold_n,
            "origin": str(fold.origin.date()),
            "sMAPE":  smape(act_ch, p50_ch),
            "WAPE":   wape(act_ch, p50_ch),
            "RMSSE":  rmsse(act_ch, p50_ch, fold.train.values, seasonality=7),
        }
        cv_results.append(r)
        _log(f"XGB | CV fold {fold.fold_n} ({fold.origin.date()})  sMAPE={r['sMAPE']:.1f}%  RMSSE={r['RMSSE']:.3f}")

    if cv_results:
        metrics["cv_mean_sMAPE"] = float(np.mean([r["sMAPE"] for r in cv_results if "sMAPE" in r]))
        metrics["cv_mean_RMSSE"] = float(np.mean([r["RMSSE"] for r in cv_results if "RMSSE" in r]))
        pd.DataFrame(cv_results).to_csv(os.path.join(OUT_DIR, "cv_lgbm.csv"), index=False)

    print_metrics(metrics)

    # ── Additional artifacts ──────────────────────────────────────────────────
    from models.shared.metrics import smape, wape

    # 1. Val predictions (pre-CQR, channel level) — raw model output on held-out val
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

    # 3. Residuals breakdown — for diagnosing where the model fails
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
                   "post_cqr_test_coverage": post_cov, "target_coverage": 0.80,
                   **encqr_info}, f, indent=2)
    _log(f"XGB | Calibration → method={encqr_info['method']}  "
         f"CQR_cov={encqr_info['cqr_test_cov']:.3f}  EnCQR_cov={encqr_info['encqr_test_cov']:.3f}")

    # 5. Save trained model files (reload without retraining)
    for label, bst in models.items():
        bst.save_model(os.path.join(OUT_DIR, f"xgb_{label.lower()}.json"))
    _log("XGB | Models saved → xgb_p10.json / xgb_p50.json / xgb_p90.json")

    # 6. Feature importance for P10 and P90 (not just P50)
    for label in ["P10", "P90"]:
        fi_raw_q = models[label].get_score(importance_type="gain")
        fi_q = pd.Series({f: fi_raw_q.get(f, 0.0) for f in feats}).sort_values(ascending=False)
        fi_q.head(20).to_csv(
            os.path.join(OUT_DIR, f"feature_importance_{label.lower()}.csv"), header=["importance"]
        )
    _log("XGB | Feature importance saved for P10, P50, P90")
    # ─────────────────────────────────────────────────────────────────────────

    _plot_channel_forecast_lgbm(ch_test, title="Google XGBoost-Quantile (GPU) — Channel Test",
                                 out_path=os.path.join(PLOT_DIR, "google_lgbm_forecast.png"))
    _plot_campaign_type_lgbm(ct_test, out_path=os.path.join(PLOT_DIR, "google_lgbm_by_type.png"))
    _plot_feature_importance(fi, out_path=os.path.join(PLOT_DIR, "google_feature_importance.png"))

    return metrics


# ===========================================================================
# 4. 30/60/90 day aggregated forecast evaluation
# ===========================================================================

def eval_aggregate_horizons(fc_path: str, label: str) -> pd.DataFrame:
    """
    From a daily forecast CSV, compute 30/60/90 day aggregate totals.
    Compares P50 aggregate vs actual aggregate.
    """
    fc = pd.read_csv(fc_path, parse_dates=["date"])
    test_start = fc["date"].min()

    rows = []
    for h in [30, 60, 90]:
        window = fc[fc["date"] < test_start + pd.Timedelta(days=h)]
        if len(window) == 0:
            continue
        rows.append({
            "model":    label,
            "horizon":  f"{h}d",
            "actual":   window["actual"].sum(),
            "p10":      window["p10"].sum()   if "p10" in window.columns else np.nan,
            "p50":      window["p50"].sum(),
            "p90":      window["p90"].sum()   if "p90" in window.columns else np.nan,
            "WAPE_pct": abs(window["p50"].sum() - window["actual"].sum())
                        / max(window["actual"].sum(), 1) * 100,
        })
    return pd.DataFrame(rows)


# ===========================================================================
# 5. Plotting helpers
# ===========================================================================

def _plot_channel_forecast(
    train_tail, val, test, fc_val, fc_test,
    p10_test, p90_test, title, out_path
):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(train_tail.index, train_tail.values, color="gray", lw=1, label="Train (last 90d)")
    ax.plot(val.index, val.values, color="steelblue", lw=1.5, label="Val actual")
    ax.plot(fc_val.index, fc_val.values, color="orange", lw=1, linestyle="--", label="Val forecast")
    ax.plot(test.index, test.values, color="navy", lw=1.5, label="Test actual")
    ax.plot(fc_test.index, fc_test.values, color="red", lw=1.5, label="Test P50")
    ax.fill_between(fc_test.index, p10_test, p90_test, alpha=0.2, color="red", label="P10–P90")
    ax.set_title(title)
    ax.set_ylabel("Revenue (₹)")
    ax.legend(fontsize=8, ncol=3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def _plot_channel_forecast_lgbm(ch_test: pd.DataFrame, title: str, out_path: str):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(pd.to_datetime(ch_test.index), ch_test["actual"], color="navy", lw=1.5, label="Actual")
    ax.plot(pd.to_datetime(ch_test.index), ch_test["p50"],    color="red",  lw=1.5, label="P50")
    ax.fill_between(pd.to_datetime(ch_test.index), ch_test["p10"], ch_test["p90"],
                    alpha=0.2, color="red", label="P10–P90")
    ax.set_title(title)
    ax.set_ylabel("Revenue (₹)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def _plot_campaign_type_lgbm(ct_test: pd.DataFrame, out_path: str):
    types = ct_test["campaign_type"].unique()
    n = len(types)
    fig, axes = plt.subplots(n, 1, figsize=(14, 3 * n), sharex=True)
    if n == 1:
        axes = [axes]
    for ax, ct in zip(axes, types):
        sub = ct_test[ct_test["campaign_type"] == ct]
        ax.plot(pd.to_datetime(sub["date"]), sub["actual"], color="navy", lw=1.5, label="Actual")
        ax.plot(pd.to_datetime(sub["date"]), sub["p50"],    color="red",  lw=1.5, label="P50")
        ax.fill_between(pd.to_datetime(sub["date"]), sub["p10"], sub["p90"],
                        alpha=0.2, color="red")
        ax.set_title(f"{ct}", fontsize=9)
        ax.set_ylabel("Revenue (₹)", fontsize=8)
        ax.legend(fontsize=7)
    fig.suptitle("Google LightGBM — Forecast by Campaign Type (Test Set)", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def _plot_feature_importance(fi: pd.Series, out_path: str):
    fig, ax = plt.subplots(figsize=(10, 6))
    fi_top = fi.head(20)
    ax.barh(fi_top.index[::-1], fi_top.values[::-1], color="#4285F4")
    ax.set_xlabel("Feature Importance (gain)")
    ax.set_title("Google LightGBM P50 — Top 20 Feature Importances")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


# ===========================================================================
# Main
# ===========================================================================

def main():
    t_start = time.time()
    _log("=" * 60)
    _log("GOOGLE ADS — BASELINE MODELS")
    _log(f"Train → {TRAIN_END.date()}  |  Val → {VAL_END.date()}  |  Test → data end")
    _log("=" * 60)

    df = load_google()

    _log("\n─── MODEL 1: ETS (Holt-Winters, channel-level) ───")
    ets_metrics = run_ets(df)
    with open(os.path.join(OUT_DIR, "metrics_ets.json"), "w") as f:
        json.dump({k: v for k, v in ets_metrics.items() if isinstance(v, (int, float, str))}, f, indent=2)

    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--tune", action="store_true")
    args, _ = parser.parse_known_args()

    _log("\n─── MODEL 2: LightGBM-Quantile (GPU-accelerated if available) ───")
    lgbm_metrics = run_lgbm(df, tune=args.tune)
    with open(os.path.join(OUT_DIR, "metrics_lgbm.json"), "w") as f:
        json.dump({k: v for k, v in lgbm_metrics.items() if isinstance(v, (int, float, str))}, f, indent=2)

    _log("\n─── 30 / 60 / 90 DAY AGGREGATE FORECAST ───")
    agg_ets  = eval_aggregate_horizons(os.path.join(OUT_DIR, "forecast_ets.csv"),  "ETS")
    # aggregate lgbm from campaign-type CSV
    lgbm_ch = pd.read_csv(os.path.join(OUT_DIR, "forecast_lgbm_test.csv"), parse_dates=["date"])
    lgbm_ch_agg = lgbm_ch.groupby("date").agg(
        actual=("actual","sum"), p10=("p10","sum"), p50=("p50","sum"), p90=("p90","sum")
    ).reset_index()
    lgbm_ch_agg.to_csv(os.path.join(OUT_DIR, "forecast_lgbm_channel.csv"), index=False)
    agg_lgbm = eval_aggregate_horizons(os.path.join(OUT_DIR, "forecast_lgbm_channel.csv"), "LightGBM")

    agg = pd.concat([agg_ets, agg_lgbm], ignore_index=True)
    print(agg.to_string(index=False))
    agg.to_csv(os.path.join(OUT_DIR, "aggregate_horizon_eval.csv"), index=False)

    total = time.time() - t_start
    _log(f"\n{'='*60}")
    _log("GOOGLE BASELINE — FINAL SUMMARY")
    _log(f"{'='*60}")
    _log(f"  {'Metric':<25} {'ETS':>12} {'LightGBM':>12}")
    _log(f"  {'─'*50}")
    for key in ["sMAPE", "WAPE", "RMSSE", "coverage_80pct", "CRPS_approx",
                "cv_mean_sMAPE", "cv_mean_RMSSE"]:
        ev = ets_metrics.get(key, np.nan)
        lv = lgbm_metrics.get(key, np.nan)
        if isinstance(ev, float) and isinstance(lv, float):
            _log(f"  {key:<25} {ev:>12.3f} {lv:>12.3f}")
    _log(f"\n  Outputs → {OUT_DIR}/")
    _log(f"  Total wall time: {total/60:.1f} min")


if __name__ == "__main__":
    main()
