"""
Bing Ads — Tweedie XGBoost (zero-inflation aware, single-stage)
===============================================================
NEW model targeting Bing's 85% zero-revenue problem with a fundamentally
different strategy from the two-stage baseline.

WHY TWEEDIE:
  Standard quantile regression with α=0.5 minimises pinball loss → predicts
  the median, which is 0 when >50% of training rows are zero. That's why
  baseline P50=0 for most days. Tweedie loss models E[y] directly using a
  compound Poisson-Gamma distribution specifically designed for zero-inflated
  non-negative data (insurance claims, ad revenue). It NEVER predicts 0 by
  construction — it predicts a positive mean that scales with spend and lags.

  The variance power p controls the mix:
    p = 1  → Poisson (count-like)
    p = 1.5 → compound Poisson-Gamma (recommended for revenue)
    p = 2  → Gamma (all non-zero)
  We let Optuna search p ∈ [1.05, 1.95].

PREDICTION INTERVALS:
  Tweedie gives a mean (P50 proxy). For P10/P90 we use MULTIPLICATIVE
  CONFORMAL PREDICTION on the last 90 days of training:
    ratio_t = actual_t / max(predicted_t, ε)      for each training-tail day
    P10 = q10(ratios) × predicted_test
    P90 = q90(ratios) × predicted_test
  This is the "multiplicative bootstrap" from the FP&A paper. It works
  even when actuals are near-zero (ratios near 0 → P10 near 0 is correct).
  It BYPASSES the broken val-period calibration entirely.

RUN:
    python -m models.bing.tweedie           # default params
    python -m models.bing.tweedie --tune    # Optuna search (~5 min)
"""
from __future__ import annotations

import argparse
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

from models.shared.metrics  import evaluate_probabilistic, print_metrics
from models.shared.splits   import split_daily, TRAIN_END, VAL_END
from models.shared.features import build_features, available_features
from models.shared.gpu      import get_xgb_device
from models.bing.baseline   import load_bing, _agg_to_type_level, OUT_DIR


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# Default params (good starting point for Tweedie on Bing)
DEFAULT_PARAMS = {
    "eta":              0.05,
    "max_depth":        4,
    "min_child_weight": 5,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "alpha":            0.1,
    "tweedie_variance_power": 1.5,
}


# ─────────────────────────────────────────────────────────────────────────────
# Optuna objective
# ─────────────────────────────────────────────────────────────────────────────

def _run_optuna(X_train, y_train, X_val, y_val, device, n_trials=50):
    import optuna
    import xgboost as xgb
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval   = xgb.DMatrix(X_val,   label=y_val)

    def objective(trial):
        p = {
            "device":         device,
            "tree_method":    "hist",
            "objective":      "reg:tweedie",
            "eval_metric":    "rmse",
            "tweedie_variance_power": trial.suggest_float("tvp",  1.05, 1.95),
            "eta":            trial.suggest_float("eta",  0.005, 0.20, log=True),
            "max_depth":      trial.suggest_int(  "max_depth", 3, 7),
            "min_child_weight": trial.suggest_int("mcw", 3, 40),
            "subsample":      trial.suggest_float("sub", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("cbt", 0.4, 1.0),
            "alpha":          trial.suggest_float("alpha", 0.001, 5.0, log=True),
        }
        p["lambda"] = trial.suggest_float("lam", 0.001, 5.0, log=True)
        bst = xgb.train(
            p, dtrain, num_boost_round=600,
            evals=[(dval, "v")],
            callbacks=[xgb.callback.EarlyStopping(rounds=40, save_best=True, maximize=False)],
            verbose_eval=False,
        )
        return bst.best_score

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    print(f"[Optuna/Bing-Tweedie] Searching {n_trials} trials …")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_params
    best_val = study.best_value
    print(f"[Optuna/Bing-Tweedie] Best val RMSE: {best_val:.4f}")
    print(f"[Optuna/Bing-Tweedie] Best params: {best}")

    params = {
        "tweedie_variance_power": best["tvp"],
        "eta":              best["eta"],
        "max_depth":        best["max_depth"],
        "min_child_weight": best["mcw"],
        "subsample":        best["sub"],
        "colsample_bytree": best["cbt"],
        "alpha":            best["alpha"],
        "lambda":           best["lam"],
    }
    with open(os.path.join(OUT_DIR, "best_params_tweedie.json"), "w") as f:
        json.dump(params, f, indent=2)
    print(f"[Optuna/Bing-Tweedie] Saved → {OUT_DIR}/best_params_tweedie.json")
    return params


# ─────────────────────────────────────────────────────────────────────────────
# Main model
# ─────────────────────────────────────────────────────────────────────────────

def run_tweedie(df: pd.DataFrame, tune: bool = False) -> dict:
    import xgboost as xgb

    _log("─── Bing Tweedie XGBoost (zero-inflation aware) ───")
    device = get_xgb_device()

    # Aggregate to campaign_type × day (same as baseline two-stage)
    df_type = _agg_to_type_level(df)
    df_feat, _ = build_features(df_type)

    feats = [f for f in available_features(df_feat) if "lag365" not in f]

    df_train = df_feat[df_feat["date"] <= TRAIN_END].copy()
    df_val   = df_feat[(df_feat["date"] > TRAIN_END) & (df_feat["date"] <= VAL_END)].copy()
    df_test  = df_feat[df_feat["date"] > VAL_END].copy()
    feats    = [f for f in feats if f in df_train.columns]

    _log(f"Tweedie | Train: {len(df_train)}  Val: {len(df_val)}  Test: {len(df_test)}  "
         f"train zero%: {(df_train['revenue']==0).mean():.1%}")

    # Tweedie is trained on the RAW revenue (not log1p) — it models E[y] directly
    X_train = df_train[feats].astype(np.float32)
    y_train = df_train["revenue"].astype(np.float32)
    X_val   = df_val[feats].astype(np.float32)
    y_val   = df_val["revenue"].astype(np.float32)
    X_test  = df_test[feats].astype(np.float32)

    # Load or run Optuna
    params_path = os.path.join(OUT_DIR, "best_params_tweedie.json")
    if tune:
        tuned = _run_optuna(X_train, y_train, X_val, y_val, device, n_trials=50)
    elif os.path.exists(params_path):
        tuned = json.load(open(params_path))
        _log(f"Tweedie | Loaded tuned params from {params_path}")
    else:
        tuned = DEFAULT_PARAMS.copy()
        _log("Tweedie | Using default params (run with --tune for Optuna search)")

    base_p = {
        "device":         device,
        "tree_method":    "hist",
        "objective":      "reg:tweedie",
        "eval_metric":    "rmse",
        **tuned,
    }
    if "lambda" not in base_p:
        base_p["lambda"] = 0.1

    # ── Train on full training set ──────────────────────────────────────────
    _log(f"Tweedie | Training (tvp={base_p['tweedie_variance_power']:.2f}, "
         f"eta={base_p['eta']:.4f}, depth={base_p['max_depth']}) …")
    dtrain  = xgb.DMatrix(X_train, label=y_train)
    dval_dm = xgb.DMatrix(X_val,   label=y_val)
    dtest   = xgb.DMatrix(X_test)

    bst = xgb.train(
        base_p, dtrain, num_boost_round=800,
        evals=[(dval_dm, "v")],
        callbacks=[xgb.callback.EarlyStopping(rounds=50, save_best=True, maximize=False)],
        verbose_eval=50,
    )
    _log(f"Tweedie | best_iter={bst.best_iteration}  val_rmse={bst.best_score:.4f}")

    pred_test = bst.predict(dtest).clip(0)  # Tweedie never predicts <0 but clip for safety

    # ── Multiplicative conformal PI from training tail ──────────────────────
    # Refit on train[:-90 days], predict train[-90:], compute actual/predicted ratios.
    # Training tail (Oct–Dec 2025) has real Bing revenue → calibration is meaningful.
    CAL_DAYS = 90
    train_arr   = df_train.sort_values("date")
    cut_date    = train_arr["date"].iloc[-CAL_DAYS]   # start of calibration window
    df_tfit     = df_train[df_train["date"] < cut_date]
    df_tcal     = df_train[df_train["date"] >= cut_date]

    if len(df_tfit) < 50 or len(df_tcal) < 10:
        _log("Tweedie | Not enough data for train-tail split — using symmetric bootstrap PI")
        residuals = y_train.values - bst.predict(dtrain).clip(0)
        half_w = np.percentile(np.abs(residuals), 80)
        pred_test_flat = pred_test
        p10_test = np.clip(pred_test_flat - half_w, 0, None)
        p90_test = pred_test_flat + half_w
    else:
        Xfit = df_tfit[feats].astype(np.float32)
        yfit = df_tfit["revenue"].astype(np.float32)
        Xcal = df_tcal[feats].astype(np.float32)
        ycal = df_tcal["revenue"].astype(np.float32).values

        bst_cal = xgb.train(
            base_p, xgb.DMatrix(Xfit, label=yfit), num_boost_round=bst.best_iteration + 1,
            verbose_eval=False,
        )
        pred_cal = bst_cal.predict(xgb.DMatrix(Xcal)).clip(1e-6)

        # Multiplicative ratios: actual / predicted
        ratios = ycal / pred_cal
        q10_r  = float(np.percentile(ratios, 10))
        q90_r  = float(np.percentile(ratios, 90))
        _log(f"Tweedie | Multiplicative conformal  q10_ratio={q10_r:.3f}  q90_ratio={q90_r:.3f}  "
             f"(cal_cov_actual={np.mean((ycal >= pred_cal*q10_r) & (ycal <= pred_cal*q90_r)):.3f})")

        p10_test = np.clip(q10_r * pred_test, 0, None)
        p90_test = np.clip(q90_r * pred_test, 0, None)

    # ── Aggregate to channel-daily ──────────────────────────────────────────
    df_test_out = df_test.copy()
    df_test_out["p50"] = pred_test
    df_test_out["p10"] = p10_test
    df_test_out["p90"] = p90_test

    ch_test = (df_test_out.groupby("date")
               .agg(actual=("revenue","sum"), p10=("p10","sum"),
                    p50=("p50","sum"), p90=("p90","sum"))
               .sort_index())

    # ── Metrics ────────────────────────────────────────────────────────────
    daily = df.groupby("date")["revenue"].sum().sort_index()
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_idx, fill_value=0)
    train_arr_ch = daily[daily.index <= TRAIN_END].values

    metrics = evaluate_probabilistic(
        ch_test["actual"].values, ch_test["p10"].values,
        ch_test["p50"].values,    ch_test["p90"].values,
        train_arr_ch, label="Bing Tweedie XGBoost (multiplicative-conformal PI)", seasonality=7)
    print_metrics(metrics)

    # ── Save ───────────────────────────────────────────────────────────────
    ch_test.reset_index().to_csv(os.path.join(OUT_DIR, "forecast_tweedie.csv"), index=False)
    with open(os.path.join(OUT_DIR, "metrics_tweedie.json"), "w") as f:
        json.dump({k: v for k, v in metrics.items() if isinstance(v, (int, float, str))}, f, indent=2)

    # Feature importance
    fi = pd.Series(bst.get_score(importance_type="gain")).sort_values(ascending=False)
    fi.to_csv(os.path.join(OUT_DIR, "feature_importance_tweedie.csv"), header=["gain"])
    _log(f"Tweedie | Top 5 features: {fi.head(5).index.tolist()}")

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="Run Optuna hyperparameter search")
    args = parser.parse_args()

    _log("=" * 60)
    _log("BING ADS — TWEEDIE XGBOOST (zero-inflation aware)")
    _log("=" * 60)

    df = load_bing()
    metrics = run_tweedie(df, tune=args.tune)

    _log(f"\n  Outputs → {OUT_DIR}/  (forecast_tweedie.csv, metrics_tweedie.json)")
    _log(f"  Total wall time: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
