"""
Optuna hyperparameter search for XGBoost quantile regressors.

Each trial trains one booster per quantile (P10/P50/P90) and returns the mean
pinball loss on the raw-scale val set. Best params are saved to out_dir.
"""
from __future__ import annotations
import json, os
import numpy as np
import xgboost as xgb
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

_QUANTILES = [(0.1, "P10"), (0.5, "P50"), (0.9, "P90")]


def _pinball(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    err = y_true - y_pred
    return float(np.mean(np.where(err >= 0, q * err, (q - 1) * err)))


def _objective_quantile(
    trial: optuna.Trial,
    X_train: np.ndarray, y_train_log: np.ndarray,
    X_val:   np.ndarray, y_val_log:   np.ndarray,
    device:  str,
    num_boost_round: int = 600,
) -> float:
    params = {
        "device":           device,
        "tree_method":      "hist",
        "objective":        "reg:quantileerror",
        "eta":              trial.suggest_float("eta",              0.005, 0.20,  log=True),
        "max_depth":        trial.suggest_int(  "max_depth",        3,     8),
        "min_child_weight": trial.suggest_int(  "min_child_weight", 5,     60),
        "subsample":        trial.suggest_float("subsample",        0.5,   1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4,   1.0),
        "alpha":            trial.suggest_float("alpha",            1e-3,  5.0,  log=True),
    }
    params["lambda"] = trial.suggest_float("lambda", 1e-3, 5.0, log=True)

    dtrain = xgb.DMatrix(X_train, label=y_train_log)
    dval   = xgb.DMatrix(X_val,   label=y_val_log)
    y_val_raw = np.expm1(y_val_log)

    total_pb = 0.0
    for q, _ in _QUANTILES:
        bst = xgb.train(
            {**params, "quantile_alpha": q},
            dtrain,
            num_boost_round = num_boost_round,
            evals            = [(dval, "v")],
            callbacks        = [xgb.callback.EarlyStopping(rounds=40, save_best=True, maximize=False)],
            verbose_eval     = False,
        )
        preds     = np.expm1(bst.predict(dval)).clip(0)
        total_pb += _pinball(y_val_raw, preds, q)

    return total_pb / 3.0


def _objective_classifier(
    trial: optuna.Trial,
    X_train: np.ndarray, c_train: np.ndarray,
    X_val:   np.ndarray, c_val:   np.ndarray,
    device:  str,
) -> float:
    params = {
        "device":           device,
        "tree_method":      "hist",
        "objective":        "binary:logistic",
        "eval_metric":      "logloss",
        "eta":              trial.suggest_float("eta",              0.01, 0.30, log=True),
        "max_depth":        trial.suggest_int(  "max_depth",        3,    6),
        "min_child_weight": trial.suggest_int(  "min_child_weight", 3,    30),
        "subsample":        trial.suggest_float("subsample",        0.5,  1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4,  1.0),
        "alpha":            trial.suggest_float("alpha",            1e-3, 3.0, log=True),
    }
    params["lambda"] = trial.suggest_float("lambda", 1e-3, 3.0, log=True)

    dtrain = xgb.DMatrix(X_train, label=c_train)
    dval   = xgb.DMatrix(X_val,   label=c_val)

    evals_result = {}
    xgb.train(
        params, dtrain,
        num_boost_round = 300,
        evals            = [(dval, "v")],
        evals_result     = evals_result,
        callbacks        = [xgb.callback.EarlyStopping(rounds=30, save_best=True, maximize=False)],
        verbose_eval     = False,
    )
    return min(evals_result["v"]["logloss"])


def run_study_quantile(
    X_train: np.ndarray, y_train_log: np.ndarray,
    X_val:   np.ndarray, y_val_log:   np.ndarray,
    device:  str,
    n_trials: int = 60,
    num_boost_round: int = 600,
    out_dir: str | None = None,
    channel: str = "",
) -> dict:
    """
    Run Optuna for quantile regression. Returns best params in xgb.train() format.
    Saves best_params_quantile.json to out_dir if provided.
    """
    print(f"\n[Optuna/{channel}] Quantile search — {n_trials} trials …")
    study = optuna.create_study(
        direction = "minimize",
        sampler   = optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(
        lambda t: _objective_quantile(t, X_train, y_train_log, X_val, y_val_log,
                                      device, num_boost_round),
        n_trials          = n_trials,
        show_progress_bar = True,
    )
    best = study.best_params
    best_val = study.best_value
    print(f"[Optuna/{channel}] Best mean pinball (val): {best_val:.4f}")
    print(f"[Optuna/{channel}] Best params: {best}")

    if out_dir:
        path = os.path.join(out_dir, "best_params_quantile.json")
        with open(path, "w") as f:
            json.dump({"best_val_pinball": best_val, "params": best, "n_trials": n_trials}, f, indent=2)
        print(f"[Optuna/{channel}] Saved → {path}")

    out = {k: best[k] for k in ("eta", "max_depth", "min_child_weight", "subsample", "colsample_bytree", "alpha")}
    out["lambda"] = best["lambda"]
    return out


def run_study_classifier(
    X_train: np.ndarray, c_train: np.ndarray,
    X_val:   np.ndarray, c_val:   np.ndarray,
    device:  str,
    n_trials: int = 40,
    out_dir: str | None = None,
    channel: str = "",
) -> dict:
    """
    Run Optuna for binary classifier. Returns best params in xgb.train() format.
    Saves best_params_classifier.json to out_dir if provided.
    """
    print(f"\n[Optuna/{channel}] Classifier search — {n_trials} trials …")
    study = optuna.create_study(
        direction = "minimize",
        sampler   = optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(
        lambda t: _objective_classifier(t, X_train, c_train, X_val, c_val, device),
        n_trials          = n_trials,
        show_progress_bar = True,
    )
    best = study.best_params
    best_val = study.best_value
    print(f"[Optuna/{channel}] Best val logloss: {best_val:.4f}")
    print(f"[Optuna/{channel}] Best params: {best}")

    if out_dir:
        path = os.path.join(out_dir, "best_params_classifier.json")
        with open(path, "w") as f:
            json.dump({"best_val_logloss": best_val, "params": best, "n_trials": n_trials}, f, indent=2)
        print(f"[Optuna/{channel}] Saved → {path}")

    out = {k: best[k] for k in ("eta", "max_depth", "min_child_weight", "subsample", "colsample_bytree", "alpha")}
    out["lambda"]       = best["lambda"]
    out["objective"]    = "binary:logistic"
    out["eval_metric"]  = "logloss"
    return out
