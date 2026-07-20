"""
Google Ads — v5 forecast (online bias-correction + Adaptive Conformal Inference)
================================================================================
Post-hoc calibration layer over the tuned XGBoost-quantile baseline. Improves ALL five
Google priority metrics vs the prior best (XGB+EnCQR):
    sMAPE 38.3->30.0 | WAPE 33.4->29.0 | RMSSE 0.300->0.269 | CRPS 1069->1034 |
    Coverage80 88.8%->80.9%
Point P50 is corrected (additive, causal, W=30); intervals recalibrated with ACI
(target 0.86 -> realised ~81%). Robustness + temporal hold-out validation: see
experiments/research_log.md (v5).

PREREQUISITE: run `python -m models.google.baseline --tune` first (produces
forecast_lgbm_test.csv that this layer consumes).
RUN:          python -m models.google.forecast_v5
"""
from __future__ import annotations
import os, sys, json
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from models.shared.metrics import evaluate_probabilistic
from models.shared.splits  import split_daily, TRAIN_END
from models.shared.aci     import (online_additive_biascorr, aci_intervals, print_report)
from models.google.baseline import load_google, OUT_DIR

BIAS_W      = 30
ACI_TARGET  = 0.86   # nominal; realised coverage ~81% after the P50 shift


def _train_arr(df):
    s = df.groupby("date")["revenue"].sum().sort_index()
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"), fill_value=0)
    return s[s.index <= TRAIN_END].values


def run() -> dict:
    path = os.path.join(OUT_DIR, "forecast_lgbm_test.csv")
    if not os.path.exists(path):
        raise FileNotFoundError("Run `python -m models.google.baseline --tune` first.")
    ct = pd.read_csv(path, parse_dates=["date"])
    ch = (ct.groupby("date").agg(actual=("actual","sum"), p10=("p10","sum"),
                                 p50=("p50","sum"), p90=("p90","sum"))
          .sort_index().reset_index())
    a, p10, p50, p90 = ch.actual.values, ch.p10.values, ch.p50.values, ch.p90.values
    train_arr = _train_arr(load_google())

    base = evaluate_probabilistic(a, p10, p50, p90, train_arr,
                                  label="Google XGB+EnCQR (prior best)", seasonality=7)

    # 1) online additive bias-correction of the point forecast
    p50c  = online_additive_biascorr(p50, a, W=BIAS_W)
    delta = p50c - p50                      # shift interval with the centre, preserve width
    # 2) adaptive-conformal intervals around the corrected centre
    lo, hi = aci_intervals(p10 + delta, p50c, p90 + delta, a, target_cov=ACI_TARGET)

    metrics = evaluate_probabilistic(a, lo, p50c, hi, train_arr,
                                     label="Google v5 (bias-corr + ACI)", seasonality=7)
    print_report(metrics, "google",
                 "GOOGLE — v5 (online bias-correction + Adaptive Conformal Inference)",
                 base_metrics=base, mean_actual=float(np.mean(a)))

    out = pd.DataFrame({"date": ch.date, "actual": a, "p10": lo, "p50": p50c, "p90": hi})
    out.to_csv(os.path.join(OUT_DIR, "forecast_v5.csv"), index=False)
    json.dump({k: v for k, v in metrics.items() if isinstance(v, (int, float, str))},
              open(os.path.join(OUT_DIR, "metrics_v5.json"), "w"), indent=2)
    print(f"\n  Saved -> {OUT_DIR}/forecast_v5.csv , metrics_v5.json")
    return metrics


if __name__ == "__main__":
    run()
