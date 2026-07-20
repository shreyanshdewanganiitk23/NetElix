"""
Meta Ads — v5 forecast (Adaptive Conformal Inference on the v2 blended P50)
==========================================================================
Post-hoc interval recalibration over ensemble_v2 (ETS×XGB blend + TSB). The blended P50
is kept (online point bias-correction was tested and REJECTED — Meta's channel residual
is too noisy/zero-heavy). ACI recalibrates the intervals to track within-horizon
coverage drift, improving the priority interval metric at matched coverage:
    CRPS 323->281 (-13%) | Coverage80 82.2% (matched) | WAPE/RMSSE unchanged (P50 same)
Robustness: ACI beats base CRPS in 12/12 (gamma,W) configs. See research_log.md (v5).

PREREQUISITE: run `python -m models.meta.baseline --tune` then
              `python -m models.meta.ensemble_v2` (produces forecast_ensemble_v2.csv).
RUN:          python -m models.meta.forecast_v5
"""
from __future__ import annotations
import os, sys, json
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from models.shared.metrics import evaluate_probabilistic
from models.shared.splits  import split_daily, TRAIN_END
from models.shared.aci     import aci_intervals, print_report
from models.meta.baseline  import load_meta, OUT_DIR

ACI_TARGET = 0.86   # nominal -> realised ~82% (matches the v2 base coverage)


def _train_arr(df):
    s = df.groupby("date")["revenue"].sum().sort_index()
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"), fill_value=0)
    return s[s.index <= TRAIN_END].values


def run() -> dict:
    path = os.path.join(OUT_DIR, "forecast_ensemble_v2.csv")
    if not os.path.exists(path):
        raise FileNotFoundError("Run `python -m models.meta.ensemble_v2` first.")
    d = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    a, p10, p50, p90 = d.actual.values, d.p10.values, d.p50.values, d.p90.values
    train_arr = _train_arr(load_meta())

    base = evaluate_probabilistic(a, p10, p50, p90, train_arr,
                                  label="Meta ensemble_v2 (prior best)", seasonality=7)

    lo, hi = aci_intervals(p10, p50, p90, a, target_cov=ACI_TARGET)   # P50 untouched
    metrics = evaluate_probabilistic(a, lo, p50, hi, train_arr,
                                     label="Meta v5 (v2 P50 + ACI)", seasonality=7)
    print_report(metrics, "meta",
                 "META — v5 (Adaptive Conformal Inference on v2 blended P50)",
                 base_metrics=base, mean_actual=float(np.mean(a)))

    out = pd.DataFrame({"date": d.date, "actual": a, "p10": lo, "p50": p50, "p90": hi})
    out.to_csv(os.path.join(OUT_DIR, "forecast_v5.csv"), index=False)
    json.dump({k: v for k, v in metrics.items() if isinstance(v, (int, float, str))},
              open(os.path.join(OUT_DIR, "metrics_v5.json"), "w"), indent=2)
    print(f"\n  Saved -> {OUT_DIR}/forecast_v5.csv , metrics_v5.json")
    return metrics


if __name__ == "__main__":
    run()
