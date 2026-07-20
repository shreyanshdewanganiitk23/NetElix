"""
Bing Ads — v5 forecast (Adaptive Conformal Inference on the intermittent ensemble)
==================================================================================
Post-hoc interval recalibration over the intermittent ensemble (SBA+TSB+ETS, the
channel winner). The ensemble P50 is kept untouched — Bing's point forecast (ETS)
is already EXCELLENT (RMSSE 0.38) and the series is ~92% zeros, so additive point
bias-correction is not meaningful (same reasoning as Meta).

The ONE open calibration gap is over-coverage: the block-bootstrap + EnCQR
intervals cover 91.1% vs the 80% target (~11pp too wide). ACI recalibrates each
tail online with a locally-normalised non-conformity score so the interval tracks
the nominal target instead of statically over-covering.

    Prior best (intermittent ensemble):  CRPS 42.28 | Coverage80 91.1% (over) | Winkler 658
    v5 (ensemble P50 + ACI intervals)  :  intervals tightened toward 80% nominal

Paper grounding: Gibbs & Candès Adaptive Conformal Inference; locally-adaptive
non-conformity score (Lei et al. 2018). Shares models/shared/aci.py with the
Google/Meta v5 layers.

PREREQUISITE: run `python -m models.bing.improved` first (produces
              forecast_intermittent_ensemble.csv that this layer consumes).
RUN:          python -m models.bing.forecast_v5
"""
from __future__ import annotations
import os, sys, json
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from models.shared.metrics import evaluate_probabilistic
from models.shared.splits  import TRAIN_END
from models.shared.aci     import aci_intervals, print_report
from models.bing.baseline  import load_bing, OUT_DIR

ACI_TARGET = 0.84   # nominal; realised tracks toward ~80% (base over-covers at 91%)


def _train_arr(df):
    s = df.groupby("date")["revenue"].sum().sort_index()
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"), fill_value=0)
    return s[s.index <= TRAIN_END].values


def run() -> dict:
    path = os.path.join(OUT_DIR, "forecast_intermittent_ensemble.csv")
    if not os.path.exists(path):
        raise FileNotFoundError("Run `python -m models.bing.improved` first.")
    d = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    a, p10, p50, p90 = d.actual.values, d.p10.values, d.p50.values, d.p90.values
    train_arr = _train_arr(load_bing())

    base = evaluate_probabilistic(a, p10, p50, p90, train_arr,
                                  label="Bing intermittent ensemble (prior best)", seasonality=7)

    lo, hi = aci_intervals(p10, p50, p90, a, target_cov=ACI_TARGET)   # P50 untouched
    metrics = evaluate_probabilistic(a, lo, p50, hi, train_arr,
                                     label="Bing v5 (ensemble P50 + ACI)", seasonality=7)
    print_report(metrics, "bing",
                 "BING — v5 (Adaptive Conformal Inference on intermittent ensemble)",
                 base_metrics=base, mean_actual=float(np.mean(a)))

    out = pd.DataFrame({"date": d.date, "actual": a, "p10": lo, "p50": p50, "p90": hi})
    out.to_csv(os.path.join(OUT_DIR, "forecast_v5.csv"), index=False)
    json.dump({k: v for k, v in metrics.items() if isinstance(v, (int, float, str))},
              open(os.path.join(OUT_DIR, "metrics_v5.json"), "w"), indent=2)
    print(f"\n  Saved -> {OUT_DIR}/forecast_v5.csv , metrics_v5.json")
    return metrics


if __name__ == "__main__":
    run()
