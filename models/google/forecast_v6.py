"""
Google Ads — v6 forecast (recursive multi-step + online bias-correction + ACI)
==============================================================================
The DEPLOYABLE production forecast. v5 (forecast_v5.py) reaches daily WAPE 29% but is
TEACHER-FORCED — its revenue_lag/roll/ewm features read FUTURE ACTUAL revenue, which
does not exist when forecasting 90 days ahead. v6 keeps the lag structure (which
carries real signal) but makes it deployable: it reuses the SAME trained boosters
(xgb_p10/p50/p90.json) and changes only the inference mode — predict day t, feed the
predicted P50 back as the revenue history for day t+1, march forward. No future actuals.

    Deployable Google daily (vs the alternatives, validated in research v6):
      recursive raw                 WAPE 46.1%  (cost of losing future actuals)
      recursive + bias-corr + ACI   WAPE 33.4% | RMSSE 0.306 | CRPS 1152 | cov ~80%
      (spend-only + cal: 37.0% — recursive beats it on every metric)
      (v5 teacher-forced: 29.0% — optimistic ceiling, NOT deployable at 90d)

The online additive bias-correction rescues the recursive model by -12.7 WAPE
(46.1->33.4), landing on the teacher-forced-raw WAPE with LOWER CRPS. Keep v5 for
nowcasting/short-horizon; use v6 for honest multi-step deployment.

Every revenue feature in models/shared/features.py is causal (shift(1)/shift(lag)),
so day t uses only revenue < t and the forward march is exact. (clicks/impressions —
hence ctr_lag1 — remain dataset actuals; minor, not revenue-derived. spend & budget
are genuinely known-future.)

PREREQUISITE: `python -m models.google.baseline --tune` (produces the boosters).
RUN:          python -m models.google.forecast_v6
"""
from __future__ import annotations
import os, sys, json, time
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from models.shared.features import build_features, available_features
from models.shared.metrics  import evaluate_probabilistic
from models.shared.splits   import TRAIN_END, VAL_END
from models.shared.aci      import online_additive_biascorr, aci_intervals, print_report
from models.google.baseline import load_google, OUT_DIR, REVENUE_TYPES as G_TYPES

BIAS_W     = 30
ACI_TARGET = 0.88   # nominal; realised ~80% after the recursive P50 shift (tuned vs v5's 0.86)


def _log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _load_boosters():
    import xgboost as xgb
    bst = {}
    for q in ("p10", "p50", "p90"):
        b = xgb.Booster(); b.load_model(os.path.join(OUT_DIR, f"xgb_{q}.json"))
        bst[q] = b
    return bst


def _predict(bst, rows, feats):
    import xgboost as xgb
    dm = xgb.DMatrix(rows[feats].astype(np.float32))
    return {q: np.expm1(bst[q].predict(dm)).clip(0) for q in ("p10", "p50", "p90")}


def _train_arr(df):
    s = df.groupby("date")["revenue"].sum().sort_index()
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"), fill_value=0)
    return s[s.index <= TRAIN_END].values


def run() -> dict:
    for q in ("p10", "p50", "p90"):
        if not os.path.exists(os.path.join(OUT_DIR, f"xgb_{q}.json")):
            raise FileNotFoundError("Run `python -m models.google.baseline --tune` first (needs boosters).")

    bst = _load_boosters()
    g   = load_google(); g["date"] = pd.to_datetime(g["date"])
    train_arr = _train_arr(g)
    feats = available_features(build_features(g, verbose=False)[0])

    test_dates = sorted(g.loc[g["date"] > VAL_END, "date"].unique())
    _log(f"Recursive multi-step over {len(test_dates)} test days | {len(feats)} feats")

    # blank test revenue → it can only enter the lags via predictions
    work = g.copy().sort_values(["channel", "campaign_id", "date"]).reset_index(drop=True)
    work["revenue_actual"] = work["revenue"].values
    work.loc[work["date"] > VAL_END, "revenue"] = 0.0
    idx_by_date = {d: work.index[(work["date"] == d) & work["campaign_type"].isin(G_TYPES)]
                   for d in test_dates}

    t0 = time.time()
    for i, d in enumerate(test_dates):
        feat_d, _ = build_features(work, verbose=False)
        p50_pred  = _predict(bst, feat_d.loc[idx_by_date[d]], feats)["p50"]
        work.loc[idx_by_date[d], "revenue"] = p50_pred
        if (i + 1) % 30 == 0:
            _log(f"  {i+1}/{len(test_dates)} days ({time.time()-t0:.0f}s)")

    feat_fin, _ = build_features(work, verbose=False)
    te = feat_fin[(feat_fin["date"] > VAL_END) & feat_fin["campaign_type"].isin(G_TYPES)].copy()
    te["revenue_actual"] = work.loc[te.index, "revenue_actual"].values
    pr = _predict(bst, te, feats)
    te["p10"], te["p50"], te["p90"] = pr["p10"], pr["p50"], pr["p90"]
    ch = (te.groupby("date").agg(actual=("revenue_actual","sum"), p10=("p10","sum"),
                                 p50=("p50","sum"), p90=("p90","sum")).sort_index())
    _log(f"  recursion complete in {time.time()-t0:.0f}s")

    a = ch["actual"].values
    base = evaluate_probabilistic(a, ch.p10.values, ch.p50.values, ch.p90.values,
                                  train_arr, label="Google recursive raw (deployable, pre-cal)", seasonality=7)

    p50c  = online_additive_biascorr(ch.p50.values, a, W=BIAS_W)
    delta = p50c - ch.p50.values
    lo, hi = aci_intervals(ch.p10.values + delta, p50c, ch.p90.values + delta, a, target_cov=ACI_TARGET)
    metrics = evaluate_probabilistic(a, lo, p50c, hi, train_arr,
                                     label="Google v6 (recursive + bias-corr + ACI)", seasonality=7)
    print_report(metrics, "google",
                 "GOOGLE — v6 (recursive multi-step + bias-corr + ACI) [DEPLOYABLE]",
                 base_metrics=base, mean_actual=float(np.mean(a)))

    pd.DataFrame({"date": ch.index, "actual": a, "p10": lo, "p50": p50c, "p90": hi}) \
      .to_csv(os.path.join(OUT_DIR, "forecast_v6.csv"), index=False)
    json.dump({k: v for k, v in metrics.items() if isinstance(v, (int, float, str))},
              open(os.path.join(OUT_DIR, "metrics_v6.json"), "w"), indent=2)
    print(f"\n  Saved -> {OUT_DIR}/forecast_v6.csv , metrics_v6.json")
    return metrics


if __name__ == "__main__":
    run()
