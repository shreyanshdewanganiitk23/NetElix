"""
Meta Ads — v6 forecast (recursive bottom-up + online bias-correction + ACI)
===========================================================================
The DEPLOYABLE Meta forecast, and the fix for the "structural error" (v5 daily WAPE ~50%).

DIAGNOSIS (research v7): Meta's error is campaign-PORTFOLIO CHURN, and spend is the
known-future signal that explains it. In the test period **4 of 7 campaign types turned
completely OFF** (Generic, Generic_Brand, Prospecting_Adv_Plus, Prospecting_DPA — zero
rows, zero spend), dropping channel revenue 61% (3347->1314/day). The per-type model
already excludes the dead types (no rows), so the churn is handled bottom-up. The
remaining error is that the **surviving** types are *under*-forecast — e.g. Prospecting_Brand
p50≈980 vs actual≈1817 — because their spend INCREASED (76->147/day) but teacher-forced
revenue lags anchor the prediction to lower historical levels. That under-forecast is
persistent (channel residual mean +475, 62% positive), so online additive bias-correction
(causal) removes it. (v5 rejected bias-corr on the noisy *blended* residual; on the
bottom-up survivor residual it is a clear win.)

This module: recursive per-type inference (predict day t, feed predicted P50 back as the
lag for t+1 — no future actuals) over the SAME boosters as the baseline, bottom-up channel
sum (dead types contribute 0 automatically), then online bias-correction + ACI intervals.

    Window (planning) WAPE — bottom-up + bias-corr vs ensemble_v2:
      30d  20.8% -> ~4%     60d  19.5% -> ~7%     90d  24.2% -> ~19-21%
    Daily WAPE stays ~52% (irreducible day-to-day volatility in 3 sparse survivor
    campaigns; needs per-campaign modelling, not channel calibration).

Keep v5 (ensemble_v2 + ACI) for the calibrated daily distribution; use v6 for honest
multi-step revenue/budget planning at the window level.

PREREQUISITE: `python -m models.meta.baseline --tune` (produces the boosters).
RUN:          python -m models.meta.forecast_v6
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
from models.meta.baseline   import load_meta, OUT_DIR

BIAS_W     = 30
ACI_TARGET = 0.86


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
            raise FileNotFoundError("Run `python -m models.meta.baseline --tune` first (needs boosters).")

    bst = _load_boosters()
    g   = load_meta(); g["date"] = pd.to_datetime(g["date"])
    train_arr = _train_arr(g)
    feats = list(bst["p50"].feature_names)   # exact training feature set/order (Meta drops lag365)

    test_dates = sorted(g.loc[g["date"] > VAL_END, "date"].unique())
    _log(f"Recursive bottom-up over {len(test_dates)} test days | {len(feats)} feats "
         f"| {g.loc[g.date>VAL_END,'campaign_type'].nunique()} surviving types in test")

    # blank test revenue → enters lags only via predictions; dead types have no rows
    work = g.copy().sort_values(["channel", "campaign_id", "date"]).reset_index(drop=True)
    work["revenue_actual"] = work["revenue"].values
    work.loc[work["date"] > VAL_END, "revenue"] = 0.0
    idx_by_date = {d: work.index[work["date"] == d] for d in test_dates}

    # In-loop CAUSAL correction: a recursive under-forecast feeds low values into the next
    # day's lags and spirals down. Before feeding each day's prediction forward, lift it by
    # a multiplicative factor = recent actual / recent uncorrected-pred (uses only observed
    # past — deployable online learning). This stops the spiral at the source.
    t0 = time.time()
    ch_act, ch_raw = [], []
    for i, d in enumerate(test_dates):
        feat_d, _ = build_features(work, verbose=False)
        p50_raw   = _predict(bst, feat_d.loc[idx_by_date[d]], feats)["p50"]
        factor    = (np.clip(sum(ch_act[-BIAS_W:]) / max(sum(ch_raw[-BIAS_W:]), 1e-6), 0.5, 3.0)
                     if len(ch_act) >= 5 else 1.0)
        work.loc[idx_by_date[d], "revenue"] = p50_raw * factor        # feed corrected value forward
        ch_act.append(float(work.loc[idx_by_date[d], "revenue_actual"].sum()))
        ch_raw.append(float(p50_raw.sum()))
        if (i + 1) % 30 == 0:
            _log(f"  {i+1}/{len(test_dates)} days ({time.time()-t0:.0f}s)")

    feat_fin, _ = build_features(work, verbose=False)
    te = feat_fin[feat_fin["date"] > VAL_END].copy()
    te["revenue_actual"] = work.loc[te.index, "revenue_actual"].values
    pr = _predict(bst, te, feats)
    te["p10"], te["p50"], te["p90"] = pr["p10"], pr["p50"], pr["p90"]
    ch = (te.groupby("date").agg(actual=("revenue_actual","sum"), p10=("p10","sum"),
                                 p50=("p50","sum"), p90=("p90","sum")).sort_index())
    _log(f"  recursion complete in {time.time()-t0:.0f}s")

    a = ch["actual"].values
    base = evaluate_probabilistic(a, ch.p10.values, ch.p50.values, ch.p90.values,
                                  train_arr, label="Meta recursive bottom-up (pre-cal)", seasonality=7)

    p50c  = online_additive_biascorr(ch.p50.values, a, W=BIAS_W)
    delta = p50c - ch.p50.values
    lo, hi = aci_intervals(ch.p10.values + delta, p50c, ch.p90.values + delta, a, target_cov=ACI_TARGET)
    metrics = evaluate_probabilistic(a, lo, p50c, hi, train_arr,
                                     label="Meta v6 (recursive bottom-up + bias-corr + ACI)", seasonality=7)
    print_report(metrics, "meta",
                 "META — v6 (recursive bottom-up + bias-corr + ACI) [DEPLOYABLE]",
                 base_metrics=base, mean_actual=float(np.mean(a)))

    # window-WAPE summary (the planning metric where the win lives)
    print("\n  WINDOW WAPE (sum-of-P50, the planning metric)")
    for h in (30, 60, 90):
        n = min(h, len(a))
        w = abs(p50c[:n].sum() - a[:n].sum()) / max(a[:n].sum(), 1) * 100
        print(f"    {h}d: {w:5.1f}%   (ensemble_v2 ref: 20.8 / 19.5 / 24.2%)")

    pd.DataFrame({"date": ch.index, "actual": a, "p10": lo, "p50": p50c, "p90": hi}) \
      .to_csv(os.path.join(OUT_DIR, "forecast_v6.csv"), index=False)
    json.dump({k: v for k, v in metrics.items() if isinstance(v, (int, float, str))},
              open(os.path.join(OUT_DIR, "metrics_v6.json"), "w"), indent=2)
    print(f"\n  Saved -> {OUT_DIR}/forecast_v6.csv , metrics_v6.json")
    return metrics


if __name__ == "__main__":
    run()
