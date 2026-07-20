"""
Parametric Response-Curve Fitting — the concave-by-construction layer.
======================================================================
WHY THIS EXISTS (DIAGNOSIS.md, budgetresearch.md §3.2/§3.3/§8.2 Phase 4)
-----------------------------------------------------------------------
The XGBoost response model (response_model.py) is a good *point sampler* but a bad
*curve*: a monotone(+1) tree constraint is ceteris-paribus only and bounds just the
SIGN of the first difference — it cannot guarantee CONCAVITY (monotone ≠ concave,
NeurIPS 2018), and summing predictions across a channel's shifting campaign-type mix
is a Simpson's-paradox setup that can flip aggregate monotonicity. Empirically this is
exactly what happens: Google's swept points are clean and concave, but Meta's
(2,782 train rows, 7→3 campaign-type churn, Spearman(spend,ROAS)≈0) come out
non-monotone and fail validation.

Every production MMM framework (Meridian, Robyn, PyMC-Marketing, LightweightMMM)
*imposes* a parametric concave saturation curve and fits a few parameters — none read
the curve off a free learner. We do the same, torch-free, in scipy:

    XGBoost response model  →  sweep POINTS (spend, P50 revenue)  →  FIT Hill S=1
                                                                     (this module)
    →  concave, monotone, differentiable curve  →  validation + SLSQP allocator

FUNCTIONAL FORM — Hill with slope S=1 (≡ Michaelis–Menten), the "reach" curve:
    r(x)  = Vmax · x / (K + x)         bounded in [0, Vmax), concave everywhere
    r'(x) = Vmax · K / (K + x)²        marginal revenue (what the allocator equalises)
    e(x)  = K / (K + x)                local elasticity ∈ (0,1), declining in x
K is the half-saturation spend (r(K)=Vmax/2). Constraining K to the observed spend
range keeps it identifiable (Jin et al. 2017 §2.2; Wang et al. 2017).

SPARSE-CHANNEL POOLING (Meta):
If a channel's Hill fit is poor or K is unidentified (lands at a bound), we DON'T trust
its own noisy data. We borrow the *shape* from the best-identified channel (Google) —
the torch-free analogue of hierarchical partial pooling (Wang et al. 2017: share the
saturation shape across units, vary only magnitude). Concretely: set Meta's knee at the
same spend-relative position as Google's (K_meta = (K_google/spend1x_google)·spend1x_meta),
then solve Vmax so the curve passes through Meta's anchored 1.0× revenue. Guarantees a
concave, level-consistent curve even when Meta's data can't identify one.

BING: linear by construction (ETS ensemble, no spend feature) — kept linear, capped at
observed max spend (don't extrapolate an 85%-zero channel upward).

READ-ONLY w.r.t. every model: consumes models/budget_simulation/outputs/response_curve.csv
and writes fitted_curves.json. No booster is trained, loaded, or modified.

RUN:  python -m models.budget_simulation.fit_response_curves            # 90d (default)
      python -m models.budget_simulation.fit_response_curves --horizon 60d
OUT:  models/budget_simulation/outputs/fitted_curves.json
      models/budget_simulation/outputs/fitted_curves_points.csv  (fit vs actual)
"""
from __future__ import annotations
import argparse, json, os
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.optimize import curve_fit

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR    = os.path.join(ROOT, "models", "budget_simulation", "outputs")
CURVE_PATH = os.path.join(OUT_DIR, "response_curve.csv")

# Channels whose curve is genuinely fitted from a spend feature. Bing uses an ETS
# ensemble (linear-by-construction in the sim) and is handled separately.
NONLINEAR = ["google", "meta"]
# Fit-acceptance gates. Below R2_MIN, or K pinned at its bound, the channel is POOLED.
R2_MIN      = 0.80
POOL_SOURCE = "google"   # best-identified channel to borrow shape from


# ─────────────────────────────────────────────────────────────────────────────
# Hill S=1 curve + helpers
# ─────────────────────────────────────────────────────────────────────────────

def hill_s1(x, Vmax, K):
    """Michaelis–Menten / Hill S=1: concave, monotone, saturating at Vmax."""
    return Vmax * x / (K + x)


def hill_marginal(x, Vmax, K):
    """r'(x) = Vmax·K/(K+x)² — marginal revenue (allocator equalises this)."""
    return Vmax * K / (K + x) ** 2


def hill_elasticity(x, K):
    """e(x) = K/(K+x) ∈ (0,1), declining in spend."""
    return K / (K + x)


def _r2(y, yhat):
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def _channel_points(df, channel, horizon):
    sub = (df[(df["sweep_channel"] == channel) & (df["horizon"] == horizon)]
           .drop_duplicates("spend_mult").sort_values("spend_mult").reset_index(drop=True))
    return sub["spend"].values.astype(float), sub["p50_revenue"].values.astype(float), sub


def _spend_at_1x(sub):
    row = sub[np.isclose(sub["spend_mult"], 1.0)]
    if len(row):
        return float(row["spend"].iloc[0]), float(row["p50_revenue"].iloc[0])
    # fall back to the median sweep point if 1.0× isn't present
    mid = sub.iloc[len(sub) // 2]
    return float(mid["spend"]), float(mid["p50_revenue"])


# ─────────────────────────────────────────────────────────────────────────────
# Fit one channel
# ─────────────────────────────────────────────────────────────────────────────

def fit_hill(spend, rev):
    """Constrained Hill S=1 fit. K bounded to [min spend, 3× max spend] for identifiability."""
    s_min, s_max = float(spend.min()), float(spend.max())
    k_hi = 3.0 * s_max
    p0 = [float(rev.max()) * 1.5, float(np.median(spend))]
    popt, pcov = curve_fit(
        hill_s1, spend, rev, p0=p0,
        bounds=([0.0, s_min], [np.inf, k_hi]), maxfev=20000)
    Vmax, K = float(popt[0]), float(popt[1])
    perr = np.sqrt(np.diag(pcov))
    r2 = _r2(rev, hill_s1(spend, Vmax, K))
    k_at_bound = (K >= 0.99 * k_hi) or (K <= 1.01 * s_min)
    return {"Vmax": Vmax, "K": K, "r2": r2,
            "K_stderr": float(perr[1]) if np.all(np.isfinite(perr)) else None,
            "K_at_bound": bool(k_at_bound), "k_hi": k_hi, "s_min": s_min, "s_max": s_max}


def pooled_hill(spend1x, rev1x, source_curve):
    """Borrow Google's spend-relative knee, solve Vmax through the 1.0× anchor."""
    knee_ratio = source_curve["K"] / source_curve["spend_1x"]      # shape, dimensionless
    K = knee_ratio * spend1x
    Vmax = rev1x * (K + spend1x) / spend1x                          # pass through anchor
    return {"Vmax": float(Vmax), "K": float(K), "knee_ratio": float(knee_ratio)}


def fit_channel(df, channel, horizon, source_curve=None):
    spend, rev, sub = _channel_points(df, channel, horizon)
    spend1x, rev1x = _spend_at_1x(sub)
    if len(spend) < 3:
        return {"channel": channel, "status": "insufficient_points"}

    fit = fit_hill(spend, rev)
    accept = (fit["r2"] >= R2_MIN) and (not fit["K_at_bound"])
    method = "fitted"

    if not accept and source_curve is not None:
        pooled = pooled_hill(spend1x, rev1x, source_curve)
        Vmax, K = pooled["Vmax"], pooled["K"]
        method = "pooled"
        r2_pooled = _r2(rev, hill_s1(spend, Vmax, K))
        extra = {"pooled_from": POOL_SOURCE, "knee_ratio": pooled["knee_ratio"],
                 "r2_pooled": r2_pooled, "r2_freefit": fit["r2"],
                 "freefit_K_at_bound": fit["K_at_bound"]}
    else:
        Vmax, K = fit["Vmax"], fit["K"]
        extra = {"K_stderr": fit["K_stderr"], "K_at_bound": fit["K_at_bound"]}

    return {
        "channel": channel, "status": "ok", "form": "hill_s1", "method": method,
        "Vmax": float(Vmax), "K": float(K), "r2": float(_r2(rev, hill_s1(spend, Vmax, K))),
        "elasticity_1x": float(hill_elasticity(spend1x, K)),
        "marginal_roi_1x": float(hill_marginal(spend1x, Vmax, K)),
        "spend_1x": float(spend1x), "rev_1x": float(rev1x),
        "observed_spend_range": [float(spend.min()), float(spend.max())],
        **extra,
    }


def fit_bing(df, horizon):
    """Bing: linear (constant ROAS), capped at observed max spend."""
    spend, rev, sub = _channel_points(df, "bing", horizon)
    if len(spend) == 0:
        return {"channel": "bing", "status": "insufficient_points"}
    roas = float(np.median(rev / np.where(spend > 0, spend, np.nan)))
    spend1x, rev1x = _spend_at_1x(sub)
    return {"channel": "bing", "status": "ok", "form": "linear", "method": "linear_capped",
            "slope_roas": roas, "spend_1x": float(spend1x), "rev_1x": float(rev1x),
            "spend_cap": float(spend.max()), "observed_spend_range": [float(spend.min()), float(spend.max())]}


# ─────────────────────────────────────────────────────────────────────────────
# Driver
# ─────────────────────────────────────────────────────────────────────────────

def run(horizon: str = "90d") -> dict:
    if not os.path.exists(CURVE_PATH):
        raise FileNotFoundError(
            f"{CURVE_PATH} not found. Run the sweep first:\n"
            f"  python -m models.budget_simulation.scenario_forecast --sweep --quick --recompute-anchors")
    df = pd.read_csv(CURVE_PATH)

    curves, point_rows = {}, []
    # Google first (it is the pooling source), then Meta (may pool from Google).
    g = fit_channel(df, "google", horizon)
    curves["google"] = g
    src = g if g.get("status") == "ok" else None
    curves["meta"] = fit_channel(df, "meta", horizon, source_curve=src)
    curves["bing"] = fit_bing(df, horizon)

    # fit-vs-actual residual table for every nonlinear channel
    for ch in NONLINEAR:
        c = curves[ch]
        if c.get("status") != "ok":
            continue
        spend, rev, _ = _channel_points(df, ch, horizon)
        pred = hill_s1(spend, c["Vmax"], c["K"])
        for s, a, p in zip(spend, rev, pred):
            point_rows.append({"channel": ch, "spend": round(s, 1), "actual_p50": round(a, 1),
                               "fitted_p50": round(float(p), 1),
                               "resid_pct": round(100 * (p - a) / max(a, 1), 1)})

    report = {"horizon": horizon, "form": "hill_s1", "curves": curves}
    json.dump(report, open(os.path.join(OUT_DIR, "fitted_curves.json"), "w"), indent=2)
    pd.DataFrame(point_rows).to_csv(os.path.join(OUT_DIR, "fitted_curves_points.csv"), index=False)
    _print(report, point_rows)
    return report


def _print(report, point_rows):
    print(f"\n{'='*76}\n  PARAMETRIC RESPONSE CURVES (Hill S=1)  —  horizon {report['horizon']}\n{'='*76}")
    print(f"  {'Channel':<9} {'method':>8} {'Vmax':>12} {'K (₹)':>10} {'e(1x)':>7} {'R²':>7}  notes")
    print(f"  {'-'*72}")
    for ch, c in report["curves"].items():
        if c.get("status") != "ok":
            print(f"  {ch:<9} {c.get('status',''):>8}"); continue
        if c["form"] == "linear":
            print(f"  {ch:<9} {'linear':>8} {'—':>12} {'—':>10} {'1.000':>7} {'—':>7}  "
                  f"ROAS={c['slope_roas']:.3f}, capped@{c['spend_cap']:,.0f}")
            continue
        note = ""
        if c["method"] == "pooled":
            note = f"pooled from {c['pooled_from']} (freefit R²={c['r2_freefit']:.2f}, K@bound={c['freefit_K_at_bound']})"
        elif c.get("K_at_bound"):
            note = "K at bound — weak saturation"
        print(f"  {ch:<9} {c['method']:>8} {c['Vmax']:>12,.0f} {c['K']:>10,.0f} "
              f"{c['elasticity_1x']:>7.3f} {c['r2']:>7.3f}  {note}")
    # fit vs actual
    if point_rows:
        print(f"\n  FIT vs ACTUAL (sweep points)")
        print(f"  {'channel':<8} {'spend':>10} {'actual':>12} {'fitted':>12} {'resid%':>8}")
        for r in point_rows:
            print(f"  {r['channel']:<8} {r['spend']:>10,.0f} {r['actual_p50']:>12,.0f} "
                  f"{r['fitted_p50']:>12,.0f} {r['resid_pct']:>+8.1f}")
    print(f"\n  Saved → {os.path.relpath(OUT_DIR, ROOT)}/fitted_curves.json , fitted_curves_points.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fit parametric Hill S=1 response curves to the sweep")
    ap.add_argument("--horizon", default="90d", choices=["30d", "60d", "90d"])
    args = ap.parse_args()
    run(args.horizon)
