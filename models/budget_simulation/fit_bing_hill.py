"""
Fit a Hill S=1 curve to Bing's RAW canonical data and re-run the SLSQP allocator.
==================================================================================
CONTEXT
-------
Bing is currently modelled as LINEAR in the allocator (fit_response_curves.py treats
Bing's ETS ensemble as linear-by-construction because the ensemble has no spend feature).
However, Bing's raw canonical data shows strong saturation: ROAS declines from ~19× at
low spend to ~0.37× at high spend across spend deciles. This script fits a proper Hill
S=1 curve to those decile means, anchors it to the simulation's reference level, then
re-runs the SLSQP max-revenue allocator to compare the Hill-Bing vs linear-Bing allocation.

IDENTIFICATION CAVEAT  ← READ BEFORE INTERPRETING RESULTS
----------------------------------------------------------
A Hill curve fitted to raw (date, spend, revenue) pairs from an observational ad campaign
faces a fundamental endogeneity problem: spend and latent demand are correlated over time
(high-season → both spend UP and conversions UP, not because spend caused them). This makes
the raw-data Hill fit biased toward *underestimating* K (the half-saturation point) and
*overestimating* saturation — i.e., the curve looks more concave than the true response.

The sweep-based Hill in fit_response_curves.py avoids this by fixing all other channels
and varying only Bing's spend multiplier, then reading off the counterfactual revenue from
the XGBoost response model (ceteris-paribus). That is the preferred curve for the allocator.

This file is a *diagnostic* and *sensitivity analysis*: if the Hill-Bing allocator
produces meaningfully different recommendations than linear-Bing, it flags that the linear
assumption matters and the sweep-based saturation curve should be trusted.

ANCHOR
------
The raw-data Hill's absolute level can differ from the simulation's reference level.
We re-solve Vmax so that hill(spend_1x, Vmax_anchored, K_raw) = rev_1x (from
fitted_curves.json), making the Hill level-consistent with the simulation before comparing.

RUN:  python -m models.budget_simulation.fit_bing_hill
OUT:  models/budget_simulation/outputs/bing_hill_curve.json
      models/budget_simulation/outputs/bing_hill_allocation.json
"""
from __future__ import annotations
import json, os
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize, Bounds

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

ROOT    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CANON   = os.path.join(ROOT, "data", "canonical")
OUT_DIR = os.path.join(ROOT, "models", "budget_simulation", "outputs")

BING_CSV     = os.path.join(CANON, "bing_canonical.csv")
CURVES_JSON  = os.path.join(OUT_DIR, "fitted_curves.json")
CURVE_OUT    = os.path.join(OUT_DIR, "bing_hill_curve.json")
ALLOC_OUT    = os.path.join(OUT_DIR, "bing_hill_allocation.json")

# Allocator parameters (mirror allocate.py)
LB_MULT = 0.5
UB_MULT = 2.0

# Accept raw-data Hill fit if R² >= this threshold
R2_MIN_RAW = 0.70


# ─────────────────────────────────────────────────────────────────────────────
# Hill S=1 helpers  (self-contained, no import from fit_response_curves.py)
# ─────────────────────────────────────────────────────────────────────────────

def _hill(x, Vmax, K):
    """Michaelis-Menten / Hill S=1: r(x) = Vmax·x / (K+x)."""
    return Vmax * x / (K + x)


def _hill_marg(x, Vmax, K):
    """Marginal revenue r'(x) = Vmax·K / (K+x)²."""
    return Vmax * K / (K + x) ** 2


def _hill_elasticity(x, K):
    """Local elasticity e(x) = K / (K+x)  ∈ (0,1), declining in spend."""
    return K / (K + x)


def _r2(y, yhat):
    ss_res = float(np.sum((np.asarray(y) - np.asarray(yhat)) ** 2))
    ss_tot = float(np.sum((np.asarray(y) - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


# ─────────────────────────────────────────────────────────────────────────────
# Step 1-3: Load and aggregate Bing canonical data
# ─────────────────────────────────────────────────────────────────────────────

def load_bing_channel_day():
    """Load bing_canonical.csv, aggregate to channel-day, filter active days."""
    df = pd.read_csv(BING_CSV, parse_dates=["date"])
    daily = (df.groupby("date", as_index=False)
               .agg(spend=("spend", "sum"), revenue=("revenue", "sum")))
    active = daily[(daily["spend"] > 0) & (daily["revenue"] > 0)].copy()
    active = active.sort_values("spend").reset_index(drop=True)
    print(f"\n  Bing canonical: {len(df):,} campaign-day rows  →  "
          f"{len(daily):,} channel-days  →  {len(active):,} active (spend>0 & rev>0)")
    return active


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Bin into spend deciles
# ─────────────────────────────────────────────────────────────────────────────

def compute_deciles(active, n_bins=10):
    """Bin active days into spend deciles; return per-decile (spend_mean, rev_mean)."""
    active = active.copy()
    active["decile"] = pd.qcut(active["spend"], q=n_bins, labels=False, duplicates="drop")
    decile_df = (active.groupby("decile", as_index=True)
                       .agg(spend_mean=("spend", "mean"),
                            rev_mean=("revenue", "mean"),
                            n=("spend", "count"))
                       .reset_index())
    decile_df["roas"] = decile_df["rev_mean"] / decile_df["spend_mean"].clip(lower=1e-9)
    return decile_df


# ─────────────────────────────────────────────────────────────────────────────
# Step 5: Fit Hill S=1 to decile means
# ─────────────────────────────────────────────────────────────────────────────

def fit_hill_to_deciles(decile_df):
    """Fit Hill S=1 to decile (spend_mean, rev_mean) pairs."""
    spend = decile_df["spend_mean"].values.astype(float)
    rev   = decile_df["rev_mean"].values.astype(float)

    s_min, s_max = float(spend.min()), float(spend.max())
    k_lo = s_min
    k_hi = 3.0 * s_max
    p0   = [float(rev.max()) * 1.5, float(np.median(spend))]

    popt, pcov = curve_fit(
        _hill, spend, rev, p0=p0,
        bounds=([0.0, k_lo], [np.inf, k_hi]),
        maxfev=20000,
    )
    Vmax_raw, K_raw = float(popt[0]), float(popt[1])
    perr = np.sqrt(np.diag(pcov))
    r2   = _r2(rev, _hill(spend, Vmax_raw, K_raw))

    k_at_bound = (K_raw >= 0.99 * k_hi) or (K_raw <= 1.01 * k_lo)

    return {
        "Vmax_raw": Vmax_raw,
        "K_raw":    K_raw,
        "r2":       r2,
        "K_stderr": float(perr[1]) if np.all(np.isfinite(perr)) else None,
        "K_at_bound": bool(k_at_bound),
        "k_lo": k_lo,
        "k_hi": k_hi,
        "spend_decile_range": [s_min, s_max],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Step 6: Anchor to simulation level
# ─────────────────────────────────────────────────────────────────────────────

def anchor_vmax(K_raw, spend_1x, rev_1x):
    """Re-solve Vmax so hill(spend_1x, Vmax, K_raw) = rev_1x.

    hill(x, Vmax, K) = Vmax·x/(K+x)  →  Vmax = rev_1x·(K+x)/x
    """
    Vmax_anchored = rev_1x * (K_raw + spend_1x) / spend_1x
    return float(Vmax_anchored)


# ─────────────────────────────────────────────────────────────────────────────
# Step 7: Print diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def _print_decile_table(decile_df):
    print(f"\n  {'Decile':>7} {'n':>5} {'spend_mean':>12} {'rev_mean':>12} {'roas':>8}")
    print(f"  {'-'*50}")
    for _, row in decile_df.iterrows():
        print(f"  {int(row['decile']):>7} {int(row['n']):>5} "
              f"{row['spend_mean']:>12,.1f} {row['rev_mean']:>12,.1f} {row['roas']:>8.2f}")


def _print_fit_summary(fit_raw, Vmax_anchored, K_raw, spend_1x, rev_1x,
                       bing_linear_roas, accepted):
    print(f"\n  ── Hill S=1 raw-data fit ──")
    print(f"  Vmax_raw        = {fit_raw['Vmax_raw']:>14,.1f}")
    k_stderr_str = f"{fit_raw['K_stderr']:.1f}" if fit_raw["K_stderr"] is not None else "N/A"
    print(f"  K_raw           = {fit_raw['K_raw']:>14,.1f}  "
          f"(K_stderr={k_stderr_str})")
    print(f"  R² (deciles)    = {fit_raw['r2']:>14.4f}  "
          f"({'ACCEPTED' if accepted else 'REJECTED — below R2_MIN=' + str(R2_MIN_RAW)})")
    print(f"  K at bound?     = {fit_raw['K_at_bound']}")
    print(f"\n  ── Simulation-anchored Hill ──")
    print(f"  spend_1x        = {spend_1x:>14,.0f}")
    print(f"  rev_1x          = {rev_1x:>14,.0f}")
    print(f"  Vmax_anchored   = {Vmax_anchored:>14,.1f}")
    print(f"  K (unchanged)   = {K_raw:>14,.1f}")
    e1x = _hill_elasticity(spend_1x, K_raw)
    mr1x = _hill_marg(spend_1x, Vmax_anchored, K_raw)
    rev_check = _hill(spend_1x, Vmax_anchored, K_raw)
    print(f"  hill(spend_1x)  = {rev_check:>14,.1f}  (should equal rev_1x={rev_1x:,.0f})")
    print(f"  e(1x)           = {e1x:>14.4f}  (elasticity; <1 → concave/saturating)")
    print(f"  marginal ROI(1x)= {mr1x:>14.4f}")
    print(f"\n  ── Comparison at spend_1x ──")
    print(f"  Hill revenue    = {rev_check:>14,.0f}")
    print(f"  Linear revenue  = {bing_linear_roas * spend_1x:>14,.0f}  "
          f"(linear ROAS={bing_linear_roas:.4f})")


# ─────────────────────────────────────────────────────────────────────────────
# SLSQP helpers  (self-contained, no import from allocate.py)
# ─────────────────────────────────────────────────────────────────────────────

def _revenue(ch, x):
    """Evaluate a channel's response curve at spend x."""
    if ch["form"] == "hill_s1":
        return _hill(x, ch["Vmax"], ch["K"])
    elif ch["form"] == "linear":
        return ch["slope_roas"] * x
    raise ValueError(f"Unknown form: {ch['form']}")


def _marginal(ch, x):
    """Evaluate a channel's marginal revenue at spend x."""
    if ch["form"] == "hill_s1":
        return float(np.atleast_1d(_hill_marg(x, ch["Vmax"], ch["K"]))[0])
    elif ch["form"] == "linear":
        return float(ch["slope_roas"])
    raise ValueError(f"Unknown form: {ch['form']}")


def _total_response(chans, x):
    return float(sum(_revenue(c, xi) for c, xi in zip(chans, x)))


def _build_bounds(chans):
    x0 = np.array([c["spend_1x"] for c in chans], dtype=float)
    lb = LB_MULT * x0
    ub = UB_MULT * x0
    # for linear channels with a spend cap, honour it
    for i, c in enumerate(chans):
        if c["form"] == "linear" and "spend_cap" in c:
            ub[i] = min(ub[i], c["spend_cap"])
    return x0, lb, ub


def _optimize_max_response(chans, budget):
    x0, lb, ub = _build_bounds(chans)
    cons = [{"type": "eq", "fun": lambda x: np.sum(x) - budget}]
    res = minimize(
        lambda x: -_total_response(chans, x), x0, method="SLSQP",
        bounds=Bounds(lb, ub), constraints=cons,
        options={"ftol": 1e-9, "maxiter": 1000},
    )
    return res, x0, lb, ub


def _build_alloc_report(chans, res, x0, lb, ub, scenario, horizon, label, budget):
    x = res.x
    cur_rev = _total_response(chans, x0)
    opt_rev = _total_response(chans, x)
    rows = []
    for i, c in enumerate(chans):
        pinned = ("lower" if np.isclose(x[i], lb[i], rtol=1e-3) else
                  ("upper" if np.isclose(x[i], ub[i], rtol=1e-3) else ""))
        rows.append({
            "channel":       c["name"],
            "curve_form":    c["form"],
            "current_spend": round(float(x0[i]), 0),
            "opt_spend":     round(float(x[i]),  0),
            "delta_spend":   round(float(x[i] - x0[i]), 0),
            "delta_pct":     round(100 * (x[i] - x0[i]) / max(x0[i], 1), 1),
            "current_rev":   round(float(_revenue(c, x0[i])), 0),
            "opt_rev":       round(float(_revenue(c, x[i])),  0),
            "opt_roas":      round(float(_revenue(c, x[i]) / max(x[i], 1e-9)), 3),
            "marginal_roi":  round(float(_marginal(c, x[i])), 4),
            "bound_pinned":  pinned,
        })
    interior = [r["marginal_roi"] for r in rows if not r["bound_pinned"]]
    return {
        "scenario":             scenario,
        "bing_curve_label":     label,
        "horizon":              horizon,
        "success":              bool(res.success),
        "message":              str(res.message),
        "budget":               round(float(budget), 0),
        "current_total_spend":  round(float(x0.sum()), 0),
        "opt_total_spend":      round(float(x.sum()),  0),
        "current_total_rev":    round(cur_rev, 0),
        "opt_total_rev":        round(opt_rev, 0),
        "revenue_lift":         round(opt_rev - cur_rev, 0),
        "revenue_lift_pct":     round(100 * (opt_rev - cur_rev) / max(cur_rev, 1), 2),
        "current_roas":         round(cur_rev / max(x0.sum(), 1e-9), 3),
        "opt_roas":             round(opt_rev / max(x.sum(), 1e-9), 3),
        "channels":             rows,
        "marginal_spread_interior": (
            round(float(max(interior) - min(interior)), 4) if len(interior) >= 2 else 0.0),
        "n_interior": len(interior),
    }


def _print_alloc_report(rep):
    label = rep["bing_curve_label"]
    print(f"\n{'='*82}")
    print(f"  ALLOCATION — {rep['scenario'].upper()}  [{label}]  (horizon {rep['horizon']})")
    print(f"{'='*82}")
    if not rep["success"]:
        print(f"  WARNING: optimizer did not converge: {rep['message']}")
    print(f"  {'Channel':<9} {'curve':>10} {'cur spend':>11} {'opt spend':>11} "
          f"{'Δ%':>7} {'opt rev':>11} {'ROAS':>8} {'mROI':>8} {'pin':>6}")
    print(f"  {'-'*78}")
    for r in rep["channels"]:
        print(f"  {r['channel']:<9} {r['curve_form']:>10} {r['current_spend']:>11,.0f} "
              f"{r['opt_spend']:>11,.0f} {r['delta_pct']:>+7.1f} {r['opt_rev']:>11,.0f} "
              f"{r['opt_roas']:>8.2f} {r['marginal_roi']:>8.3f} {r['bound_pinned']:>6}")
    print(f"  {'-'*78}")
    print(f"  Total spend : {rep['current_total_spend']:>13,.0f}  →  {rep['opt_total_spend']:,.0f}")
    print(f"  Total revenue: {rep['current_total_rev']:>12,.0f}  →  {rep['opt_total_rev']:,.0f}  "
          f"(lift {rep['revenue_lift']:+,.0f}, {rep['revenue_lift_pct']:+.2f}%)")
    print(f"  Blended ROAS : {rep['current_roas']:>13.3f}  →  {rep['opt_roas']:.3f}")
    print(f"  Marginal-ROI spread ({rep['n_interior']} interior): "
          f"{rep['marginal_spread_interior']:.4f}  (→0 = equimarginal)")
    pins = [r["channel"] for r in rep["channels"] if r["bound_pinned"]]
    if pins:
        print(f"  WARNING bound-pinned (off-support): {', '.join(pins)}")


# ─────────────────────────────────────────────────────────────────────────────
# Step 8-9: Re-run allocator and compare
# ─────────────────────────────────────────────────────────────────────────────

def _compare_allocations(rep_hill, rep_linear):
    """Print a side-by-side delta of Hill-Bing vs linear-Bing allocation."""
    print(f"\n{'='*82}")
    print(f"  COMPARISON: Hill-Bing vs Linear-Bing (SLSQP max_response, same budget)")
    print(f"{'='*82}")
    print(f"  {'Channel':<9} {'linear spend':>13} {'hill spend':>13} {'Δ spend':>10} "
          f"{'linear rev':>12} {'hill rev':>12} {'Δ rev':>10}")
    print(f"  {'-'*80}")

    lin_by_ch  = {r["channel"]: r for r in rep_linear["channels"]}
    hill_by_ch = {r["channel"]: r for r in rep_hill["channels"]}

    for ch in lin_by_ch:
        lr = lin_by_ch[ch]
        hr = hill_by_ch[ch]
        d_spend = hr["opt_spend"] - lr["opt_spend"]
        d_rev   = hr["opt_rev"]   - lr["opt_rev"]
        print(f"  {ch:<9} {lr['opt_spend']:>13,.0f} {hr['opt_spend']:>13,.0f} "
              f"{d_spend:>+10,.0f} {lr['opt_rev']:>12,.0f} {hr['opt_rev']:>12,.0f} "
              f"{d_rev:>+10,.0f}")

    print(f"  {'-'*80}")
    dl_rev = rep_linear["opt_total_rev"]
    dh_rev = rep_hill["opt_total_rev"]
    print(f"  {'TOTAL':<9} {rep_linear['opt_total_spend']:>13,.0f} "
          f"{rep_hill['opt_total_spend']:>13,.0f} {'':>10} "
          f"{dl_rev:>12,.0f} {dh_rev:>12,.0f} {dh_rev - dl_rev:>+10,.0f}")
    print(f"\n  Hill-Bing projected opt revenue : {dh_rev:>12,.0f}")
    print(f"  Linear-Bing projected opt revenue: {dl_rev:>12,.0f}")
    print(f"  Difference (Hill − Linear)       : {dh_rev - dl_rev:>+12,.0f}  "
          f"({100*(dh_rev-dl_rev)/max(dl_rev,1):+.2f}%)")
    print(f"\n  CAVEAT: Hill curve was fitted to observational (date × spend) data.")
    print(f"  Spend correlates with seasonal demand → saturation is likely OVERSTATED.")
    print(f"  Treat Hill-Bing as a sensitivity bound, not the preferred forecast.")
    print(f"  Preferred curve: sweep-based Hill from fit_response_curves.py.")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ── Load simulation reference curves ──────────────────────────────────────
    if not os.path.exists(CURVES_JSON):
        raise FileNotFoundError(
            f"{CURVES_JSON} not found.\n"
            f"Run first:  python -m models.budget_simulation.fit_response_curves")
    with open(CURVES_JSON) as f:
        fitted = json.load(f)
    horizon = fitted["horizon"]

    bing_sim = fitted["curves"]["bing"]
    spend_1x = float(bing_sim["spend_1x"])
    rev_1x   = float(bing_sim["rev_1x"])

    # ── Bing raw data: load, aggregate, filter ────────────────────────────────
    print(f"\n{'='*76}")
    print(f"  FIT BING HILL S=1 FROM RAW CANONICAL DATA")
    print(f"{'='*76}")

    active = load_bing_channel_day()

    if len(active) < 20:
        raise ValueError(
            f"Only {len(active)} active Bing channel-days (spend>0 & rev>0). "
            f"Insufficient data for decile binning.")

    # ── Decile table ──────────────────────────────────────────────────────────
    decile_df = compute_deciles(active, n_bins=10)
    print(f"\n  ── Bing spend deciles (channel-day aggregates) ──")
    _print_decile_table(decile_df)

    # ── Fit Hill S=1 to decile means ─────────────────────────────────────────
    fit_raw = fit_hill_to_deciles(decile_df)
    K_raw   = fit_raw["K_raw"]
    accepted = (fit_raw["r2"] >= R2_MIN_RAW) and (not fit_raw["K_at_bound"])

    # ── Anchor Vmax to simulation level ──────────────────────────────────────
    Vmax_anchored = anchor_vmax(K_raw, spend_1x, rev_1x)
    bing_linear_roas = float(bing_sim.get("slope_roas", rev_1x / max(spend_1x, 1)))

    _print_fit_summary(fit_raw, Vmax_anchored, K_raw, spend_1x, rev_1x,
                       bing_linear_roas, accepted)

    # ── Save Hill curve metadata ──────────────────────────────────────────────
    hill_curve_doc = {
        "channel": "bing",
        "form": "hill_s1",
        "method": "raw_data_decile_fit_anchored",
        "identification_caveat": (
            "Fitted to observational (date, spend, revenue) pairs. "
            "Spend correlates with latent demand over time (seasonality), so K may be "
            "underestimated (saturation overstated). Use sweep-based Hill for production."),
        "Vmax_raw":      fit_raw["Vmax_raw"],
        "Vmax_anchored": Vmax_anchored,
        "K":             K_raw,
        "r2_deciles":    fit_raw["r2"],
        "R2_MIN_RAW":    R2_MIN_RAW,
        "fit_accepted":  accepted,
        "K_at_bound":    fit_raw["K_at_bound"],
        "K_stderr":      fit_raw["K_stderr"],
        "spend_1x":      spend_1x,
        "rev_1x":        rev_1x,
        "elasticity_1x": _hill_elasticity(spend_1x, K_raw),
        "marginal_roi_1x": _hill_marg(spend_1x, Vmax_anchored, K_raw),
        "n_active_days": int(len(active)),
        "n_deciles":     int(len(decile_df)),
        "decile_spend_range": [float(decile_df["spend_mean"].min()),
                               float(decile_df["spend_mean"].max())],
        "deciles": decile_df[["decile", "n", "spend_mean", "rev_mean", "roas"]]
                            .round(2).to_dict(orient="records"),
    }
    with open(CURVE_OUT, "w") as f:
        json.dump(hill_curve_doc, f, indent=2)
    print(f"\n  Saved → {os.path.relpath(CURVE_OUT, ROOT)}")

    # ── Build full channel list for allocator ─────────────────────────────────
    # We need Google and Meta from fitted_curves.json, and replace Bing with Hill.
    all_chans_base = []
    for ch_name, c in fitted["curves"].items():
        if c.get("status") != "ok":
            print(f"  WARNING: skipping {ch_name} ({c.get('status')})")
            continue
        entry = {"name": ch_name, **c}
        all_chans_base.append(entry)

    # Build two channel lists: one with linear Bing (baseline) and one with Hill Bing
    def _make_chans(use_hill_bing):
        chans = []
        for c in all_chans_base:
            if c["name"] == "bing" and use_hill_bing:
                chans.append({
                    "name":     "bing",
                    "form":     "hill_s1",
                    "method":   "raw_data_hill_anchored",
                    "Vmax":     Vmax_anchored,
                    "K":        K_raw,
                    "spend_1x": spend_1x,
                    "rev_1x":   rev_1x,
                })
            else:
                chans.append(c)
        return chans

    chans_linear = _make_chans(use_hill_bing=False)
    chans_hill   = _make_chans(use_hill_bing=True)

    # Shared budget = sum of 1x spends (same for both runs)
    budget = float(sum(c["spend_1x"] for c in chans_linear))

    # ── Run SLSQP — linear Bing (baseline, matches allocate.py output) ────────
    print(f"\n{'='*76}")
    print(f"  ALLOCATOR RUN 1/2 — Linear Bing (baseline)")
    print(f"{'='*76}")
    res_lin, x0_lin, lb_lin, ub_lin = _optimize_max_response(chans_linear, budget)
    rep_linear = _build_alloc_report(
        chans_linear, res_lin, x0_lin, lb_lin, ub_lin,
        "max_response", horizon, "linear_bing", budget)
    _print_alloc_report(rep_linear)

    # ── Run SLSQP — Hill Bing ─────────────────────────────────────────────────
    print(f"\n{'='*76}")
    print(f"  ALLOCATOR RUN 2/2 — Hill Bing (raw-data fit, anchored)")
    print(f"{'='*76}")
    res_hill, x0_hill, lb_hill, ub_hill = _optimize_max_response(chans_hill, budget)
    rep_hill = _build_alloc_report(
        chans_hill, res_hill, x0_hill, lb_hill, ub_hill,
        "max_response", horizon, "hill_bing_raw_anchored", budget)
    _print_alloc_report(rep_hill)

    # ── Side-by-side comparison ───────────────────────────────────────────────
    _compare_allocations(rep_hill, rep_linear)

    # ── Save Hill allocation ──────────────────────────────────────────────────
    alloc_out_doc = {
        "hill_bing": rep_hill,
        "linear_bing_baseline": rep_linear,
    }
    with open(ALLOC_OUT, "w") as f:
        json.dump(alloc_out_doc, f, indent=2)
    print(f"\n  Saved → {os.path.relpath(ALLOC_OUT, ROOT)}")
    print(f"  Saved → {os.path.relpath(CURVE_OUT, ROOT)}")
    print()


if __name__ == "__main__":
    main()
