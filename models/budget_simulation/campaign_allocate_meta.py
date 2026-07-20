"""
Intra-Meta campaign-type budget allocator.
=============================================================================
CONTEXT
-------
The channel-level SLSQP allocator (allocate.py) decides how to split total
budget across Google / Meta / Bing and reports "Meta +X% to ₹Y".
This module answers the next question: *within* that Meta envelope, how
should spend be distributed across Meta campaign types (Generic, Brand,
Retargeting, etc.)?

METHOD
------
For each campaign type that has ≥ 20 active days (spend > 0) in the full
dataset, we:
  1. Aggregate raw canonical rows to (campaign_type × date) daily totals.
  2. Bin the active days into spend deciles; compute per-decile mean spend
     and mean revenue.
  3. Fit a Hill S=1 curve (Michaelis-Menten) to the decile means.  Accept
     if R² ≥ 0.40; otherwise fall back to a linear constant-ROAS model.
     (Threshold is lower than Google because Meta campaign data is noisier.)
  4. Anchor each curve to the campaign type's actual median daily spend in
     the test period (× 90 d horizon) so the absolute level is consistent
     with observed data before optimizing.
  5. Run SLSQP max-revenue allocation across campaign types subject to the
     Meta optimal spend envelope from allocation_max_response.json.

IDENTIFICATION CAVEAT  ← READ BEFORE INTERPRETING RESULTS
----------------------------------------------------------
Hill curves fitted to raw (date, spend, revenue) observational pairs face an
endogeneity problem: seasonal demand shifts spend and conversions together,
making the curve look more concave than the true causal response.

For *within-channel* allocation across campaign types, the seasonal bias
largely cancels in the ratio of marginal revenues because all types face the
same demand environment on any given day.  Relative elasticities across
campaign types within Meta are therefore more defensible than absolute
levels.  This is the key claim underpinning the allocation recommendation.

Treat the absolute revenue lift estimates with appropriate skepticism;
treat the relative rebalancing direction (which types are over- vs
under-funded) as the actionable insight.

RUN:  python -m models.budget_simulation.campaign_allocate_meta
OUT:  outputs/campaign_allocation_meta.json
"""
from __future__ import annotations
import json
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize, Bounds

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CANON_DIR = os.path.join(ROOT, "data", "canonical")
OUT_DIR = os.path.join(ROOT, "models", "budget_simulation", "outputs")

META_CSV = os.path.join(CANON_DIR, "meta_canonical.csv")
ALLOC_JSON = os.path.join(OUT_DIR, "allocation_max_response.json")
OUT_FILE = os.path.join(OUT_DIR, "campaign_allocation_meta.json")

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

VAL_END = pd.Timestamp("2026-03-07")
HORIZON = 90  # days

# Hill fit acceptance threshold — lower than Google; Meta campaign data is noisier
R2_MIN = 0.40

# Minimum active days for a campaign type to be optimized
MIN_ACTIVE_DAYS = 20

# Minimum total test-period spend for a campaign type to be optimized
MIN_TOTAL_SPEND = 500.0

# SLSQP bounds: [LB_MULT × current, UB_MULT × current]
# Wider than Google — Meta campaigns can shift more aggressively
LB_MULT = 0.2
UB_MULT = 4.0

# Default Meta optimal spend if allocation_max_response.json is missing
DEFAULT_OPT_SPEND_META = 12_825.0

# Number of decile bins for curve fitting
N_DECILES = 10


# ─────────────────────────────────────────────────────────────────────────────
# Hill S=1 helpers
# ─────────────────────────────────────────────────────────────────────────────

def _hill(x, Vmax, K):
    """Hill S=1 / Michaelis-Menten: r(x) = Vmax * x / (K + x)."""
    return Vmax * x / (K + x)


def _hill_marg(x, Vmax, K):
    """Marginal revenue: r'(x) = Vmax * K / (K + x)^2."""
    return Vmax * K / (K + x) ** 2


def _hill_elasticity(x, K):
    """Local elasticity e(x) = K / (K + x) in (0, 1)."""
    return K / (K + x)


def _r2(y, yhat):
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot <= 0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


# ─────────────────────────────────────────────────────────────────────────────
# Response-curve evaluation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _revenue(camp, x):
    """Evaluate campaign response curve at spend x."""
    if camp["form"] == "hill_s1":
        return float(_hill(x, camp["Vmax"], camp["K"]))
    if camp["form"] == "linear":
        return float(camp["slope_roas"] * x)
    raise ValueError(f"Unknown form: {camp['form']}")


def _marginal(camp, x):
    """Evaluate campaign marginal revenue at spend x."""
    if camp["form"] == "hill_s1":
        return float(_hill_marg(x, camp["Vmax"], camp["K"]))
    if camp["form"] == "linear":
        return float(camp["slope_roas"])
    raise ValueError(f"Unknown form: {camp['form']}")


def _total_response(camps, x):
    return float(sum(_revenue(c, xi) for c, xi in zip(camps, x)))


# ─────────────────────────────────────────────────────────────────────────────
# Step 1-2: Load and aggregate Meta canonical data
# ─────────────────────────────────────────────────────────────────────────────

def load_meta_data():
    """Load meta_canonical.csv, split into full and test-period frames."""
    df = pd.read_csv(META_CSV, parse_dates=["date"])

    # Aggregate to campaign_type × date
    daily = (
        df.groupby(["date", "campaign_type"], as_index=False)
        .agg(spend=("spend", "sum"), revenue=("revenue", "sum"))
    )

    # Full dataset (for decile fitting — more data = better curve identification)
    full = daily.copy()

    # Test period: dates > VAL_END (for spend anchoring)
    test = daily[daily["date"] > VAL_END].copy()

    print(f"\n  Meta canonical: {len(df):,} campaign-day rows")
    print(f"  Aggregated to campaign_type×date: {len(daily):,} rows")
    print(f"  Full dataset dates: {daily['date'].min().date()} → {daily['date'].max().date()}")
    print(f"  Test period (> {VAL_END.date()}): {len(test):,} rows, "
          f"{test['date'].nunique()} dates")
    return full, test


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Compute decile means
# ─────────────────────────────────────────────────────────────────────────────

def compute_decile_means(active, n_bins=N_DECILES):
    """Bin active days (spend > 0) into spend deciles; return per-decile means."""
    active = active.sort_values("spend").reset_index(drop=True)
    active["decile"] = pd.qcut(active["spend"], q=n_bins, labels=False,
                               duplicates="drop")
    decile_df = (
        active.groupby("decile", as_index=True)
        .agg(
            spend_mean=("spend", "mean"),
            rev_mean=("revenue", "mean"),
            n=("spend", "count"),
        )
        .reset_index()
    )
    decile_df["roas"] = (
        decile_df["rev_mean"] / decile_df["spend_mean"].clip(lower=1e-9)
    )
    return decile_df


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Fit Hill S=1 (or linear fallback)
# ─────────────────────────────────────────────────────────────────────────────

def fit_curve_to_deciles(decile_df, ctype_label):
    """
    Fit Hill S=1 to decile means.
    Returns a dict with form, parameters, R², and diagnostics.
    Falls back to linear if R² < R2_MIN or K hits a boundary.
    """
    spend = decile_df["spend_mean"].values.astype(float)
    rev = decile_df["rev_mean"].values.astype(float)

    s_min = float(spend.min())
    s_max = float(spend.max())
    k_lo = s_min
    k_hi = 3.0 * s_max
    p0 = [float(rev.max()) * 1.5, float(np.median(spend))]

    try:
        popt, pcov = curve_fit(
            _hill,
            spend,
            rev,
            p0=p0,
            bounds=([0.0, k_lo], [np.inf, k_hi]),
            maxfev=20_000,
        )
        Vmax_raw = float(popt[0])
        K_raw = float(popt[1])
        perr = np.sqrt(np.diag(pcov))
        r2 = _r2(rev, _hill(spend, Vmax_raw, K_raw))
        k_at_bound = (K_raw >= 0.99 * k_hi) or (K_raw <= 1.01 * k_lo)
        fit_ok = np.isfinite(r2) and (r2 >= R2_MIN) and (not k_at_bound)
    except Exception as exc:
        print(f"    [{ctype_label}] curve_fit failed: {exc} — using linear")
        fit_ok = False
        Vmax_raw = K_raw = float("nan")
        r2 = float("nan")
        k_at_bound = False
        perr = np.array([float("nan"), float("nan")])

    if fit_ok:
        k_stderr = float(perr[1]) if np.all(np.isfinite(perr)) else None
        return {
            "method": "hill_s1",
            "Vmax_raw": Vmax_raw,
            "K_raw": K_raw,
            "r2": r2,
            "K_stderr": k_stderr,
            "K_at_bound": k_at_bound,
            "k_lo": k_lo,
            "k_hi": k_hi,
        }
    else:
        # Linear fallback: constant ROAS = median(revenue / spend) over active days
        roas_vals = decile_df["rev_mean"].values / np.clip(
            decile_df["spend_mean"].values, 1e-9, None
        )
        slope_roas = float(np.median(roas_vals))
        return {
            "method": "linear",
            "slope_roas": slope_roas,
            "r2": r2,
            "K_at_bound": k_at_bound,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Step 5: Anchor Hill curve to test-period spend level
# ─────────────────────────────────────────────────────────────────────────────

def anchor_hill(K_raw, spend_1x, rev_1x):
    """
    Re-solve Vmax so that hill(spend_1x, Vmax, K_raw) = rev_1x.

    hill(x, Vmax, K) = Vmax * x / (K + x)
    → Vmax = rev_1x * (K + x) / x
    """
    return float(rev_1x * (K_raw + spend_1x) / spend_1x)


def build_campaign_curves(full_df, test_df):
    """
    For each campaign type, build the anchored response curve.
    Returns list of curve dicts and a list of skipped types with reasons.
    """
    curves = []
    skipped = []

    all_ctypes = sorted(full_df["campaign_type"].unique())
    print(f"\n  Campaign types found: {all_ctypes}")

    for ctype in all_ctypes:
        # ── Full-dataset active days for curve fitting ────────────────────────
        full_active = full_df[
            (full_df["campaign_type"] == ctype) & (full_df["spend"] > 0)
        ].copy()
        n_active_full = len(full_active)

        # ── Test-period rows for anchoring ────────────────────────────────────
        test_rows = test_df[test_df["campaign_type"] == ctype].copy()
        total_test_spend = float(test_rows["spend"].sum())

        if n_active_full < MIN_ACTIVE_DAYS:
            reason = f"only {n_active_full} active days (need >= {MIN_ACTIVE_DAYS})"
            print(f"    SKIP [{ctype}]: {reason}")
            skipped.append({"campaign_type": ctype, "reason": reason})
            continue

        if total_test_spend < MIN_TOTAL_SPEND:
            reason = (f"total test spend Rs{total_test_spend:,.0f} "
                      f"< Rs{MIN_TOTAL_SPEND:,.0f}")
            print(f"    FIX  [{ctype}]: {reason} — keeping at current")
            skipped.append({"campaign_type": ctype, "reason": reason,
                            "fixed_spend": total_test_spend})
            continue

        # ── Decile means ──────────────────────────────────────────────────────
        try:
            decile_df = compute_decile_means(full_active, n_bins=N_DECILES)
        except Exception as exc:
            reason = f"decile computation failed: {exc}"
            print(f"    SKIP [{ctype}]: {reason}")
            skipped.append({"campaign_type": ctype, "reason": reason})
            continue

        # ── Fit curve ─────────────────────────────────────────────────────────
        fit = fit_curve_to_deciles(decile_df, ctype)

        # ── Anchor spend/revenue to test-period median daily spend × horizon ──
        test_active = test_rows[test_rows["spend"] > 0]
        if len(test_active) == 0:
            # No test-period active days — use full-dataset median
            src = full_active
        else:
            src = test_active

        median_daily_spend = float(src["spend"].median())
        spend_1x = median_daily_spend * HORIZON

        if fit["method"] == "hill_s1":
            # Corresponding revenue from the raw Hill at the 1x spend point
            rev_raw_at_1x = float(_hill(spend_1x, fit["Vmax_raw"], fit["K_raw"]))
            Vmax_anchored = anchor_hill(fit["K_raw"], spend_1x, rev_raw_at_1x)
            # Use actual observed revenue if available for better anchoring
            if len(test_active) > 0:
                median_daily_rev = float(test_active["revenue"].median())
                rev_1x = median_daily_rev * HORIZON
                Vmax_anchored = anchor_hill(fit["K_raw"], spend_1x, rev_1x)
            else:
                rev_1x = rev_raw_at_1x

            e1x = _hill_elasticity(spend_1x, fit["K_raw"])
            mr1x = _hill_marg(spend_1x, Vmax_anchored, fit["K_raw"])

            curve = {
                "campaign_type": ctype,
                "form": "hill_s1",
                "method": "hill_s1",
                "Vmax": Vmax_anchored,
                "Vmax_raw": fit["Vmax_raw"],
                "K": fit["K_raw"],
                "K_stderr": fit.get("K_stderr"),
                "K_at_bound": fit["K_at_bound"],
                "r2": fit["r2"],
                "spend_1x": spend_1x,
                "rev_1x": rev_1x,
                "elasticity_1x": e1x,
                "marginal_roi_1x": mr1x,
                "n_active_days_full": n_active_full,
                "total_test_spend": total_test_spend,
                "deciles": decile_df[
                    ["decile", "n", "spend_mean", "rev_mean", "roas"]
                ].round(2).to_dict(orient="records"),
            }
        else:
            # Linear fallback
            slope_roas = fit["slope_roas"]
            rev_1x = slope_roas * spend_1x

            curve = {
                "campaign_type": ctype,
                "form": "linear",
                "method": "linear",
                "slope_roas": slope_roas,
                "r2": fit["r2"],
                "K_at_bound": fit.get("K_at_bound", False),
                "spend_1x": spend_1x,
                "rev_1x": rev_1x,
                "elasticity_1x": 1.0,
                "marginal_roi_1x": slope_roas,
                "n_active_days_full": n_active_full,
                "total_test_spend": total_test_spend,
                "deciles": decile_df[
                    ["decile", "n", "spend_mean", "rev_mean", "roas"]
                ].round(2).to_dict(orient="records"),
            }

        curves.append(curve)

    return curves, skipped


# ─────────────────────────────────────────────────────────────────────────────
# Step 6: Print per-campaign-type curve table
# ─────────────────────────────────────────────────────────────────────────────

def print_curve_table(curves):
    print(f"\n{'='*90}")
    print(f"  CAMPAIGN-TYPE RESPONSE CURVES (Meta)")
    print(f"{'='*90}")
    header = (
        f"  {'Campaign Type':<18} {'Method':>10} {'K':>12} {'e(1x)':>8} "
        f"{'R2':>7} {'ROAS(1x)':>10} {'spend_1x':>12} {'rev_1x':>12}"
    )
    print(header)
    print(f"  {'-'*86}")
    for c in curves:
        K_str = f"{c['K']:>12,.0f}" if c["form"] == "hill_s1" else f"{'--':>12}"
        r2_str = (
            f"{c['r2']:>7.3f}"
            if (c["r2"] is not None and not
                (isinstance(c["r2"], float) and c["r2"] != c["r2"]))
            else f"{'--':>7}"
        )
        roas_1x = c["rev_1x"] / max(c["spend_1x"], 1e-9)
        print(
            f"  {c['campaign_type']:<18} {c['method']:>10} {K_str} "
            f"{c['elasticity_1x']:>8.4f} {r2_str} {roas_1x:>10.3f} "
            f"{c['spend_1x']:>12,.0f} {c['rev_1x']:>12,.0f}"
        )
    print(f"  {'-'*86}")


# ─────────────────────────────────────────────────────────────────────────────
# Step 7: SLSQP max-response across campaign types
# ─────────────────────────────────────────────────────────────────────────────

def optimize_campaigns(curves, opt_spend_meta):
    """
    Allocate opt_spend_meta across campaign types.
    Bounds: [LB_MULT × spend_1x, UB_MULT × spend_1x].
    """
    x0 = np.array([c["spend_1x"] for c in curves], dtype=float)
    lb = LB_MULT * x0
    ub = UB_MULT * x0

    budget = opt_spend_meta

    constraints = [{"type": "eq", "fun": lambda x: np.sum(x) - budget}]

    res = minimize(
        lambda x: -_total_response(curves, x),
        x0,
        method="SLSQP",
        bounds=Bounds(lb, ub),
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 2000},
    )

    return res, x0, lb, ub


# ─────────────────────────────────────────────────────────────────────────────
# Step 8: Print allocation table
# ─────────────────────────────────────────────────────────────────────────────

def print_allocation_table(curves, res, x0, lb, ub, opt_spend_meta):
    x = res.x
    print(f"\n{'='*100}")
    print(f"  INTRA-META CAMPAIGN ALLOCATION  (opt_spend_meta = Rs{opt_spend_meta:,.0f})")
    print(f"{'='*100}")
    if not res.success:
        print(f"  WARNING: optimizer did not converge -- {res.message}")

    header = (
        f"  {'Campaign Type':<18} {'cur spend':>11} {'opt spend':>11} "
        f"{'D%':>7} {'cur rev':>11} {'opt rev':>11} "
        f"{'opt ROAS':>9} {'mROI':>8} {'pin':>5}"
    )
    print(header)
    print(f"  {'-'*94}")

    total_cur_spend = float(x0.sum())
    total_opt_spend = float(x.sum())
    total_cur_rev = _total_response(curves, x0)
    total_opt_rev = _total_response(curves, x)

    for i, c in enumerate(curves):
        cur_s = float(x0[i])
        opt_s = float(x[i])
        delta_pct = 100.0 * (opt_s - cur_s) / max(cur_s, 1.0)
        cur_r = _revenue(c, cur_s)
        opt_r = _revenue(c, opt_s)
        opt_roas = opt_r / max(opt_s, 1e-9)
        mr = _marginal(c, opt_s)
        pinned = ("lo" if np.isclose(opt_s, lb[i], rtol=1e-3) else
                  ("hi" if np.isclose(opt_s, ub[i], rtol=1e-3) else ""))
        print(
            f"  {c['campaign_type']:<18} {cur_s:>11,.0f} {opt_s:>11,.0f} "
            f"{delta_pct:>+7.1f} {cur_r:>11,.0f} {opt_r:>11,.0f} "
            f"{opt_roas:>9.3f} {mr:>8.4f} {pinned:>5}"
        )

    print(f"  {'-'*94}")
    print(f"  {'TOTAL':<18} {total_cur_spend:>11,.0f} {total_opt_spend:>11,.0f} "
          f"{'':>7} {total_cur_rev:>11,.0f} {total_opt_rev:>11,.0f}")
    lift = total_opt_rev - total_cur_rev
    lift_pct = 100.0 * lift / max(total_cur_rev, 1.0)
    print(f"\n  Revenue lift: {lift:+,.0f}  ({lift_pct:+.2f}%)")
    print(f"  Blended ROAS: {total_cur_rev/max(total_cur_spend,1):.3f} -> "
          f"{total_opt_rev/max(total_opt_spend,1):.3f}")

    interior_mrs = []
    for i, c in enumerate(curves):
        opt_s = float(x[i])
        if not np.isclose(opt_s, lb[i], rtol=1e-3) and not np.isclose(opt_s, ub[i], rtol=1e-3):
            interior_mrs.append(_marginal(c, opt_s))
    if len(interior_mrs) >= 2:
        spread = max(interior_mrs) - min(interior_mrs)
        print(f"  Marginal-ROI spread ({len(interior_mrs)} interior): "
              f"{spread:.4f}  (-> 0 = equimarginal optimum)")


# ─────────────────────────────────────────────────────────────────────────────
# Build output document
# ─────────────────────────────────────────────────────────────────────────────

def build_output(curves, res, x0, lb, ub, opt_spend_meta, skipped):
    x = res.x
    total_cur_rev = _total_response(curves, x0)
    total_opt_rev = _total_response(curves, x)

    campaign_rows = []
    for i, c in enumerate(curves):
        cur_s = float(x0[i])
        opt_s = float(x[i])
        delta_pct = 100.0 * (opt_s - cur_s) / max(cur_s, 1.0)
        cur_r = _revenue(c, cur_s)
        opt_r = _revenue(c, opt_s)
        pinned = ("lower" if np.isclose(opt_s, lb[i], rtol=1e-3) else
                  ("upper" if np.isclose(opt_s, ub[i], rtol=1e-3) else ""))
        campaign_rows.append({
            "campaign_type": c["campaign_type"],
            "curve_form": c["form"],
            "method": c["method"],
            "K": round(c["K"], 2) if c["form"] == "hill_s1" else None,
            "elasticity_1x": round(c["elasticity_1x"], 4),
            "r2": round(c["r2"], 4) if (
                c["r2"] is not None and
                not (isinstance(c["r2"], float) and c["r2"] != c["r2"])
            ) else None,
            "roas_1x": round(c["rev_1x"] / max(c["spend_1x"], 1e-9), 4),
            "current_spend": round(cur_s, 0),
            "opt_spend": round(opt_s, 0),
            "delta_spend": round(opt_s - cur_s, 0),
            "delta_pct": round(delta_pct, 1),
            "current_rev": round(cur_r, 0),
            "opt_rev": round(opt_r, 0),
            "opt_roas": round(opt_r / max(opt_s, 1e-9), 3),
            "marginal_roi": round(_marginal(c, opt_s), 4),
            "bound_pinned": pinned,
            "n_active_days_full": c["n_active_days_full"],
            "total_test_spend": round(c["total_test_spend"], 0),
        })

    lift = total_opt_rev - total_cur_rev

    interior_mrs = [
        _marginal(c, float(x[i]))
        for i, c in enumerate(curves)
        if not np.isclose(float(x[i]), lb[i], rtol=1e-3)
        and not np.isclose(float(x[i]), ub[i], rtol=1e-3)
    ]

    return {
        "channel": "meta",
        "horizon_days": HORIZON,
        "opt_spend_meta": round(opt_spend_meta, 0),
        "success": bool(res.success),
        "message": str(res.message),
        "current_total_spend": round(float(x0.sum()), 0),
        "opt_total_spend": round(float(x.sum()), 0),
        "current_total_rev": round(total_cur_rev, 0),
        "opt_total_rev": round(total_opt_rev, 0),
        "revenue_lift": round(lift, 0),
        "revenue_lift_pct": round(100.0 * lift / max(total_cur_rev, 1.0), 2),
        "current_roas": round(total_cur_rev / max(float(x0.sum()), 1e-9), 3),
        "opt_roas": round(total_opt_rev / max(float(x.sum()), 1e-9), 3),
        "marginal_spread_interior": (
            round(float(max(interior_mrs) - min(interior_mrs)), 4)
            if len(interior_mrs) >= 2
            else 0.0
        ),
        "n_interior": len(interior_mrs),
        "lb_mult": LB_MULT,
        "ub_mult": UB_MULT,
        "r2_min_threshold": R2_MIN,
        "campaign_allocations": campaign_rows,
        "skipped_campaign_types": skipped,
        "identification_note": (
            "Hill curves fitted to raw observational data. "
            "Seasonal demand correlates with spend across all campaign types simultaneously, "
            "so the seasonal bias cancels in the ratio of marginal revenues. "
            "Relative elasticities across campaign types are the defensible output; "
            "absolute revenue lift estimates carry endogeneity uncertainty."
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"\n{'='*76}")
    print(f"  INTRA-META CAMPAIGN-TYPE BUDGET ALLOCATOR")
    print(f"{'='*76}")

    # ── Check for campaign_type column before doing anything else ─────────────
    df_peek = pd.read_csv(META_CSV, nrows=1)
    if "campaign_type" not in df_peek.columns:
        msg = (
            "Meta canonical CSV has no campaign_type column.\n"
            f"Available columns: {list(df_peek.columns)}\n"
            "Campaign-level Meta allocation requires campaign_type disaggregation.\n"
            "To enable: re-export meta_canonical.csv with campaign_type field."
        )
        print(msg)
        diagnostic = {
            "status": "no_campaign_type_column",
            "message": msg,
            "available_columns": list(df_peek.columns),
        }
        with open(OUT_FILE, "w") as f:
            json.dump(diagnostic, f, indent=2)
        print(f"\n  Saved diagnostic -> {os.path.relpath(OUT_FILE, ROOT)}")
        return

    # ── Load Meta optimal spend ───────────────────────────────────────────────
    if os.path.exists(ALLOC_JSON):
        with open(ALLOC_JSON) as f:
            alloc_data = json.load(f)
        # channels[1] is Meta (second channel in the allocator output)
        opt_spend_meta = float(alloc_data["channels"][1]["opt_spend"])
        print(f"\n  Loaded allocation_max_response.json")
        print(f"  Meta optimal spend (channels[1].opt_spend): "
              f"Rs{opt_spend_meta:,.0f}")
    else:
        opt_spend_meta = DEFAULT_OPT_SPEND_META
        print(f"\n  allocation_max_response.json not found -- "
              f"using default opt_spend_meta = Rs{opt_spend_meta:,.0f}")

    # ── Load and aggregate Meta canonical data ────────────────────────────────
    full_df, test_df = load_meta_data()

    # ── Build response curves per campaign type ───────────────────────────────
    print(f"\n  Building response curves "
          f"(R2_MIN={R2_MIN}, MIN_ACTIVE_DAYS={MIN_ACTIVE_DAYS}, "
          f"MIN_TOTAL_SPEND=Rs{MIN_TOTAL_SPEND:,.0f}) ...")
    curves, skipped = build_campaign_curves(full_df, test_df)

    if len(curves) == 0:
        raise RuntimeError(
            "No campaign types passed the minimum-data filters. "
            "Cannot run SLSQP with zero campaigns."
        )

    # ── Print curve table ─────────────────────────────────────────────────────
    print_curve_table(curves)

    # ── Check budget feasibility ──────────────────────────────────────────────
    current_total = sum(c["spend_1x"] for c in curves)
    lb_total = LB_MULT * current_total
    ub_total = UB_MULT * current_total
    if opt_spend_meta < lb_total or opt_spend_meta > ub_total:
        print(f"\n  WARNING: opt_spend_meta=Rs{opt_spend_meta:,.0f} is outside "
              f"[Rs{lb_total:,.0f}, Rs{ub_total:,.0f}] -- "
              f"optimizer may hit bounds on all campaigns.")

    # ── Run SLSQP ─────────────────────────────────────────────────────────────
    print(f"\n  Running SLSQP max-response across {len(curves)} campaign type(s) ...")
    res, x0, lb, ub = optimize_campaigns(curves, opt_spend_meta)

    if not res.success:
        print(f"  WARNING: optimizer did not fully converge -- {res.message}")
    else:
        print(f"  Optimizer converged successfully.")

    # ── Print allocation table ────────────────────────────────────────────────
    print_allocation_table(curves, res, x0, lb, ub, opt_spend_meta)

    if skipped:
        print(f"\n  Campaign types SKIPPED (kept at current / not optimized):")
        for s in skipped:
            print(f"    {s['campaign_type']}: {s['reason']}")

    # ── Build and save output ─────────────────────────────────────────────────
    out_doc = build_output(curves, res, x0, lb, ub, opt_spend_meta, skipped)

    with open(OUT_FILE, "w") as f:
        json.dump(out_doc, f, indent=2)

    print(f"\n  Saved -> {os.path.relpath(OUT_FILE, ROOT)}")
    print()


if __name__ == "__main__":
    main()
