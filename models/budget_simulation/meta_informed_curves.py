"""
Meta Informed Curves — Phase 9 follow-up.
==========================================
PROBLEM
-------
At 90d the pooled-from-Google Meta curve is poorly identified: Meta's free-fit Hill
fails (R²=0.75, K at upper bound → K_pooled=89,449 vs a data-implied ~18,882).  The
pooling borrows Google's knee_ratio (4.894) which overstates Meta's saturation point
and artificially compresses Meta's elasticity to match Google's (e(1×)=0.830 instead
of the 60d-identified ~0.508).

FIX
---
The 60d Meta fit PASSES (R²=0.950, K_60d=10,487, spend_1x_60d=10,153), giving a
data-identified knee_ratio_60d = K_60d / spend_1x_60d ≈ 1.033.  We use that ratio
as a prior for the 90d curve:

    K_informed_90d  = knee_ratio_60d × spend_1x_90d
    Vmax_informed_90d: solve hill(spend_1x_90d, Vmax, K_informed_90d) = rev_1x_90d

This anchors the 90d Meta curve to the 90d observed revenue level while borrowing
the saturation *shape* from the 60d data-identified fit — strictly better than
borrowing from Google, which is a different channel entirely.

OUTPUTS (read-only w.r.t. all existing files)
----------------------------------------------
  outputs/meta_informed_curves.json      — curve comparison table
  outputs/meta_informed_allocation.json  — SLSQP max_response with informed Meta

RUN:  python -m models.budget_simulation.meta_informed_curves
"""
from __future__ import annotations
import json, os
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import minimize, Bounds

from models.budget_simulation.fit_response_curves import run as fit_run

ROOT    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "models", "budget_simulation", "outputs")

LB_MULT = 0.5
UB_MULT = 2.0


# ─────────────────────────────────────────────────────────────────────────────
# Hill helpers (copied to keep this module self-contained)
# ─────────────────────────────────────────────────────────────────────────────

def _hill(x, Vmax, K):
    return Vmax * x / (K + x)


def _hill_marg(x, Vmax, K):
    return Vmax * K / (K + x) ** 2


def _hill_elasticity(x, K):
    return K / (K + x)


# ─────────────────────────────────────────────────────────────────────────────
# Build informed Meta 90d curve
# ─────────────────────────────────────────────────────────────────────────────

def build_informed_meta_curve(curves_60d, curves_90d):
    """
    Use the 60d Meta fit's knee_ratio to construct an informed 90d Meta curve.

    Returns a dict describing the informed curve, or None if 60d Meta is also
    pooled (in which case no improvement is possible).
    """
    meta_60d = curves_60d["curves"].get("meta", {})
    meta_90d = curves_90d["curves"].get("meta", {})

    if meta_60d.get("status") != "ok":
        return None, "60d Meta status not ok — cannot build informed curve"

    if meta_60d.get("method") != "fitted":
        return None, (
            "60d Meta is also POOLED (not data-identified) — "
            "no improvement over the 90d pooled curve is possible"
        )

    # 60d fitted parameters
    K_60d       = float(meta_60d["K"])
    spend_1x_60d = float(meta_60d["spend_1x"])
    knee_ratio_60d = K_60d / spend_1x_60d   # dimensionless shape prior

    # 90d anchor values (what the informed curve must pass through)
    spend_1x_90d = float(meta_90d["spend_1x"])
    rev_1x_90d   = float(meta_90d["rev_1x"])

    # Construct informed K and back-solve Vmax
    K_informed   = knee_ratio_60d * spend_1x_90d
    # hill(spend_1x, Vmax, K_informed) = rev_1x  →  Vmax = rev_1x * (K + x) / x
    Vmax_informed = rev_1x_90d * (K_informed + spend_1x_90d) / spend_1x_90d

    elasticity_1x = _hill_elasticity(spend_1x_90d, K_informed)
    marginal_roi_1x = _hill_marg(spend_1x_90d, Vmax_informed, K_informed)

    informed = {
        "channel": "meta",
        "status": "ok",
        "form": "hill_s1",
        "method": "informed",
        "source": "knee_ratio borrowed from 60d data-identified fit",
        "K_60d": round(K_60d, 1),
        "spend_1x_60d": round(spend_1x_60d, 1),
        "knee_ratio_60d": round(knee_ratio_60d, 6),
        "Vmax": round(Vmax_informed, 2),
        "K": round(K_informed, 2),
        "r2": float("nan"),   # no sweep points to evaluate against (read-only)
        "elasticity_1x": round(elasticity_1x, 6),
        "marginal_roi_1x": round(marginal_roi_1x, 6),
        "spend_1x": spend_1x_90d,
        "rev_1x": rev_1x_90d,
        "observed_spend_range": meta_90d.get("observed_spend_range", []),
        # diagnostics
        "K_pooled_90d": round(float(meta_90d["K"]), 2),
        "K_informed_90d": round(K_informed, 2),
        "elasticity_pooled": round(float(meta_90d["elasticity_1x"]), 6),
        "elasticity_informed": round(elasticity_1x, 6),
    }
    return informed, None


# ─────────────────────────────────────────────────────────────────────────────
# SLSQP max_response (inline — avoids re-reading fitted_curves.json)
# ─────────────────────────────────────────────────────────────────────────────

def _revenue(ch, x):
    if ch["form"] == "linear":
        return ch["slope_roas"] * float(x)
    return _hill(float(x), ch["Vmax"], ch["K"])


def _marginal(ch, x):
    if ch["form"] == "linear":
        return ch["slope_roas"]
    return _hill_marg(float(x), ch["Vmax"], ch["K"])


def _total_response(chans, x):
    return float(sum(_revenue(c, xi) for c, xi in zip(chans, x)))


def _run_slsqp(chans):
    x0 = np.array([c["spend_1x"] for c in chans], dtype=float)
    lb  = LB_MULT * x0
    ub  = UB_MULT * x0
    for i, c in enumerate(chans):
        if c["form"] == "linear":
            ub[i] = min(ub[i], c.get("spend_cap", ub[i]))
    B   = float(x0.sum())
    cons = [{"type": "eq", "fun": lambda x: np.sum(x) - B}]
    res  = minimize(lambda x: -_total_response(chans, x), x0, method="SLSQP",
                    bounds=Bounds(lb, ub), constraints=cons,
                    options={"ftol": 1e-9, "maxiter": 1000})
    return res, x0, lb, ub, B


def _build_alloc_report(chans, res, x0, lb, ub, horizon, label):
    x = res.x
    cur_rev = _total_response(chans, x0)
    opt_rev = _total_response(chans, x)
    rows = []
    for i, c in enumerate(chans):
        pinned = "lower" if np.isclose(x[i], lb[i], rtol=1e-3) else \
                 ("upper" if np.isclose(x[i], ub[i], rtol=1e-3) else "")
        rows.append({
            "channel":       c["name"],
            "method":        c.get("method", c["form"]),
            "current_spend": round(float(x0[i]), 0),
            "opt_spend":     round(float(x[i]), 0),
            "delta_spend":   round(float(x[i] - x0[i]), 0),
            "delta_pct":     round(100 * (x[i] - x0[i]) / max(x0[i], 1), 1),
            "current_rev":   round(float(_revenue(c, x0[i])), 0),
            "opt_rev":       round(float(_revenue(c, x[i])), 0),
            "opt_roas":      round(float(_revenue(c, x[i]) / max(x[i], 1e-9)), 3),
            "marginal_roi":  round(float(_marginal(c, x[i])), 4),
            "bound_pinned":  pinned,
        })
    interior = [r["marginal_roi"] for r in rows if not r["bound_pinned"]]
    return {
        "scenario": "max_response",
        "label": label,
        "horizon": horizon,
        "success": bool(res.success),
        "message": str(res.message),
        "current_total_spend":   round(float(x0.sum()), 0),
        "opt_total_spend":       round(float(x.sum()), 0),
        "current_total_rev":     round(cur_rev, 0),
        "opt_total_rev":         round(opt_rev, 0),
        "revenue_lift":          round(opt_rev - cur_rev, 0),
        "revenue_lift_pct":      round(100 * (opt_rev - cur_rev) / max(cur_rev, 1), 2),
        "current_roas":          round(cur_rev / max(x0.sum(), 1e-9), 3),
        "opt_roas":              round(opt_rev / max(x.sum(), 1e-9), 3),
        "marginal_spread_interior": round(float(max(interior) - min(interior)), 4)
                                     if len(interior) >= 2 else 0.0,
        "n_interior": len(interior),
        "channels": rows,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Print helpers
# ─────────────────────────────────────────────────────────────────────────────

def _print_curve_comparison(curves_90d, informed_meta):
    g   = curves_90d["curves"]["google"]
    m   = curves_90d["curves"]["meta"]   # pooled
    b   = curves_90d["curves"]["bing"]

    print(f"\n{'='*88}")
    print(f"  CURVE COMPARISON — 90d  (Meta pooled vs Meta informed)")
    print(f"{'='*88}")
    print(f"  {'Curve':<32} {'method':>9}  {'K (₹)':>10}  {'e(1×)':>7}  {'R²':>7}  notes")
    print(f"  {'-'*84}")

    # Google
    print(f"  {'Google 90d':<32} {'fitted':>9}  {g['K']:>10,.0f}  "
          f"{g['elasticity_1x']:>7.3f}  {g['r2']:>7.3f}  unchanged")

    # Meta pooled (current)
    print(f"  {'Meta 90d  POOLED (current)':<32} {'pooled':>9}  {m['K']:>10,.0f}  "
          f"{m['elasticity_1x']:>7.3f}  {m['r2']:>7.3f}  "
          f"knee_ratio=4.894 (Google's), R²(freefit)={m.get('r2_freefit', float('nan')):.3f}")

    # Meta informed (new)
    if informed_meta is not None:
        print(f"  {'Meta 90d  INFORMED (new)':<32} {'informed':>9}  "
              f"{informed_meta['K']:>10,.0f}  "
              f"{informed_meta['elasticity_1x']:>7.3f}  "
              f"{'  —':>7}  "
              f"knee_ratio={informed_meta['knee_ratio_60d']:.3f} (from 60d fit, R²_60d≈0.950)")

    # Bing
    print(f"  {'Bing 90d':<32} {'linear':>9}  {'—':>10}  {'1.000':>7}  {'—':>7}  "
          f"ROAS={b['slope_roas']:.3f}, capped@{b['spend_cap']:,.0f}  unchanged")

    print(f"  {'-'*84}")

    if informed_meta is not None:
        delta_K   = informed_meta["K"] - m["K"]
        delta_e   = informed_meta["elasticity_1x"] - m["elasticity_1x"]
        print(f"\n  KEY DELTAS (informed − pooled):  "
              f"ΔK = {delta_K:+,.0f} ₹   Δe(1×) = {delta_e:+.3f}")
        print(f"  Informed K is {100 * informed_meta['K'] / m['K']:.1f}% of pooled K  "
              f"(pooled borrows Google's knee, which overstates Meta's saturation point)")


def _print_alloc_comparison(std_rep, inf_rep):
    print(f"\n{'='*88}")
    print(f"  ALLOCATION COMPARISON — max_response / 90d")
    print(f"  Standard (Meta pooled-from-Google)  vs  Informed (Meta 60d knee_ratio prior)")
    print(f"{'='*88}")
    print(f"  {'Channel':<10} {'std Δ%':>8}  {'inf Δ%':>8}  {'direction':>10}  {'Δ(inf−std)%':>13}")
    print(f"  {'-'*56}")

    # collect channels
    std_map = {r["channel"]: r for r in std_rep["channels"]}
    inf_map = {r["channel"]: r for r in inf_rep["channels"]}
    all_ch  = list(std_map.keys())   # same order as std

    for ch in all_ch:
        s = std_map.get(ch)
        inf = inf_map.get(ch)
        if s is None or inf is None:
            continue
        direction = "SAME" if (s["delta_pct"] * inf["delta_pct"] >= 0) else "FLIPPED"
        diff = inf["delta_pct"] - s["delta_pct"]
        print(f"  {ch:<10} {s['delta_pct']:>+8.1f}  {inf['delta_pct']:>+8.1f}  "
              f"{direction:>10}  {diff:>+13.1f}")

    print(f"  {'-'*56}")
    print(f"  Revenue lift — standard: {std_rep['revenue_lift_pct']:+.2f}%   "
          f"informed: {inf_rep['revenue_lift_pct']:+.2f}%")
    print(f"  ROAS (opt)   — standard: {std_rep['opt_roas']:.3f}            "
          f"informed: {inf_rep['opt_roas']:.3f}")
    print()

    # Interpretation note
    meta_std = std_map.get("meta", {})
    meta_inf = inf_map.get("meta", {})
    if meta_std and meta_inf:
        if abs(meta_inf["delta_pct"] - meta_std["delta_pct"]) < 3.0:
            print("  INTERPRETATION: Informed and pooled curves agree directionally for Meta.")
            print("  The allocation recommendation is robust to the curve-construction choice.")
        else:
            print("  INTERPRETATION: Informed vs pooled curves produce meaningfully different")
            print(f"  Meta allocations  (Δ={meta_inf['delta_pct'] - meta_std['delta_pct']:+.1f}pp).")
            print("  The informed curve is preferred — it uses Meta's own 60d-identified shape.")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"\n{'─'*68}")
    print("  Step 1: Fitting 60d curves (Meta must be data-identified here)…")
    print(f"{'─'*68}")
    curves_60d = fit_run("60d")

    print(f"\n{'─'*68}")
    print("  Step 2: Fitting 90d curves (canonical default)…")
    print(f"{'─'*68}")
    curves_90d = fit_run("90d")
    # fitted_curves.json is now restored to 90d — canonical default maintained.

    # ── Build informed Meta curve ─────────────────────────────────────────────
    print(f"\n{'─'*68}")
    print("  Step 3: Building informed 90d Meta curve from 60d knee_ratio…")
    print(f"{'─'*68}")

    informed_meta, reason = build_informed_meta_curve(curves_60d, curves_90d)

    if informed_meta is None:
        print(f"\n  NOTE: {reason}")
        print("  No further analysis possible.  Exiting.")
        out = {
            "status": "no_improvement_possible",
            "reason": reason,
            "curves_60d_meta": curves_60d["curves"].get("meta"),
            "curves_90d_meta": curves_90d["curves"].get("meta"),
        }
        json.dump(out, open(os.path.join(OUT_DIR, "meta_informed_curves.json"), "w"), indent=2)
        print(f"  Saved → models/budget_simulation/outputs/meta_informed_curves.json")
        return

    print(f"  60d knee_ratio  : {informed_meta['knee_ratio_60d']:.6f}  "
          f"(K_60d={informed_meta['K_60d']:,.1f} / spend_1x_60d={informed_meta['spend_1x_60d']:,.1f})")
    print(f"  K_pooled_90d    : {informed_meta['K_pooled_90d']:>10,.1f}  "
          f"(borrowed Google's knee_ratio=4.894)")
    print(f"  K_informed_90d  : {informed_meta['K_informed_90d']:>10,.1f}  "
          f"(this module's estimate)")
    print(f"  Vmax_informed   : {informed_meta['Vmax']:>10,.1f}")
    print(f"  e(1×) pooled    : {informed_meta['elasticity_pooled']:.3f}")
    print(f"  e(1×) informed  : {informed_meta['elasticity_informed']:.3f}")

    # ── Curve comparison table ────────────────────────────────────────────────
    _print_curve_comparison(curves_90d, informed_meta)

    # ── SLSQP: standard (pooled) vs informed ─────────────────────────────────
    print(f"\n{'─'*68}")
    print("  Step 4: SLSQP max_response — standard (pooled) Meta…")
    print(f"{'─'*68}")

    # Standard channels directly from 90d curves
    std_chans = []
    for ch, c in curves_90d["curves"].items():
        if c.get("status") == "ok":
            std_chans.append({"name": ch, **c})

    std_res, std_x0, std_lb, std_ub, std_B = _run_slsqp(std_chans)
    std_rep = _build_alloc_report(std_chans, std_res, std_x0, std_lb, std_ub, "90d", "standard_pooled")

    print(f"\n{'─'*68}")
    print("  Step 5: SLSQP max_response — informed Meta…")
    print(f"{'─'*68}")

    # Informed channels: replace Meta with the informed curve
    inf_chans = []
    for ch, c in curves_90d["curves"].items():
        if c.get("status") != "ok":
            continue
        if ch == "meta":
            inf_chans.append({"name": "meta", **informed_meta})
        else:
            inf_chans.append({"name": ch, **c})

    inf_res, inf_x0, inf_lb, inf_ub, inf_B = _run_slsqp(inf_chans)
    inf_rep = _build_alloc_report(inf_chans, inf_res, inf_x0, inf_lb, inf_ub, "90d", "informed")

    # ── Print comparison ──────────────────────────────────────────────────────
    _print_alloc_comparison(std_rep, inf_rep)

    # ── Save outputs ──────────────────────────────────────────────────────────
    curves_out = {
        "status": "ok",
        "horizon": "90d",
        "meta_60d_fit": {
            "method":        curves_60d["curves"]["meta"]["method"],
            "K":             curves_60d["curves"]["meta"]["K"],
            "spend_1x":      curves_60d["curves"]["meta"]["spend_1x"],
            "r2":            curves_60d["curves"]["meta"]["r2"],
            "elasticity_1x": curves_60d["curves"]["meta"]["elasticity_1x"],
        },
        "curves": {
            "google": curves_90d["curves"]["google"],
            "meta_pooled": curves_90d["curves"]["meta"],
            "meta_informed": informed_meta,
            "bing": curves_90d["curves"]["bing"],
        },
    }
    curves_path = os.path.join(OUT_DIR, "meta_informed_curves.json")
    alloc_path  = os.path.join(OUT_DIR, "meta_informed_allocation.json")

    json.dump(curves_out, open(curves_path, "w"), indent=2)
    json.dump({"standard": std_rep, "informed": inf_rep},
              open(alloc_path, "w"), indent=2)

    print(f"  Saved → models/budget_simulation/outputs/meta_informed_curves.json")
    print(f"  Saved → models/budget_simulation/outputs/meta_informed_allocation.json")
    print()


if __name__ == "__main__":
    main()
