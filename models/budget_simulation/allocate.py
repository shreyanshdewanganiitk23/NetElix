"""
Budget Allocator — SLSQP optimization over the fitted concave response curves.
==============================================================================
The deliverable's payoff: given the per-channel concave response curves r_i(x)
(fit_response_curves.py → fitted_curves.json), find the spend split that either
maximizes revenue at a fixed budget, or hits a target ROAS — the equimarginal
optimum from the Lagrangian (budgetresearch.md §6).

WHY THIS IS A CONVEX PROGRAM (single SLSQP solve finds the global optimum):
  maximize Σ r_i(x_i)  over a linear feasible set, with every r_i CONCAVE
  (Hill S=1, and linear for Bing). A sum of concave functions is concave; maximizing
  a concave objective over a convex set ⇒ any local optimum is global. The fitted
  parametric curves are concave-BY-CONSTRUCTION, which is exactly why we fit them
  (a raw monotone-tree curve can be non-concave → multiple local optima → unreliable
  allocation; see DIAGNOSIS.md).

THE EQUIMARGINAL PRINCIPLE (what the optimum satisfies):
  L = Σ r_i(x_i) − λ(Σ x_i − B)  ⇒  r_i'(x_i*) = λ  for every interior channel.
  At the optimum every channel's MARGINAL revenue (not average ROAS) equals the same
  shadow price λ. Channels pinned at a bound have r_i' ≤ λ (lower) or ≥ λ (upper).
  We print the marginal-ROI table so this equalization is visible/auditable.

SCENARIOS:
  max_response  — maximize Σ r_i(x_i)  s.t.  Σ x_i = B (default B = current total),
                  l_i ≤ x_i ≤ u_i.
  target_roas   — maximize Σ r_i(x_i)  s.t.  ROAS(x) ≥ τ, budget free within bounds.
                  (more spend ⇒ more revenue but lower ROAS, so τ binds from above.)

BOUNDS: each channel is constrained to [LB, UB] × its current (1.0×) spend — the swept
support where the curve is trustworthy (Robyn channel_constr style, budgetresearch §6.7).
Any channel pinned to a bound is FLAGGED (the optimizer wants to extrapolate off-support).

READ-ONLY w.r.t. models: consumes fitted_curves.json. No booster touched.
RUN:  python -m models.budget_simulation.allocate --scenario max_response
      python -m models.budget_simulation.allocate --scenario max_response --budget-mult 1.2
      python -m models.budget_simulation.allocate --scenario target_roas --tau 5.0
OUT:  models/budget_simulation/outputs/allocation_<scenario>.json
"""
from __future__ import annotations
import argparse, json, os
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import minimize, Bounds, NonlinearConstraint

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "models", "budget_simulation", "outputs")
CURVES  = os.path.join(OUT_DIR, "fitted_curves.json")

LB_MULT, UB_MULT = 0.5, 2.0   # spend bounds as multiples of current spend (swept support)


# ─────────────────────────────────────────────────────────────────────────────
# Curve evaluation (revenue + marginal) from fitted_curves.json
# ─────────────────────────────────────────────────────────────────────────────

def _hill(x, Vmax, K):        return Vmax * x / (K + x)
def _hill_marg(x, Vmax, K):   return Vmax * K / (K + x) ** 2


def load_curves(horizon_check: str | None = None):
    if not os.path.exists(CURVES):
        raise FileNotFoundError(
            f"{CURVES} not found. Fit the curves first:\n"
            f"  python -m models.budget_simulation.fit_response_curves")
    rep = json.load(open(CURVES))
    chans = []
    for ch, c in rep["curves"].items():
        if c.get("status") != "ok":
            print(f"  WARNING: skipping {ch} ({c.get('status')})"); continue
        chans.append({"name": ch, **c})
    return rep, chans


def revenue(ch, x):
    if ch["form"] == "linear":
        return ch["slope_roas"] * x
    return _hill(x, ch["Vmax"], ch["K"])


def marginal(ch, x):
    if ch["form"] == "linear":
        return ch["slope_roas"] * np.ones_like(np.atleast_1d(x))
    return _hill_marg(x, ch["Vmax"], ch["K"])


def total_response(chans, x):
    return float(sum(revenue(c, xi) for c, xi in zip(chans, x)))


# ─────────────────────────────────────────────────────────────────────────────
# Optimizers
# ─────────────────────────────────────────────────────────────────────────────

def _bounds(chans):
    x0 = np.array([c["spend_1x"] for c in chans], dtype=float)
    lb = LB_MULT * x0
    ub = UB_MULT * x0
    # linear channels (Bing) should not be pushed past their observed cap
    for i, c in enumerate(chans):
        if c["form"] == "linear":
            ub[i] = min(ub[i], c.get("spend_cap", ub[i]))
    return x0, lb, ub


def optimize_max_response(chans, budget=None):
    x0, lb, ub = _bounds(chans)
    B = float(x0.sum()) if budget is None else float(budget)
    cons = [{"type": "eq", "fun": lambda x: np.sum(x) - B}]
    res = minimize(lambda x: -total_response(chans, x), x0, method="SLSQP",
                   bounds=Bounds(lb, ub), constraints=cons,
                   options={"ftol": 1e-9, "maxiter": 1000})
    return res, x0, lb, ub, B


def optimize_target_roas(chans, tau):
    x0, lb, ub = _bounds(chans)
    # ROAS(x) − τ ≥ 0 ; maximize revenue ⇒ τ binds from above
    roas_con = NonlinearConstraint(
        lambda x: total_response(chans, x) / max(np.sum(x), 1e-9) - tau, 0.0, np.inf)
    res = minimize(lambda x: -total_response(chans, x), x0, method="SLSQP",
                   bounds=Bounds(lb, ub), constraints=[roas_con],
                   options={"ftol": 1e-9, "maxiter": 1000})
    return res, x0, lb, ub, None


# ─────────────────────────────────────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────────────────────────────────────

def build_report(chans, res, x0, lb, ub, scenario, horizon, tau=None, budget=None):
    x = res.x
    cur_rev = total_response(chans, x0)
    opt_rev = total_response(chans, x)
    rows = []
    for i, c in enumerate(chans):
        pinned = "lower" if np.isclose(x[i], lb[i], rtol=1e-3) else \
                 ("upper" if np.isclose(x[i], ub[i], rtol=1e-3) else "")
        rows.append({
            "channel": c["name"], "method": c.get("method", c["form"]),
            "current_spend": round(float(x0[i]), 0), "opt_spend": round(float(x[i]), 0),
            "delta_spend": round(float(x[i] - x0[i]), 0),
            "delta_pct": round(100 * (x[i] - x0[i]) / max(x0[i], 1), 1),
            "current_rev": round(float(revenue(c, x0[i])), 0),
            "opt_rev": round(float(revenue(c, x[i])), 0),
            "opt_roas": round(float(revenue(c, x[i]) / max(x[i], 1e-9)), 3),
            "marginal_roi": round(float(np.atleast_1d(marginal(c, x[i]))[0]), 4),
            "bound_pinned": pinned,
        })
    report = {
        "scenario": scenario, "horizon": horizon, "success": bool(res.success),
        "message": str(res.message),
        "tau": tau, "budget": budget,
        "current_total_spend": round(float(x0.sum()), 0),
        "opt_total_spend": round(float(x.sum()), 0),
        "current_total_rev": round(cur_rev, 0),
        "opt_total_rev": round(opt_rev, 0),
        "revenue_lift": round(opt_rev - cur_rev, 0),
        "revenue_lift_pct": round(100 * (opt_rev - cur_rev) / max(cur_rev, 1), 2),
        "current_roas": round(cur_rev / max(x0.sum(), 1e-9), 3),
        "opt_roas": round(opt_rev / max(x.sum(), 1e-9), 3),
        "channels": rows,
    }
    # Equimarginal check applies ONLY to interior channels (a bound-pinned channel is
    # exempt by KKT: r' ≤ λ at lower / ≥ λ at upper). Spread over interior → 0 at optimum.
    interior = [r["marginal_roi"] for r in rows if not r["bound_pinned"]]
    report["marginal_spread_interior"] = (
        round(float(max(interior) - min(interior)), 4) if len(interior) >= 2 else 0.0)
    report["n_interior"] = len(interior)
    return report


def _print(rep):
    print(f"\n{'='*78}")
    print(f"  BUDGET ALLOCATION — {rep['scenario'].upper()}  (horizon {rep['horizon']})")
    if rep["tau"] is not None:    print(f"  target ROAS τ = {rep['tau']}")
    if rep["budget"] is not None: print(f"  fixed budget B = {rep['budget']:,.0f}")
    print(f"{'='*78}")
    if not rep["success"]:
        print(f"  ⚠ optimizer did not converge: {rep['message']}")
    print(f"  {'Channel':<9} {'method':>7} {'cur spend':>11} {'opt spend':>11} {'Δ%':>7} "
          f"{'opt rev':>11} {'opt ROAS':>9} {'mROI':>8} {'pin':>6}")
    print(f"  {'-'*74}")
    for r in rep["channels"]:
        print(f"  {r['channel']:<9} {r['method']:>7} {r['current_spend']:>11,.0f} "
              f"{r['opt_spend']:>11,.0f} {r['delta_pct']:>+7.1f} {r['opt_rev']:>11,.0f} "
              f"{r['opt_roas']:>9.2f} {r['marginal_roi']:>8.3f} {r['bound_pinned']:>6}")
    print(f"  {'-'*74}")
    print(f"  Total spend : {rep['current_total_spend']:>13,.0f}  →  {rep['opt_total_spend']:,.0f}")
    print(f"  Total revenue: {rep['current_total_rev']:>12,.0f}  →  {rep['opt_total_rev']:,.0f}  "
          f"(lift {rep['revenue_lift']:+,.0f}, {rep['revenue_lift_pct']:+.2f}%)")
    print(f"  Blended ROAS : {rep['current_roas']:>13.3f}  →  {rep['opt_roas']:.3f}")
    print(f"  Marginal-ROI spread across {rep['n_interior']} interior channels: "
          f"{rep['marginal_spread_interior']:.4f}  (→0 = equimarginal optimum reached)")
    pins = [r['channel'] for r in rep['channels'] if r['bound_pinned']]
    if pins:
        print(f"  ⚠ bound-pinned (off-support, low confidence): {', '.join(pins)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="SLSQP budget allocator over fitted response curves")
    ap.add_argument("--scenario", choices=["max_response", "target_roas"], default="max_response")
    ap.add_argument("--budget-mult", type=float, default=1.0,
                    help="max_response: total budget as a multiple of current total spend")
    ap.add_argument("--tau", type=float, default=None, help="target_roas: required ROAS")
    args = ap.parse_args()

    rep_meta, chans = load_curves()
    horizon = rep_meta["horizon"]

    if args.scenario == "max_response":
        x0 = np.array([c["spend_1x"] for c in chans])
        B = float(x0.sum()) * args.budget_mult
        res, x0, lb, ub, B = optimize_max_response(chans, budget=B)
        rep = build_report(chans, res, x0, lb, ub, "max_response", horizon, budget=B)
    else:
        tau = args.tau if args.tau is not None else None
        if tau is None:
            # Robyn default: 80% of current blended ROAS
            x0 = np.array([c["spend_1x"] for c in chans])
            cur_roas = total_response(chans, x0) / x0.sum()
            tau = round(0.8 * cur_roas, 3)
            print(f"  (no --tau given; using Robyn default 0.8× current blended ROAS = {tau})")
        res, x0, lb, ub, _ = optimize_target_roas(chans, tau)
        rep = build_report(chans, res, x0, lb, ub, "target_roas", horizon, tau=tau)

    _print(rep)
    path = os.path.join(OUT_DIR, f"allocation_{args.scenario}.json")
    json.dump(rep, open(path, "w"), indent=2)
    print(f"\n  Saved → {os.path.relpath(path, ROOT)}")
