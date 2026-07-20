"""
Efficient Frontier — sweep SLSQP max_response across budget multiples.
======================================================================
For a grid of total-budget levels (as multiples of current total spend),
solve the max-revenue SLSQP problem and record:
  - total spend, optimal revenue, blended ROAS, revenue lift vs current
  - per-channel optimal spend allocation
  - marginal revenue per rupee between consecutive frontier points

Then identify the "knee point" where incremental spend earns less than the
current blended ROAS (i.e., marginal_rev_per_rupee < current_blended_roas).

BOUNDS: channel-level bounds are always [0.5×, 2.0×] current (1x) spend —
they do NOT scale with the frontier budget. At low budget multiples the sum of
lower bounds may exceed the total budget → optimizer reports infeasible; this
is handled gracefully (point recorded as infeasible=True).

RUN:  python -m models.budget_simulation.efficient_frontier
OUT:  models/budget_simulation/outputs/efficient_frontier.json
      models/budget_simulation/outputs/efficient_frontier.csv
"""
from __future__ import annotations
import csv, json, os
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import minimize, Bounds

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

ROOT       = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR    = os.path.join(ROOT, "models", "budget_simulation", "outputs")
CURVES_FILE = os.path.join(OUT_DIR, "fitted_curves.json")

LB_MULT = 0.5
UB_MULT = 2.0

BUDGET_MULTIPLES = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30, 1.50, 1.75, 2.00]


# ─────────────────────────────────────────────────────────────────────────────
# Curve evaluation (self-contained copies from allocate.py)
# ─────────────────────────────────────────────────────────────────────────────

def _hill(x, Vmax, K):
    return Vmax * x / (K + x)


def _hill_marg(x, Vmax, K):
    return Vmax * K / (K + x) ** 2


def revenue(ch, x):
    if ch["form"] == "linear":
        return ch["slope_roas"] * x
    return _hill(x, ch["Vmax"], ch["K"])


def total_response(chans, x):
    return float(sum(revenue(c, xi) for c, xi in zip(chans, x)))


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_curves():
    if not os.path.exists(CURVES_FILE):
        raise FileNotFoundError(
            f"{CURVES_FILE} not found. Fit the curves first:\n"
            f"  python -m models.budget_simulation.fit_response_curves"
        )
    rep = json.load(open(CURVES_FILE))
    chans = []
    for ch, c in rep["curves"].items():
        if c.get("status") != "ok":
            print(f"  WARNING: skipping {ch} ({c.get('status')})")
            continue
        chans.append({"name": ch, **c})
    return rep, chans


# ─────────────────────────────────────────────────────────────────────────────
# SLSQP optimizer (max_response at fixed budget B)
# ─────────────────────────────────────────────────────────────────────────────

def _channel_bounds(chans):
    """Channel-level bounds based on 1x spend — fixed, independent of frontier budget."""
    x0 = np.array([c["spend_1x"] for c in chans], dtype=float)
    lb = LB_MULT * x0
    ub = UB_MULT * x0
    # linear (Bing) capped at observed support
    for i, c in enumerate(chans):
        if c["form"] == "linear":
            ub[i] = min(ub[i], c.get("spend_cap", ub[i]))
    return x0, lb, ub


def _make_feasible_init(base, lb, ub, B):
    """
    Scale `base` proportionally to target budget B, then redistribute any
    remaining deficit/surplus among non-pinned channels so sum == B exactly.
    Returns a vector that sums to B and satisfies bounds (best-effort).
    """
    scale = B / max(base.sum(), 1e-9)
    x = np.clip(base * scale, lb, ub)
    deficit = B - x.sum()
    slack_mask = (x > lb + 1e-6) & (x < ub - 1e-6)
    if slack_mask.any() and abs(deficit) > 1e-3:
        x[slack_mask] += deficit / slack_mask.sum()
        x = np.clip(x, lb, ub)
    return x


def optimize_at_budget(chans, budget, x0, lb, ub, prev_solution=None):
    """
    Maximize total revenue subject to sum(x) == budget and per-channel bounds.

    Retry strategy (stops at first success):
      Try 1 — proportional scaling of 1x spend (x0)
      Try 2 — nearest previously-successful frontier solution scaled to B
      Try 3 — uniform distribution B/N per channel, clamped to bounds
    Returns the first successful scipy OptimizeResult, or the last failed one.
    """
    B = float(budget)
    N = len(chans)
    cons = [{"type": "eq", "fun": lambda x, _B=B: np.sum(x) - _B}]
    opts = {"ftol": 1e-9, "maxiter": 2000, "eps": 1e-8}

    candidates = []

    # Try 1: proportional scaling of 1x spend
    candidates.append(_make_feasible_init(x0.copy(), lb, ub, B))

    # Try 2: nearest previous successful solution scaled to B
    if prev_solution is not None:
        candidates.append(_make_feasible_init(prev_solution.copy(), lb, ub, B))

    # Try 3: uniform distribution B/N per channel, clamped to bounds
    uniform = np.full(N, B / N)
    candidates.append(_make_feasible_init(uniform, lb, ub, B))

    res = None
    for x_init in candidates:
        res = minimize(
            lambda x: -total_response(chans, x),
            x_init,
            method="SLSQP",
            bounds=Bounds(lb, ub),
            constraints=cons,
            options=opts,
        )
        if res.success:
            return res

    # All tries failed — return the last result so the caller can record the message
    return res


# ─────────────────────────────────────────────────────────────────────────────
# Frontier sweep
# ─────────────────────────────────────────────────────────────────────────────

def run_frontier(chans):
    x0, lb, ub = _channel_bounds(chans)
    current_spend = float(x0.sum())
    current_rev   = total_response(chans, x0)
    current_roas  = current_rev / max(current_spend, 1e-9)

    chan_names = [c["name"] for c in chans]

    points = []
    last_good_x = None   # carries forward the most-recent successful optimizer solution
    for mult in BUDGET_MULTIPLES:
        B = mult * current_spend

        # Fast feasibility check: if budget < sum of lower bounds, infeasible
        if B < lb.sum() - 1e-6:
            points.append({
                "budget_mult": mult,
                "total_spend": round(B, 0),
                "infeasible": True,
                "total_revenue": None,
                "blended_roas": None,
                "revenue_lift_vs_current": None,
                "revenue_lift_pct": None,
                "per_channel_spend": {n: None for n in chan_names},
                "optimizer_message": "infeasible: budget < sum(channel lower bounds)",
            })
            continue

        res = optimize_at_budget(chans, B, x0, lb, ub, prev_solution=last_good_x)

        if not res.success:
            points.append({
                "budget_mult": mult,
                "total_spend": round(B, 0),
                "infeasible": True,
                "total_revenue": None,
                "blended_roas": None,
                "revenue_lift_vs_current": None,
                "revenue_lift_pct": None,
                "per_channel_spend": {n: None for n in chan_names},
                "optimizer_message": str(res.message),
            })
            continue

        last_good_x = res.x.copy()   # warm-start for the next frontier point
        opt_rev  = total_response(chans, res.x)
        opt_roas = opt_rev / max(float(np.sum(res.x)), 1e-9)
        lift     = opt_rev - current_rev
        lift_pct = 100.0 * lift / max(current_rev, 1e-9)

        points.append({
            "budget_mult": mult,
            "total_spend": round(float(np.sum(res.x)), 0),
            "infeasible": False,
            "total_revenue": round(opt_rev, 0),
            "blended_roas": round(opt_roas, 4),
            "revenue_lift_vs_current": round(lift, 0),
            "revenue_lift_pct": round(lift_pct, 2),
            "per_channel_spend": {
                n: round(float(res.x[i]), 0) for i, n in enumerate(chan_names)
            },
            "optimizer_message": str(res.message),
        })

    return points, current_spend, current_rev, current_roas, chan_names


# ─────────────────────────────────────────────────────────────────────────────
# Marginal revenue between consecutive feasible points
# ─────────────────────────────────────────────────────────────────────────────

def compute_marginals(points):
    """
    Add 'marginal_rev_per_rupee' to each point: delta_revenue / delta_spend
    between the previous feasible point and this one. First feasible point
    gets None (no predecessor).
    """
    feasible = [p for p in points if not p["infeasible"]]
    # build a lookup from budget_mult -> index in feasible list
    feasible_idx = {p["budget_mult"]: i for i, p in enumerate(feasible)}

    for p in points:
        p["marginal_rev_per_rupee"] = None  # default

    for p in points:
        if p["infeasible"]:
            continue
        idx = feasible_idx[p["budget_mult"]]
        if idx == 0:
            continue
        prev = feasible[idx - 1]
        d_spend = p["total_spend"] - prev["total_spend"]
        d_rev   = p["total_revenue"] - prev["total_revenue"]
        if abs(d_spend) < 1e-6:
            p["marginal_rev_per_rupee"] = None
        else:
            p["marginal_rev_per_rupee"] = round(d_rev / d_spend, 4)

    return points


# ─────────────────────────────────────────────────────────────────────────────
# Knee point detection
# ─────────────────────────────────────────────────────────────────────────────

def find_knee(points, current_roas):
    """
    The knee is the first feasible point where marginal_rev_per_rupee drops
    below current_blended_roas (incremental spend earns less than average
    current ROAS — economically not worth it at the margin).
    """
    for p in points:
        if p["infeasible"] or p["marginal_rev_per_rupee"] is None:
            continue
        if p["marginal_rev_per_rupee"] < current_roas:
            return p
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Printing
# ─────────────────────────────────────────────────────────────────────────────

def print_summary_table(points, current_roas, knee):
    print()
    print("=" * 90)
    print("  EFFICIENT FRONTIER — max_response SLSQP sweep")
    print(f"  Current blended ROAS (1x baseline) = {current_roas:.3f}")
    print("=" * 90)
    hdr = (f"  {'mult':>6}  {'total_spend':>13}  {'opt_revenue':>13}  "
           f"{'roas':>7}  {'lift_pct':>8}  {'marg_rev/₹':>11}  {'note':>12}")
    print(hdr)
    print("  " + "-" * 86)
    for p in points:
        if p["infeasible"]:
            print(f"  {p['budget_mult']:>6.2f}  {p['total_spend']:>13,.0f}  "
                  f"{'INFEASIBLE':>13}  {'—':>7}  {'—':>8}  {'—':>11}  {'':>12}")
            continue
        marg_str = f"{p['marginal_rev_per_rupee']:>11.4f}" \
            if p["marginal_rev_per_rupee"] is not None else f"{'—':>11}"
        note = ""
        if knee and p["budget_mult"] == knee["budget_mult"]:
            note = "<-- KNEE"
        print(f"  {p['budget_mult']:>6.2f}  {p['total_spend']:>13,.0f}  "
              f"{p['total_revenue']:>13,.0f}  {p['blended_roas']:>7.3f}  "
              f"{p['revenue_lift_pct']:>+8.2f}%  {marg_str}  {note:>12}")
    print("  " + "-" * 86)
    if knee:
        print(f"\n  KNEE POINT @ {knee['budget_mult']:.2f}x  "
              f"(total spend {knee['total_spend']:,.0f}, "
              f"marginal_rev/₹ = {knee['marginal_rev_per_rupee']:.4f}  "
              f"< current ROAS {current_roas:.3f})")
        print(f"  Beyond this point, each additional rupee earns less than the current blended ROAS.")
    else:
        print(f"\n  No knee detected: marginal revenue exceeds current ROAS at all feasible points.")
    print()


def print_allocation_table(points, chan_names):
    print("=" * 90)
    print("  PER-CHANNEL ALLOCATION AT EACH BUDGET LEVEL")
    print("=" * 90)
    col_w = 14
    header = f"  {'mult':>6}  {'total_spend':>13}" + "".join(
        f"  {n:>{col_w}}" for n in chan_names
    )
    print(header)
    print("  " + "-" * (20 + (col_w + 2) * len(chan_names) + 6))
    for p in points:
        if p["infeasible"]:
            row = f"  {p['budget_mult']:>6.2f}  {p['total_spend']:>13,.0f}"
            row += "".join(f"  {'INFEASIBLE':>{col_w}}" for _ in chan_names)
            print(row)
            continue
        row = f"  {p['budget_mult']:>6.2f}  {p['total_spend']:>13,.0f}"
        for n in chan_names:
            v = p["per_channel_spend"].get(n)
            row += f"  {v:>{col_w},.0f}" if v is not None else f"  {'—':>{col_w}}"
        print(row)
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Save outputs
# ─────────────────────────────────────────────────────────────────────────────

def save_json(points, current_spend, current_rev, current_roas, knee, horizon):
    os.makedirs(OUT_DIR, exist_ok=True)
    out = {
        "horizon": horizon,
        "current_total_spend": round(current_spend, 0),
        "current_total_revenue": round(current_rev, 0),
        "current_blended_roas": round(current_roas, 4),
        "lb_mult": LB_MULT,
        "ub_mult": UB_MULT,
        "budget_multiples_swept": BUDGET_MULTIPLES,
        "knee_point": {
            "budget_mult": knee["budget_mult"],
            "total_spend": knee["total_spend"],
            "total_revenue": knee["total_revenue"],
            "blended_roas": knee["blended_roas"],
            "marginal_rev_per_rupee": knee["marginal_rev_per_rupee"],
        } if knee else None,
        "frontier": points,
    }
    path = os.path.join(OUT_DIR, "efficient_frontier.json")
    json.dump(out, open(path, "w"), indent=2)
    return path


def save_csv(points, chan_names):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "efficient_frontier.csv")
    fieldnames = [
        "budget_mult", "total_spend", "infeasible",
        "total_revenue", "blended_roas",
        "revenue_lift_vs_current", "revenue_lift_pct",
        "marginal_rev_per_rupee",
    ] + [f"spend_{n}" for n in chan_names]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in points:
            row = {
                "budget_mult": p["budget_mult"],
                "total_spend": p["total_spend"],
                "infeasible": p["infeasible"],
                "total_revenue": p.get("total_revenue", ""),
                "blended_roas": p.get("blended_roas", ""),
                "revenue_lift_vs_current": p.get("revenue_lift_vs_current", ""),
                "revenue_lift_pct": p.get("revenue_lift_pct", ""),
                "marginal_rev_per_rupee": p.get("marginal_rev_per_rupee", ""),
            }
            for n in chan_names:
                v = p["per_channel_spend"].get(n)
                row[f"spend_{n}"] = v if v is not None else ""
            writer.writerow(row)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    rep_meta, chans = load_curves()
    horizon = rep_meta.get("horizon", "unknown")

    print(f"\nLoaded {len(chans)} channels from fitted_curves.json  (horizon: {horizon})")
    for c in chans:
        print(f"  {c['name']:10s}  form={c['form']:10s}  spend_1x={c['spend_1x']:>10,.0f}")

    print(f"\nSweeping {len(BUDGET_MULTIPLES)} budget multiples: {BUDGET_MULTIPLES}")
    print(f"Channel bounds: [{LB_MULT}×, {UB_MULT}×] current spend (fixed, independent of frontier budget)")

    points, current_spend, current_rev, current_roas, chan_names = run_frontier(chans)
    points = compute_marginals(points)
    knee   = find_knee(points, current_roas)

    print_summary_table(points, current_roas, knee)
    print_allocation_table(points, chan_names)

    json_path = save_json(points, current_spend, current_rev, current_roas, knee, horizon)
    csv_path  = save_csv(points, chan_names)

    print(f"  Saved -> {os.path.relpath(json_path, ROOT)}")
    print(f"  Saved -> {os.path.relpath(csv_path, ROOT)}")
