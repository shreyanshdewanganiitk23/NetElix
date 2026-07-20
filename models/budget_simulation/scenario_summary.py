"""
Scenario Summary — side-by-side comparison table for all key budget scenarios.
==============================================================================
Runs six canonical scenarios through the SLSQP allocator and prints one clean
comparison table suitable for a demo or presentation.

Scenarios
---------
  0  Baseline          actual 90-day spend (test window > VAL_END), no optimisation
  1  max_response 1.0x SLSQP at current total spend          (lift +2.06% expected)
  2  max_response 1.2x SLSQP at +20% total spend             (lift +18.70% expected)
  3  max_response 0.8x SLSQP at -20% total spend             (budget-cut scenario)
  4  target_roas τ=5.0 maximize revenue s.t. ROAS ≥ 5.0
  5  target_roas τ=6.0 maximize revenue s.t. ROAS ≥ 6.0     (high-ROAS constraint)

Output
------
  outputs/scenario_summary.json
  outputs/scenario_summary.csv

RUN:  python -m models.budget_simulation.scenario_summary
"""
from __future__ import annotations
import json, os, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize, Bounds, NonlinearConstraint

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

ROOT    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CANON   = os.path.join(ROOT, "data", "canonical")
OUT_DIR = os.path.join(ROOT, "models", "budget_simulation", "outputs")
CURVES  = os.path.join(OUT_DIR, "fitted_curves.json")

VAL_END   = pd.Timestamp("2026-03-07")
LB_MULT   = 0.5
UB_MULT   = 2.0

CHANNELS  = ["google", "meta", "bing"]   # display order


# ─────────────────────────────────────────────────────────────────────────────
# Curve helpers  (self-contained copy, no import from allocate.py)
# ─────────────────────────────────────────────────────────────────────────────

def _hill(x, Vmax, K):
    return Vmax * x / (K + x)


def _hill_marg(x, Vmax, K):
    return Vmax * K / (K + x) ** 2


def _load_curves():
    if not os.path.exists(CURVES):
        raise FileNotFoundError(
            f"{CURVES} not found — run fit_response_curves first:\n"
            "  python -m models.budget_simulation.fit_response_curves"
        )
    rep = json.load(open(CURVES))
    chans = []
    for ch in CHANNELS:
        c = rep["curves"].get(ch)
        if c is None or c.get("status") != "ok":
            raise ValueError(f"Channel '{ch}' missing or not 'ok' in fitted_curves.json")
        chans.append({"name": ch, **c})
    return rep["horizon"], chans


def _revenue(ch, x):
    if ch["form"] == "linear":
        return ch["slope_roas"] * float(x)
    return float(_hill(x, ch["Vmax"], ch["K"]))


def _total_revenue(chans, x):
    return sum(_revenue(c, xi) for c, xi in zip(chans, x))


# ─────────────────────────────────────────────────────────────────────────────
# Bounds helper
# ─────────────────────────────────────────────────────────────────────────────

def _make_bounds(chans):
    x0 = np.array([c["spend_1x"] for c in chans], dtype=float)
    lb = LB_MULT * x0
    ub = UB_MULT * x0
    for i, c in enumerate(chans):
        if c["form"] == "linear":
            ub[i] = min(ub[i], c.get("spend_cap", ub[i]))
    return x0, lb, ub


# ─────────────────────────────────────────────────────────────────────────────
# SLSQP solvers
# ─────────────────────────────────────────────────────────────────────────────

def _solve_max_response(chans, budget):
    x0, lb, ub = _make_bounds(chans)
    cons = [{"type": "eq", "fun": lambda x: np.sum(x) - budget}]
    res = minimize(
        lambda x: -_total_revenue(chans, x), x0,
        method="SLSQP", bounds=Bounds(lb, ub), constraints=cons,
        options={"ftol": 1e-9, "maxiter": 1000},
    )
    return res, x0, lb, ub


def _solve_target_roas(chans, tau):
    x0, lb, ub = _make_bounds(chans)
    roas_con = NonlinearConstraint(
        lambda x: _total_revenue(chans, x) / max(np.sum(x), 1e-9) - tau,
        0.0, np.inf,
    )
    res = minimize(
        lambda x: -_total_revenue(chans, x), x0,
        method="SLSQP", bounds=Bounds(lb, ub), constraints=[roas_con],
        options={"ftol": 1e-9, "maxiter": 1000},
    )
    return res, x0, lb, ub


# ─────────────────────────────────────────────────────────────────────────────
# Baseline: aggregate actual 90-day test-window spend from canonical CSVs
# ─────────────────────────────────────────────────────────────────────────────

def _load_baseline_spend():
    """Return {channel: total_spend} for dates > VAL_END from canonical CSVs."""
    totals = {}
    for ch in CHANNELS:
        path = os.path.join(CANON, f"{ch}_canonical.csv")
        df = pd.read_csv(path, parse_dates=["date"])
        mask = df["date"] > VAL_END
        totals[ch] = float(df.loc[mask, "spend"].sum())
    return totals


def _build_baseline_scenario(chans, baseline_spend):
    """Evaluate Hill/linear curves at actual baseline spend per channel."""
    rows = []
    for c in chans:
        sp = baseline_spend[c["name"]]
        rev = _revenue(c, sp)
        rows.append({
            "channel": c["name"],
            "spend": round(sp, 0),
            "revenue": round(rev, 0),
            "roas": round(rev / max(sp, 1e-9), 3),
            "delta_pct": 0.0,
            "bound_pinned": False,
        })
    total_spend = sum(r["spend"] for r in rows)
    total_rev   = sum(r["revenue"] for r in rows)
    return {
        "label": "Baseline",
        "scenario": "baseline",
        "total_spend": round(total_spend, 0),
        "total_revenue": round(total_rev, 0),
        "blended_roas": round(total_rev / max(total_spend, 1e-9), 3),
        "revenue_lift_pct": 0.0,
        "spend_delta_pct": 0.0,
        "lift_per_extra_rupee": None,
        "converged": True,
        "channels": rows,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Build one optimised scenario record
# ─────────────────────────────────────────────────────────────────────────────

def _build_opt_scenario(label, scenario_key, res, x0, lb, ub, chans, baseline_rev, baseline_spend):
    x = res.x
    opt_rev   = _total_revenue(chans, x)
    opt_spend = float(x.sum())
    base_sp   = float(x0.sum())   # 1× spend from fitted_curves

    rows = []
    for i, c in enumerate(chans):
        sp_base = float(x0[i])
        pinned  = bool(
            np.isclose(x[i], lb[i], rtol=1e-3) or
            np.isclose(x[i], ub[i], rtol=1e-3)
        )
        rev_i = _revenue(c, x[i])
        rows.append({
            "channel":     c["name"],
            "spend":       round(float(x[i]), 0),
            "revenue":     round(rev_i, 0),
            "roas":        round(rev_i / max(float(x[i]), 1e-9), 3),
            "delta_pct":   round(100.0 * (x[i] - sp_base) / max(sp_base, 1e-9), 1),
            "bound_pinned": pinned,
        })

    lift_pct = round(100.0 * (opt_rev - baseline_rev) / max(baseline_rev, 1e-9), 2)
    spend_delta_pct = round(100.0 * (opt_spend - baseline_spend) / max(baseline_spend, 1e-9), 1)

    # lift per extra rupee: marginal efficiency of incremental budget
    extra = opt_spend - baseline_spend
    if extra > 0:
        lift_per_rupee = round((opt_rev - baseline_rev) / extra, 4)
    else:
        lift_per_rupee = None

    return {
        "label":              label,
        "scenario":           scenario_key,
        "total_spend":        round(opt_spend, 0),
        "total_revenue":      round(opt_rev, 0),
        "blended_roas":       round(opt_rev / max(opt_spend, 1e-9), 3),
        "revenue_lift_pct":   lift_pct,
        "spend_delta_pct":    spend_delta_pct,
        "lift_per_extra_rupee": lift_per_rupee,
        "converged":          bool(res.success),
        "channels":           rows,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Run all scenarios
# ─────────────────────────────────────────────────────────────────────────────

def run_all_scenarios():
    horizon, chans = _load_curves()
    baseline_spend_map = _load_baseline_spend()

    # Baseline scenario
    baseline_sc = _build_baseline_scenario(chans, baseline_spend_map)
    baseline_rev   = baseline_sc["total_revenue"]
    baseline_spend = baseline_sc["total_spend"]
    scenarios = [baseline_sc]

    # 1× spend from fitted_curves (what the allocator treats as "current")
    x0_total = float(sum(c["spend_1x"] for c in chans))

    # ── max_response scenarios ───────────────────────────────────────────────
    for mult, label in [
        (1.0, "max_response 1.0x"),
        (1.2, "max_response 1.2x"),
        (0.8, "max_response 0.8x"),
    ]:
        budget = x0_total * mult
        res, x0, lb, ub = _solve_max_response(chans, budget)
        sc = _build_opt_scenario(
            label, f"max_response_{mult:.1f}x",
            res, x0, lb, ub, chans, baseline_rev, baseline_spend,
        )
        scenarios.append(sc)

    # ── target_roas scenarios ────────────────────────────────────────────────
    for tau in [5.0, 6.0]:
        res, x0, lb, ub = _solve_target_roas(chans, tau)
        sc = _build_opt_scenario(
            f"target_roas τ={tau:.1f}", f"target_roas_tau{tau:.1f}",
            res, x0, lb, ub, chans, baseline_rev, baseline_spend,
        )
        scenarios.append(sc)

    return scenarios, horizon


# ─────────────────────────────────────────────────────────────────────────────
# Print the comparison table
# ─────────────────────────────────────────────────────────────────────────────

_W_LABEL = 22   # label column width
_W_COL   = 18   # scenario column width


def _fmt(v, fmt=","):
    """Format a number or return '—' for None."""
    if v is None:
        return "—"
    if fmt == ",":
        return f"{v:,.0f}"
    if fmt == "%":
        return f"{v:+.2f}%"
    if fmt == ".3f":
        return f"{v:.3f}"
    if fmt == ".2f":
        return f"{v:.2f}"
    if fmt == ".4f":
        return f"{v:.4f}"
    return str(v)


def _row(label, values, fmt=","):
    parts = [f"  {label:<{_W_LABEL}}"]
    for v in values:
        parts.append(f"{_fmt(v, fmt):>{_W_COL}}")
    return "".join(parts)


def _hdr(scenarios):
    labels = [sc["label"] for sc in scenarios]
    line1 = f"  {'':>{_W_LABEL}}"
    for lbl in labels:
        line1 += f"{lbl[:_W_COL]:>{_W_COL}}"
    return line1


def _sep(n_cols):
    return "  " + "-" * (_W_LABEL + _W_COL * n_cols)


def _bing_pinned(sc):
    for r in sc["channels"]:
        if r["channel"] == "bing" and r["bound_pinned"]:
            return "YES (lower)" if _fmt(r["delta_pct"], ".2f").startswith("-") else "YES (upper)"
    return "no"


def print_table(scenarios, horizon):
    n = len(scenarios)
    divider = _sep(n)

    print()
    print("=" * (len(divider) - 2))
    print(f"  NETELIC BUDGET SCENARIO COMPARISON — horizon: {horizon}")
    print("=" * (len(divider) - 2))
    print(_hdr(scenarios))
    print(divider)

    # ── Summary block ──────────────────────────────────────────────────────
    print(_row("Total Spend (₹)",
               [sc["total_spend"] for sc in scenarios], fmt=","))
    print(_row("Spend vs Baseline",
               [None if sc["spend_delta_pct"] == 0.0 else sc["spend_delta_pct"]
                for sc in scenarios], fmt="%"))
    print(_row("Total P50 Revenue (₹)",
               [sc["total_revenue"] for sc in scenarios], fmt=","))
    print(_row("Revenue Lift vs Baseline",
               [None if sc["revenue_lift_pct"] == 0.0 else sc["revenue_lift_pct"]
                for sc in scenarios], fmt="%"))
    print(_row("Blended ROAS",
               [sc["blended_roas"] for sc in scenarios], fmt=".3f"))
    print(_row("Lift / Extra ₹ Spent",
               [sc["lift_per_extra_rupee"] for sc in scenarios], fmt=".4f"))
    print(divider)

    # ── Per-channel block ──────────────────────────────────────────────────
    for ch in CHANNELS:
        ch_cap = ch.capitalize()
        spend_vals = []
        delta_vals = []
        roas_vals  = []
        for sc in scenarios:
            row = next((r for r in sc["channels"] if r["channel"] == ch), None)
            if row:
                spend_vals.append(row["spend"])
                delta_vals.append(None if row["delta_pct"] == 0.0 else row["delta_pct"])
                roas_vals.append(row["roas"])
            else:
                spend_vals.append(None)
                delta_vals.append(None)
                roas_vals.append(None)
        print(_row(f"{ch_cap} Spend (₹)",   spend_vals, fmt=","))
        print(_row(f"{ch_cap} Δ% vs 1x",    delta_vals, fmt="%"))
        print(_row(f"{ch_cap} ROAS",         roas_vals,  fmt=".3f"))
        print(divider)

    # ── Flags ──────────────────────────────────────────────────────────────
    conv_row = []
    bing_row = []
    for sc in scenarios:
        conv_row.append("" if sc["converged"] else "WARN")
        bing_row.append(_bing_pinned(sc))

    flag_line = f"  {'Bing bound-pinned?':<{_W_LABEL}}"
    for v in bing_row:
        flag_line += f"{v[:_W_COL]:>{_W_COL}}"
    print(flag_line)

    conv_line = f"  {'Optimizer converged?':<{_W_LABEL}}"
    for v in conv_row:
        s = "yes" if v == "" else "NO-WARN"
        conv_line += f"{s:>{_W_COL}}"
    print(conv_line)
    print(divider)


# ─────────────────────────────────────────────────────────────────────────────
# Recommendation block
# ─────────────────────────────────────────────────────────────────────────────

def print_recommendation(scenarios):
    opt_scenarios = [sc for sc in scenarios if sc["scenario"] != "baseline"]

    # Best for revenue (ignoring budget)
    best_rev = max(opt_scenarios, key=lambda sc: sc["total_revenue"])

    # Best for ROAS
    best_roas = max(opt_scenarios, key=lambda sc: sc["blended_roas"])

    # Sweet spot: highest revenue lift per extra rupee (only where extra spend was used)
    with_lift = [sc for sc in opt_scenarios if sc["lift_per_extra_rupee"] is not None]
    if with_lift:
        sweet = max(with_lift, key=lambda sc: sc["lift_per_extra_rupee"])
        sweet_str = (f"{sweet['label']}  "
                     f"(+{sweet['revenue_lift_pct']:.2f}% revenue, "
                     f"{sweet['lift_per_extra_rupee']:.4f} ₹ rev per ₹ extra spend)")
    else:
        sweet_str = "n/a (no scenario with extra spend above baseline)"

    print()
    print("  RECOMMENDATION")
    print("  " + "-" * 72)
    print(f"  Best revenue (any budget) : {best_rev['label']}  "
          f"— ₹{best_rev['total_revenue']:,.0f} revenue  "
          f"({best_rev['revenue_lift_pct']:+.2f}% lift vs baseline)")
    print(f"  Best ROAS                 : {best_roas['label']}  "
          f"— ROAS {best_roas['blended_roas']:.3f}  "
          f"(₹{best_roas['total_spend']:,.0f} spend)")
    print(f"  Sweet spot (lift/₹)       : {sweet_str}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Persist outputs
# ─────────────────────────────────────────────────────────────────────────────

def _save_outputs(scenarios, horizon):
    os.makedirs(OUT_DIR, exist_ok=True)

    # JSON — full detail
    out_json = {
        "horizon": horizon,
        "val_end": str(VAL_END.date()),
        "scenarios": scenarios,
    }
    json_path = os.path.join(OUT_DIR, "scenario_summary.json")
    with open(json_path, "w") as fh:
        json.dump(out_json, fh, indent=2)

    # CSV — one row per scenario (summary-level, no per-channel detail)
    csv_rows = []
    for sc in scenarios:
        base_row = {
            "scenario":             sc["label"],
            "scenario_key":         sc["scenario"],
            "total_spend":          sc["total_spend"],
            "total_revenue":        sc["total_revenue"],
            "blended_roas":         sc["blended_roas"],
            "revenue_lift_pct":     sc["revenue_lift_pct"],
            "spend_delta_pct":      sc["spend_delta_pct"],
            "lift_per_extra_rupee": sc["lift_per_extra_rupee"],
            "converged":            sc["converged"],
        }
        for r in sc["channels"]:
            ch = r["channel"]
            base_row[f"{ch}_spend"]     = r["spend"]
            base_row[f"{ch}_roas"]      = r["roas"]
            base_row[f"{ch}_delta_pct"] = r["delta_pct"]
            base_row[f"{ch}_pinned"]    = r["bound_pinned"]
        csv_rows.append(base_row)

    df = pd.DataFrame(csv_rows)
    csv_path = os.path.join(OUT_DIR, "scenario_summary.csv")
    df.to_csv(csv_path, index=False)

    return json_path, csv_path


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n  Loading curves and running scenarios …")
    scenarios, horizon = run_all_scenarios()

    print_table(scenarios, horizon)
    print_recommendation(scenarios)

    json_path, csv_path = _save_outputs(scenarios, horizon)
    print(f"  Saved → {os.path.relpath(json_path, ROOT)}")
    print(f"  Saved → {os.path.relpath(csv_path,  ROOT)}")
    print()
