"""
budget_simulation/backtest.py — Counterfactual Backtest
========================================================

PURPOSE
-------
Answers: "How much revenue did the *actual* channel-spend split leave on the
table relative to the Hill-curve-optimal split at the same total budget?"

This is a **counterfactual**, NOT a true out-of-sample backtest.
The Hill/linear response curves in fitted_curves.json were fitted on data
that includes the test window (2026-03-08 onward), so the comparison is
self-consistent within the model but cannot be used as a genuine hold-out
evaluation.  Use it to quantify *allocation inefficiency given the model*,
not to validate the model itself.

PIPELINE
--------
1. Aggregate canonical channel CSVs to channel-level totals over the 90-day
   test window (VAL_END + 1 day … VAL_END + 90 days).
2. Load fitted_curves.json (Hill S=1 or linear-capped per channel).
3. Evaluate Hill/linear at ACTUAL per-channel spend → "model revenue at
   actual split".
4. Re-run SLSQP at the same total budget → optimal split.
5. Evaluate Hill/linear at OPTIMAL split → "model revenue at optimal split".
6. Gap = optimal model revenue − actual model revenue.
7. Also report actual canonical revenue vs model-predicted at actual spend
   (curve error check).
8. Save outputs/backtest_report.json and print a formatted summary table.

RUN
---
    python -m models.budget_simulation.backtest
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CANON_DIR = os.path.join(ROOT, "data", "canonical")
OUT_DIR = os.path.join(ROOT, "models", "budget_simulation", "outputs")
CURVES_FILE = os.path.join(OUT_DIR, "fitted_curves.json")
REPORT_FILE = os.path.join(OUT_DIR, "backtest_report.json")

VAL_END = pd.Timestamp("2026-03-07")
TEST_START = VAL_END + pd.Timedelta(days=1)
TEST_DAYS = 90

CHANNEL_FILES = {
    "google": "google_canonical.csv",
    "meta":   "meta_canonical.csv",
    "bing":   "bing_canonical.csv",
}

LB_MULT = 0.5
UB_MULT = 2.0

# ---------------------------------------------------------------------------
# Response-curve helpers (self-contained; not imported from allocate.py)
# ---------------------------------------------------------------------------

def hill_s1(spend, Vmax, K):
    """Hill function with slope S=1: revenue = Vmax * spend / (K + spend)."""
    spend = max(spend, 0.0)
    return Vmax * spend / (K + spend)


def linear_capped(spend, slope, cap):
    """Linear response capped at spend_cap: revenue = slope * min(spend, cap)."""
    spend = max(spend, 0.0)
    return slope * min(spend, cap)


def eval_channel(curve, spend):
    """Evaluate a single channel curve dict at `spend`."""
    form = curve.get("form", "hill_s1")
    if form == "hill_s1":
        return hill_s1(spend, curve["Vmax"], curve["K"])
    elif form == "linear":
        return linear_capped(spend, curve["slope_roas"], curve["spend_cap"])
    else:
        raise ValueError(f"Unknown curve form: {form!r}")


def total_response(spends, curves, channels):
    """Sum model revenue across channels given a spend array."""
    return sum(eval_channel(curves[ch], spends[i]) for i, ch in enumerate(channels))


# ---------------------------------------------------------------------------
# SLSQP optimisation (self-contained)
# ---------------------------------------------------------------------------

def optimise_allocation(total_budget, curves, channels, actual_spends):
    """
    Maximise total Hill/linear revenue subject to sum(spends) == total_budget.
    Bounds: [LB_MULT, UB_MULT] × actual spend per channel.

    Returns (opt_spends_array, opt_revenue, result_object).
    """
    n = len(channels)

    def neg_revenue(x):
        return -total_response(x, curves, channels)

    def neg_revenue_grad(x):
        eps = 1.0
        grad = np.zeros(n)
        base = neg_revenue(x)
        for i in range(n):
            xp = x.copy()
            xp[i] += eps
            grad[i] = (neg_revenue(xp) - base) / eps
        return grad

    constraints = [
        {"type": "eq", "fun": lambda x: np.sum(x) - total_budget}
    ]

    bounds = []
    for i, ch in enumerate(channels):
        lb = max(0.0, actual_spends[i] * LB_MULT)
        ub = actual_spends[i] * UB_MULT
        bounds.append((lb, ub))

    x0 = np.array(actual_spends, dtype=float)
    # Scale x0 to satisfy budget constraint exactly
    x0 = x0 * (total_budget / x0.sum())

    result = minimize(
        neg_revenue,
        x0,
        jac=neg_revenue_grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 1000},
    )

    opt_spends = result.x.tolist()
    opt_revenue = total_response(result.x, curves, channels)
    return opt_spends, opt_revenue, result


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_test_window():
    """
    Load canonical CSVs and aggregate to channel-level spend + revenue over
    the 90-day test window [TEST_START, TEST_START + 89 days].
    Returns a dict: {channel: {"spend": float, "revenue": float, "days": int}}.
    """
    test_end = TEST_START + pd.Timedelta(days=TEST_DAYS - 1)
    channel_totals = {}

    for channel, fname in CHANNEL_FILES.items():
        fpath = os.path.join(CANON_DIR, fname)
        df = pd.read_csv(fpath, parse_dates=["date"])
        mask = (df["date"] >= TEST_START) & (df["date"] <= test_end)
        df_test = df.loc[mask]
        spend = float(df_test["spend"].sum())
        revenue = float(df_test["revenue"].sum())
        days = int(df_test["date"].nunique())
        channel_totals[channel] = {"spend": spend, "revenue": revenue, "days": days}
        print(
            f"  {channel:8s}: {days} days | spend={spend:,.0f} | revenue={revenue:,.0f}"
        )

    return channel_totals, test_end


def load_curves():
    with open(CURVES_FILE) as fh:
        data = json.load(fh)
    return data["curves"]


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------

def fmt_usd(v):
    return f"${v:>12,.0f}"


def print_table(rows, headers):
    col_widths = [max(len(h), max(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    sep = "  ".join("-" * w for w in col_widths)
    header_line = "  ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers))
    print(header_line)
    print(sep)
    for row in rows:
        print("  ".join(str(row[i]).ljust(col_widths[i]) for i, _ in enumerate(headers)))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 65)
    print("NetElix Budget Simulation — Counterfactual Backtest")
    print(f"Test window: {TEST_START.date()} … (90 days)")
    print("NOTE: curves were fitted on data including the test window.")
    print("      This is a counterfactual, not a true out-of-sample test.")
    print("=" * 65)

    # ------------------------------------------------------------------ 1
    print("\n[1] Loading canonical data — test window aggregation")
    channel_totals, test_end = load_test_window()
    print(f"    Test end date used: {test_end.date()}")

    channels = list(CHANNEL_FILES.keys())  # preserve order: google, meta, bing
    actual_spends  = [channel_totals[ch]["spend"]   for ch in channels]
    actual_revenues = [channel_totals[ch]["revenue"] for ch in channels]
    total_budget = sum(actual_spends)
    total_actual_revenue = sum(actual_revenues)

    # ------------------------------------------------------------------ 2
    print("\n[2] Loading fitted curves")
    curves = load_curves()
    for ch in channels:
        c = curves[ch]
        print(f"  {ch:8s}: form={c['form']!r}  method={c['method']!r}")

    # ------------------------------------------------------------------ 3
    print("\n[3] Evaluating Hill/linear at ACTUAL spend split")
    model_rev_actual = [eval_channel(curves[ch], actual_spends[i]) for i, ch in enumerate(channels)]
    total_model_rev_actual = sum(model_rev_actual)

    # ------------------------------------------------------------------ 4
    print("\n[4] Running SLSQP at same total budget")
    opt_spends, total_model_rev_optimal, opt_result = optimise_allocation(
        total_budget, curves, channels, actual_spends
    )
    print(f"    Optimizer status: {opt_result.message}  (success={opt_result.success})")

    # ------------------------------------------------------------------ 5 + 6
    model_rev_optimal = [eval_channel(curves[ch], opt_spends[i]) for i, ch in enumerate(channels)]
    gap = total_model_rev_optimal - total_model_rev_actual
    gap_pct = 100.0 * gap / total_model_rev_actual if total_model_rev_actual else 0.0

    # ------------------------------------------------------------------ 7 — assemble report
    channel_details = []
    for i, ch in enumerate(channels):
        curve_error = model_rev_actual[i] - actual_revenues[i]
        curve_error_pct = (
            100.0 * curve_error / actual_revenues[i] if actual_revenues[i] else None
        )
        channel_details.append(
            {
                "channel": ch,
                "actual_spend": round(actual_spends[i], 2),
                "opt_spend": round(opt_spends[i], 2),
                "delta_spend": round(opt_spends[i] - actual_spends[i], 2),
                "delta_spend_pct": round(
                    100.0 * (opt_spends[i] - actual_spends[i]) / actual_spends[i]
                    if actual_spends[i]
                    else 0.0,
                    2,
                ),
                "actual_canonical_revenue": round(actual_revenues[i], 2),
                "model_rev_at_actual_spend": round(model_rev_actual[i], 2),
                "model_rev_at_opt_spend": round(model_rev_optimal[i], 2),
                "curve_error_vs_canonical": round(curve_error, 2),
                "curve_error_pct": round(curve_error_pct, 2) if curve_error_pct is not None else None,
            }
        )

    report = {
        "description": (
            "Counterfactual backtest. Curves were fitted on data including the "
            "test window, so this measures allocation inefficiency within the "
            "model, not true generalisation error."
        ),
        "test_window": {
            "start": str(TEST_START.date()),
            "end": str(test_end.date()),
            "days": TEST_DAYS,
        },
        "total_budget": round(total_budget, 2),
        "total_actual_canonical_revenue": round(total_actual_revenue, 2),
        "total_model_rev_at_actual_split": round(total_model_rev_actual, 2),
        "total_model_rev_at_optimal_split": round(total_model_rev_optimal, 2),
        "missed_revenue_gap": round(gap, 2),
        "missed_revenue_gap_pct": round(gap_pct, 4),
        "optimiser_success": bool(opt_result.success),
        "optimiser_message": opt_result.message,
        "channels": channel_details,
    }

    with open(REPORT_FILE, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\n[8] Report saved → {REPORT_FILE}")

    # ------------------------------------------------------------------ print table
    print("\n" + "=" * 65)
    print("SUMMARY TABLE")
    print("=" * 65)

    # Top-level numbers
    print(f"\n  Total budget (actual spend):     {fmt_usd(total_budget)}")
    print(f"  Actual canonical revenue:        {fmt_usd(total_actual_revenue)}")
    print(f"  Model rev @ actual split:        {fmt_usd(total_model_rev_actual)}")
    print(f"  Model rev @ optimal split:       {fmt_usd(total_model_rev_optimal)}")
    print(f"  Missed revenue (gap):            {fmt_usd(gap)}  ({gap_pct:.2f}%)")

    print("\n  Per-channel breakdown:")
    headers = [
        "channel", "actual_spend", "opt_spend", "Δspend%",
        "rev_actual_split", "rev_opt_split",
        "canon_rev", "curve_err%",
    ]
    rows = []
    for d in channel_details:
        rows.append([
            d["channel"],
            f"${d['actual_spend']:,.0f}",
            f"${d['opt_spend']:,.0f}",
            f"{d['delta_spend_pct']:+.1f}%",
            f"${d['model_rev_at_actual_spend']:,.0f}",
            f"${d['model_rev_at_opt_spend']:,.0f}",
            f"${d['actual_canonical_revenue']:,.0f}",
            f"{d['curve_error_pct']:+.1f}%" if d["curve_error_pct"] is not None else "n/a",
        ])
    print()
    print_table(rows, headers)
    print()


if __name__ == "__main__":
    run()
