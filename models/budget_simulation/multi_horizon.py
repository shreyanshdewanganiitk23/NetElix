"""
Multi-Horizon Budget Allocation Comparison.
============================================
Runs the SLSQP max-response optimizer across all three planning horizons
(30d, 60d, 90d) and compares the resulting optimal allocations to check
whether the directional recommendations are ROBUST (agree across horizons)
or FRAGILE (flip sign at some horizon).

KEY INSIGHT: if Google +6% and Meta -30% holds at 30d AND 60d AND 90d,
the reallocation recommendation is horizon-robust and safe to action.
If the directions DISAGREE across horizons, that is a model-fit or
data-regime signal that must be flagged before taking the allocation
to a client.

HOW IT WORKS
------------
For each horizon the Hill curves are refitted from the same sweep CSV
(response_curve.csv rows are tagged by horizon). The SLSQP optimiser is
then run at the same total-budget level (the sum of 1x spend values for
that horizon) so the comparison is apples-to-apples.

RUN:  python -m models.budget_simulation.multi_horizon
OUT:  models/budget_simulation/outputs/multi_horizon_report.json
"""
from __future__ import annotations
import json, os
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import minimize, Bounds

from models.budget_simulation.fit_response_curves import run as fit_run
from models.budget_simulation.allocate import (
    load_curves, optimize_max_response, build_report, total_response, revenue,
)

ROOT    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "models", "budget_simulation", "outputs")

HORIZONS = ["30d", "60d", "90d"]
LB_MULT  = 0.5
UB_MULT  = 2.0


# ─────────────────────────────────────────────────────────────────────────────
# Per-horizon runner
# ─────────────────────────────────────────────────────────────────────────────

def run_horizon(horizon):
    """Fit curves for the given horizon and return the full allocation report."""
    # Fit Hill curves for this horizon; collect result BEFORE it gets overwritten.
    curve_report = fit_run(horizon)

    # Build channel list from the just-fit curves dict (same logic as load_curves but
    # we use the return value directly so we don't need to re-read the JSON file).
    chans = []
    for ch, c in curve_report["curves"].items():
        if c.get("status") != "ok":
            print(f"  [multi_horizon] WARNING: skipping {ch} ({c.get('status')}) "
                  f"for horizon {horizon}")
            continue
        chans.append({"name": ch, **c})

    # Run SLSQP max-response at the natural budget (sum of 1x spend for this horizon).
    res, x0, lb, ub, B = optimize_max_response(chans)
    rep = build_report(chans, res, x0, lb, ub, "max_response", horizon, budget=B)
    return rep


# ─────────────────────────────────────────────────────────────────────────────
# Agreement analysis
# ─────────────────────────────────────────────────────────────────────────────

def _sign(v):
    if v > 1e-6:  return "+"
    if v < -1e-6: return "-"
    return "~"


def analyse_agreement(results):
    """
    For each channel, check whether the sign of delta_pct agrees across
    all three horizons.  Returns a dict:
        { channel: { "directions": {horizon: sign}, "robust": bool } }
    """
    # Collect all channels present in at least one horizon.
    all_channels = set()
    for h, rep in results.items():
        for r in rep["channels"]:
            all_channels.add(r["channel"])

    agreement = {}
    for ch in sorted(all_channels):
        directions = {}
        for h, rep in results.items():
            match = [r for r in rep["channels"] if r["channel"] == ch]
            if match:
                directions[h] = _sign(match[0]["delta_pct"])
            else:
                directions[h] = "?"
        signs = [v for v in directions.values() if v != "?"]
        robust = len(set(signs)) == 1 if signs else False
        agreement[ch] = {"directions": directions, "robust": robust}
    return agreement


# ─────────────────────────────────────────────────────────────────────────────
# Pretty-print comparison table
# ─────────────────────────────────────────────────────────────────────────────

def print_comparison(results, agreement):
    print(f"\n{'='*82}")
    print(f"  MULTI-HORIZON ALLOCATION COMPARISON — max_response / same-budget")
    print(f"{'='*82}")

    # Header row
    horizon_labels = list(results.keys())
    h_col = "  ".join(f"{h:>10}" for h in horizon_labels)
    print(f"  {'Metric / Channel':<28}  {h_col}")
    print(f"  {'-'*78}")

    # Summary metrics
    for label, key in [
        ("Revenue lift %",      "revenue_lift_pct"),
        ("Blended ROAS (opt)",  "opt_roas"),
        ("Marg. spread (int.)", "marginal_spread_interior"),
    ]:
        vals = "  ".join(f"{results[h].get(key, float('nan')):>+10.3f}"
                         if key == "revenue_lift_pct" or key == "marginal_spread_interior"
                         else f"{results[h].get(key, float('nan')):>10.3f}"
                         for h in horizon_labels)
        print(f"  {label:<28}  {vals}")

    print(f"  {'-'*78}")

    # Per-channel delta_pct
    print(f"  {'Channel delta_spend %':<28}  " + "  ".join(f"{'':>10}" for _ in horizon_labels))
    all_channels = []
    for h in horizon_labels:
        for r in results[h]["channels"]:
            if r["channel"] not in all_channels:
                all_channels.append(r["channel"])

    for ch in all_channels:
        agg = agreement.get(ch, {})
        robust_tag = "  [ROBUST]" if agg.get("robust") else "  [FRAGILE — directions disagree]"
        row_vals = []
        for h in horizon_labels:
            match = [r for r in results[h]["channels"] if r["channel"] == ch]
            if match:
                row_vals.append(f"{match[0]['delta_pct']:>+10.1f}")
            else:
                row_vals.append(f"{'N/A':>10}")
        print(f"  {ch:<28}  {'  '.join(row_vals)}{robust_tag}")

    print(f"  {'-'*78}")
    print()

    # Robustness verdict
    robust_channels  = [ch for ch, v in agreement.items() if v["robust"]]
    fragile_channels = [ch for ch, v in agreement.items() if not v["robust"]]

    if fragile_channels:
        print(f"  VERDICT: Fragile channels (direction flips across horizons):")
        for ch in fragile_channels:
            dirs = agreement[ch]["directions"]
            print(f"    {ch}: " + ", ".join(f"{h}={s}" for h, s in dirs.items()))
        print(f"  --> Flag these channels before presenting the allocation to a client.")
    else:
        print(f"  VERDICT: All channels are horizon-ROBUST — directional recommendations")
        print(f"  agree across 30d / 60d / 90d. Safe to action.")

    print()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    results = {}
    for h in HORIZONS:
        print(f"\n{'─'*60}")
        print(f"  Running horizon: {h}")
        print(f"{'─'*60}")
        rep = run_horizon(h)
        results[h] = rep

    # Restore fitted_curves.json to 90d (canonical default) after all horizons done.
    print(f"\n{'─'*60}")
    print(f"  Restoring fitted_curves.json to 90d (canonical default)…")
    print(f"{'─'*60}")
    fit_run("90d")

    # Agreement analysis
    agreement = analyse_agreement(results)

    # Print comparison table
    print_comparison(results, agreement)

    # Build output document
    out_doc = {
        "horizons_run": HORIZONS,
        "scenario": "max_response",
        "robustness": {
            ch: {
                "directions": v["directions"],
                "robust": v["robust"],
            }
            for ch, v in agreement.items()
        },
        "summary": {
            h: {
                "success":                rep["success"],
                "revenue_lift_pct":       rep["revenue_lift_pct"],
                "opt_roas":               rep["opt_roas"],
                "current_roas":           rep["current_roas"],
                "marginal_spread_interior": rep["marginal_spread_interior"],
                "n_interior":             rep["n_interior"],
                "channels": [
                    {
                        "channel":       r["channel"],
                        "delta_pct":     r["delta_pct"],
                        "delta_spend":   r["delta_spend"],
                        "opt_roas":      r["opt_roas"],
                        "marginal_roi":  r["marginal_roi"],
                        "bound_pinned":  r["bound_pinned"],
                    }
                    for r in rep["channels"]
                ],
            }
            for h, rep in results.items()
        },
        "full_reports": results,
    }

    out_path = os.path.join(OUT_DIR, "multi_horizon_report.json")
    json.dump(out_doc, open(out_path, "w"), indent=2)
    print(f"  Saved → {os.path.relpath(out_path, ROOT)}")


if __name__ == "__main__":
    main()
