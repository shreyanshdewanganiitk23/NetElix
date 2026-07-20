"""
Risk-Adjusted Budget Allocator — SLSQP with uncertainty penalty.
=================================================================
Standard SLSQP (allocate.py) maximizes P50 revenue, treating all channels as
equally trustworthy. But channels differ in how confidently their response curves
are known:

  Google : fitted (K from NLS)      → rel_band ≈ 25.1%
  Meta   : pooled (K borrowed)      → rel_band ≈ 26.7%
  Bing   : linear (no K uncertainty) → rel_band = 0.0%

This module runs a risk-adjusted version of the same SLSQP where the objective is:

  maximize  Σ (1 − λ · rel_band_i) · rev_i(x_i)

  i.e.  maximize  Σ rev_i(x_i) − λ · Σ rel_band_i · rev_i(x_i)

λ=0   → identical to standard allocation (pure P50 maximization)
λ=0.5 → moderate risk aversion; penalise uncertain-channel revenue at half weight
λ=1.0 → full one-for-one penalty; a channel with 26.7% rel_band counts only 73.3%
λ=2.0 → aggressive; uncertain channels are heavily discounted

The script sweeps λ ∈ [0.0, 0.5, 1.0, 2.0] and prints a comparison table showing
how allocation and total P50 revenue shift as risk aversion increases.

Source of rel_band values: outputs/uncertainty_report.json (written by uncertainty.py).
If that file is missing the script exits with a clear error.

BUDGET CONSTRAINT: sum(x) == total_spend from allocation_max_response.json, so we
hold the dollar envelope fixed and compare only the split — the same comparison
basis used in allocate.py.

BOUNDS: [0.5×, 2.0×] spend_1x per channel (same as allocate.py / Robyn style).

RUN:  python -m models.budget_simulation.risk_adjusted_allocate
OUT:  models/budget_simulation/outputs/risk_adjusted_allocation.json
"""
from __future__ import annotations
import json, os, sys
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import minimize, Bounds

ROOT    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "models", "budget_simulation", "outputs")

CURVES_PATH      = os.path.join(OUT_DIR, "fitted_curves.json")
UNCERTAINTY_PATH = os.path.join(OUT_DIR, "uncertainty_report.json")
STDALLOC_PATH    = os.path.join(OUT_DIR, "allocation_max_response.json")
OUT_PATH         = os.path.join(OUT_DIR, "risk_adjusted_allocation.json")

LB_MULT = 0.5
UB_MULT = 2.0

LAMBDAS = [0.0, 0.5, 1.0, 2.0]


# ─────────────────────────────────────────────────────────────────────────────
# Curve helpers (Hill S=1 and linear) — self-contained copy from allocate.py
# ─────────────────────────────────────────────────────────────────────────────

def _hill(x, Vmax, K):
    return Vmax * x / (K + x)


def _linear(x, slope):
    return slope * x


def revenue(ch, x):
    if ch["form"] == "linear":
        return _linear(x, ch["slope_roas"])
    return _hill(x, ch["Vmax"], ch["K"])


def total_response(chans, x):
    return float(sum(revenue(c, xi) for c, xi in zip(chans, x)))


# ─────────────────────────────────────────────────────────────────────────────
# Data loaders
# ─────────────────────────────────────────────────────────────────────────────

def load_curves():
    if not os.path.exists(CURVES_PATH):
        sys.exit(
            f"\nERROR: {CURVES_PATH} not found.\n"
            f"  Fit the response curves first:\n"
            f"    python -m models.budget_simulation.fit_response_curves\n"
        )
    rep = json.load(open(CURVES_PATH))
    chans = []
    for ch, c in rep["curves"].items():
        if c.get("status") != "ok":
            print(f"  WARNING: skipping channel '{ch}' (status={c.get('status')})")
            continue
        chans.append({"name": ch, **c})
    if not chans:
        sys.exit("ERROR: no usable channels found in fitted_curves.json.")
    return rep, chans


def load_rel_bands(chans):
    """Return dict {channel_name: rel_band} from uncertainty_report.json."""
    if not os.path.exists(UNCERTAINTY_PATH):
        sys.exit(
            f"\nERROR: {UNCERTAINTY_PATH} not found.\n"
            f"  Generate the uncertainty report first:\n"
            f"    python -m models.budget_simulation.uncertainty\n"
            f"  rel_band values (relative CI width) are required for risk-adjusted allocation.\n"
        )
    rep = json.load(open(UNCERTAINTY_PATH))
    bands = {}
    for ch_entry in rep.get("channels", []):
        bands[ch_entry["channel"]] = float(ch_entry.get("rel_band", 0.0))
    # Attach to each channel dict; default 0.0 if a channel is absent from uncertainty report
    missing = []
    for ch in chans:
        name = ch["name"]
        if name not in bands:
            missing.append(name)
            bands[name] = 0.0
    if missing:
        print(f"  WARNING: channels not found in uncertainty_report.json "
              f"(rel_band set to 0): {missing}")
    return bands


def load_standard_budget():
    """Return total spend from the standard max_response allocation."""
    if not os.path.exists(STDALLOC_PATH):
        sys.exit(
            f"\nERROR: {STDALLOC_PATH} not found.\n"
            f"  Run the standard allocator first:\n"
            f"    python -m models.budget_simulation.allocate --scenario max_response\n"
        )
    rep = json.load(open(STDALLOC_PATH))
    return float(rep["opt_total_spend"]), rep


# ─────────────────────────────────────────────────────────────────────────────
# Bounds helper
# ─────────────────────────────────────────────────────────────────────────────

def build_bounds(chans):
    x0 = np.array([c["spend_1x"] for c in chans], dtype=float)
    lb = LB_MULT * x0
    ub = UB_MULT * x0
    for i, c in enumerate(chans):
        if c["form"] == "linear":
            ub[i] = min(ub[i], c.get("spend_cap", ub[i]))
    return x0, lb, ub


# ─────────────────────────────────────────────────────────────────────────────
# Risk-adjusted optimizer
# ─────────────────────────────────────────────────────────────────────────────

def risk_adjusted_objective(chans, rel_bands, lam):
    """Return a scalar objective function (negated for minimization)."""
    weights = np.array([1.0 - lam * rel_bands[c["name"]] for c in chans])
    def obj(x):
        return -float(sum(w * revenue(c, xi)
                          for w, c, xi in zip(weights, chans, x)))
    return obj


def optimize(chans, rel_bands, lam, budget, x0, lb, ub):
    obj = risk_adjusted_objective(chans, rel_bands, lam)
    cons = [{"type": "eq", "fun": lambda x: np.sum(x) - budget}]
    res = minimize(
        obj, x0, method="SLSQP",
        bounds=Bounds(lb, ub),
        constraints=cons,
        options={"ftol": 1e-9, "maxiter": 2000},
    )
    return res


# ─────────────────────────────────────────────────────────────────────────────
# Reporting helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_lambda_result(chans, rel_bands, lam, res, x0_std, budget):
    """
    x0_std : spend vector from the standard (λ=0) allocation — used as the
             comparison baseline for Δ%.
    """
    x = res.x
    opt_rev = total_response(chans, x)
    channels = []
    for i, c in enumerate(chans):
        name = c["name"]
        std_spend = float(x0_std[i])
        opt_spend = float(x[i])
        delta_pct = 100.0 * (opt_spend - std_spend) / max(std_spend, 1.0)
        channels.append({
            "channel": name,
            "rel_band": round(rel_bands[name], 4),
            "risk_weight": round(1.0 - lam * rel_bands[name], 4),
            "std_spend": round(std_spend, 0),
            "opt_spend": round(opt_spend, 0),
            "delta_pct_vs_std": round(delta_pct, 1),
            "opt_rev": round(float(revenue(c, opt_spend)), 0),
        })
    return {
        "lambda": lam,
        "success": bool(res.success),
        "message": str(res.message),
        "budget": round(budget, 0),
        "opt_total_rev": round(opt_rev, 0),
        "channels": channels,
    }


def print_comparison_table(results, std_rev):
    print()
    print("=" * 90)
    print("  RISK-ADJUSTED ALLOCATION — SWEEP OVER λ (risk-aversion parameter)")
    print("  Objective: maximize Σ (1 − λ·rel_band_i)·rev_i(x_i)")
    print("  Baseline (λ=0) = standard SLSQP; budget held fixed.")
    print("=" * 90)

    # Header
    channels = [ch["channel"] for ch in results[0]["channels"]]
    col_w = 14
    header_parts = [f"  {'λ':>5}", f"{'Total Rev':>{col_w}}",
                    f"{'vs Std%':>8}"]
    for ch in channels:
        header_parts.append(f"  {ch + ' spend':>{col_w}}")
        header_parts.append(f"{'Δ% vs std':>10}")
    print("".join(header_parts))
    print("  " + "-" * 86)

    for r in results:
        lam = r["lambda"]
        tot_rev = r["opt_total_rev"]
        rev_delta_pct = 100.0 * (tot_rev - std_rev) / max(std_rev, 1.0)
        row = [f"  {lam:>5.1f}", f"{tot_rev:>{col_w},.0f}",
               f"{rev_delta_pct:>+8.2f}%"]
        for ch in r["channels"]:
            row.append(f"  {ch['opt_spend']:>{col_w},.0f}")
            row.append(f"{ch['delta_pct_vs_std']:>+10.1f}%")
        print("".join(row))

    print()
    print("  rel_band per channel (from uncertainty_report.json):")
    for ch in results[0]["channels"]:
        print(f"    {ch['channel']:>8}: {ch['rel_band']:.3f}  "
              f"(risk weight at λ=1 → {1.0 - ch['rel_band']:.3f})")


def print_insight(results):
    """
    Compare λ=0 (standard) to λ=2.0 (most risk-averse) and identify which
    channel gains or loses the most in absolute spend.
    """
    lam0 = next(r for r in results if r["lambda"] == 0.0)
    lam_high = results[-1]   # highest λ in the list

    deltas = []
    for ch0, ch_h in zip(lam0["channels"], lam_high["channels"]):
        delta = ch_h["opt_spend"] - ch0["opt_spend"]
        deltas.append((ch0["channel"], delta))

    gainer  = max(deltas, key=lambda t: t[1])
    loser   = min(deltas, key=lambda t: t[1])

    print()
    print(f"  INSIGHT (λ=0 → λ={lam_high['lambda']:.1f}):")
    print(f"    Biggest GAINER as risk aversion rises: "
          f"{gainer[0]}  ({gainer[1]:+,.0f} spend)")
    print(f"    Biggest LOSER  as risk aversion rises: "
          f"{loser[0]}  ({loser[1]:+,.0f} spend)")
    print(f"    Interpretation: {loser[0]} is penalised most heavily because its "
          f"rel_band is highest — the optimizer shifts capital toward lower-uncertainty "
          f"channels ({gainer[0]}) even if their marginal P50 revenue is slightly lower.")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # 1. Load inputs
    print("\nLoading fitted curves ...")
    curves_meta, chans = load_curves()
    horizon = curves_meta.get("horizon", "unknown")

    print("Loading uncertainty report ...")
    rel_bands = load_rel_bands(chans)

    print("Loading standard allocation budget ...")
    budget, std_alloc = load_standard_budget()

    # Print the rel_band values we found
    print(f"\n  Channel uncertainty (rel_band from uncertainty_report.json):")
    for ch in chans:
        name = ch["name"]
        print(f"    {name:>8}: rel_band = {rel_bands[name]:.4f}")

    # 2. Build bounds from spend_1x (same convention as allocate.py)
    x0_curve, lb, ub = build_bounds(chans)

    # Standard (λ=0) spend vector — from the saved max_response allocation,
    # so comparison is against the actual optimized split, not current spend.
    std_channel_spend = {
        ch["channel"]: ch["opt_spend"] for ch in std_alloc["channels"]
    }
    x0_std = np.array([std_channel_spend.get(c["name"], c["spend_1x"])
                       for c in chans], dtype=float)

    # 3. Sweep λ values
    print(f"\nRunning risk-adjusted SLSQP for λ ∈ {LAMBDAS}  (budget = {budget:,.0f}) ...")
    results = []
    for lam in LAMBDAS:
        # Warm-start from x0_std (the standard optimal) — good initial point for all λ
        res = optimize(chans, rel_bands, lam, budget, x0_std.copy(), lb, ub)
        if not res.success:
            print(f"  WARNING: λ={lam:.1f} did not converge — {res.message}")
        result = build_lambda_result(chans, rel_bands, lam, res, x0_std, budget)
        results.append(result)
        print(f"    λ={lam:.1f}  total_rev={result['opt_total_rev']:,.0f}  "
              f"converged={result['success']}")

    # Standard total revenue (from saved allocation, P50 basis)
    std_rev = float(std_alloc["opt_total_rev"])

    # 4. Print comparison table
    print_comparison_table(results, std_rev)

    # 5. Print insight line
    print_insight(results)

    # 6. Save output
    os.makedirs(OUT_DIR, exist_ok=True)
    output = {
        "description": "Risk-adjusted SLSQP allocation sweep over lambda (risk-aversion parameter)",
        "horizon": horizon,
        "budget": round(budget, 0),
        "lambda_values": LAMBDAS,
        "standard_total_rev": round(std_rev, 0),
        "rel_bands": {c["name"]: round(rel_bands[c["name"]], 4) for c in chans},
        "results": results,
    }
    json.dump(output, open(OUT_PATH, "w"), indent=2)
    print(f"  Saved → {os.path.relpath(OUT_PATH, ROOT)}")
