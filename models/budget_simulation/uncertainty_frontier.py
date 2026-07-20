"""
Uncertainty Frontier — P10/P50/P90 revenue bands across budget multiples.
=========================================================================
Extends efficient_frontier.py by adding parametric uncertainty bands at every
frontier budget level. At each budget multiple we:

  1. Solve SLSQP under P50 curves to find the optimal allocation.
  2. Evaluate that SAME allocation on P10 and P90 curve variants.

This answers: "Given we allocated optimally under the median assumption, what
is the revenue range under pessimistic (P10) and optimistic (P90) saturation?"

K perturbation follows uncertainty.py exactly (±1.28σ, 80% CI):
  - Google P10:  K_google + 1.28*K_stderr  (saturates sooner → less revenue)
  - Google P90:  K_google − 1.28*K_stderr  (saturates later  → more revenue)
  - Meta  P10/P90: propagate via knee_ratio (pooled from Google K_stderr)
  - Bing: linear — no K → P10 = P50 = P90

KEY INSIGHT printed at the end: which budget steps show their P10 revenue above
the P50 revenue of the PREVIOUS budget level? Those steps are unambiguously
worth it even under the pessimistic scenario.

RUN:  python -m models.budget_simulation.uncertainty_frontier
OUT:  models/budget_simulation/outputs/uncertainty_frontier.json
      models/budget_simulation/outputs/uncertainty_frontier.csv
"""
from __future__ import annotations
import csv, json, os
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import minimize, Bounds

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

ROOT        = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR     = os.path.join(ROOT, "models", "budget_simulation", "outputs")
CURVES_FILE = os.path.join(OUT_DIR, "fitted_curves.json")
UNCERT_FILE = os.path.join(OUT_DIR, "uncertainty_report.json")

LB_MULT = 0.5
UB_MULT = 2.0
Z_80    = 1.28   # ±1.28σ = 80% CI

BUDGET_MULTIPLES = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00,
                    1.10, 1.20, 1.30, 1.50, 1.75, 2.00]


# ─────────────────────────────────────────────────────────────────────────────
# Curve evaluation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _hill(x, Vmax, K):
    return Vmax * x / (K + x)


def _eval_chan(c, x):
    """Evaluate a single channel curve dict at spend x."""
    if c.get("form") == "linear":
        return float(c["slope_roas"] * x)
    return float(_hill(x, c["Vmax"], c["K"]))


def total_response(chans, x):
    """Sum revenue across all channels given spend vector x (uses P50 curves)."""
    return float(sum(_eval_chan(c, xi) for c, xi in zip(chans, x)))


def total_response_band(chans_band, x):
    """Sum revenue using the band-variant curve list (each element is a curve dict)."""
    return float(sum(_eval_chan(c, xi) for c, xi in zip(chans_band, x)))


# ─────────────────────────────────────────────────────────────────────────────
# Build P10 / P90 curve variants (mirrors uncertainty.py _band_curves())
# ─────────────────────────────────────────────────────────────────────────────

def _band_curves(p50_curves_dict):
    """
    Given the fitted_curves dict (keyed by channel name), return:
      band[ch]["p10"] and band[ch]["p90"] — modified curve dicts.

    Rules:
      - linear (Bing): no K → p10 = p50 = p90 (same dict, no change)
      - fitted (Google): perturb K directly by ±Z_80*K_stderr
      - pooled (Meta): propagate Google's K_stderr via knee_ratio scaling
    """
    band = {}

    c_google   = p50_curves_dict.get("google", {})
    K_stderr_g = float(c_google.get("K_stderr") or 0.0)
    spend_1x_g = float(c_google.get("spend_1x") or 1.0)
    obs_g      = c_google.get("observed_spend_range", [0, 1e9])

    for ch, c in p50_curves_dict.items():
        form   = c.get("form", "")
        method = c.get("method", form)

        # Linear channels (Bing): no saturation → 0% band
        if form == "linear":
            band[ch] = {"p10": dict(c), "p90": dict(c)}
            continue

        # Fitted channels (Google): perturb K directly
        if method == "fitted":
            K_c      = float(c["K"])
            K_stderr = float(c.get("K_stderr") or 0.0)
            if K_stderr > 0:
                K_p10 = min(K_c + Z_80 * K_stderr, 3.0 * obs_g[1])
                K_p90 = max(K_c - Z_80 * K_stderr, obs_g[0])
                band[ch] = {
                    "p10": {**c, "K": K_p10},
                    "p90": {**c, "K": K_p90},
                }
            else:
                band[ch] = {"p10": dict(c), "p90": dict(c)}
            continue

        # Pooled channels (Meta): propagate Google's K uncertainty
        if method == "pooled":
            if K_stderr_g > 0 and spend_1x_g > 0:
                spend_1x_m = float(c.get("spend_1x") or 1.0)
                K_google   = float(c_google["K"])
                K_meta_p10 = (K_google + Z_80 * K_stderr_g) / spend_1x_g * spend_1x_m
                K_meta_p90 = (K_google - Z_80 * K_stderr_g) / spend_1x_g * spend_1x_m
                band[ch] = {
                    "p10": {**c, "K": K_meta_p10},
                    "p90": {**c, "K": K_meta_p90},
                }
            else:
                band[ch] = {"p10": dict(c), "p90": dict(c)}
            continue

        # Fallback for unknown method
        band[ch] = {"p10": dict(c), "p90": dict(c)}

    return band


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_data():
    if not os.path.exists(CURVES_FILE):
        raise FileNotFoundError(
            f"{CURVES_FILE} not found. Fit curves first:\n"
            f"  python -m models.budget_simulation.fit_response_curves"
        )
    if not os.path.exists(UNCERT_FILE):
        raise FileNotFoundError(
            f"{UNCERT_FILE} not found. Generate uncertainty report first:\n"
            f"  python -m models.budget_simulation.uncertainty"
        )

    curves_rep = json.load(open(CURVES_FILE))
    uncert_rep = json.load(open(UNCERT_FILE))

    p50_curves_dict = {
        ch: c
        for ch, c in curves_rep["curves"].items()
        if c.get("status") == "ok"
    }
    if not p50_curves_dict:
        raise ValueError("No channels with status='ok' in fitted_curves.json.")

    # Build ordered list of channel dicts for the optimizer
    chans = [{"name": ch, **c} for ch, c in p50_curves_dict.items()]

    band = _band_curves(p50_curves_dict)

    return curves_rep, uncert_rep, chans, p50_curves_dict, band


# ─────────────────────────────────────────────────────────────────────────────
# SLSQP optimizer (same pattern as efficient_frontier.py)
# ─────────────────────────────────────────────────────────────────────────────

def _channel_bounds(chans):
    x0 = np.array([c["spend_1x"] for c in chans], dtype=float)
    lb = LB_MULT * x0
    ub = UB_MULT * x0
    for i, c in enumerate(chans):
        if c["form"] == "linear":
            ub[i] = min(ub[i], c.get("spend_cap", ub[i]))
    return x0, lb, ub


def _make_feasible_init(base, lb, ub, B):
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
    Maximize total P50 revenue s.t. sum(x)==budget and per-channel bounds.
    Three-start retry: proportional, warm-start from prev, uniform.
    """
    B    = float(budget)
    N    = len(chans)
    cons = [{"type": "eq", "fun": lambda x, _B=B: np.sum(x) - _B}]
    opts = {"ftol": 1e-9, "maxiter": 2000, "eps": 1e-8}

    candidates = []
    candidates.append(_make_feasible_init(x0.copy(), lb, ub, B))
    if prev_solution is not None:
        candidates.append(_make_feasible_init(prev_solution.copy(), lb, ub, B))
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
    return res


# ─────────────────────────────────────────────────────────────────────────────
# Uncertainty frontier sweep
# ─────────────────────────────────────────────────────────────────────────────

def run_uncertainty_frontier(chans, p50_curves_dict, band):
    """
    For each budget multiple:
      1. Solve SLSQP (P50) → optimal allocation x*
      2. Evaluate x* on P50 curves    → rev_p50
      3. Evaluate x* on P10 curves    → rev_p10  (pessimistic K)
      4. Evaluate x* on P90 curves    → rev_p90  (optimistic K)

    P10 and P90 use the SAME x* — we ask what revenue would be under
    different saturation assumptions given the P50-optimal allocation.
    """
    x0, lb, ub = _channel_bounds(chans)
    current_spend = float(x0.sum())
    current_rev   = total_response(chans, x0)
    current_roas  = current_rev / max(current_spend, 1e-9)

    chan_names = [c["name"] for c in chans]

    # Pre-build ordered P10/P90 curve lists (same order as chans)
    chans_p10 = [band[c["name"]]["p10"] for c in chans]
    chans_p90 = [band[c["name"]]["p90"] for c in chans]

    points      = []
    last_good_x = None

    for mult in BUDGET_MULTIPLES:
        B = mult * current_spend

        # Fast infeasibility check
        if B < lb.sum() - 1e-6:
            points.append({
                "budget_mult":  mult,
                "total_spend":  round(B, 0),
                "infeasible":   True,
                "rev_p50":      None,
                "rev_p10":      None,
                "rev_p90":      None,
                "rel_band":     None,
                "per_channel_spend": {n: None for n in chan_names},
                "optimizer_message": "infeasible: budget < sum(channel lower bounds)",
            })
            continue

        res = optimize_at_budget(chans, B, x0, lb, ub, prev_solution=last_good_x)

        if not res.success:
            points.append({
                "budget_mult":  mult,
                "total_spend":  round(B, 0),
                "infeasible":   True,
                "rev_p50":      None,
                "rev_p10":      None,
                "rev_p90":      None,
                "rel_band":     None,
                "per_channel_spend": {n: None for n in chan_names},
                "optimizer_message": str(res.message),
            })
            continue

        last_good_x = res.x.copy()
        x_opt = res.x

        rev_p50 = total_response(chans, x_opt)
        rev_p10 = total_response_band(chans_p10, x_opt)
        rev_p90 = total_response_band(chans_p90, x_opt)
        rel_band = (rev_p90 - rev_p10) / max(rev_p50, 1.0)

        points.append({
            "budget_mult":  mult,
            "total_spend":  round(float(np.sum(x_opt)), 0),
            "infeasible":   False,
            "rev_p50":      round(rev_p50, 0),
            "rev_p10":      round(rev_p10, 0),
            "rev_p90":      round(rev_p90, 0),
            "rel_band":     round(rel_band, 3),
            "per_channel_spend": {
                n: round(float(x_opt[i]), 0) for i, n in enumerate(chan_names)
            },
            "optimizer_message": str(res.message),
        })

    return points, current_spend, current_rev, current_roas, chan_names


# ─────────────────────────────────────────────────────────────────────────────
# Key Insight: unambiguous budget increases
# ─────────────────────────────────────────────────────────────────────────────

def find_unambiguous_steps(points):
    """
    Return list of (mult, prev_mult) pairs where this point's rev_p10 is
    strictly above the previous feasible point's rev_p50. These budget
    increases are worth it even under the pessimistic (P10) scenario.
    """
    feasible = [p for p in points if not p["infeasible"]]
    unambiguous = []
    for i in range(1, len(feasible)):
        curr = feasible[i]
        prev = feasible[i - 1]
        if curr["rev_p10"] is not None and prev["rev_p50"] is not None:
            if curr["rev_p10"] > prev["rev_p50"]:
                unambiguous.append({
                    "budget_mult":      curr["budget_mult"],
                    "prev_budget_mult": prev["budget_mult"],
                    "rev_p10_here":     curr["rev_p10"],
                    "rev_p50_prev":     prev["rev_p50"],
                    "margin":           round(curr["rev_p10"] - prev["rev_p50"], 0),
                })
    return unambiguous


# ─────────────────────────────────────────────────────────────────────────────
# Printing
# ─────────────────────────────────────────────────────────────────────────────

def print_frontier_table(points, current_roas):
    print()
    print("=" * 96)
    print("  UNCERTAINTY FRONTIER — P10 / P50 / P90 revenue bands across budget multiples")
    print(f"  Method: parametric ±{Z_80}sigma on Hill K (80% CI)  |  "
          f"P10/P90 evaluated at P50-optimal allocation")
    print(f"  Current blended ROAS (1x baseline) = {current_roas:.3f}")
    print("=" * 96)
    hdr = (f"  {'mult':>6}  {'total_spend':>13}  {'rev_P10':>13}  "
           f"{'rev_P50':>13}  {'rev_P90':>13}  {'rel_band':>9}")
    print(hdr)
    print("  " + "-" * 90)
    for p in points:
        if p["infeasible"]:
            print(f"  {p['budget_mult']:>6.2f}  {p['total_spend']:>13,.0f}  "
                  f"{'INFEASIBLE':>13}  {'—':>13}  {'—':>13}  {'—':>9}")
            continue
        print(f"  {p['budget_mult']:>6.2f}  {p['total_spend']:>13,.0f}  "
              f"{p['rev_p10']:>13,.0f}  {p['rev_p50']:>13,.0f}  "
              f"{p['rev_p90']:>13,.0f}  {p['rel_band']:>9.1%}")
    print("  " + "-" * 90)
    print()


def print_key_insight(unambiguous, points):
    print("=" * 96)
    print("  KEY INSIGHT — Budget steps that are unambiguously worth it (P10 here > P50 prev)")
    print("=" * 96)
    if not unambiguous:
        print("  None found: no budget step has P10 revenue exceeding the previous level's P50.")
        print()
        return
    print(f"  {'mult':>6}  {'prev_mult':>10}  {'rev_P10_here':>14}  "
          f"{'rev_P50_prev':>14}  {'margin':>12}")
    print("  " + "-" * 62)
    for u in unambiguous:
        print(f"  {u['budget_mult']:>6.2f}  {u['prev_budget_mult']:>10.2f}  "
              f"{u['rev_p10_here']:>14,.0f}  {u['rev_p50_prev']:>14,.0f}  "
              f"{u['margin']:>+12,.0f}")
    print()
    last = unambiguous[-1]
    print(f"  Highest unambiguously beneficial budget level: {last['budget_mult']:.2f}x")
    print(f"  Above this, the P10 revenue no longer exceeds the previous step's P50.")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Save outputs
# ─────────────────────────────────────────────────────────────────────────────

def save_json(points, current_spend, current_rev, current_roas,
              unambiguous, horizon):
    os.makedirs(OUT_DIR, exist_ok=True)
    out = {
        "horizon":                horizon,
        "method":                 "parametric_K_uncertainty_frontier",
        "z":                      Z_80,
        "ci_level":               "80%",
        "lb_mult":                LB_MULT,
        "ub_mult":                UB_MULT,
        "budget_multiples_swept": BUDGET_MULTIPLES,
        "current_total_spend":    round(current_spend, 0),
        "current_total_revenue":  round(current_rev, 0),
        "current_blended_roas":   round(current_roas, 4),
        "note": (
            "P10/P90 evaluated at the P50-optimal allocation — uncertainty in "
            "revenue given we optimised under the median saturation assumption."
        ),
        "unambiguous_budget_steps": unambiguous,
        "frontier": points,
    }
    path = os.path.join(OUT_DIR, "uncertainty_frontier.json")
    json.dump(out, open(path, "w"), indent=2)
    return path


def save_csv(points, chan_names):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "uncertainty_frontier.csv")
    fieldnames = [
        "budget_mult", "total_spend", "infeasible",
        "rev_p10", "rev_p50", "rev_p90", "rel_band",
    ] + [f"spend_{n}" for n in chan_names]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in points:
            row = {
                "budget_mult": p["budget_mult"],
                "total_spend": p["total_spend"],
                "infeasible":  p["infeasible"],
                "rev_p10":     p.get("rev_p10", ""),
                "rev_p50":     p.get("rev_p50", ""),
                "rev_p90":     p.get("rev_p90", ""),
                "rel_band":    p.get("rel_band", ""),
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
    curves_rep, uncert_rep, chans, p50_curves_dict, band = load_data()
    horizon = curves_rep.get("horizon", "unknown")

    print(f"\nLoaded {len(chans)} channels from fitted_curves.json  (horizon: {horizon})")
    for c in chans:
        print(f"  {c['name']:10s}  form={c['form']:16s}  spend_1x={c['spend_1x']:>10,.0f}")

    print(f"\nBand curves (P10 = K+{Z_80}sigma pessimistic, P90 = K-{Z_80}sigma optimistic):")
    for ch, bc in band.items():
        p10c = bc["p10"]
        p90c = bc["p90"]
        if p10c.get("form") == "linear":
            print(f"  {ch:10s}  linear — P10 = P50 = P90 (no K uncertainty)")
        else:
            k_p10 = p10c.get("K", 0)
            k_p50 = p50_curves_dict[ch].get("K", 0)
            k_p90 = p90c.get("K", 0)
            print(f"  {ch:10s}  K_P50={k_p50:>10,.0f}  K_P10={k_p10:>10,.0f}  "
                  f"K_P90={k_p90:>10,.0f}")

    print(f"\nSweeping {len(BUDGET_MULTIPLES)} budget multiples: {BUDGET_MULTIPLES}")
    print(f"Channel bounds: [{LB_MULT}x, {UB_MULT}x] current spend (fixed, not scaled with budget)")
    print(f"Evaluation: P50 allocation solved by SLSQP; P10/P90 revenue = same x* on shifted curves")

    points, current_spend, current_rev, current_roas, chan_names = run_uncertainty_frontier(
        chans, p50_curves_dict, band
    )

    print_frontier_table(points, current_roas)

    unambiguous = find_unambiguous_steps(points)
    print_key_insight(unambiguous, points)

    json_path = save_json(
        points, current_spend, current_rev, current_roas,
        unambiguous, horizon
    )
    csv_path = save_csv(points, chan_names)

    print(f"  Saved -> {os.path.relpath(json_path, ROOT)}")
    print(f"  Saved -> {os.path.relpath(csv_path, ROOT)}")
