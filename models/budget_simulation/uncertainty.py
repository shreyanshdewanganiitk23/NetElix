"""
Phase 5: Uncertainty Bands + Extrapolation Guard
=================================================
Wraps three uncertainty layers around the SLSQP allocator's P50 point estimate:

1. PARAMETRIC K UNCERTAINTY (80% CI on the Hill S=1 curve):
   curve_fit returns a covariance matrix for (Vmax, K). K is the half-saturation
   spend — the primary shape parameter. Perturbing it by ±1.28σ (80% interval) gives
   P10/P90 Hill curves with the SAME Vmax (level) but different saturation onset:
     K_p10 = K + 1.28·σ_K  →  more saturation  →  less revenue (pessimistic)
     K_p90 = K − 1.28·σ_K  →  less saturation  →  more revenue (optimistic)
   Evaluating the P50-optimal allocation on P10/P50/P90 curves gives a revenue/ROAS band.

   WHY NOT USE THE DAILY QUANTILE-REGRESSION P10/P90?
   The sweep CSVs record daily P10/P90 from quantile regression. Naively summing 90
   daily P10s assumes perfect daily correlation — giving bands far wider (often 200%+)
   than the actual 90d revenue uncertainty. Parametric K uncertainty is narrower,
   statistically correct, and directly interpretable: it captures uncertainty in WHERE
   the curve saturates, not noise in individual day predictions.

2. POOLING PROPAGATION (Meta):
   Meta's K is derived from Google's via knee_ratio. We propagate:
     K_meta_p10 = (K_google + 1.28·σ_K_google) / spend_1x_google × spend_1x_meta
     K_meta_p90 = (K_google − 1.28·σ_K_google) / spend_1x_google × spend_1x_meta
   Vmax_meta stays anchored to Meta's 1x level (level is known; shape is borrowed).

3. EXTRAPOLATION GUARD:
   Flags any channel where opt_spend > EXTRAP_MULT × observed_max_sweep_spend.
   Outside the swept range the Hill curve is extrapolating — confidence degrades.

4. WIDE BAND GATE:
   If (P90−P10)/P50 > WIDE_THR → flag channel as "wide / low confidence."

READ-ONLY w.r.t. models: consumes only fitted_curves.json + allocation JSON.
No sweep CSVs needed (K_stderr is saved by fit_response_curves.py).

RUN:  python -m models.budget_simulation.uncertainty
      python -m models.budget_simulation.uncertainty --scenario target_roas
OUT:  models/budget_simulation/outputs/uncertainty_report.json
"""
from __future__ import annotations
import argparse, json, os
import warnings; warnings.filterwarnings("ignore")

ROOT    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "models", "budget_simulation", "outputs")
CURVES_FILE = os.path.join(OUT_DIR, "fitted_curves.json")

EXTRAP_MULT = 1.5   # flag if opt_spend > EXTRAP_MULT × observed max sweep spend
WIDE_THR    = 0.40  # flag band as "wide" if (P90-P10)/P50 > 40%
Z_80        = 1.28  # ±1.28σ = 80% confidence interval on K


# ─────────────────────────────────────────────────────────────────────────────
# Curve evaluation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _hill(x, Vmax, K):
    return float(Vmax * x / (K + x))

def _eval(c, x):
    if c.get("form") == "linear":
        return float(c["slope_roas"] * x)
    return _hill(x, c["Vmax"], c["K"])


# ─────────────────────────────────────────────────────────────────────────────
# Build P10/P90 curves from parametric K uncertainty
# ─────────────────────────────────────────────────────────────────────────────

def _band_curves(p50_curves: dict) -> dict:
    """
    Derive P10/P90 Hill curves by perturbing K by ±1.28σ from curve_fit covariance.
    For pooled channels, propagate Google's K uncertainty through the knee_ratio.
    Returns {"google": {"p10": {...}, "p90": {...}}, "meta": ..., "bing": ...}
    """
    band = {}
    c_google    = p50_curves.get("google", {})
    K_stderr_g  = float(c_google.get("K_stderr") or 0.0)
    spend_1x_g  = float(c_google.get("spend_1x") or 1.0)
    obs_g       = c_google.get("observed_spend_range", [0, 1e9])

    for ch, c in p50_curves.items():
        form   = c.get("form", "")
        method = c.get("method", form)

        # ── Linear channels (Bing): no saturation curve, no K → 0% band ──────
        if form == "linear":
            band[ch] = {
                "p10": dict(c, tag="linear"),
                "p90": dict(c, tag="linear"),
            }
            continue

        # ── Fitted channels (Google): perturb K directly ──────────────────────
        if method == "fitted":
            K_c      = float(c["K"])
            K_stderr = float(c.get("K_stderr") or 0.0)
            if K_stderr > 0:
                K_p10 = min(K_c + Z_80 * K_stderr, 3.0 * obs_g[1])
                K_p90 = max(K_c - Z_80 * K_stderr, obs_g[0])
                band[ch] = {
                    "p10": {**c, "K": K_p10,
                            "tag": f"K+{Z_80}σ ({K_p10:.0f})"},
                    "p90": {**c, "K": K_p90,
                            "tag": f"K-{Z_80}σ ({K_p90:.0f})"},
                }
            else:
                band[ch] = {
                    "p10": dict(c, tag="no_K_stderr"),
                    "p90": dict(c, tag="no_K_stderr"),
                }
            continue

        # ── Pooled channels (Meta): propagate Google's K uncertainty ──────────
        if method == "pooled":
            if K_stderr_g > 0 and spend_1x_g > 0:
                spend_1x_m  = float(c.get("spend_1x") or 1.0)
                K_google    = float(c_google["K"])
                K_meta_p10  = (K_google + Z_80 * K_stderr_g) / spend_1x_g * spend_1x_m
                K_meta_p90  = (K_google - Z_80 * K_stderr_g) / spend_1x_g * spend_1x_m
                band[ch] = {
                    "p10": {**c, "K": K_meta_p10,
                            "tag": f"pooled K+{Z_80}σ_google ({K_meta_p10:.0f})"},
                    "p90": {**c, "K": K_meta_p90,
                            "tag": f"pooled K-{Z_80}σ_google ({K_meta_p90:.0f})"},
                }
            else:
                band[ch] = {
                    "p10": dict(c, tag="no_pool_source"),
                    "p90": dict(c, tag="no_pool_source"),
                }
            continue

        # fallback for unknown method
        band[ch] = {
            "p10": dict(c, tag="fallback_p50"),
            "p90": dict(c, tag="fallback_p50"),
        }

    return band


# ─────────────────────────────────────────────────────────────────────────────
# Evaluate allocation under P10/P50/P90 curves
# ─────────────────────────────────────────────────────────────────────────────

def _evaluate(allocation: dict, p50_curves: dict, band: dict) -> list:
    rows = []
    for ch_row in allocation["channels"]:
        ch   = ch_row["channel"]
        x    = float(ch_row["opt_spend"])
        p50c = p50_curves.get(ch, {})
        bc   = band.get(ch, {})

        r_p50 = _eval(p50c, x)
        r_p10 = _eval(bc.get("p10") or p50c, x)
        r_p90 = _eval(bc.get("p90") or p50c, x)

        obs_range = p50c.get("observed_spend_range", [0, x])
        obs_max   = obs_range[1]
        extrap    = bool(x > EXTRAP_MULT * obs_max)
        rel_width = (r_p90 - r_p10) / max(r_p50, 1.0)
        wide      = bool(rel_width > WIDE_THR)

        rows.append({
            "channel":       ch,
            "method":        ch_row.get("method", ""),
            "opt_spend":     round(x, 0),
            "obs_max_spend": round(obs_max, 0),
            "extrap_flag":   extrap,
            "extrap_ratio":  round(x / max(obs_max, 1.0), 3),
            "rev_p10":       round(r_p10, 0),
            "rev_p50":       round(r_p50, 0),
            "rev_p90":       round(r_p90, 0),
            "band_width":    round(r_p90 - r_p10, 0),
            "rel_band":      round(rel_width, 3),
            "wide_flag":     wide,
            "p10_tag":       (bc.get("p10") or {}).get("tag", "fallback_p50"),
            "p90_tag":       (bc.get("p90") or {}).get("tag", "fallback_p50"),
        })
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def run(scenario: str = "max_response") -> dict:
    if not os.path.exists(CURVES_FILE):
        raise FileNotFoundError(
            f"{CURVES_FILE} not found — run fit_response_curves first:\n"
            f"  python -m models.budget_simulation.fit_response_curves")
    curves_rep = json.load(open(CURVES_FILE))
    horizon    = curves_rep["horizon"]
    p50_curves = {ch: c for ch, c in curves_rep["curves"].items() if c.get("status") == "ok"}

    alloc_path = os.path.join(OUT_DIR, f"allocation_{scenario}.json")
    if not os.path.exists(alloc_path):
        raise FileNotFoundError(
            f"{alloc_path} not found — run the allocator first:\n"
            f"  python -m models.budget_simulation.allocate --scenario {scenario}")
    allocation = json.load(open(alloc_path))

    band_curves = _band_curves(p50_curves)
    ch_rows     = _evaluate(allocation, p50_curves, band_curves)

    total_p10  = sum(r["rev_p10"]    for r in ch_rows)
    total_p50  = sum(r["rev_p50"]    for r in ch_rows)
    total_p90  = sum(r["rev_p90"]    for r in ch_rows)
    total_sp   = sum(r["opt_spend"]  for r in ch_rows)
    extrap_chs = [r["channel"] for r in ch_rows if r["extrap_flag"]]
    wide_chs   = [r["channel"] for r in ch_rows if r["wide_flag"]]

    report = {
        "scenario":            scenario,
        "horizon":             horizon,
        "method":              "parametric_K_uncertainty",
        "z":                   Z_80,
        "ci_level":            "80%",
        "extrap_mult":         EXTRAP_MULT,
        "wide_thr":            WIDE_THR,
        "total_opt_spend":     round(total_sp, 0),
        "total_rev_p10":       round(total_p10, 0),
        "total_rev_p50":       round(total_p50, 0),
        "total_rev_p90":       round(total_p90, 0),
        "blended_roas_p10":    round(total_p10 / max(total_sp, 1.0), 3),
        "blended_roas_p50":    round(total_p50 / max(total_sp, 1.0), 3),
        "blended_roas_p90":    round(total_p90 / max(total_sp, 1.0), 3),
        "band_width_total":    round(total_p90 - total_p10, 0),
        "rel_band_total":      round((total_p90 - total_p10) / max(total_p50, 1.0), 3),
        "extrapolated_channels": extrap_chs,
        "wide_band_channels":    wide_chs,
        "channels":              ch_rows,
    }

    out_path = os.path.join(OUT_DIR, "uncertainty_report.json")
    json.dump(report, open(out_path, "w"), indent=2)
    _print(report)
    print(f"\n  Saved → {os.path.relpath(out_path, ROOT)}")
    return report


def _print(rep):
    print(f"\n{'='*84}")
    print(f"  UNCERTAINTY BANDS (80% CI on K)  —  {rep['scenario']}  horizon {rep['horizon']}")
    print(f"  Method: parametric ±{rep['z']}σ on Hill K (curve_fit covariance) | "
          f"propagated to pooled channels")
    print(f"  Extrap flag: opt_spend > {rep['extrap_mult']}× obs_max  |  "
          f"Wide flag: rel_band > {rep['wide_thr']:.0%}")
    print(f"{'='*84}")
    print(f"  {'Channel':<9} {'opt_spend':>11} {'obs_max':>11} {'extrap':>7} "
          f"{'rev_P10':>10} {'rev_P50':>10} {'rev_P90':>10} {'rel_band':>9} {'wide':>5}")
    print(f"  {'-'*80}")
    for r in rep["channels"]:
        ext = "YES ⚠" if r["extrap_flag"] else "no"
        wid = "YES" if r["wide_flag"] else "no"
        print(f"  {r['channel']:<9} {r['opt_spend']:>11,.0f} {r['obs_max_spend']:>11,.0f} "
              f"{ext:>7} {r['rev_p10']:>10,.0f} {r['rev_p50']:>10,.0f} {r['rev_p90']:>10,.0f} "
              f"{r['rel_band']:>9.1%} {wid:>5}")
    print(f"  {'-'*80}")
    print(f"  {'TOTAL':<9} {rep['total_opt_spend']:>11,.0f} {'':>11} {'':>7} "
          f"{rep['total_rev_p10']:>10,.0f} {rep['total_rev_p50']:>10,.0f} {rep['total_rev_p90']:>10,.0f} "
          f"{rep['rel_band_total']:>9.1%}")
    print(f"\n  Blended ROAS ({rep['ci_level']} CI):  "
          f"P10={rep['blended_roas_p10']:.3f}  "
          f"P50={rep['blended_roas_p50']:.3f}  "
          f"P90={rep['blended_roas_p90']:.3f}")
    print(f"  Band (P90-P10): {rep['band_width_total']:,.0f}  "
          f"({rep['rel_band_total']:.1%} of P50 revenue)")
    if rep["extrapolated_channels"]:
        print(f"\n  ⚠ EXTRAPOLATED (spend > {rep['extrap_mult']}× obs_max): "
              f"{', '.join(rep['extrapolated_channels'])}")
    if rep["wide_band_channels"]:
        print(f"  ⚠ WIDE BAND (rel > {rep['wide_thr']:.0%}): "
              f"{', '.join(rep['wide_band_channels'])}")
    print()
    for r in rep["channels"]:
        print(f"  [{r['channel']}]  P10 via {r['p10_tag']}  |  P90 via {r['p90_tag']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Phase 5: parametric uncertainty bands on budget allocation")
    ap.add_argument("--scenario", choices=["max_response", "target_roas"], default="max_response")
    args = ap.parse_args()
    run(args.scenario)
