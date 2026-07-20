"""
Phase 6: LLM Narrative Hook — Structured JSON for Causal Explanation
======================================================================
Synthesises everything the pipeline has computed — response curves, allocation,
uncertainty bands, extrapolation flags — into a single structured JSON object
designed to be the system-prompt payload for an LLM (Claude/GPT) that writes the
human-facing budget recommendation narrative.

WHY A SEPARATE HOOK (and not ad-hoc string formatting in allocate.py):
  The LLM needs to distinguish *what is data-identified* from *what is assumption-
  driven* (DIAGNOSIS.md, budgetresearch §4.6). Bundling that distinction into the
  JSON here — at the point where all evidence is assembled — lets the LLM produce
  a calibrated narrative (e.g. "Google's saturation is observed in the data;
  Meta's shape is borrowed from Google and should be taken as a prior") without
  hallucinating authority the data doesn't support.

OUTPUT SCHEMA (per channel):
  {
    "channel": "google",
    "elasticity_at_1x": 0.830,       # K/(K+spend) — how far into saturation
    "half_sat_spend_K": 772064,       # K: spend at which ROAS = Vmax/2·spend
    "obs_spend_range": [78874, 315495],
    "current_spend": 157747,
    "opt_spend": 167572,
    "delta_pct": +6.2,
    "opt_rev_p50": 970754,
    "opt_roas": 5.793,
    "marginal_roi": 4.760,           # r'(x*) — what an extra ₹1 earns
    "rev_band_p10_p90": [r_p10, r_p90],
    "rel_band": 0.43,                # (P90-P10)/P50: model uncertainty
    "curve_method": "fitted",        # "fitted" | "pooled" | "linear"
    "concavity": "confirmed",        # confirmed / assumed / linear
    "extrapolation_flag": false,
    "confidence": "high",            # high / medium / low (rule-based)
    "key_facts": ["..."],            # 2-4 bullet points for the LLM prompt
  }

CONFIDENCE RULES (transparent, auditable):
  high   : fitted (not pooled), R²>=0.80, no extrapolation, narrow band (<40%)
  medium : pooled OR wide band (40-80%) OR light extrapolation
  low    : extrapolation flag OR band > 80%

RUN:  python -m models.budget_simulation.llm_hook
      python -m models.budget_simulation.llm_hook --scenario target_roas
OUT:  models/budget_simulation/outputs/llm_payload.json
      (print also emits a compact system-prompt snippet for inspection)
"""
from __future__ import annotations
import argparse, json, os, textwrap
import warnings; warnings.filterwarnings("ignore")

ROOT    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "models", "budget_simulation", "outputs")

CURVES_FILE  = os.path.join(OUT_DIR, "fitted_curves.json")
UNCERT_FILE  = os.path.join(OUT_DIR, "uncertainty_report.json")


# ─────────────────────────────────────────────────────────────────────────────
# Confidence scorer
# ─────────────────────────────────────────────────────────────────────────────

def _confidence(method: str, r2: float | None, rel_band: float,
                extrap: bool, pooled: bool) -> str:
    if extrap or rel_band > 0.80:
        return "low"
    if pooled or rel_band > 0.40 or (r2 is not None and r2 < 0.80):
        return "medium"
    return "high"


# ─────────────────────────────────────────────────────────────────────────────
# Key-fact bullet generator (rule-based, deterministic)
# ─────────────────────────────────────────────────────────────────────────────

def _key_facts(ch_name: str, c: dict, alloc_row: dict,
               unc_row: dict | None) -> list[str]:
    facts = []
    method = c.get("method", "")
    form   = c.get("form", "")

    # Curve shape
    if form == "hill_s1":
        e1x = c.get("elasticity_1x", float("nan"))
        K   = c.get("K", 0)
        facts.append(
            f"At current spend, a 1% increase in {ch_name} spend yields ~{e1x:.2f}% more revenue "
            f"(elasticity={e1x:.3f}); spend is {100*(1-e1x):.0f}% into saturation."
        )
        if method == "pooled":
            facts.append(
                f"{ch_name}'s saturation curve is BORROWED from Google (sparse data; "
                f"free-fit R²={c.get('r2_freefit', float('nan')):.2f} < threshold). "
                f"Shape is an informed prior, not observed in {ch_name}'s data — treat "
                f"this allocation as directional, not precise."
            )
        else:
            r2 = c.get("r2", float("nan"))
            facts.append(
                f"{ch_name}'s curve is data-identified (R²={r2:.3f}); "
                f"saturation shape confirmed in the sweep."
            )
    elif form == "linear":
        roas = c.get("slope_roas", 0)
        facts.append(
            f"{ch_name} shows no diminishing returns in the sim (linear ROAS≈{roas:.2f}); "
            f"this is a model limitation — Bing is treated as constant-ROAS."
        )

    # Allocation direction
    d_pct = alloc_row.get("delta_pct", 0)
    mROI  = alloc_row.get("marginal_roi", None)
    pin   = alloc_row.get("bound_pinned", "")
    if pin == "lower":
        facts.append(
            f"{ch_name} is cut to its minimum (−50%). Its marginal ROI ({mROI:.2f}) is below "
            f"the shadow price — budget is better deployed elsewhere."
        )
    elif pin == "upper":
        facts.append(
            f"{ch_name} is at its maximum cap (+100%). The optimizer wants more but is "
            f"bounded by the off-support guardrail."
        )
    elif d_pct is not None:
        dir_word = "increase" if d_pct > 0 else "decrease"
        facts.append(
            f"Optimal: {dir_word} {ch_name} by {abs(d_pct):.1f}% to equalize marginal ROI "
            f"across channels (mROI={mROI:.3f} ≈ blended shadow price)."
        )

    # Uncertainty
    if unc_row:
        rel = unc_row.get("rel_band", 0)
        p10 = unc_row.get("rev_p10", 0)
        p90 = unc_row.get("rev_p90", 0)
        extrap = unc_row.get("extrap_flag", False)
        if extrap:
            facts.append(
                f"⚠ {ch_name} optimal spend ({alloc_row['opt_spend']:,.0f}) exceeds the "
                f"historical observation range. Revenue estimate is an extrapolation — "
                f"apply extra caution."
            )
        else:
            facts.append(
                f"Revenue uncertainty band: [{p10:,.0f}, {p90:,.0f}] ({rel:.0%} relative). "
                + ("Narrow — high confidence." if rel < 0.40 else
                   "Moderate width — medium confidence." if rel < 0.80 else
                   "Wide — model is uncertain here.")
            )

    return facts


# ─────────────────────────────────────────────────────────────────────────────
# Build payload
# ─────────────────────────────────────────────────────────────────────────────

def build_payload(scenario: str = "max_response") -> dict:
    if not os.path.exists(CURVES_FILE):
        raise FileNotFoundError(
            f"fitted_curves.json not found — run fit_response_curves first.")
    if not os.path.exists(UNCERT_FILE):
        raise FileNotFoundError(
            f"uncertainty_report.json not found — run uncertainty.py first:\n"
            f"  python -m models.budget_simulation.uncertainty --scenario {scenario}")

    curves_rep = json.load(open(CURVES_FILE))
    uncert_rep = json.load(open(UNCERT_FILE))
    horizon    = curves_rep["horizon"]
    alloc_path = os.path.join(OUT_DIR, f"allocation_{scenario}.json")
    if not os.path.exists(alloc_path):
        raise FileNotFoundError(
            f"{alloc_path} not found — run the allocator first.")
    alloc_rep = json.load(open(alloc_path))

    # Index by channel for O(1) lookup
    alloc_by_ch = {r["channel"]: r for r in alloc_rep["channels"]}
    unc_by_ch   = {r["channel"]: r for r in uncert_rep.get("channels", [])}

    channel_payloads = []
    for ch, c in curves_rep["curves"].items():
        if c.get("status") != "ok":
            continue
        alloc_row = alloc_by_ch.get(ch, {})
        unc_row   = unc_by_ch.get(ch, {})
        method    = c.get("method", c.get("form", ""))
        pooled    = method == "pooled"
        r2        = c.get("r2") if not pooled else c.get("r2_freefit")
        extrap    = unc_row.get("extrap_flag", False)
        rel_band  = unc_row.get("rel_band", 0.0)
        conf      = _confidence(method, r2, rel_band, extrap, pooled)

        entry = {
            "channel":              ch,
            "curve_method":         method,
            "curve_form":           c.get("form", ""),
            "concavity":            ("confirmed" if method == "fitted" else
                                     "assumed"   if method == "pooled" else
                                     "linear"),
            "elasticity_at_1x":    round(c.get("elasticity_1x", 1.0), 4),
            "half_sat_spend_K":    round(c.get("K", 0), 0) if c.get("form") == "hill_s1" else None,
            "obs_spend_range":     c.get("observed_spend_range"),
            "current_spend":       alloc_row.get("current_spend"),
            "opt_spend":           alloc_row.get("opt_spend"),
            "delta_pct":           alloc_row.get("delta_pct"),
            "opt_rev_p50":         alloc_row.get("opt_rev"),
            "opt_roas":            alloc_row.get("opt_roas"),
            "marginal_roi":        alloc_row.get("marginal_roi"),
            "bound_pinned":        alloc_row.get("bound_pinned", ""),
            "rev_band_p10":        unc_row.get("rev_p10"),
            "rev_band_p90":        unc_row.get("rev_p90"),
            "rel_band":            round(rel_band, 3),
            "extrapolation_flag":  extrap,
            "confidence":          conf,
            "key_facts":           _key_facts(ch.capitalize(), c, alloc_row, unc_row),
        }
        channel_payloads.append(entry)

    # Overall summary
    payload = {
        "scenario":           scenario,
        "horizon":            horizon,
        "total_current_spend": alloc_rep.get("current_total_spend"),
        "total_opt_spend":    alloc_rep.get("opt_total_spend"),
        "total_current_rev":  alloc_rep.get("current_total_rev"),
        "total_opt_rev_p50":  alloc_rep.get("opt_total_rev"),
        "revenue_lift_pct":   alloc_rep.get("revenue_lift_pct"),
        "current_roas":       alloc_rep.get("current_roas"),
        "opt_roas_p50":       alloc_rep.get("opt_roas"),
        "blended_roas_band":  {
            "p10": uncert_rep.get("blended_roas_p10"),
            "p50": uncert_rep.get("blended_roas_p50"),
            "p90": uncert_rep.get("blended_roas_p90"),
        },
        "total_rev_band":     {
            "p10": uncert_rep.get("total_rev_p10"),
            "p50": uncert_rep.get("total_rev_p50"),
            "p90": uncert_rep.get("total_rev_p90"),
        },
        "rel_band_total":     uncert_rep.get("rel_band_total"),
        "extrapolated_channels": uncert_rep.get("extrapolated_channels", []),
        "marginal_spread_interior": alloc_rep.get("marginal_spread_interior"),
        "equimarginal_verified": alloc_rep.get("marginal_spread_interior", 1.0) < 0.05,
        "channels": channel_payloads,
    }

    out_path = os.path.join(OUT_DIR, "llm_payload.json")
    json.dump(payload, open(out_path, "w"), indent=2)
    return payload


# ─────────────────────────────────────────────────────────────────────────────
# Print a compact system-prompt snippet (for inspection/debugging)
# ─────────────────────────────────────────────────────────────────────────────

def _print_snippet(payload: dict):
    print(f"\n{'='*80}")
    print(f"  LLM PAYLOAD SUMMARY  —  {payload['scenario']}  horizon {payload['horizon']}")
    print(f"{'='*80}")
    print(f"  Revenue: {payload['total_current_rev']:>12,.0f}  →  "
          f"[{payload['total_rev_band']['p10']:>12,.0f}, "
          f"{payload['total_rev_band']['p90']:>12,.0f}]  (lift {payload['revenue_lift_pct']:+.2f}%)")
    print(f"  ROAS band: P10={payload['blended_roas_band']['p10']:.3f}  "
          f"P50={payload['blended_roas_band']['p50']:.3f}  "
          f"P90={payload['blended_roas_band']['p90']:.3f}")
    print(f"  Equimarginal verified: {payload['equimarginal_verified']}  "
          f"(spread={payload['marginal_spread_interior']:.4f})")
    print()
    for ch in payload["channels"]:
        print(f"  ── {ch['channel'].upper()}  [{ch['confidence'].upper()} confidence, "
              f"concavity={ch['concavity']}]")
        for f in ch["key_facts"]:
            for line in textwrap.wrap(f, 72):
                print(f"     {line}")
        print()

    # Emit a compact JSON snippet suitable for pasting into a system prompt
    print(f"  ── SYSTEM PROMPT SNIPPET (paste into LLM context) ──")
    compact = {
        "budget_recommendation": {
            "scenario": payload["scenario"],
            "horizon": payload["horizon"],
            "revenue_lift_pct": payload["revenue_lift_pct"],
            "roas_band": payload["blended_roas_band"],
            "equimarginal_verified": payload["equimarginal_verified"],
            "channels": [
                {k: v for k, v in ch.items()
                 if k in ("channel","confidence","concavity","elasticity_at_1x",
                           "delta_pct","opt_roas","marginal_roi","rel_band",
                           "extrapolation_flag","key_facts")}
                for ch in payload["channels"]
            ]
        }
    }
    snippet = json.dumps(compact, indent=2)
    # print first 40 lines of snippet so it's readable without flooding
    lines = snippet.split("\n")
    for ln in lines[:60]:
        print(f"  {ln}")
    if len(lines) > 60:
        print(f"  ... ({len(lines)-60} more lines) — see llm_payload.json for full object")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 6: build LLM narrative payload")
    ap.add_argument("--scenario", choices=["max_response", "target_roas"], default="max_response")
    args = ap.parse_args()
    payload = build_payload(args.scenario)
    _print_snippet(payload)
    print(f"\n  Full payload saved → {os.path.relpath(os.path.join(OUT_DIR, 'llm_payload.json'), ROOT)}")
