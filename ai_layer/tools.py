"""
ai_layer/tools.py — Typed, read-only tool registry (Phase 1).
=============================================================
The orchestrator's ONLY data path. Each tool is a plain Python function wrapping
`evidence.py` (in-process, no server, no network protocol — see the plan's
"Why no MCP server" note). Every tool returns a dict that includes an
`evidence` list of id-tagged facts, so the output guardrail can later verify
each narrative claim against its source.

Also home of `get_budget_whatif` — the deterministic "accept future media
budget inputs" capability: it evaluates the *already-fitted* response curves
(models/budget_simulation/outputs/fitted_curves.json) at a user-supplied total
budget, using the same equimarginal (waterfilling) principle as the SLSQP
allocator, in closed form. No LLM, no re-fitting, no writes.
"""
from __future__ import annotations

import json
import os
from typing import Callable

from . import evidence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CURVES_FILE = os.path.join(
    ROOT, "models", "budget_simulation", "outputs", "fitted_curves.json"
)

# Allocation bounds — mirror models/budget_simulation/allocate.py (0.5x..2.0x).
LB_MULT, UB_MULT = 0.5, 2.0


def _ev(evidence_id: str, source: str, value=None, note: str = "") -> dict:
    return {"evidence_id": evidence_id, "source": source, "value": value, "note": note}


# ---------------------------------------------------------------------------
# Budget what-if: evaluate fitted curves at a user-supplied total budget
# ---------------------------------------------------------------------------
def _load_curves() -> dict:
    with open(CURVES_FILE) as fh:
        rep = json.load(fh)
    return rep


def _hill(x: float, vmax: float, k: float) -> float:
    return vmax * x / (k + x) if x > 0 else 0.0


def _hill_marg(x: float, vmax: float, k: float) -> float:
    return vmax * k / (k + x) ** 2


def _linear(x: float, slope: float, cap: float) -> float:
    return slope * min(max(x, 0.0), cap)


def _alloc_at_lambda(lam: float, chans: list[dict]) -> list[float]:
    """Closed-form per-channel spend for shadow price lam, clipped to bounds."""
    xs = []
    for c in chans:
        lb, ub = c["lb"], c["ub"]
        if c["form"] == "hill_s1":
            # r'(x) = Vmax*K/(K+x)^2 = lam  =>  x = sqrt(Vmax*K/lam) - K
            x = (c["Vmax"] * c["K"] / lam) ** 0.5 - c["K"]
        else:  # linear: marginal = slope below cap, 0 above
            x = ub if c["slope_roas"] > lam else lb
        xs.append(min(max(x, lb), ub))
    return xs


def get_budget_whatif(total_budget: float, split: str = "optimal") -> dict:
    """
    Evaluate expected revenue at a user-supplied total budget.

    split="optimal"      : equimarginal allocation (bisection on the shadow
                           price), same principle as the SLSQP allocator.
    split="proportional" : scale every channel's current spend by the same factor.

    Bounds: each channel is kept within [0.5x, 2.0x] of its current spend —
    matching the allocator and avoiding extrapolation beyond observed data.
    """
    total_budget = float(total_budget)
    if not (total_budget > 0):
        raise ValueError("total_budget must be a positive number")
    if split not in ("optimal", "proportional"):
        raise ValueError("split must be 'optimal' or 'proportional'")

    rep = _load_curves()
    src = "models/budget_simulation/outputs/fitted_curves.json"
    chans = []
    for name, c in rep["curves"].items():
        if c.get("status") != "ok":
            continue
        s1 = float(c["spend_1x"])
        chans.append({
            "name": name, "form": c["form"], "spend_1x": s1,
            "lb": LB_MULT * s1, "ub": UB_MULT * s1,
            "Vmax": float(c.get("Vmax", 0.0)), "K": float(c.get("K", 1.0)),
            "slope_roas": float(c.get("slope_roas", 0.0)),
            "spend_cap": float(c.get("spend_cap", 0.0)),
            "method": c.get("method", "?"),
        })
    cur_total = sum(c["spend_1x"] for c in chans)
    lo_total, hi_total = sum(c["lb"] for c in chans), sum(c["ub"] for c in chans)

    clamped = False
    budget = total_budget
    if budget < lo_total or budget > hi_total:
        clamped = True
        budget = min(max(budget, lo_total), hi_total)

    if split == "proportional":
        f = budget / cur_total
        xs = [min(max(c["spend_1x"] * f, c["lb"]), c["ub"]) for c in chans]
    else:
        # Bisect the shadow price lam so allocated spend sums to the budget.
        lam_lo, lam_hi = 1e-9, 1e4  # sum(x) decreasing in lam
        for _ in range(200):
            lam = (lam_lo * lam_hi) ** 0.5
            tot = sum(_alloc_at_lambda(lam, chans))
            if tot > budget:
                lam_lo = lam
            else:
                lam_hi = lam
        xs = _alloc_at_lambda((lam_lo * lam_hi) ** 0.5, chans)
        # Bounds can leave a residual; spread it proportionally within bounds.
        resid = budget - sum(xs)
        if abs(resid) > 1e-6:
            room = [(c["ub"] - x) if resid > 0 else (x - c["lb"])
                    for c, x in zip(chans, xs)]
            tot_room = sum(room) or 1.0
            xs = [min(max(x + resid * r / tot_room, c["lb"]), c["ub"])
                  for c, x, r in zip(chans, xs, room)]

    horizon = rep.get("horizon", "90d")
    per_channel, evidence_items, total_rev = {}, [], 0.0
    for c, x in zip(chans, xs):
        if c["form"] == "hill_s1":
            r = _hill(x, c["Vmax"], c["K"])
            mroi = _hill_marg(x, c["Vmax"], c["K"])
        else:
            r = _linear(x, c["slope_roas"], c["spend_cap"])
            mroi = c["slope_roas"] if x < c["spend_cap"] else 0.0
        total_rev += r
        per_channel[c["name"]] = {
            "spend": round(x, 2),
            "current_spend": round(c["spend_1x"], 2),
            "spend_change_pct": round(100 * (x / c["spend_1x"] - 1), 1),
            "expected_revenue": round(r, 2),
            "roas": round(r / x, 3) if x > 0 else None,
            "marginal_roi": round(mroi, 3),
            "at_bound": ("lower" if abs(x - c["lb"]) < 1e-6
                         else "upper" if abs(x - c["ub"]) < 1e-6 else ""),
            "curve_method": c["method"],
        }
        evidence_items += [
            _ev(f"whatif.{c['name']}.spend", src, round(x, 2),
                f"{c['name']} spend under what-if budget"),
            _ev(f"whatif.{c['name']}.spend_change_pct", src,
                round(100 * (x / c["spend_1x"] - 1), 1),
                f"{c['name']} spend change % vs current"),
            _ev(f"whatif.{c['name']}.revenue", src, round(r, 2),
                f"{c['name']} expected revenue under what-if budget ({horizon})"),
            _ev(f"whatif.{c['name']}.marginal_roi", src, round(mroi, 3),
                f"{c['name']} marginal ROI at what-if spend"),
        ]

    blended = total_rev / budget if budget > 0 else None
    evidence_items += [
        _ev("whatif.total.budget", src, round(budget, 2), "Evaluated total budget"),
        _ev("whatif.total.revenue", src, round(total_rev, 2),
            f"Expected total revenue at what-if budget ({horizon})"),
        _ev("whatif.total.roas", src, round(blended, 3), "Blended ROAS at what-if budget"),
    ]
    return {
        "horizon": horizon,
        "split": split,
        "requested_budget": round(total_budget, 2),
        "evaluated_budget": round(budget, 2),
        "clamped_to_bounds": clamped,
        "bounds": {"min_total": round(lo_total, 2), "max_total": round(hi_total, 2),
                   "note": f"channels constrained to [{LB_MULT}x, {UB_MULT}x] of current spend"},
        "current_total_spend": round(cur_total, 2),
        "expected_total_revenue": round(total_rev, 2),
        "blended_roas": round(blended, 3) if blended else None,
        "per_channel": per_channel,
        "evidence": evidence_items,
        "source": src,
    }


# ---------------------------------------------------------------------------
# Campaign-level top-N (hierarchical top-down forecasts)
# ---------------------------------------------------------------------------
def get_campaign_level_top(channel: str, horizon: str = "90d", n: int = 5) -> dict:
    """Top-N campaigns of a channel by P50 revenue, with ROAS ranges."""
    horizon = evidence._norm_horizon(horizon)
    data = evidence._read_json(evidence.CLEVEL)
    ch = channel.strip().lower()
    if ch not in data:
        raise ValueError(f"Unknown channel {channel!r}; have {list(data)}")
    src = "models/outputs/campaign_level_forecast.json"
    rows = []
    for name, c in data[ch].items():
        h = c.get("horizons", {}).get(horizon)
        if not h:
            continue
        rows.append({
            "campaign": name,
            "campaign_type": c.get("campaign_type"),
            "p10": h.get("p10"), "p50": h.get("p50"), "p90": h.get("p90"),
            "roas_p50": h.get("roas_p50"),
            "high_cv": bool(c.get("high_cv", False)),
            "new_campaign": bool(c.get("new_campaign", False)),
        })
    rows.sort(key=lambda r: (r["p50"] or 0.0), reverse=True)
    top = rows[: max(1, int(n))]
    evidence_items = [
        _ev(f"campaign.{ch}.{r['campaign']}.revenue.p50.{horizon}", src, r["p50"],
            f"{ch}/{r['campaign']} P50 revenue ({horizon})")
        for r in top
    ]
    return {"channel": ch, "horizon": horizon, "top_campaigns": top,
            "evidence": evidence_items, "source": src}


def get_source_evidence(evidence_id: str, horizon: str = "90d") -> dict:
    """Resolve a single evidence_id back to its source fact (static evidence)."""
    idx = evidence.collect_all_evidence(horizon)
    if evidence_id not in idx:
        raise KeyError(f"Unknown evidence_id: {evidence_id!r}")
    return idx[evidence_id]


# ---------------------------------------------------------------------------
# Registry — name -> (callable, description). The orchestrator selects tools
# by classified intent; the LLM never chooses or calls tools itself.
# ---------------------------------------------------------------------------
TOOLS: dict[str, tuple[Callable, str]] = {
    "get_forecast_summary": (
        evidence.get_forecast_summary,
        "P10/P50/P90 revenue + ROAS per channel and blended, for one horizon."),
    "get_channel_performance": (
        evidence.get_channel_performance,
        "Single-channel forecast deep dive for one horizon."),
    "get_campaign_type_performance": (
        evidence.get_campaign_type_performance,
        "Campaign-type revenue/ROAS breakdown for a channel and horizon."),
    "get_campaign_level_top": (
        get_campaign_level_top,
        "Top-N campaigns of a channel by P50 revenue, with ranges."),
    "get_budget_simulation": (
        evidence.get_budget_simulation,
        "Response curves, optimal allocation, elasticities, marginal ROI."),
    "get_budget_whatif": (
        get_budget_whatif,
        "Expected revenue/ROAS at a user-supplied total budget (deterministic)."),
    "get_anomalies": (
        evidence.get_anomalies,
        "Channels currently outside their historical ROAS regime band."),
    "get_model_diagnostics": (
        evidence.get_model_diagnostics,
        "Forecast accuracy (WAPE%) per channel for one horizon."),
    "get_source_evidence": (
        get_source_evidence,
        "Resolve one evidence_id back to its source value."),
}
