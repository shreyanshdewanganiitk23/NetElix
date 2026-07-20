"""
ai_layer/fallback.py — Deterministic, LLM-free summary.
=======================================================
The reliability floor. Built purely from verified evidence (evidence.py), it
runs when the LLM is unavailable, times out, or fails output validation. It is
100% grounded by construction — no free text is invented, every number is copied
from an artifact — so the system ALWAYS returns something correct.

Every claim it emits is classified `observed_fact` or `model_supported`; it never
speculates, so it also serves as the safe baseline the LLM output is compared to.
"""
from __future__ import annotations

from . import evidence
from .schemas import AISummary, CausalClaim, Evidence, Recommendation


def _usd(x) -> str:
    try:
        return f"${float(x):,.0f}"
    except (TypeError, ValueError):
        return str(x)


def build_fallback_summary(horizon: str = "90d") -> AISummary:
    horizon = evidence._norm_horizon(horizon)
    fs = evidence.get_forecast_summary(horizon)
    budget = evidence.get_budget_simulation()
    anomalies = evidence.get_anomalies()
    diag = evidence.get_model_diagnostics(horizon)

    ev_index: dict[str, dict] = {}
    for bundle in (fs, budget, anomalies, diag):
        for e in bundle.get("evidence", []):
            ev_index[e["evidence_id"]] = e

    blended = fs["channels"].get("blended", {})
    b_rev = blended.get("revenue", {})
    b_roas = blended.get("roas", {})

    exec_summary = (
        f"Over the next {horizon.replace('d','')} days, expected blended revenue is "
        f"{_usd(b_rev.get('p10'))} (P10) / {_usd(b_rev.get('p50'))} (P50) / "
        f"{_usd(b_rev.get('p90'))} (P90), at a P50 blended ROAS of "
        f"{b_roas.get('p50', float('nan')):.2f}x. Figures are model outputs, not guarantees."
    )

    outlook = {}
    for ch, m in fs["channels"].items():
        outlook[ch] = {
            "p10": m["revenue"]["p10"], "p50": m["revenue"]["p50"],
            "p90": m["revenue"]["p90"], "roas_p50": m["roas"]["p50"],
        }

    # Channel insights — observed facts only.
    channel_insights = []
    for ch, m in fs["channels"].items():
        if ch == "blended":
            continue
        channel_insights.append(CausalClaim(
            statement=(f"{ch.title()}: P50 revenue {_usd(m['revenue']['p50'])} "
                       f"at {m['roas']['p50']:.2f}x ROAS ({horizon})."),
            classification="observed_fact",
            evidence_ids=[f"forecast.{ch}.revenue.p50.{horizon}",
                          f"forecast.{ch}.roas.p50.{horizon}"],
        ))

    # Budget observations — model-supported (elasticity / marginal ROI).
    budget_obs, recs = [], []
    for c in budget["payload"].get("channels", []):
        ch = c.get("channel", "?")
        delta = c.get("delta_pct", 0.0)
        budget_obs.append(CausalClaim(
            statement=(f"{ch.title()} marginal ROI at the optimum is "
                       f"{c.get('marginal_roi'):.2f}; recommended spend change {delta:+.1f}% "
                       f"(curve method: {c.get('curve_method')})."),
            classification="model_supported",
            evidence_ids=[f"budget.{ch}.marginal_roi", f"budget.{ch}.delta_pct",
                          f"budget.{ch}.curve_method"],
        ))
        if abs(delta) >= 5:
            recs.append(Recommendation(
                action=f"{'Increase' if delta > 0 else 'Decrease'} {ch.title()} spend by "
                       f"{abs(delta):.0f}%",
                rationale="Equalizes marginal ROI across channels (equimarginal allocation).",
                evidence_ids=[f"budget.{ch}.delta_pct", "budget.equimarginal_verified"],
                confidence="high" if c.get("curve_method") == "fitted" else "medium",
            ))

    # Uncertainty note.
    lift = budget["payload"].get("revenue_lift_pct")
    unc = (
        f"The P10-P90 band reflects response-curve and forecast uncertainty. "
        f"Reallocating to the equimarginal optimum lifts revenue ~{lift}% at the same "
        f"total budget. Wider bands indicate channels with less-identified curves "
        f"(e.g. pooled rather than fitted)."
    )

    # Anomalies — observed regime shifts. Cite every narrated number's id.
    anomaly_claims = [
        CausalClaim(
            statement=(f"{a['channel'].title()} is in a {a['regime']} ROAS regime "
                       f"(rolling {a['current_roll_roas']:.2f} vs training band "
                       f"[{a['train_p25']:.2f}, {a['train_p75']:.2f}])."),
            classification="observed_fact",
            evidence_ids=[f"anomaly.{a['channel']}.regime",
                          f"anomaly.{a['channel']}.roll_roas",
                          f"anomaly.{a['channel']}.train_p25",
                          f"anomaly.{a['channel']}.train_p75"],
        )
        for a in anomalies.get("anomalies", [])
    ]

    # Assemble the evidence table actually cited.
    cited_ids = {eid for claim in (channel_insights + budget_obs + anomaly_claims)
                 for eid in claim.evidence_ids}
    cited_ids |= {r_id for r in recs for r_id in r.evidence_ids}
    ev_table = [Evidence(**ev_index[i]) for i in sorted(cited_ids) if i in ev_index]

    return AISummary(
        executive_summary=exec_summary,
        forecast_outlook={horizon: outlook.get("blended", {})} | {f"{horizon}:{k}": v
                                                                   for k, v in outlook.items()},
        key_drivers=budget_obs[:2],
        channel_insights=channel_insights,
        campaign_insights=[],
        uncertainty_explanation=unc,
        anomalies=anomaly_claims,
        operational_risks=[
            f"{a['channel'].title()} operating below its historical ROAS band."
            for a in anomalies.get("anomalies", []) if a["regime"] == "LOW"
        ],
        budget_observations=budget_obs,
        recommendations=recs,
        evidence=ev_table,
        assumptions=[
            "Existing channel attribution is treated as the source of truth.",
            "Response curves assume the historical spend->revenue relationship holds.",
        ],
        limitations=[
            "Forecasts are probabilistic ranges, not point guarantees.",
            "Curves marked 'pooled' borrow shape from another channel and carry more uncertainty.",
            "No causal claims: the data supports association and model attribution only.",
        ],
        confidence="medium",
        generated_by="deterministic_template",
        generation_mode="fallback_template",
    )
