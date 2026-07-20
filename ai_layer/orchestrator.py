"""
ai_layer/orchestrator.py — Deterministic pipeline (Phase 2).
============================================================
The fixed request lifecycle:

  intent -> input_guards -> retrieve (typed tools) -> validate_evidence
        -> explain -> generate (LLM) -> output_guards -> judge (advisory)
        -> finalize                (any hard failure) -> fallback

Control flow is code-owned, never model-owned: the LLM only narrates. Nodes are
plain functions over a shared state dict. If `langgraph` is installed the same
nodes are wired into a StateGraph (conditional fallback edges included); if it
isn't, a sequential runner executes the identical logic — so the pipeline runs
on a bare Python environment and upgrades in place when langgraph is added.

Keyless operation: with no API key configured, `generate` raises, the pipeline
takes the fallback edge, and the user still gets a fully-grounded deterministic
summary. Dropping keys into ai_layer/.env activates LLM narration untouched.
"""
from __future__ import annotations

import json
from typing import Any, TypedDict

from . import audit, evidence, explainability, metrics, prompts, tools
from .fallback import build_fallback_summary
from .gateway import GatewayError, generate_structured, provider_tag
from .guardrails import input_guards, output_guards
from .schemas import AISummary, CausalClaim, JudgeVerdict, Recommendation

INTENTS = ("forecast_summary", "budget_whatif", "anomaly_explain", "channel_deepdive")

# Which tools each intent retrieves (the LLM never picks tools).
_INTENT_TOOLS: dict[str, list[str]] = {
    "forecast_summary": ["get_forecast_summary", "get_budget_simulation",
                         "get_anomalies", "get_model_diagnostics"],
    "budget_whatif": ["get_forecast_summary", "get_budget_simulation",
                      "get_budget_whatif"],
    "anomaly_explain": ["get_forecast_summary", "get_anomalies",
                        "get_model_diagnostics"],
    "channel_deepdive": ["get_channel_performance", "get_campaign_type_performance",
                         "get_campaign_level_top", "get_budget_simulation"],
}

_INTENT_KEYWORDS = {
    "budget_whatif": ("budget", "spend", "what if", "whatif", "allocate",
                      "allocation", "invest"),
    "anomaly_explain": ("anomal", "drop", "spike", "weird", "unusual", "wrong",
                        "regime", "underperform"),
    "channel_deepdive": ("channel", "campaign", "google", "meta", "bing",
                         "deep dive", "breakdown"),
}


class PipelineState(TypedDict, total=False):
    # request
    question: str
    horizon: str
    budget: float | None
    channel: str | None
    use_llm: bool
    judge_enabled: bool
    # working
    intent: str
    bundles: list[dict]
    evidence_index: dict[str, dict]
    context: dict
    summary: AISummary
    judge: dict | None
    failure_reason: str
    # bookkeeping
    event: Any


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def node_intent(state: PipelineState) -> PipelineState:
    q = (state.get("question") or "").lower()
    intent = "forecast_summary"
    if state.get("budget") is not None:
        intent = "budget_whatif"
    else:
        for name, kws in _INTENT_KEYWORDS.items():
            if any(k in q for k in kws):
                intent = name
                break
    # channel_deepdive needs a channel; default to the one mentioned, else google
    if intent == "channel_deepdive" and not state.get("channel"):
        for ch in ("google", "meta", "bing"):
            if ch in q:
                state["channel"] = ch
                break
        else:
            state["channel"] = "google"
    state["intent"] = intent
    state["event"].data["intent"] = intent
    return state


def node_input_guards(state: PipelineState) -> PipelineState:
    ev = state["event"]
    rep = input_guards.validate_params(
        horizon=state.get("horizon"), budget=state.get("budget"),
        channel=state.get("channel"),
    )
    for d in rep.decisions:
        ev.guardrail(d["guardrail"], d["decision"], d["detail"])
    if not rep.ok:
        state["failure_reason"] = f"input rejected: {rep.rejected_reason}"
        return state
    srep, cleaned = input_guards.scan_text(state.get("question", ""), "question")
    for d in srep.decisions:
        ev.guardrail(d["guardrail"], d["decision"], d["detail"])
    if srep.injections_found:
        metrics.incr("injections_blocked", srep.injections_found)
    if not srep.ok:
        state["failure_reason"] = f"input rejected: {srep.rejected_reason}"
        return state
    state["question"] = cleaned
    return state


def node_retrieve(state: PipelineState) -> PipelineState:
    ev = state["event"]
    bundles, index = [], {}
    for name in _INTENT_TOOLS[state["intent"]]:
        fn, _desc = tools.TOOLS[name]
        if name == "get_budget_whatif" and state.get("budget") is None:
            continue  # whatif intent reached by keywords alone — no budget given
        try:
            if name == "get_budget_whatif":
                out = fn(state["budget"])
            elif name in ("get_channel_performance", "get_campaign_type_performance"):
                out = fn(state["channel"], state["horizon"])
            elif name == "get_campaign_level_top":
                out = fn(state["channel"], state["horizon"], 5)
            elif name in ("get_forecast_summary", "get_model_diagnostics"):
                out = fn(state["horizon"])
            else:
                out = fn()
        except Exception as e:
            ev.failure("tool_error", f"{name}: {e}")
            continue
        ev.tool(name)
        bundles.append(out)
        for item in out.get("evidence", []):
            index[item["evidence_id"]] = item
    state["bundles"] = bundles
    state["evidence_index"] = index
    if not index:
        state["failure_reason"] = "no evidence retrieved"
    return state


def node_validate_evidence(state: PipelineState) -> PipelineState:
    problems = output_guards.validate_evidence_bundles(state["bundles"])
    for p in problems:
        state["event"].failure("evidence_sanity", p)
    # Evidence problems are recorded but only fatal if everything is broken.
    if problems and len(problems) >= len(state["bundles"]) * 3:
        state["failure_reason"] = "evidence failed sanity checks"
    return state


def node_explain(state: PipelineState) -> PipelineState:
    try:
        ex = explainability.assemble_explanations()
    except Exception as e:
        state["event"].failure("explainability", str(e))
        ex = {"sections": {}, "evidence": []}
    for item in ex.get("evidence", []):
        state["evidence_index"][item["evidence_id"]] = item
    ctx = {"explanations": ex.get("sections", {})}
    if state.get("budget") is not None:
        wb = next((b for b in state["bundles"] if "per_channel" in b), None)
        if wb:
            ctx["whatif"] = {k: wb[k] for k in
                             ("requested_budget", "evaluated_budget",
                              "clamped_to_bounds", "expected_total_revenue",
                              "blended_roas", "per_channel") if k in wb}
    state["context"] = ctx
    return state


def node_generate(state: PipelineState) -> PipelineState:
    if not state.get("use_llm", True):
        state["failure_reason"] = "llm disabled (--no-llm)"
        return state
    user_prompt = prompts.build_user_prompt(
        state["intent"], state["horizon"], state["evidence_index"],
        context=state.get("context"), question=state.get("question", ""),
    )
    try:
        summary = generate_structured(prompts.SYSTEM_PROMPT, user_prompt, AISummary)
        metrics.incr("llm_generations_ok")
    except GatewayError as e:
        metrics.incr("llm_generations_failed")
        state["event"].failure("llm_generation", str(e))
        state["failure_reason"] = f"llm generation failed: {e}"
        return state
    summary.generated_by = provider_tag()
    summary.generation_mode = "llm"
    state["summary"] = summary
    return state


def node_output_guards(state: PipelineState) -> PipelineState:
    ev = state["event"]
    cleaned, rep = output_guards.enforce(state["summary"], state["evidence_index"])
    metrics.incr("numeric_violations", rep.numeric_violations)
    metrics.incr("evidence_violations", rep.evidence_violations)
    metrics.incr("causal_downgrades", rep.causal_downgrades)
    metrics.incr("claims_dropped", rep.claims_dropped)
    for d in rep.details:
        ev.guardrail("output_validation", "flag", d)
    if rep.hard_fail:
        state["failure_reason"] = "output failed validation (hard)"
        return state
    _attach_whatif_facts(state, cleaned)
    state["summary"] = cleaned
    ev.data["evidence_ids_used"] = sorted(
        {i for e in cleaned.evidence for i in [e.evidence_id]}
    )
    return state


def _attach_whatif_facts(state: PipelineState, summary: AISummary) -> None:
    """System facts about a what-if run are attached deterministically — the
    headline evidence must always be in the table, and a clamped budget must
    always be disclosed, regardless of what the LLM chose to cite."""
    wb = next((b for b in state.get("bundles", []) if "per_channel" in b), None)
    if not wb:
        return
    from .schemas import Evidence
    have = {e.evidence_id for e in summary.evidence}
    for eid, item in state["evidence_index"].items():
        if eid.startswith("whatif.") and eid not in have:
            summary.evidence.append(Evidence(**item))
    if wb.get("clamped_to_bounds"):
        summary.limitations.append(
            f"Requested budget ${wb['requested_budget']:,.0f} was outside the "
            f"supported range and was evaluated at ${wb['evaluated_budget']:,.0f} "
            f"({wb['bounds']['note']})."
        )


def node_judge(state: PipelineState) -> PipelineState:
    if not state.get("judge_enabled", True) or not state.get("use_llm", True):
        return state
    try:
        verdict = generate_structured(
            prompts.JUDGE_SYSTEM_PROMPT,
            prompts.build_judge_prompt(
                state["evidence_index"],
                state["summary"].model_dump_json(),
            ),
            JudgeVerdict,
        )
        state["judge"] = verdict.model_dump()
        if not verdict.grounded or verdict.score < 6:
            metrics.incr("judge_flags")
            state["event"].guardrail("llm_judge", "flag",
                                     "; ".join(verdict.issues)[:280])
            # Advisory only: surface as a limitation, never block.
            state["summary"].limitations.append(
                "Automated judge flagged possible grounding issues: "
                + "; ".join(verdict.issues[:3])
            )
    except GatewayError as e:
        state["event"].failure("llm_judge", str(e))  # advisory — ignore failure
    return state


def node_fallback(state: PipelineState) -> PipelineState:
    metrics.incr("fallbacks_total")
    summary = build_fallback_summary(state["horizon"])
    # For budget what-ifs, enrich the deterministic summary with whatif facts.
    wb = next((b for b in state.get("bundles", []) if "per_channel" in b), None)
    if wb:
        summary.budget_observations.append(CausalClaim(
            statement=(f"At a total budget of ${wb['evaluated_budget']:,.0f}, the "
                       f"fitted response curves imply expected revenue of "
                       f"${wb['expected_total_revenue']:,.0f} "
                       f"(blended ROAS {wb['blended_roas']:.2f}x)."),
            classification="model_supported",
            evidence_ids=["whatif.total.budget", "whatif.total.revenue",
                          "whatif.total.roas"],
        ))
        for ch, m in wb["per_channel"].items():
            summary.budget_observations.append(CausalClaim(
                statement=(f"{ch.title()}: spend ${m['spend']:,.0f} "
                           f"({m['spend_change_pct']:+.1f}% vs current), expected "
                           f"revenue ${m['expected_revenue']:,.0f}."),
                classification="model_supported",
                evidence_ids=[f"whatif.{ch}.spend",
                              f"whatif.{ch}.spend_change_pct",
                              f"whatif.{ch}.revenue"],
            ))
        if wb.get("clamped_to_bounds"):
            summary.limitations.append(
                f"Requested budget ${wb['requested_budget']:,.0f} was outside the "
                f"supported range and was evaluated at ${wb['evaluated_budget']:,.0f} "
                f"({wb['bounds']['note']})."
            )
        from .schemas import Evidence
        idx = state.get("evidence_index", {})
        have = {e.evidence_id for e in summary.evidence}
        for eid, item in idx.items():
            if eid.startswith("whatif.") and eid not in have:
                summary.evidence.append(Evidence(**item))
    if state.get("failure_reason"):
        summary.limitations.append(
            f"Deterministic summary served ({state['failure_reason']})."
        )
    state["summary"] = summary
    return state


# ---------------------------------------------------------------------------
# Runners: LangGraph if available, identical sequential logic otherwise
# ---------------------------------------------------------------------------
_SEQUENCE = [
    ("intent", node_intent),
    ("input_guards", node_input_guards),
    ("retrieve", node_retrieve),
    ("validate_evidence", node_validate_evidence),
    ("explain", node_explain),
    ("generate", node_generate),
    ("output_guards", node_output_guards),
    ("judge", node_judge),
]


def _run_sequential(state: PipelineState) -> PipelineState:
    for _name, fn in _SEQUENCE:
        state = fn(state)
        if state.get("failure_reason"):
            return node_fallback(state)
    return state


def _build_langgraph():
    from langgraph.graph import END, StateGraph

    g = StateGraph(PipelineState)
    for name, fn in _SEQUENCE:
        g.add_node(name, fn)
    g.add_node("fallback", node_fallback)
    g.set_entry_point("intent")

    def _route_after(name_next: str):
        def router(state: PipelineState) -> str:
            return "fallback" if state.get("failure_reason") else name_next
        return router

    order = [n for n, _ in _SEQUENCE]
    for i, name in enumerate(order):
        nxt = order[i + 1] if i + 1 < len(order) else END
        if nxt is END:
            g.add_edge(name, END)
        else:
            g.add_conditional_edges(name, _route_after(nxt),
                                    {nxt: nxt, "fallback": "fallback"})
    g.add_edge("fallback", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def run(question: str = "", horizon: str = "90d", budget: float | None = None,
        channel: str | None = None, use_llm: bool = True,
        judge_enabled: bool = True) -> dict:
    """
    Execute the full pipeline. Returns
      {summary: AISummary-dict, mode, intent, judge, audit_event}.
    Never raises for pipeline-level failures — the fallback guarantees output.
    """
    metrics.incr("requests_total")
    event = audit.AuditEvent(horizon=horizon)
    state: PipelineState = {
        "question": question or "", "horizon": horizon, "budget": budget,
        "channel": channel, "use_llm": use_llm, "judge_enabled": judge_enabled,
        "event": event, "bundles": [], "evidence_index": {}, "judge": None,
        "failure_reason": "",
    }
    try:
        try:
            app = _build_langgraph()
            state = app.invoke(state)
        except ImportError:
            state = _run_sequential(state)
        if "summary" not in state or state["summary"] is None:
            state = node_fallback(state)
        summary: AISummary = state["summary"]
        status = "ok" if not state.get("failure_reason") else "ok_fallback"
        rec = event.finish(status, generation_mode=summary.generation_mode)
        metrics.sample_latency(rec["latency_ms"])
        return {
            "summary": summary.model_dump(),
            "mode": summary.generation_mode,
            "intent": state.get("intent", ""),
            "judge": state.get("judge"),
            "audit_event": rec,
        }
    except Exception as e:  # true last-resort: even bugs must not lose the request
        event.failure("pipeline_crash", str(e))
        try:
            summary = build_fallback_summary(horizon)
        except Exception:
            raise  # artifacts missing — nothing sane to return
        metrics.incr("fallbacks_total")
        rec = event.finish("crash_fallback", generation_mode="fallback_template")
        return {"summary": summary.model_dump(), "mode": "fallback_template",
                "intent": state.get("intent", ""), "judge": None,
                "audit_event": rec}
