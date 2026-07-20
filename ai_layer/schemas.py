"""
ai_layer/schemas.py — Pydantic contract for every AI-generated summary.
========================================================================
The LLM's output is untrusted until it validates against these models. The
guardrail layer (Part 7) then verifies that every number traces to an
`evidence_id` and that no claim overstates causality.

CLAIM CLASSIFICATION (epistemic strength, strongest -> weakest):
  observed_fact         : a number/state read directly from an artifact
  model_supported       : attribution from a model (SHAP, elasticity, quantile)
  historical_association: correlation / co-movement in past data
  business_hypothesis   : plausible domain reasoning, explicitly hedged
  unsupported           : REJECTED by the output guardrail — never shipped
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Classification = Literal[
    "observed_fact",
    "model_supported",
    "historical_association",
    "business_hypothesis",
    "unsupported",
]
Confidence = Literal["high", "medium", "low"]


class Evidence(BaseModel):
    """One traceable fact. `evidence_id` is the join key claims cite."""
    evidence_id: str = Field(..., description="Stable id, e.g. 'forecast.blended.p50.90d'")
    source: str = Field(..., description="Artifact path or MCP tool that produced it")
    value: Optional[float | str] = Field(None, description="The numeric/text value, if scalar")
    note: str = Field("", description="Short human-readable label")


class CausalClaim(BaseModel):
    statement: str
    classification: Classification
    evidence_ids: list[str] = Field(default_factory=list)


class Recommendation(BaseModel):
    action: str
    rationale: str
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: Confidence = "medium"


class AISummary(BaseModel):
    executive_summary: str
    forecast_outlook: dict = Field(
        default_factory=dict,
        description="{horizon: {p10,p50,p90,blended_roas}} — numbers copied from evidence",
    )
    key_drivers: list[CausalClaim] = Field(default_factory=list)
    channel_insights: list[CausalClaim] = Field(default_factory=list)
    campaign_insights: list[CausalClaim] = Field(default_factory=list)
    uncertainty_explanation: str = ""
    anomalies: list[CausalClaim] = Field(default_factory=list)
    operational_risks: list[str] = Field(default_factory=list)
    budget_observations: list[CausalClaim] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    confidence: Confidence = "medium"

    # Provenance stamped by the orchestrator (not by the LLM).
    generated_by: str = Field("", description="provider:model")
    generation_mode: Literal["llm", "fallback_template"] = "llm"


class JudgeVerdict(BaseModel):
    """Advisory verdict from the LLM-as-judge pass. Never overrides a validator."""
    grounded: bool = True
    score: int = Field(10, ge=0, le=10)
    issues: list[str] = Field(default_factory=list)


# JSON schema handed to the model in the system prompt. Kept as a plain dict so
# it works with any OpenAI-compatible provider (no provider-native schema needed).
def summary_json_hint() -> dict:
    return AISummary.model_json_schema()
