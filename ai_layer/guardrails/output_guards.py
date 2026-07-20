"""
ai_layer/guardrails/output_guards.py — Post-LLM validation (Phase 2).
=====================================================================
LLM output is untrusted until it passes three deterministic validators. These
are AUTHORITATIVE — the advisory LLM-as-judge can only add flags, never
override a validator decision.

1. Numeric validator   — every number in a claim must match a value of its
                         cited evidence (within tolerance, tolerant of $ , %
                         k/M suffixes and rounding). An unmatched number means
                         the model invented a figure → claim is dropped.
2. Evidence validator  — observed_fact / model_supported / historical_association
                         claims must cite ≥1 resolvable evidence_id.
                         business_hypothesis may be evidence-free but is hedged.
                         unsupported claims are always dropped.
3. Causal linter       — causal verbs ("caused", "drove", "because of"...) are
                         only allowed on observed_fact / model_supported claims
                         WITH evidence; otherwise the claim is downgraded to
                         business_hypothesis and prefixed with hedging language.

Plus bundle-level sanity checks on the evidence itself (P10<=P50<=P90, ROAS>=0)
run BEFORE the LLM is even called.

enforce() returns (cleaned_summary, ValidationReport); the orchestrator falls
back to the deterministic template if hard_fail is set.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..schemas import AISummary, CausalClaim

# ---------------------------------------------------------------------------
# Tolerances & whitelists
# ---------------------------------------------------------------------------
REL_TOL = 0.015      # 1.5% relative tolerance (covers "$1.04M" for 1,042,146)
ABS_TOL = 0.55       # absolute tolerance for small rounded numbers (6.2 vs 6.24)

# Numbers that legitimately appear without evidence: horizons, percentile names,
# rhetorical "1%"-style phrasing, week/window lengths, and count-ish small ints.
_WHITELIST = {1, 2, 3, 4, 5, 7, 10, 25, 28, 30, 50, 60, 75, 90, 100,
              0.5, 1.0, 2.0, 2025, 2026}

# number token: optional $, digits with commas/decimals, optional k/M/%/x suffix
_NUM_RE = re.compile(
    r"[$]?\s*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(k|K|m|M|%|x|X)?"
)

_CAUSAL_RES = [re.compile(p, re.IGNORECASE) for p in (
    r"\bcaus(?:e[sd]?|ing)\b",
    r"\bdr(?:ove|ives?|iven)\b",
    r"\bbecause\s+of\b",
    r"\bdue\s+to\b",
    r"\bled\s+to\b|\bleads?\s+to\b",
    r"\bresult(?:ed|s)?\s+in\b",
    r"\bas\s+a\s+result\s+of\b",
    r"\bproves?\b|\bconfirm(?:s|ed)\s+that\b",
)]

_STRONG_CLASSES = {"observed_fact", "model_supported"}
_EVIDENCE_REQUIRED = {"observed_fact", "model_supported", "historical_association"}


@dataclass
class ValidationReport:
    numeric_violations: int = 0
    evidence_violations: int = 0
    causal_downgrades: int = 0
    claims_dropped: int = 0
    details: list[str] = field(default_factory=list)
    hard_fail: bool = False

    def note(self, msg: str) -> None:
        self.details.append(msg[:300])


# ---------------------------------------------------------------------------
# Bundle-level sanity checks (run on EVIDENCE, before the LLM)
# ---------------------------------------------------------------------------
def validate_evidence_bundles(bundles: list[dict]) -> list[str]:
    """Impossible-value checks on retrieved evidence. Returns problem list."""
    problems: list[str] = []
    for b in bundles:
        for ch, m in (b.get("channels") or {}).items():
            rev, roas = m.get("revenue", {}), m.get("roas", {})
            for name, q in (("revenue", rev), ("roas", roas)):
                p10, p50, p90 = q.get("p10"), q.get("p50"), q.get("p90")
                if None not in (p10, p50, p90) and not (p10 <= p50 <= p90):
                    problems.append(f"{ch}.{name}: P-order violated ({p10},{p50},{p90})")
                if any(v is not None and v < 0 for v in (p10, p50, p90)):
                    problems.append(f"{ch}.{name}: negative value")
        pc = b.get("per_channel") or {}
        for ch, m in pc.items():
            if m.get("roas") is not None and m["roas"] < 0:
                problems.append(f"whatif.{ch}: negative ROAS")
    return problems


# ---------------------------------------------------------------------------
# Numeric matching helpers
# ---------------------------------------------------------------------------
def _parse_token(num: str, suffix: str) -> float:
    v = float(num.replace(",", ""))
    if suffix in ("k", "K"):
        v *= 1_000
    elif suffix in ("m", "M"):
        v *= 1_000_000
    return v


def _matches(v: float, target: float) -> bool:
    if target == 0:
        return abs(v) <= ABS_TOL
    return abs(v - target) <= ABS_TOL or abs(v - target) / abs(target) <= REL_TOL


def _claim_numbers(text: str) -> list[float]:
    return [_parse_token(n, s or "") for n, s in _NUM_RE.findall(text)]


def _candidate_values(evidence_values: list) -> list[float]:
    out = []
    for v in evidence_values:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        out += [f, abs(f), round(f), round(f, 1), round(f, 2)]
    return out


# ---------------------------------------------------------------------------
# The main enforcement pass
# ---------------------------------------------------------------------------
def enforce(summary: AISummary, evidence_index: dict[str, dict],
            max_drop_ratio: float = 0.5) -> tuple[AISummary, ValidationReport]:
    """
    Validate and clean every claim in the summary. Claims failing a validator
    are dropped or downgraded (never silently altered numbers). If more than
    `max_drop_ratio` of claims are dropped, hard_fail is set and the caller
    should use the deterministic fallback instead.
    """
    rep = ValidationReport()
    total_claims = 0

    def _clean_list(claims: list[CausalClaim]) -> list[CausalClaim]:
        nonlocal total_claims
        kept = []
        for c in claims:
            total_claims += 1
            out = _validate_claim(c, evidence_index, rep)
            if out is not None:
                kept.append(out)
        return kept

    cleaned = summary.model_copy(deep=True)
    cleaned.key_drivers = _clean_list(cleaned.key_drivers)
    cleaned.channel_insights = _clean_list(cleaned.channel_insights)
    cleaned.campaign_insights = _clean_list(cleaned.campaign_insights)
    cleaned.anomalies = _clean_list(cleaned.anomalies)
    cleaned.budget_observations = _clean_list(cleaned.budget_observations)

    # Recommendations: require resolvable evidence too.
    kept_recs = []
    for r in cleaned.recommendations:
        total_claims += 1
        ids = [i for i in r.evidence_ids if i in evidence_index]
        if not ids:
            rep.evidence_violations += 1
            rep.claims_dropped += 1
            rep.note(f"recommendation dropped (no evidence): {r.action[:80]}")
            continue
        r.evidence_ids = ids
        kept_recs.append(r)
    cleaned.recommendations = kept_recs

    # Free-text sections: numeric check only (no evidence_ids attached).
    for name in ("executive_summary", "uncertainty_explanation"):
        text = getattr(cleaned, name)
        bad = _unmatched_numbers(text, list(evidence_index.values()))
        if bad:
            rep.numeric_violations += len(bad)
            rep.note(f"{name}: unverifiable numbers {bad[:5]}")

    # Rebuild the evidence table from what is actually cited.
    cited = {i for c in (cleaned.key_drivers + cleaned.channel_insights +
                         cleaned.campaign_insights + cleaned.anomalies +
                         cleaned.budget_observations)
             for i in c.evidence_ids}
    cited |= {i for r in cleaned.recommendations for i in r.evidence_ids}
    from ..schemas import Evidence
    cleaned.evidence = [Evidence(**evidence_index[i]) for i in sorted(cited)
                        if i in evidence_index]

    dropped_ratio = rep.claims_dropped / total_claims if total_claims else 0.0
    if total_claims == 0 or dropped_ratio > max_drop_ratio:
        rep.hard_fail = True
        rep.note(f"hard fail: {rep.claims_dropped}/{total_claims} claims dropped")
    # Unverifiable numbers in the executive summary are a hard fail too — that's
    # the most-read text in the output.
    if any(d.startswith("executive_summary:") for d in rep.details):
        rep.hard_fail = True
    return cleaned, rep


def _validate_claim(c: CausalClaim, evidence_index: dict[str, dict],
                    rep: ValidationReport) -> CausalClaim | None:
    # unsupported claims never ship.
    if c.classification == "unsupported":
        rep.claims_dropped += 1
        rep.note(f"dropped unsupported claim: {c.statement[:80]}")
        return None

    # Resolve evidence ids; drop unresolvable ones.
    ids = [i for i in c.evidence_ids if i in evidence_index]
    if len(ids) != len(c.evidence_ids):
        rep.note(f"claim cited {len(c.evidence_ids) - len(ids)} unknown id(s): "
                 f"{c.statement[:60]}")
    c = c.model_copy(update={"evidence_ids": ids})

    # Evidence-presence rule.
    if c.classification in _EVIDENCE_REQUIRED and not ids:
        rep.evidence_violations += 1
        rep.claims_dropped += 1
        rep.note(f"dropped uncited {c.classification} claim: {c.statement[:80]}")
        return None

    # Causal-language linter.
    has_causal = any(rx.search(c.statement) for rx in _CAUSAL_RES)
    if has_causal and (c.classification not in _STRONG_CLASSES or not ids):
        rep.causal_downgrades += 1
        c = c.model_copy(update={
            "classification": "business_hypothesis",
            "statement": "Possible association (not verified as causal): " + c.statement,
        })

    # Numeric validator against THIS claim's cited evidence.
    cited_values = [evidence_index[i].get("value") for i in ids]
    bad = _unmatched_numbers(c.statement, [{"value": v} for v in cited_values])
    if bad:
        rep.numeric_violations += len(bad)
        rep.claims_dropped += 1
        rep.note(f"dropped claim with unverifiable numbers {bad[:4]}: "
                 f"{c.statement[:80]}")
        return None
    return c


def _unmatched_numbers(text: str, evidence_items: list[dict]) -> list[float]:
    """Numbers in `text` that match neither the whitelist nor any evidence value."""
    candidates = _candidate_values([e.get("value") for e in evidence_items])
    bad = []
    for v in _claim_numbers(text):
        if v in _WHITELIST:
            continue
        if any(_matches(v, t) for t in candidates):
            continue
        bad.append(v)
    return bad
