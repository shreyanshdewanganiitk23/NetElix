"""
ai_layer/metrics.py — Observability counters (Phase 3, used from Phase 1 on).
=============================================================================
Simple persistent counters + latency samples, kept in ai_layer/logs/metrics.json.
These are the numbers the eval report (and the resume) quote: grounding-failure
rate, validation-pass rate, injection-block rate, fallback rate, cost, latency.

Deliberately simple: single process, no external service — increment, sample,
snapshot. If the file is absent it is created on first write.
"""
from __future__ import annotations

import json
import os

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
METRICS_FILE = os.path.join(LOG_DIR, "metrics.json")

# Counter names used across the pipeline (documented here as the registry).
COUNTERS = [
    "requests_total",
    "llm_generations_ok",
    "llm_generations_failed",
    "fallbacks_total",
    "injections_blocked",
    "csv_cells_neutralized",
    "numeric_violations",
    "evidence_violations",
    "causal_downgrades",
    "claims_dropped",
    "judge_flags",
    "input_tokens_total",
    "output_tokens_total",
]


def _load() -> dict:
    if os.path.exists(METRICS_FILE):
        with open(METRICS_FILE) as fh:
            return json.load(fh)
    return {"counters": {}, "latency_ms": []}


def _save(data: dict) -> None:
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(METRICS_FILE, "w") as fh:
        json.dump(data, fh, indent=1)


def incr(name: str, by: int = 1) -> None:
    data = _load()
    data["counters"][name] = data["counters"].get(name, 0) + by
    _save(data)


def sample_latency(ms: float) -> None:
    data = _load()
    data["latency_ms"] = (data["latency_ms"] + [round(ms, 1)])[-500:]  # keep last 500
    _save(data)


def snapshot() -> dict:
    data = _load()
    c = data["counters"]
    lats = sorted(data["latency_ms"])
    pct = lambda p: lats[min(len(lats) - 1, int(p * len(lats)))] if lats else None
    total = c.get("requests_total", 0) or 1
    return {
        "counters": c,
        "rates": {
            "fallback_rate": round(c.get("fallbacks_total", 0) / total, 3),
            "llm_success_rate": round(
                c.get("llm_generations_ok", 0)
                / max(1, c.get("llm_generations_ok", 0) + c.get("llm_generations_failed", 0)),
                3,
            ),
        },
        "latency_ms": {"p50": pct(0.50), "p95": pct(0.95), "n": len(lats)},
    }


def reset() -> None:
    _save({"counters": {}, "latency_ms": []})
