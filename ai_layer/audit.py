"""
ai_layer/audit.py — JSONL audit trail (Phase 1).
================================================
One event per request, appended to ai_layer/logs/audit.jsonl. Records *what
produced* a summary — never raw data or secrets — so any output can be
reconstructed and defended after the fact.

Event fields: request_id, ts, intent, horizon, provider/model, prompt template
version, dataset/artifact versions (file mtimes), tools called, evidence ids
used, token usage, guardrail decisions, validation failures, retries, latency,
generation mode, final status.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
AUDIT_FILE = os.path.join(LOG_DIR, "audit.jsonl")

PROMPT_TEMPLATE_VERSION = "v1"


def new_request_id() -> str:
    return f"req_{uuid.uuid4().hex[:12]}"


def _artifact_versions() -> dict:
    """File mtimes of the key artifacts — a cheap, honest dataset-version stamp."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paths = {
        "aggregate_revenue": "models/improvement3/outputs_v5/aggregate_revenue.csv",
        "campaign_type_forecast": "models/outputs/campaign_type_forecast.json",
        "llm_payload": "models/budget_simulation/outputs/llm_payload.json",
        "fitted_curves": "models/budget_simulation/outputs/fitted_curves.json",
    }
    out = {}
    for k, rel in paths.items():
        p = os.path.join(root, rel)
        out[k] = (datetime.fromtimestamp(os.path.getmtime(p), tz=timezone.utc)
                  .isoformat(timespec="seconds") if os.path.exists(p) else None)
    return out


class AuditEvent:
    """Mutable per-request event; call .finish() once at the end."""

    def __init__(self, intent: str = "", horizon: str = ""):
        self._t0 = time.time()
        self.data = {
            "request_id": new_request_id(),
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "intent": intent,
            "horizon": horizon,
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "artifact_versions": _artifact_versions(),
            "llm_provider": None,
            "tools_called": [],
            "evidence_ids_used": [],
            "input_tokens": 0,
            "output_tokens": 0,
            "guardrail_decisions": [],
            "validation_failures": [],
            "retries": 0,
            "generation_mode": None,
            "status": "in_progress",
            "latency_ms": None,
        }

    def tool(self, name: str) -> None:
        self.data["tools_called"].append(name)

    def guardrail(self, name: str, decision: str, detail: str = "") -> None:
        self.data["guardrail_decisions"].append(
            {"guardrail": name, "decision": decision, "detail": detail[:300]}
        )

    def failure(self, kind: str, detail: str = "") -> None:
        self.data["validation_failures"].append({"kind": kind, "detail": detail[:300]})

    def finish(self, status: str, generation_mode: str | None = None) -> dict:
        self.data["status"] = status
        if generation_mode:
            self.data["generation_mode"] = generation_mode
        self.data["latency_ms"] = round((time.time() - self._t0) * 1000, 1)
        _append(self.data)
        return self.data


def _append(event: dict) -> None:
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(AUDIT_FILE, "a") as fh:
        fh.write(json.dumps(event, default=str) + "\n")


def read_events(limit: int = 50) -> list[dict]:
    if not os.path.exists(AUDIT_FILE):
        return []
    with open(AUDIT_FILE) as fh:
        lines = fh.readlines()[-limit:]
    return [json.loads(l) for l in lines if l.strip()]
