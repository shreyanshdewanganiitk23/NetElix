"""
ai_layer/run_summary.py — Tier-0 smoke test.
============================================
Proves the foundation works end to end:
  * evidence loaders read the real artifacts and tag every fact with an id
  * the Pydantic schema validates
  * the deterministic fallback produces a fully-grounded summary (NO network)
  * --health probes the configured free/local LLM provider

RUN (from the repo root, with the venv active):
    python -m ai_layer.run_summary                 # deterministic summary, 90d
    python -m ai_layer.run_summary --horizon 30d
    python -m ai_layer.run_summary --health        # check Groq/Ollama connectivity

The full LLM narration path (prompt assembly + output guardrails) arrives with
the orchestrator in Tier 2; this file exercises everything below the LLM call.
"""
from __future__ import annotations

import argparse
import json

from . import evidence
from .fallback import build_fallback_summary


def main() -> None:
    ap = argparse.ArgumentParser(description="AI-layer Tier-0 smoke test")
    ap.add_argument("--horizon", default="90d", choices=["30d", "60d", "90d"])
    ap.add_argument("--health", action="store_true",
                    help="probe the configured LLM provider (needs a key / running Ollama)")
    ap.add_argument("--evidence", action="store_true",
                    help="dump the full evidence index for the horizon")
    args = ap.parse_args()

    if args.health:
        from .gateway import health_check
        print(json.dumps(health_check(), indent=2))
        return

    if args.evidence:
        idx = evidence.collect_all_evidence(args.horizon)
        print(f"{len(idx)} evidence items for {args.horizon}:")
        for eid, e in sorted(idx.items()):
            print(f"  {eid:42s} = {e['value']}")
        return

    summary = build_fallback_summary(args.horizon)
    print(summary.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
