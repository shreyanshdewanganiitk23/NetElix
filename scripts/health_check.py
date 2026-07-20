#!/usr/bin/env python3
"""
scripts/health_check.py — Verify the submission is set up correctly.

Checks, in order:
  1. Required artifacts are present (canonical data, forecast/budget-sim outputs)
  2. The ai_layer package imports cleanly
  3. The deterministic (keyless) AI summary path works end to end
  4. Whether an LLM provider is configured, and if so, pings it

Exits 0 if the core (deterministic) path is healthy, regardless of whether an
LLM key is configured — the system is designed to work without one.

RUN (from the submission/ directory, with dependencies installed):
    python scripts/health_check.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

REQUIRED_ARTIFACTS = [
    "data/canonical/google_canonical.csv",
    "data/canonical/meta_canonical.csv",
    "data/canonical/bing_canonical.csv",
    "models/improvement3/outputs_v5/aggregate_revenue.csv",
    "models/improvement3/outputs_v5/aggregate_roas.csv",
    "models/outputs/campaign_type_forecast.json",
    "models/outputs/campaign_level_forecast.json",
    "models/budget_simulation/outputs/llm_payload.json",
    "models/budget_simulation/outputs/fitted_curves.json",
]


def check_artifacts() -> bool:
    print("== 1. Required artifacts ==")
    ok = True
    for rel in REQUIRED_ARTIFACTS:
        path = os.path.join(ROOT, rel)
        exists = os.path.exists(path)
        print(f"  [{'OK' if exists else 'MISSING'}] {rel}")
        ok = ok and exists
    return ok


def check_import() -> bool:
    print("\n== 2. ai_layer import ==")
    try:
        import ai_layer  # noqa: F401
        from ai_layer import evidence, orchestrator  # noqa: F401
        print("  [OK] ai_layer imports cleanly")
        return True
    except Exception as e:
        print(f"  [FAIL] {e}")
        return False


def check_deterministic_path() -> bool:
    print("\n== 3. Deterministic AI summary (no API key needed) ==")
    try:
        from ai_layer.orchestrator import run
        result = run(question="How do the next 90 days look?", horizon="90d",
                    use_llm=False, judge_enabled=False)
        summary = result["summary"]
        assert summary["executive_summary"], "empty executive summary"
        assert result["mode"] == "fallback_template"
        print(f"  [OK] deterministic summary generated "
              f"({len(summary.get('evidence', []))} evidence items, "
              f"status={result['audit_event']['status']})")
        return True
    except Exception as e:
        print(f"  [FAIL] {e}")
        return False


def check_llm_provider() -> None:
    print("\n== 4. LLM provider (optional) ==")
    try:
        from ai_layer import config
        from ai_layer.gateway import health_check
        try:
            config.api_key()
        except RuntimeError:
            print(f"  [SKIPPED] no API key configured for provider "
                  f"'{config.active_provider().name}' — this is fine, the "
                  f"system will use the deterministic fallback. Add a key to "
                  f"ai_layer/.env to enable LLM narration.")
            return
        h = health_check()
        status = "OK" if h["ok"] else "FAIL"
        print(f"  [{status}] {h['provider']}: {h['detail'][:150]}")
    except Exception as e:
        print(f"  [SKIPPED] could not check provider: {e}")


def main() -> None:
    print("NetElix submission health check\n" + "=" * 40)
    artifacts_ok = check_artifacts()
    import_ok = check_import()
    deterministic_ok = check_deterministic_path() if import_ok else False
    check_llm_provider()

    print("\n" + "=" * 40)
    if artifacts_ok and import_ok and deterministic_ok:
        print("RESULT: healthy — core system (forecasts + deterministic AI "
              "summary) is working.")
        sys.exit(0)
    else:
        print("RESULT: one or more core checks failed — see above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
