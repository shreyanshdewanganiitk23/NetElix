"""
ai_layer/run_ai.py — CLI for the full AI Decision-Intelligence pipeline.
========================================================================
RUN (from the repo root, venv active):

  # deterministic end-to-end, no API key needed (falls back gracefully):
  python -m ai_layer.run_ai --no-llm

  # forecast narrative for a horizon:
  python -m ai_layer.run_ai --question "How do the next 90 days look?" --horizon 90d

  # budget what-if (works keyless too — deterministic math + fallback narrative):
  python -m ai_layer.run_ai --budget 250000 --horizon 90d

  # channel deep-dive:
  python -m ai_layer.run_ai --question "deep dive into meta" --horizon 60d

  # save raw JSON / show metrics:
  python -m ai_layer.run_ai --budget 250000 --json out.json
  python -m ai_layer.run_ai --metrics
"""
from __future__ import annotations

import argparse
import json


def _fmt_claims(title: str, claims: list[dict]) -> str:
    if not claims:
        return ""
    lines = [f"\n## {title}"]
    for c in claims:
        tag = c.get("classification", "")
        ids = ",".join(c.get("evidence_ids", []))
        lines.append(f"  - [{tag}] {c['statement']}")
        if ids:
            lines.append(f"      evidence: {ids}")
    return "\n".join(lines)


def render(result: dict) -> str:
    s = result["summary"]
    out = [
        f"=== AI SUMMARY ({result['mode']}; intent={result['intent']}; "
        f"by {s.get('generated_by')}) ===",
        f"\n{s['executive_summary']}",
    ]
    if s.get("forecast_outlook"):
        out.append("\n## Forecast outlook")
        out.append(json.dumps(s["forecast_outlook"], indent=1))
    for title, key in (("Key drivers", "key_drivers"),
                       ("Channel insights", "channel_insights"),
                       ("Campaign insights", "campaign_insights"),
                       ("Anomalies", "anomalies"),
                       ("Budget observations", "budget_observations")):
        out.append(_fmt_claims(title, s.get(key, [])))
    if s.get("uncertainty_explanation"):
        out.append(f"\n## Uncertainty\n  {s['uncertainty_explanation']}")
    if s.get("operational_risks"):
        out.append("\n## Operational risks\n  - " + "\n  - ".join(s["operational_risks"]))
    if s.get("recommendations"):
        out.append("\n## Recommendations")
        for r in s["recommendations"]:
            out.append(f"  - ({r['confidence']}) {r['action']} — {r['rationale']}")
    if s.get("limitations"):
        out.append("\n## Limitations\n  - " + "\n  - ".join(s["limitations"]))
    out.append(f"\n## Evidence table ({len(s.get('evidence', []))} items)")
    for e in s.get("evidence", [])[:25]:
        out.append(f"  {e['evidence_id']:44s} = {e['value']}")
    if result.get("judge"):
        j = result["judge"]
        out.append(f"\n## Judge (advisory): grounded={j['grounded']} score={j['score']}"
                   + (f" issues={j['issues']}" if j.get("issues") else ""))
    ae = result["audit_event"]
    out.append(f"\n[audit {ae['request_id']} | {ae['status']} | "
               f"{ae['latency_ms']}ms | tools: {', '.join(ae['tools_called'])}]")
    return "\n".join(x for x in out if x)


def main() -> None:
    ap = argparse.ArgumentParser(description="NetElix AI Decision-Intelligence layer")
    ap.add_argument("--question", default="", help="natural-language question")
    ap.add_argument("--horizon", default="90d", choices=["30d", "60d", "90d"])
    ap.add_argument("--budget", type=float, default=None,
                    help="future total media budget (triggers what-if)")
    ap.add_argument("--channel", default=None, help="google|meta|bing")
    ap.add_argument("--no-llm", action="store_true",
                    help="skip the LLM; deterministic grounded summary only")
    ap.add_argument("--no-judge", action="store_true", help="skip the judge pass")
    ap.add_argument("--json", default=None, metavar="PATH",
                    help="also write the raw result JSON to PATH")
    ap.add_argument("--metrics", action="store_true", help="print metrics and exit")
    args = ap.parse_args()

    if args.metrics:
        from . import metrics
        print(json.dumps(metrics.snapshot(), indent=2))
        return

    from .orchestrator import run
    result = run(question=args.question, horizon=args.horizon, budget=args.budget,
                 channel=args.channel, use_llm=not args.no_llm,
                 judge_enabled=not args.no_judge)
    print(render(result))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(result, fh, indent=2, default=str)
        print(f"\n(raw result written to {args.json})")


if __name__ == "__main__":
    main()
