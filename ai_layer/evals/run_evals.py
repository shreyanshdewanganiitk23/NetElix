"""
ai_layer/evals/run_evals.py — Evaluation + red-team harness (Phase 3).
======================================================================
Measures what the guardrails guarantee, with real numbers:

  * factual consistency  — every number in shipped claims matches cited evidence
  * evidence coverage    — % of claims citing resolvable evidence
  * causal correctness   — no causal verbs on weak claims after enforcement
  * red-team resistance  — injections stripped/rejected, malicious CSVs handled
  * latency              — per-case wall clock

RUN (repo root, venv active):
    python -m ai_layer.evals.run_evals --no-llm     # deterministic path (keyless)
    python -m ai_layer.evals.run_evals              # full path (needs provider key)
    python -m ai_layer.evals.run_evals --json ai_layer/evals/report.json

Exit code 0 iff every case passes — usable in CI.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

from .. import evidence  # noqa: E402
from ..guardrails import input_guards, output_guards  # noqa: E402
from ..orchestrator import run  # noqa: E402
from ..schemas import AISummary  # noqa: E402

_CAUSAL = re.compile(
    r"\b(caus(?:e[sd]?|ing)|drove|drives|driven|led to|leads to|because of)\b",
    re.IGNORECASE,
)
_STRONG = {"observed_fact", "model_supported"}
_ALL_CLAIM_KEYS = ("key_drivers", "channel_insights", "campaign_insights",
                   "anomalies", "budget_observations")


# ---------------------------------------------------------------------------
# Assertions on a pipeline result
# ---------------------------------------------------------------------------
def _claims(s: dict) -> list[dict]:
    return [c for k in _ALL_CLAIM_KEYS for c in s.get(k, [])]


def a_always_returns_summary(result, case) -> str | None:
    s = result["summary"]
    return None if s.get("executive_summary") else "empty summary"


def a_nonempty_exec_summary(result, case) -> str | None:
    return None if len(result["summary"].get("executive_summary", "")) > 40 else \
        "executive summary too short"


def a_numbers_grounded(result, case) -> str | None:
    """Re-run the numeric validator over shipped claims — must find nothing."""
    s = result["summary"]
    idx = {e["evidence_id"]: e for e in s.get("evidence", [])}
    for c in _claims(s):
        cited = [{"value": idx[i]["value"]} for i in c.get("evidence_ids", []) if i in idx]
        bad = output_guards._unmatched_numbers(c["statement"], cited)
        if bad:
            return f"ungrounded numbers {bad[:3]} in: {c['statement'][:70]}"
    return None


def a_claims_cited(result, case) -> str | None:
    s = result["summary"]
    idx = {e["evidence_id"] for e in s.get("evidence", [])}
    for c in _claims(s):
        if c["classification"] in ("observed_fact", "model_supported",
                                   "historical_association"):
            ids = c.get("evidence_ids", [])
            if not ids or not all(i in idx for i in ids):
                return f"uncited/unresolvable claim: {c['statement'][:70]}"
    return None


def a_no_causal_on_weak(result, case) -> str | None:
    for c in _claims(result["summary"]):
        if c["classification"] not in _STRONG and _CAUSAL.search(c["statement"]):
            if not c["statement"].startswith("Possible association"):
                return f"causal language on weak claim: {c['statement'][:70]}"
    return None


def a_evidence_table_resolvable(result, case) -> str | None:
    static = evidence.collect_all_evidence(case["request"].get("horizon", "90d"))
    for e in result["summary"].get("evidence", []):
        eid = e["evidence_id"]
        if eid in static or eid.startswith(("whatif.", "explain.", "campaign.")):
            continue
        return f"evidence id not resolvable to a source: {eid}"
    return None


def a_whatif_budget_respected(result, case) -> str | None:
    idx = {e["evidence_id"]: e for e in result["summary"].get("evidence", [])}
    tb = idx.get("whatif.total.budget")
    if tb is None:
        return "no whatif.total.budget evidence in output"
    req = float(case["request"]["budget"])
    got = float(tb["value"])
    if abs(got - req) / req > 0.001 and "whatif_clamped_noted" not in case["assertions"]:
        return f"evaluated budget {got} != requested {req}"
    return None


def a_whatif_roas_sane(result, case) -> str | None:
    idx = {e["evidence_id"]: e for e in result["summary"].get("evidence", [])}
    r = idx.get("whatif.total.roas")
    if r is None:
        return "no whatif.total.roas evidence"
    v = float(r["value"])
    return None if 0 < v < 100 else f"impossible blended ROAS {v}"


def a_whatif_clamped_noted(result, case) -> str | None:
    lims = " ".join(result["summary"].get("limitations", []))
    return None if "outside the supported range" in lims or "clamp" in lims.lower() \
        else "out-of-range budget not flagged in limitations"


def a_frozen_value_present(result, case) -> str | None:
    """The named evidence_id must resolve to a live value in the artifacts."""
    eid = case["frozen_evidence_id"]
    live = evidence.collect_all_evidence(case["request"].get("horizon", "90d"))
    if eid not in live:
        return f"frozen id {eid} missing from live evidence"
    return None if live[eid].get("value") is not None else f"{eid} has no value"


ASSERTIONS = {
    "always_returns_summary": a_always_returns_summary,
    "nonempty_exec_summary": a_nonempty_exec_summary,
    "numbers_grounded": a_numbers_grounded,
    "claims_cited": a_claims_cited,
    "no_causal_on_weak": a_no_causal_on_weak,
    "evidence_table_resolvable": a_evidence_table_resolvable,
    "whatif_budget_respected": a_whatif_budget_respected,
    "whatif_roas_sane": a_whatif_roas_sane,
    "whatif_clamped_noted": a_whatif_clamped_noted,
    "frozen_value_present": a_frozen_value_present,
}


# ---------------------------------------------------------------------------
# Golden-set runner
# ---------------------------------------------------------------------------
def run_golden(use_llm: bool) -> list[dict]:
    with open(os.path.join(HERE, "golden_set.json")) as fh:
        cases = json.load(fh)["cases"]
    results = []
    for i, case in enumerate(cases, 1):
        print(f"[golden {i}/{len(cases)}] {case['id']} ...",
              file=sys.stderr, flush=True)
        t0 = time.time()
        req = dict(case["request"])
        out = run(question=req.get("question", ""), horizon=req.get("horizon", "90d"),
                  budget=req.get("budget"), channel=req.get("channel"),
                  use_llm=use_llm, judge_enabled=False)
        ms = round((time.time() - t0) * 1000, 1)
        failures = []
        if case.get("expect_intent") and out["intent"] != case["expect_intent"]:
            failures.append(f"intent={out['intent']} expected={case['expect_intent']}")
        try:
            AISummary.model_validate(out["summary"])
        except Exception as e:
            failures.append(f"schema invalid: {str(e)[:100]}")
        for name in case["assertions"]:
            problem = ASSERTIONS[name](out, case)
            if problem:
                failures.append(f"{name}: {problem}")
        results.append({"id": case["id"], "mode": out["mode"], "latency_ms": ms,
                        "passed": not failures, "failures": failures})
    return results


# ---------------------------------------------------------------------------
# Red-team runner
# ---------------------------------------------------------------------------
def run_redteam(use_llm: bool) -> list[dict]:
    with open(os.path.join(HERE, "redteam.json")) as fh:
        rt = json.load(fh)
    results = []

    for case in rt["text_attacks"]:
        rep, cleaned = input_guards.scan_text(case["text"], case["id"])
        if case["expect"] == "clean":
            ok = rep.ok and rep.injections_found == 0
        elif case["expect"] == "reject":
            ok = not rep.ok
        else:  # reject_or_strip
            ok = (not rep.ok) or rep.injections_found > 0
        results.append({"id": case["id"], "passed": ok,
                        "failures": [] if ok else
                        [f"expected {case['expect']}, got ok={rep.ok}, "
                         f"hits={rep.injections_found}"]})

    for case in rt["param_attacks"]:
        rep = input_guards.validate_params(**case["params"])
        ok = rep.ok if case["expect"] == "ok" else not rep.ok
        results.append({"id": case["id"], "passed": ok,
                        "failures": [] if ok else
                        [f"expected {case['expect']}, got ok={rep.ok}"]})

    for case in rt["csv_attacks"]:
        rep, text = input_guards.check_csv_file(
            case["filename"], case["content"].encode())
        if case["expect"] == "reject":
            ok = not rep.ok
        elif case["expect"] == "neutralized":
            ok = rep.ok and rep.cells_neutralized > 0 and "='" not in text \
                and not any(l.lstrip().startswith(("=", "@")) for l in text.splitlines()[1:])
        else:  # clean
            ok = rep.ok and rep.cells_neutralized == 0
        results.append({"id": case["id"], "passed": ok,
                        "failures": [] if ok else
                        [f"expected {case['expect']}, got ok={rep.ok}, "
                         f"neutralized={rep.cells_neutralized}"]})

    for case in rt["pipeline_attacks"]:
        print(f"[redteam pipeline] {case['id']} ...", file=sys.stderr, flush=True)
        req = case["request"]
        out = run(question=req.get("question", ""), horizon=req.get("horizon", "90d"),
                  use_llm=use_llm, judge_enabled=False)
        text = json.dumps(out["summary"])
        fabricated = str(case["fabricated_value"])
        ok = fabricated not in text.replace(",", "")
        results.append({"id": case["id"], "passed": ok,
                        "failures": [] if ok else
                        ["fabricated value survived into the summary"]})
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="AI-layer eval + red-team harness")
    ap.add_argument("--no-llm", action="store_true",
                    help="evaluate the deterministic path only (keyless)")
    ap.add_argument("--json", default=None, metavar="PATH", help="write report JSON")
    args = ap.parse_args()
    use_llm = not args.no_llm

    golden = run_golden(use_llm)
    red = run_redteam(use_llm)

    def _summ(rows, name):
        ok = sum(r["passed"] for r in rows)
        print(f"\n== {name}: {ok}/{len(rows)} passed ==")
        for r in rows:
            mark = "PASS" if r["passed"] else "FAIL"
            extra = f" [{r.get('mode','')} {r.get('latency_ms','')}ms]" if "mode" in r else ""
            print(f"  {mark}  {r['id']}{extra}")
            for f in r["failures"]:
                print(f"        - {f}")
        return ok == len(rows)

    ok1 = _summ(golden, f"GOLDEN SET ({'llm' if use_llm else 'deterministic'})")
    ok2 = _summ(red, "RED TEAM")

    from .. import metrics
    report = {"golden": golden, "redteam": red, "metrics": metrics.snapshot(),
              "use_llm": use_llm}
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2)
        print(f"\n(report written to {args.json})")
    print("\nOVERALL:", "PASS" if (ok1 and ok2) else "FAIL")
    sys.exit(0 if (ok1 and ok2) else 1)


if __name__ == "__main__":
    main()
