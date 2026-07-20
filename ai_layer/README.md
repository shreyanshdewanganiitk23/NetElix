# AI Decision-Intelligence Layer (`ai_layer/`)

Turns the NetElix forecasting and budget-simulation outputs into **grounded,
structured business narratives** — executive summaries, channel/campaign
explanations, uncertainty commentary, anomaly interpretation, budget what-ifs,
and recommendations.

**Design principle:** the LLM never computes a number or touches raw data. It
narrates *verified evidence*; every claim is validated deterministically before
it ships. Quality lives in the architecture (grounding + guardrails), so a
**small, free, or local model** (Groq / Ollama / DeepSeek) is sufficient — and
the whole pipeline **runs keyless** via the deterministic fallback.

## Setup

```bash
pip install -r ai_layer/requirements.txt

# Optional (activates LLM narration — everything else works without keys):
cp ai_layer/.env.example ai_layer/.env
# set PROVIDER=groq and GROQ_API_KEY=...        (free: console.groq.com)
# or  PROVIDER=ollama and run `ollama serve`     (local, no key)
```

## Run it

```bash
# End-to-end, keyless (deterministic grounded summary):
python -m ai_layer.run_ai --no-llm

# Forecast narrative (uses the LLM when a key is configured):
python -m ai_layer.run_ai --question "How do the next 90 days look?" --horizon 90d

# BUDGET WHAT-IF — accept a future media budget, evaluate the fitted curves:
python -m ai_layer.run_ai --budget 250000 --horizon 90d

# Channel deep-dive:
python -m ai_layer.run_ai --question "deep dive into meta" --horizon 60d

# Evals + red team (exit code 0 iff all pass):
python -m ai_layer.evals.run_evals --no-llm
python -m ai_layer.evals.run_evals --json ai_layer/evals/report.json

# Observability:
python -m ai_layer.run_ai --metrics
python -m ai_layer.run_summary --evidence      # dump every evidence_id + value
```

## Pipeline

```
intent → input guards → retrieve (typed tools) → evidence sanity
      → explainability → LLM narration (schema-constrained)
      → output guards (numeric ↔ evidence · causal linter · citations)
      → judge (advisory) → finalize      — any failure → deterministic fallback
```

## Layout

| File | Role |
|---|---|
| `config.py` / `gateway.py` | provider registry + OpenAI-compatible client with JSON validate-and-retry |
| `schemas.py` | Pydantic contract (`AISummary`, `CausalClaim`, `Evidence`, `JudgeVerdict`) |
| `evidence.py` | **single read-only evidence source** — id-tagged loaders over the artifacts |
| `tools.py` | typed tool registry + `get_budget_whatif` (equimarginal, closed form) |
| `guardrails/input_guards.py` | CSV formula-injection, prompt-injection scan, param validation |
| `guardrails/output_guards.py` | numeric validator, evidence checks, causal-language linter |
| `explainability.py` | XGB gain importance, STL trend/seasonality, curve explanations (+SHAP hook) |
| `prompts.py` | grounding-contract templates (v1) |
| `orchestrator.py` | deterministic pipeline (LangGraph if installed, sequential otherwise) |
| `fallback.py` | LLM-free grounded summary — the reliability floor |
| `audit.py` / `metrics.py` | JSONL audit trail + observability counters (`ai_layer/logs/`) |
| `evals/` | golden set, red-team suite, runner |
| `run_ai.py` / `run_summary.py` | CLIs |

Consumes (never modifies): `models/improvement3/outputs_v5/aggregate_*.csv`,
`models/outputs/campaign_*_forecast.json`,
`models/budget_simulation/outputs/{llm_payload,fitted_curves,seasonal_regime_report}.json`,
`models/budget_simulation/response_outputs/**`, `data/canonical/*.csv`.
