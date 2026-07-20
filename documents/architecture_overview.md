# Architecture Overview

**Project:** NetElix — Probabilistic Revenue Forecasting for E-commerce Marketing (AIgnition 3.0)
**Scope of this document:** frontend stack, backend stack, forecasting pipeline, LLM integration workflow — per the challenge's Architecture Overview deliverable.

---

## 1. High-level shape

This is a **Python monolith**, not a client-server application with a separate
frontend service. Streamlit runs the UI and calls directly into the same
Python process that holds the forecasting artifacts and the AI layer — there
is no REST API boundary in the current prototype. This was a deliberate choice
for a hackathon timeline: the challenge asks for "a technically sound and
operationally realistic forecasting utility," not a distributed system, and
every hour spent on API plumbing is an hour not spent on forecasting rigor or
guardrail depth. The design is written so a thin FastAPI layer could be
inserted between the UI and `ai_layer/orchestrator.py` / `ai_layer/tools.py`
later without touching the forecasting or AI logic.

```
+-----------------------------------------------------------------------+
|  FRONTEND -- Streamlit (ai_layer/app_streamlit.py)                     |
|  5 tabs: Forecast / Budget Lab / AI Narrative / Data Ingestion / Ops   |
+--------------------------------+--------------------------------------+
                                  | direct Python calls, same process
+--------------------------------v--------------------------------------+
|  "BACKEND" -- the same Python process, three layers:                  |
|                                                                        |
|  1. AI Decision-Intelligence layer (ai_layer/)                        |
|     evidence.py -> tools.py -> guardrails/ -> orchestrator.py         |
|     -> gateway.py (LLM) -> fallback.py -> audit.py / metrics.py       |
|                                                                        |
|  2. Forecasting pipeline (models/, analysis/)                         |
|     per-channel models -> coherent blended forecast ->                |
|     campaign-type/level hierarchical forecasts -> budget simulation   |
|                                                                        |
|  3. Data pipeline (preprocess.py, data/)                              |
|     raw CSV -> parse/validate -> canonical CSV                        |
+--------------------------------+--------------------------------------+
                                  | reads only (AI layer never writes)
+--------------------------------v--------------------------------------+
|  ARTIFACTS ON DISK (models/**/outputs, data/canonical)                 |
|  Forecast CSVs/JSONs - budget-sim response curves & allocations -      |
|  campaign-type/level forecasts - saved model boosters                 |
+-------------------------------------------------------------------------+
```

---

## 2. Frontend stack

| Layer | Technology | Notes |
|---|---|---|
| UI framework | **Streamlit** (`ai_layer/app_streamlit.py`) | Single-file, five-tab app. No separate JS build step. |
| Charts | **Altair** (bundled with Streamlit) | Validated categorical palette (fixed hue-per-channel identity), dark-surface steps for the glossy-dark theme, tooltips + direct labels + table view alongside every chart. |
| Theming | `.streamlit/config.toml` + inline CSS | Pins `base = "dark"` so native widgets (tables, expanders) match the custom glass/gradient design regardless of the viewer's OS theme. |
| State | Streamlit's own session/cache (`st.cache_data`) | No external state store; forecast reads are cached per horizon. |

There is no separate "frontend build" — running `streamlit run ai_layer/app_streamlit.py` serves the UI directly.

## 3. "Backend" stack (in-process, not a separate service)

| Layer | Technology | Notes |
|---|---|---|
| Forecasting models | **XGBoost** (quantile regression), **statsforecast** (ETS/Croston-SBA baselines), **scikit-learn**, **statsmodels** (STL, Holt-Winters) | Per-channel modules under `models/{google,meta,bing}/`. |
| Coherent aggregation | Custom Python (`models/improvement3/`) | Reconciles channel-level forecasts into a blended total with Monte Carlo uncertainty. |
| Budget simulation | **SciPy** (`scipy.optimize.minimize`, SLSQP) + custom Hill S=1 / linear response-curve fitting | `models/budget_simulation/`. |
| AI orchestration | **LangGraph** (optional; falls back to an identical hand-written sequential runner if not installed) | `ai_layer/orchestrator.py`. |
| LLM client | **`openai` Python SDK** pointed at an OpenAI-compatible endpoint | Provider chosen via `.env` — Groq (default, free), Ollama (local, free), DeepSeek, or OpenAI. No vendor lock-in. |
| Structured output | **Pydantic** | `ai_layer/schemas.py`; enforced via a validate-and-retry loop in `ai_layer/gateway.py`, not a provider-native feature. |
| Persistence | Flat files — CSV/JSON artifacts, JSONL audit log | No database. Appropriate for a single-process research/decision-support prototype; see `assumptions_and_limitations.md` for the production implication. |

## 4. Forecasting pipeline (data flow)

```
data/raw/*.csv (Google / Meta / Bing exports)
        │  preprocess.py + data/preprocessing_pasing_code/ (parse, detect platform,
        │  campaign-consistency validation)
        ▼
data/canonical/{channel}_canonical.csv + combined_canonical.csv
        │
        ├─► analysis/ (EDA, feature engineering, seasonality diagnostics)
        │
        ▼
Per-channel forecasting (models/{google,meta,bing}/)
  baseline (ETS / Croston-SBA) → XGBoost quantile regression (P10/P50/P90)
  → per-channel ensembling (Meta) → forecast_v5 / forecast_v6
        │
        ▼
Coherent blended forecast (models/improvement3/)
  reconciles channel forecasts into one blended P10/P50/P90 revenue + ROAS series,
  aggregated to 30/60/90-day windows  →  outputs_v5/aggregate_{revenue,roas}.csv
        │
        ├─► Campaign-type forecast (models/campaign_type_forecast.py)
        │     seasonality-aware aggregation of per-channel model output to campaign type
        │
        └─► Campaign-level forecast (models/campaign_level_forecast.py)
              hierarchical top-down: campaign's historical share of channel revenue ×
              the channel-type forecast — no per-campaign model retraining
        │
        ▼
Budget simulation (models/budget_simulation/)
  Hill S=1 / linear response-curve fitting per channel → SLSQP equimarginal
  allocation → efficient frontier, uncertainty bands, seasonal-regime detection,
  holdout backtest  →  outputs/{fitted_curves,llm_payload,seasonal_regime_report}.json
        │
        ▼
AI Decision-Intelligence layer (ai_layer/) — reads the artifacts above, narrates them
```

Full methodology detail: `forecasting_methodology.md` and `technical_documentation.md` (sections 1-29).

## 5. LLM integration workflow

```
User question / budget input (Streamlit "AI Narrative" tab)
        │
        ▼
1. Intent classification (keyword-based; budget present → budget_whatif)
        │
        ▼
2. Input guardrails — CSV formula-injection neutralization, prompt-injection
   scan, parameter validation (horizon/budget/channel)
        │
        ▼
3. Retrieve evidence — orchestrator calls only the typed tool functions the
   intent needs (ai_layer/tools.py, backed by ai_layer/evidence.py);
   every fact returned carries a stable evidence_id
        │
        ▼
4. Evidence sanity checks — P10<=P50<=P90, non-negative values (on the
   evidence itself, before any LLM call)
        │
        ▼
5. Explainability — gain-based feature importance, STL trend/seasonality,
   response-curve elasticity/marginal-ROI, all labeled model_supported/
   observed_fact, never causal
        │
        ▼
6. LLM narration — provider-agnostic gateway (Groq/Ollama/DeepSeek/OpenAI),
   schema-constrained via Pydantic + validate-and-retry
        │
        ▼
7. Output guardrails (AUTHORITATIVE) — numeric validator, evidence-presence
   check, causal-language linter; hard failures here bypass the LLM output
        │
        ▼
8. LLM-as-judge (ADVISORY ONLY) — a second model call scores grounding;
   flags surface as limitations, never overrides step 7
        │
        ▼
9. Finalize — any failure at any step routes to the deterministic,
   LLM-free fallback (ai_layer/fallback.py) instead of an error
        │
        ▼
Structured AISummary (Pydantic) → rendered in the Streamlit "AI Narrative" tab,
  every claim shown with its classification and cited evidence_ids
```

Full detail on every guardrail, the causal-claim classification scheme, and
why MCP was deliberately not used: `technical_documentation.md`, section 30.

## 6. Why this architecture, not something more complex

Per the project's own design principles (documented in
`docs/ai_layer_implementation_plan.md` during development): prefer
reliability over autonomy, prefer deterministic computation over LLM
calculation, treat LLM output as untrusted until validated, and do not add a
component (MCP server, vector database, multi-agent framework, microservices)
unless it solves a real problem this system has. A single Streamlit process
calling a deterministic orchestrator that calls a swappable LLM gateway meets
every functional requirement of the challenge without introducing
infrastructure this prototype does not need.
