# NetElix — Probabilistic Revenue Forecasting for E-commerce Marketing

**AIgnition 3.0 Hackathon Submission**

## 1. Overview

An AI-assisted forecasting utility for digital marketing agencies. It ingests
per-platform Google/Meta/Bing Ads exports, produces **probabilistic**
(P10/P50/P90) revenue and blended-ROAS forecasts at the overall, channel,
campaign-type, and campaign level for 30/60/90-day planning horizons,
simulates revenue under a user-supplied future media budget, and layers a
guarded AI narrative on top that explains forecasts, flags anomalies and
operational risks, and clearly distinguishes model attribution from
established causation — all grounded, traceable, and validated before
display.

## 2. Key capabilities

- Channel-level ingestion, parsing, platform auto-detection, and
  campaign-consistency validation (Google, Meta, Bing).
- Probabilistic revenue and blended-ROAS forecasts at 30/60/90 days,
  calibrated with conformal prediction (not raw quantile-regression output).
- Revenue and ROAS at four levels: overall (blended), channel, campaign-type
  (with explicit seasonality), and campaign (hierarchical top-down).
- Deterministic budget-simulation "what-if": enter any future total media
  budget and get expected revenue/ROAS, evaluated against fitted response
  curves via the same equimarginal principle as the production allocator.
- An AI Decision-Intelligence layer that narrates the above — provider
  agnostic (Groq/Ollama/DeepSeek/OpenAI, free-tier-first), schema-validated,
  guarded against fabricated numbers and unsupported causal claims, and
  falls back to a fully-grounded deterministic summary if no LLM is
  available. 26/26 automated golden + red-team evaluation cases pass.
- A five-tab Streamlit prototype (Forecast, Budget Lab, AI Narrative, Data
  Ingestion, Operations) as the working demo.

## 3. Folder structure

```
submission/
├── README.md                    (this file)
├── requirements.txt              consolidated Python dependencies
├── .env.example                  LLM provider config template (no real keys)
├── setup.sh                      one-time environment setup
├── preprocess.py                 data pipeline entry point (raw -> canonical)
├── data/
│   ├── preprocessing_pasing_code/  parsers, platform detection, validation
│   ├── raw/                        EMPTY — place the real dataset here (see §8)
│   └── canonical/                  cleaned/derived data (included)
├── models/                       forecasting + budget-simulation pipeline
│   ├── google/ meta/ bing/          per-channel models + saved outputs
│   ├── shared/                      shared utilities (calibration, metrics, splits, ...)
│   ├── improvement3/                coherent blended forecast (v5)
│   ├── budget_simulation/           response curves, allocation, uncertainty
│   ├── campaign_type_forecast.py    campaign-type level forecasts
│   ├── campaign_level_forecast.py   campaign level forecasts
│   └── outputs/                     campaign-type/level forecast artifacts
├── analysis/                     EDA + feature engineering scripts and plots
├── ai_layer/                     AI Decision-Intelligence layer + Streamlit UI
│   ├── app_streamlit.py            the prototype UI (5 tabs)
│   ├── evidence.py, tools.py       read-only evidence source + typed tools
│   ├── guardrails/                 input + output validation
│   ├── orchestrator.py             deterministic pipeline (LLM narrates only)
│   ├── gateway.py, config.py       provider-agnostic LLM client
│   ├── fallback.py                 deterministic, LLM-free summary
│   ├── explainability.py           feature importance, STL, curve explanations
│   ├── audit.py, metrics.py        observability
│   └── evals/                      golden set + red-team suite
├── sample_data/                  small schema-sample CSVs (NOT the full dataset)
├── scripts/
│   ├── run_app.sh                 launch the Streamlit prototype
│   ├── validate_csv.py            standalone CSV ingestion/validation check
│   └── health_check.py            verify artifacts + AI layer + optional LLM
├── .streamlit/config.toml        theme pin (glossy-dark) for the prototype UI
└── documents/
    ├── technical_documentation.md      full methodology + AI-layer reference
    ├── architecture_overview.md        frontend/backend/forecasting/LLM stacks
    ├── demo_workflow.md                step-by-step walkthrough
    ├── forecasting_methodology.md      concise methodology summary
    ├── assumptions_and_limitations.md  consolidated, honest limitations
    └── submission_checklist.md         requirement -> file mapping
```

## 4. Technology stack

| Layer | Stack |
|---|---|
| Forecasting models | XGBoost (quantile regression), statsforecast (ETS/Croston-SBA), scikit-learn, statsmodels |
| Budget simulation | SciPy (SLSQP), custom Hill S=1 / linear response-curve fitting |
| AI orchestration | LangGraph (optional; identical sequential fallback if absent) |
| LLM client | `openai` SDK against an OpenAI-compatible endpoint (Groq default / free) |
| Structured output | Pydantic |
| Prototype UI | Streamlit + Altair |
| Persistence | Flat CSV/JSON artifacts + local JSONL audit log (no database) |

See `documents/architecture_overview.md` for the full diagrammed stack.

## 5. Prerequisites

- Python 3.10+ (developed and tested on Python 3.12)
- ~200 MB free disk space (excluding the optional full raw dataset)
- No GPU required
- Internet access only if you want live LLM narration (optional — see §8)

## 6. Installation

```bash
cd submission
./setup.sh
source venv/bin/activate
```

`setup.sh` creates a virtual environment, installs `requirements.txt`, and
creates `ai_layer/.env` from `.env.example` if it doesn't already exist.

Manual equivalent, if you prefer:

```bash
cd submission
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example ai_layer/.env
```

## 7. Environment-variable configuration

All configuration lives in `ai_layer/.env` (created from `.env.example`).
**The system runs fully without any of this** — see §13. To enable live LLM
narration, set one provider:

| Variable | Required for | Notes |
|---|---|---|
| `PROVIDER` | LLM narration | `groq` (default, free tier) / `ollama` (free, local) / `deepseek` / `openai` |
| `GROQ_API_KEY` | Groq | Free at console.groq.com/keys |
| `MODEL` | optional | Override the provider's default model |

Full list and defaults: `.env.example`.

## 8. Input CSV requirements

Three per-platform CSVs are expected, auto-detected by column signature:

| Platform | Key columns |
|---|---|
| Google Ads | `campaign_id`, `segments_date`, `metrics_clicks`, `metrics_conversions`, `metrics_cost_micros`, `metrics_conversions_value`, `campaign_advertising_channel_type`, `campaign_name` |
| Meta Ads | `campaign_id`, `date_start`, `spend`, `clicks`, `impressions`, `conversion`, `campaign_name` |
| Microsoft (Bing) Ads | `CampaignId`, `TimePeriod`, `Revenue`, `Spend`, `Clicks`, `Impressions`, `Conversions`, `CampaignType`, `CampaignName` |

`sample_data/*.SAMPLE.csv` contains a small (15-row) sample of each schema for
reference — **not the full challenge dataset**, which is treated as
confidential and excluded from this submission per the challenge's
confidentiality requirement. To run the pipeline from raw data, place the
full AIgnition dataset CSVs at:

```
data/raw/google_ads_campaign_stats.csv
data/raw/meta_ads_campaign_stats.csv
data/raw/bing_campaign_stats.csv
```

then run `python preprocess.py`. **This step is optional** —
`data/canonical/*.csv` (the cleaned, derived data) and every forecast/budget
artifact are already included, so the prototype runs immediately without it.

## 9. Running the system

There is no separate frontend/backend process to start — one command runs
the whole prototype:

```bash
./scripts/run_app.sh
# or directly:
streamlit run ai_layer/app_streamlit.py
```

Open the URL Streamlit prints (typically `http://localhost:8501`). If
running over SSH, forward the port: `ssh -L 8501:localhost:8501 <host>`.

## 10. Generating 30/60/90-day forecasts

Already generated and included as artifacts (`models/*/outputs/`,
`models/improvement3/outputs_v5/`, `models/outputs/campaign_{type,level}_forecast.*`).
To inspect them directly:

```bash
python scripts/health_check.py     # confirms all forecast artifacts are present
```

To regenerate from scratch (optional, not required to evaluate the
prototype — see `documents/assumptions_and_limitations.md` §Reproducibility
note for why): the exact per-channel command sequence is documented in
`documents/technical_documentation.md`, section 28 ("Reproduction Guide").
**Some of those commands overwrite the included output artifacts.**

## 11. Performing budget simulation

In the UI: the **Budget Lab** tab — enter a total budget, choose optimal
(equimarginal) or proportional allocation, see expected revenue/ROAS and a
per-channel breakdown.

On the command line:

```bash
python -m ai_layer.run_ai --budget 250000 --horizon 90d --no-llm   # deterministic
python -m ai_layer.run_ai --budget 250000 --horizon 90d            # with LLM narration
```

## 12. Generating AI-assisted insights

In the UI: the **AI Narrative** tab — ask a question (optionally with a
budget), see the grounded summary with every claim's evidence citations and
epistemic classification.

On the command line:

```bash
python -m ai_layer.run_ai --question "How do the next 90 days look?" --horizon 90d --no-llm
python -m ai_layer.run_ai --question "deep dive into meta" --horizon 60d   # with LLM
```

## 13. Expected outputs

- **Forecast tab / CSVs**: P10/P50/P90 revenue and ROAS per channel and
  blended, for 30/60/90-day windows, plus campaign-type and campaign-level
  breakdowns (`models/outputs/campaign_{type,level}_forecast.{csv,json}`).
- **Budget Lab**: expected total revenue, blended ROAS, and a per-channel
  spend/revenue/marginal-ROI table for any input budget.
- **AI Narrative**: a structured summary (`AISummary` — see
  `documents/technical_documentation.md` §30.14) with an executive summary,
  classified claims with cited evidence, an uncertainty explanation,
  anomalies, operational risks, recommendations, assumptions, and
  limitations — either **LLM-narrated** (green badge) or served by the
  **deterministic fallback** (yellow badge) if no LLM key is configured, the
  provider is unreachable, or the LLM's output fails validation. Both are
  fully grounded; neither is an error state.

## 14. Testing instructions

```bash
python scripts/health_check.py            # artifacts + import + deterministic path
python scripts/validate_csv.py sample_data/google_ads_campaign_stats.SAMPLE.csv
python -m ai_layer.evals.run_evals --no-llm             # 12 golden + 14 red-team cases
python -m ai_layer.evals.run_evals --json evals_report.json   # same, with an LLM key configured
```

All of the above were executed against this exact submission during
preparation; see the final report provided alongside this submission for
actual results.

## 15. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `ModuleNotFoundError` on launch | Activate the venv: `source venv/bin/activate` (or re-run `./setup.sh`) |
| AI Narrative always shows the yellow "fallback" badge | No LLM key configured (expected — see §7), or the free-tier daily quota is exhausted. The system is working correctly; this is the designed reliability floor, not an error. |
| `streamlit: command not found` | Dependencies not installed in the active environment — run `./setup.sh` or `pip install -r requirements.txt` |
| `preprocess.py` finds no input files | Place the raw CSVs under `data/raw/` (see §8) — this step is optional |
| Health check reports missing artifacts | Re-copy/re-clone the submission; do not delete files under `models/*/outputs/` or `data/canonical/` |

## 16. Assumptions and known limitations

Full, consolidated list: `documents/assumptions_and_limitations.md`. In
short: existing platform attribution is treated as the source of truth (no
custom attribution/MMM was built, per the challenge's own constraint);
campaign-type/level forecasts are top-down derivations of the channel
forecast, not independently modeled; Meta's response curve is pooled from
Google's (disclosed per-channel); budget what-if is bounded to 0.5x-2.0x of
current spend to avoid extrapolation; the AI layer never performs verified
causal inference — only observed facts, model attribution, and explicitly
hedged hypotheses.

## 17. Demo workflow

Full walkthrough: `documents/demo_workflow.md`. In short: Data Ingestion tab
(upload a CSV, see guardrails live) → Forecast tab (pick a horizon, see
P10/P50/P90 ranges) → Budget Lab (enter a budget, see the simulated outcome)
→ AI Narrative (ask a question, see the grounded, classified, evidence-cited
summary) → Operations tab (see the guardrail counters).

## 18. Confidentiality note

The full AIgnition challenge dataset is **not included** in this submission
— only small schema samples (`sample_data/`). See §8 for where to place the
real dataset if you want to run the pipeline from raw data.
