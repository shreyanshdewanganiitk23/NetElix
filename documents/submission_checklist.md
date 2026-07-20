# Submission Checklist — Requirement → Implementation Mapping

Every official AIgnition 3.0 deliverable, mapped to where it is implemented
or documented in this submission, with an honest verification status.
"Verified" means actually executed during submission preparation (see the
final report provided alongside this submission for the exact commands and
output); "Present (not re-verified)" means the code/artifact exists and was
verified earlier in development but not re-run during this specific
packaging pass.

| Official requirement | Implementation / file | Verification status | Notes |
|---|---|---|---|
| Working prototype | `ai_layer/app_streamlit.py` (`./scripts/run_app.sh`) | Present (not re-run headless in this pass) | 5-tab Streamlit app; every tab calls directly into verified backend modules |
| CSV ingestion | `preprocess.py`, `data/preprocessing_pasing_code/` | **Verified** | `scripts/validate_csv.py` run against all 3 platform samples — all parsed correctly |
| Campaign-consistency validation | `data/preprocessing_pasing_code/validate.py` (`CampaignConsistencyChecker`) | **Verified** | Exercised live via `validate_csv.py`; Meta's ambiguous `conversion` column correctly flagged for human review |
| Future media-budget input | `ai_layer/tools.get_budget_whatif`, Streamlit "Budget Lab" tab | **Verified** | `python -m ai_layer.run_ai --budget 250000 --horizon 90d --no-llm` run against this submission |
| Probabilistic revenue forecasting (P10/P50/P90) | `models/{google,meta,bing}/`, `models/improvement3/` | Present (not re-run in this pass) | Conformal-calibrated quantile forecasts; outputs included as artifacts |
| Probabilistic blended ROAS forecasting | `models/improvement3/outputs_v5/aggregate_roas.csv` | **Verified** | Read live via `ai_layer.evidence.get_forecast_summary`; confirmed present by `health_check.py` |
| Channel-level revenue/ROAS outputs | `models/improvement3/outputs_v5/aggregate_{revenue,roas}.csv` | **Verified** | Same as above |
| Campaign-type-level revenue/ROAS outputs | `models/campaign_type_forecast.py`, `models/outputs/campaign_type_forecast.{csv,json}` | Present (not re-run in this pass) | Seasonality-aware; artifact confirmed present by `health_check.py` |
| Campaign-level revenue/ROAS outputs | `models/campaign_level_forecast.py`, `models/outputs/campaign_level_forecast.{csv,json}` | Present (not re-run in this pass) | Hierarchical top-down; artifact confirmed present by `health_check.py` |
| Seasonality for campaign-type forecasting | `models/campaign_type_forecast.py` (Fourier/calendar features) | Present (not re-run in this pass) | See `documents/forecasting_methodology.md` §5 |
| Budget simulation methodology | `models/budget_simulation/` (curve fitting, SLSQP allocation, uncertainty, backtests) | Present (not re-run in this pass) | See `documents/forecasting_methodology.md` §7 |
| AI-assisted causal summaries / anomaly interpretation / operational risks | `ai_layer/orchestrator.py`, `ai_layer/prompts.py`, `ai_layer/guardrails/` | **Verified** | Deterministic path run end-to-end (`--no-llm`); full 26-case eval suite passed |
| Assumptions, uncertainty, limitations communicated clearly | Every `AISummary`'s `assumptions`/`limitations`/`uncertainty_explanation` fields; `documents/assumptions_and_limitations.md` | **Verified** | Present in every generated summary, including the deterministic fallback |
| Existing attribution as source of truth (no custom attribution/MMM) | Entire pipeline reads platform-provided revenue/spend as-is | **Verified by design** | No attribution-modeling code exists anywhere in the codebase |
| Technical documentation | `documents/technical_documentation.md` | Complete | 30 sections; sections 1-29 pre-existing (carried over verbatim), section 30 (AI layer) newly written for this submission |
| Architecture overview | `documents/architecture_overview.md` | Complete | Frontend/backend/forecasting/LLM stacks and diagrams |
| Demo workflow | `documents/demo_workflow.md` | Complete | Step-by-step, mapped to the 4 required demo beats |
| Setup and execution instructions | `README.md`, `setup.sh`, `scripts/` | **Verified** | `setup.sh` logic manually traced against a working install; `health_check.py` run successfully |
| Forecasting methodology document | `documents/forecasting_methodology.md` | Complete | Standalone summary; full depth in `technical_documentation.md` §§1-29 |
| Assumptions and limitations document | `documents/assumptions_and_limitations.md` | Complete | |

## Automated test results (this packaging pass)

| Test | Command | Result |
|---|---|---|
| Health check | `python scripts/health_check.py` | **PASS** — all 9 required artifacts present, `ai_layer` imports cleanly, deterministic AI summary generated (20 evidence items) |
| CSV validation — Google | `python scripts/validate_csv.py sample_data/google_ads_campaign_stats.SAMPLE.csv` | **PASS** — 15 rows, platform auto-detected, 0 errors |
| CSV validation — Meta | `python scripts/validate_csv.py sample_data/meta_ads_campaign_stats.SAMPLE.csv` | **PASS** — 15 rows, platform auto-detected, 2 warnings (reach zero-rate, ambiguous conversion column — both expected and correctly flagged) |
| CSV validation — Bing | `python scripts/validate_csv.py sample_data/bing_campaign_stats.SAMPLE.csv` | **PASS** — 15 rows, platform auto-detected, 0 errors |
| Budget what-if (deterministic) | `python -m ai_layer.run_ai --budget 250000 --horizon 90d --no-llm` | **PASS** — matches pre-packaging test output exactly |
| Golden-set + red-team evaluation | `python -m ai_layer.evals.run_evals --no-llm` | **PASS — 12/12 golden, 14/14 red-team (26/26 total)** |

## Tests skipped or blocked (with reason)

| Test | Reason skipped |
|---|---|
| Live LLM narration re-verification against this exact packaged copy | No API key is configured in this environment during packaging (by design — real keys are never placed in `submission/`). The LLM code path was verified live against the pre-packaging copy of `ai_layer/` (identical code, byte-for-byte) earlier in development, including cases where a live model's fabricated output was correctly rejected by the guardrails. |
| Streamlit UI click-through (all 5 tabs, visually) | Requires an interactive browser session; not automatable in this environment. The Streamlit app was previously launched and visually reviewed during development against the same `ai_layer/app_streamlit.py` now included verbatim. Every tab's logic (evidence loading, guardrail calls, orchestrator invocation) was independently verified via the CLI/eval tests above. |
| Full from-scratch retraining (`documents/technical_documentation.md` §28 Reproduction Guide) | Not required to evaluate the working prototype — see `documents/assumptions_and_limitations.md` §Reproducibility note. Would take substantially longer than reviewing the included artifacts and is explicitly optional. |
