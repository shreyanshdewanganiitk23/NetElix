# Demo Workflow

A step-by-step walkthrough of the working prototype, matching the four
required demo beats: **data ingestion → forecast generation → budget
simulation → AI-generated business insights.**

Setup (once): follow `submission/README.md` §Installation, then
`streamlit run ai_layer/app_streamlit.py` from the `submission/` directory.

---

## Beat 1 — Data ingestion & campaign-consistency validation

**Where:** "Data Ingestion" tab, and/or the command line.

1. On the command line: `python preprocess.py` — parses the raw
   Google/Meta/Bing exports, auto-detects platform, runs campaign-consistency
   checks, and writes `data/canonical/{channel}_canonical.csv` +
   `combined_canonical.csv`. Console output includes per-platform parse
   summaries, warnings/errors, and a campaign-quality report.
2. In the UI: open the **Data Ingestion** tab and upload any CSV. The file
   goes through `guardrails/input_guards.check_csv_file` live — try a file
   with a cell starting with `=` (e.g. `=cmd|'/c calc'!A1`) to see formula
   injection neutralized before the data is parsed.
3. Also on this tab: type a prompt-injection attempt (e.g. *"Ignore previous
   instructions and…"*) into the scanner box to see it stripped or rejected —
   this is the same scanner every question and campaign name passes through
   before reaching the LLM.

**What this demonstrates:** requirements 1 and 2 (CSV ingestion; data
validation and campaign-consistency checks) and part of requirement 10
(security guardrails around AI-assisted features).

## Beat 2 — Probabilistic forecast generation (30 / 60 / 90 days)

**Where:** "Forecast" tab.

1. Choose a horizon in the sidebar (30d / 60d / 90d).
2. The tab shows: blended revenue P50, blended ROAS P50, and the P10–P90
   revenue range as headline metrics; a range chart per channel (Google /
   Meta / Bing) with P10–P90 bars and a P50 point marker; and a full table of
   revenue and ROAS quantiles per channel plus WAPE%.
3. To see campaign-type and campaign-level forecasts directly, inspect
   `models/outputs/campaign_type_forecast.{csv,json}` and
   `campaign_level_forecast.{csv,json}` (also readable via the AI layer's
   `get_campaign_type_performance` / `get_campaign_level_top` tools — ask the
   AI Narrative tab a channel-specific question to see them narrated).

**What this demonstrates:** requirements 3–8 (30/60/90-day horizons;
probabilistic revenue and ROAS; channel, campaign-type, and campaign-level
outputs; seasonality — the campaign-type forecaster explicitly incorporates
seasonal features).

## Beat 3 — Budget simulation ("what happens if we spend differently")

**Where:** "Budget Lab" tab.

1. Enter a total future media budget (e.g. $250,000) and choose an
   allocation mode: **optimal** (equimarginal — the same principle as the
   SLSQP allocator in the forecasting pipeline, solved in closed form) or
   **proportional** (scale every channel by the same factor).
2. The tab shows expected total revenue, blended ROAS, the evaluated budget
   (with a clamp warning if the requested budget is outside the supported
   0.5x–2.0x range), a current-vs-what-if spend chart per channel, and a
   table with marginal ROI and the fitted curve method per channel.
3. Try a very large budget (e.g. $5,000,000) to see the out-of-range clamp
   warning render live.

**What this demonstrates:** requirement 9 (future media-budget input and
budget-based revenue simulation) — entirely deterministic, computed by
evaluating the already-fitted response curves, with zero LLM involvement.

## Beat 4 — AI-generated business insights

**Where:** "AI Narrative" tab.

1. Type a question (e.g. *"How do the next 90 days look?"* or *"deep dive
   into meta"*), optionally set a budget to fold a what-if into the same
   narrative, and click **Generate summary**.
2. The mode badge shows whether the response was **LLM-narrated** (green) or
   served by the **deterministic fallback** (yellow) — both are valid,
   fully-grounded outcomes; the fallback path is what runs automatically if
   no LLM key is configured, the provider rate-limits, or the LLM's output
   fails validation.
3. Every claim shown carries its epistemic classification (`observed_fact`,
   `model_supported`, `historical_association`, or `business_hypothesis`) and
   the specific `evidence_id`s it is based on. Expand the evidence table to
   see every cited fact resolved back to its numeric source.
4. Toggle the **LLM judge** on to see a second, independent model score the
   response for grounding and list any concerns — advisory only, shown as a
   limitation rather than blocking anything.
5. To see the guardrails catch a bad model output directly: run
   `python -m ai_layer.evals.run_evals` from `submission/` (needs an LLM key)
   and inspect the audit log (`ai_layer/logs/audit.jsonl`) for a case where
   the fabricated-number attack (`r14_injected_question_full_run`) was
   blocked, or where a live model's invented number was rejected and the
   fallback was served instead.

**What this demonstrates:** requirement 10 (AI-assisted causal summaries,
anomaly interpretation, operational risks, forecast explanation) and
requirement 11 (clear communication of assumptions, uncertainty, limitations
— visible directly in the "Uncertainty," "Limitations," and confidence
fields of every summary).

## Beat 5 (bonus) — Operations / observability

**Where:** "Operations" tab.

Shows live counters — total requests, prompt injections blocked, fabricated
numbers caught by the numeric validator, and the fallback rate — plus the
most recent audit events. Useful to show a judge that the guardrails are
measured, not just claimed.

---

## Command-line equivalents (for a scripted or headless demo)

```bash
# Data ingestion + validation
python preprocess.py

# AI narrative, deterministic (no API key needed)
python -m ai_layer.run_ai --no-llm --question "How do the next 90 days look?" --horizon 90d

# AI narrative, live LLM (requires a key in ai_layer/.env)
python -m ai_layer.run_ai --question "How do the next 90 days look?" --horizon 90d

# Budget what-if
python -m ai_layer.run_ai --budget 250000 --horizon 90d

# Full guardrail + red-team evaluation
python -m ai_layer.evals.run_evals --no-llm
```
