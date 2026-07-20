# Assumptions and Limitations

Honest, consolidated list — organized by layer. Nothing here is hidden inside
code comments only; anything that materially affects how a forecast or
recommendation should be interpreted is stated plainly.

## Data & attribution

- **Existing attribution is treated as the source of truth**, as the
  challenge requires. No custom multi-touch/first-click/last-click/data-driven
  attribution model and no Media Mix Model were built. If the platforms'
  underlying attribution changes (e.g. a Google Ads attribution-window
  change), forecasts will reflect that change rather than correct for it.
- **Meta's `conversion` column** has no explicit definition in the raw export;
  based on the observed value ranges it is treated as a **revenue/conversion
  value** field (not a conversion count) throughout the pipeline — a
  judgment call the parsing layer makes explicit rather than silently
  assuming.
- **Meta campaign types are inferred from campaign-name patterns**
  (`Prospecting_DPA`, `Remarketing_Brand`, etc.), since Meta's export has no
  native campaign-type column. A campaign whose name doesn't match the known
  patterns will not be correctly typed.
- **Google `campaign_budget_amount` is a configured limit, not actual
  spend** — actual spend is `metrics_cost_micros / 1,000,000`; the two are
  never conflated in the pipeline.

## Forecasting

- **Point forecasts are never shown alone** — every revenue/ROAS figure the
  system produces is a P10/P50/P90 range, calibrated via conformal
  prediction on held-out data, not a raw quantile-regression output taken at
  face value.
- **Campaign-type and campaign-level forecasts are top-down, not
  independently modeled.** They inherit the channel-level forecast's
  uncertainty and seasonality via historical revenue share; they are not
  separate models with their own error characteristics. Campaigns flagged
  `high_cv` or `new_campaign` in `campaign_level_forecast.json` should be
  read with additional caution — very short history means a share estimate
  is unstable.
- **A known aggregation artifact**: some aggregated quantile paths in
  `models/improvement3/outputs_v5/aggregate_revenue.csv` show quantile
  crossing (e.g. P10 slightly above P50 for a given channel/horizon). This is
  a documented side effect of summing independently-computed daily quantile
  paths rather than a data-entry error. The AI layer's evidence
  sanity-checks (`ai_layer/guardrails/output_guards.validate_evidence_bundles`)
  detect and log this in the audit trail rather than silently hiding it. A
  monotone-rearrangement post-processing step would resolve it and is a
  documented future improvement — deliberately not applied mid-hackathon to
  avoid touching the deployed forecaster's numeric behavior without full
  re-validation.
- **No cross-channel synergy/interaction effects.** Each channel's demand and
  response curve are modeled independently; the system does not model, for
  example, whether Google brand spend affects Meta remarketing efficiency.

## Budget simulation

- **Response curves are fit per channel, independently**, using the Hill
  S=1 (Michaelis-Menten) form specifically because it is concave everywhere
  and has only two parameters — chosen for economic safety over a more
  flexible but potentially non-monotonic fit (a raw tree-based curve was
  tried during development and rejected for exactly this reason).
- **Meta's curve is "pooled," not independently fitted** — its own isolated
  fit was numerically unstable (negative R²), so its saturation *shape* is
  borrowed from Google's better-identified curve while its own scale
  (current spend/revenue) is preserved. This is disclosed per-channel via
  `curve_method: "fitted"` vs `"pooled"` in every output and surfaced to the
  AI layer as a lower-confidence signal — it is not presented as equally
  certain as a directly fitted curve.
- **Allocation and what-if evaluation are bounded to 0.5x-2.0x of each
  channel's current spend**, matching the fitted curves' observed data
  range. A budget that implies a channel should move outside this band is
  **clamped**, not extrapolated — the system will tell the user this
  happened rather than silently guessing beyond the data it has seen. This
  means very large "what if we increased Google 10x" style questions return
  the 2.0x-bounded answer, explicitly flagged, not a genuine 10x projection.
- **Uncertainty bands on the allocation use a parametric approximation**
  (±1.28σ on the curve's `K` parameter from its fit covariance, ≈80% CI), not
  a full resampling of the underlying sweep — an earlier resampling-based
  approach produced implausible bands (0% for one channel, 208% for another)
  and was replaced.

## AI Decision-Intelligence layer

- **The LLM never computes a number and never has direct data access.** It
  narrates evidence that deterministic code already computed; every number
  it states is checked against that evidence after generation, and
  fabricated numbers are dropped before the summary is shown, not corrected
  or approximated.
- **No verified causal inference is performed or claimed.** The dataset has
  no randomized interventions, so no causal-inference method (causal graphs,
  propensity scoring, double machine learning, uplift modeling, synthetic
  controls) would be methodologically defensible here, and none is used.
  Every explanatory claim is classified as an observed fact, a model
  attribution, a historical association, or an explicitly hedged business
  hypothesis — never as established causation.
- **Explainability is model-level, not per-prediction.** Feature importance
  is gain-based (from the trained boosters), not SHAP — a deliberate scope
  decision (see `technical_documentation.md` §30.11) because the narratives
  answer "what drove this model's forecasts overall," which gain importance
  answers directly; a SHAP hook exists in the code but is not wired into the
  live pipeline.
- **LLM narration depends on an external API** (default: Groq's free tier),
  which has a shared daily token quota. Under heavy use the system will
  correctly fall back to the deterministic, evidence-only summary rather
  than fail — this was observed and verified during development (see the
  eval-run history in the audit log) and is by design, not a bug. Running a
  local model via Ollama removes this dependency entirely.
- **The LLM-as-judge is advisory only** and does not gate output; a low
  judge score is surfaced as a limitation string, never used to block or
  silently rewrite a response.

## Engineering / operational scope (explicitly out of scope for this prototype)

The following are documented as production considerations, not built, because
a single-user hackathon prototype has no tenants and no public network
surface to protect — building them here would add complexity without demo
value, per this project's own design principle of not forcing components
that don't solve a real problem the system currently has:

- Authentication / role-based access control
- Multi-tenant / per-client data isolation
- A persistent database (the system uses flat CSV/JSON artifacts and a local
  JSONL audit log)
- Encryption at rest, container/dependency vulnerability scanning
- Centralized log aggregation across multiple instances
- Automatic model retraining / drift monitoring on a schedule

## Reproducibility note

The full model-training pipeline (per-channel baseline → quantile model →
ensembling, for all three channels, plus budget-simulation curve fitting) was
run once during development and its outputs are included as artifacts in
this submission so the prototype is immediately runnable. Re-running the
entire training pipeline from raw data end-to-end takes materially longer
than inspecting the AI layer and Streamlit app against the included
artifacts, and is not required to evaluate the working prototype — see
`README.md` for which parts are safe to skip versus fully reproducible.
