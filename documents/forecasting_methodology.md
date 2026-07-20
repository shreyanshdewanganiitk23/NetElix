# Forecasting Methodology (Summary)

A focused summary of how forecasts are produced. Full derivations, evaluation
tables, and the theoretical appendix live in `technical_documentation.md`
(sections 1-29); this document is the concise version for reviewers who want
the methodology without reading the full reference.

## 1. Per-channel modeling, not one global model

Google, Meta, and Bing are modeled **separately** — different schemas,
different metrics, different campaign structures, and (per the challenge's
own dataset analysis) a single model across all three would blur these
differences rather than respect them. Each channel goes through:

1. **Baseline** — Holt-Winters ETS for Google/Meta (regular daily series);
   Croston-SBA for Bing, whose revenue is intermittent/zero-inflated
   (`forecasting/models/shared/intermittent.py`).
2. **Quantile regression** — XGBoost trained on engineered features
   (lags, rolling stats, day-of-week/month/quarter, Fourier seasonal terms,
   spend-derived ratios) with pinball loss at the P10/P50/P90 quantiles.
3. **Conformal calibration** — EnCQR (ensemble conformal quantile regression)
   and adaptive conformal inference (`forecasting/models/shared/encqr.py`,
   `aci.py`) tighten/widen the raw quantile bands so their empirical coverage
   matches the nominal 80% interval on held-out data, rather than trusting
   the quantile regressor's bands as-is.
4. **Meta-specific ensembling** — Meta's data is noisier (higher sparsity,
   campaign-type churn between train and test); `forecast_v5`/`v6` blend
   multiple candidate models rather than relying on one.

Why gradient-boosted quantile regression over deep learning: deep-learning
variants (TFT, N-HiTS — see `experiments/research_v6_known_future_spend/`)
were evaluated and did not outperform the boosted-tree baseline at this
dataset size; the simpler, more auditable approach was kept for production.

## 2. How P10/P50/P90 are produced and what they mean

Each channel's daily model produces a **calibrated prediction interval**, not
just a raw quantile-regression output — the conformal step is what makes the
P10-P90 band an honest ~80% interval rather than an optimistic one. These
daily quantiles are then aggregated (not simply averaged) into 30/60/90-day
period totals through the coherent-aggregation step below, since summing
independent daily quantiles directly would understate the true aggregate
uncertainty.

## 3. Coherent aggregation to a blended forecast

`forecasting/models/improvement3/` reconciles the three channel forecasts
into one blended P10/P50/P90 revenue and ROAS series using Monte Carlo
sampling across the channels' predictive distributions, summed to the
30/60/90-day windows. Blended ROAS is **derived**, not separately modeled:
`Blended ROAS = Total Revenue / Total Spend` across channels, matching the
challenge's own recommended strategy ("do NOT necessarily train separate ROAS
models").

## 4. Campaign-type and campaign-level forecasting (hierarchical, top-down)

Neither level is modeled with its own from-scratch model — both are derived
top-down from the channel-level forecast, which keeps the system consistent
(campaign-level numbers always sum to the campaign-type number, which always
sums to the channel number) and avoids training dozens of small, noisy
per-campaign models:

- **Campaign-type**: `campaign_type_forecast.py` aggregates each campaign
  type's historical share of channel revenue and applies it to the channel
  forecast, **with explicit seasonality** — the only level the challenge
  explicitly mandates seasonality for. Meta has no native campaign-type
  column; types are inferred from campaign-name patterns (e.g.
  `Prospecting_DPA`, `Remarketing_Brand`) as documented in the parsing layer.
- **Campaign-level**: `campaign_level_forecast.py` applies the same
  top-down share logic one level deeper, using each campaign's historical
  share of its campaign-type's revenue. Campaigns with high coefficient of
  variation or very short history (new campaigns) are flagged (`high_cv`,
  `new_campaign`) rather than silently forecast with false precision.

## 5. Seasonality treatment

Fourier seasonal terms and calendar features (day-of-week, month, quarter,
week-of-year) are included in the channel-level quantile models, and monthly
seasonal indices/STL decomposition were used during EDA to confirm which
channels show meaningful seasonal structure. Seasonality is applied
explicitly at the campaign-type level per the challenge's specific
requirement, and propagates naturally to campaign-level forecasts through the
top-down share mechanism.

## 6. Sparse data, zero-revenue, and anomaly handling

- **Bing** has substantial zero-revenue days; Croston-SBA (built for
  intermittent demand) is the baseline, and a Tweedie regression variant was
  evaluated but underperformed (documented as a failed approach in
  `technical_documentation.md` section 26 — kept transparent rather than
  hidden).
- **Zero/near-zero spend or revenue rows** are retained (not dropped) so the
  models see true periods of inactivity rather than an artificially smoothed
  series.
- **Anomaly/regime detection** — `models/budget_simulation/seasonal_regime.py`
  tracks each channel's rolling 28-day ROAS against its training-period
  P25/P75 band and flags LOW/HIGH/NORMAL regimes; this is what the AI layer's
  "anomaly" narrative is grounded in — it is a rule-based detector, not an
  LLM judgment call.

## 7. Budget simulation methodology

- **Response curves**: Hill S=1 (Michaelis-Menten,
  `r(spend) = Vmax * spend / (K + spend)`) fitted per channel from
  decile-binned spend/revenue sweeps — chosen specifically because it is
  concave everywhere (matching the economic prior that marginal returns
  diminish) and has only two interpretable parameters (`Vmax`, half-saturation
  `K`). An earlier attempt at raw tree-based response curves was found to be
  "economically unsafe" (non-monotonic, could recommend cutting a channel to
  zero) and was replaced with this parametric form.
- **Sparse-channel pooling**: when a channel's own curve fit is unstable
  (e.g. Meta's isolated fit had negative R²), its saturation *shape*
  (`knee_ratio`) is borrowed from a channel with a well-identified fit
  (Google), while its own scale (`Vmax`, current spend/revenue) is preserved
  — documented transparently as `curve_method: "pooled"` vs `"fitted"` in
  every output, and surfaced to the AI layer as a lower-confidence signal.
- **Allocation**: SLSQP maximizes total expected revenue subject to a total
  budget constraint and per-channel bounds (0.5x-2.0x of current spend, to
  avoid extrapolating past observed data); at the optimum, interior channels'
  marginal ROI converges to a common shadow price (verified numerically as
  `equimarginal_verified`).
- **Uncertainty on the allocation**: parametric confidence bands on `K` (from
  the curve-fit covariance matrix, ±1.28σ ≈ 80% CI) propagate into revenue
  bands per channel and in total — not a naive resampling of the sweep data,
  which was found to produce absurd bands (0% for Google, 208% for Meta) in
  an earlier iteration.
- **Validation**: a true out-of-sample holdout backtest (fit on train+val,
  evaluate on a held-out val window never used in fitting) confirms the
  curves generalize; a counterfactual backtest additionally quantifies how
  much revenue the actual historical spend split left on the table relative
  to the model-optimal split at the same budget.
- **What-if evaluation** (used live by the AI layer): given any user-supplied
  total budget, the already-fitted curves are evaluated in closed form via
  bisection on the shared marginal-ROI shadow price — the same equimarginal
  principle as the allocator, without re-fitting anything.

## 8. Evaluation metrics used

Point-forecast accuracy: MAE, RMSE, MAPE, sMAPE, WAPE, RMSSE, R². Probabilistic
accuracy: pinball loss (per quantile), approximate CRPS, empirical coverage
of the P10-P90 interval, and the Winkler score (penalizes both interval width
and coverage misses). ROAS error is tracked directly since it is one of the
two primary business metrics the challenge asks for. Full formulas and
per-channel results: `technical_documentation.md` section 21 and section 25.

## 9. What was explicitly NOT built (per challenge constraint)

No custom multi-touch, first-click, last-click, or data-driven attribution
model, and no full Media Mix Model. The existing per-platform attributed
`conversions_value` / `spend` / `conversion` figures are treated as the
source of truth throughout, exactly as the challenge specifies.
