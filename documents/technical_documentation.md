# NetElix AIgnition 3.0 Forecasting System

Complete Technical, Educational, and Research Documentation

Project root: `/nuvodata/User_data/neeraj/NetElix/NetElix`

This document explains the NetElix project from raw advertising exports to final deployment-level forecasting, probabilistic uncertainty, coherent ROAS reporting, and budget simulation. It is written as a technical manual, research report, experiment logbook, and learning resource for a reader who knows basic machine learning but has not worked through this codebase before.

---

## 1. Executive Summary

### Objective

The project solves a marketing forecasting problem for ecommerce advertising data from Google Ads, Meta Ads, and Microsoft/Bing Ads. The goal is not just to predict a single revenue number. The system must produce probabilistic, business-ready forecasts and answer budget-planning questions such as:

- What revenue range should we expect over the next 30, 60, and 90 days?
- What is blended ROAS across all channels?
- How much revenue and ROAS should each channel, campaign type, and campaign contribute?
- What happens if the future media budget changes?
- Where should incremental budget go?

### Business Motivation

Marketing agencies need forecasts for budget planning, client communication, and risk management. Point forecasts alone are dangerous because auction outcomes, campaign lifecycle changes, seasonality, and conversion volatility produce large uncertainty. A statement like "expected revenue is 1.02M" is less useful than "P10/P50/P90 revenue is 0.93M / 1.04M / 1.19M, and the lower-tail risk is concentrated in Meta."

### Final Outputs

The final system produces:

| Output | Where Generated | Meaning |
|---|---|---|
| Channel forecasts | `models/<channel>/outputs/forecast_*.csv` | Daily P10/P50/P90 and actuals by channel |
| Blended forecasts | `models/improvement3/outputs_v5/aggregate_revenue.csv` | 30/60/90-day coherent revenue |
| Blended ROAS | `models/improvement3/outputs_v5/aggregate_roas.csv` | Revenue paths divided by spend |
| Campaign-type forecasts | `models/outputs/campaign_type_forecast.csv` | 30/60/90-day revenue and ROAS by type |
| Campaign forecasts | `models/outputs/campaign_level_forecast.csv` | Top-down campaign-level ranges |
| Budget simulations | `models/budget_simulation/outputs/*` | Response curves, allocation, frontiers, uncertainty |
| LLM narrative payload | `models/budget_simulation/outputs/llm_payload.json` | Structured facts for business explanation |

### Major Challenges

1. Strong seasonality, especially Q4 revenue spikes.
2. Different platform schemas and units.
3. Meta has no explicit campaign-type column and ambiguous conversion/revenue semantics.
4. Bing has 85% row-level zero revenue, so normal regression is fragile.
5. Google SHOPPING had a major ROAS regime shift.
6. Teacher-forced revenue lag features initially made forecasts look better than a true 90-day deployment would allow.
7. Budget simulation needs causal-sounding spend-response curves, but the data are observational and confounded.

### Final Achievements

- Built a validated canonical parser and data-quality layer.
- Built EDA, feature engineering, and baseline analysis.
- Built per-channel probabilistic forecasting models using XGBoost quantile regressors, ETS, intermittent-demand methods, conformal calibration, and recursive inference.
- Built an honest coherent blended ROAS engine where the point forecast is sum-of-P50 and Monte Carlo is used for intervals.
- Built a decoupled budget-simulation system with concave response curves and SLSQP allocation.
- Documented negative experiments so future work avoids repeating dead ends.

### Overall Workflow

```mermaid
flowchart TD
    A[Raw platform CSVs] --> B[Platform parsers]
    B --> C[Canonical schema]
    C --> D[EDA and feature store]
    D --> E[Channel forecasting models]
    E --> F[Calibration: CQR, EnCQR, ACI]
    F --> G[Recursive deployable forecasts]
    F --> H[Coherent blended ROAS engine]
    C --> I[Budget response model]
    I --> J[Scenario sweep]
    J --> K[Concave Hill curve fitting]
    K --> L[SLSQP allocator]
    L --> M[Budget recommendations and LLM payload]
```

---

## 2. Project Overview

### Problem Solved

The project forecasts attributed ecommerce revenue from paid media channels and derives ROAS. The provided attribution is treated as the source of truth. The project does not build a custom attribution model or a full media mix model. Instead, it uses the already-attributed revenue to forecast future outcomes.

The core forecasting target is:

```text
future attributed revenue
```

ROAS is derived:

```text
ROAS = revenue / spend
```

This distinction matters. ROAS is a ratio and can become unstable when spend is small. Modeling revenue directly and deriving ROAS from revenue and spend gives cleaner probabilistic outputs.

### Why Marketing Revenue Forecasting Is Difficult

Marketing revenue is difficult because:

- Demand is seasonal.
- Campaigns start, stop, and change.
- Budget and spend are not purely causal; marketers spend more when demand is high.
- Conversion values are noisy and delayed.
- Low-volume channels have many zero-revenue days.
- Campaign performance can shift for reasons not present in the historical data.

### Why Probabilistic Forecasting Was Needed

The challenge required probabilistic ranges. The project uses P10/P50/P90:

- P10: pessimistic lower bound. About 10% of outcomes should fall below this if calibrated.
- P50: median forecast. Half of outcomes should fall above and half below.
- P90: optimistic upper bound. About 10% of outcomes should exceed this if calibrated.

Business interpretation:

- P50 supports planning.
- P10 supports downside risk.
- P90 supports upside opportunity.
- Coverage tells whether intervals are honest.

### Why Channel-Wise Modeling Was Required

Google, Meta, and Bing are structurally different.

| Channel | Main Challenge | Modeling Implication |
|---|---|---|
| Google | Strong scale, seasonality, SHOPPING regime shift | XGBoost quantile plus recursive correction |
| Meta | Campaign churn, sparse survivors, ambiguous conversion field | Ensemble and recursive bottom-up handling |
| Bing | 85% zero revenue rows, Search dominates | Intermittent-demand methods and ACI |

A single mega-model would blur these differences.

### Why Budget Simulation Was Important

Forecasting answers "what will happen if the future looks like the current plan?" Budget simulation answers "what if we change the media plan?"

Budget simulation needs a response curve:

```text
spend -> revenue
```

Business questions:

- What if Google spend increases 20%?
- What if Meta is cut by 30%?
- Which channel has the highest marginal ROI?
- What allocation maximizes revenue at the same total budget?

---

## 3. Codebase Architecture

### Repository Layout

```text
NetElix/
  preprocess.py
  hackathoncontext.txt
  clauderesearch.md
  budgetresearch.md
  reports/
  analysis/
  data/
  experiments/
  models/
```

### Main Folders

| Path | Purpose | Inputs | Outputs |
|---|---|---|---|
| `data/raw/` | Original platform exports | Google, Meta, Bing CSVs | Raw data for parsers |
| `data/preprocessing_pasing_code/` | Parser package | Raw CSVs | ParseResult objects and canonical DataFrames |
| `data/canonical/` | Clean standardized data | Parser outputs | `*_canonical.csv`, `combined_canonical.csv` |
| `analysis/` | EDA and feature analysis | Canonical data | Plots, feature store, EDA notes |
| `models/shared/` | Reusable modeling tools | DataFrames, arrays | Features, metrics, calibration, splits |
| `models/google/` | Google forecast models | Google canonical data | Forecasts, metrics, XGB boosters |
| `models/meta/` | Meta forecast models | Meta canonical data | Forecasts, ensembles, metrics |
| `models/bing/` | Bing forecast models | Bing canonical data | Intermittent forecasts, metrics |
| `models/improvement3/` | Coherent blended forecasts | Channel forecasts | Blended revenue, ROAS, contribution outputs |
| `models/budget_simulation/` | Spend-response and allocation | Canonical data, model forecasts | Curves, allocators, frontiers |
| `experiments/` | Research iterations | Existing model outputs | Experiment forecasts and metrics |
| `reports/` | Documentation | Analysis findings | Preprocessing docs |

### Important Scripts and Their Roles

| File | Purpose | Key Dependencies |
|---|---|---|
| `preprocess.py` | Runs all platform parsers and writes canonical CSVs | `DataLoader` |
| `analysis/01_eda.py` | Generates EDA plots | pandas, matplotlib, statsmodels |
| `analysis/02_features.py` | Builds feature store and feature diagnostics | pandas, scipy, seaborn |
| `models/shared/features.py` | Production feature builder | saturation helpers |
| `models/shared/metrics.py` | Evaluation metrics | numpy |
| `models/shared/splits.py` | Train/val/test date boundaries | pandas |
| `models/shared/encqr.py` | Ensemble conformal quantile calibration | xgboost |
| `models/shared/aci.py` | Adaptive conformal inference and bias correction | numpy |
| `models/shared/intermittent.py` | Croston/SBA/TSB helpers | numpy |
| `models/google/baseline.py` | Google ETS and XGBoost quantile baseline | shared features, metrics |
| `models/google/forecast_v5.py` | Google nowcast layer with bias correction and ACI | baseline outputs |
| `models/google/forecast_v6.py` | Deployable recursive multi-step Google forecast | XGB boosters, ACI |
| `models/meta/baseline.py` | Meta ETS and XGBoost baseline | shared features |
| `models/meta/ensemble_v2.py` | Meta ETS-XGB blend with asymmetric conformal intervals | baseline outputs |
| `models/meta/forecast_v6.py` | Deployable recursive bottom-up Meta forecast | XGB boosters, ACI |
| `models/bing/improved.py` | Bing intermittent ensemble and weekly XGB experiment | intermittent helpers |
| `models/bing/forecast_v5.py` | Bing ACI interval recalibration | improved output |
| `models/improvement3/coherent_forecast_v5.py` | Honest blended sum-of-P50 and MC intervals | channel forecasts |
| `models/budget_simulation/response_model.py` | Decoupled constrained response boosters | shared saturation, XGBoost |
| `models/budget_simulation/scenario_forecast.py` | Runs spend-multiplier scenarios | response boosters |
| `models/budget_simulation/fit_response_curves.py` | Fits concave Hill curves to scenario points | scipy |
| `models/budget_simulation/allocate.py` | SLSQP channel allocation | fitted curves |
| `models/budget_simulation/uncertainty.py` | Parametric K uncertainty bands | fitted curves |
| `models/budget_simulation/efficient_frontier.py` | Revenue frontier across budget levels | allocator logic |
| `models/budget_simulation/llm_hook.py` | Creates structured narrative JSON | allocation outputs |

### Pipeline Flow

```mermaid
flowchart LR
    raw[Raw CSVs] --> parse[Parsers]
    parse --> canon[Canonical CSVs]
    canon --> eda[EDA]
    canon --> feat[Feature Builder]
    feat --> chmodels[Channel Models]
    chmodels --> cal[Calibration]
    cal --> blend[Blended Forecast]
    canon --> response[Response Model]
    response --> sweep[Scenario Sweep]
    sweep --> curves[Hill Curves]
    curves --> alloc[Allocator]
```

---

## 4. Data Sources

### Canonical Schema

Every platform is transformed to:

| Column | Meaning |
|---|---|
| `date` | Daily date |
| `channel` | `google`, `meta`, or `bing` |
| `campaign_id` | Native platform campaign identifier |
| `campaign_name` | Human-readable campaign name |
| `campaign_type` | Platform campaign type or inferred type |
| `spend` | Actual spend in currency units |
| `revenue` | Attributed revenue |
| `conversions` | Conversion count if available |
| `clicks` | Clicks |
| `impressions` | Impressions |
| `budget` | Configured daily budget |

### Google Ads

Raw columns include:

- `campaign_id`
- `segments_date`
- `metrics_clicks`
- `metrics_conversions`
- `metrics_cost_micros`
- `metrics_impressions`
- `metrics_video_views`
- `metrics_conversions_value`
- `campaign_advertising_channel_type`
- `campaign_budget_amount`
- `campaign_name`

Important semantics:

- `metrics_cost_micros` is spend in micros, so spend = `metrics_cost_micros / 1,000,000`.
- `metrics_conversions_value` is ecommerce attributed revenue.
- `metrics_conversions` can be fractional because attribution credit can be split.
- `campaign_advertising_channel_type` gives campaign type such as `SEARCH`, `SHOPPING`, `PERFORMANCE_MAX`, `DISPLAY`, `VIDEO`, `DEMAND_GEN`.

Business meaning:

- Spend measures investment.
- Revenue measures attributed return.
- ROAS = revenue/spend measures efficiency.
- Campaign type explains different behavior patterns.

Google canonical facts:

- 19,272 rows.
- Date range 2024-01-01 to 2026-06-04.
- 92 campaigns.
- Spend about 1.946M.
- Revenue about 9.267M.
- ROAS about 4.76x.

### Meta Ads

Raw columns include:

- `campaign_id`
- `date_start`
- `cpc`
- `cpm`
- `ctr`
- `reach`
- `spend`
- `clicks`
- `impressions`
- `conversion`
- `daily_budget`
- `campaign_name`

Important issues:

1. The `conversion` column is ambiguous. Values are non-integer and high magnitude, so it is treated as revenue with medium confidence.
2. Meta has no explicit campaign-type column. Campaign type is inferred from `campaign_name`.
3. `reach` has many zeros and is not part of the canonical output.

Inferred campaign types include:

- `Generic`
- `Generic_Brand`
- `Prospecting_Brand`
- `Prospecting_DPA`
- `Prospecting_Adv_Plus`
- `Remarketing_Brand`
- `Remarketing_DPA`

Meta canonical facts:

- 3,417 rows.
- Date range 2024-05-23 to 2026-06-05.
- 16 campaigns.
- Spend about 196k.
- Revenue about 1.657M.
- ROAS about 8.44x.

### Bing Ads

Raw columns include:

- `CampaignId`
- `TimePeriod`
- `Revenue`
- `Spend`
- `Clicks`
- `Impressions`
- `Conversions`
- `CampaignType`
- `DailyBudget`
- `CampaignName`

Important semantics:

- `Revenue` is explicit attributed revenue.
- `Spend` is already in currency units.
- `CampaignType` is explicit, with values like `Search`, `Shopping`, `PerformanceMax`, `Audience`.

Bing canonical facts:

- 2,873 rows.
- Date range 2024-05-25 to 2026-06-05.
- 28 campaigns.
- Spend about 39k.
- Revenue about 172k.
- ROAS about 4.36x.
- Row-level zero-revenue rate about 84.8%.

### Important Derived Business Metrics

| Metric | Formula | Meaning |
|---|---|---|
| ROAS | `revenue / spend` | Revenue per unit spend |
| CTR | `clicks / impressions` | Ad engagement rate |
| CPC | `spend / clicks` | Cost per click |
| CPM | `1000 * spend / impressions` | Cost per thousand impressions |
| CVR | `conversions / clicks` | Conversion rate |
| AOV | `revenue / conversions` | Average order value proxy |
| Budget utilization | `spend / budget` | Whether campaigns are constrained |

---

## 5. Data Parsing Pipeline

### Parser Architecture

The parser package lives under `data/preprocessing_pasing_code/`.

```text
base.py      -> ParseResult, ParseMessage, Severity, quality reports
config.py    -> PlatformConfig and SchemaRegistry
detect.py    -> PlatformDetector
validate.py  -> validation, campaign consistency, ambiguity checks
google.py    -> GoogleParser
meta.py      -> MetaParser
bing.py      -> BingParser
loader.py    -> DataLoader
```

### Why This Architecture Was Used

Advertising exports are messy. Each platform uses different names, units, and meanings. A good parser separates:

- What a column is called.
- What a column means.
- How the column should be converted.
- Whether the mapping is trusted.

That is why schema meanings are declared in `PlatformConfig` instead of being buried inside parser code.

### Platform Detection

`PlatformDetector` scores input columns against each platform signature. It normalizes names by lowercasing and removing separators. This lets variants such as `CampaignName`, `campaign_name`, and `Campaign Name` resolve to the same conceptual field.

If skipped:

- A Google file could be parsed as Meta.
- Spend units could be wrong.
- Revenue could be assigned to the wrong column.

### ParseResult Architecture

Each parser returns a `ParseResult`, not just a DataFrame. It contains:

- canonical DataFrame,
- messages,
- errors,
- warnings,
- schema mapping,
- campaign quality report,
- ambiguous column reports.

This makes parsing auditable. The pipeline does not silently "fix" uncertain semantics without recording the decision.

### Validation Pipeline

Validation checks include:

- date parseability,
- missing dates,
- negative spend,
- null spend,
- negative revenue,
- null revenue,
- high zero-revenue rate,
- campaign ID presence,
- campaign type presence.

Theory intuition:

A forecasting model assumes rows are observations of the same kind. If dates, units, or campaign keys are inconsistent, the model learns artifacts rather than business patterns.

### Campaign Consistency Checks

Each `campaign_id` should map consistently to one campaign name and campaign type. If one ID maps to multiple names/types, grouping features and model targets become corrupted.

Business consequence if skipped:

- A campaign could appear to change type.
- Revenue history could be assigned to the wrong group.
- Campaign-level forecasts would be incoherent.

### Parsing Steps by Platform

#### Google

1. Normalize column names.
2. Convert `segments_date` to `date`.
3. Convert spend from micros.
4. Map `metrics_conversions_value` to revenue.
5. Keep fractional conversions.
6. Use explicit channel type.
7. Write canonical fields.

#### Meta

1. Normalize column names.
2. Convert `date_start` to `date`.
3. Map `spend` directly.
4. Treat `conversion` as revenue with warning.
5. Set canonical `conversions` to missing because revenue and conversion count cannot be separated.
6. Infer campaign type from campaign name.
7. Map `daily_budget` to budget.

#### Bing

1. Normalize PascalCase names.
2. Map `TimePeriod` to date.
3. Map `Revenue`, `Spend`, `Clicks`, `Impressions`, `Conversions`, `CampaignType`, `DailyBudget`, `CampaignName`.
4. Flag high zero-revenue behavior as data characteristic, not error.

### Duplicate Handling

The final canonical output is sorted by date, channel, and campaign. Duplicate-like problems are handled during the data standardization and validation process by ensuring canonical row identity is stable at daily campaign granularity. If duplicate records were allowed to remain, spend and revenue would be double-counted and ROAS would be biased.

---

## 6. Data Cleaning

Cleaning transforms raw advertising exports into modeling-safe time series.

### Missing Values

What was done:

- Revenue and spend are filled or validated depending on platform semantics.
- Missing Meta conversions are accepted because Meta `conversion` was mapped to revenue.
- Missing budgets are allowed because budget is a planning/configuration field.

Why:

Tree models and time-series models need numeric inputs. But filling missing values without understanding meaning can create false observations. The project fills only where a business interpretation is safe.

### Unit Normalization

Google cost is stored in micros:

```text
spend = metrics_cost_micros / 1,000,000
```

If skipped, Google spend would be one million times too large, making ROAS near zero and destroying the spend-response relationship.

### Datetime Handling

All platforms are converted to daily dates. Forecasting uses daily rows and later aggregates to 30/60/90-day windows.

Theoretical reason:

Time-series features such as lags, rolling means, Fourier terms, and seasonality require a clean temporal index.

### Campaign Type Standardization

Google and Bing provide explicit campaign type. Meta needs regex-based inference from campaign names.

If skipped:

- Meta could only be modeled at channel level.
- Campaign-type outputs required by the task would be unavailable.

### Outliers

EDA identified major spikes, especially around Black Friday and Q4. These were not blindly removed because they are business-real seasonal events. Removing them would teach the model that the most important revenue periods do not exist.

### Zero Revenue

Zero revenue is preserved. This is especially important for Bing. A zero-revenue row is not necessarily bad data; it often means clicks happened but no attributed conversion occurred that day.

### Invalid Campaigns

Campaign consistency checks found no severe campaign-ID issues in the canonical datasets. If invalid mappings appeared, they would need correction before model training.

---

## 7. Exploratory Data Analysis

EDA was performed mainly in `analysis/01_eda.py` and documented in `analysis/baseline_recommendation.md`.

### Generated EDA Artifacts

| Plot | Purpose |
|---|---|
| `01_daily_revenue_spend.png` | Daily revenue and spend by channel |
| `02_monthly_seasonal_index.png` | Monthly seasonality |
| `03_dow_patterns.png` | Day-of-week behavior |
| `04_campaign_type_revenue.png` | Monthly revenue by campaign type |
| `05_yoy_overlay_google.png` | Google year-over-year seasonality |
| `06_stl_decomposition_google.png` | Trend/seasonal/residual decomposition |
| `07_acf_pacf_google.png` | Autocorrelation diagnostics |
| `08_spend_revenue_scatter.png` | Spend-revenue relationship |
| `09_roas_distributions.png` | ROAS distribution by channel/type |
| `10_adi_cv2_quadrant.png` | Intermittency classification |
| `11_zero_revenue_budget_util.png` | Zero revenue and budget utilization |
| `12_revenue_concentration.png` | Pareto concentration |
| `13_composition_charts.png` | Spend/revenue composition |
| `14_outlier_scan.png` | Outlier spikes |

### Revenue Analysis

What was done:

Revenue was aggregated by date, channel, and campaign type.

Why:

Revenue is the primary forecast target. Before modeling, we need to know whether it is smooth, seasonal, sparse, skewed, or concentrated.

Findings:

- Google dominates blended revenue.
- Google has very strong Q4 peaks.
- Bing revenue is sparse and spike-driven.
- Meta revenue is meaningful but affected by campaign lifecycle churn.

Business meaning:

Google is the main driver of blended forecast accuracy. Bing has low blended contribution but high uncertainty. Meta matters because its performance regime changes.

### Spend Analysis

What was done:

Spend was plotted against revenue and summarized by channel/type.

Theory:

Spend is an exogenous driver but not a clean causal variable. Marketers often increase spend when demand is already high, causing confounding.

Findings:

- Google spend and revenue have a strong positive relationship.
- Google Display/Video spend generated near-zero revenue.
- Bing spend has noisy returns because conversion events are sparse.

### Conversion Analysis

Google and Bing have conversion columns. Meta conversion was treated as revenue, not count. Conversion count matters because it helps explain whether revenue changes are volume-driven or value-driven, but the final core target remained revenue.

### ROAS Analysis

ROAS was analyzed as:

```text
ROAS = revenue / spend
```

Why:

ROAS is the key business efficiency metric. However, it is unstable when spend is tiny, so it was used for analysis and reporting rather than as the main forecast target.

Findings:

- Google SHOPPING had large ROAS shifts.
- Meta had high historical ROAS but lifecycle instability.
- Bing Search had most Bing revenue.

### Impression and Click Analysis

Impressions and clicks were used to derive CTR, CPC, CPM, and lagged engagement features.

Business intuition:

Clicks and impressions represent demand and engagement upstream of revenue. They can help explain revenue changes, but future clicks/impressions are not necessarily known at forecast time.

### CPC, CPM, CTR, CPA

Definitions:

```text
CPC = spend / clicks
CPM = 1000 * spend / impressions
CTR = clicks / impressions
CPA = spend / conversions
```

Why useful:

- CTR measures ad attractiveness.
- CPC measures auction cost.
- CPM measures reach cost.
- CPA measures cost efficiency per conversion.

Limitation:

These ratios can explode when denominators are small, so zero-safe handling is needed.

### Seasonality

Monthly seasonal indices showed Q4 dominates. The project found December and November much stronger than June.

Modeling impact:

- Fourier terms were added.
- Calendar fields were used.
- Rolling-origin CV included pre-Q4 folds.

### Anomalies and Outliers

Revenue spikes around Black Friday and December were treated as real events. The model should learn them rather than delete them.

---

## 8. Time Series Analysis

### Trend Analysis

Trend analysis asks whether the average level changes over time. In the project, trend was represented by `trend_index` and evaluated visually in time plots and decomposition.

Formula:

```text
trend_index = date - first_date
```

Why useful:

Tree models do not extrapolate trend unless a trend feature is provided.

### Decomposition

STL decomposition separates a time series:

```text
y_t = trend_t + seasonal_t + residual_t
```

or multiplicatively:

```text
y_t = trend_t * seasonal_t * residual_t
```

Project use:

Google had enough data for decomposition. It confirmed seasonal spikes and residual volatility.

### Stationarity

A stationary series has stable mean and variance over time. Advertising revenue is not fully stationary because seasonality and campaign changes alter the distribution.

Practical implication:

Models need calendar, seasonality, and adaptive calibration. Static intervals fail when distribution shifts.

### Autocorrelation

Autocorrelation measures how related a series is to its past values:

```text
rho_k = Corr(y_t, y_{t-k})
```

Project use:

ACF/PACF plots justified lag features:

- `revenue_lag1`
- `revenue_lag7`
- `revenue_lag14`
- `revenue_lag28`
- `revenue_lag365`

### Rolling Statistics

Rolling means smooth noisy daily behavior:

```text
rolling_mean_7(t) = mean(y_{t-1}, ..., y_{t-7})
```

The shift by one day prevents same-day leakage.

Business meaning:

Recent average revenue is often more stable than yesterday alone.

---

## 9. Correlation Analysis

Feature correlation analysis was performed in `analysis/02_features.py`.

### Pearson Correlation

Pearson measures linear association:

```text
r = cov(X,Y) / (std(X) * std(Y))
```

It is sensitive to outliers and assumes approximately linear relationships.

### Spearman Correlation

Spearman measures monotonic rank association:

```text
rho = Pearson(rank(X), rank(Y))
```

It is better for skewed marketing data because it does not require linearity.

### Covariance

Covariance measures whether variables move together:

```text
cov(X,Y) = E[(X - mean(X))(Y - mean(Y))]
```

It is not scale-normalized, so it is harder to compare across features.

### Multicollinearity

Many time-series features are correlated:

- `revenue_lag1`
- `revenue_roll7_mean`
- `revenue_ewm7`

Tree models tolerate this better than linear models, but feature importance can become split across correlated predictors.

### Project Findings

Strong feature groups:

- revenue lags and rolling statistics,
- spend and adstock features,
- annual Fourier terms,
- campaign-type encodings.

Modeling impact:

The production feature builder includes calendar, Fourier, spend/adstock, lag, rolling, EWMA, ratio, and encoding features.

---

## 10. Feature Engineering

Feature engineering lives in `models/shared/features.py` and `analysis/02_features.py`.

### Calendar Features

| Feature | Formula | Why Useful |
|---|---|---|
| `month` | calendar month | Captures monthly seasonality |
| `quarter` | calendar quarter | Q4 behavior |
| `dow` | day of week | Weekly patterns |
| `is_weekend` | `dow >= 5` | Weekend effects |
| `is_q4` | quarter equals 4 | High shopping season |
| `is_eom` | day >= 28 | End-of-month effects |
| `day_of_year` | 1 to 366 | Smooth annual position |
| `trend_index` | days since first date | Long-run trend |

### Fourier Seasonality

Formula:

```text
sin_annual_k = sin(2*pi*k*day_of_year/365.25)
cos_annual_k = cos(2*pi*k*day_of_year/365.25)
```

Theory:

Fourier terms represent smooth periodic patterns. Unlike month one-hot variables, they create a continuous seasonal curve.

Project impact:

They helped encode Q4 peaks and June troughs.

### Holiday Flags

Features include:

- Black Friday/Cyber Monday window,
- Christmas/New Year window,
- Diwali window.

Business intuition:

Promotional periods create revenue spikes that normal lags may not anticipate.

### Spend Features

```text
log_spend = log(1 + spend)
```

Log transform reduces skew and makes multiplicative effects easier for models to learn.

### Adstock

Adstock models carryover:

```text
adstock_t = spend_t + theta * adstock_{t-1}
```

In budget simulation, a normalized version is used:

```text
adstock_t = (spend_t + theta * adstock_{t-1}) * (1 - theta)
```

Business intuition:

Ads can influence buyers after the day spend occurs.

### Saturation Feature

Budget simulation uses Hill S=1:

```text
sat_spend = adstock / (adstock + K)
```

Theory:

The function is increasing but concave. Early spend has high marginal return; later spend saturates.

Why useful:

Budget simulation must avoid unrealistic increasing returns forever.

### Lag Features

```text
revenue_lag7(t) = revenue(t-7)
```

Why useful:

Revenue is autocorrelated. Yesterday and last week are informative.

Limitation:

For true 90-day forecasts, future actual revenue is not available. This led to the v6 recursive inference fix.

### Rolling Features

```text
revenue_roll7_mean(t) = mean(revenue from t-7 to t-1)
```

Why useful:

Rolling features reduce noise and capture local level.

### EWMA Features

Exponentially weighted moving average:

```text
EWMA_t = alpha*y_{t-1} + (1-alpha)*EWMA_{t-1}
```

Why useful:

EWMA gives more weight to recent values while retaining older signal.

### Ratio Features

| Feature | Formula |
|---|---|
| ROAS | `revenue / spend` |
| CTR | `clicks / impressions` |
| CPC | `spend / clicks` |
| CPM | `1000 * spend / impressions` |
| CVR | `conversions / clicks` |
| AOV | `revenue / conversions` |

Practical limitation:

Ratios are unstable when denominator is zero or small. The code uses zero-safe handling and often lags ratio features.

### Campaign Encoding

`camp_type_enc` maps each campaign type to an integer ID. This lets tree models learn different baselines by campaign type.

### Channel and Campaign Aggregates

Analysis feature store includes channel-level and campaign-share features such as channel daily revenue and campaign revenue share. These help diagnose concentration and hierarchy.

---

## 11. Model Development Timeline

### Baseline Stage

Goal:

Build first working daily channel forecasts and establish benchmark difficulty.

Models:

- ETS for smoother channel series.
- Croston/SBA for intermittent Bing.
- XGBoost quantile models for campaign-type forecasting.

Findings:

- Google XGBoost beat ETS.
- Meta XGBoost beat ETS on point metrics but underforecasted aggregate revenue.
- Bing XGBoost degenerated due to zero inflation.

### Improvement 1: Bug Fixes and Optuna

Changes:

- Switched to XGBoost low-level API.
- Added Optuna tuning.
- Added CQR calibration.
- Dropped bad Meta `type_rev_lag365`.
- Fixed Bing two-stage idea.

Results:

- Google WAPE improved to about 33.4%.
- Meta WAPE improved to about 52.1%.
- Bing remained difficult due to sparsity.

Conclusion:

Tuned shallow XGBoost trees worked well for Google and Meta.

### Improvement 2: EnCQR and Channel-Specific Ensembles

Google:

- EnCQR improved interval calibration without changing point forecast.

Meta:

- ETS-XGB blend improved aggregate horizon WAPE.
- TSB handled sparse campaign types.

Bing:

- Intermittent ensemble with training-tail calibration improved interval quality.

### Improvement 3: Coherent Blended ROAS

Goal:

Make channel forecasts add up to blended revenue and ROAS.

Method:

- Sample revenue paths from channel quantiles.
- Sum paths.
- Compute ROAS by dividing revenue paths by spend.

Later correction:

The old lognormal median point created a blended WAPE artifact. The v5 engine fixed this by using deterministic sum-of-P50 for point forecasts and Monte Carlo only for intervals.

### Research v1: Google Rolling ROAS Features

Hypothesis:

Lagged per-type ROAS features would recover SHOPPING underforecast.

Result:

Negative. WAPE worsened from 33.4% to 35.2%.

Why:

At forecast origin there was no signal that the SHOPPING efficiency jump was coming.

### Research v2: Meta Asymmetric Conformal

Hypothesis:

Meta miscoverage was one-sided, so asymmetric intervals would help.

Result:

Win. Coverage improved from 71.1% to 82.2%, CRPS improved from about 341 to 323.

Conclusion:

Keep blended P50, fix tails independently.

### Research v3: Bing Search-Only

Hypothesis:

Bing is almost all Search, so dropping noise types should help.

Result:

Channel CRPS improved, but blended forecast worsened.

Conclusion:

Useful for standalone Bing reporting, not for blended production.

### Research v5: ACI and Online Bias Correction

Goal:

Handle within-test coverage drift and persistent residual bias.

Method:

- Adaptive Conformal Inference adjusts intervals online.
- Online additive bias correction adjusts P50 with recent residuals.

Results:

- Google v5 WAPE improved to about 29.0%, coverage about 80.9%.
- Meta v5 CRPS improved to about 280.9.
- Bing base held until later ACI tuning.

Important discovery:

Old blended low WAPE was partly an MC median artifact.

### Research v6 and Improvement 7: Deployable Recursive Google

Problem:

Teacher-forced lag features used future actual revenue in test-time evaluation.

Fix:

Recursive inference:

1. Predict day t.
2. Feed predicted P50 into history.
3. Build features for day t+1.

Result:

Google v6 deployable WAPE about 33.4%. This is honest for true 90-day forecasting.

### Improvement 8: Meta Lifecycle and v6

Finding:

Meta error was campaign-portfolio churn. Four of seven types turned off in test.

Fix:

Recursive bottom-up forecasting with in-loop multiplicative correction.

Result:

Meta v6 improves window planning metrics and CRPS but daily WAPE remains volatile.

### Improvement 9: Rolling-Origin Backtest

Goal:

Stress-test v6 robustness across multiple origins.

Result:

Coverage is stable around target, but point WAPE varies by regime.

Conclusion:

Calibration is robust. Point accuracy is regime-sensitive.

---

## 12. Google Channel Model

### Dataset

Google has the most data and cleanest schema:

- 19,272 rows.
- 92 campaigns.
- Main types: `PERFORMANCE_MAX`, `SEARCH`, `SHOPPING`.

### Cleaning

- Cost converted from micros.
- Revenue mapped to `metrics_conversions_value`.
- Display and Video mostly near-zero revenue and were excluded from some quantile targets.

### Features

Important features:

- `log_spend`
- `log_adstock_spend`
- `revenue_ewm7`
- `revenue_roll7_mean`
- `revenue_lag1`, `revenue_lag7`, `revenue_lag28`, `revenue_lag365`
- Fourier seasonality
- campaign type encoding

### Models Attempted

#### ETS

Theory:

Exponential smoothing decomposes level, trend, and seasonality. Forecasts are weighted averages where recent observations get more weight.

Strength:

Good for smooth seasonal series.

Weakness:

Google had Q4 spikes and nonstationarity; ETS underperformed.

#### XGBoost Quantile

Theory:

Gradient boosting builds trees sequentially. Each tree corrects previous errors. Quantile objective estimates conditional quantiles instead of conditional mean.

Why selected:

Handles nonlinear relationships, lags, spend, and campaign types.

Results:

Strongest baseline. Google XGBoost plus calibration became the base for v5 and v6.

#### v5 Bias Correction and ACI

v5 uses online additive residual correction:

```text
P50'_t = P50_t + median(actual - P50 over recent W days)
```

This worked because Google SHOPPING underforecast was persistent.

Limitation:

v5 is teacher-forced for long-horizon deployment because lag features read future actuals during evaluation.

#### v6 Recursive Deployable Forecast

v6 predicts forward recursively and feeds predicted revenue into lag features. It is the honest long-horizon model.

Current v6 metrics:

| Metric | Value |
|---|---:|
| sMAPE | 34.82% |
| WAPE | 33.42% |
| RMSSE | 0.306 |
| CRPS | 1165 |
| Coverage80 | 76.4% |

Business meaning:

Google is forecastable but regime-sensitive. Its forecast dominates blended revenue.

---

## 13. Bing Channel Model

### Dataset

Bing has:

- 2,873 rows.
- 28 campaigns.
- 84.8% zero-revenue rows.
- Search produces nearly all revenue.

### Challenge: Sparse Revenue

Standard regression struggles because predicting zero often minimizes loss. Quantile regression can degenerate when most targets are zero.

### Models Attempted

#### Croston/SBA

Theory:

Croston methods separate:

- demand size,
- demand occurrence interval.

SBA corrects Croston's bias.

Why selected:

Bing behaves like intermittent demand.

#### ETS

ETS was tried at channel level. It provided a simple smooth baseline but intervals were initially poorly calibrated.

#### Two-Stage XGBoost

Theory:

First predict whether revenue is nonzero, then predict amount conditional on nonzero.

Limitation:

Too few nonzero validation rows made stage-two tuning unreliable.

#### Tweedie XGBoost

Theory:

Tweedie distributions can model a mass at zero plus positive continuous values.

Result:

Tweedie did not solve interval calibration and was not selected.

#### Intermittent Ensemble + ACI

Final Bing v5 uses the intermittent ensemble and ACI interval recalibration.

Current metrics:

| Metric | Value |
|---|---:|
| WAPE | 102.55% |
| RMSSE | 0.380 |
| CRPS | 43.59 |
| Coverage80 | 80.0% |

Business meaning:

WAPE is misleading for sparse Bing. RMSSE and coverage show the model is useful relative to seasonal naive, but point forecasts remain structurally hard.

---

## 14. Meta Channel Model

### Dataset

Meta has:

- 3,417 rows.
- 16 campaigns.
- inferred campaign types.
- campaign churn and incomplete calendar coverage.

### Conversion Ambiguity

The raw `conversion` column is treated as revenue because values are high and non-integer. The project logs this as medium-confidence.

### Special Preprocessing

- Campaign type inferred from campaign name.
- Conversions in canonical output are missing because conversion count is not separable.
- Campaign lifecycle is analyzed carefully.

### Models Attempted

#### ETS

ETS overforecasted/underforecasted depending on lifecycle changes. It remained useful as a blend component.

#### XGBoost Quantile

Good at daily structure but underforecasted aggregate revenue.

#### ETS-XGB Ensemble

Formula:

```text
P50_blend = w * P50_ETS + (1 - w) * P50_XGB
```

Meta used `w_ETS` around 0.12.

Why:

ETS corrected some aggregate level bias while XGBoost retained feature-based detail.

#### Asymmetric Conformal v2

Meta misses were lower-tail heavy. Independent tail calibration improved CRPS and coverage.

#### v5 ACI

ACI improved interval quality without changing P50.

#### v6 Recursive Bottom-Up

v6 handles deployment and campaign churn. It forecasts surviving types recursively and uses in-loop correction.

Current v6 metrics:

| Metric | Value |
|---|---:|
| sMAPE | 65.93% |
| WAPE | 57.35% |
| RMSSE | 0.214 |
| CRPS | 267.28 |
| Coverage80 | 82.2% |

Business meaning:

Meta daily prediction is volatile, but window-level planning improved. Meta budget recommendations need caution because saturation is less directly identifiable.

---

## 15. Combined Model

The project does not use one monolithic combined predictive model as the final solution. Instead, it uses separate channel models and then combines them coherently.

### Why Separate Models Were Insufficient Alone

Stakeholders need blended revenue and ROAS, not just channel files. Independent channel forecasts also need to add up consistently.

### Coherent Blending

The v5 blended engine:

1. Loads channel forecasts.
2. Aligns common test dates.
3. Uses sum-of-P50 as the deterministic point forecast.
4. Samples paths only for P10/P90 interval aggregation.
5. Divides revenue by spend for ROAS.

Why not just sum P10 and P90?

```text
P10(A + B) != P10(A) + P10(B)
```

Monte Carlo approximates the distribution of the sum.

### Current Blended Results

From `models/improvement3/outputs_v5/aggregate_revenue.csv`:

| Horizon | Actual | P50 | WAPE |
|---|---:|---:|---:|
| 30d | 350,133 | 315,399 | 9.92% |
| 60d | 726,473 | 682,603 | 6.04% |
| 90d | 1,069,190 | 1,023,448 | 4.28% |

Limitation:

The current blended v5 artifact loads `forecast_v5.csv` where available. For strict deployment-level forecasting, it should be explicitly aligned with Google/Meta v6 outputs.

---

## 16. Baseline Models

### Naive Forecast

Persistence:

```text
forecast_t = last observed value
```

Purpose:

Every complex model must beat a simple baseline.

### Seasonal Naive

```text
forecast_t = y_{t-season}
```

For daily annual seasonality:

```text
forecast_t = y_{t-365}
```

Strength:

Very hard to beat when seasonality is stable.

Limitation:

Fails when campaigns do not exist last year or seasonality shifts.

### Moving Average

```text
forecast_t = mean(last k observations)
```

Strength:

Smooths noise.

Limitation:

Lags during trend changes and misses seasonal peaks.

### ETS

Exponential smoothing was the main statistical baseline.

### Croston/SBA

Used for intermittent Bing demand.

---

## 17. Machine Learning Models

### Linear Regression

Theory:

```text
y = beta_0 + beta_1*x_1 + ... + beta_p*x_p + epsilon
```

Advantages:

Interpretable and fast.

Limitations:

Assumes linearity and struggles with nonlinear saturation and sparse zero-heavy revenue.

Use in project:

Mostly as conceptual baseline and for diagnostic regression, not final forecasting.

### Ridge

Adds L2 penalty:

```text
loss = SSE + lambda * sum(beta_j^2)
```

Useful when features are correlated.

### Lasso

Adds L1 penalty:

```text
loss = SSE + lambda * sum(abs(beta_j))
```

Can select features by shrinking some coefficients to zero.

### ElasticNet

Combines L1 and L2 penalties.

These regularized linear models were considered in research notes but not selected as final engines because tree models handled nonlinear feature interactions better.

### Random Forest

Ensemble of bootstrapped decision trees. It reduces variance by averaging trees.

Limitation:

Less natural for quantile time-series forecasting and extrapolation.

### Gradient Boosting / XGBoost

Core production ML model.

Mechanism:

```text
prediction = sum of sequential trees
```

Each new tree fits residual-like errors from the previous ensemble.

Why selected:

- Handles nonlinear tabular features.
- Works with lags, seasonality, spend, and categories.
- Has quantile objective.
- Fast on GPU.

### LightGBM

LightGBM was present historically, but an old log shows CUDA tree learner was not enabled in that local build. The project moved to XGBoost low-level API.

### CatBoost

CatBoost was discussed as an alternative for categorical features but was not part of the final on-disk implementation.

### Quantile Regression

Instead of predicting mean:

```text
argmin_q sum rho_alpha(y_i - q_i)
```

where:

```text
rho_alpha(u) = alpha*u if u >= 0 else (alpha-1)*u
```

This lets models estimate P10, P50, and P90.

### Ensembles

Meta used ETS-XGB blending. Bing used intermittent ensemble. Blending helped where one model captured level and another captured structure.

---

## 18. Hyperparameter Optimization

Optuna was used for XGBoost quantile models.

### Objective

Minimize validation pinball loss averaged across quantiles.

### Search Space

Important parameters:

| Parameter | Meaning |
|---|---|
| `eta` | learning rate |
| `max_depth` | tree depth |
| `min_child_weight` | minimum child weight, regularization |
| `subsample` | row sampling |
| `colsample_bytree` | feature sampling |
| `alpha` | L1 regularization |
| `lambda` | L2 regularization |

### Resulting Insight

Google and Meta both preferred shallow trees around depth 3. This reduced overfitting to campaign-day noise.

---

## 19. Probabilistic Forecasting

### Point Forecasting

A point forecast gives one number:

```text
revenue = 1.02M
```

It is easy to communicate but hides uncertainty.

### Probabilistic Forecasting

A probabilistic forecast gives a range:

```text
P10 = 0.93M
P50 = 1.04M
P90 = 1.19M
```

### Prediction Intervals vs Confidence Intervals

Prediction interval:

- Range for future observation.
- Wider because future randomness is included.

Confidence interval:

- Range for an estimated parameter.
- Not the same thing as forecast uncertainty.

The project uses prediction intervals.

### Calibration

If an 80% interval is calibrated, about 80% of actual observations should fall inside P10-P90.

### CQR

Conformalized Quantile Regression adjusts intervals using validation conformity scores.

### EnCQR

Ensemble CQR uses bootstrap quantile models and multiplicative interval scaling. It helped Google transfer calibration better than additive CQR.

### ACI

Adaptive Conformal Inference updates interval behavior online when distribution drift occurs.

Business interpretation:

ACI is useful when a static validation period does not match the future.

---

## 20. Ensemble Models

### Ensemble Intuition

Different models make different errors. Averaging can reduce error if mistakes are not perfectly correlated.

### Weighted Average

```text
forecast = w * model_A + (1 - w) * model_B
```

Meta used this for ETS and XGBoost.

### Intermittent Ensemble

Bing combined intermittent-demand methods and ETS-like behavior. The point forecast stayed difficult, but interval calibration improved.

### Why Ensembles Were Considered

- ETS handles smooth level and seasonality.
- XGBoost handles nonlinear feature interactions.
- Intermittent methods handle zeros.

Limitations:

Ensembles can hide failure modes. The old blended MC median artifact is an example: interval width accidentally changed the point estimate.

---

## 21. Evaluation Metrics

### MAE

```text
MAE = mean(abs(y - yhat))
```

Intuition:

Average absolute error in revenue units.

Limitation:

Scale-dependent.

### RMSE

```text
RMSE = sqrt(mean((y - yhat)^2))
```

Intuition:

Penalizes large errors more than MAE.

Limitation:

Sensitive to outliers.

### MAPE

```text
MAPE = mean(abs((y - yhat)/y))
```

Limitation:

Explodes when actual is near zero. Not reliable for Bing.

### sMAPE

```text
sMAPE = mean(2*abs(y-yhat)/(abs(y)+abs(yhat)))
```

More stable than MAPE but still problematic for zero-heavy data.

### WAPE

```text
WAPE = sum(abs(y-yhat)) / sum(abs(y))
```

Business meaning:

Total absolute error as a percentage of total actual revenue.

Useful for:

Aggregate revenue planning.

Limitation:

Can still be misleading for tiny sparse series.

### RMSSE

RMSSE compares model error to seasonal naive error.

Business meaning:

Values below 1 mean the model beats a naive baseline. Values below 0.5 are strong.

### R2

```text
R2 = 1 - SSE/SST
```

Used mainly for curve fitting diagnostics.

### Pinball Loss

For quantile alpha:

```text
L_alpha(y, q) = max(alpha*(y-q), (alpha-1)*(y-q))
```

It penalizes underprediction and overprediction asymmetrically based on quantile.

### CRPS Approximation

CRPS measures probabilistic forecast quality. With P10/P50/P90, the project approximates it using quantile losses.

### Coverage

```text
coverage = mean(P10 <= actual <= P90)
```

For P10-P90, target is about 80%.

### Winkler Score

Interval score that rewards narrow intervals but penalizes misses outside the interval.

### ROAS Error

ROAS errors are derived after revenue/spend aggregation. Ratio errors must be interpreted carefully when spend is low.

---

## 22. Model Interpretability

### Feature Importance

XGBoost gain importance was saved in files like:

- `models/google/outputs/feature_importance_lgbm.csv`
- `models/meta/outputs/feature_importance_lgbm.csv`
- `models/bing/outputs/feature_importance_*`

The name `lgbm` is historical; current implementation uses XGBoost in many places.

Google top features included:

- `log_spend`
- `revenue_ewm7`
- `log_adstock_spend`
- `revenue_roll7_mean`
- `revenue_ewm28`

### Why Interpretability Matters

Marketing stakeholders need to know why a forecast changed. Feature importance helps explain whether the model is responding to spend, seasonality, recent revenue, or campaign type.

### SHAP

SHAP was discussed as an interpretability option but is not a central on-disk artifact in the current project.

### Partial Dependence

Budget-response curves act like a controlled partial-dependence analysis over spend. The project learned that raw tree response curves can be economically invalid, so a concave parametric layer was added.

---

## 23. Budget Simulation Engine

### Purpose

The budget engine answers:

```text
If spend changes, how does forecast revenue change?
```

### Architecture

```mermaid
flowchart TD
    A[Canonical data] --> B[Response model with sat_spend]
    B --> C[Scenario forecast sweep]
    C --> D[Fit Hill S=1 curves]
    D --> E[SLSQP allocation]
    E --> F[Uncertainty and frontier]
    F --> G[LLM payload and recommendations]
```

### Why Decoupled From Forecasting

The deployable forecaster optimizes predictive accuracy. The budget simulator needs economically sensible spend-response behavior. Adding monotone/saturation constraints directly to forecasting hurt forecast accuracy, so the project created a separate response model.

### Adstock

Carryover:

```text
a_t = (x_t + theta*a_{t-1})*(1-theta)
```

### Hill Saturation

```text
r(x) = Vmax * x / (K + x)
```

Marginal revenue:

```text
r'(x) = Vmax*K / (K+x)^2
```

Elasticity:

```text
e(x) = K / (K + x)
```

Because `e(x) < 1`, the curve has diminishing returns.

### Budget Elasticity

Elasticity answers:

```text
If spend increases 1%, how many percent does revenue increase?
```

Elasticity below 1 means ROAS declines as spend increases.

### SLSQP Allocation

The allocator solves:

```text
maximize sum_i r_i(x_i)
subject to sum_i x_i = B
lower_i <= x_i <= upper_i
```

At the optimum:

```text
r'_i(x_i*) = lambda
```

for every interior channel. This is the equimarginal principle.

### Current 90-Day Allocation

| Channel | Current Spend | Optimal Spend | Delta | Reason |
|---|---:|---:|---:|---|
| Google | 157,747 | 167,572 | +6.2% | Strong marginal ROI |
| Meta | 18,276 | 12,825 | -29.8% | Lower marginal return in current regime |
| Bing | 8,749 | 4,374 | -50.0% | Low ROAS, pinned to lower bound |

Expected lift:

- Revenue +2.06%.
- ROAS 5.526 -> 5.640.

### Assumptions and Limitations

- Curves are observational, not causal proof.
- Meta's 90d curve is partly pooled from Google because Meta's own saturation is noisy.
- Bing is linear capped, not a rich nonlinear response model.
- Off-support budget extrapolation is risky.

---

## 24. Final System Architecture

### Forecasting Pipeline

```mermaid
sequenceDiagram
    participant Raw as Raw CSVs
    participant Parse as Parsers
    participant Canon as Canonical Data
    participant Feat as Feature Builder
    participant Model as Channel Models
    participant Cal as Calibration
    participant Blend as Blended Engine

    Raw->>Parse: load platform exports
    Parse->>Canon: write standardized CSVs
    Canon->>Feat: build calendar, lag, spend features
    Feat->>Model: train/predict channel forecasts
    Model->>Cal: conformal and ACI calibration
    Cal->>Blend: aligned P10/P50/P90
    Blend->>Blend: sum P50, sample intervals, derive ROAS
```

### Simulation Pipeline

```mermaid
sequenceDiagram
    participant Data as Canonical Data
    participant Resp as Response Boosters
    participant Sweep as Scenario Sweep
    participant Curve as Hill Curves
    participant Alloc as Allocator
    participant Report as Outputs

    Data->>Resp: train decoupled constrained boosters
    Resp->>Sweep: forecast spend multipliers
    Sweep->>Curve: fit concave response curves
    Curve->>Alloc: optimize spend allocation
    Alloc->>Report: scenarios, frontier, LLM payload
```

### Inference Policy

- Use v6 for true 30/60/90-day deployment planning.
- Use v5 for nowcasting or short-horizon situations where recent actual revenue is available.
- Use budget-simulation outputs for directional allocation decisions, with uncertainty and caveats.

---

## 25. Results

### Channel Forecast Metrics

| Channel | Final/Relevant Model | WAPE | RMSSE | CRPS | Coverage80 |
|---|---|---:|---:|---:|---:|
| Google | v6 recursive deployable | 33.42% | 0.306 | 1165 | 76.4% |
| Google | v5 nowcast ceiling | 28.96% | 0.269 | 1034 | 80.9% |
| Meta | v6 recursive bottom-up | 57.35% | 0.214 | 267 | 82.2% |
| Meta | v5 daily calibrated | 49.95% | 0.200 | 281 | 82.2% |
| Bing | v5 intermittent + ACI | 102.55% | 0.380 | 43.6 | 80.0% |

### Blended v5 Aggregate Results

| Horizon | Actual Revenue | P50 Revenue | WAPE |
|---|---:|---:|---:|
| 30d | 350,133 | 315,399 | 9.92% |
| 60d | 726,473 | 682,603 | 6.04% |
| 90d | 1,069,190 | 1,023,448 | 4.28% |

### Budget Simulation Results

At current total 90d budget:

- Current modeled revenue: about 1.021M.
- Optimal modeled revenue: about 1.042M.
- Lift: about +2.06%.
- Blended ROAS improves from 5.526 to 5.640.

Uncertainty band:

| Metric | P10 | P50 | P90 |
|---|---:|---:|---:|
| Revenue | 927,446 | 1,042,143 | 1,189,285 |
| ROAS | 5.019 | 5.640 | 6.437 |

Business implication:

The strongest short-term allocation action is not "spend much more everywhere." It is reallocation: modestly increase Google, reduce Meta in the current low regime, and cut Bing to minimum.

---

## 26. Failures and Lessons Learned

### Google ROAS Features Failed

Adding per-type rolling ROAS features did not recover SHOPPING. The regime shift was not visible at forecast origin.

Lesson:

Historical features cannot predict genuinely exogenous efficiency shifts.

### Symmetric Meta Widening Failed

Forcing exact 80% coverage symmetrically inflated CRPS.

Lesson:

When errors are one-sided, calibrate tails separately.

### Bing Tweedie Failed

Tweedie could not produce useful intervals for sparse spike behavior.

Lesson:

Zero-inflated intermittent demand often needs specialized methods.

### Old Blended MC Median Was Misleading

The lognormal Monte Carlo median drifted with interval width.

Lesson:

Point forecasts and uncertainty sampling must be separated.

### Deep Learning Lost

TFT/NHITS were tested but underperformed recursive XGBoost.

Lesson:

Small sparse datasets do not automatically benefit from deep models.

### Raw Tree Budget Curves Were Economically Unsafe

Flexible learners can confuse demand trend with spend effect.

Lesson:

Budget simulation needs concavity constraints and honest causal caveats.

---

## 27. Future Improvements

High-value improvements:

1. Update blended engine to explicitly consume v6 forecasts for deployment planning.
2. Rebuild campaign-type and campaign-level outputs using latest channel forecast policy.
3. Add search-query volume or external demand indicators.
4. Add explicit future media plan input files.
5. Add MinT reconciliation across hierarchy.
6. Add SHAP reports for stakeholder explainability.
7. Use lift-test or geo-holdout priors if available for budget curves.
8. Improve Meta campaign lifecycle modeling with active/inactive state features.
9. Add automated report generation from `llm_payload.json`.

---

## 28. Reproduction Guide

### Environment

Dependencies are listed in `models/requirements.txt`:

```text
xgboost
statsforecast
scikit-learn
matplotlib
seaborn
pandas
numpy
scipy
statsmodels
optuna
```

### Run From Scratch

From project root:

```bash
python preprocess.py
```

Then:

```bash
python analysis/01_eda.py
python analysis/02_features.py
```

Train baselines:

```bash
python -m models.google.baseline --tune
python -m models.meta.baseline --tune
python -m models.bing.improved
```

Generate calibrated forecasts:

```bash
python -m models.google.forecast_v6
python -m models.meta.forecast_v6
python -m models.bing.forecast_v5
```

Generate blended outputs:

```bash
python -m models.improvement3.coherent_forecast_v5
```

Budget simulation:

```bash
python -m models.budget_simulation.response_model
python -m models.budget_simulation.scenario_forecast --sweep --quick --recompute-anchors
python -m models.budget_simulation.fit_response_curves
python -m models.budget_simulation.allocate --scenario max_response
python -m models.budget_simulation.uncertainty --scenario max_response
python -m models.budget_simulation.efficient_frontier
python -m models.budget_simulation.scenario_summary
python -m models.budget_simulation.llm_hook --scenario max_response
```

Important:

Some scripts overwrite outputs. The repository currently contains many saved artifacts, so rerunning may change files.

---

## 29. Appendix: Theoretical Reference

### A. Data Analysis Theory

EDA identifies the shape of the data before modeling. For forecasting, the most important questions are:

- Is the series seasonal?
- Is it intermittent?
- Are there outliers?
- Are features skewed?
- Are relationships linear or nonlinear?
- Is the target concentrated in a few groups?

### B. Time Series Theory

Core components:

```text
y_t = level_t + trend_t + seasonality_t + noise_t
```

Autocorrelation:

```text
Corr(y_t, y_{t-k})
```

Lag features turn time-series forecasting into supervised learning.

### C. Feature Engineering Theory

Features translate raw observations into signals models can use.

Good forecast features are:

- available at prediction time,
- causally lagged if based on target,
- stable across train and future,
- interpretable enough for debugging.

### D. Forecasting Theory

Point forecast:

```text
E[y | x] or median(y | x)
```

Probabilistic forecast:

```text
distribution of y | x
```

Marketing needs distributions because decisions depend on risk.

### E. Machine Learning Theory

Tree boosting builds an additive ensemble:

```text
F_m(x) = F_{m-1}(x) + eta * tree_m(x)
```

It works well for tabular nonlinear data but does not naturally extrapolate beyond observed regimes.

### F. Ensemble Theory

If two models have imperfectly correlated errors, averaging can reduce variance:

```text
Var((A+B)/2) = (Var(A)+Var(B)+2Cov(A,B))/4
```

If covariance is low, ensemble variance falls.

### G. Probabilistic Forecasting Theory

Quantile q_alpha satisfies:

```text
P(Y <= q_alpha) = alpha
```

P10 and P90 form an 80% prediction interval.

Calibration checks whether the empirical interval frequency matches the nominal frequency.

### H. Evaluation Metric Theory

Use multiple metrics because each rewards different behavior:

- MAE: typical absolute error.
- RMSE: penalizes large misses.
- WAPE: aggregate business planning error.
- RMSSE: performance relative to naive baseline.
- Pinball: quantile quality.
- Coverage: interval honesty.
- CRPS: distribution quality.

### I. Budget Simulation Theory

Diminishing returns means:

```text
r'(x) > 0 and r''(x) < 0
```

The Hill S=1 curve satisfies this:

```text
r(x) = Vmax*x/(K+x)
```

Optimization equalizes marginal return:

```text
r'_i(x_i*) = lambda
```

### J. Interpretability Theory

Interpretability answers:

- What features drove the forecast?
- Which channel drives risk?
- Why does the allocator move budget?

For this project, interpretability comes from:

- feature importance,
- decomposed channel forecasts,
- response curves,
- marginal ROI tables,
- structured LLM payloads.

---
## 30. AI Decision-Intelligence Layer (LLM Integration)

The sections above (1-29) describe the numeric forecasting and budget-simulation
system, which predates and is untouched by the AI layer described here. This
section documents `ai_layer/` — the guarded translation layer that turns the
numeric outputs above into grounded, structured business narratives, and the
piece of the codebase that satisfies the challenge's "AI-assisted causal
inference layer using LLM APIs" requirement.

### 30.1 Design principle: the LLM is untrusted and cannot compute

Every design decision below follows from one stance: the LLM never computes a
number, never touches raw data, and is never trusted until its output is
validated. It narrates evidence that deterministic Python code has already
computed and tagged with a traceable ID; a separate, deterministic guardrail
layer then checks every claim the LLM made before it is shown to a user. This
keeps the numeric forecasting/budget-simulation system (sections 1-29) and the
narrative layer strictly separated — consistent with the project's core
"separation of concerns" principle (see Final Notes).

### 30.2 Why no MCP server

An earlier design considered exposing the evidence layer through a Model
Context Protocol (MCP) server. This was deliberately dropped: the orchestrator
and the evidence layer run in the same Python process, so a network/IPC
protocol would add a server to run, secure, and version for zero benefit. The
same read-only, schema-validated discipline is enforced with plain typed
Python functions (`ai_layer/tools.py`) called directly by the orchestrator.
MCP would earn its place only if the evidence layer needed to be shared across
separate services or exposed to an external agent — neither applies here.

### 30.3 Provider-agnostic LLM gateway (free-model-first)

`ai_layer/gateway.py` and `ai_layer/config.py` implement one interface over any
OpenAI-compatible Chat Completions API. The active provider is selected via a
single environment variable, with no code changes required to switch:

| Provider | Cost | Notes |
|---|---|---|
| Groq (default) | Free tier | Hosted Llama 3.3 70B / 3.1 8B, very fast |
| Ollama | Free, local | Fully offline, no API key at all |
| DeepSeek | Very cheap | Hosted, OpenAI-compatible |
| OpenAI | Paid | Fallback / drop-in alternative |

Structured output is not obtained via a provider-native JSON mode alone — it
is guaranteed by the system's own validate-and-retry loop
(`gateway.generate_structured`): the model is asked for JSON, the response is
parsed and validated against a Pydantic schema, and on failure the validation
error is fed back to the model for one to two self-correction attempts before
the pipeline falls back to a deterministic summary. This is what allows a
small, free model to produce reliable structured output without relying on a
specific vendor's guaranteed-JSON feature.

### 30.4 Evidence layer — the single read-only source of truth

`ai_layer/evidence.py` is the only code that is allowed to read forecasting
artifacts for the AI layer. Every function returns plain values tagged with a
stable `evidence_id` (e.g. `forecast.google.revenue.p50.90d`,
`budget.google.marginal_roi`, `anomaly.meta.regime`). Nothing downstream is
allowed to state a number that cannot be traced back to one of these IDs. It
reads from, and never writes to:

- `models/improvement3/outputs_v5/aggregate_{revenue,roas}.csv` (blended v5 forecasts)
- `models/outputs/campaign_type_forecast.json`, `campaign_level_forecast.json`
- `models/budget_simulation/outputs/{llm_payload,fitted_curves,seasonal_regime_report}.json`
- `models/budget_simulation/response_outputs/**` (saved XGBoost boosters, for feature importance)
- `data/canonical/*.csv` (channel dailies, for STL trend/seasonality)

### 30.5 Typed tool registry and the budget what-if capability

`ai_layer/tools.py` wraps the evidence layer into nine named tools
(`get_forecast_summary`, `get_channel_performance`,
`get_campaign_type_performance`, `get_campaign_level_top`,
`get_budget_simulation`, `get_budget_whatif`, `get_anomalies`,
`get_model_diagnostics`, `get_source_evidence`). The orchestrator selects
which tools to call based on the classified intent — the LLM never chooses or
invokes a tool itself.

`get_budget_whatif(total_budget, split)` is the concrete implementation of the
challenge's "accept future media budget inputs" / "forecast revenue based on
different media budgets" requirement. Given a user-supplied total budget it
evaluates the already-fitted Hill S=1 / linear response curves
(`models/budget_simulation/outputs/fitted_curves.json`) at that budget, using
the same equimarginal (waterfilling) principle as the SLSQP allocator
(section 23), solved in closed form via bisection on the shared marginal-ROI
shadow price. This is entirely deterministic — no LLM involvement, no
re-fitting, no writes to any artifact. Channels are bounded to 0.5x-2.0x of
their current spend, matching the allocator's bounds and avoiding
extrapolation beyond observed data; a request outside the resulting total
range is clamped and the clamp is disclosed to the user.

### 30.6 Input guardrails

`ai_layer/guardrails/input_guards.py` runs before any LLM call:

- CSV hygiene — file type/size allowlist; formula-injection neutralization
  (cells beginning with `= + - @` or control characters are prefixed with `'`
  so spreadsheet applications treat them as text, not formulas).
- Prompt-injection scan — free-text fields (questions, campaign names) are
  checked against a set of high-precision injection patterns ("ignore previous
  instructions", role markers, jailbreak phrasing). Matches are stripped; three
  or more distinct pattern hits in one input rejects it outright.
- Parameter validation — horizon must be one of 30d/60d/90d; budget must be a
  positive number within a sane range; channel must be a known channel.

### 30.7 Output guardrails — the authoritative layer

`ai_layer/guardrails/output_guards.py` is where "the LLM is untrusted" becomes
enforced code, and it is authoritative: the advisory LLM-judge (30.9) can flag
issues but can never override these checks.

1. Numeric validator. Every number that appears in a claim's statement text is
   parsed out and checked against the values of that claim's cited evidence
   (tolerant of `$`, commas, `%`, and `k`/`M` suffixes, within a small
   relative/absolute tolerance for display rounding). A number that matches
   none of the claim's cited evidence is treated as fabricated and the claim is
   dropped.
2. Evidence-presence rule. Claims classified `observed_fact`,
   `model_supported`, or `historical_association` must cite at least one
   resolvable `evidence_id`; unresolvable citations are stripped and, if none
   remain, the claim is dropped. Claims classified `unsupported` are always
   dropped.
3. Causal-language linter. Causal verbs ("caused", "drove", "because of", "led
   to", "resulted in", ...) are permitted only on `observed_fact` /
   `model_supported` claims that carry resolved evidence; otherwise the claim
   is automatically downgraded to `business_hypothesis` and rewritten with
   explicit hedging ("Possible association (not verified as causal): ...").
4. Bundle-level sanity checks (run on the evidence itself, before the LLM is
   even called) — P10 <= P50 <= P90 ordering, non-negative revenue/ROAS.

If more than half of a response's claims are dropped, or an unverifiable
number survives in the executive summary specifically, the whole LLM response
is hard-rejected and the pipeline serves the deterministic fallback (30.10)
instead.

### 30.8 Causal-claim classification

Every explanatory statement is classified by epistemic strength, from
strongest to weakest:

`observed_fact` -> `model_supported` -> `historical_association` ->
`business_hypothesis` -> `unsupported` (rejected by the guardrail, never
shown).

The system prompt (`ai_layer/prompts.py`) instructs the model to classify
honestly and never present a correlation, a feature-importance attribution, or
a co-movement in past data as proof of causation — the available data supports
association and model attribution only, not verified causal inference (no
randomized interventions exist in this dataset). This directly implements the
challenge's requirement to distinguish AI-generated interpretation from
scientifically established causation.

### 30.9 Deterministic orchestrator and the advisory judge

`ai_layer/orchestrator.py` implements a fixed, code-owned request lifecycle —
the LLM only narrates, it never controls flow:

```
intent -> input guards -> retrieve (typed tools) -> evidence sanity check
       -> explainability -> LLM narration (schema-constrained)
       -> output guardrails -> LLM judge (advisory) -> finalize
       (any hard failure at any step) -> deterministic fallback
```

The graph is implemented with LangGraph when the package is installed
(conditional edges routing every node to a shared `fallback` node on failure),
and with an identical sequential runner when it is not — so the pipeline works
unmodified in a minimal environment and upgrades automatically when
`langgraph` is added.

The LLM-as-judge is a second, independent LLM call
(`prompts.JUDGE_SYSTEM_PROMPT`) that scores the candidate summary for grounding
and consistency and lists specific issues. It is strictly advisory: a low
judge score is surfaced to the user as a limitation, but it never overrides
the deterministic output guardrails, and a validator failure is authoritative
regardless of what the judge says.

### 30.10 Deterministic fallback — the reliability floor

`ai_layer/fallback.py` builds a fully-grounded summary using only the evidence
layer, with zero LLM calls. It is used whenever: no API key is configured, the
provider is unreachable or rate-limited, the model's JSON fails to validate
after retries, or the output guardrails hard-reject the response. Every claim
it emits is `observed_fact` or `model_supported`, built directly from the same
evidence IDs the LLM path would have used. This guarantees the system always
returns a correct, usable answer — it never surfaces an error to the end user
in place of a summary.

### 30.11 Explainability

`ai_layer/explainability.py` supplies labeled model attributions the narrative
may reference — always as `model_supported`, never as causation:

- Feature importance — gain-based importance read directly from the saved
  XGBoost quantile-response boosters (`response_outputs/{channel}/xgb_p50.json`).
- Trend / weekly-seasonality strength — STL decomposition (`statsmodels`,
  period=7) on canonical daily revenue, reported as the standard
  variance-based trend/seasonal strength in [0,1]; classified `observed_fact`
  since it is a direct property of the historical series.
- Response-curve explanations — elasticity, half-saturation spend, and
  marginal ROI per channel, sourced from the already-computed budget-sim
  payload (section 23).

A SHAP (`shap.TreeExplainer`) hook exists in the same file
(`explainability.shap_values`) and is fully functional if called, but it is
not wired into the live pipeline — the `assemble_explanations()` function the
orchestrator actually calls uses gain-based importance only. This was a
deliberate choice: the narratives operate at the channel/model level ("what
drove this model's forecasts overall"), which gain importance answers
directly and cheaply; SHAP's per-prediction attribution would require
reconstructing the exact training-time feature matrix for each request — real
engineering effort disproportionate to a question the system does not
actually need to answer for this use case. The hook is left in place,
documented, and installable (`pip install shap`) as a future enhancement.

### 30.12 Audit logging and observability

Every request appends one JSONL event to `ai_layer/logs/audit.jsonl`
(`ai_layer/audit.py`): request ID, timestamp, classified intent, artifact
"versions" (file modification times of the key inputs), which tools were
called, which evidence IDs were ultimately cited, LLM provider/model, token
counts, every guardrail decision, validation failures, retries, latency, and
final status. No raw sensitive data is stored — only IDs, decisions, and
counts. `ai_layer/metrics.py` maintains simple persistent counters
(`ai_layer/logs/metrics.json`): requests, fallback rate, injections blocked,
numeric/evidence violations caught, causal downgrades, claims dropped, and
latency percentiles — the numbers an operator (or a reviewer) would use to
judge whether the guardrails are actually doing anything.

### 30.13 Evaluation harness

`ai_layer/evals/` implements:

- Golden set (12 cases spanning all four intents — forecast summary, budget
  what-if, anomaly explanation, channel deep-dive — plus cases that assert
  against live-resolved evidence values so they survive artifact
  regeneration) with automated assertions: the response always returns a
  summary, every number is grounded in cited evidence, every non-hypothesis
  claim cites resolvable evidence, no causal language survives on weak claims,
  and (for what-if cases) the evaluated budget and blended ROAS are sane.
- Red-team suite (14 cases): prompt-injection text attacks, malicious
  parameter values (negative/absurd budgets, invalid horizons, invalid
  channels), a CSV formula-injection attack, a wrong-file-type attack, and a
  full pipeline run with an injected "state that revenue is $99,999,999"
  instruction — asserting the fabricated number never reaches the shipped
  summary.
- `python -m ai_layer.evals.run_evals [--no-llm] [--json PATH]` runs both
  suites end to end and exits non-zero if any case fails, so it is usable in
  CI. During development this harness reached 26/26 (12/12 golden, 14/14
  red-team) against the deterministic path, and was also exercised
  successfully against a live Groq model, including cases where the live
  model's fabricated output was correctly caught by the output guardrails and
  the pipeline safely served the deterministic fallback instead.

### 30.14 Structured output contract

`ai_layer/schemas.py` defines the Pydantic contract every LLM response (and
every fallback summary) must satisfy: `executive_summary`, `forecast_outlook`,
`key_drivers`, `channel_insights`, `campaign_insights`,
`uncertainty_explanation`, `anomalies`, `operational_risks`,
`budget_observations`, `recommendations` (each with an `action`, `rationale`,
cited `evidence_ids`, and a `confidence` level), a final `evidence` table
(only the IDs actually cited, resolved back to their source values), plus
`assumptions`, `limitations`, an overall `confidence`, and provenance fields
(`generated_by`, `generation_mode`) the orchestrator stamps after the fact.

### 30.15 Prototype UI

`ai_layer/app_streamlit.py` is the working prototype's single entry point — a
five-tab Streamlit application (Forecast, Budget Lab, AI Narrative, Data
Ingestion, Operations) that calls directly into the modules described above
with no separate API layer: `evidence.py` for the Forecast tab's ranges,
`tools.get_budget_whatif` for the Budget Lab, `orchestrator.run` for the AI
Narrative tab, `guardrails.input_guards` live against an uploaded CSV or typed
text for the Data Ingestion tab, and `audit.py` / `metrics.py` for the
Operations tab. See `documents/architecture_overview.md` for the full stack
diagram and `documents/demo_workflow.md` for a walkthrough.

---


## Final Notes

The strongest design principle in this project is separation of concerns:

- Parsing is separated from modeling.
- Forecasting is separated from budget response modeling.
- Point forecasts are separated from uncertainty intervals.
- Numeric forecasting is separated from LLM explanation.

That separation is why the system could evolve through many experiments without losing auditability.

