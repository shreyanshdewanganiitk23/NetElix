# Baseline Recommendation & EDA Findings
## AIgnition 3.0 — Probabilistic Forecasting Pipeline

---

## EDA Key Findings

### 1. Seasonality — the dominant signal

| Channel | Dec index | Nov index | Jun index |
|---|---|---|---|
| Google | ~3.1× | ~2.1× | ~0.4× |
| Meta | ~2.5× | ~1.8× | ~0.6× |
| Bing | ~2.2× | ~1.5× | ~0.5× |

**Q4 (Nov–Dec) is 2–3× above the annual mean across all channels.** We are currently forecasting from a June trough → any model that overweights recent data will dramatically underestimate Q4. The lag-365 feature and Fourier annual terms are essential to carry this signal forward.

Google outliers (24 days flagged >3σ) all cluster around Nov 23–27 2024 (Black Friday) and Dec — confirming these are genuine sales spikes, not tracking errors. Keep them in training data.

---

### 2. Intermittency classification (Syntetos-Boylan quadrant)

Campaign-level daily revenue was classified into four regimes:

| Channel | Smooth | Erratic | Intermittent | Lumpy |
|---|---|---|---|---|
| **Google** | 3 (4%) | 25 (35%) | 1 (1%) | **42 (59%)** |
| **Meta** | 0 | 6 (38%) | 2 (13%) | **8 (50%)** |
| **Bing** | 0 | 0 | 2 (33%) | **4 (67%)** |

**Interpretation:** Most campaigns are Lumpy (high ADI + high CV²). A naive global model treating all campaigns as smooth will produce badly calibrated intervals. The solution is a **two-tier approach:**

- **Smooth/Erratic** → LightGBM-quantile (log1p target) or ETS
- **Lumpy/Intermittent** → TSB / ADIDA aggregation or Tweedie loss in LightGBM

Importantly, the **channel-type level** aggregates are much smoother than campaign level — this is why we forecast at **campaign-type level as the primary base**, then disaggregate down to campaigns via top-down proportions.

---

### 3. Revenue concentration

| Channel | Campaigns for 80% revenue |
|---|---|
| Google | ~12% of campaigns (~11 of 92) |
| Meta | ~38% of campaigns (~6 of 16) |
| Bing | ~25% of campaigns (~7 of 28) |

Google's top campaigns (almost all PMAX) drive nearly everything. Bing Search is 99% of all Bing revenue. This means: **get the top 10–15 campaigns right, and you have the majority of forecast accuracy covered.**

---

### 4. Spend↔Revenue relationship

Log-log scatter with OLS fit reveals:
- **Google PMAX + SEARCH**: strong positive slope — spend drives revenue in a nearly linear (log-log) relationship. Saturation visible at high spend.
- **Google DISPLAY / VIDEO**: near-horizontal slope — spend with ~zero marginal revenue. These are "newspaper channels" — brand awareness with no measurable attribution.
- **Meta Prospecting_DPA + Remarketing_DPA**: strong slope, high ROAS.
- **Bing Search**: strong but noisy — high zero-revenue rate inflates variance.

The Hill saturation curve (K ≈ channel median adstock-spend) fits plausibly. This validates the adstock+Hill feature for the LightGBM model and for the budget-simulation layer.

---

### 5. Feature correlations with log(Revenue)

Top features by Spearman ρ across all three channels:

| Feature | Google ρ | Meta ρ | Bing ρ | Notes |
|---|---|---|---|---|
| `roas` (same-day) | 0.82 | 0.86 | 0.99 | Tautological; don't use as predictor — future ROAS unknown |
| `revenue_ewm7` | 0.74 | 0.68 | 0.61 | Best single lagged feature |
| `revenue_roll7_mean` | 0.73 | 0.66 | 0.65 | Close second |
| `log_spend` | 0.70 | 0.60 | 0.44 | Strong driver |
| `log_adstock_spend` | 0.69 | 0.61 | — | Slightly better than raw spend |
| `hill_spend` | 0.69 | 0.61 | — | Saturation-corrected spend |
| `revenue_lag1` | 0.68 | 0.62 | 0.60 | Yesterday's revenue |
| `revenue_lag365` | moderate | weak | moderate | Critical for seasonality |
| `budget_utilization` | 0.48 | 0.45 | 0.43 | Budget constraint signal |
| `sin_annual_1 / cos_annual_1` | moderate | moderate | moderate | Annual Fourier seasonality |

**Revenue lag-365 is weaker in Meta** because Meta campaigns have short lifespans — the same campaign often didn't exist 365 days ago. For Meta, Fourier terms + campaign-type embeddings substitute for the lag.

**The Fourier annual decomposition** confirms Dec–Jan as the peak with a trough in June, matching the EDA seasonal indices.

---

### 6. Feature group variance explained (OLS R²)

In-sample R² when regressing log(revenue) on each feature group alone:

| Feature Group | Google | Meta | Bing |
|---|---|---|---|
| Revenue lags (1/7/28) | ~0.50 | ~0.40 | ~0.36 |
| Rolling stats (7/28d) | ~0.55 | ~0.43 | ~0.42 |
| Spend (log + adstock) | ~0.50 | ~0.37 | ~0.19 |
| Calendar (month, DOW) | ~0.12 | ~0.08 | ~0.04 |
| Fourier (annual) | ~0.10 | ~0.07 | ~0.03 |
| Revenue lag-365 | ~0.30 | ~0.05 | ~0.22 |

Rolling + lag features dominate within-sample. Fourier/calendar signal is modest in-sample but **critical out-of-sample for seasonal generalization** — the rolling stats will not carry forward Q4 patterns from a June origin. **Both feature groups are needed.**

---

## Baseline Benchmark Results

30-day hold-out on channel-level daily aggregated revenue:

| Baseline | Google sMAPE | Meta sMAPE | Bing sMAPE | Google RMSSE | Meta RMSSE | Bing RMSSE |
|---|---|---|---|---|---|---|
| Last value (naive) | 46.3% | 87.3% | 126.6% | 0.41 | 0.24 | 0.48 |
| Seasonal-naive 365 | 59.2% | 86.8% | 147.8% | 0.43 | 0.98 | 0.71 |
| SMA-28 | 42.2% | 63.8% | **114.3%** | 0.37 | 0.20 | **0.45** |
| **Simple ETS** | **34.0%** | **58.4%** | 119.7% | **0.29** | **0.18** | 0.50 |
| Seasonal-naive 7 | 46.5% | 128.4% | 147.5% | 0.41 | 0.25 | 0.49 |

**Winner:** Simple ETS wins Google and Meta. SMA-28 wins Bing.

**Why seasonal-naive 365 is surprisingly weak:** the 30-day test window is in June 2026 — but June 2025 data for Meta was sparse/missing (Meta only has 77% calendar coverage), and for Bing 85% zero-revenue days inflates the error enormously. At channel-level aggregation, the sparsity is partially averaged out.

**The target to beat with LightGBM:**
- Google: sMAPE < 34%, RMSSE < 0.29
- Meta: sMAPE < 58%, RMSSE < 0.18
- Bing: sMAPE < 114%, RMSSE < 0.45

Bing's numbers look alarming but are dominated by zero-revenue days — the absolute error is small. Use WAPE and RMSSE rather than sMAPE for Bing.

---

## Recommended Baselines to Implement (per level)

### Channel level (daily → aggregate to 30/60/90)

| Channel | Primary baseline | Why | Probabilistic via |
|---|---|---|---|
| **Google** | `AutoETS` (statsforecast) | Smooth, strongly seasonal, 2+ yrs history | Native state-space PI |
| **Meta** | `AutoETS` + Prophet with regressors | Seasonal but shorter, budget as regressor | Prophet uncertainty intervals |
| **Bing** | `SBA` (CrostonSBA, statsforecast) | 85% zeros at campaign level, lumpy at channel | Bootstrap residuals |

### Campaign-type level (primary forecast level)

| Level | Baseline | Target to beat |
|---|---|---|
| Google PMAX | Seasonal-naive 365 + ETS | LightGBM-quantile (P10/P50/P90) |
| Google SEARCH | ETS | LightGBM-quantile |
| Google SHOPPING | ETS | LightGBM-quantile |
| Google DISPLAY/VIDEO | Zero forecast (near-zero historical revenue) | — |
| Meta all types | ETS per type | LightGBM-quantile at type level |
| Bing SEARCH | SBA / CrostonSBA | LightGBM-quantile with Tweedie |
| Bing non-Search | TSB (obsolescence-robust) | — |

### Campaign level (derived, not modelled directly)

For the dense head campaigns (top ~12 Google, ~6 Meta, ~7 Bing): LightGBM-quantile with full feature set.

For the sparse tail: top-down proportions from campaign-type forecasts (historical share) with widened conformal bands.

---

## Recommended Build Sequence

### Step 1 — Implement AutoETS baseline (1 day)

```python
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, CrostonSBA

# Google + Meta: AutoETS
sf_google = StatsForecast(models=[AutoETS(season_length=7)], freq="D", n_jobs=-1)

# Bing: CrostonSBA
sf_bing = StatsForecast(models=[CrostonSBA()], freq="D", n_jobs=-1)
```

Run rolling-origin backtest (5 origins, 30-day horizon). Record sMAPE, WAPE, CRPS.

### Step 2 — LightGBM-quantile global model (2–3 days)

```python
import lightgbm as lgb

params = {
    "objective":        "quantile",
    "alpha":            0.5,        # change to 0.1 / 0.9 for P10/P90
    "n_estimators":     500,
    "learning_rate":    0.05,
    "num_leaves":       63,
    "min_child_samples": 20,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq":     5,
}

# Features: [month, dow, sin_annual_1..3, cos_annual_1..3, is_q4,
#             log_spend, log_adstock_spend, hill_spend, budget_utilization,
#             revenue_lag1, revenue_lag7, revenue_lag28, revenue_lag365,
#             revenue_roll7_mean, revenue_roll28_mean, revenue_ewm7,
#             channel_enc, camp_type_enc, trend_index]
```

Train one global model per channel (all campaign-types together). Use `camp_type_enc` and `channel_enc` as categoricals. Output P10, P50, P90 by training three separate models (or LightGBM's quantile multi-output).

### Step 3 — Conformal calibration (1 day)

Wrap LightGBM outputs with CQR (Conformalized Quantile Regression) using MAPIE or statsforecast's built-in conformal. Calibration set = last 60 days of training. Target: empirical coverage of P10–P90 interval ≥ 78–82%.

### Step 4 — Ensemble (0.5 day)

Simple weighted average of ETS P50 and LightGBM P50 (weights from backtest RMSSE). For intervals: take the wider of the two (conservative but well-calibrated).

---

## Feature Store Reference

The feature store is saved at `analysis/feature_store.csv.gz` — 25,562 rows × 88 columns.

Key columns for the LightGBM model:

```
Calendar:   month, quarter, dow, is_weekend, is_q4, day_of_year, trend_index
Fourier:    sin_annual_{1,2,3}, cos_annual_{1,2,3}, sin_weekly_{1,2}, cos_weekly_{1,2}
Holidays:   holiday_black_friday_window, holiday_diwali_window, is_q4, is_eom
Spend:      log_spend, log_adstock_spend, hill_spend, budget_utilization
Lags:       revenue_lag{1,7,14,28,365}, spend_lag{1,7}
Rolling:    revenue_roll{7,14,28,90}_mean, revenue_roll{7,28}_std
EWMA:       revenue_ewm{7,28}, roas_ewm{7,28}
Ratio:      roas, ctr, cvr, cpc, aov
Cross-camp: ch_rev_roll7, camp_ch_rev_share_lag7
Encoding:   channel_enc, camp_type_enc
```

---

## Generated Plots

All plots saved to `analysis/plots/`:

### EDA (`plots/eda/`)
| File | What it shows |
|---|---|
| `01_daily_revenue_spend.png` | Daily revenue + spend time series, all 3 channels |
| `02_monthly_seasonal_index.png` | Monthly seasonal index per channel |
| `03_dow_patterns.png` | Day-of-week revenue patterns |
| `04_campaign_type_revenue.png` | Monthly stacked revenue by campaign type |
| `05_yoy_overlay_google.png` | Year-over-year revenue overlay (Google) |
| `06_stl_decomposition_google.png` | STL trend/seasonal/residual (Google) |
| `07_acf_pacf_google.png` | ACF and PACF of Google daily revenue |
| `08_spend_revenue_scatter.png` | Log-log spend vs revenue scatter by type |
| `09_roas_distributions.png` | ROAS histograms (log scale), channel + type |
| `10_adi_cv2_quadrant.png` | Syntetos-Boylan intermittency classification |
| `11_zero_revenue_budget_util.png` | Zero-revenue rates + budget utilization |
| `12_revenue_concentration.png` | Pareto curve — which campaigns drive revenue |
| `13_composition_charts.png` | Spend & revenue pie charts by channel + type |
| `14_outlier_scan.png` | Outlier detection (>3σ) on channel daily revenue |

### Features (`plots/features/`)
| File | What it shows |
|---|---|
| `01_feature_correlations.png` | Spearman ρ with log(revenue), top 20 features per channel |
| `02_correlation_heatmap.png` | Full feature correlation matrix per channel |
| `03_lag365_vs_actual.png` | lag-365 vs actual — seasonal signal strength |
| `04_fourier_seasonal.png` | Reconstructed annual seasonality via Fourier |
| `05_adstock_hill.png` | Adstock carryover + Hill saturation curves |
| `06_feature_group_r2.png` | Variance explained by each feature group |
| `07_baseline_comparison.png` | Baseline model sMAPE comparison |
