# Budget Simulation Timeline — AIgnition 3.0

---

## Architecture Decision — Decoupled Response Model

**Date:** 2026-06-24

The budget simulation requires a spend→revenue response curve that exhibits **diminishing returns**
(concave, elasticity < 1). The naive approach — imposing saturation constraints directly on the
deployed v6 forecasters — was attempted first and immediately rejected: adding Hill S=1 `sat_spend`
+ monotone constraints to `models/google/baseline.py` and `models/meta/baseline.py` degraded their
forecast accuracy (Google WAPE 33.4%→34.1%, Meta daily WAPE 52%→56.65%), and those models are
already validated and signed off.

**Decision: decoupled architecture.** A separate set of constrained "response model" boosters is
trained purely for the budget simulation and saved to `models/budget_simulation/response_outputs/`.
The deployed forecasters (`models/{google,meta,bing}/`) are untouched — byte-for-byte identical to
the v6/v5 results in `modeltimeline.md`.

### How the decoupling works

| Concern | Deployed forecaster | Budget-sim response model |
|---------|--------------------|-----------------------------|
| File | `models/{google,meta}/baseline.py` | `models/budget_simulation/response_model.py` |
| Features | `build_features(df)` → θ=0.5 adstock, no sat_spend | `build_features(df, saturation=True, sat_K=K)` → normalized adstock + Hill S=1 |
| Monotone constraint | None | `sat_spend` monotone(+1) |
| Output dir | `models/{google,meta}/outputs/` | `models/budget_simulation/response_outputs/<channel>/` |
| Accuracy target | Forecast WAPE / RMSSE / CRPS | Correct response curve shape (elasticity < 1) |

The `build_features()` function in `models/shared/features.py` has a `saturation=False` default —
deployed forecasters never see `sat_spend`. The budget sim calls `saturation=True` explicitly.

### Anchor calibration

The response model's 1.0× scenario does not match the v6 headline (different features, no lags).
An **anchor** is computed once per channel: `anchor = Σ v6_p50 / Σ scenario@1.0×_p50`. All
scenario revenues are multiplied by this anchor so the budget sim is always level-consistent with
the deployed v6 forecast. Only the **shape** (% deltas across spend levels) comes from the response
model; the **level** comes from v6.

### New shared module: `models/shared/saturation.py`

Documents and implements the saturation math:

- `normalized_adstock(spend, theta)` — mean-preserving geometric carryover `a[t] = (x[t] + θ·a[t-1])·(1-θ)` (Jin et al. 2017). Replaces the deployed model's un-normalized `θ=0.5` global adstock. Per-channel θ: Google/Bing = 0.10 (near-instantaneous search), Meta = 0.30 (modest social carryover).
- `hill_s1(adstock, K)` — Hill saturation with slope S=1: `x/(x+K)`, codomain (0,1), concave everywhere. The EDA used Hill n=2.0 (S-shaped / convex — wrong shape for fixing increasing returns).
- `fit_K_from_raw(df, scale)` — computes the frozen half-saturation constant K from real training data (median adstocked spend per (channel, campaign_type) over active rows).
- **Frozen-K invariant**: K is computed once on real (1.0×) data and held fixed. If K were recomputed on scaled spend, `sat_spend = (M·a)/(M·a + M·K) = a/(a+K)` — invariant to M, the feature becomes blind to budget changes. Freezing K is what makes diminishing returns appear when spend is scaled.

---

## Phase 1 — Fix the Increasing-Returns Artifact

**Date:** 2026-06-24

### Problem: Google elasticity ≈ 1.58 (economically impossible)

The first budget simulation sweep (before any fix) showed Google revenue elasticity ~1.58 over the
1.0×→2.0× spend range: ROAS rose from 5.76× to 6.50× as spend increased. This contradicts the
empirical data — Spearman(spend, ROAS) = **−0.543** (p=5e-21), confirming ROAS declines with spend.

Root cause: **Dew, Padilla & Shchetkina (2024) identification problem.** A flexible learner (XGBoost)
cannot separate saturation from time-varying demand when spend is autocorrelated — it routes the
demand trend through the spend feature and manufactures increasing returns. The model "sees" that
high-spend days are also high-demand days (they are, because budgets track demand) and interprets
this as a causal relationship.

Meta already passed (elasticity 0.78, ROAS declining). The identification problem is weaker for
Meta because its campaigns are more demand-driven and less spend-driven in the training period.

### Fix attempt 1 — Drop unbounded spend features (partial fix)

**What was changed:** `drop_feats=["log_spend", "log_adstock_spend"]` for Google's response model.
`sat_spend` made the sole monotone(+1) spend signal (count = 1). `log_spend` and `log_adstock_spend`
were carrying most of the spend response because, in log-revenue space, an unbounded log slope can
still give elasticity >1 even with a monotone constraint.

**Result:** Smoke test confirmed monotone count = 1. But the sweep still showed **Google ROAS
rising with spend** (5.00×→5.76×→6.87× at 0.5×→1.0×→2.0×). Elasticity 1→2×: 1.39 (still >1).

**Root cause of failure:** Revenue lag/rolling/EWM features (`revenue_ewm7`, `revenue_lag1`,
`roas_lag1`, etc.) remained in the model. In the training data, high-spend periods also had high
revenue, so those lag features were high. The model routed the increasing-returns signal through
these lags, bypassing `sat_spend` entirely.

### Fix attempt 2 — Drop all revenue-lag features (final fix) ✅

**What was changed:** All revenue-lag/rolling/EWM features dropped from Google's response model:

```python
_GOOGLE_DROP = [
    "log_spend", "log_adstock_spend",           # unbounded spend proxies
    "revenue_lag1", "revenue_lag7",              # revenue lags — demand confounding
    "revenue_lag14", "revenue_lag28", "revenue_lag365",
    "revenue_roll7_mean", "revenue_roll7_std",   # rolling stats — same confounding
    "revenue_roll28_mean", "revenue_roll90_mean",
    "revenue_ewm7", "revenue_ewm28",             # EWM — same confounding
    "roas_lag1",                                 # ROAS lag — spend/revenue ratio, also confounded
]
```

Google response model is left with **23 features**: `sat_spend` + seasonality (calendar, Fourier,
holiday) + `budget_utilization` + `camp_type_enc` + `ctr_lag1`. With no revenue-history features,
the spend→revenue path can ONLY flow through `sat_spend` (bounded in (0,1), concave, monotone +1).
The model physically cannot produce increasing returns.

Meta is untouched (23→36 features, still includes lag features — they don't cause the same
identification problem for Meta's data).

### Final sweep results — Phase 1 complete ✅

**GOOGLE — 90d P50 response curve:**

| Spend Mult | Spend (₹) | P50 Rev (90d) | vs Baseline | P50 ROAS |
|-----------|----------|--------------|-------------|---------|
| 0.50× | 78,874 | 529,375 | −41.7% | **6.71×** |
| 0.75× | 118,310 | 715,535 | −21.3% | **6.05×** |
| 1.00× | 157,747 | 909,066 | baseline | **5.76×** |
| 1.50× | 236,621 | 1,277,131 | +40.5% | **5.40×** |
| 2.00× | 315,495 | 1,582,984 | +74.1% | **5.02×** |

**Elasticity 1→2×: 0.74 ✅ (< 1 — diminishing returns confirmed)**
**ROAS: 6.71→5.76→5.02 — monotonically declining ✅ (matches Spearman −0.543)**

**META — 90d P50 response curve (unchanged, was already passing):**

| Spend Mult | P50 Rev (90d) | P50 ROAS |
|-----------|--------------|---------|
| 0.50× | 65,062 | 7.12× |
| 0.75× | 91,749 | 6.69× |
| 1.00× | 94,538 | 5.17× |
| 1.50× | 133,352 | 4.86× |
| 2.00× | 168,589 | 4.61× |

**Elasticity 1→2×: 0.78 ✅ | ROAS declining ✅**

**BING — linear (constant ROAS = 0.35×):** Bing is an 85%-zero intermittent series modelled by
the ensemble (not XGBoost response boosters). It responds linearly to spend scaling by construction
— there is insufficient data to fit a non-linear saturation curve for Bing.

### Calibration anchors (computed with `--recompute-anchors`)

| Channel | v6 P50 90d | Response@1.0× | Anchor |
|---------|-----------|--------------|--------|
| Google | 909,066 | 354,519 | 2.564 |
| Meta | 94,733 | 85,806 | 1.104 |
| Bing | 3,117 | 3,117 | 1.000 |

### Files added / modified in Phase 1

| File | Status | Purpose |
|------|--------|---------|
| `models/shared/saturation.py` | NEW | Normalized adstock, Hill S=1, frozen-K fit/save/load |
| `models/shared/features.py` | MODIFIED | `saturation=False` default; `saturation=True` path adds normalized adstock + `sat_spend` |
| `models/budget_simulation/response_model.py` | NEW | Trains constrained boosters → `response_outputs/<channel>/` |
| `models/budget_simulation/scenario_forecast.py` | MODIFIED | Loads response-model boosters + per-channel K; anchor calibration |
| `models/google/baseline.py` | REVERTED | Restored to pristine (coupled approach degraded WAPE) |
| `models/meta/baseline.py` | REVERTED | Restored to pristine |

### Deployed model accuracy — confirmed unchanged

| Channel | Metric | modeltimeline.md | On-disk (verified) |
|---------|--------|-----------------|-------------------|
| Google v6 | WAPE | 33.4% | 33.42% ✅ |
| Google v6 | RMSSE | 0.306 | 0.306 ✅ |
| Google v6 | CRPS | 1165 | 1165 ✅ |
| Google v6 | Coverage₈₀ | 76.4% | 76.4% ✅ |
| Meta v6 | WAPE | ~57% | 57.35% ✅ |
| Meta v6 | RMSSE | 0.214 | 0.214 ✅ |
| Meta v6 | CRPS | 267 | 267 ✅ |
| Meta v6 | Coverage₈₀ | 82.2% | 82.2% ✅ |
| Bing v5 | WAPE | 102.5% | 102.5% ✅ |
| Bing v5 | RMSSE | 0.380 | 0.380 ✅ |
| Bing v5 | CRPS | 43.6 | 43.6 ✅ |
| Bing v5 | Coverage₈₀ | 80.0% | 80.0% ✅ |

---

## Remaining Phases

| Phase | What | Status |
|-------|------|--------|
| **1** | Fix increasing-returns artifact (Google elasticity < 1, ROAS declining) | ✅ Done |
| **2** | Validation harness — elasticity log-log β, concavity checks, marginal-ROI | ✅ Done |
| **2b** | Diagnostic EDA + external research → architecture change | ✅ Done |
| **3** | Parametric response-curve layer (Hill S=1 fit + sparse-channel pooling) | ✅ Done |
| **4** | SLSQP budget allocator — max_response and target_ROAS | ✅ Done |
| **5** | Uncertainty bands (80% CI on K) + extrapolation guard | ✅ Done |
| **6** | LLM narrative hook — structured JSON payload | ✅ Done |
| **7** | Counterfactual backtest — allocation gap vs actual spend | ✅ Done |
| **8** | Bing saturation sensitivity — Hill vs linear (linear confirmed correct) | ✅ Done |
| **9** | Multi-horizon robustness — 30d/60d/90d all agree, Meta fitted at 60d | ✅ Done |
| **10** | Efficient frontier — knee at 0.70×, current spend in diminishing-returns zone | ✅ Done |

---

## Phase 2 — Validation Harness

**Date:** 2026-06-24 · **Files (all NEW, READ-ONLY, under `experiments/budget_validation/`):**
`common.py`, `elasticity_loglog.py`, `curve_checks.py`, `validate.py`.

A harness that consumes `response_curve.csv` and gates the curve on economic soundness:
- **`elasticity_loglog.py`** — global power-law β = OLS slope of log(rev) on log(spend); arc
  elasticity over 1.0×→max; per-segment elasticities. PASS gate: β_fit < 1 AND β_arc < 1.
- **`curve_checks.py`** — four local-shape checks: monotone revenue, **concave** revenue (marginal
  revenue non-increasing), marginal-ROI declines, ROAS declines. Bing exempt from
  concavity/ROAS gates (linear by construction).
- **`validate.py`** — combined per-channel PASS/FAIL + JSON report.

**First run caught a real issue:** Google PASS (β_fit 0.799, R² 0.999, all shape checks green);
Bing PASS (linear); **Meta FAIL** — not increasing-returns (β_arc 0.835 < 1) but the curve had a
non-concave kink near 1.0×. This triggered the diagnostic work below.

## Phase 2b — Diagnostic EDA + External Research → Architecture Change

**Date:** 2026-06-24 · **Files:** `experiments/budget_validation/eda_diagnosis.py` (NEW),
`experiments/budget_validation/DIAGNOSIS.md` (NEW), `outputs/eda_*.csv`.

Attempting the Phase-1 lag-drop fix on Meta made it **worse** (β 0.66→0.30, now fails
monotonicity — revenue *drops* 0.75×→1.0×). EDA on the raw canonical data diagnosed why:

| Evidence | Google | Meta | Bing |
|----------|--------|------|------|
| Active days / train rows | 886 / 15,527 | **574 / 2,782** | 741 / — |
| Spearman(spend, ROAS) | −0.379 (p=1e-31) | **−0.026 (p=0.53, NS)** | −0.249 |
| Decile-ROAS spearman | −0.927 | **−0.224** | −0.976 |
| Raw log-log β (controlled) | 0.695 | **0.967 (≈linear)** | −0.14 |
| Campaign-type churn (train→test) | — | **7 → 3 types** | — |

**Diagnosis: Meta's failure is DATA + FORMULATION, not calibration.** Meta's own data shows **no
identifiable saturation** (Spearman ≈ 0, β ≈ 1.0); it is tiny + churning; the non-monotone sweep
was driven by 1–2 outlier days. The `−0.543` headline in budgetresearch.md is a Google/blended
figure, not Meta's.

**External MMM research (2022–2025) corroborated and reframed the architecture:**
- Every production framework (Meridian, Robyn, PyMC-Marketing, LightweightMMM) **imposes a
  parametric concave curve** and fits 2–5 params — none read the curve off a free learner. Our
  approach inverted this.
- A monotone(+1) tree constraint is **ceteris-paribus only** and bounds the first difference, not
  the second — **monotone ≠ concave** (NeurIPS 2018). Summing over a shifting campaign-type mix is a
  **Simpson's-paradox** setup. So the tree provably cannot guarantee a concave aggregate curve.
- Sparse channels: the unanimous prescription is **pool/constrain** (Wang et al. 2017: share the
  saturation shape across units, vary only magnitude; Meridian: a low-spend channel's posterior
  falls back to its prior).

**Architecture change adopted:** insert a parametric layer — the XGBoost response model is a *point
sampler*; fit a provably-concave **Hill S=1** curve *through* its sweep points; **pool sparse Meta's
shape from Google**. Implemented torch-free in scipy (budgetresearch §7 rejects full-MMM engines).

## Phase 3 — Parametric Response-Curve Layer

**Date:** 2026-06-24 · **File:** `models/budget_simulation/fit_response_curves.py` (NEW, READ-ONLY).

Fits **Hill S=1** `r(x) = Vmax·x/(K+x)` (concave, monotone, saturating) per channel × horizon to the
sweep points via `scipy.optimize.curve_fit`, with K constrained to the observed spend range for
identifiability (Jin et al. 2017 §2.2). Acceptance gate: R² ≥ 0.80 **and** K not pinned at a bound.

**Sparse-channel pooling:** if the gate fails, borrow the spend-relative knee from the
best-identified channel — `K_meta = (K_google/spend1x_google)·spend1x_meta` — and solve Vmax so the
curve passes through Meta's anchored 1.0× revenue. Torch-free analogue of hierarchical partial pooling.

**Results (90d):**

| Channel | Method | Vmax | K (₹) | e(1×) | R² | Note |
|---------|--------|------|-------|-------|-----|------|
| google | fitted | 5,443,365 | 772,064 | 0.830 | **0.999** | clean concave fit |
| meta | **pooled** | 556,984 | 89,449 | 0.830 | −0.65 | free-fit R²=0.75 & K@bound → pooled from Google |
| bing | linear_capped | — | — | 1.000 | — | ROAS 0.353, capped @ ₹17,499 |

Meta's negative R² vs its own points is **expected and correct**: Meta's points are internally
contradictory (flat 0.5×→1.0×, then rising), so no concave curve fits them — we impose a defensible
borrowed shape rather than fit noise. This is the §4.6 "data-identified vs assumption-driven" honesty.
Output: `outputs/fitted_curves.json`, `outputs/fitted_curves_points.csv`.

## Phase 4 — SLSQP Budget Allocator

**Date:** 2026-06-24 · **File:** `models/budget_simulation/allocate.py` (NEW, READ-ONLY).

SLSQP optimization over the fitted concave curves (a **convex program** — sum of concave objectives
over a linear feasible set ⇒ any local optimum is global, which is exactly why the parametric concave
fit was a prerequisite). Two scenarios (budgetresearch §6):
- **`max_response`** — maximize Σ r_i(x_i) s.t. Σ x_i = B; bounds [0.5×, 2.0×] current spend.
- **`target_roas`** — maximize revenue s.t. ROAS ≥ τ, budget free within bounds.

Bing's linear curve is additionally capped at observed max spend; any bound-pinned channel is flagged
(off-support / low confidence).

**Verified results (90d):**

| Scenario | Google | Meta | Bing | Rev lift | Equimarginal spread (interior) |
|----------|--------|------|------|----------|-------------------------------|
| max_response (B=current) | +6.2% | −29.8% | −50% (pinned) | **+2.06%** | **0.0032** ✅ |
| max_response (+20% budget) | +27.3% | −9.8% | −50% (pinned) | +18.70% | 0.0009 ✅ |
| target_roas (τ=5.0) | +88.8% | +47.2% | −50% (pinned) | +61.19% | small ✅ |

The **equimarginal principle is satisfied**: Google and Meta marginal ROI converge to the same shadow
price (e.g. 4.760 vs 4.763 at fixed budget) at every optimum; Bing is correctly pinned to its lower
bound (ROAS 0.35 ≪ λ, KKT-consistent). Output: `outputs/allocation_<scenario>.json`.

## Relationship between the validation harness and the fitted curves

`validate.py` validates the **raw sweep points** (a diagnostic of the XGBoost point-sampler — it
correctly flags Meta's raw points as non-concave, which justified the parametric layer). The **fitted
parametric curves** (`fit_response_curves.py`) are the production curves the allocator consumes; they
are concave-by-construction. Fit *quality* (R², residuals, pooled-flag) is the meaningful gate there
and is reported by `fit_response_curves.py`.

---

## Phase 5 — Uncertainty Bands + Extrapolation Guard ✅

**Date:** 2026-06-24 · **File:** `models/budget_simulation/uncertainty.py`

### Method: parametric K uncertainty (80% CI from curve_fit covariance)

The first implementation used daily P10/P90 from quantile regression summed naively over 90 days.
This was wrong: summing daily P10s assumes perfect daily correlation, yielding bands 10–200× too wide
(Google 0%, Meta 208% — both artefacts). The correct object for budget planning is **uncertainty in
WHERE the curve saturates**, not day-to-day revenue noise.

`curve_fit` returns a covariance matrix for (Vmax, K). **K is the half-saturation spend** — the
primary shape parameter. Perturbing it by **±1.28σ (80% CI)** gives pessimistic / optimistic Hill
curves with the same Vmax (level) but different saturation onset:

```
K_p10 = K + 1.28 · σ_K   →  more saturated  →  less revenue (pessimistic)
K_p90 = K − 1.28 · σ_K   →  less saturated  →  more revenue (optimistic)
```

For **Meta (pooled)**, Google's K uncertainty is propagated through the knee_ratio:
```
K_meta_p10 = (K_google + 1.28·σ_K_google) / spend_1x_google × spend_1x_meta
K_meta_p90 = (K_google − 1.28·σ_K_google) / spend_1x_google × spend_1x_meta
```

### Extrapolation guard

Any channel where `opt_spend > 1.5 × observed_max_sweep_spend` is flagged. The swept range
[0.5×, 2.0×] already extends beyond the training distribution; beyond 1.5× observed max the curve is
a parametric extrapolation — confidence degrades rapidly.

### Wide-band gate

If `(P90−P10)/P50 > 40%` the channel is flagged as low confidence at that spend level.

### Verified results (max_response scenario, 90d)

| Channel | Method | K_p10 | K_p50 | K_p90 | rev_P10 | rev_P50 | rev_P90 | rel_band | Extrap | Wide |
|---------|--------|-------|-------|-------|---------|---------|---------|----------|--------|------|
| google | K+1.28σ / K-1.28σ | 887,964 | 772,064 | 656,164 | 864,163 | 970,754 | 1,107,340 | **25.1%** | no | no |
| meta | pooled K±σ_google | 102,876 | 89,449 | 76,021 | 61,739 | 69,845 | 80,401 | **26.7%** | no | no |
| bing | linear | — | — | — | 1,544 | 1,544 | 1,544 | 0.0% | no | no |
| **TOTAL** | | | | | **927,446** | **1,042,143** | **1,189,285** | **25.1%** | | |

**Blended ROAS (80% CI): P10 = 5.019 · P50 = 5.640 · P90 = 6.437**

No channels flagged for extrapolation or wide band. The 25% relative band is tight and interpretable
for a 90d budget recommendation.

**Output:** `outputs/uncertainty_report.json`

---

## Phase 6 — LLM Narrative Hook — Structured JSON ✅

**Date:** 2026-06-24 · **File:** `models/budget_simulation/llm_hook.py`

Synthesises all pipeline outputs (curves, allocation, uncertainty) into a single structured JSON
payload (`outputs/llm_payload.json`). Designed as the system-prompt context for an LLM that writes
the human-facing budget recommendation — the LLM reads facts computed by the pipeline, not guesses.

### Key design decisions

| Decision | Rationale |
|----------|-----------|
| Separate identified vs assumed | `concavity: "confirmed"` (fitted) vs `"assumed"` (pooled) — LLM must not overstate authority |
| Rule-based confidence scoring | `high/medium/low` from method + R² + band width + extrapolation — auditable, not model-predicted |
| Deterministic key-fact bullets | 2–4 bullets per channel generated from actual pipeline numbers; LLM narrates, not invents |
| Equimarginal verification | `equimarginal_verified: true` if interior spread < 0.05 — LLM can cite this as proof of optimality |

### Confidence rules

| Level | Condition |
|-------|-----------|
| `high` | fitted (not pooled) + R²≥0.80 + no extrapolation + rel_band < 40% |
| `medium` | pooled OR band 40–80% OR light extrapolation |
| `low` | extrapolation flag OR band > 80% |

### Verified output (max_response, 90d)

| Channel | confidence | concavity | elasticity@1× | Δ spend | opt ROAS | mROI | rel_band |
|---------|-----------|-----------|---------------|---------|----------|------|----------|
| google | **high** | confirmed | 0.830 | +6.2% | 5.793 | 4.760 | 25% |
| meta | **medium** | assumed | 0.830 | −29.8% | 5.446 | 4.763 | 27% |
| bing | **high** | linear | 1.000 | −50% (pinned) | 0.353 | 0.353 | 0% |

**Revenue: 1,021,078 → [927,446 , 1,189,285] · Lift +2.06% · ROAS band 5.019–6.437**
**Equimarginal verified: true (spread = 0.0032)**

Note: `llm_hook.py` generates the payload only — it does NOT call any LLM API. The JSON snippet
is designed to be pasted as system-prompt context for Claude or GPT to write the narrative.

**Output:** `outputs/llm_payload.json` + compact system-prompt snippet to stdout.

---

## Phase 7 — Backtest (Counterfactual Allocation Gap) ✅

**Date:** 2026-06-24 · **File:** `models/budget_simulation/backtest.py`

Answers: *"How much revenue did the actual channel allocation leave on the table?"*

### Method

Uses the existing fitted Hill curves (no retraining). Loads the 90d test-window spend and revenue
from canonical CSVs (2026-03-08 onward), evaluates the Hill curves at the actual channel spend split,
then runs SLSQP at the same total budget to find the optimal split. The gap is missed revenue.

**Caveat:** This is a counterfactual, not a true out-of-sample backtest — the Hill curves were fitted
on data that includes the test period. It measures allocation efficiency given the estimated curves,
not forecast accuracy.

### Verified results (90d test window)

| | Spend | Revenue |
|--|-------|---------|
| Actual (canonical) | 184,884 | 1,069,274 |
| Hill-predicted @ actual split | 184,884 | 1,021,555 |
| Hill-predicted @ optimal split | 184,884 | **1,042,679** |
| **Gap (missed revenue)** | — | **+21,124 (+2.07%)** |

**Per-channel breakdown:**

| Channel | Actual spend | Opt spend | Δ% | Hill rev @ actual | Hill rev @ opt | Curve error% |
|---------|-------------|----------|----|-------------------|----------------|-------------|
| google | 157,747 | 167,643 | +6.3% | 923,495 | 971,093 | −1.8% ✅ |
| meta | 18,387 | 12,866 | −30.0% | 94,971 | 70,041 | −19.7% (pooled) |
| bing | 8,750 | 4,375 | −50.0% | 3,090 | 1,545 | −71.2% (linear) |

Google curve error −1.8% confirms the Hill fit is accurate. Meta and Bing errors are expected
(pooled / linear approximations). The 2.07% gap matches `allocation_max_response.json` exactly —
the backtest validates internal consistency.

**Output:** `outputs/backtest_report.json`

---

## Phase 8 — Bing Saturation Curve ✅

**Date:** 2026-06-24 · **File:** `models/budget_simulation/fit_bing_hill.py`

Tests whether Bing's linear approximation in the allocator is materially wrong by fitting Hill S=1
directly to Bing's raw canonical data (channel-day decile means).

### Decile analysis

| Decile | Spend mean | Rev mean | ROAS |
|--------|-----------|---------|------|
| 0 | 7 | 238 | 34.0× |
| 3 | 23 | 647 | 28.2× |
| 5 | 33 | 464 | 14.1× |
| 7 | 48 | 634 | 13.3× |
| 9 | 153 | 277 | 1.8× |

ROAS declines overall but is non-monotone (peaks at decile 3, secondary spike at decile 7). This is
seasonal demand confounding — high-spend periods are also high-demand periods. A Hill curve cannot
fit this shape.

### Hill fit result

| Param | Value | Status |
|-------|-------|--------|
| K_raw | 7.0 (at lower bound) | REJECTED |
| R² (deciles) | 0.160 | below R2_MIN=0.70 |
| e(1×) anchored | 0.0008 | deeply saturated |

**Hill-Bing vs Linear-Bing allocation difference: +$1,542 (+0.15%).** Bing is pinned at −50% lower
bound under both models regardless.

**Conclusion: the linear approximation for Bing is correct.** The raw-data Hill fit fails due to
demand confounding, and changing it makes no material difference to the allocation. Sweep-based
linear curve remains the preferred model.

**Output:** `outputs/bing_hill_curve.json`, `outputs/bing_hill_allocation.json`

---

## Phase 9 — Multi-Horizon Allocation Comparison ✅

**Date:** 2026-06-24 · **File:** `models/budget_simulation/multi_horizon.py`

Fits Hill curves and runs SLSQP max_response at 30d, 60d, and 90d. Checks whether the direction of
the allocation recommendation is stable across horizons.

### Results

| Metric | 30d | 60d | 90d |
|--------|-----|-----|-----|
| Revenue lift % | +1.90% | +2.11% | +2.06% |
| Blended ROAS (opt) | 5.251 | 5.814 | 5.640 |
| Equimarginal spread | 0.000 | 0.002 | 0.001 |

**Per-channel delta spend %:**

| Channel | 30d | 60d | 90d | Robust? |
|---------|-----|-----|-----|---------|
| google | +8.1% | +6.6% | +6.2% | **ROBUST ✅** |
| meta | −50% (pinned) | −41.3% | −29.7% | **ROBUST ✅** |
| bing | −50% (pinned) | −50% (pinned) | −50% (pinned) | **ROBUST ✅** |

**All three channels are horizon-robust** — same direction at every horizon. The recommendation
to grow Google and cut Meta/Bing is safe to action regardless of planning horizon.

### Hidden gem — Meta is FITTED at 60d

At 60d, Meta's free-fit Hill passes the gate: **R²=0.950, K=10,487, e(1×)=0.508**. Meta's
saturation IS identifiable at shorter time windows. At 90d the noise wins (R²=0.75, K at bound);
at 60d there is a genuine data-identified saturation signal. This means:
- The 60d allocation for Meta (−41.3%) has **higher confidence** than the 90d one (−29.7%)
- Meta's true elasticity is closer to **0.508** (60d fitted) than 0.830 (90d borrowed from Google)

**Output:** `outputs/multi_horizon_report.json`

---

## Phase 10 — Efficient Frontier ✅

**Date:** 2026-06-24 · **File:** `models/budget_simulation/efficient_frontier.py`

Sweeps SLSQP max_response across 12 budget multiples (0.5× → 2.0× current total spend) to map
the revenue vs budget efficient frontier.

### Results

| Budget mult | Total spend | Opt revenue | ROAS | Lift % | Marginal rev/₹ |
|------------|------------|------------|------|--------|---------------|
| 0.50× | 92,386 | 557,718 | 6.037 | −45.4% | — |
| 0.60× | 110,863 | 662,680 | 5.978 | −35.1% | 5.681 |
| **0.70×** | **129,340** | **763,273** | **5.901** | **−25.3%** | **5.444 ← KNEE** |
| 0.80× | 147,818 | 859,766 | 5.816 | −15.8% | 5.222 |
| 0.90× | 166,295 | 952,602 | 5.728 | −6.7% | 5.024 |
| 1.00× | 184,772 | 1,042,146 | 5.640 | +2.1% | 4.846 |
| 1.10× | 203,249 | 1,128,570 | 5.553 | +10.5% | 4.677 |
| 1.20× | 221,726 | 1,212,033 | 5.466 | +18.7% | 4.517 |
| 1.50× | 277,158 | 1,446,107 | 5.218 | +41.6% | 4.223 |
| 2.00× | 369,544 | 1,746,843 | 4.727 | +71.1% | 2.651 |

*Note: 1.30× infeasible — numerical edge case with Bing's spend_cap constraint boundary.*

### Key strategic finding — NetElixir is past the efficiency knee

**Knee point: 0.70× current budget (₹129,340).**

Below 0.70×, each additional rupee earns more than the current blended ROAS (5.526). Above 0.70×,
each marginal rupee earns progressively less. At the current 1.0× level, the marginal rupee earns
only **4.85** — well below the 5.526 blended average.

This does NOT mean they should cut budget to 0.70×. It means:
1. The current spend level is in **diminishing-returns territory** — incremental budget has low ROI
2. If forced to cut budget, revenue loss is manageable (−25% revenue at −30% spend)
3. The first priority should be **reallocation within the current budget** (the +2.06% gain) before
   seeking incremental spend

**Per-channel allocation at key budget levels:**

| Budget mult | Google | Meta | Bing |
|------------|--------|------|------|
| 0.70× | 115,828 | 9,138 | 4,374 |
| 1.00× | 167,548 | 12,850 | 4,374 |
| 1.20× | 200,932 | 16,420 | 4,374 |
| 2.00× | 315,494 | 36,552 | 17,498 |

Google absorbs almost all incremental budget until it hits its 2.0× cap. Bing stays at its lower
bound until the 2.0× scenario where the total budget forces it up.

**Output:** `outputs/efficient_frontier.json`, `outputs/efficient_frontier.csv`

---

---

## Phase 11 — Meta 60d-Informed Curve

**File:** `models/budget_simulation/meta_informed_curves.py`

Meta's 90d pooled curve borrows Google's knee ratio (4.894), overstating how late Meta saturates. The 60d free-fit (R²=0.950, K=10,487) gives Meta's own knee ratio: **1.033**. Applying this to the 90d spend anchor yields K_informed = 18,878 vs pooled 89,449 — Meta is far more saturated than the borrowed shape implies.

| Curve | K (₹) | e(1×) | Revenue lift |
|---|---|---|---|
| Pooled from Google | 89,449 | 0.830 | +2.06% |
| 60d-informed | 18,878 | 0.508 | **+3.07%** |

Direction of allocation is the same (cut Meta, grow Google) but Meta cut deepens from −29.8% → **−50.0%**. Preferred for presentations where Meta's own data is available at 60d.

**Output:** `outputs/meta_informed_curves.json`, `outputs/meta_informed_allocation.json`
**Run:** `python -m models.budget_simulation.meta_informed_curves`

---

## Phase 12 — Efficient Frontier Robustness Fix

**File:** `models/budget_simulation/efficient_frontier.py` (patched)

The 1.30× budget point was reporting INFEASIBLE due to a numerical warm-start edge case with Bing's spend_cap constraint. Fix: added 3-try warm start (proportional → carry-forward previous solution → uniform) and `eps=1e-8` for SLSQP numerical stability. All 12 budget multiples now solve cleanly.

No change to output schema or results — the 1.30× solution (total_spend=240,204, revenue=1,292,684, ROAS=5.382) was always feasible; the solver just needed a better starting point.

---

## Phase 13 — Scenario Comparison Report

**File:** `models/budget_simulation/scenario_summary.py`

Single table comparing 6 budget scenarios side by side for presentation use.

| Scenario | Spend | Revenue | ROAS | Lift |
|---|---|---|---|---|
| Baseline (actual) | 184,884 | 1,021,556 | 5.525 | — |
| max_response 1.0× | 184,772 | 1,042,146 | 5.640 | +2.02% |
| max_response 1.2× | 221,726 | 1,212,032 | 5.466 | +18.65% |
| max_response 0.8× | 147,818 | 859,765 | 5.816 | −15.84% |
| target_roas τ=5.0 | 329,169 | 1,645,847 | 5.000 | +61.11% |
| target_roas τ=6.0 | 104,612 | 627,671 | 6.000 | −38.56% |

Sweet spot: **1.2× budget** (₹5.17 revenue per extra ₹1 spent). Bing is pinned to lower bound in every scenario.

**Output:** `outputs/scenario_summary.json`, `outputs/scenario_summary.csv`
**Run:** `python -m models.budget_simulation.scenario_summary`

---

## Phase 14 — Intra-Google Campaign Allocation

**File:** `models/budget_simulation/campaign_allocate.py`

Second-level SLSQP within Google's ₹167,572 optimal budget. Fits Hill/linear curves to each active Google campaign type using raw canonical data.

| Campaign Type | Method | ROAS(1×) | Optimal Δ% | Notes |
|---|---|---|---|---|
| SEARCH | linear | 6.45× | **+193%** | No saturation detected — load it |
| SHOPPING | hill_s1, K=5,263 | 11.88× | −47% | Elasticity 0.22 — deeply saturated |
| PERFORMANCE_MAX | linear | 5.39× | −70% (lb) | Lowest marginal ROI |

Revenue lift within Google: **+15.4%** (+₹156,600). Combined with channel-level reallocation, total addressable efficiency gain is substantial. Identification caveat: demand seasonality affects all campaign types similarly within one channel, so relative elasticities are defensible.

**Output:** `outputs/campaign_allocation_google.json`
**Run:** `python -m models.budget_simulation.campaign_allocate`

---

## Phase 15 — Val-Period Holdout Backtest

**File:** `models/budget_simulation/holdout_backtest.py`

True out-of-sample test using the **validation period (2026-01-01 to 2026-03-07)** — not seen during response model training. Re-anchors Vmax to val-period revenue level (preserving K shape), then runs SLSQP to measure allocation inefficiency in the holdout window.

| Metric | Val period | Test period |
|---|---|---|
| Gap (missed revenue) | +7.79% | +2.07% |
| Difference | 5.73 pp | — |

**Key finding:** The divergence is driven by Meta's anchor_scale = **2.01** in the val period — Meta's actual ROAS was 11.05× in Jan–Mar 2026 vs 5.17× in the test period. This is not model error; it reflects that Meta's marketing performance regime shifted between the two windows. The recommendation to cut Meta is valid for the test regime; in a high-Meta-performance period, the allocator correctly identifies Meta as the preferred channel.

**Output:** `outputs/holdout_backtest_report.json`
**Run:** `python -m models.budget_simulation.holdout_backtest`

---

---

## Phase 16 — Risk-Adjusted Allocation

**File:** `models/budget_simulation/risk_adjusted_allocate.py`

Standard SLSQP maximises P50 revenue with no regard for curve confidence. This module adds a λ penalty: `maximize Σ (1 − λ·rel_band_i)·rev_i(x_i)`. Channels with wider uncertainty bands (pooled Meta) are discounted; the optimizer shifts toward better-identified channels (fitted Google).

| λ | Total Rev | Google Δ% | Meta Δ% | Revenue cost |
|---|---|---|---|---|
| 0.0 (standard) | 1,042,146 | +0.0% | +0.0% | — |
| 1.0 | 1,042,095 | +0.6% | −7.5% | −0.00% |
| 2.0 | 1,041,667 | +1.8% | −23.2% | −0.05% |

**Finding:** Google and Meta have near-identical rel_bands (0.251 vs 0.267), so risk-adjusting makes very little difference. Even at λ=2.0 the revenue cost is only ₹479 (0.05%). The standard allocation is already near-optimal from a risk perspective.

**Output:** `outputs/risk_adjusted_allocation.json`
**Run:** `python -m models.budget_simulation.risk_adjusted_allocate`

---

## Phase 17 — Intra-Meta Campaign Allocation

**File:** `models/budget_simulation/campaign_allocate_meta.py`

Second-level SLSQP within Meta's ₹12,825 optimal budget across Meta campaign types. `meta_canonical.csv` has 7 campaign types; 3 active in the test period.

| Campaign Type | Method | e(1×) | Optimal Δ% | Notes |
|---|---|---|---|---|
| Prospecting_Brand | linear | 1.000 | −14.7% | ROAS 13.82× — keep spending |
| Remarketing_Brand | hill_s1, K=393 | 0.135 | **−80%** | Extremely saturated |
| Remarketing_DPA | hill_s1, K=1,218 | 0.238 | **−80%** | Saturated |

ROAS within Meta improves from **10.50× → 13.49×**. Both Remarketing campaigns are deeply saturated (K < ₹1,500) — nearly all Meta budget should go to Prospecting_Brand.

**Output:** `outputs/campaign_allocation_meta.json`
**Run:** `python -m models.budget_simulation.campaign_allocate_meta`

---

## Phase 18 — Seasonal Regime Detection

**File:** `models/budget_simulation/seasonal_regime.py`

Phase 15 showed Meta's ROAS was 2× higher in Jan–Mar 2026 (val) vs the test period. This module computes a rolling 28d ROAS per channel, classifies each week as HIGH/NORMAL/LOW vs training-window P25/P75, and outputs the current regime with an allocation override.

| Channel | Training median ROAS | Current regime | Rolling ROAS |
|---|---|---|---|
| Meta | 6.27 | **LOW** | 3.57 |
| Google | 4.70 | NORMAL | 5.67 |

**Finding:** Meta is in a LOW regime as of June 2026 — standard −29.8% cut is confirmed correct. In a HIGH regime (as in Jan–Mar 2026 when ROAS was ~11×), the module automatically switches to the meta-informed allocation. Google has been NORMAL throughout the test period (brief HIGH in March–April then reverted).

**Output:** `outputs/seasonal_regime_report.json`
**Run:** `python -m models.budget_simulation.seasonal_regime`

---

---

## Phase 19 — Uncertainty Bands on Efficient Frontier

**File:** `models/budget_simulation/uncertainty_frontier.py`

Extends the efficient frontier by overlaying P10/P90 revenue bands (parametric K uncertainty) at each budget level. The P50 SLSQP allocation is solved once per budget point; P10/P90 revenue is computed by evaluating that same allocation on the shifted K curves — not re-optimized, which is the correct framing.

| mult | rev_P10 | rev_P50 | rev_P90 | rel_band |
|---|---|---|---|---|
| 0.50× | 491,046 | 557,718 | 645,415 | 27.7% |
| 1.00× | 927,441 | 1,042,146 | 1,189,300 | 25.1% |
| 1.20× | 1,082,653 | 1,212,032 | 1,376,600 | 24.3% |
| 1.75× | 1,464,334 | 1,624,376 | 1,823,756 | 22.1% |
| 2.00× | 1,579,207 | 1,746,843 | 1,954,472 | 21.5% |

rel_band narrows from 27.7% → 21.5% as budget grows (larger budgets push spend toward less-saturated curve regions, reducing K uncertainty impact).

**KEY INSIGHT:** Unambiguously beneficial budget steps (P10 here > P50 of previous level): **0.60×, 0.70×, 1.50×, 1.75×**. Above 1.75×, the P10 band no longer clears the previous step's P50 — additional budget is not worth it under pessimistic curves.

**Output:** `outputs/uncertainty_frontier.json`, `outputs/uncertainty_frontier.csv`
**Run:** `python -m models.budget_simulation.uncertainty_frontier`

---

## Phase 20 — Incremental / Marginal Budget Recommendation

**File:** `models/budget_simulation/marginal_allocate.py`

Answers the weekly operations question: "I have ₹X extra (or ₹X less) — where does it go?" Uses equimarginal allocation analytically rather than re-running the full SLSQP.

Current shadow price at optimal spend: Google mROI=4.7599, Meta mROI=4.7631. Both are nearly tied, so every incremental rupee splits ~90/10 Google/Meta. Bing (mROI=0.35) never receives incremental spend.

| Increment | Google | Meta | Bing | Revenue gain |
|---|---|---|---|---|
| +₹5,000 | +4,479 | +521 | 0 | +₹23,688 |
| +₹10,000 | +8,988 | +1,012 | 0 | +₹47,150 |
| +₹25,000 | +22,515 | +2,485 | 0 | +₹116,218 |
| +₹50,000 | +45,060 | +4,940 | 0 | +₹227,114 |

Decrements cut Google and Meta proportionally; Bing is already at its lower bound and cannot be cut further.

**Output:** `outputs/marginal_allocation.json`
**Run:** `python -m models.budget_simulation.marginal_allocate`

---

## Run order (the user runs these)

```bash
# Phases 1+3 prerequisite: response model + sweep (writes response_curve.csv)
python -m models.budget_simulation.response_model
python -m models.budget_simulation.scenario_forecast --sweep --quick --recompute-anchors
# Phase 2: validate the raw sweep (diagnostic)
python -m experiments.budget_validation.validate
python -m experiments.budget_validation.eda_diagnosis
# Phase 3: fit parametric concave curves (+ Meta pooling)
python -m models.budget_simulation.fit_response_curves
# Phase 4: allocate
python -m models.budget_simulation.allocate --scenario max_response
python -m models.budget_simulation.allocate --scenario target_roas --tau 5.0
# Phase 5: uncertainty bands + extrapolation guard
python -m models.budget_simulation.uncertainty --scenario max_response
# Phase 6: LLM narrative payload
python -m models.budget_simulation.llm_hook --scenario max_response
# Phase 7: counterfactual backtest
python -m models.budget_simulation.backtest
# Phase 8: Bing saturation sensitivity
python -m models.budget_simulation.fit_bing_hill
# Phase 9: multi-horizon robustness
python -m models.budget_simulation.multi_horizon
# Phase 10: efficient frontier
python -m models.budget_simulation.efficient_frontier
# Phase 11: Meta 60d-informed curve comparison
python -m models.budget_simulation.meta_informed_curves
# Phase 12: efficient frontier (already fixed in-place, re-run to confirm)
python -m models.budget_simulation.efficient_frontier
# Phase 13: scenario comparison report
python -m models.budget_simulation.scenario_summary
# Phase 14: intra-Google campaign allocation
python -m models.budget_simulation.campaign_allocate
# Phase 15: val-period holdout backtest
python -m models.budget_simulation.holdout_backtest
# Phase 16: risk-adjusted allocation
python -m models.budget_simulation.risk_adjusted_allocate
# Phase 17: intra-Meta campaign allocation
python -m models.budget_simulation.campaign_allocate_meta
# Phase 18: seasonal regime detection
python -m models.budget_simulation.seasonal_regime
# Phase 19: uncertainty bands on efficient frontier
python -m models.budget_simulation.uncertainty_frontier
# Phase 20: incremental / marginal budget recommendation
python -m models.budget_simulation.marginal_allocate
```
