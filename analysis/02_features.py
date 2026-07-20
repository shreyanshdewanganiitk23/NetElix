"""
Feature engineering + correlation analysis — AIgnition 3.0.

Builds a complete feature store keyed by (date, channel, campaign_id),
then shows correlation diagnostics and baseline recommendations.

Outputs to analysis/plots/features/.
Run from the project root:
    python analysis/02_features.py
"""
from __future__ import annotations

import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAN_DIR   = os.path.join(BASE_DIR, "data", "canonical")
PLOT_DIR  = os.path.join(BASE_DIR, "analysis", "plots", "features")
os.makedirs(PLOT_DIR, exist_ok=True)

CHANNELS = ["google", "meta", "bing"]
PALETTE  = {"google": "#4285F4", "meta": "#0082FB", "bing": "#00809D"}

# ---------------------------------------------------------------------------
# Load combined canonical data
# ---------------------------------------------------------------------------
print("Loading data …")
combined = pd.read_csv(os.path.join(CAN_DIR, "combined_canonical.csv"), parse_dates=["date"])
combined["revenue"] = combined["revenue"].fillna(0)
combined["spend"]   = combined["spend"].fillna(0)
combined["clicks"]  = combined["clicks"].fillna(0)
combined["impressions"] = combined["impressions"].fillna(0)
combined["conversions"] = combined["conversions"].fillna(0)
combined = combined.sort_values(["channel", "campaign_id", "date"]).reset_index(drop=True)
print(f"  {len(combined):,} rows loaded")


# ===========================================================================
# Feature construction
# ===========================================================================

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a full feature store from the canonical DataFrame.
    All rolling/lag features are computed within each (channel, campaign_id) group
    to avoid cross-series contamination.
    """
    out = df.copy()

    # -----------------------------------------------------------------------
    # 1. Calendar features
    # -----------------------------------------------------------------------
    out["month"]        = out["date"].dt.month
    out["quarter"]      = out["date"].dt.quarter
    out["week"]         = out["date"].dt.isocalendar().week.astype(int)
    out["dow"]          = out["date"].dt.dayofweek          # 0=Mon … 6=Sun
    out["day_of_month"] = out["date"].dt.day
    out["is_weekend"]   = (out["dow"] >= 5).astype(int)
    out["year"]         = out["date"].dt.year
    out["day_of_year"]  = out["date"].dt.dayofyear

    # Trend index (days since first date in the dataset)
    origin = out["date"].min()
    out["trend_index"] = (out["date"] - origin).dt.days

    # -----------------------------------------------------------------------
    # 2. Fourier terms — annual (period=365) and weekly (period=7)
    # -----------------------------------------------------------------------
    for k in [1, 2, 3]:
        out[f"sin_annual_{k}"]  = np.sin(2 * np.pi * k * out["day_of_year"] / 365.25)
        out[f"cos_annual_{k}"]  = np.cos(2 * np.pi * k * out["day_of_year"] / 365.25)
    for k in [1, 2]:
        out[f"sin_weekly_{k}"]  = np.sin(2 * np.pi * k * out["dow"] / 7)
        out[f"cos_weekly_{k}"]  = np.cos(2 * np.pi * k * out["dow"] / 7)

    # -----------------------------------------------------------------------
    # 3. Holiday / event flags  (India-focused e-commerce)
    # -----------------------------------------------------------------------
    HOLIDAY_RANGES = [
        # (month, day_start, day_end, label)
        (11, 20, 30, "black_friday_window"),   # US events affect global e-comm
        (12,  1, 15, "cyber_week_extended"),
        (12, 20, 31, "xmas_nye_window"),
        (10, 15, 25, "diwali_window"),          # approximate; shifts annually
        (1,  26, 26, "republic_day_in"),
        (8,  15, 15, "independence_day_in"),
    ]
    for month, d_start, d_end, label in HOLIDAY_RANGES:
        mask = (out["month"] == month) & (out["day_of_month"] >= d_start) & (out["day_of_month"] <= d_end)
        out[f"holiday_{label}"] = mask.astype(int)

    out["is_q4"] = (out["quarter"] == 4).astype(int)
    out["is_eom"] = (out["day_of_month"] >= 28).astype(int)    # end-of-month

    # -----------------------------------------------------------------------
    # 4. Log1p target transforms
    # -----------------------------------------------------------------------
    out["log_revenue"]     = np.log1p(out["revenue"])
    out["log_spend"]       = np.log1p(out["spend"])
    out["log_clicks"]      = np.log1p(out["clicks"])
    out["log_impressions"] = np.log1p(out["impressions"])

    # -----------------------------------------------------------------------
    # 5. Derived ratio features (before lag — ratios of the same day)
    # -----------------------------------------------------------------------
    sp = out["spend"].replace(0, np.nan)
    cl = out["clicks"].replace(0, np.nan)
    im = out["impressions"].replace(0, np.nan)
    cv = out["conversions"].replace(0, np.nan)

    out["roas"]  = out["revenue"] / sp
    out["cpc"]   = sp / cl                         # cost per click
    out["cpm"]   = sp / im * 1000                  # cost per mille
    out["ctr"]   = cl / im                         # click-through rate
    out["cvr"]   = cv / cl                         # conversion rate
    out["aov"]   = out["revenue"] / cv             # avg order value proxy

    # Budget utilization
    bg = out["budget"].replace(0, np.nan)
    out["budget_utilization"] = (sp / bg).clip(0, 2)

    # -----------------------------------------------------------------------
    # 6. Adstock transform — geometric carryover of spend (θ=0.5)
    # -----------------------------------------------------------------------
    THETA = 0.5  # decay rate

    def adstock_transform(series: pd.Series, theta: float = 0.5) -> pd.Series:
        out_arr = np.zeros(len(series))
        vals = series.fillna(0).values
        out_arr[0] = vals[0]
        for i in range(1, len(vals)):
            out_arr[i] = vals[i] + theta * out_arr[i - 1]
        return pd.Series(out_arr, index=series.index)

    out["adstock_spend"] = (
        out.groupby(["channel", "campaign_id"])["spend"]
        .transform(lambda s: adstock_transform(s, THETA))
    )
    out["log_adstock_spend"] = np.log1p(out["adstock_spend"])

    # Hill saturation transform  (Vmax=1 normalised; K = median adstock spend per campaign-type)
    def hill_transform(x: pd.Series, k: float, n: float = 2.0) -> pd.Series:
        k = max(k, 1e-6)
        xn = x.fillna(0) ** n
        return xn / (k ** n + xn)

    # Compute K per (channel, campaign_type) from adstock
    k_map = out.groupby(["channel", "campaign_type"])["adstock_spend"].median().to_dict()
    out["K_saturation"] = out.apply(
        lambda r: k_map.get((r["channel"], r["campaign_type"]), 1.0), axis=1
    )
    out["hill_spend"] = hill_transform(out["adstock_spend"], k=out["K_saturation"].mean())

    # -----------------------------------------------------------------------
    # 7. Lag features — computed within each campaign
    # -----------------------------------------------------------------------
    LAG_DAYS = [1, 7, 14, 28, 365]

    def lag_within(df_grp: pd.DataFrame, col: str, lags: list[int]) -> pd.DataFrame:
        df_grp = df_grp.sort_values("date")
        for lag in lags:
            df_grp[f"{col}_lag{lag}"] = df_grp[col].shift(lag)
        return df_grp

    out = (
        out.groupby(["channel", "campaign_id"], group_keys=False)
        .apply(lambda g: lag_within(g, "revenue", LAG_DAYS))
    )
    out = (
        out.groupby(["channel", "campaign_id"], group_keys=False)
        .apply(lambda g: lag_within(g, "spend", [1, 7, 14, 28]))
    )

    # -----------------------------------------------------------------------
    # 8. Rolling features — computed within each campaign
    # -----------------------------------------------------------------------
    WINDOWS = [7, 14, 28, 90]

    def rolling_within(df_grp: pd.DataFrame, col: str, windows: list[int]) -> pd.DataFrame:
        df_grp = df_grp.sort_values("date")
        for w in windows:
            df_grp[f"{col}_roll{w}_mean"] = df_grp[col].shift(1).rolling(w, min_periods=1).mean()
            df_grp[f"{col}_roll{w}_std"]  = df_grp[col].shift(1).rolling(w, min_periods=1).std()
        return df_grp

    out = (
        out.groupby(["channel", "campaign_id"], group_keys=False)
        .apply(lambda g: rolling_within(g, "revenue", WINDOWS))
    )
    out = (
        out.groupby(["channel", "campaign_id"], group_keys=False)
        .apply(lambda g: rolling_within(g, "spend",   [7, 28]))
    )
    out = (
        out.groupby(["channel", "campaign_id"], group_keys=False)
        .apply(lambda g: rolling_within(g, "roas",    [7, 28]))
    )

    # -----------------------------------------------------------------------
    # 9. EWMA features
    # -----------------------------------------------------------------------
    SPANS = [7, 28]

    def ewma_within(df_grp: pd.DataFrame, col: str, spans: list[int]) -> pd.DataFrame:
        df_grp = df_grp.sort_values("date")
        for sp in spans:
            df_grp[f"{col}_ewm{sp}"] = df_grp[col].shift(1).ewm(span=sp, min_periods=1).mean()
        return df_grp

    out = (
        out.groupby(["channel", "campaign_id"], group_keys=False)
        .apply(lambda g: ewma_within(g, "revenue", SPANS))
    )
    out = (
        out.groupby(["channel", "campaign_id"], group_keys=False)
        .apply(lambda g: ewma_within(g, "roas", SPANS))
    )

    # -----------------------------------------------------------------------
    # 10. Cross-campaign / channel-level rolling features
    # -----------------------------------------------------------------------
    channel_daily = out.groupby(["channel", "date"])["revenue"].sum().reset_index()
    channel_daily.rename(columns={"revenue": "ch_daily_revenue"}, inplace=True)
    for w in [7, 28]:
        channel_daily[f"ch_rev_roll{w}"] = (
            channel_daily.groupby("channel")["ch_daily_revenue"]
            .transform(lambda s: s.sort_index().shift(1).rolling(w, min_periods=1).mean())
        )
    out = out.merge(channel_daily, on=["channel", "date"], how="left")

    # Campaign's revenue share of its channel (lagged 7d)
    out["camp_ch_rev_share_lag7"] = (
        out["revenue_lag7"] / out["ch_rev_roll7"].replace(0, np.nan)
    ).clip(0, 1)

    # -----------------------------------------------------------------------
    # 11. Categorical encodings
    # -----------------------------------------------------------------------
    out["channel_enc"]   = out["channel"].map({"google": 0, "meta": 1, "bing": 2})
    type_enc = {t: i for i, t in enumerate(sorted(out["campaign_type"].dropna().unique()))}
    out["camp_type_enc"] = out["campaign_type"].map(type_enc).fillna(-1).astype(int)

    return out


print("Building feature store …")
features = build_features(combined)
print(f"  Feature store: {features.shape[0]:,} rows × {features.shape[1]} columns")

# Save feature store
out_path = os.path.join(BASE_DIR, "analysis", "feature_store.csv.gz")
features.to_csv(out_path, index=False, compression="gzip")
print(f"  Saved → {out_path}")


# ===========================================================================
# Correlation analysis — revenue vs features
# ===========================================================================
print("\nRunning correlation analysis …")

NUMERIC_FEATURES = [
    # Calendar
    "month", "quarter", "dow", "is_weekend", "is_q4", "trend_index",
    # Fourier
    "sin_annual_1", "cos_annual_1", "sin_annual_2", "cos_annual_2",
    # Flags
    "holiday_black_friday_window", "holiday_diwali_window",
    # Spend signals
    "log_spend", "log_adstock_spend", "hill_spend", "budget_utilization",
    # Lag revenue
    "revenue_lag1", "revenue_lag7", "revenue_lag14", "revenue_lag28", "revenue_lag365",
    # Rolling revenue
    "revenue_roll7_mean", "revenue_roll28_mean", "revenue_roll90_mean",
    # EWMA
    "revenue_ewm7", "revenue_ewm28",
    # Ratios
    "roas", "ctr", "cvr", "cpc",
    # Cross-campaign
    "ch_rev_roll7", "camp_ch_rev_share_lag7",
]

TARGET = "log_revenue"

# Build correlation table for each channel
print("\n  Spearman correlations with log(revenue+1):")

corr_results = {}
for ch in CHANNELS:
    df_ch = features[features["channel"] == ch].copy()
    corrs = {}
    for col in NUMERIC_FEATURES:
        if col in df_ch.columns:
            valid = df_ch[[col, TARGET]].dropna()
            if len(valid) < 50:
                continue
            r, p = stats.spearmanr(valid[col], valid[TARGET])
            corrs[col] = {"r": r, "p": p, "n": len(valid)}
    corr_results[ch] = pd.DataFrame(corrs).T.sort_values("r", key=abs, ascending=False)
    print(f"\n  {ch.upper()} — top 15 features:")
    print(corr_results[ch].head(15)[["r","p"]].round(3).to_string())


# ===========================================================================
# Plot: Feature correlation bar charts per channel
# ===========================================================================
print("\n[Plot] Feature correlations …")

fig, axes = plt.subplots(1, 3, figsize=(22, 9))
fig.suptitle("Spearman Correlation with log(Revenue) — Top Features", fontsize=13, fontweight="bold")

for ax, ch in zip(axes, CHANNELS):
    cr = corr_results[ch].dropna()
    cr = cr.head(20)
    colors = ["#d62728" if v < 0 else "#2ca02c" for v in cr["r"]]
    ax.barh(cr.index[::-1], cr["r"][::-1], color=colors[::-1])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Spearman ρ")
    ax.set_title(f"{ch.upper()}")
    ax.set_xlim(-1, 1)
    for i, (idx, row) in enumerate(cr.iloc[::-1].iterrows()):
        ax.text(row["r"] + (0.02 if row["r"] >= 0 else -0.02),
                i, f"{row['r']:.2f}", va="center", ha="left" if row["r"] >= 0 else "right",
                fontsize=7)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "01_feature_correlations.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# Plot: Correlation heatmap — key feature groups × channels
# ===========================================================================
print("[Plot] Correlation heatmap …")

KEY_FEATURES = [
    "month", "is_q4", "sin_annual_1", "cos_annual_1",
    "log_spend", "log_adstock_spend", "hill_spend",
    "revenue_lag1", "revenue_lag7", "revenue_lag28", "revenue_lag365",
    "revenue_roll7_mean", "revenue_roll28_mean",
    "revenue_ewm7", "revenue_ewm28",
    "roas", "ctr", "log_revenue",
]

fig, axes = plt.subplots(1, 3, figsize=(24, 10))
fig.suptitle("Feature Correlation Heatmap — per Channel", fontsize=13, fontweight="bold")

for ax, ch in zip(axes, CHANNELS):
    df_ch = features[features["channel"] == ch]
    cols  = [c for c in KEY_FEATURES if c in df_ch.columns]
    corr  = df_ch[cols].dropna().corr(method="spearman")
    mask  = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, ax=ax, mask=mask, cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, annot=True, fmt=".1f", annot_kws={"fontsize": 6},
                linewidths=0.3, cbar_kws={"shrink": 0.6})
    ax.set_title(ch.upper(), fontsize=11)
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.tick_params(axis="y", rotation=0,  labelsize=7)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "02_correlation_heatmap.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# Plot: Lag feature patterns — how revenue_lag365 tracks actual
# ===========================================================================
print("[Plot] Lag-365 vs actual …")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Revenue lag-365 vs Actual — Seasonal Signal Strength", fontsize=12)

for ax, ch in zip(axes, CHANNELS):
    df_ch = features[features["channel"] == ch].copy()
    daily = df_ch.groupby("date")[["revenue", "revenue_lag365"]].sum().dropna()
    daily = daily[daily["revenue_lag365"] > 0]

    ax.scatter(daily["revenue_lag365"], daily["revenue"], alpha=0.3,
               s=10, color=PALETTE[ch])
    # OLS line
    x = daily["revenue_lag365"].values
    y = daily["revenue"].values
    m, b = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, m * xs + b, color="black", lw=1.5, label=f"slope={m:.2f}")
    r, _ = stats.spearmanr(x, y)
    ax.set_xlabel("Revenue lag-365 (₹)")
    ax.set_ylabel("Revenue today (₹)")
    ax.set_title(f"{ch.upper()} — ρ={r:.3f}", fontsize=11)
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "03_lag365_vs_actual.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# Plot: Fourier seasonality — reconstructed seasonal component
# ===========================================================================
print("[Plot] Fourier seasonal reconstruction …")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Fourier Annual Seasonality — Reconstructed (3 harmonics)", fontsize=12)

doy = np.arange(1, 366)

for ax, ch in zip(axes, CHANNELS):
    df_ch = features[features["channel"] == ch].copy()
    # Simple OLS: log_revenue ~ Fourier terms
    cols = ["sin_annual_1","cos_annual_1","sin_annual_2","cos_annual_2",
            "sin_annual_3","cos_annual_3"]
    valid = df_ch[cols + ["log_revenue"]].dropna()
    if len(valid) < 100:
        continue
    X = valid[cols].values
    y = valid["log_revenue"].values
    # Add intercept
    Xb = np.column_stack([np.ones(len(X)), X])
    coef, _, _, _ = np.linalg.lstsq(Xb, y, rcond=None)

    # Reconstruct over a full year
    fourier_year = np.column_stack([
        np.ones(365),
        np.sin(2*np.pi*1*doy/365.25), np.cos(2*np.pi*1*doy/365.25),
        np.sin(2*np.pi*2*doy/365.25), np.cos(2*np.pi*2*doy/365.25),
        np.sin(2*np.pi*3*doy/365.25), np.cos(2*np.pi*3*doy/365.25),
    ])
    seasonal = fourier_year @ coef

    ax.plot(doy, seasonal, color=PALETTE[ch], lw=2)
    ax.axhline(coef[0], color="gray", lw=1, linestyle="--", label="mean")
    ax.set_xlabel("Day of Year")
    ax.set_ylabel("log(Revenue) fitted seasonal")
    ax.set_title(ch.upper())
    ax.legend(fontsize=8)
    # Mark peak
    peak_doy = doy[np.argmax(seasonal)]
    ax.annotate(f"Peak: DOY {peak_doy}", xy=(peak_doy, seasonal.max()),
                xytext=(peak_doy - 40, seasonal.max() - 0.3),
                arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "04_fourier_seasonal.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# Plot: Adstock vs raw spend  (Google PMAX example)
# ===========================================================================
print("[Plot] Adstock + Hill saturation …")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Adstock Carryover & Hill Saturation — Google PMAX (example)", fontsize=12)

df_pm = features[(features["channel"] == "google") & (features["campaign_type"] == "PERFORMANCE_MAX")]
daily_pm = df_pm.groupby("date")[["spend", "adstock_spend", "revenue"]].sum().sort_index()
daily_pm = daily_pm.iloc[:120]  # first 120 days for clarity

ax = axes[0]
ax.plot(daily_pm.index, daily_pm["spend"],        label="Raw spend",    color="orange", lw=1)
ax.plot(daily_pm.index, daily_pm["adstock_spend"], label="Adstock (θ=0.5)", color="red", lw=1.5)
ax.set_ylabel("Spend (₹)")
ax.set_title("Adstock Carryover Effect")
ax.legend(fontsize=8)
ax.tick_params(axis="x", rotation=30)

ax = axes[1]
x_range = np.linspace(0, daily_pm["adstock_spend"].quantile(0.95) * 1.5, 200)
K = daily_pm["adstock_spend"].median()
for n_val in [1.0, 2.0, 3.0]:
    hill = x_range**n_val / (K**n_val + x_range**n_val)
    ax.plot(x_range, hill, label=f"Hill(n={n_val:.0f})", lw=1.5)
ax.axvline(K, color="gray", lw=1, linestyle="--", label=f"K={K:.0f} (median)")
ax.set_xlabel("Adstocked Spend")
ax.set_ylabel("Saturation (0→1)")
ax.set_title("Hill Saturation Curves")
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "05_adstock_hill.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# Plot: Feature importance proxy — variance explained by feature groups
# ===========================================================================
print("[Plot] Feature group variance explained …")

FEATURE_GROUPS = {
    "Calendar (month, DOW, trend)": ["month", "dow", "trend_index", "is_weekend", "quarter"],
    "Fourier (annual)":             ["sin_annual_1", "cos_annual_1", "sin_annual_2", "cos_annual_2"],
    "Holiday flags":                ["is_q4", "holiday_black_friday_window", "holiday_diwali_window"],
    "Spend (raw + adstock)":        ["log_spend", "log_adstock_spend", "hill_spend"],
    "Revenue lags":                 ["revenue_lag1", "revenue_lag7", "revenue_lag28"],
    "Revenue lag-365 (YoY)":        ["revenue_lag365"],
    "Rolling stats":                ["revenue_roll7_mean", "revenue_roll28_mean"],
    "ROAS / ratios":                ["roas", "ctr", "cvr"],
}

fig, axes = plt.subplots(1, 3, figsize=(18, 7))
fig.suptitle("Variance Explained by Feature Group (R² from OLS regressing log_revenue)", fontsize=12)

for ax, ch in zip(axes, CHANNELS):
    df_ch = features[features["channel"] == ch][["log_revenue"] + list(set(
        c for grp in FEATURE_GROUPS.values() for c in grp
    ))].dropna()
    if len(df_ch) < 50:
        continue

    y = df_ch["log_revenue"].values
    y_centered = y - y.mean()
    ss_total = (y_centered ** 2).sum()

    r2s = {}
    for group, cols in FEATURE_GROUPS.items():
        avail = [c for c in cols if c in df_ch.columns]
        if not avail:
            r2s[group] = 0.0
            continue
        X = df_ch[avail].fillna(0).values
        Xb = np.column_stack([np.ones(len(X)), X])
        try:
            coef, _, _, _ = np.linalg.lstsq(Xb, y, rcond=None)
            y_hat = Xb @ coef
            ss_res = ((y - y_hat) ** 2).sum()
            r2 = max(0, 1 - ss_res / ss_total)
        except Exception:
            r2 = 0.0
        r2s[group] = r2

    groups = list(r2s.keys())
    vals   = [r2s[g] for g in groups]
    colors = plt.cm.viridis(np.linspace(0.2, 0.85, len(groups)))
    bars = ax.barh(groups, vals, color=colors)
    ax.set_xlabel("R² (OLS, in-sample)")
    ax.set_title(ch.upper())
    ax.set_xlim(0, 1)
    for bar, v in zip(bars, vals):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{v:.2f}", va="center", fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "06_feature_group_r2.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# Baseline recommendation analysis  — naive, ETS, seasonal-naive estimates
# ===========================================================================
print("\n[Baseline] Computing naive benchmark errors …")

def smape(actual, forecast):
    """Symmetric MAPE — robust to zeros."""
    denom = (np.abs(actual) + np.abs(forecast)) / 2
    mask  = denom > 0
    return np.mean(np.abs(actual[mask] - forecast[mask]) / denom[mask]) * 100

def wape(actual, forecast):
    """Weighted absolute % error — more robust than MAPE."""
    return np.sum(np.abs(actual - forecast)) / np.sum(np.abs(actual)) * 100 if np.sum(np.abs(actual)) > 0 else np.nan

def rmsse(actual, forecast, naive_errors):
    """Root-mean-squared-scaled-error (M5 metric)."""
    mse_model = np.mean((actual - forecast) ** 2)
    mse_naive = np.mean(naive_errors ** 2)
    return np.sqrt(mse_model / mse_naive) if mse_naive > 0 else np.nan

baseline_results = {}

for ch in CHANNELS:
    df_ch = features[features["channel"] == ch].copy()
    # Aggregate to channel-daily level
    daily = df_ch.groupby("date")["revenue"].sum().sort_index().reset_index()
    daily.columns = ["date", "revenue"]
    daily = daily.sort_values("date").reset_index(drop=True)

    n = len(daily)
    if n < 60:
        continue

    # Hold out last 30 days
    train = daily.iloc[:-30]["revenue"].values
    test  = daily.iloc[-30:]["revenue"].values
    test_dates = daily.iloc[-30:]["date"].values

    # Naive 1: last value
    naive1 = np.full(30, train[-1])

    # Naive 2: same weekday last year
    def seasonal_naive_365(train, h, period=365):
        preds = []
        for i in range(h):
            idx = len(train) - period + i
            if idx >= 0:
                preds.append(train[idx])
            else:
                preds.append(train[-1])
        return np.array(preds)

    naive_sn = seasonal_naive_365(train, 30, 365)

    # Naive 3: rolling 28-day mean (simple moving average)
    sma28 = np.full(30, train[-28:].mean())

    # Naive 4: simple ETS-like (Holt-Winters additive via EWMA + seasonal index)
    alpha = 0.3
    ets_level = train[-1]
    ets_preds = np.array([ets_level] * 30)
    for i in range(1, 30):
        ets_level = alpha * test[i-1] + (1 - alpha) * ets_level
        ets_preds[i] = ets_level

    # Naive 5: seasonal-naive with 7-day period
    naive7 = np.array([train[-(7 - (i % 7))] for i in range(30)])

    # Naive errors for RMSSE denominator (seasonal-naive 365 errors on train)
    naive_train_err = train[365:] - train[:-365]

    methods = {
        "Last value (naive)":   naive1,
        "Seasonal-naive 365":   naive_sn,
        "SMA-28":               sma28,
        "Simple ETS":           ets_preds,
        "Seasonal-naive 7":     naive7,
    }

    results = {}
    for name, preds in methods.items():
        smape_v = smape(test, preds)
        wape_v  = wape(test, preds)
        rmsse_v = rmsse(test, preds, naive_train_err) if len(naive_train_err) > 0 else np.nan
        results[name] = {"sMAPE": smape_v, "WAPE": wape_v, "RMSSE": rmsse_v}

    baseline_results[ch] = pd.DataFrame(results).T

print("\n  ==========================================")
print("  BASELINE BENCHMARK RESULTS (30-day hold-out)")
print("  ==========================================")
for ch, res in baseline_results.items():
    print(f"\n  {ch.upper()}:")
    print(res.round(3).to_string())


# ===========================================================================
# Plot: Baseline comparison
# ===========================================================================
print("[Plot] Baseline comparison …")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Baseline Model Comparison — 30-day Hold-out sMAPE", fontsize=13)

for ax, ch in zip(axes, CHANNELS):
    if ch not in baseline_results:
        continue
    res = baseline_results[ch]["sMAPE"].sort_values()
    colors = ["#2ca02c" if i == 0 else "#aec7e8" for i in range(len(res))]
    ax.barh(res.index, res.values, color=colors)
    ax.set_xlabel("sMAPE (%)")
    ax.set_title(ch.upper())
    for i, (idx, v) in enumerate(res.items()):
        ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, res.max() * 1.3)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "07_baseline_comparison.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# Print final baseline recommendation
# ===========================================================================
print("\n" + "=" * 60)
print("BASELINE RECOMMENDATION SUMMARY")
print("=" * 60)

for ch, res in baseline_results.items():
    best = res["sMAPE"].idxmin()
    best_smape = res.loc[best, "sMAPE"]
    best_rmsse = res.loc[best, "RMSSE"]
    print(f"\n{ch.upper()}")
    print(f"  Best baseline: {best}")
    print(f"  sMAPE: {best_smape:.1f}% | RMSSE: {best_rmsse:.3f}")
    print(f"  → Beat this with LightGBM-quantile + lag-365 features")


print(f"\n✓ Features complete. {len(os.listdir(PLOT_DIR))} plots saved to {PLOT_DIR}/")
print(f"  Feature store saved to analysis/feature_store.parquet")
print(f"  Feature store shape: {features.shape}")
print(f"\n  Feature columns ({features.shape[1]} total):")
feat_cols = [c for c in features.columns if c not in combined.columns or c in ["log_revenue","log_spend","roas"]]
print("  " + ", ".join(feat_cols[:40]))
if len(feat_cols) > 40:
    print(f"  ... and {len(feat_cols)-40} more")
