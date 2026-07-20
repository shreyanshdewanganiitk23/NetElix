"""
EDA — AIgnition 3.0 probabilistic forecasting pipeline.

Outputs all plots to analysis/plots/eda/.
Run from the project root:
    python analysis/01_eda.py
"""
from __future__ import annotations

import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAN_DIR   = os.path.join(BASE_DIR, "data", "canonical")
PLOT_DIR  = os.path.join(BASE_DIR, "analysis", "plots", "eda")
os.makedirs(PLOT_DIR, exist_ok=True)

CHANNELS  = ["google", "meta", "bing"]
PALETTE   = {"google": "#4285F4", "meta": "#0082FB", "bing": "#00809D"}
PALETTE_TYPE = sns.color_palette("tab10", 12)

# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
print("Loading canonical data …")
combined = pd.read_csv(os.path.join(CAN_DIR, "combined_canonical.csv"), parse_dates=["date"])
combined["revenue"] = combined["revenue"].fillna(0)
combined["spend"]   = combined["spend"].fillna(0)

dfs = {ch: combined[combined["channel"] == ch].copy() for ch in CHANNELS}

print(f"  Combined: {len(combined):,} rows | {combined['date'].min().date()} → {combined['date'].max().date()}")
for ch, df in dfs.items():
    print(f"  {ch:7s}: {len(df):,} rows | {df['date'].min().date()} → {df['date'].max().date()} | "
          f"{df['campaign_id'].nunique()} campaigns")


# ===========================================================================
# 1. Dataset overview table
# ===========================================================================
print("\n[1] Dataset overview …")

rows = []
for ch, df in dfs.items():
    daily_rev = df.groupby("date")["revenue"].sum()
    daily_sp  = df.groupby("date")["spend"].sum()
    rows.append({
        "channel":        ch,
        "rows":           len(df),
        "campaigns":      df["campaign_id"].nunique(),
        "days":           df["date"].nunique(),
        "total_spend":    df["spend"].sum(),
        "total_revenue":  df["revenue"].sum(),
        "ROAS":           df["revenue"].sum() / max(df["spend"].sum(), 1),
        "zero_rev_pct":   (df["revenue"] == 0).mean() * 100,
        "daily_rev_mean": daily_rev.mean(),
        "daily_rev_std":  daily_rev.std(),
    })
overview = pd.DataFrame(rows).set_index("channel")
print(overview.to_string())


# ===========================================================================
# 2. Daily revenue + spend time series per channel  (3-panel)
# ===========================================================================
print("[2] Daily revenue + spend time series …")

fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=False)
fig.suptitle("Daily Revenue & Spend — per Channel", fontsize=14, fontweight="bold")

for ax, ch in zip(axes, CHANNELS):
    df  = dfs[ch]
    daily = df.groupby("date")[["revenue", "spend"]].sum().reset_index()
    daily = daily.sort_values("date")

    ax.fill_between(daily["date"], daily["revenue"], alpha=0.3, color=PALETTE[ch], label="Revenue")
    ax.plot(daily["date"], daily["revenue"], color=PALETTE[ch], lw=1)

    ax2 = ax.twinx()
    ax2.plot(daily["date"], daily["spend"], color="orange", lw=1, alpha=0.7, label="Spend")
    ax2.set_ylabel("Spend (₹)", fontsize=9, color="orange")
    ax2.tick_params(axis="y", labelcolor="orange")

    ax.set_title(f"{ch.upper()} — ROAS {overview.loc[ch,'ROAS']:.2f}x", fontsize=11)
    ax.set_ylabel("Revenue (₹)", fontsize=9, color=PALETTE[ch])
    ax.tick_params(axis="y", labelcolor=PALETTE[ch])

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "01_daily_revenue_spend.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# 3. Monthly seasonal index (all channels overlaid)
# ===========================================================================
print("[3] Monthly seasonal indices …")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Monthly Revenue Seasonal Index (month mean / overall mean)", fontsize=13, fontweight="bold")

month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

for ax, ch in zip(axes, CHANNELS):
    df    = dfs[ch]
    daily = df.groupby("date")["revenue"].sum().reset_index()
    daily["month"] = daily["date"].dt.month
    monthly_idx = daily.groupby("month")["revenue"].mean()
    monthly_idx = monthly_idx / monthly_idx.mean()

    colors = ["#d62728" if m in [11, 12] else "#aec7e8" for m in monthly_idx.index]
    ax.bar(month_names, monthly_idx.values, color=colors, edgecolor="white", linewidth=0.5)
    ax.axhline(1.0, color="gray", linestyle="--", lw=1)
    ax.set_title(ch.upper(), fontsize=11)
    ax.set_ylabel("Seasonal Index", fontsize=9)
    ax.set_ylim(0, monthly_idx.max() * 1.2)
    for i, v in enumerate(monthly_idx.values):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=7, rotation=45)
    ax.tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "02_monthly_seasonal_index.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# 4. Day-of-week patterns
# ===========================================================================
print("[4] Day-of-week patterns …")

dow_names = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
fig.suptitle("Revenue by Day of Week (mean daily revenue)", fontsize=13, fontweight="bold")

for ax, ch in zip(axes, CHANNELS):
    df    = dfs[ch]
    daily = df.groupby("date")["revenue"].sum().reset_index()
    daily["dow"] = daily["date"].dt.dayofweek
    dow_rev = daily.groupby("dow")["revenue"].mean()
    ax.bar(dow_names, [dow_rev.get(i, 0) for i in range(7)], color=PALETTE[ch], alpha=0.8)
    ax.set_title(ch.upper(), fontsize=11)
    ax.set_ylabel("Mean Daily Revenue (₹)", fontsize=9)
    ax.tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "03_dow_patterns.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# 5. Campaign-type revenue breakdown (stacked bar chart by month)
# ===========================================================================
print("[5] Campaign-type revenue breakdown …")

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle("Monthly Revenue by Campaign Type", fontsize=13, fontweight="bold")

for ax, ch in zip(axes, CHANNELS):
    df = dfs[ch].copy()
    df["ym"] = df["date"].dt.to_period("M").astype(str)
    pivot = df.groupby(["ym", "campaign_type"])["revenue"].sum().unstack(fill_value=0)
    pivot = pivot.sort_index()

    cmap = plt.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(pivot.columns))]
    pivot.plot(kind="bar", stacked=True, ax=ax, color=colors, width=0.8, legend=True)
    ax.set_title(ch.upper(), fontsize=11)
    ax.set_ylabel("Revenue (₹)", fontsize=9)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=45, labelsize=6)
    ax.legend(fontsize=6, loc="upper left")

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "04_campaign_type_revenue.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# 6. Year-over-year overlay (Google — longest history)
# ===========================================================================
print("[6] Year-over-year overlay (Google) …")

df_g = dfs["google"].groupby("date")["revenue"].sum().reset_index().sort_values("date")
df_g["doy"] = df_g["date"].dt.dayofyear
df_g["year"] = df_g["date"].dt.year

fig, ax = plt.subplots(figsize=(14, 5))
for yr, grp in df_g.groupby("year"):
    smooth = grp["revenue"].rolling(7, min_periods=1, center=True).mean()
    ax.plot(grp["doy"].values, smooth.values, label=str(yr), lw=1.5)

ax.set_xlabel("Day of Year")
ax.set_ylabel("7-day rolling avg revenue (₹)")
ax.set_title("Google — Year-over-Year Revenue Overlay (7d rolling)", fontsize=12)
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "05_yoy_overlay_google.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# 7. STL decomposition — Google channel-level daily revenue
# ===========================================================================
print("[7] STL decomposition (Google) …")

google_daily = dfs["google"].groupby("date")["revenue"].sum().sort_index()
google_daily = google_daily.asfreq("D", fill_value=0)

stl = STL(google_daily, period=365, robust=True)
res = stl.fit()

fig, axes = plt.subplots(4, 1, figsize=(16, 10), sharex=True)
fig.suptitle("STL Decomposition — Google Daily Revenue", fontsize=13, fontweight="bold")
axes[0].plot(google_daily.index, google_daily.values, lw=0.8, color=PALETTE["google"])
axes[0].set_title("Observed", fontsize=10)
axes[1].plot(google_daily.index, res.trend, lw=1, color="navy")
axes[1].set_title("Trend", fontsize=10)
axes[2].plot(google_daily.index, res.seasonal, lw=0.8, color="green")
axes[2].set_title("Seasonal (annual)", fontsize=10)
axes[3].plot(google_daily.index, res.resid, lw=0.5, color="gray")
axes[3].axhline(0, color="black", lw=0.5)
axes[3].set_title("Residual", fontsize=10)
for ax in axes:
    ax.set_ylabel("Revenue (₹)", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "06_stl_decomposition_google.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# 8. ACF / PACF — Google daily revenue
# ===========================================================================
print("[8] ACF / PACF (Google) …")

fig, axes = plt.subplots(2, 1, figsize=(14, 7))
fig.suptitle("ACF & PACF — Google Daily Revenue (up to 60 lags)", fontsize=12)
plot_acf(google_daily.values, lags=60, ax=axes[0], title="ACF")
plot_pacf(google_daily.values, lags=60, ax=axes[1], title="PACF", method="ywm")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "07_acf_pacf_google.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# 9. Spend ↔ Revenue scatter (log-log) per campaign type
# ===========================================================================
print("[9] Spend vs Revenue scatter (log-log) …")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Spend vs Revenue (log-log) by Campaign Type — monthly aggregated", fontsize=13)

for ax, ch in zip(axes, CHANNELS):
    df = dfs[ch].copy()
    df["ym"] = df["date"].dt.to_period("M")
    agg = df.groupby(["ym", "campaign_type"])[["spend", "revenue"]].sum().reset_index()
    agg = agg[(agg["spend"] > 0) & (agg["revenue"] > 0)]

    types = agg["campaign_type"].unique()
    cmap = plt.get_cmap("tab10")
    type_color = {t: cmap(i % 10) for i, t in enumerate(types)}

    for t, grp in agg.groupby("campaign_type"):
        ax.scatter(np.log1p(grp["spend"]), np.log1p(grp["revenue"]),
                   label=t, alpha=0.6, s=25, color=type_color[t])
        # simple OLS fit
        if len(grp) > 3:
            x = np.log1p(grp["spend"].values)
            y = np.log1p(grp["revenue"].values)
            m, b = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(xs, m * xs + b, color=type_color[t], lw=1, alpha=0.5)

    ax.set_xlabel("log1p(Spend)", fontsize=9)
    ax.set_ylabel("log1p(Revenue)", fontsize=9)
    ax.set_title(ch.upper(), fontsize=11)
    ax.legend(fontsize=6, loc="upper left")

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "08_spend_revenue_scatter.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# 10. ROAS distributions (log scale) per channel + campaign type
# ===========================================================================
print("[10] ROAS distributions …")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("ROAS Distributions — Channel level (top) & Campaign-type level (bottom)", fontsize=12)

# Top row: channel-level ROAS (daily)
for ax, ch in zip(axes[0], CHANNELS):
    df = dfs[ch].copy()
    daily = df.groupby("date")[["spend", "revenue"]].sum()
    daily = daily[(daily["spend"] > 5) & (daily["revenue"] > 0)]
    roas  = daily["revenue"] / daily["spend"]
    log_r = np.log(roas[roas > 0])
    ax.hist(log_r, bins=40, color=PALETTE[ch], alpha=0.8, edgecolor="white")
    ax.axvline(np.log(roas.median()), color="black", lw=1.5, linestyle="--", label=f"Median {roas.median():.2f}x")
    ax.set_xlabel("log(ROAS)", fontsize=9)
    ax.set_ylabel("Days", fontsize=9)
    ax.set_title(f"{ch.upper()} — channel daily ROAS", fontsize=10)
    ax.legend(fontsize=8)

# Bottom row: campaign-type-level monthly ROAS
for ax, ch in zip(axes[1], CHANNELS):
    df = dfs[ch].copy()
    df["ym"] = df["date"].dt.to_period("M")
    ct = df.groupby(["ym", "campaign_type"])[["spend", "revenue"]].sum().reset_index()
    ct = ct[(ct["spend"] > 5)]
    ct["roas"] = ct["revenue"] / ct["spend"].replace(0, np.nan)
    ct = ct.dropna(subset=["roas"])
    ct = ct[ct["roas"] > 0]

    types = ct["campaign_type"].unique()
    cmap  = plt.get_cmap("tab10")
    for i, t in enumerate(types):
        sub = ct[ct["campaign_type"] == t]["roas"]
        ax.hist(np.log(sub), bins=20, alpha=0.5, label=t, color=cmap(i % 10), edgecolor="white")
    ax.set_xlabel("log(ROAS)", fontsize=9)
    ax.set_ylabel("Months", fontsize=9)
    ax.set_title(f"{ch.upper()} — campaign-type ROAS", fontsize=10)
    ax.legend(fontsize=6, loc="upper right")

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "09_roas_distributions.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# 11. Intermittency classification — ADI & CV² (Syntetos-Boylan quadrant)
# ===========================================================================
print("[11] ADI-CV² intermittency quadrant …")

def classify_series(rev_series: pd.Series) -> dict:
    demands = rev_series[rev_series > 0]
    if len(demands) < 3:
        return {"ADI": np.nan, "CV2": np.nan, "class": "obsolete"}
    intervals = []
    last = None
    for i, v in enumerate(rev_series):
        if v > 0:
            if last is not None:
                intervals.append(i - last)
            last = i
    adi  = np.mean(intervals) if intervals else 1.0
    cv2  = (demands.std() / demands.mean()) ** 2 if demands.mean() > 0 else 0
    if adi <= 1.32 and cv2 <= 0.49:
        klass = "Smooth"
    elif adi <= 1.32 and cv2 > 0.49:
        klass = "Erratic"
    elif adi > 1.32 and cv2 <= 0.49:
        klass = "Intermittent"
    else:
        klass = "Lumpy"
    return {"ADI": adi, "CV2": cv2, "class": klass}

rows_adi = []
for ch, df in dfs.items():
    for cid, grp in df.groupby("campaign_id"):
        daily_rev = grp.set_index("date")["revenue"].resample("D").sum().fillna(0)
        info = classify_series(daily_rev)
        info["channel"]       = ch
        info["campaign_id"]   = cid
        info["campaign_name"] = grp["campaign_name"].iloc[0]
        info["campaign_type"] = grp["campaign_type"].iloc[0]
        info["total_rev"]     = grp["revenue"].sum()
        rows_adi.append(info)

adi_df = pd.DataFrame(rows_adi).dropna(subset=["ADI", "CV2"])

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Syntetos-Boylan Quadrant (ADI vs CV²) — Campaign-level", fontsize=13, fontweight="bold")

class_colors = {"Smooth": "#2ca02c", "Erratic": "#ff7f0e", "Intermittent": "#1f77b4", "Lumpy": "#d62728"}
class_markers = {"Smooth": "o", "Erratic": "s", "Intermittent": "^", "Lumpy": "D"}

for ax, ch in zip(axes, CHANNELS):
    sub = adi_df[adi_df["channel"] == ch]
    for klass, grp in sub.groupby("class"):
        ax.scatter(grp["ADI"], grp["CV2"],
                   label=klass, s=np.sqrt(grp["total_rev"].clip(1)) / 20 + 20,
                   alpha=0.7, color=class_colors.get(klass, "gray"),
                   marker=class_markers.get(klass, "o"))
    ax.axvline(1.32, color="gray", linestyle="--", lw=1)
    ax.axhline(0.49, color="gray", linestyle="--", lw=1)
    ax.text(1.35, 0.02, "Intermittent", fontsize=7, color="gray")
    ax.text(0.1,  0.55, "Erratic",      fontsize=7, color="gray")
    ax.text(1.35, 0.55, "Lumpy",        fontsize=7, color="gray")
    ax.text(0.1,  0.02, "Smooth",       fontsize=7, color="gray")
    ax.set_xlabel("ADI (avg inter-demand interval)", fontsize=9)
    ax.set_ylabel("CV²", fontsize=9)
    ax.set_title(ch.upper(), fontsize=11)
    ax.legend(fontsize=8, loc="upper right")

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "10_adi_cv2_quadrant.png"), dpi=150, bbox_inches="tight")
plt.close()

# Print intermittency summary
print("\n  Intermittency summary:")
print(adi_df.groupby(["channel","class"])["campaign_id"].count().to_string())


# ===========================================================================
# 12. Zero-revenue rate + budget utilization per channel
# ===========================================================================
print("[12] Zero-revenue rate & budget utilization …")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Data Characteristics", fontsize=13, fontweight="bold")

# Zero-revenue rates by channel + type
ax = axes[0]
zero_rates = []
for ch, df in dfs.items():
    for ct, grp in df.groupby("campaign_type"):
        z = (grp["revenue"] == 0).mean() * 100
        zero_rates.append({"channel": ch, "campaign_type": ct, "zero_pct": z})
zr_df = pd.DataFrame(zero_rates)
zr_pivot = zr_df.pivot_table(index="campaign_type", columns="channel", values="zero_pct", aggfunc="mean")
zr_pivot.plot(kind="barh", ax=ax, color=[PALETTE["google"], PALETTE["meta"], PALETTE["bing"]])
ax.set_xlabel("% rows with zero revenue")
ax.set_title("Zero-Revenue Rate by Campaign Type")
ax.legend(fontsize=8)

# Budget utilization
ax = axes[1]
rows_bu = []
for ch, df in dfs.items():
    has_budget = df[df["budget"].notna() & (df["budget"] > 0)].copy()
    if len(has_budget) == 0:
        continue
    has_budget["util"] = has_budget["spend"] / has_budget["budget"]
    has_budget["util"] = has_budget["util"].clip(0, 2)
    rows_bu.append({"channel": ch, "values": has_budget["util"].values})

for info in rows_bu:
    ax.hist(info["values"], bins=40, alpha=0.5, label=info["channel"],
            color=PALETTE[info["channel"]])
ax.axvline(1.0, color="black", lw=1, linestyle="--", label="100% util")
ax.set_xlabel("Spend / Budget (capped at 2×)")
ax.set_ylabel("Rows")
ax.set_title("Budget Utilization Distribution")
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "11_zero_revenue_budget_util.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# 13. Revenue concentration — cumulative share by campaign
# ===========================================================================
print("[13] Revenue concentration (Pareto) …")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Revenue Concentration — Cumulative Share by Campaign", fontsize=12)

for ax, ch in zip(axes, CHANNELS):
    df  = dfs[ch]
    rev = df.groupby("campaign_id")["revenue"].sum().sort_values(ascending=False)
    cum = (rev.cumsum() / rev.sum() * 100).values
    pct_campaigns = np.arange(1, len(cum) + 1) / len(cum) * 100
    ax.plot(pct_campaigns, cum, color=PALETTE[ch], lw=2)
    ax.axhline(80, color="gray", lw=1, linestyle="--", label="80%")
    ax.axvline(20, color="gray", lw=1, linestyle="--", label="20%")
    ax.fill_between(pct_campaigns, cum, alpha=0.1, color=PALETTE[ch])
    ax.set_xlabel("% Campaigns (sorted by revenue)")
    ax.set_ylabel("Cumulative Revenue %")
    ax.set_title(ch.upper())
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    # find 80% threshold
    idx_80 = np.searchsorted(cum, 80)
    if idx_80 < len(pct_campaigns):
        ax.annotate(f"{pct_campaigns[idx_80]:.0f}% campaigns\n→ 80% revenue",
                    xy=(pct_campaigns[idx_80], 80), fontsize=8,
                    xytext=(pct_campaigns[idx_80] + 5, 60),
                    arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "12_revenue_concentration.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# 14. Combined channel overview — spend share and revenue share
# ===========================================================================
print("[14] Channel + campaign-type share charts …")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Spend & Revenue Composition", fontsize=13, fontweight="bold")

for col, metric in enumerate(["spend", "revenue"]):
    # Row 0: channel-level pie
    ax = axes[col][0]
    ch_totals = {ch: dfs[ch][metric].sum() for ch in CHANNELS}
    ax.pie(ch_totals.values(), labels=ch_totals.keys(),
           colors=[PALETTE[c] for c in ch_totals],
           autopct="%1.1f%%", startangle=90)
    ax.set_title(f"Channel {metric.capitalize()} Share", fontsize=10)

    # Row 0 col 1: Google type breakdown
    ax = axes[col][1]
    df = dfs["google"]
    ct = df.groupby("campaign_type")[metric].sum().sort_values(ascending=False)
    cmap = plt.get_cmap("tab10")
    ax.pie(ct.values, labels=ct.index, colors=[cmap(i) for i in range(len(ct))],
           autopct="%1.1f%%", startangle=90)
    ax.set_title(f"Google — {metric.capitalize()} by Type", fontsize=10)

    # Row 0 col 2: Meta type breakdown
    ax = axes[col][2]
    df = dfs["meta"]
    ct = df.groupby("campaign_type")[metric].sum().sort_values(ascending=False)
    ax.pie(ct.values, labels=ct.index, colors=[cmap(i) for i in range(len(ct))],
           autopct="%1.1f%%", startangle=90)
    ax.set_title(f"Meta — {metric.capitalize()} by Type", fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "13_composition_charts.png"), dpi=150, bbox_inches="tight")
plt.close()


# ===========================================================================
# 15. Outlier / anomaly scan — residuals > 3σ
# ===========================================================================
print("[15] Outlier scan …")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Revenue Outlier Scan (|z-score| > 3) — Channel Daily Revenue", fontsize=12)

outlier_summary = {}
for ax, ch in zip(axes, CHANNELS):
    daily = dfs[ch].groupby("date")["revenue"].sum().sort_index()
    mu, sigma = daily.mean(), daily.std()
    z = (daily - mu) / sigma
    outliers = z[z.abs() > 3]

    ax.plot(daily.index, daily.values, color=PALETTE[ch], lw=0.8, alpha=0.7, label="Revenue")
    if len(outliers) > 0:
        ax.scatter(outliers.index, daily[outliers.index], color="red", s=40, zorder=5, label=f"Outliers ({len(outliers)})")
    ax.set_title(ch.upper())
    ax.set_ylabel("Revenue (₹)")
    ax.legend(fontsize=8)

    outlier_summary[ch] = {
        "n_outliers": len(outliers),
        "dates": outliers.index.tolist()[:5],
    }

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "14_outlier_scan.png"), dpi=150, bbox_inches="tight")
plt.close()

print("\n  Outlier summary:")
for ch, info in outlier_summary.items():
    print(f"  {ch}: {info['n_outliers']} outliers | first dates: {info['dates'][:3]}")


# ===========================================================================
# Done
# ===========================================================================
print(f"\n✓ EDA complete. {len(os.listdir(PLOT_DIR))} plots saved to {PLOT_DIR}/")

# Print intermittency routing table
print("\n========================================")
print("INTERMITTENCY ROUTING TABLE")
print("========================================")
for ch in CHANNELS:
    sub = adi_df[adi_df["channel"] == ch]
    counts = sub["class"].value_counts()
    total  = len(sub)
    print(f"\n{ch.upper()} ({total} campaigns):")
    for klass, n in counts.items():
        method = {
            "Smooth":       "ETS / LightGBM-quantile",
            "Erratic":      "LightGBM-quantile + Tweedie loss",
            "Intermittent": "SBA / Croston (statsforecast)",
            "Lumpy":        "TSB / ADIDA + Tweedie",
        }.get(klass, "—")
        pct = n / total * 100
        print(f"  {klass:13s}: {n:3d} ({pct:4.1f}%)  → {method}")
