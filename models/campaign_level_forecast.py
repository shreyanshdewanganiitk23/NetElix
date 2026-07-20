"""
Campaign-level forecast via hierarchical top-down disaggregation.

Each campaign's forecast is derived by multiplying the campaign's historical
revenue share (within its campaign type) by the campaign-type-level P10/P50/P90
daily forecast from forecast_lgbm_test.csv.

Run:
    python -m models.campaign_level_forecast
"""

import os
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CANON_DIR = os.path.join(ROOT, "data", "canonical")
OUT_DIR = os.path.join(ROOT, "models", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_END = pd.Timestamp("2026-01-01")
VAL_END = pd.Timestamp("2026-03-07")
MIN_TRAIN_DAYS = 30
HIGH_CV_THR = 1.5
HIGH_CV_WIDTH_MULT = 1.2

HORIZONS = {30: "30d", 60: "60d", 90: "90d"}

CHANNELS = {
    "google": {
        "canonical": os.path.join(CANON_DIR, "google_canonical.csv"),
        "forecast": os.path.join(ROOT, "models", "google", "outputs", "forecast_lgbm_test.csv"),
    },
    "meta": {
        "canonical": os.path.join(CANON_DIR, "meta_canonical.csv"),
        "forecast": os.path.join(ROOT, "models", "meta", "outputs", "forecast_lgbm_test.csv"),
    },
    "bing": {
        "canonical": os.path.join(CANON_DIR, "bing_canonical.csv"),
        "forecast": os.path.join(ROOT, "models", "bing", "outputs", "forecast_lgbm_test.csv"),
    },
}


# ---------------------------------------------------------------------------
# Step 1: Load canonical data and split train / test
# ---------------------------------------------------------------------------
def load_canonical(channel):
    path = CHANNELS[channel]["canonical"]
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Step 2: Compute per-campaign revenue shares and CV from TRAIN period
# ---------------------------------------------------------------------------
def compute_shares(canon_train):
    """
    For each (channel, campaign_type, campaign_name):
      - active days = rows where spend > 0
      - mean daily revenue over active days
      - CV = std / mean of daily revenue (on active days; 0 if mean == 0)
    Returns a DataFrame with columns:
      channel, campaign_type, campaign_name,
      active_days, mean_rev, cv, share, new_campaign
    """
    records = []
    for channel, group in canon_train.groupby("channel"):
        for ctype, tgroup in group.groupby("campaign_type"):
            # Active rows per campaign
            active = tgroup[tgroup["spend"] > 0]
            camp_stats = (
                active.groupby("campaign_name")["revenue"]
                .agg(["count", "mean", "std"])
                .reset_index()
            )
            camp_stats.columns = ["campaign_name", "active_days", "mean_rev", "std_rev"]
            # std is NaN when only 1 observation; treat as 0
            camp_stats["std_rev"] = camp_stats["std_rev"].fillna(0.0)

            # Filter to campaigns with enough training days
            eligible = camp_stats[camp_stats["active_days"] >= MIN_TRAIN_DAYS].copy()

            if eligible.empty:
                # No eligible campaigns — all will be treated as new
                type_total = 0.0
            else:
                type_total = eligible["mean_rev"].sum()

            for _, row in eligible.iterrows():
                share = row["mean_rev"] / type_total if type_total > 0 else 0.0
                cv = row["std_rev"] / row["mean_rev"] if row["mean_rev"] > 0 else 0.0
                records.append(
                    {
                        "channel": channel,
                        "campaign_type": ctype,
                        "campaign_name": row["campaign_name"],
                        "active_days": int(row["active_days"]),
                        "mean_rev": row["mean_rev"],
                        "cv": cv,
                        "share": share,
                        "new_campaign": False,
                    }
                )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Step 3: Load type-level daily forecasts (P10/P50/P90) for test period
# ---------------------------------------------------------------------------
def load_type_forecasts():
    frames = []
    for channel, paths in CHANNELS.items():
        df = pd.read_csv(paths["forecast"], parse_dates=["date"])
        df["channel"] = channel
        frames.append(df)
    fc = pd.concat(frames, ignore_index=True)
    fc = fc.sort_values(["channel", "campaign_type", "date"]).reset_index(drop=True)
    return fc


# ---------------------------------------------------------------------------
# Step 4: Identify active test campaigns per channel and map to type forecast
# ---------------------------------------------------------------------------
def get_test_campaigns(canon_test):
    """
    Returns a DataFrame of (channel, campaign_name, campaign_type) for all
    campaigns that are active (spend > 0) in the test period.
    """
    active = canon_test[canon_test["spend"] > 0][
        ["channel", "campaign_name", "campaign_type"]
    ].drop_duplicates()
    return active.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 5: Merge share info onto test campaigns; handle new campaigns
# ---------------------------------------------------------------------------
def assign_shares(test_campaigns, shares_df):
    """
    Join shares onto test_campaigns. Campaigns not found in shares_df are
    flagged as new and get equal share among all campaigns of that type
    that are in the test set.
    """
    merged = test_campaigns.merge(
        shares_df[["channel", "campaign_type", "campaign_name", "share", "cv", "new_campaign", "active_days"]],
        on=["channel", "campaign_type", "campaign_name"],
        how="left",
    )
    merged["new_campaign"] = merged["new_campaign"].fillna(True)

    # For each (channel, campaign_type) group, count how many test campaigns
    # exist — used to allocate equal share for new campaigns
    type_counts = (
        test_campaigns.groupby(["channel", "campaign_type"])["campaign_name"]
        .nunique()
        .reset_index()
        .rename(columns={"campaign_name": "n_test_camps"})
    )
    merged = merged.merge(type_counts, on=["channel", "campaign_type"], how="left")

    # For new campaigns, assign equal share = 1 / n_test_camps in that type
    # (this is the fallback as described in the spec)
    is_new = merged["new_campaign"] == True
    merged.loc[is_new, "share"] = 1.0 / merged.loc[is_new, "n_test_camps"]
    merged.loc[is_new, "cv"] = merged.loc[is_new, "cv"].fillna(0.0)
    merged.loc[is_new, "active_days"] = merged.loc[is_new, "active_days"].fillna(0).astype(int)

    # Renormalise shares within each (channel, campaign_type) group so they
    # sum to 1.0 (they may not if some training campaigns are absent from test)
    def renorm(grp):
        total = grp["share"].sum()
        if total > 0:
            grp = grp.copy()
            grp["share"] = grp["share"] / total
        return grp

    merged = merged.groupby(["channel", "campaign_type"], group_keys=False).apply(renorm)
    merged = merged.reset_index(drop=True)
    return merged


# ---------------------------------------------------------------------------
# Step 6: Produce daily campaign-level P10/P50/P90 forecasts
# ---------------------------------------------------------------------------
def build_daily_campaign_forecast(campaign_shares, type_fc):
    """
    For each campaign, scale the type-level daily P10/P50/P90 by the campaign's
    share. High-CV campaigns get their interval widened.
    """
    # Build the base join key
    daily_rows = []

    for _, camp_row in campaign_shares.iterrows():
        channel = camp_row["channel"]
        ctype = camp_row["campaign_type"]
        camp_name = camp_row["campaign_name"]
        share = camp_row["share"]
        cv = camp_row["cv"] if not pd.isna(camp_row["cv"]) else 0.0
        high_cv = bool(cv > HIGH_CV_THR)

        # Type-level daily forecast for this (channel, campaign_type)
        type_rows = type_fc[
            (type_fc["channel"] == channel) & (type_fc["campaign_type"] == ctype)
        ].copy()

        if type_rows.empty:
            continue

        for _, fc_row in type_rows.iterrows():
            p50 = fc_row["p50"] * share
            # Centre of band stays at p50; half-width scales with share
            p10_base = fc_row["p10"] * share
            p90_base = fc_row["p90"] * share

            if high_cv:
                # Widen interval symmetrically around p50 by HIGH_CV_WIDTH_MULT
                half_low = (p50 - p10_base) * HIGH_CV_WIDTH_MULT
                half_high = (p90_base - p50) * HIGH_CV_WIDTH_MULT
                p10 = p50 - half_low
                p90 = p50 + half_high
            else:
                p10 = p10_base
                p90 = p90_base

            # Clamp to non-negative
            p10 = max(0.0, p10)
            p50 = max(0.0, p50)
            p90 = max(0.0, p90)

            daily_rows.append(
                {
                    "channel": channel,
                    "campaign_type": ctype,
                    "campaign_name": camp_name,
                    "date": fc_row["date"],
                    "p10": p10,
                    "p50": p50,
                    "p90": p90,
                    "share_pct": round(share * 100, 4),
                    "cv": round(cv, 4),
                    "high_cv": high_cv,
                    "new_campaign": bool(camp_row["new_campaign"]),
                }
            )

    return pd.DataFrame(daily_rows)


# ---------------------------------------------------------------------------
# Step 7: Attach actual test revenue and spend from canonical
# ---------------------------------------------------------------------------
def attach_actuals(daily_fc, canon_test):
    actual = (
        canon_test.groupby(["channel", "campaign_name", "campaign_type", "date"])[
            ["revenue", "spend"]
        ]
        .sum()
        .reset_index()
        .rename(columns={"revenue": "actual_revenue", "spend": "actual_spend"})
    )
    daily_fc = daily_fc.merge(
        actual,
        on=["channel", "campaign_name", "campaign_type", "date"],
        how="left",
    )
    daily_fc["actual_revenue"] = daily_fc["actual_revenue"].fillna(0.0)
    daily_fc["actual_spend"] = daily_fc["actual_spend"].fillna(0.0)
    return daily_fc


# ---------------------------------------------------------------------------
# Step 8: Aggregate daily → horizon-level summaries
# ---------------------------------------------------------------------------
def aggregate_horizons(daily_fc, test_start):
    """
    For each horizon h in HORIZONS, sum over the first h days of the test period.
    Returns a long-format DataFrame.
    """
    horizon_rows = []
    test_dates_sorted = sorted(daily_fc["date"].unique())

    for n_days, label in HORIZONS.items():
        cutoff = test_start + pd.Timedelta(days=n_days - 1)
        window_dates = [d for d in test_dates_sorted if d <= cutoff]
        if not window_dates:
            continue

        window = daily_fc[daily_fc["date"].isin(window_dates)]
        agg = (
            window.groupby(["channel", "campaign_name", "campaign_type", "share_pct", "cv", "high_cv", "new_campaign"])
            .agg(
                p10=("p10", "sum"),
                p50=("p50", "sum"),
                p90=("p90", "sum"),
                actual_revenue=("actual_revenue", "sum"),
                actual_spend=("actual_spend", "sum"),
            )
            .reset_index()
        )
        agg["horizon"] = label

        # ROAS columns (guard against zero spend)
        def safe_roas(rev, spend):
            return np.where(spend > 0, rev / spend, np.nan)

        agg["roas_p10"] = safe_roas(agg["p10"], agg["actual_spend"])
        agg["roas_p50"] = safe_roas(agg["p50"], agg["actual_spend"])
        agg["roas_p90"] = safe_roas(agg["p90"], agg["actual_spend"])
        agg["roas_actual"] = safe_roas(agg["actual_revenue"], agg["actual_spend"])

        horizon_rows.append(agg)

    return pd.concat(horizon_rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Step 9: Print summary table
# ---------------------------------------------------------------------------
def print_summary(horizon_df):
    cols_print = [
        "channel",
        "campaign_name",
        "campaign_type",
        "horizon",
        "actual_revenue",
        "p50",
        "p10",
        "p90",
        "roas_actual",
        "roas_p50",
        "share_pct",
        "new_campaign",
    ]
    df_print = horizon_df[cols_print].sort_values(
        ["channel", "campaign_type", "campaign_name", "horizon"]
    )
    print("\n" + "=" * 120)
    print("CAMPAIGN-LEVEL FORECAST SUMMARY")
    print("=" * 120)
    with pd.option_context(
        "display.max_rows", 500,
        "display.max_columns", 20,
        "display.width", 200,
        "display.float_format", lambda x: f"{x:,.1f}",
    ):
        print(df_print.to_string(index=False))
    print("=" * 120 + "\n")


# ---------------------------------------------------------------------------
# Step 10: Save outputs
# ---------------------------------------------------------------------------
def save_outputs(horizon_df, daily_fc):
    # Long-format CSV
    csv_path = os.path.join(OUT_DIR, "campaign_level_forecast.csv")
    col_order = [
        "channel",
        "campaign_type",
        "campaign_name",
        "horizon",
        "p10",
        "p50",
        "p90",
        "actual_revenue",
        "actual_spend",
        "roas_p10",
        "roas_p50",
        "roas_p90",
        "roas_actual",
        "share_pct",
        "cv",
        "high_cv",
        "new_campaign",
    ]
    horizon_df[col_order].sort_values(
        ["channel", "campaign_type", "campaign_name", "horizon"]
    ).to_csv(csv_path, index=False)
    print(f"Saved CSV -> {csv_path}")

    # Structured JSON
    json_path = os.path.join(OUT_DIR, "campaign_level_forecast.json")
    out = {}
    for channel, ch_grp in horizon_df.groupby("channel"):
        out[channel] = {}
        for camp, camp_grp in ch_grp.groupby("campaign_name"):
            row0 = camp_grp.iloc[0]
            out[channel][camp] = {
                "campaign_type": row0["campaign_type"],
                "share_pct": round(float(row0["share_pct"]), 4),
                "cv": round(float(row0["cv"]), 4),
                "high_cv": bool(row0["high_cv"]),
                "new_campaign": bool(row0["new_campaign"]),
                "horizons": {},
            }
            for _, h_row in camp_grp.iterrows():
                h = h_row["horizon"]
                out[channel][camp]["horizons"][h] = {
                    "p10": round(float(h_row["p10"]), 2),
                    "p50": round(float(h_row["p50"]), 2),
                    "p90": round(float(h_row["p90"]), 2),
                    "actual_revenue": round(float(h_row["actual_revenue"]), 2),
                    "actual_spend": round(float(h_row["actual_spend"]), 2),
                    "roas_p10": None if pd.isna(h_row["roas_p10"]) else round(float(h_row["roas_p10"]), 4),
                    "roas_p50": None if pd.isna(h_row["roas_p50"]) else round(float(h_row["roas_p50"]), 4),
                    "roas_p90": None if pd.isna(h_row["roas_p90"]) else round(float(h_row["roas_p90"]), 4),
                    "roas_actual": None if pd.isna(h_row["roas_actual"]) else round(float(h_row["roas_actual"]), 4),
                }
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved JSON -> {json_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("Loading canonical data ...")
    canon_frames = []
    for channel in CHANNELS:
        df = load_canonical(channel)
        canon_frames.append(df)
    canon_all = pd.concat(canon_frames, ignore_index=True)

    # Split
    canon_train = canon_all[canon_all["date"] <= TRAIN_END].copy()
    canon_test = canon_all[canon_all["date"] > VAL_END].copy()

    print(
        f"  Train period : through {TRAIN_END.date()}  ({len(canon_train):,} rows)"
    )
    print(
        f"  Test  period : {canon_test['date'].min().date()} -> {canon_test['date'].max().date()}  ({len(canon_test):,} rows)"
    )

    # Step 2: Campaign shares from training data
    print("\nComputing campaign revenue shares from training data ...")
    shares_df = compute_shares(canon_train)
    print(f"  Eligible training campaigns (>= {MIN_TRAIN_DAYS} active days): {len(shares_df)}")

    # Step 3: Type-level daily forecasts
    print("\nLoading type-level forecasts ...")
    type_fc = load_type_forecasts()
    print(f"  Loaded {len(type_fc)} rows across channels: {type_fc.groupby('channel').size().to_dict()}")

    # Step 4: Active test campaigns
    print("\nIdentifying active test campaigns ...")
    test_campaigns = get_test_campaigns(canon_test)
    print(f"  Active test campaigns: {len(test_campaigns)}")
    for ch, grp in test_campaigns.groupby("channel"):
        print(f"    {ch}: {len(grp)} campaigns")

    # Step 5: Assign shares (handle new campaigns)
    print("\nAssigning revenue shares to test campaigns ...")
    campaign_shares = assign_shares(test_campaigns, shares_df)
    n_new = campaign_shares["new_campaign"].sum()
    n_high_cv = (campaign_shares["cv"] > HIGH_CV_THR).sum()
    print(f"  New campaigns (no training history): {n_new}")
    print(f"  High-CV campaigns (CV > {HIGH_CV_THR}): {n_high_cv}")

    # Step 6: Daily campaign-level P10/P50/P90
    print("\nBuilding daily campaign-level forecasts ...")
    daily_fc = build_daily_campaign_forecast(campaign_shares, type_fc)
    print(f"  Daily forecast rows: {len(daily_fc)}")

    # Step 7: Attach actuals
    print("Attaching test actuals ...")
    daily_fc = attach_actuals(daily_fc, canon_test)

    # Step 8: Aggregate to horizons
    print("Aggregating to 30d / 60d / 90d horizons ...")
    test_start = type_fc["date"].min()
    horizon_df = aggregate_horizons(daily_fc, test_start)
    print(f"  Horizon-level rows: {len(horizon_df)}")

    # Step 9: Print summary
    print_summary(horizon_df)

    # Step 10: Save
    save_outputs(horizon_df, daily_fc)

    # Diagnostic: share check
    print("\nShare check (should sum to ~1.0 per channel x campaign_type in test):")
    share_check = (
        campaign_shares.groupby(["channel", "campaign_type"])["share"]
        .sum()
        .reset_index()
        .rename(columns={"share": "sum_share"})
    )
    with pd.option_context("display.float_format", lambda x: f"{x:.4f}"):
        print(share_check.to_string(index=False))

    print("\nDone.")


if __name__ == "__main__":
    main()
