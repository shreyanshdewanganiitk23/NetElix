"""
Campaign-type daily P10/P50/P90 forecasts aggregated to 30d/60d/90d horizons.

Loads per-channel forecast_lgbm_test.csv files (google, meta, bing),
joins with canonical spend data, computes horizon-level revenue sums,
ROAS ranges, and WAPE, then prints summary tables and saves CSV/JSON outputs.

Run:
    python -m models.campaign_type_forecast
"""

import json
import os

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "models", "outputs")
CANON_DIR = os.path.join(ROOT, "data", "canonical")

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VAL_END = pd.Timestamp("2026-03-07")
HORIZONS = {"30d": 30, "60d": 60, "90d": 90}

CHANNELS = ["google", "meta", "bing"]

FORECAST_PATH = {
    ch: os.path.join(ROOT, "models", ch, "outputs", "forecast_lgbm_test.csv")
    for ch in CHANNELS
}

CANON_PATH = {
    ch: os.path.join(CANON_DIR, f"{ch}_canonical.csv")
    for ch in CHANNELS
}


# ---------------------------------------------------------------------------
# Load forecast CSVs
# ---------------------------------------------------------------------------
def load_forecasts():
    frames = []
    for ch in CHANNELS:
        df = pd.read_csv(FORECAST_PATH[ch], parse_dates=["date"])
        df["channel"] = ch
        frames.append(df)
    fc = pd.concat(frames, ignore_index=True)
    # keep only test period
    fc = fc[fc["date"] > VAL_END].copy()
    fc = fc.sort_values(["channel", "campaign_type", "date"]).reset_index(drop=True)
    return fc


# ---------------------------------------------------------------------------
# Load canonical spend CSVs
# ---------------------------------------------------------------------------
def load_canonical_spend():
    frames = []
    for ch in CHANNELS:
        df = pd.read_csv(CANON_PATH[ch], parse_dates=["date"])
        df["channel"] = ch
        frames.append(df[["date", "channel", "campaign_type", "spend"]])
    canon = pd.concat(frames, ignore_index=True)
    # keep only test period
    canon = canon[canon["date"] > VAL_END].copy()
    # aggregate to (date, channel, campaign_type) — summing over campaigns
    spend = (
        canon.groupby(["date", "channel", "campaign_type"], as_index=False)["spend"]
        .sum()
    )
    return spend


# ---------------------------------------------------------------------------
# Build horizon-level aggregate rows
# ---------------------------------------------------------------------------
def build_horizon_rows(fc, spend):
    # determine test dates per channel (sorted ascending)
    rows = []

    for ch in CHANNELS:
        fc_ch = fc[fc["channel"] == ch].copy()
        test_dates = sorted(fc_ch["date"].unique())

        for hz_name, hz_days in HORIZONS.items():
            horizon_dates = test_dates[:hz_days]
            if not horizon_dates:
                continue

            fc_hz = fc_ch[fc_ch["date"].isin(horizon_dates)]
            spend_ch = spend[spend["channel"] == ch]
            spend_hz = spend_ch[spend_ch["date"].isin(horizon_dates)]

            # all campaign types present in either source
            ctypes = sorted(
                set(fc_hz["campaign_type"].unique()) |
                set(spend_hz["campaign_type"].unique())
            )

            for ct in ctypes:
                fc_ct = fc_hz[fc_hz["campaign_type"] == ct]
                sp_ct = spend_hz[spend_hz["campaign_type"] == ct]

                actual_rev = fc_ct["actual"].sum()
                p10_rev = fc_ct["p10"].sum()
                p50_rev = fc_ct["p50"].sum()
                p90_rev = fc_ct["p90"].sum()
                actual_spend = sp_ct["spend"].sum()

                roas_actual = actual_rev / actual_spend if actual_spend != 0 else None
                roas_p10 = p10_rev / actual_spend if actual_spend != 0 else None
                roas_p50 = p50_rev / actual_spend if actual_spend != 0 else None
                roas_p90 = p90_rev / actual_spend if actual_spend != 0 else None

                wape_pct = (
                    100.0 * abs(actual_rev - p50_rev) / actual_rev
                    if actual_rev != 0
                    else None
                )

                rows.append(
                    {
                        "channel": ch,
                        "campaign_type": ct,
                        "horizon": hz_name,
                        "actual_revenue": round(actual_rev, 2),
                        "p10_revenue": round(p10_rev, 2),
                        "p50_revenue": round(p50_rev, 2),
                        "p90_revenue": round(p90_rev, 2),
                        "actual_spend": round(actual_spend, 2),
                        "roas_actual": round(roas_actual, 4) if roas_actual is not None else None,
                        "roas_p10": round(roas_p10, 4) if roas_p10 is not None else None,
                        "roas_p50": round(roas_p50, 4) if roas_p50 is not None else None,
                        "roas_p90": round(roas_p90, 4) if roas_p90 is not None else None,
                        "wape_pct": round(wape_pct, 2) if wape_pct is not None else None,
                    }
                )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Build channel-level totals (sum across campaign types)
# ---------------------------------------------------------------------------
def build_channel_totals(detail_df):
    rows = []
    for (ch, hz), grp in detail_df.groupby(["channel", "horizon"]):
        actual_rev = grp["actual_revenue"].sum()
        p10_rev = grp["p10_revenue"].sum()
        p50_rev = grp["p50_revenue"].sum()
        p90_rev = grp["p90_revenue"].sum()
        actual_spend = grp["actual_spend"].sum()

        roas_actual = actual_rev / actual_spend if actual_spend != 0 else None
        roas_p10 = p10_rev / actual_spend if actual_spend != 0 else None
        roas_p50 = p50_rev / actual_spend if actual_spend != 0 else None
        roas_p90 = p90_rev / actual_spend if actual_spend != 0 else None

        wape_pct = (
            100.0 * abs(actual_rev - p50_rev) / actual_rev
            if actual_rev != 0
            else None
        )

        rows.append(
            {
                "channel": ch,
                "campaign_type": "TOTAL",
                "horizon": hz,
                "actual_revenue": round(actual_rev, 2),
                "p10_revenue": round(p10_rev, 2),
                "p50_revenue": round(p50_rev, 2),
                "p90_revenue": round(p90_rev, 2),
                "actual_spend": round(actual_spend, 2),
                "roas_actual": round(roas_actual, 4) if roas_actual is not None else None,
                "roas_p10": round(roas_p10, 4) if roas_p10 is not None else None,
                "roas_p50": round(roas_p50, 4) if roas_p50 is not None else None,
                "roas_p90": round(roas_p90, 4) if roas_p90 is not None else None,
                "wape_pct": round(wape_pct, 2) if wape_pct is not None else None,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Print summary tables
# ---------------------------------------------------------------------------
def print_tables(detail_df, totals_df):
    display_cols = [
        "channel",
        "campaign_type",
        "actual_revenue",
        "p10_revenue",
        "p50_revenue",
        "p90_revenue",
        "actual_spend",
        "roas_p10",
        "roas_p50",
        "roas_p90",
        "wape_pct",
    ]

    for hz in ["30d", "60d", "90d"]:
        print(f"\n{'='*100}")
        print(f"  Horizon: {hz}")
        print(f"{'='*100}")

        detail_hz = detail_df[detail_df["horizon"] == hz][display_cols].copy()
        totals_hz = totals_df[totals_df["horizon"] == hz][display_cols].copy()

        combined = pd.concat([detail_hz, totals_hz], ignore_index=True)
        combined = combined.sort_values(["channel", "campaign_type"]).reset_index(drop=True)

        # format numeric columns for readability
        for col in ["actual_revenue", "p10_revenue", "p50_revenue", "p90_revenue", "actual_spend"]:
            combined[col] = combined[col].apply(
                lambda x: f"{x:,.0f}" if pd.notna(x) else "N/A"
            )
        for col in ["roas_p10", "roas_p50", "roas_p90"]:
            combined[col] = combined[col].apply(
                lambda x: f"{x:.2f}" if pd.notna(x) else "N/A"
            )
        combined["wape_pct"] = combined["wape_pct"].apply(
            lambda x: f"{x:.1f}%" if pd.notna(x) else "N/A"
        )

        # rename for display
        combined = combined.rename(
            columns={
                "actual_revenue": "actual_rev",
                "p10_revenue": "p10_rev",
                "p50_revenue": "p50_rev",
                "p90_revenue": "p90_rev",
            }
        )

        print(combined.to_string(index=False))


# ---------------------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------------------
def save_outputs(detail_df, totals_df):
    # CSV: detail rows only (campaign-type granularity)
    csv_path = os.path.join(OUT_DIR, "campaign_type_forecast.csv")
    detail_df.to_csv(csv_path, index=False)
    print(f"\nSaved CSV: {csv_path}")

    # JSON: structured dict  {channel: {horizon: {campaign_type: {...}}}}
    result = {}
    for _, row in detail_df.iterrows():
        ch = row["channel"]
        hz = row["horizon"]
        ct = row["campaign_type"]
        result.setdefault(ch, {}).setdefault(hz, {})[ct] = {
            "actual_revenue": row["actual_revenue"],
            "p10_revenue": row["p10_revenue"],
            "p50_revenue": row["p50_revenue"],
            "p90_revenue": row["p90_revenue"],
            "actual_spend": row["actual_spend"],
            "roas_actual": row["roas_actual"],
            "roas_p10": row["roas_p10"],
            "roas_p50": row["roas_p50"],
            "roas_p90": row["roas_p90"],
            "wape_pct": row["wape_pct"],
        }

    # also attach channel totals under special key "_total"
    for _, row in totals_df.iterrows():
        ch = row["channel"]
        hz = row["horizon"]
        result.setdefault(ch, {}).setdefault(hz, {})["_total"] = {
            "actual_revenue": row["actual_revenue"],
            "p10_revenue": row["p10_revenue"],
            "p50_revenue": row["p50_revenue"],
            "p90_revenue": row["p90_revenue"],
            "actual_spend": row["actual_spend"],
            "roas_actual": row["roas_actual"],
            "roas_p10": row["roas_p10"],
            "roas_p50": row["roas_p50"],
            "roas_p90": row["roas_p90"],
            "wape_pct": row["wape_pct"],
        }

    json_path = os.path.join(OUT_DIR, "campaign_type_forecast.json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2, default=lambda x: None if pd.isna(x) else x)
    print(f"Saved JSON: {json_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("Loading forecast files...")
    fc = load_forecasts()
    print(f"  Forecast rows (test period): {len(fc)}")

    print("Loading canonical spend files...")
    spend = load_canonical_spend()
    print(f"  Spend rows (test period):    {len(spend)}")

    print("Building horizon aggregates...")
    detail_df = build_horizon_rows(fc, spend)

    print("Building channel totals...")
    totals_df = build_channel_totals(detail_df)

    print_tables(detail_df, totals_df)
    save_outputs(detail_df, totals_df)


if __name__ == "__main__":
    main()
