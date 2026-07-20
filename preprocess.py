"""
Preprocessing entry point for the AIgnition 3.0 forecasting pipeline.

Run:
    python preprocess.py

Outputs:
    - Console: per-channel parse summaries, warnings, campaign quality report
    - canonical/{google,meta,bing}_canonical.csv — clean per-channel files
    - canonical/combined_canonical.csv           — all channels unified
"""
from __future__ import annotations

import logging
import os
import sys

import pandas as pd

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-8s %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
OUT_DIR  = os.path.join(BASE_DIR, "data", "canonical")

GOOGLE_CSV = os.path.join(DATA_DIR, "google_ads_campaign_stats.csv")
META_CSV   = os.path.join(DATA_DIR, "meta_ads_campaign_stats.csv")
BING_CSV   = os.path.join(DATA_DIR, "bing_campaign_stats.csv")


def main() -> None:
    from data.preprocessing_pasing_code.loader import DataLoader

    os.makedirs(OUT_DIR, exist_ok=True)

    loader = DataLoader()

    # ------------------------------------------------------------------
    # 1. Parse all three channels
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 1: Loading and parsing all three channel datasets")
    logger.info("=" * 60)

    results = loader.load_all(
        google_path=GOOGLE_CSV,
        meta_path=META_CSV,
        bing_path=BING_CSV,
    )

    # ------------------------------------------------------------------
    # 2. Print summary + all warnings/errors
    # ------------------------------------------------------------------
    loader.print_summary(results)

    # ------------------------------------------------------------------
    # 3. Per-channel campaign quality reports
    # ------------------------------------------------------------------
    logger.info("\nCAMPAIGN QUALITY REPORTS")
    logger.info("=" * 60)
    for platform, result in results.items():
        qr = result.campaign_quality_report
        if qr:
            print(f"\n[{platform.upper()}] {qr.summary()}")
            for issue in qr.issues:
                print(f"  -> [{issue.issue_type}] {issue.details}")

    # ------------------------------------------------------------------
    # 4. Save canonical CSVs
    # ------------------------------------------------------------------
    logger.info("\nSTEP 2: Saving canonical CSVs to %s/", OUT_DIR)
    for platform, result in results.items():
        out_path = os.path.join(OUT_DIR, f"{platform}_canonical.csv")
        result.df.to_csv(out_path, index=False)
        logger.info("  Saved %s  (%d rows)", out_path, len(result.df))

    # ------------------------------------------------------------------
    # 5. Combined canonical DataFrame
    # ------------------------------------------------------------------
    logger.info("\nSTEP 3: Building combined canonical DataFrame")
    combined = loader.combined_df(results)
    combined_path = os.path.join(OUT_DIR, "combined_canonical.csv")
    combined.to_csv(combined_path, index=False)
    logger.info("  Saved %s  (%d rows)", combined_path, len(combined))

    # ------------------------------------------------------------------
    # 6. Quick stats
    # ------------------------------------------------------------------
    logger.info("\nQUICK STATS (combined dataset)")
    logger.info("=" * 60)
    _print_quick_stats(combined)


def _print_quick_stats(df: pd.DataFrame) -> None:
    print(f"\nTotal rows     : {len(df):,}")
    print(f"Date range     : {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"Channels       : {sorted(df['channel'].unique().tolist())}")
    print(f"\nTotal spend    : {df['spend'].fillna(0).sum():>12,.2f}")
    print(f"Total revenue  : {df['revenue'].fillna(0).sum():>12,.2f}")
    total_spend  = df["spend"].fillna(0).sum()
    total_rev    = df["revenue"].fillna(0).sum()
    blended_roas = total_rev / total_spend if total_spend else float("nan")
    print(f"Blended ROAS   : {blended_roas:>12.2f}x")

    print("\nChannel breakdown:")
    ch = (
        df.groupby("channel")
        .agg(spend=("spend", "sum"), revenue=("revenue", "sum"), rows=("date", "count"))
        .assign(roas=lambda x: x["revenue"] / x["spend"].replace(0, float("nan")))
    )
    print(ch.to_string())

    print("\nCampaign-type breakdown:")
    ct = (
        df.dropna(subset=["campaign_type"])
        .groupby(["channel", "campaign_type"])
        .agg(spend=("spend", "sum"), revenue=("revenue", "sum"))
        .assign(roas=lambda x: x["revenue"] / x["spend"].replace(0, float("nan")))
    )
    print(ct.to_string())


if __name__ == "__main__":
    main()
