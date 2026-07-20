"""
Validation and consistency-checking layer.

Three independent classes:
  ValidationLayer          — per-column checks (dates, spend, revenue, campaigns)
  CampaignConsistencyChecker — cross-row ID/name/type coherence
  AmbiguousColumnDetector  — heuristics for semantically ambiguous columns
"""
from __future__ import annotations

import logging
import re
from typing import List, Optional

import numpy as np
import pandas as pd

from .base import (
    AmbiguousColumnReport,
    CampaignConsistencyIssue,
    CampaignQualityReport,
    ParseMessage,
    Severity,
)

logger = logging.getLogger(__name__)


class ValidationLayer:
    """
    Validates a canonical DataFrame after column extraction.
    Returns a flat list of ParseMessages — no mutations.
    """

    def validate(self, df: pd.DataFrame, platform: str) -> List[ParseMessage]:
        msgs: List[ParseMessage] = []
        msgs.extend(self._check_dates(df))
        msgs.extend(self._check_spend(df))
        msgs.extend(self._check_revenue(df))
        msgs.extend(self._check_campaign_ids(df))
        msgs.extend(self._check_campaign_types(df))
        return msgs

    # ------------------------------------------------------------------
    # Individual checkers
    # ------------------------------------------------------------------

    def _check_dates(self, df: pd.DataFrame) -> List[ParseMessage]:
        msgs: List[ParseMessage] = []
        if "date" not in df.columns:
            msgs.append(ParseMessage(Severity.ERROR, "MISSING_DATE_COLUMN",
                                     "Canonical column 'date' is absent."))
            return msgs

        null_n = int(df["date"].isna().sum())
        if null_n:
            msgs.append(ParseMessage(
                Severity.ERROR, "NULL_DATES",
                f"{null_n:,} rows have null or unparsable dates.",
                column="date", row_count=null_n,
            ))

        valid = df["date"].dropna()
        if len(valid):
            msgs.append(ParseMessage(
                Severity.INFO, "DATE_RANGE",
                f"Date range: {valid.min().date()} → {valid.max().date()} "
                f"({(valid.max() - valid.min()).days + 1} calendar days).",
            ))

        return msgs

    def _check_spend(self, df: pd.DataFrame) -> List[ParseMessage]:
        msgs: List[ParseMessage] = []
        if "spend" not in df.columns:
            msgs.append(ParseMessage(Severity.ERROR, "MISSING_SPEND_COLUMN",
                                     "Canonical column 'spend' is absent."))
            return msgs

        s = df["spend"]
        null_n = int(s.isna().sum())
        if null_n:
            msgs.append(ParseMessage(
                Severity.WARNING, "NULL_SPEND",
                f"{null_n:,} rows have null spend — treated as 0 downstream.",
                column="spend", row_count=null_n,
            ))

        neg_n = int((s.fillna(0) < 0).sum())
        if neg_n:
            msgs.append(ParseMessage(
                Severity.ERROR, "NEGATIVE_SPEND",
                f"{neg_n:,} rows have negative spend. Likely a data-quality issue.",
                column="spend", row_count=neg_n,
                sample_values=s[s < 0].head(5).tolist(),
            ))

        zero_n = int((s.fillna(0) == 0).sum())
        if zero_n:
            pct = zero_n / len(df) * 100
            msgs.append(ParseMessage(
                Severity.INFO, "ZERO_SPEND_ROWS",
                f"{zero_n:,} rows ({pct:.1f}%) have zero spend.",
                column="spend", row_count=zero_n,
            ))

        return msgs

    def _check_revenue(self, df: pd.DataFrame) -> List[ParseMessage]:
        msgs: List[ParseMessage] = []
        if "revenue" not in df.columns:
            msgs.append(ParseMessage(Severity.ERROR, "MISSING_REVENUE_COLUMN",
                                     "Canonical column 'revenue' is absent."))
            return msgs

        r = df["revenue"]
        null_n = int(r.isna().sum())
        if null_n:
            msgs.append(ParseMessage(
                Severity.WARNING, "NULL_REVENUE",
                f"{null_n:,} rows have null revenue.",
                column="revenue", row_count=null_n,
            ))

        neg_n = int((r.fillna(0) < 0).sum())
        if neg_n:
            msgs.append(ParseMessage(
                Severity.ERROR, "NEGATIVE_REVENUE",
                f"{neg_n:,} rows have negative revenue.",
                column="revenue", row_count=neg_n,
                sample_values=r[r < 0].head(5).tolist(),
            ))

        zero_n = int((r.fillna(0) == 0).sum())
        pct_zero = zero_n / len(df) * 100
        if pct_zero > 50:
            msgs.append(ParseMessage(
                Severity.INFO, "HIGH_ZERO_REVENUE_RATE",
                f"{zero_n:,} rows ({pct_zero:.1f}%) have zero revenue — "
                f"characteristic of intermittent/sparse campaigns.",
                column="revenue", row_count=zero_n,
            ))

        return msgs

    def _check_campaign_ids(self, df: pd.DataFrame) -> List[ParseMessage]:
        msgs: List[ParseMessage] = []
        if "campaign_id" not in df.columns:
            msgs.append(ParseMessage(Severity.ERROR, "MISSING_CAMPAIGN_ID_COLUMN",
                                     "Canonical column 'campaign_id' is absent."))
            return msgs

        null_n = int(df["campaign_id"].isna().sum())
        if null_n:
            msgs.append(ParseMessage(
                Severity.ERROR, "NULL_CAMPAIGN_IDS",
                f"{null_n:,} rows have null campaign_id.",
                column="campaign_id", row_count=null_n,
            ))

        return msgs

    def _check_campaign_types(self, df: pd.DataFrame) -> List[ParseMessage]:
        msgs: List[ParseMessage] = []
        if "campaign_type" not in df.columns:
            msgs.append(ParseMessage(Severity.WARNING, "MISSING_CAMPAIGN_TYPE_COLUMN",
                                     "Canonical column 'campaign_type' is absent."))
            return msgs

        null_n = int(df["campaign_type"].isna().sum())
        if null_n:
            pct = null_n / len(df) * 100
            msgs.append(ParseMessage(
                Severity.WARNING, "NULL_CAMPAIGN_TYPES",
                f"{null_n:,} rows ({pct:.1f}%) have null campaign_type.",
                column="campaign_type", row_count=null_n,
            ))

        return msgs


# ---------------------------------------------------------------------------
# Campaign consistency
# ---------------------------------------------------------------------------

class CampaignConsistencyChecker:
    """
    Checks whether campaign IDs map 1-to-1 to names and types across all rows.
    A single campaign ID should always have the same name and the same type.
    """

    def check(self, df: pd.DataFrame) -> CampaignQualityReport:
        if "campaign_id" not in df.columns:
            return CampaignQualityReport(total_campaigns=0, campaigns_with_issues=0)

        unique_ids = df["campaign_id"].dropna().unique()
        issues: List[CampaignConsistencyIssue] = []
        problematic: set = set()

        # campaign_id → campaign_name
        if "campaign_name" in df.columns:
            grp = df.groupby("campaign_id")["campaign_name"].nunique()
            for cid in grp[grp > 1].index:
                names = sorted(df[df["campaign_id"] == cid]["campaign_name"].dropna().unique().tolist())
                issues.append(CampaignConsistencyIssue(
                    campaign_id=str(cid),
                    issue_type="name_conflict",
                    details=f"ID '{cid}' maps to {len(names)} names: {names}",
                    rows_affected=int((df["campaign_id"] == cid).sum()),
                ))
                problematic.add(cid)

        # campaign_id → campaign_type
        if "campaign_type" in df.columns:
            grp = df.dropna(subset=["campaign_type"]).groupby("campaign_id")["campaign_type"].nunique()
            for cid in grp[grp > 1].index:
                types = sorted(df[df["campaign_id"] == cid]["campaign_type"].dropna().unique().tolist())
                issues.append(CampaignConsistencyIssue(
                    campaign_id=str(cid),
                    issue_type="type_conflict",
                    details=f"ID '{cid}' maps to {len(types)} types: {types}",
                    rows_affected=int((df["campaign_id"] == cid).sum()),
                ))
                problematic.add(cid)

        return CampaignQualityReport(
            total_campaigns=len(unique_ids),
            campaigns_with_issues=len(problematic),
            issues=issues,
        )


# ---------------------------------------------------------------------------
# Ambiguous column detection
# ---------------------------------------------------------------------------

class AmbiguousColumnDetector:
    """
    Detects columns that may be semantically ambiguous.

    Currently checks:
      - A column declared as "conversions" but containing continuous/high-magnitude values
        (suggests it may actually represent revenue/conversion value).
    """

    def detect(
        self,
        df: pd.DataFrame,
        col: str,
        declared_semantic: str,
    ) -> Optional[AmbiguousColumnReport]:
        if col not in df.columns:
            return None

        series = df[col].dropna()
        if series.empty:
            return None

        reasons: List[str] = []

        if declared_semantic == "conversions":
            # Non-integer values are unusual for a pure count metric
            non_integer_pct = float((series % 1 != 0).mean()) * 100
            if non_integer_pct > 5:
                reasons.append(
                    f"{non_integer_pct:.1f}% of values are non-integer "
                    f"(conversion counts are typically whole numbers)"
                )

            # High magnitude
            pos = series[series > 0]
            if len(pos) and pos.mean() > 50:
                reasons.append(
                    f"mean positive value = {pos.mean():.1f} "
                    f"(unusually high for a count metric)"
                )

        if not reasons:
            return None

        return AmbiguousColumnReport(
            column=col,
            reason="; ".join(reasons),
            sample_values=series[series > 0].head(5).round(2).tolist(),
            confidence="medium",
            recommendation=(
                f"Column '{col}' appears to contain continuous monetary values "
                f"and may represent revenue or conversion value rather than "
                f"conversion counts. Review business context before using as "
                f"conversion count. Current mapping: revenue."
            ),
        )
