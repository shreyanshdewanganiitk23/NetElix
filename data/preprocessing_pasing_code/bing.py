"""
Bing / Microsoft Ads parser.

Key specifics:
  - PascalCase column names (CampaignId, TimePeriod, CampaignType, etc.)
  - Revenue and Spend are already in currency units — no conversion needed
  - CampaignType is explicit: Search, Shopping, PerformanceMax, Audience
  - 85% of rows have zero revenue (highly intermittent — expected for Bing Search)
  - Bing Search accounts for ~99% of all Bing revenue
"""
from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .base import ParseMessage, ParseResult, Severity
from .config import BING_CONFIG, PlatformConfig
from .validate import CampaignConsistencyChecker, ValidationLayer

logger = logging.getLogger(__name__)


def _normalize_col(col: str) -> str:
    return re.sub(r"[\s_]+", "", col.lower())


class BingParser:
    """
    Parses Microsoft Bing Ads CSV exports into a canonical DataFrame.

    Handles both PascalCase (standard export) and lowercase/space variants
    via the alias table in BING_CONFIG.
    """

    def __init__(self, config: PlatformConfig = BING_CONFIG):
        self.config = config
        self._validator = ValidationLayer()
        self._consistency = CampaignConsistencyChecker()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, df: pd.DataFrame) -> ParseResult:
        df = df.copy()
        msgs: List[ParseMessage] = []

        msgs.append(ParseMessage(Severity.INFO, "PLATFORM_DETECTED",
                                 "Microsoft Bing Ads dataset detected."))

        df, col_map, norm_msgs = self._normalise_columns(df)
        msgs.extend(norm_msgs)

        canonical, extract_msgs = self._extract_canonical(df)
        msgs.extend(extract_msgs)

        msgs.extend(self._validator.validate(canonical, "bing"))

        qr = self._consistency.check(canonical)
        if qr.campaigns_with_issues:
            msgs.append(ParseMessage(
                Severity.WARNING, "CAMPAIGN_CONSISTENCY_ISSUES",
                f"{qr.campaigns_with_issues}/{qr.total_campaigns} campaigns "
                f"have consistency issues.",
            ))

        self._log_messages(msgs, "Bing")

        return ParseResult(
            platform="bing",
            df=canonical,
            messages=msgs,
            campaign_quality_report=qr,
            schema_mapping=col_map,
            ambiguous_columns=[],
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _normalise_columns(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, Dict[str, str], List[ParseMessage]]:
        msgs: List[ParseMessage] = []
        aliases = self.config.column_aliases
        rename: Dict[str, str] = {}

        for col in df.columns:
            key = _normalize_col(col)
            if key in aliases and aliases[key] != col:
                rename[col] = aliases[key]

        if rename:
            for orig, new in rename.items():
                msgs.append(ParseMessage(Severity.INFO, "COLUMN_RENAMED",
                                         f"Column '{orig}' → '{new}'."))
            df = df.rename(columns=rename)

        col_map = {c: c for c in df.columns}
        return df, col_map, msgs

    def _extract_canonical(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, List[ParseMessage]]:
        msgs: List[ParseMessage] = []
        cfg = self.config
        n = len(df)

        # Date
        date_col = self._find(df, cfg.date_col)
        if date_col is None:
            msgs.append(ParseMessage(Severity.ERROR, "MISSING_DATE_COL",
                                     f"Expected date column '{cfg.date_col}' not found."))
            date_s = pd.Series([pd.NaT] * n)
        else:
            date_s = pd.to_datetime(df[date_col], errors="coerce")
            bad = int(date_s.isna().sum())
            if bad:
                msgs.append(ParseMessage(Severity.ERROR, "UNPARSABLE_DATES",
                                         f"{bad:,} dates could not be parsed.",
                                         column=date_col, row_count=bad))

        # Spend
        spend_col = self._find(df, cfg.spend_col)
        if spend_col is None:
            msgs.append(ParseMessage(Severity.ERROR, "MISSING_SPEND_COL",
                                     f"Expected '{cfg.spend_col}'."))
            spend_s = pd.Series([np.nan] * n)
        else:
            spend_s = pd.to_numeric(df[spend_col], errors="coerce")

        # Revenue
        rev_col = self._find(df, cfg.revenue_col)
        if rev_col is None:
            msgs.append(ParseMessage(Severity.ERROR, "MISSING_REVENUE_COL",
                                     f"Expected '{cfg.revenue_col}'."))
            rev_s = pd.Series([np.nan] * n)
        else:
            rev_s = pd.to_numeric(df[rev_col], errors="coerce")

        # Conversions
        conv_col = self._find(df, cfg.conversions_col) if cfg.conversions_col else None
        conv_s = (
            pd.to_numeric(df[conv_col], errors="coerce")
            if conv_col else pd.Series([np.nan] * n)
        )

        # Clicks & impressions
        clicks_col = self._find(df, cfg.clicks_col)
        clicks_s = (
            pd.to_numeric(df[clicks_col], errors="coerce").fillna(0).astype(int)
            if clicks_col else pd.Series([0] * n, dtype=int)
        )

        impr_col = self._find(df, cfg.impressions_col)
        impr_s = (
            pd.to_numeric(df[impr_col], errors="coerce").fillna(0).astype(int)
            if impr_col else pd.Series([0] * n, dtype=int)
        )

        # Campaign metadata
        cid_col = self._find(df, cfg.campaign_id_col)
        cname_col = self._find(df, cfg.campaign_name_col)
        ctype_col = self._find(df, cfg.campaign_type_col) if cfg.campaign_type_col else None

        if cid_col is None:
            msgs.append(ParseMessage(Severity.ERROR, "MISSING_CAMPAIGN_ID",
                                     "Campaign ID column not found."))
        if cname_col is None:
            msgs.append(ParseMessage(Severity.WARNING, "MISSING_CAMPAIGN_NAME",
                                     "Campaign name column not found."))
        if ctype_col is None:
            msgs.append(ParseMessage(Severity.WARNING, "MISSING_CAMPAIGN_TYPE",
                                     "Campaign type column not found."))

        # Budget
        budget_col = self._find(df, cfg.budget_col) if cfg.budget_col else None
        budget_s = (
            pd.to_numeric(df[budget_col], errors="coerce")
            if budget_col else pd.Series([np.nan] * n)
        )

        # Validate campaign types are known values
        if ctype_col:
            known_types = {"Search", "Shopping", "PerformanceMax", "Audience"}
            actual_types = set(df[ctype_col].dropna().unique())
            unexpected = actual_types - known_types
            if unexpected:
                msgs.append(ParseMessage(
                    Severity.WARNING, "UNEXPECTED_CAMPAIGN_TYPES",
                    f"Unexpected Bing campaign types found: {unexpected}. "
                    f"Known types: {known_types}.",
                    column=ctype_col,
                ))

        canonical = pd.DataFrame({
            "date":          date_s.values,
            "channel":       cfg.channel,
            "campaign_id":   df[cid_col].astype(str).values if cid_col else [None] * n,
            "campaign_name": df[cname_col].values if cname_col else [None] * n,
            "campaign_type": df[ctype_col].values if ctype_col else [None] * n,
            "spend":         spend_s.values,
            "revenue":       rev_s.values,
            "conversions":   conv_s.values,
            "clicks":        clicks_s.values,
            "impressions":   impr_s.values,
            "budget":        budget_s.values,
        })

        total_spend = float(spend_s.fillna(0).sum())
        total_rev = float(rev_s.fillna(0).sum())
        roas = total_rev / total_spend if total_spend else float("nan")
        msgs.append(ParseMessage(
            Severity.INFO, "DATASET_SUMMARY",
            f"Bing totals — spend: {total_spend:,.2f}, revenue: {total_rev:,.2f}, "
            f"blended ROAS: {roas:.2f}x",
        ))

        return canonical, msgs

    def _find(self, df: pd.DataFrame, target: Optional[str]) -> Optional[str]:
        if target is None:
            return None
        norm = _normalize_col(target)
        for col in df.columns:
            if _normalize_col(col) == norm:
                return col
        return None

    @staticmethod
    def _log_messages(msgs: List[ParseMessage], tag: str) -> None:
        fn_map = {
            Severity.INFO:    logger.info,
            Severity.WARNING: logger.warning,
            Severity.ERROR:   logger.error,
        }
        for m in msgs:
            fn_map[m.severity]("[%s] %s: %s", tag, m.code, m.message)
