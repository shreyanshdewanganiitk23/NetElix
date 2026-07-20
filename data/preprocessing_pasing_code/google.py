"""
Google Ads parser.

Key specifics:
  - spend is in micros (divide by 1,000,000)
  - campaign_advertising_channel_type is the explicit campaign type column
  - metrics_conversions can be fractional (split-credit attribution)
  - metrics_conversions_value = attributed revenue (high confidence)
"""
from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .base import ParseMessage, ParseResult, Severity
from .config import GOOGLE_CONFIG, PlatformConfig
from .validate import CampaignConsistencyChecker, ValidationLayer

logger = logging.getLogger(__name__)


def _normalize_col(col: str) -> str:
    return re.sub(r"[\s_]+", "", col.lower())


class GoogleParser:
    """
    Parses Google Ads CSV exports into a canonical DataFrame.

    Flexible: handles column name variations via the alias table in GOOGLE_CONFIG.
    Transparent: every transformation is logged as a ParseMessage.
    """

    CANONICAL_COLS = [
        "date", "channel", "campaign_id", "campaign_name",
        "campaign_type", "spend", "revenue", "conversions",
        "clicks", "impressions", "budget",
    ]

    def __init__(self, config: PlatformConfig = GOOGLE_CONFIG):
        self.config = config
        self._validator = ValidationLayer()
        self._consistency = CampaignConsistencyChecker()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, df: pd.DataFrame) -> ParseResult:
        """Parse a raw Google Ads DataFrame and return a ParseResult."""
        df = df.copy()
        msgs: List[ParseMessage] = []
        msgs.append(ParseMessage(Severity.INFO, "PLATFORM_DETECTED",
                                 "Google Ads dataset detected."))

        df, col_map, norm_msgs = self._normalise_columns(df)
        msgs.extend(norm_msgs)

        canonical, extract_msgs = self._extract_canonical(df)
        msgs.extend(extract_msgs)

        msgs.extend(self._validator.validate(canonical, "google"))

        qr = self._consistency.check(canonical)
        if qr.campaigns_with_issues:
            msgs.append(ParseMessage(
                Severity.WARNING, "CAMPAIGN_CONSISTENCY_ISSUES",
                f"{qr.campaigns_with_issues}/{qr.total_campaigns} campaigns "
                f"have consistency issues.",
            ))

        self._log_messages(msgs, "Google")

        return ParseResult(
            platform="google",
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
        """Rename column variants to the canonical source names expected by config."""
        msgs: List[ParseMessage] = []
        aliases = self.config.column_aliases
        rename: Dict[str, str] = {}

        for col in df.columns:
            key = _normalize_col(col)
            if key in aliases and aliases[key] != col:
                rename[col] = aliases[key]

        if rename:
            for orig, new in rename.items():
                msgs.append(ParseMessage(
                    Severity.INFO, "COLUMN_RENAMED",
                    f"Column '{orig}' → '{new}' (alias normalisation).",
                ))
            df = df.rename(columns=rename)

        unknown = [
            c for c in df.columns
            if _normalize_col(c) not in aliases
            and c not in self.config.optional_cols
        ]
        if unknown:
            msgs.append(ParseMessage(
                Severity.INFO, "UNKNOWN_COLUMNS",
                f"Unrecognised columns (kept as-is, not used downstream): {unknown}",
            ))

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

        # Spend (micros → currency)
        spend_col = self._find(df, cfg.spend_col)
        if spend_col is None:
            msgs.append(ParseMessage(Severity.ERROR, "MISSING_SPEND_COL",
                                     f"Expected spend column '{cfg.spend_col}' not found."))
            spend_s = pd.Series([np.nan] * n)
        else:
            spend_s = pd.to_numeric(df[spend_col], errors="coerce") / cfg.spend_divisor
            msgs.append(ParseMessage(
                Severity.INFO, "SPEND_UNIT_CONVERSION",
                f"'{spend_col}' ÷ {cfg.spend_divisor:,} → spend in currency units "
                f"(Google stores spend in micros).",
            ))

        # Revenue
        rev_col = self._find(df, cfg.revenue_col)
        if rev_col is None:
            msgs.append(ParseMessage(Severity.ERROR, "MISSING_REVENUE_COL",
                                     f"Expected revenue column '{cfg.revenue_col}' not found."))
            rev_s = pd.Series([np.nan] * n)
        else:
            rev_s = pd.to_numeric(df[rev_col], errors="coerce")

        # Conversions (fractional is normal for Google — split attribution)
        conv_col = self._find(df, cfg.conversions_col) if cfg.conversions_col else None
        if conv_col:
            conv_s = pd.to_numeric(df[conv_col], errors="coerce")
            frac_pct = float((conv_s.dropna() % 1 != 0).mean()) * 100
            if frac_pct > 0:
                msgs.append(ParseMessage(
                    Severity.INFO, "FRACTIONAL_CONVERSIONS",
                    f"{frac_pct:.1f}% of conversion values are fractional — "
                    f"expected for Google split-credit attribution.",
                    column=conv_col,
                ))
        else:
            conv_s = pd.Series([np.nan] * n)

        # Clicks & impressions
        clicks_s = self._numeric_int(df, cfg.clicks_col, msgs)
        impr_s = self._numeric_int(df, cfg.impressions_col, msgs)

        # Campaign metadata
        cid_col = self._find(df, cfg.campaign_id_col)
        cname_col = self._find(df, cfg.campaign_name_col)
        ctype_col = self._find(df, cfg.campaign_type_col) if cfg.campaign_type_col else None

        for label, found_col, code in [
            ("campaign_id", cid_col, "MISSING_CAMPAIGN_ID"),
            ("campaign_name", cname_col, "MISSING_CAMPAIGN_NAME"),
            ("campaign_type", ctype_col, "MISSING_CAMPAIGN_TYPE"),
        ]:
            if found_col is None:
                sev = Severity.ERROR if label == "campaign_id" else Severity.WARNING
                msgs.append(ParseMessage(sev, code, f"Column '{label}' not found."))

        # Budget
        budget_col = self._find(df, cfg.budget_col) if cfg.budget_col else None
        budget_s = (
            pd.to_numeric(df[budget_col], errors="coerce")
            if budget_col else pd.Series([np.nan] * n)
        )
        if budget_col:
            null_budget = int(budget_s.isna().sum())
            if null_budget:
                msgs.append(ParseMessage(
                    Severity.INFO, "NULL_BUDGET_VALUES",
                    f"{null_budget:,} rows have null campaign budget — "
                    f"budget column may be partially populated.",
                    column=budget_col, row_count=null_budget,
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
            f"Google totals — spend: {total_spend:,.2f}, revenue: {total_rev:,.2f}, "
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

    def _numeric_int(
        self, df: pd.DataFrame, col_name: Optional[str],
        msgs: List[ParseMessage], n: Optional[int] = None
    ) -> pd.Series:
        if n is None:
            n = len(df)
        col = self._find(df, col_name) if col_name else None
        if col is None:
            return pd.Series([0] * n, dtype=int)
        return pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    @staticmethod
    def _log_messages(msgs: List[ParseMessage], tag: str) -> None:
        fn_map = {
            Severity.INFO:    logger.info,
            Severity.WARNING: logger.warning,
            Severity.ERROR:   logger.error,
        }
        for m in msgs:
            fn_map[m.severity]("[%s] %s: %s", tag, m.code, m.message)
