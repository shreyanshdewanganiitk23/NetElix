"""
Meta Ads parser.

Key specifics:
  - 'conversion' column is semantically ambiguous (may be revenue OR conversion count).
    The system flags this explicitly and maps it as revenue with confidence="medium".
  - No campaign_type column — type is inferred from campaign name via regex rules.
  - 'reach' column is frequently zero (32%+) — retained but flagged.
  - spend is already in currency units (no micro conversion needed).
"""
from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .base import AmbiguousColumnReport, ParseMessage, ParseResult, Severity
from .config import META_CONFIG, PlatformConfig
from .validate import (
    AmbiguousColumnDetector,
    CampaignConsistencyChecker,
    ValidationLayer,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Campaign-type inference rules
# Ordered by specificity: more specific patterns MUST come before generic ones.
# ---------------------------------------------------------------------------
_META_TYPE_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"prospecting[_\s-]*adv[_\s-]*plus",    re.IGNORECASE), "Prospecting_Adv_Plus"),
    (re.compile(r"prospecting[_\s-]*dpa",               re.IGNORECASE), "Prospecting_DPA"),
    (re.compile(r"remarketing[_\s-]*dpa",               re.IGNORECASE), "Remarketing_DPA"),
    (re.compile(r"prospecting[_\s-]*brand",             re.IGNORECASE), "Prospecting_Brand"),
    (re.compile(r"remarketing[_\s-]*brand",             re.IGNORECASE), "Remarketing_Brand"),
    (re.compile(r"prospecting",                         re.IGNORECASE), "Prospecting"),
    (re.compile(r"remarketing",                         re.IGNORECASE), "Remarketing"),
    (re.compile(r"generic[_\s-]*brand",                 re.IGNORECASE), "Generic_Brand"),
    (re.compile(r"generic",                             re.IGNORECASE), "Generic"),
]


def extract_meta_campaign_type(campaign_name: Optional[str]) -> Optional[str]:
    """
    Extract Meta campaign type from campaign name using rule-based regex.
    Returns None if campaign_name is missing; 'Unknown' if no pattern matches.
    """
    if not campaign_name or not isinstance(campaign_name, str) or not campaign_name.strip():
        return None
    for pattern, label in _META_TYPE_PATTERNS:
        if pattern.search(campaign_name):
            return label
    return "Unknown"


def _normalize_col(col: str) -> str:
    return re.sub(r"[\s_]+", "", col.lower())


class MetaParser:
    """
    Parses Meta Ads CSV exports into a canonical DataFrame.

    Produces explicit warnings for the 'conversion' column ambiguity
    and for inferred campaign types.
    """

    def __init__(self, config: PlatformConfig = META_CONFIG):
        self.config = config
        self._validator = ValidationLayer()
        self._consistency = CampaignConsistencyChecker()
        self._ambiguity = AmbiguousColumnDetector()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, df: pd.DataFrame) -> ParseResult:
        df = df.copy()
        msgs: List[ParseMessage] = []
        ambig: List[AmbiguousColumnReport] = []

        msgs.append(ParseMessage(Severity.INFO, "PLATFORM_DETECTED",
                                 "Meta Ads dataset detected."))

        df, col_map, norm_msgs = self._normalise_columns(df)
        msgs.extend(norm_msgs)

        # Reach quality check (before extraction)
        reach_col = self._find(df, "reach")
        if reach_col:
            zero_pct = float((df[reach_col].fillna(0) == 0).mean()) * 100
            if zero_pct > 25:
                msgs.append(ParseMessage(
                    Severity.WARNING, "REACH_HIGH_ZERO_RATE",
                    f"Column '{reach_col}' is 0 in {zero_pct:.1f}% of rows — "
                    f"unreliable for modelling. Retained in raw data but excluded from canonical.",
                    column=reach_col,
                ))
        else:
            msgs.append(ParseMessage(Severity.WARNING, "REACH_COLUMN_MISSING",
                                     "Column 'reach' not found in this export."))

        # Conversion column ambiguity check
        conv_col = self._find(df, self.config.revenue_col)
        if conv_col:
            report = self._ambiguity.detect(df, conv_col, "conversions")
            if report:
                ambig.append(report)
                msgs.append(ParseMessage(
                    Severity.WARNING, "AMBIGUOUS_REVENUE_COLUMN",
                    f"Column '{conv_col}' {report.reason}. "
                    f"Mapping as 'revenue' (confidence={self.config.revenue_confidence}). "
                    f"Config note: {self.config.revenue_notes}",
                    column=conv_col,
                    sample_values=report.sample_values,
                ))

        canonical, extract_msgs = self._extract_canonical(df)
        msgs.extend(extract_msgs)

        canonical, type_msgs = self._infer_campaign_types(canonical)
        msgs.extend(type_msgs)

        msgs.extend(self._validator.validate(canonical, "meta"))

        qr = self._consistency.check(canonical)
        if qr.campaigns_with_issues:
            msgs.append(ParseMessage(
                Severity.WARNING, "CAMPAIGN_CONSISTENCY_ISSUES",
                f"{qr.campaigns_with_issues}/{qr.total_campaigns} campaigns "
                f"have consistency issues.",
            ))

        self._log_messages(msgs, "Meta")

        return ParseResult(
            platform="meta",
            df=canonical,
            messages=msgs,
            campaign_quality_report=qr,
            schema_mapping=col_map,
            ambiguous_columns=ambig,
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

        date_col = self._find(df, cfg.date_col)
        if date_col is None:
            msgs.append(ParseMessage(Severity.ERROR, "MISSING_DATE_COL",
                                     f"Expected '{cfg.date_col}'."))
            date_s = pd.Series([pd.NaT] * n)
        else:
            date_s = pd.to_datetime(df[date_col], errors="coerce")

        spend_col = self._find(df, cfg.spend_col)
        if spend_col is None:
            msgs.append(ParseMessage(Severity.ERROR, "MISSING_SPEND_COL",
                                     f"Expected '{cfg.spend_col}'."))
            spend_s = pd.Series([np.nan] * n)
        else:
            spend_s = pd.to_numeric(df[spend_col], errors="coerce")

        rev_col = self._find(df, cfg.revenue_col)
        if rev_col is None:
            msgs.append(ParseMessage(Severity.ERROR, "MISSING_REVENUE_COL",
                                     f"Expected '{cfg.revenue_col}'."))
            rev_s = pd.Series([np.nan] * n)
        else:
            rev_s = pd.to_numeric(df[rev_col], errors="coerce")
            msgs.append(ParseMessage(
                Severity.INFO, "REVENUE_COLUMN_MAPPED",
                f"Column '{rev_col}' → 'revenue' "
                f"(confidence={cfg.revenue_confidence}). "
                f"See AMBIGUOUS_REVENUE_COLUMN warning for details.",
            ))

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

        cid_col = self._find(df, cfg.campaign_id_col)
        cname_col = self._find(df, cfg.campaign_name_col)
        if cname_col is None:
            msgs.append(ParseMessage(Severity.WARNING, "MISSING_CAMPAIGN_NAME",
                                     "campaign_name not found — cannot infer campaign_type."))

        budget_col = self._find(df, cfg.budget_col) if cfg.budget_col else None
        budget_s = (
            pd.to_numeric(df[budget_col], errors="coerce")
            if budget_col else pd.Series([np.nan] * n)
        )

        canonical = pd.DataFrame({
            "date":          date_s.values,
            "channel":       cfg.channel,
            "campaign_id":   df[cid_col].astype(str).values if cid_col else [None] * n,
            "campaign_name": df[cname_col].values if cname_col else [None] * n,
            "campaign_type": [None] * n,   # filled by _infer_campaign_types
            "spend":         spend_s.values,
            "revenue":       rev_s.values,
            "conversions":   [np.nan] * n, # not separately available from revenue in Meta
            "clicks":        clicks_s.values,
            "impressions":   impr_s.values,
            "budget":        budget_s.values,
        })

        total_spend = float(spend_s.fillna(0).sum())
        total_rev = float(rev_s.fillna(0).sum())
        roas = total_rev / total_spend if total_spend else float("nan")
        msgs.append(ParseMessage(
            Severity.INFO, "DATASET_SUMMARY",
            f"Meta totals — spend: {total_spend:,.2f}, revenue: {total_rev:,.2f}, "
            f"implied ROAS: {roas:.2f}x",
        ))

        return canonical, msgs

    def _infer_campaign_types(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, List[ParseMessage]]:
        msgs: List[ParseMessage] = []

        if "campaign_name" not in df.columns:
            msgs.append(ParseMessage(
                Severity.WARNING, "CANNOT_INFER_CAMPAIGN_TYPES",
                "campaign_name absent — cannot infer campaign_type from name.",
            ))
            df = df.copy()
            df["campaign_type"] = None
            return df, msgs

        df = df.copy()
        df["campaign_type"] = df["campaign_name"].apply(extract_meta_campaign_type)

        dist = df["campaign_type"].value_counts(dropna=False).to_dict()
        unknown_n = int((df["campaign_type"].isin(["Unknown"]) | df["campaign_type"].isna()).sum())

        msgs.append(ParseMessage(
            Severity.INFO, "CAMPAIGN_TYPE_INFERRED",
            f"Campaign types inferred from 'campaign_name' via regex. "
            f"Distribution: {dist}",
        ))

        if unknown_n:
            unknown_names = (
                df[df["campaign_type"].isin(["Unknown"]) | df["campaign_type"].isna()]
                ["campaign_name"].dropna().unique().tolist()[:10]
            )
            msgs.append(ParseMessage(
                Severity.WARNING, "UNMATCHED_CAMPAIGN_TYPE_PATTERNS",
                f"{unknown_n:,} rows could not be matched to a known campaign type. "
                f"Unrecognised names (up to 10): {unknown_names}. "
                f"Add patterns to META_TYPE_PATTERNS in parsers/meta.py if needed.",
                column="campaign_name",
                row_count=unknown_n,
            ))

        return df, msgs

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
