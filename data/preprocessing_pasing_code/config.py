"""
Platform-specific schema configurations.

Business meanings are declared here — not inside parser logic.
Each PlatformConfig separates what a column IS from how to parse it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class PlatformConfig:
    # Identity
    channel: str                     # "google" | "meta" | "bing"

    # Column mappings (source CSV names — actual export defaults)
    date_col: str
    campaign_id_col: str
    campaign_name_col: str
    spend_col: str
    spend_divisor: float             # 1_000_000 for Google micros, 1 elsewhere
    revenue_col: str
    revenue_confidence: str          # "high" | "medium" | "low"
    revenue_notes: str               # human-readable explanation
    clicks_col: str = ""
    impressions_col: str = ""

    # Optional / defaulted columns
    conversions_col: Optional[str] = None
    budget_col: Optional[str] = None
    campaign_type_col: Optional[str] = None   # None → must be inferred from name
    campaign_type_inference: bool = False      # True when type must be inferred

    optional_cols: List[str] = field(default_factory=list)

    # Columns that uniquely identify this platform (used by PlatformDetector)
    detection_signature: List[str] = field(default_factory=list)

    # Alias table: normalised_col_key → canonical_source_col_name
    # Key = lowercase, stripped of spaces and underscores
    # Value = what the column should be called after normalisation
    column_aliases: Dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Google Ads
# ---------------------------------------------------------------------------
GOOGLE_CONFIG = PlatformConfig(
    channel="google",
    date_col="segments_date",
    campaign_id_col="campaign_id",
    campaign_name_col="campaign_name",
    spend_col="metrics_cost_micros",
    spend_divisor=1_000_000,
    revenue_col="metrics_conversions_value",
    revenue_confidence="high",
    revenue_notes=(
        "metrics_conversions_value is the monetary value of attributed conversions. "
        "For e-commerce this is directly attributed revenue. Column name is unambiguous."
    ),
    clicks_col="metrics_clicks",
    impressions_col="metrics_impressions",
    conversions_col="metrics_conversions",
    budget_col="campaign_budget_amount",
    campaign_type_col="campaign_advertising_channel_type",
    campaign_type_inference=False,
    optional_cols=["metrics_video_views"],
    detection_signature=[
        "metrics_cost_micros",
        "metrics_conversions_value",
        "campaign_advertising_channel_type",
    ],
    column_aliases={
        # key = _normalize_col(variant), value = canonical source name
        "campaignid":                       "campaign_id",
        "segmentsdate":                     "segments_date",
        "metricsclicks":                    "metrics_clicks",
        "metricsconversions":               "metrics_conversions",
        "metricscostmicros":                "metrics_cost_micros",
        "metricsimpressions":               "metrics_impressions",
        "metricsvideoviews":                "metrics_video_views",
        "metricsconversionsvalue":          "metrics_conversions_value",
        "campaignadvertisingchanneltype":   "campaign_advertising_channel_type",
        "campaignbudgetamount":             "campaign_budget_amount",
        "campaignname":                     "campaign_name",
        # common export variations
        "date":                             "segments_date",
        "cost":                             "metrics_cost_micros",
        "conversionsvalue":                 "metrics_conversions_value",
        "channeltype":                      "campaign_advertising_channel_type",
        "budgetamount":                     "campaign_budget_amount",
    },
)

# ---------------------------------------------------------------------------
# Meta Ads
# ---------------------------------------------------------------------------
META_CONFIG = PlatformConfig(
    channel="meta",
    date_col="date_start",
    campaign_id_col="campaign_id",
    campaign_name_col="campaign_name",
    spend_col="spend",
    spend_divisor=1,
    revenue_col="conversion",
    revenue_confidence="medium",
    revenue_notes=(
        "The 'conversion' column contains non-integer continuous values (e.g., 183.0, 92.5, 206.4). "
        "Semantically ambiguous: could be conversion count, conversion value, or attributed revenue. "
        "Analysis: 64% non-integer values; implied ROAS ≈8.44x (consistent with revenue interpretation). "
        "This system maps it to 'revenue' but flags it for human review. "
        "If this represents conversion counts, revenue figures will be incorrect."
    ),
    clicks_col="clicks",
    impressions_col="impressions",
    conversions_col=None,          # same column as revenue — cannot separate without additional data
    budget_col="daily_budget",
    campaign_type_col=None,        # not present in Meta exports; inferred from campaign name
    campaign_type_inference=True,
    optional_cols=["cpc", "cpm", "ctr", "reach"],
    detection_signature=["cpc", "cpm", "reach", "spend"],
    column_aliases={
        "campaignid":    "campaign_id",
        "datestart":     "date_start",
        "campaignname":  "campaign_name",
        "dailybudget":   "daily_budget",
        # common variations
        "date":          "date_start",
        "budget":        "daily_budget",
    },
)

# ---------------------------------------------------------------------------
# Bing / Microsoft Ads
# ---------------------------------------------------------------------------
BING_CONFIG = PlatformConfig(
    channel="bing",
    date_col="TimePeriod",
    campaign_id_col="CampaignId",
    campaign_name_col="CampaignName",
    spend_col="Spend",
    spend_divisor=1,
    revenue_col="Revenue",
    revenue_confidence="high",
    revenue_notes=(
        "Revenue column is explicitly named and contains attributed revenue. "
        "Column name is unambiguous."
    ),
    clicks_col="Clicks",
    impressions_col="Impressions",
    conversions_col="Conversions",
    budget_col="DailyBudget",
    campaign_type_col="CampaignType",
    campaign_type_inference=False,
    optional_cols=[],
    detection_signature=["CampaignType", "DailyBudget", "TimePeriod"],
    column_aliases={
        # PascalCase originals → kept as-is; aliases for lowercase/space variants
        "campaignid":    "CampaignId",
        "timeperiod":    "TimePeriod",
        "revenue":       "Revenue",
        "spend":         "Spend",
        "clicks":        "Clicks",
        "impressions":   "Impressions",
        "conversions":   "Conversions",
        "campaigntype":  "CampaignType",
        "dailybudget":   "DailyBudget",
        "campaignname":  "CampaignName",
        # common export variations
        "date":          "TimePeriod",
        "startdate":     "TimePeriod",
        "reportdate":    "TimePeriod",
        "budget":        "DailyBudget",
    },
)


# ---------------------------------------------------------------------------
# Schema Registry
# ---------------------------------------------------------------------------
class SchemaRegistry:
    """
    Central registry of platform configs. Add new platforms by calling register().
    All other classes (PlatformDetector, parsers) read from this registry.
    """

    _registry: Dict[str, PlatformConfig] = {
        "google": GOOGLE_CONFIG,
        "meta":   META_CONFIG,
        "bing":   BING_CONFIG,
    }

    @classmethod
    def get(cls, platform: str) -> PlatformConfig:
        if platform not in cls._registry:
            raise KeyError(
                f"Unknown platform '{platform}'. Registered platforms: {list(cls._registry.keys())}"
            )
        return cls._registry[platform]

    @classmethod
    def all_configs(cls) -> Dict[str, PlatformConfig]:
        return dict(cls._registry)

    @classmethod
    def register(cls, name: str, config: PlatformConfig) -> None:
        """Register a new platform at runtime (e.g., TikTok, Pinterest)."""
        cls._registry[name] = config

    @classmethod
    def detection_signatures(cls) -> Dict[str, List[str]]:
        return {name: cfg.detection_signature for name, cfg in cls._registry.items()}
