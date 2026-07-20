"""
Advertising platform parsers for Google, Meta, and Bing Ads.

Quick start:
    from data.preprocessing_pasing_code.loader import DataLoader

    loader = DataLoader()
    results = loader.load_all(
        google_path="data/raw/google_ads_campaign_stats.csv",
        meta_path="data/raw/meta_ads_campaign_stats.csv",
        bing_path="data/raw/bing_campaign_stats.csv",
    )
    loader.print_summary(results)
    combined = loader.combined_df(results)
"""
from .base import ParseResult, ParseMessage, Severity, CampaignQualityReport, AmbiguousColumnReport
from .config import GOOGLE_CONFIG, META_CONFIG, BING_CONFIG, SchemaRegistry
from .detect import PlatformDetector
from .google import GoogleParser
from .meta import MetaParser, extract_meta_campaign_type
from .bing import BingParser
from .loader import DataLoader

__all__ = [
    "DataLoader",
    "GoogleParser",
    "MetaParser",
    "BingParser",
    "PlatformDetector",
    "ParseResult",
    "ParseMessage",
    "Severity",
    "CampaignQualityReport",
    "AmbiguousColumnReport",
    "GOOGLE_CONFIG",
    "META_CONFIG",
    "BING_CONFIG",
    "SchemaRegistry",
    "extract_meta_campaign_type",
]
