"""
High-level DataLoader — the primary entry point for the parsing pipeline.

Usage:
    from data.preprocessing_pasing_code.loader import DataLoader

    loader = DataLoader()

    # Auto-detect and parse a single file
    result = loader.load("data/raw/google_ads_campaign_stats.csv")

    # Load all three channels at once
    results = loader.load_all(
        google_path="data/raw/google_ads_campaign_stats.csv",
        meta_path="data/raw/meta_ads_campaign_stats.csv",
        bing_path="data/bing_campaign_stats.csv",
    )

    # Get a combined canonical DataFrame
    combined_df = loader.combined_df(results)
"""
from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Union

import pandas as pd

from .base import ParseResult, ParseMessage, Severity
from .detect import PlatformDetector
from .google import GoogleParser
from .meta import MetaParser
from .bing import BingParser

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Orchestrates platform detection + parsing for one or all three channels.
    Handles both file paths and pre-loaded DataFrames.
    """

    def __init__(self) -> None:
        self._detector = PlatformDetector()
        self._parsers = {
            "google": GoogleParser(),
            "meta":   MetaParser(),
            "bing":   BingParser(),
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(
        self,
        source: Union[str, pd.DataFrame],
        platform: Optional[str] = None,
    ) -> ParseResult:
        """
        Parse a single platform file or DataFrame.

        Args:
            source:   File path (str) or already-loaded DataFrame.
            platform: Optional override ("google" | "meta" | "bing").
                      If None, auto-detected from column signatures.

        Returns:
            ParseResult with canonical df, messages, and quality report.
        """
        df = self._to_df(source)

        if platform is None:
            platform = self._detector.detect(df)
            if platform is None:
                raise ValueError(
                    "Could not auto-detect platform from column signatures. "
                    "Pass platform='google'|'meta'|'bing' explicitly."
                )
        else:
            platform = platform.lower()
            if platform not in self._parsers:
                raise ValueError(
                    f"Unknown platform '{platform}'. "
                    f"Supported: {list(self._parsers.keys())}"
                )

        parser = self._parsers[platform]
        logger.info("Loading %s data (%d rows)", platform.upper(), len(df))
        return parser.parse(df)

    def load_all(
        self,
        google_path: Optional[Union[str, pd.DataFrame]] = None,
        meta_path:   Optional[Union[str, pd.DataFrame]] = None,
        bing_path:   Optional[Union[str, pd.DataFrame]] = None,
    ) -> Dict[str, ParseResult]:
        """
        Load all three channels. Missing channels are skipped.

        Returns:
            Dict with keys "google", "meta", "bing" (only present platforms included).
        """
        results: Dict[str, ParseResult] = {}

        for name, src in [("google", google_path), ("meta", meta_path), ("bing", bing_path)]:
            if src is None:
                logger.info("Channel '%s' not provided — skipped.", name)
                continue
            try:
                results[name] = self.load(src, platform=name)
            except Exception as exc:
                logger.error("Failed to load %s: %s", name.upper(), exc)
                raise

        return results

    def combined_df(self, results: Dict[str, ParseResult]) -> pd.DataFrame:
        """
        Vertically concatenate canonical DataFrames from all channels.
        All channels share the same canonical schema so this is safe.

        Returns:
            Combined DataFrame with a reset integer index.
        """
        frames = []
        for platform, result in results.items():
            if result.is_valid:
                frames.append(result.df)
            else:
                err_n = len(result.errors)
                logger.warning(
                    "Channel '%s' has %d error(s) — including in combined df anyway. "
                    "Inspect result.errors before using downstream.",
                    platform, err_n
                )
                frames.append(result.df)

        if not frames:
            raise ValueError("No channel DataFrames to combine — all results are empty.")

        combined = pd.concat(frames, ignore_index=True)
        combined["date"] = pd.to_datetime(combined["date"])
        combined.sort_values(["date", "channel", "campaign_id"], inplace=True)
        combined.reset_index(drop=True, inplace=True)

        logger.info(
            "Combined df: %d rows across channels %s",
            len(combined), sorted(combined["channel"].unique().tolist())
        )
        return combined

    def print_summary(self, results: Dict[str, ParseResult]) -> None:
        """Print a human-readable summary of all parse results."""
        print("=" * 60)
        print("PARSING SUMMARY")
        print("=" * 60)
        for platform, result in results.items():
            print(f"\n{result.summary()}")
            print("-" * 40)
            for msg in result.messages:
                if msg.severity in (Severity.WARNING, Severity.ERROR):
                    print(f"  {msg.severity.value:7s} | {msg.code}: {msg.message}")
        print("=" * 60)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_df(source: Union[str, pd.DataFrame]) -> pd.DataFrame:
        if isinstance(source, pd.DataFrame):
            return source.copy()
        if isinstance(source, str):
            if not os.path.exists(source):
                raise FileNotFoundError(f"Data file not found: {source}")
            df = pd.read_csv(source, index_col=0)
            logger.info("Read CSV '%s': %d rows × %d cols", source, len(df), len(df.columns))
            return df
        raise TypeError(f"source must be a file path or DataFrame, got {type(source)}")
