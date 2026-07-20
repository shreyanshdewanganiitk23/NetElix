"""
Platform auto-detection using column signature matching.

Extensible: add platforms to SchemaRegistry; detection works automatically.
"""
from __future__ import annotations

import logging
import re
from typing import Dict, Optional

import pandas as pd

from .config import SchemaRegistry

logger = logging.getLogger(__name__)


def _normalize_col(col: str) -> str:
    """Lowercase + strip all whitespace and underscores for fuzzy matching."""
    return re.sub(r"[\s_]+", "", col.lower())


class PlatformDetector:
    """
    Identifies which advertising platform a DataFrame came from.
    Uses column signature scoring — the platform whose signature columns
    appear most often in the DataFrame wins.
    """

    MIN_MATCH_THRESHOLD = 2   # need at least this many signature columns to match

    def detect(self, df: pd.DataFrame) -> Optional[str]:
        """
        Returns the detected platform name or None if unrecognised.
        Logs detection reasoning.
        """
        scores = self._score_all(df)
        logger.debug("Platform detection scores: %s", scores)

        best = max(scores, key=lambda k: scores[k])
        best_score = scores[best]

        if best_score == 0:
            logger.error(
                "Platform detection failed — no signature columns matched. "
                "Columns present: %s", list(df.columns)
            )
            return None

        if best_score < self.MIN_MATCH_THRESHOLD:
            logger.warning(
                "Weak platform detection: only %d signature column(s) matched for '%s'. "
                "Proceeding, but verify the dataset manually.",
                best_score, best
            )

        sig_len = len(SchemaRegistry.detection_signatures()[best])
        logger.info(
            "Detected platform: %s  (%d/%d signature columns matched)",
            best.upper(), best_score, sig_len
        )
        return best

    def detect_all_candidates(self, df: pd.DataFrame) -> Dict[str, int]:
        """Return match scores for every registered platform — useful for debugging."""
        return self._score_all(df)

    def _score_all(self, df: pd.DataFrame) -> Dict[str, int]:
        normalized_cols = {_normalize_col(c) for c in df.columns}
        scores: Dict[str, int] = {}
        for platform, sig_cols in SchemaRegistry.detection_signatures().items():
            scores[platform] = sum(
                1 for sc in sig_cols if _normalize_col(sc) in normalized_cols
            )
        return scores
