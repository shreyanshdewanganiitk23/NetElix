"""
Train / validation / test split definitions and rolling-origin CV.

Fixed boundaries (date-based, not index-based) so all three channels
use identical holdout windows regardless of their different start dates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Fixed split boundaries  (channel-agnostic)
# ---------------------------------------------------------------------------

TRAIN_END = pd.Timestamp("2025-12-31")   # last day in training
VAL_END   = pd.Timestamp("2026-03-07")   # last day in validation  (66 days)
# everything after VAL_END up to data end = TEST              (~89 days)

# Rolling-origin CV origins (within train only)
# Each origin: train up to origin_date, forecast 30 days forward
ROLLING_ORIGINS: List[pd.Timestamp] = [
    pd.Timestamp("2025-07-01"),   # origin 1 — summer trough
    pd.Timestamp("2025-08-01"),   # origin 2
    pd.Timestamp("2025-09-01"),   # origin 3 — pre-Q4
    pd.Timestamp("2025-10-01"),   # origin 4 — entering Q4
    pd.Timestamp("2025-11-01"),   # origin 5 — Q4 start (tests Nov/Dec)
]
ROLLING_HORIZON = 30  # days per CV window


@dataclass
class SplitResult:
    train: pd.DataFrame
    val:   pd.DataFrame
    test:  pd.DataFrame
    channel: str

    def describe(self) -> None:
        for name, df in [("TRAIN", self.train), ("VAL", self.val), ("TEST", self.test)]:
            if len(df) == 0:
                print(f"  {name:5s}: EMPTY")
                continue
            print(
                f"  {name:5s}: {df['date'].min().date()} → {df['date'].max().date()} "
                f"| {df['date'].nunique()} days | {len(df):,} rows"
            )


def split(df: pd.DataFrame, channel: str) -> SplitResult:
    """
    Split a channel DataFrame into train / val / test using fixed date boundaries.
    Operates on row-level data (not aggregated).
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    train = df[df["date"] <= TRAIN_END].copy()
    val   = df[(df["date"] > TRAIN_END) & (df["date"] <= VAL_END)].copy()
    test  = df[df["date"] > VAL_END].copy()

    return SplitResult(train=train, val=val, test=test, channel=channel)


def split_daily(series: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Split a daily indexed Series (DatetimeIndex) into (train, val, test).
    Returns three Series with the same DatetimeIndex type.
    """
    train = series[series.index <= TRAIN_END]
    val   = series[(series.index > TRAIN_END) & (series.index <= VAL_END)]
    test  = series[series.index > VAL_END]
    return train, val, test


@dataclass
class CVFold:
    origin: pd.Timestamp
    fold_n: int
    train:  pd.Series   # daily revenue series up to origin
    actual: pd.Series   # next ROLLING_HORIZON days of actual revenue


def rolling_origin_cv(daily_series: pd.Series) -> List[CVFold]:
    """
    Build rolling-origin CV folds from a daily revenue Series.
    Only uses data within the TRAIN window (up to TRAIN_END).

    Each fold:
      - train  = all data up to (not including) the origin date
      - actual = ROLLING_HORIZON days starting from the origin date
    """
    series = daily_series[daily_series.index <= TRAIN_END].sort_index()
    folds  = []

    for i, origin in enumerate(ROLLING_ORIGINS):
        train_slice  = series[series.index < origin]
        actual_slice = series[
            (series.index >= origin) &
            (series.index <  origin + pd.Timedelta(days=ROLLING_HORIZON))
        ]
        if len(train_slice) < 60 or len(actual_slice) < 7:
            continue  # not enough data for this fold
        folds.append(CVFold(
            origin  = origin,
            fold_n  = i + 1,
            train   = train_slice,
            actual  = actual_slice,
        ))

    return folds


def agg_daily_to_window(
    daily_series: pd.Series,
    origin: pd.Timestamp,
    windows: List[int] = [30, 60, 90],
) -> dict:
    """
    Aggregate a daily forecast from `origin` into 30/60/90-day window totals.
    Returns {30: value, 60: value, 90: value}.
    """
    result = {}
    for w in windows:
        end = origin + pd.Timedelta(days=w - 1)
        window = daily_series[(daily_series.index >= origin) & (daily_series.index <= end)]
        result[w] = float(window.sum()) if len(window) > 0 else np.nan
    return result
