"""
Feature builder — vectorized (no groupby.apply; uses groupby.shift/transform).
Significantly faster than the apply-based version for large DataFrames.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from models.shared.saturation import (
    compute_K, hill_s1, k_vector, load_K, normalized_adstock, save_K, theta_for,
)

LGBM_FEATURES = [
    "month", "quarter", "dow", "is_weekend", "is_q4", "is_eom",
    "day_of_year", "trend_index",
    "sin_annual_1", "cos_annual_1", "sin_annual_2", "cos_annual_2", "sin_annual_3", "cos_annual_3",
    "sin_weekly_1", "cos_weekly_1",
    "holiday_q4_bfcm", "holiday_xmas_nye", "holiday_diwali",
    "log_spend", "log_adstock_spend", "sat_spend", "budget_utilization",
    "revenue_lag1", "revenue_lag7", "revenue_lag14", "revenue_lag28", "revenue_lag365",
    "revenue_roll7_mean", "revenue_roll7_std",
    "revenue_roll28_mean", "revenue_roll90_mean",
    "revenue_ewm7", "revenue_ewm28",
    "roas_lag1", "ctr_lag1",
    "camp_type_enc",
]


def _ts(msg: str) -> None:
    print(f"  [{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_features(
    df: pd.DataFrame,
    type_vocab: Optional[Dict[str, int]] = None,
    verbose: bool = True,
    saturation: bool = False,
    sat_K="auto",
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Vectorized feature builder.

    All lag/rolling/EWMA features are computed with groupby().shift() and
    groupby().transform() — no Python-level apply loops.

    type_vocab: pass the training vocab to val/test to avoid leakage.
    verbose:    print timestamped progress steps.
    saturation: spend-feature mode. The deployed forecaster and the budget-simulation
                response model are DECOUPLED — they must NOT share boosters or features:
                - False (DEFAULT — deployed forecaster, baseline.py / forecast_v6.py):
                  original global θ=0.5 un-normalized recursive adstock, NO sat_spend.
                  Byte-for-byte the pre-Phase-1 behaviour → zero forecast impact.
                - True (budget-sim response model + scenario_forecast only): per-channel
                  NORMALIZED adstock + Hill S=1 `sat_spend` (concave, bounded) so the
                  spend→revenue curve cannot manufacture the increasing-returns artifact.
    sat_K:      Hill half-saturation constants for `sat_spend` (only used when
                saturation=True). See saturation.py.
                - "auto" : load frozen K from the global path (fallback: in-data, no save).
                - None   : recompute K from THIS (real) data and persist to the global path.
                - dict   : use the supplied K table directly (the DECOUPLED response model
                  passes a per-channel K so Google/Meta tables don't clobber each other).
                The frozen-K invariant is what makes diminishing returns appear when the
                budget simulation scales spend — see saturation.py for the proof.
    """
    t0 = time.time()
    out = df.copy()
    out["date"]    = pd.to_datetime(out["date"])
    out["revenue"] = out["revenue"].fillna(0).astype(np.float64)
    out["spend"]   = out["spend"].fillna(0).astype(np.float64)
    out["clicks"]  = out["clicks"].fillna(0).astype(np.float64)
    out["impressions"] = out["impressions"].fillna(0).astype(np.float64)

    # Sort once — all subsequent groupby ops rely on this order
    out = out.sort_values(["channel", "campaign_id", "date"]).reset_index(drop=True)
    grp_key = ["channel", "campaign_id"]

    if verbose:
        _ts(f"Sorted {len(out):,} rows × {len(out.columns)} cols")

    # ── 1. Calendar ─────────────────────────────────────────────────────────
    out["month"]        = out["date"].dt.month.astype(np.int8)
    out["quarter"]      = out["date"].dt.quarter.astype(np.int8)
    out["dow"]          = out["date"].dt.dayofweek.astype(np.int8)
    out["day_of_month"] = out["date"].dt.day.astype(np.int8)
    out["is_weekend"]   = (out["dow"] >= 5).astype(np.int8)
    out["is_q4"]        = (out["quarter"] == 4).astype(np.int8)
    out["is_eom"]       = (out["day_of_month"] >= 28).astype(np.int8)
    out["day_of_year"]  = out["date"].dt.dayofyear.astype(np.int16)
    out["trend_index"]  = (out["date"] - out["date"].min()).dt.days.astype(np.int32)
    if verbose:
        _ts("Calendar features done")

    # ── 2. Fourier ───────────────────────────────────────────────────────────
    doy = out["day_of_year"].values
    dow = out["dow"].values
    for k in [1, 2, 3]:
        out[f"sin_annual_{k}"] = np.sin(2 * np.pi * k * doy / 365.25).astype(np.float32)
        out[f"cos_annual_{k}"] = np.cos(2 * np.pi * k * doy / 365.25).astype(np.float32)
    out["sin_weekly_1"] = np.sin(2 * np.pi * dow / 7).astype(np.float32)
    out["cos_weekly_1"] = np.cos(2 * np.pi * dow / 7).astype(np.float32)
    if verbose:
        _ts("Fourier features done")

    # ── 3. Holiday flags ─────────────────────────────────────────────────────
    m, dm = out["month"].values, out["day_of_month"].values
    out["holiday_q4_bfcm"] = ((m == 11) & (dm >= 20) & (dm <= 30)).astype(np.int8)
    out["holiday_xmas_nye"] = ((m == 12) & (dm >= 20)).astype(np.int8)
    out["holiday_diwali"]   = ((m == 10) & (dm >= 15) & (dm <= 25)).astype(np.int8)

    # ── 4. Spend — log + adstock (+ optional Hill saturation) ─────────────────
    out["log_spend"] = np.log1p(out["spend"]).astype(np.float32)

    if saturation:
        # BUDGET-SIM / response-model path — per-channel NORMALIZED adstock + Hill S=1.
        #   adstock[t] = (x[t] + θ·adstock[t-1]) · (1−θ)   (mean-preserving — saturation.py)
        # θ fixed per channel (search ~0.1, social ~0.3). Group order matches `out`
        # (sorted by channel, campaign_id, date), so concatenation aligns row-for-row.
        adstock_parts = []
        for (ch, _cid), grp in out.groupby(grp_key, sort=False)["spend"]:
            adstock_parts.append(normalized_adstock(grp.values, theta_for(ch)))
        out["adstock_spend"] = np.concatenate(adstock_parts)

        # Hill S=1 (≡ Michaelis–Menten): sat_spend = adstock/(adstock+K), concave & bounded
        # in (0,1). K is FROZEN (see saturation.py) — scaling-invariance would otherwise
        # make this feature blind to budget changes.
        if sat_K is None:                   # fit + persist to global path (legacy/standalone)
            K_tbl = compute_K(out); save_K(K_tbl)
            if verbose:
                _ts(f"Saturation K recomputed from data and frozen ({len(K_tbl)} keys)")
        elif isinstance(sat_K, str) and sat_K == "auto":   # load frozen global K
            K_tbl = load_K()
            if K_tbl is None:               # not fit yet → in-data fallback, do NOT persist
                K_tbl = compute_K(out)
                if verbose:
                    _ts("Saturation K not on disk — in-data fallback (fit the response model to freeze)")
        else:                               # explicit per-channel dict (decoupled response model)
            K_tbl = sat_K
        out["sat_spend"] = hill_s1(out["adstock_spend"].values, k_vector(out, K_tbl)).astype(np.float32)
        if verbose:
            _ts("Spend / adstock / saturation features done")
    else:
        # DEPLOYED-FORECASTER path — ORIGINAL global θ=0.5 un-normalized recursive
        # adstock, NO sat_spend. Preserved verbatim so the deployed forecast is unchanged.
        THETA = 0.5

        def _adstock_vec(series: pd.Series) -> np.ndarray:
            arr = series.values.astype(np.float64)
            for i in range(1, len(arr)):
                arr[i] += THETA * arr[i - 1]
            return arr

        adstock_parts = []
        for _, grp in out.groupby(grp_key, sort=False)["spend"]:
            adstock_parts.append(_adstock_vec(grp))
        out["adstock_spend"] = np.concatenate(adstock_parts)
        if verbose:
            _ts("Spend / adstock features done")

    out["log_adstock_spend"] = np.log1p(out["adstock_spend"]).astype(np.float32)

    bg = out["budget"].replace(0, np.nan)
    out["budget_utilization"] = (out["spend"] / bg).clip(0, 2).fillna(0).astype(np.float32)

    # ── 5. Lag features — vectorized groupby.shift ────────────────────────────
    g_rev = out.groupby(grp_key)["revenue"]
    for lag in [1, 7, 14, 28, 365]:
        out[f"revenue_lag{lag}"] = g_rev.shift(lag).astype(np.float32)

    g_roas = (out["revenue"] / out["spend"].replace(0, np.nan)).groupby(out.groupby(grp_key).ngroup())
    out["roas_lag1"] = out.groupby(grp_key).apply(
        lambda g: (g["revenue"] / g["spend"].replace(0, np.nan)).shift(1)
    ).reset_index(level=grp_key, drop=True).reindex(out.index).astype(np.float32)

    ctr = (out["clicks"] / out["impressions"].replace(0, np.nan))
    out["ctr_lag1"] = ctr.groupby(out.groupby(grp_key).ngroup()).shift(1).astype(np.float32)

    if verbose:
        _ts("Lag features done  (lags: 1, 7, 14, 28, 365)")

    # ── 6. Rolling stats — groupby + shift(1) to avoid same-day leak ─────────
    # shift(1) inside each group before rolling so day T uses data up to T-1
    g = out.groupby(grp_key)["revenue"]
    rev_shifted = g.shift(1)   # lagged by 1 within group

    for w in [7, 28, 90]:
        out[f"revenue_roll{w}_mean"] = (
            rev_shifted.groupby(out.groupby(grp_key).ngroup())
            .transform(lambda s: s.rolling(w, min_periods=1).mean())
            .astype(np.float32)
        )
    out["revenue_roll7_std"] = (
        rev_shifted.groupby(out.groupby(grp_key).ngroup())
        .transform(lambda s: s.rolling(7, min_periods=2).std().fillna(0))
        .astype(np.float32)
    )
    if verbose:
        _ts("Rolling mean/std done  (windows: 7, 28, 90)")

    # ── 7. EWMA ───────────────────────────────────────────────────────────────
    for span in [7, 28]:
        out[f"revenue_ewm{span}"] = (
            rev_shifted.groupby(out.groupby(grp_key).ngroup())
            .transform(lambda s: s.ewm(span=span, min_periods=1).mean())
            .astype(np.float32)
        )
    if verbose:
        _ts("EWMA features done  (spans: 7, 28)")

    # ── 8. Categorical encoding ───────────────────────────────────────────────
    if type_vocab is None:
        types      = sorted(out["campaign_type"].dropna().unique())
        type_vocab = {t: i for i, t in enumerate(types)}
    out["camp_type_enc"] = (
        out["campaign_type"].map(type_vocab).fillna(-1).astype(np.int8)
    )

    elapsed = time.time() - t0
    if verbose:
        _ts(f"Feature store complete — {out.shape[0]:,} rows × {out.shape[1]} cols  ({elapsed:.1f}s total)")

    return out, type_vocab


def available_features(df: pd.DataFrame) -> List[str]:
    return [c for c in LGBM_FEATURES if c in df.columns]
