"""
Saturation & carryover transforms — the budget-simulation response-curve layer.
================================================================================
This module is the Phase-1 artifact fix described in `budgetresearch.md` §8.2.

WHY THIS EXISTS
---------------
The budget simulation produced an *increasing-returns* artifact (Google revenue
elasticity ≈ 1.58 over 1.0×→2.0×) that contradicts our own data
(Spearman(spend, ROAS) = −0.543). Per Dew, Padilla & Shchetkina (2024), a flexible
learner cannot separate saturation from time-varying demand when spend is
autocorrelated / adstocked / co-trended — it routes the demand trend through the
spend feature and manufactures increasing returns. The fix is to impose a
*bounded, concave* saturation transform on the spend feature so the model
*physically cannot* produce runaway returns at high budgets.

WHAT THIS PROVIDES
------------------
1. `normalized_adstock(spend, theta)` — mean-preserving geometric carryover
   (Jin et al. 2017, normalized). Replaces the old un-normalized recursive sum.
2. `hill_s1(adstock, K)` — Hill saturation with slope S=1 (≡ Michaelis–Menten):
   `x / (x + K)`, codomain (0,1). Concave everywhere → kills the artifact.
   (The EDA used Hill with n=2.0, which is S-shaped/convex — the WRONG shape.)
3. Per-channel carryover θ (search ~0.1, social ~0.3 — Robyn rules of thumb;
   our old global θ=0.5 was too high for search/social).
4. Frozen half-saturation constant K, persisted to disk.

THE FROZEN-K INVARIANT (critical — do not "simplify" away)
----------------------------------------------------------
K is the half-saturation point. It MUST be computed once on the real
(1.0× spend) training data and then held FIXED. If K were recomputed inside
`build_features` on the budget simulation's *scaled* spend, then for a multiplier M
    sat_spend = (M·a) / (M·a + M·K) = a / (a + K)
would be INVARIANT to M — the saturation feature would be completely blind to the
budget change, and the whole response curve would collapse to linear. Freezing K is
what makes diminishing returns actually appear when spend is scaled up.

USAGE
-----
- Training (baseline.py): `build_features(df, sat_K=None)` computes K from the real
  data and persists it here (overwriting any stale file).
- Forecast / budget simulation: `build_features(df)` (default `sat_K="auto"`) loads
  the frozen K so the curve responds to budget changes.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

# Per-channel geometric carryover θ (daily). Robyn rules of thumb (budgetresearch §3.1):
#   search (Google/Bing) ≈ 0.0–0.3 (near-instantaneous), social (Meta) ≈ 0.0–0.4.
# The old global θ=0.5 was too high for both. Carryover is the *less* identifiable
# parameter, so we FIX it from the literature rather than fit it.
THETA_BY_CHANNEL: Dict[str, float] = {
    "google": 0.10,   # search — near-instantaneous
    "bing":   0.10,   # search
    "meta":   0.30,   # social — modest carryover
}
THETA_DEFAULT = 0.20

K_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saturation_K.json")
_GLOBAL_K_KEY = "__global__"


def theta_for(channel: Optional[str]) -> float:
    """Per-channel carryover θ, with a safe default for unknown channels."""
    if channel is None:
        return THETA_DEFAULT
    return THETA_BY_CHANNEL.get(str(channel).strip().lower(), THETA_DEFAULT)


def normalized_adstock(spend: np.ndarray, theta: float) -> np.ndarray:
    """
    Mean-preserving geometric adstock (Jin et al. 2017, normalized form).

    Recursive carryover  a[t] = x[t] + θ·a[t-1]  has steady-state gain 1/(1−θ),
    so its scale changes with θ (bad for tree splits and for comparing channels).
    Multiplying by (1−θ) normalizes it to be mean-preserving: a constant spend path
    maps to itself regardless of θ.
    """
    a = np.asarray(spend, dtype=np.float64).copy()
    for i in range(1, len(a)):
        a[i] += theta * a[i - 1]
    return a * (1.0 - theta)


def hill_s1(adstock: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    Hill saturation with slope S=1 (≡ Michaelis–Menten):  x / (x + K),  codomain (0,1).

    Concave everywhere (diminishing returns) → the bounded shape that fixes the
    increasing-returns artifact. K is the half-saturation point: hill_s1(K, K) = 0.5.
    """
    K = np.maximum(np.asarray(K, dtype=np.float64), 1e-9)
    x = np.asarray(adstock, dtype=np.float64)
    return x / (x + K)


def compute_K(df: pd.DataFrame) -> Dict[str, float]:
    """
    Half-saturation constant K per (channel, campaign_type), from REAL adstocked spend.

    K = median adstocked spend over *active* rows (adstock_spend > 0) in each group.
    Active-only so intermittent on/off channels are not dragged toward 0 by their
    dark periods. Requires `adstock_spend`, `channel`, `campaign_type` columns.
    Also stores a global fallback median for keys unseen at inference time.
    """
    if "adstock_spend" not in df.columns:
        raise KeyError("compute_K needs an 'adstock_spend' column (call after adstock).")

    active = df.loc[df["adstock_spend"] > 0, ["channel", "campaign_type", "adstock_spend"]]
    K: Dict[str, float] = {}
    for (ch, ct), grp in active.groupby(["channel", "campaign_type"], sort=False):
        med = float(np.median(grp["adstock_spend"].values))
        if med > 0:
            K[_key(ch, ct)] = med
    if len(active):
        K[_GLOBAL_K_KEY] = float(np.median(active["adstock_spend"].values))
    return K


def fit_K_from_raw(df: pd.DataFrame, scale: float = 1.0) -> Dict[str, float]:
    """
    Convenience: compute the frozen K table directly from RAW data (spend column).

    Builds the same per-channel normalized adstock that `build_features(saturation=True)`
    uses (identical sort + grouping), then medians it per (channel, campaign_type).
    Used by the decoupled budget-sim response model to freeze a per-channel K before
    training, so train-time K == the K passed at scenario inference.

    scale: multiply every K by this factor. scale<1 moves the half-saturation knee
    LEFT, so the operating point sits further into the concave (diminishing-returns)
    region — the lever to pull if a channel's curve is still in its near-linear regime.
    """
    out = df.copy()
    out["spend"] = out["spend"].fillna(0).astype(np.float64)
    out = out.sort_values(["channel", "campaign_id", "date"]).reset_index(drop=True)
    parts = []
    for (ch, _cid), grp in out.groupby(["channel", "campaign_id"], sort=False)["spend"]:
        parts.append(normalized_adstock(grp.values, theta_for(ch)))
    out["adstock_spend"] = np.concatenate(parts)
    K = compute_K(out)
    if scale != 1.0:
        K = {k: v * scale for k, v in K.items()}
    return K


def _key(channel: str, campaign_type: str) -> str:
    return f"{channel}||{campaign_type}"


def k_vector(df: pd.DataFrame, K: Dict[str, float]) -> np.ndarray:
    """
    Map a (channel, campaign_type) K-table onto every row of `df`.

    Unknown keys fall back to the global median K (then to 1.0 as a last resort),
    so inference on a never-before-seen campaign type still gets a sane curve.
    """
    glob = K.get(_GLOBAL_K_KEY, 1.0)
    keys = (df["channel"].astype(str) + "||" + df["campaign_type"].astype(str))
    return keys.map(lambda k: K.get(k, glob)).fillna(glob).astype(np.float64).values


def save_K(K: Dict[str, float], path: str = K_PATH) -> None:
    with open(path, "w") as f:
        json.dump(K, f, indent=2)


def load_K(path: str = K_PATH) -> Optional[Dict[str, float]]:
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)
