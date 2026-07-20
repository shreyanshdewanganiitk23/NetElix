"""
ai_layer/explainability.py — Model attributions in business language (Phase 2).
================================================================================
Produces LABELED attributions the LLM may narrate — never as causation:

  * Response-curve explanations (elasticity, half-saturation K, marginal ROI)
      -> from llm_payload.json                       [model_supported]
  * Feature importance (gain) from the XGBoost quantile response models
      -> response_outputs/{channel}/xgb_p50.json      [model_supported]
  * Trend & weekly-seasonality strength via STL decomposition
      -> data/canonical/{channel}_canonical.csv       [observed_fact]

SHAP note: the saved boosters can be explained with shap.TreeExplainer given a
feature matrix; `shap_values()` below is the hook. It is optional (needs the
`shap` package + a feature matrix built with the response model's features) —
gain-based importance is the always-available default, and both are labeled
model attribution, NOT causal evidence.

Everything degrades gracefully: a missing package or artifact just yields an
empty section, never an exception to the orchestrator.
"""
from __future__ import annotations

import os

from . import evidence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESP_DIR = os.path.join(ROOT, "models", "budget_simulation", "response_outputs")
CANON_DIR = os.path.join(ROOT, "data", "canonical")

_SRC_XGB = "models/budget_simulation/response_outputs/{ch}/xgb_p50.json"
_SRC_CANON = "data/canonical/{ch}_canonical.csv"


def _ev(evidence_id: str, source: str, value=None, note: str = "") -> dict:
    return {"evidence_id": evidence_id, "source": source, "value": value, "note": note}


# ---------------------------------------------------------------------------
# 1. Feature importance (gain) from saved XGBoost quantile models
# ---------------------------------------------------------------------------
def feature_importance(channel: str, top_n: int = 5) -> dict:
    """Top-N gain-share features of the channel's P50 response model."""
    path = os.path.join(RESP_DIR, channel, "xgb_p50.json")
    if not os.path.exists(path):
        return {"channel": channel, "top_features": [], "evidence": []}
    try:
        import xgboost as xgb

        booster = xgb.Booster()
        booster.load_model(path)
        gains = booster.get_score(importance_type="gain")
    except Exception:
        return {"channel": channel, "top_features": [], "evidence": []}
    total = sum(gains.values()) or 1.0
    ranked = sorted(gains.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    src = _SRC_XGB.format(ch=channel)
    top = [{"feature": f, "gain_share": round(g / total, 4)} for f, g in ranked]
    ev = [_ev(f"explain.{channel}.feature.{f['feature']}", src, f["gain_share"],
              f"{channel} P50 model gain share for '{f['feature']}' (model attribution)")
          for f in top]
    return {"channel": channel, "top_features": top, "evidence": ev}


def shap_values(channel: str, X):
    """Optional SHAP hook: TreeExplainer over the saved booster.
    Requires `pip install shap` and a feature matrix X built with the response
    model's feature pipeline. Returns the shap values array or None."""
    try:
        import shap
        import xgboost as xgb

        booster = xgb.Booster()
        booster.load_model(os.path.join(RESP_DIR, channel, "xgb_p50.json"))
        return shap.TreeExplainer(booster).shap_values(X)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 2. Trend / weekly seasonality strength via STL (observed facts)
# ---------------------------------------------------------------------------
def trend_seasonality(channel: str) -> dict:
    """
    STL(period=7) on daily channel revenue. Strengths follow the standard
    variance-based definition: 1 - Var(resid)/Var(resid + component), in [0,1].
    """
    path = os.path.join(CANON_DIR, f"{channel}_canonical.csv")
    if not os.path.exists(path):
        return {"channel": channel, "evidence": []}
    try:
        import pandas as pd
        from statsmodels.tsa.seasonal import STL

        df = pd.read_csv(path, parse_dates=["date"])
        daily = (df.groupby("date")["revenue"].sum().sort_index()
                 .asfreq("D", fill_value=0.0))
        if len(daily) < 28 or daily.sum() <= 0:
            return {"channel": channel, "evidence": []}
        res = STL(daily, period=7, robust=True).fit()
        var = lambda s: float(s.var()) or 1e-12
        trend_strength = max(0.0, 1 - var(res.resid) / var(res.resid + res.trend))
        seas_strength = max(0.0, 1 - var(res.resid) / var(res.resid + res.seasonal))
    except Exception:
        return {"channel": channel, "evidence": []}
    src = _SRC_CANON.format(ch=channel)
    out = {
        "channel": channel,
        "trend_strength": round(trend_strength, 3),
        "weekly_seasonality_strength": round(seas_strength, 3),
        "evidence": [
            _ev(f"explain.{channel}.trend_strength", src, round(trend_strength, 3),
                f"{channel} STL trend strength (0-1, observed)"),
            _ev(f"explain.{channel}.seasonal_strength", src, round(seas_strength, 3),
                f"{channel} STL weekly-seasonality strength (0-1, observed)"),
        ],
    }
    return out


# ---------------------------------------------------------------------------
# 3. Response-curve explanations (already computed by the budget-sim pipeline)
# ---------------------------------------------------------------------------
def curve_explanations() -> dict:
    """Elasticity / marginal ROI / identification method per channel."""
    try:
        b = evidence.get_budget_simulation()
    except FileNotFoundError:
        return {"channels": [], "evidence": []}
    chans = []
    for c in b["payload"].get("channels", []):
        chans.append({
            "channel": c.get("channel"),
            "elasticity_at_1x": c.get("elasticity_at_1x"),
            "half_sat_spend_K": c.get("half_sat_spend_K"),
            "marginal_roi": c.get("marginal_roi"),
            "curve_method": c.get("curve_method"),
            "confidence": c.get("confidence"),
        })
    return {"channels": chans, "evidence": b["evidence"]}


# ---------------------------------------------------------------------------
# Assemble everything for one request
# ---------------------------------------------------------------------------
def assemble_explanations(channels: tuple[str, ...] = ("google", "meta", "bing")) -> dict:
    """All available attributions + their evidence, labeled and merged."""
    sections, all_ev = {"feature_importance": {}, "trend_seasonality": {}}, []
    for ch in channels:
        fi = feature_importance(ch)
        if fi["top_features"]:
            sections["feature_importance"][ch] = fi["top_features"]
            all_ev += fi["evidence"]
        ts = trend_seasonality(ch)
        if ts.get("evidence"):
            sections["trend_seasonality"][ch] = {
                "trend_strength": ts["trend_strength"],
                "weekly_seasonality_strength": ts["weekly_seasonality_strength"],
            }
            all_ev += ts["evidence"]
    curves = curve_explanations()
    sections["response_curves"] = curves["channels"]
    all_ev += curves["evidence"]
    return {"sections": sections, "evidence": all_ev}
