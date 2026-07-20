"""
ai_layer/evidence.py — The single, read-only evidence source.
=============================================================
Every number the AI layer can talk about is produced here, tagged with a stable
`evidence_id`, and read straight from the forecasting / budget-sim artifacts.
Nothing here writes, and the LLM never sees a raw file — it only ever receives
these typed, id-tagged payloads (via the MCP server in Tier 1+, or directly in
the deterministic fallback).

This is also what makes grounding checkable: the output guardrail resolves each
claim's `evidence_id` back to a value here and confirms the narrative matches.

Artifacts consumed (all pre-existing, none modified):
  models/improvement3/outputs_v5/aggregate_revenue.csv, aggregate_roas.csv
  models/outputs/campaign_type_forecast.json, campaign_level_forecast.json
  models/budget_simulation/outputs/llm_payload.json
  models/budget_simulation/outputs/seasonal_regime_report.json
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

AGG_REV = os.path.join(ROOT, "models", "improvement3", "outputs_v5", "aggregate_revenue.csv")
AGG_ROAS = os.path.join(ROOT, "models", "improvement3", "outputs_v5", "aggregate_roas.csv")
CTYPE = os.path.join(ROOT, "models", "outputs", "campaign_type_forecast.json")
CLEVEL = os.path.join(ROOT, "models", "outputs", "campaign_level_forecast.json")
BUDGET = os.path.join(ROOT, "models", "budget_simulation", "outputs", "llm_payload.json")
REGIME = os.path.join(ROOT, "models", "budget_simulation", "outputs", "seasonal_regime_report.json")

HORIZONS = ("30d", "60d", "90d")
CHANNELS = ("Google", "Meta", "Bing", "Blended")


# ---------------------------------------------------------------------------
# Low-level cached readers (raise a clear error if an artifact is missing)
# ---------------------------------------------------------------------------
def _read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Evidence artifact missing: {path}")
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def _agg_rev() -> pd.DataFrame:
    return _read_csv(AGG_REV)


@lru_cache(maxsize=1)
def _agg_roas() -> pd.DataFrame:
    return _read_csv(AGG_ROAS)


def _read_json(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Evidence artifact missing: {path}")
    with open(path) as fh:
        return json.load(fh)


def _ev(evidence_id: str, source: str, value=None, note: str = "") -> dict:
    return {"evidence_id": evidence_id, "source": source, "value": value, "note": note}


# ---------------------------------------------------------------------------
# Tool: aggregate forecast summary (blended + per-channel, one horizon)
# ---------------------------------------------------------------------------
def get_forecast_summary(horizon: str = "90d") -> dict:
    """P10/P50/P90 revenue + ROAS for every channel and the blended total."""
    horizon = _norm_horizon(horizon)
    rev, roas = _agg_rev(), _agg_roas()
    src = "models/improvement3/outputs_v5/aggregate_{revenue,roas}.csv"

    channels, evidence = {}, []
    for ch in CHANNELS:
        r = rev[(rev["channel"] == ch) & (rev["horizon"] == horizon)]
        q = roas[(roas["channel"] == ch) & (roas["horizon"] == horizon)]
        if r.empty or q.empty:
            continue
        r, q = r.iloc[0], q.iloc[0]
        key = ch.lower()
        channels[key] = {
            "revenue": {
                "p10": float(r["p10_revenue"]),
                "p50": float(r["p50_revenue"]),
                "p90": float(r["p90_revenue"]),
                "actual": float(r["actual_revenue"]),
            },
            "roas": {
                "p10": float(q["p10_ROAS"]),
                "p50": float(q["p50_ROAS"]),
                "p90": float(q["p90_ROAS"]),
                "actual": float(q["actual_ROAS"]),
            },
            "wape_pct": float(r.get("WAPE_pct", float("nan"))),
        }
        # Full quantile set as evidence — the narrative's job is ranges, so
        # P10/P90 must be citable, not just P50.
        for p in ("p10", "p50", "p90"):
            evidence += [
                _ev(f"forecast.{key}.revenue.{p}.{horizon}", src,
                    float(r[f"{p}_revenue"]), f"{ch} {p.upper()} revenue ({horizon})"),
                _ev(f"forecast.{key}.roas.{p}.{horizon}", src,
                    float(q[f"{p}_ROAS"]), f"{ch} {p.upper()} ROAS ({horizon})"),
            ]
    return {"horizon": horizon, "channels": channels, "evidence": evidence, "source": src}


# ---------------------------------------------------------------------------
# Tool: single-channel deep dive across horizons
# ---------------------------------------------------------------------------
def get_channel_performance(channel: str, horizon: str = "90d") -> dict:
    horizon = _norm_horizon(horizon)
    fs = get_forecast_summary(horizon)
    ch = channel.strip().lower()
    if ch not in fs["channels"]:
        raise ValueError(f"Unknown channel {channel!r}; have {list(fs['channels'])}")
    return {
        "channel": ch,
        "horizon": horizon,
        **fs["channels"][ch],
        "evidence": [e for e in fs["evidence"] if e["evidence_id"].split(".")[1] == ch],
        "source": fs["source"],
    }


# ---------------------------------------------------------------------------
# Tool: campaign-type breakdown for a channel/horizon
# ---------------------------------------------------------------------------
def get_campaign_type_performance(channel: str, horizon: str = "90d") -> dict:
    horizon = _norm_horizon(horizon)
    data = _read_json(CTYPE)
    ch = channel.strip().lower()
    if ch not in data:
        raise ValueError(f"Unknown channel {channel!r}; have {list(data)}")
    block = data[ch].get(horizon, {})
    src = "models/outputs/campaign_type_forecast.json"
    types, evidence = {}, []
    for ctype, m in block.items():
        if ctype.startswith("_"):
            continue
        types[ctype] = {
            "revenue_p50": float(m.get("p50_revenue", 0.0)),
            "roas_p50": float(m.get("roas_p50", 0.0)),
            "wape_pct": float(m.get("wape_pct", float("nan"))),
        }
        evidence.append(
            _ev(f"ctype.{ch}.{ctype}.revenue.p50.{horizon}", src,
                float(m.get("p50_revenue", 0.0)), f"{ch}/{ctype} P50 revenue ({horizon})")
        )
    return {"channel": ch, "horizon": horizon, "campaign_types": types,
            "evidence": evidence, "source": src}


# ---------------------------------------------------------------------------
# Tool: budget-simulation response curves + optimal allocation
# ---------------------------------------------------------------------------
def get_budget_simulation() -> dict:
    """The response-curve / SLSQP allocation facts (from llm_hook payload)."""
    p = _read_json(BUDGET)
    src = "models/budget_simulation/outputs/llm_payload.json"
    band = p.get("total_rev_band", {})
    roas_band = p.get("blended_roas_band", {})
    evidence = [
        _ev("budget.total.rev.p50", src, p.get("total_opt_rev_p50"), "Optimal total revenue P50"),
        _ev("budget.total.rev.p10", src, band.get("p10"), "Optimal total revenue P10"),
        _ev("budget.total.rev.p90", src, band.get("p90"), "Optimal total revenue P90"),
        _ev("budget.blended_roas.p50", src, p.get("opt_roas_p50"), "Optimal blended ROAS P50"),
        _ev("budget.blended_roas.p10", src, roas_band.get("p10"), "Optimal blended ROAS P10"),
        _ev("budget.blended_roas.p90", src, roas_band.get("p90"), "Optimal blended ROAS P90"),
        _ev("budget.total.current_spend", src, p.get("total_current_spend"),
            "Current total spend"),
        _ev("budget.revenue_lift_pct", src, p.get("revenue_lift_pct"),
            "Revenue lift % vs actual split at same budget"),
        _ev("budget.equimarginal_verified", src, str(p.get("equimarginal_verified")),
            "SLSQP equimarginal optimality verified"),
    ]
    for c in p.get("channels", []):
        ch = c.get("channel", "?")
        evidence += [
            _ev(f"budget.{ch}.marginal_roi", src, c.get("marginal_roi"),
                f"{ch} marginal ROI at optimum"),
            _ev(f"budget.{ch}.elasticity_1x", src, c.get("elasticity_at_1x"),
                f"{ch} spend elasticity at 1x"),
            _ev(f"budget.{ch}.delta_pct", src, c.get("delta_pct"),
                f"{ch} recommended spend change %"),
            _ev(f"budget.{ch}.curve_method", src, c.get("curve_method"),
                f"{ch} curve identification method"),
            _ev(f"budget.{ch}.current_spend", src, c.get("current_spend"),
                f"{ch} current spend"),
            _ev(f"budget.{ch}.opt_spend", src, c.get("opt_spend"),
                f"{ch} optimal spend"),
            _ev(f"budget.{ch}.opt_roas", src, c.get("opt_roas"),
                f"{ch} ROAS at optimal spend"),
            _ev(f"budget.{ch}.rev_band_p10", src, c.get("rev_band_p10"),
                f"{ch} optimal revenue band P10"),
            _ev(f"budget.{ch}.rev_band_p90", src, c.get("rev_band_p90"),
                f"{ch} optimal revenue band P90"),
        ]
    return {"payload": p, "evidence": evidence, "source": src}


# ---------------------------------------------------------------------------
# Tool: anomalies / regime shifts (seasonal regime detector)
# ---------------------------------------------------------------------------
def get_anomalies() -> dict:
    """Channels currently outside their training ROAS band (LOW/HIGH regime)."""
    if not os.path.exists(REGIME):
        return {"anomalies": [], "evidence": [], "source": REGIME}
    rep = _read_json(REGIME)
    src = "models/budget_simulation/outputs/seasonal_regime_report.json"
    anomalies, evidence = [], []
    for ch, r in rep.get("channels", {}).items():
        regime = r.get("current_regime", "NORMAL")
        if regime != "NORMAL":
            anomalies.append({
                "channel": ch,
                "regime": regime,
                "current_roll_roas": r.get("current_roll_roas"),
                "train_p25": r.get("p25"),
                "train_p75": r.get("p75"),
            })
            # Every number that may be narrated must be its own evidence item —
            # the numeric validator checks values, not notes.
            evidence += [
                _ev(f"anomaly.{ch}.regime", src, regime,
                    f"{ch} current ROAS regime vs training band"),
                _ev(f"anomaly.{ch}.roll_roas", src, r.get("current_roll_roas"),
                    f"{ch} rolling 28d ROAS"),
                _ev(f"anomaly.{ch}.train_p25", src, r.get("p25"),
                    f"{ch} training-period ROAS P25"),
                _ev(f"anomaly.{ch}.train_p75", src, r.get("p75"),
                    f"{ch} training-period ROAS P75"),
            ]
    return {"anomalies": anomalies, "evidence": evidence, "source": src}


# ---------------------------------------------------------------------------
# Tool: model diagnostics (forecast accuracy per channel/horizon)
# ---------------------------------------------------------------------------
def get_model_diagnostics(horizon: str = "90d") -> dict:
    horizon = _norm_horizon(horizon)
    rev = _agg_rev()
    src = "models/improvement3/outputs_v5/aggregate_revenue.csv"
    rows = rev[rev["horizon"] == horizon]
    wape = {r["channel"].lower(): float(r["WAPE_pct"]) for _, r in rows.iterrows()
            if "WAPE_pct" in rows.columns}
    evidence = [_ev(f"diag.{ch}.wape.{horizon}", src, w, f"{ch} WAPE% ({horizon})")
                for ch, w in wape.items()]
    return {"horizon": horizon, "wape_pct": wape, "evidence": evidence, "source": src}


# ---------------------------------------------------------------------------
# Helper: gather every evidence item (used by guardrail resolution + fallback)
# ---------------------------------------------------------------------------
def collect_all_evidence(horizon: str = "90d") -> dict[str, dict]:
    """Return {evidence_id: evidence_dict} across all tools for one horizon."""
    horizon = _norm_horizon(horizon)
    bundles = [
        get_forecast_summary(horizon),
        get_budget_simulation(),
        get_anomalies(),
        get_model_diagnostics(horizon),
    ]
    for ch in ("google", "meta", "bing"):
        try:
            bundles.append(get_campaign_type_performance(ch, horizon))
        except (ValueError, FileNotFoundError):
            pass
    index: dict[str, dict] = {}
    for b in bundles:
        for e in b.get("evidence", []):
            index[e["evidence_id"]] = e
    return index


def _norm_horizon(horizon: str) -> str:
    h = str(horizon).strip().lower().replace(" ", "")
    if h.isdigit():
        h = f"{h}d"
    if h not in HORIZONS:
        raise ValueError(f"horizon must be one of {HORIZONS}, got {horizon!r}")
    return h
