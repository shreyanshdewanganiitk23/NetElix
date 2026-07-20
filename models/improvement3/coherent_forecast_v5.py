"""
Improvement 3 (v5) — Hierarchical Coherence + Monte-Carlo ROAS Engine on v5 forecasts
=====================================================================================
NEW file (does not modify coherent_forecast.py). Consumes the v5 channel forecasts
(post-hoc calibrated: Google bias-corr+ACI, Meta ACI, Bing ACI) and fixes the one
honest-reporting flaw exposed during research v5:

  THE ARTIFACT (old engine):  the blended/channel POINT forecast was read off the
  Monte-Carlo log-normal MEDIAN. A log-normal's median drifts upward as the interval
  widens (mean = median·exp(sigma^2/2)), so wider P10/P90 silently inflated the P50
  and produced a deceptively low blended WAPE (~1.2%). That was an interval-width
  artifact, not forecast skill.

  THE FIX (v5 engine):  the POINT forecast is the deterministic SUM-OF-P50 of the
  calibrated channel forecasts — the only honest aggregate point. Monte-Carlo paths
  are still used, but ONLY for the joint P10/P90 interval (where path-summation is
  the correct way to combine channel uncertainty). P50 and WAPE no longer move with
  interval width.

Everything else (bottom-up coherence, ROAS-from-paths, 30/60/90d tables) is
unchanged in spirit. ROAS central = sum-of-P50 revenue / actual spend.

PREREQUISITES (run in order):
    python -m models.google.baseline --tune   &&  python -m models.google.forecast_v5
    python -m models.meta.baseline --tune      &&  python -m models.meta.ensemble_v2  &&  python -m models.meta.forecast_v5
    python -m models.bing.improved             &&  python -m models.bing.forecast_v5

Run:
    python -m models.improvement3.coherent_forecast_v5

Outputs (models/improvement3/outputs_v5/):
    blended_daily.csv          — daily blended P10/P50(honest)/P90 + actual
    channel_daily.csv          — daily per-channel P10/P50(honest)/P90
    aggregate_revenue.csv      — 30/60/90d revenue per channel + blended (P50=sum-of-P50)
    aggregate_roas.csv         — 30/60/90d ROAS distributions
    channel_contribution.csv   — revenue share % per channel per horizon
    mc_summary.json            — all tables as JSON for downstream use
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from models.shared.splits import VAL_END
from models.google.baseline import load_google, OUT_DIR as GOOGLE_OUT
from models.meta.baseline   import load_meta,   OUT_DIR as META_OUT
from models.bing.baseline   import load_bing,   OUT_DIR as BING_OUT

OUT_DIR   = os.path.join(ROOT, "models", "improvement3", "outputs_v5")
N_SAMPLES = 2000
SEED      = 42
HORIZONS  = [30, 60, 90]

os.makedirs(OUT_DIR, exist_ok=True)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Monte-Carlo helpers (intervals only — P50 is deterministic sum-of-P50)
# ─────────────────────────────────────────────────────────────────────────────

def _sample_paths(p10: np.ndarray, p50: np.ndarray, p90: np.ndarray,
                  n_samples: int = N_SAMPLES, seed: int = SEED) -> np.ndarray:
    """Sample revenue paths via a per-day piecewise-linear inverse-CDF through the
    model quantiles (P10,P50,P90). Used ONLY for the joint interval; the reported
    P50 is the deterministic sum-of-P50.

    Why not a log-normal (the old engine): fitting a log-normal to (P10,P50,P90)
    when P10≈0 and P90 is large (Meta's zero-heavy volatile days) makes sigma blow
    up, so the per-day upper tail inflates as exp(sigma^2/2). Summing 90 independent
    heavy-tailed days then explodes the 90th percentile (Meta 90d P90 → 6.97M,
    ROAS 381x). A piecewise-linear inverse-CDF instead (a) reproduces the model
    quantiles EXACTLY and (b) has BOUNDED tails, so the summed interval stays sane.

    Knots: u=0.0->lo, 0.1->P10, 0.5->P50, 0.9->P90, 1.0->hi, with the outer
    segments mirroring the inner slopes (lo=max(0,2*P10-P50), hi=2*P90-P50).
    """
    rng = np.random.RandomState(seed)
    p10 = np.maximum(p10, 0.0)
    p50 = np.maximum(p50, 0.0)
    p90 = np.maximum(p90, 0.0)
    # enforce monotone quantiles (guards against tiny crossings post-calibration)
    p50 = np.maximum(p50, p10)
    p90 = np.maximum(p90, p50)

    lo = np.maximum(0.0, 2.0 * p10 - p50)     # bounded lower tail (mirror P10–P50 slope)
    hi = 2.0 * p90 - p50                       # bounded upper tail (mirror P50–P90 slope)

    xp    = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
    knots = np.stack([lo, p10, p50, p90, hi], axis=1)   # (T, 5)
    u     = rng.rand(n_samples, len(p50))               # (S, T)
    paths = np.empty_like(u)
    for t in range(len(p50)):
        paths[:, t] = np.interp(u[:, t], xp, knots[t])
    return paths.clip(0)


def _window_interval(paths: np.ndarray, n: int) -> tuple:
    """Sum first n days of each path → (p10, p90) of window totals (interval only)."""
    win = paths[:, :n].sum(axis=1)
    return float(np.percentile(win, 10)), float(np.percentile(win, 90))


# ─────────────────────────────────────────────────────────────────────────────
# Data loaders — v5 forecasts preferred, with explicit fallback
# ─────────────────────────────────────────────────────────────────────────────

def _load_fc(channel: str) -> pd.DataFrame:
    """
    Load the v5 (calibrated) test forecast for a channel; fall back to prior best.
      Google → forecast_v5.csv   (bias-corr + ACI; channel-level)  | fb: forecast_lgbm_test.csv (per-type → agg)
      Meta   → forecast_v5.csv   (v2 P50 + ACI)                     | fb: forecast_ensemble_v2.csv
      Bing   → forecast_v5.csv   (ensemble P50 + ACI)              | fb: forecast_intermittent_ensemble.csv
    Returns: date-indexed DataFrame with columns actual, p10, p50, p90.
    """
    def _agg(path):
        d = pd.read_csv(path, parse_dates=["date"])
        return (d.groupby("date")
                 .agg(actual=("actual","sum"), p10=("p10","sum"),
                      p50=("p50","sum"), p90=("p90","sum"))
                 .reset_index())

    out_dir = {"google": GOOGLE_OUT, "meta": META_OUT, "bing": BING_OUT}[channel]
    v5_path = os.path.join(out_dir, "forecast_v5.csv")

    fallback = {
        "google": os.path.join(GOOGLE_OUT, "forecast_lgbm_test.csv"),
        "meta":   os.path.join(META_OUT,   "forecast_ensemble_v2.csv"),
        "bing":   os.path.join(BING_OUT,   "forecast_intermittent_ensemble.csv"),
    }[channel]

    if os.path.exists(v5_path):
        _log(f"  {channel}: using forecast_v5.csv (calibrated)")
        df = pd.read_csv(v5_path, parse_dates=["date"])
    elif os.path.exists(fallback):
        _log(f"  {channel}: v5 missing → fallback {os.path.basename(fallback)}")
        df = pd.read_csv(fallback, parse_dates=["date"])
    else:
        raise FileNotFoundError(f"No v5 or fallback forecast for {channel} ({v5_path})")

    # v5 files are already channel-level (one row/date); fallbacks may be per-type.
    if "campaign_type" in df.columns or df["date"].duplicated().any():
        df = _agg(v5_path if os.path.exists(v5_path) else fallback)

    return df.set_index("date").sort_index()


def _load_spend(channel: str) -> pd.Series:
    loaders = {"google": load_google, "meta": load_meta, "bing": load_bing}
    raw = loaders[channel]()
    return (raw[raw["date"] > VAL_END]
            .groupby("date")["spend"].sum()
            .sort_index())


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def run_coherent_forecast() -> dict:
    t0 = time.time()
    _log("=" * 68)
    _log("IMPROVEMENT 3 (v5) — Coherence + MC ROAS on calibrated forecasts")
    _log("  POINT forecast = honest sum-of-P50 ; MC used for intervals only")
    _log("=" * 68)

    channels = ["google", "meta", "bing"]
    ch_label = {"google": "Google", "meta": "Meta", "bing": "Bing"}

    # ── 1. Load channel forecasts & spend ──────────────────────────────────
    fc, spend = {}, {}
    for ch in channels:
        try:
            fc[ch]    = _load_fc(ch)
            spend[ch] = _load_spend(ch)
            _log(f"  {ch_label[ch]:<8} forecast: {len(fc[ch])} test days | "
                 f"spend: {spend[ch].sum():,.0f}")
        except FileNotFoundError as e:
            _log(f"  WARNING — {ch_label[ch]} forecast missing: {e}  → using zeros")
            fc[ch]    = pd.DataFrame({"actual":0,"p10":0,"p50":0,"p90":0}, index=pd.DatetimeIndex([]))
            spend[ch] = pd.Series(dtype=float)

    common = None
    for ch in channels:
        if len(fc[ch]) > 0:
            common = fc[ch].index if common is None else common.intersection(fc[ch].index)
    if common is None or len(common) == 0:
        _log("ERROR: no common test dates — run the channel v5 models first.")
        return {}

    _log(f"\n  Common window: {common[0].date()} → {common[-1].date()}  ({len(common)} days)")
    for ch in channels:
        fc[ch]    = fc[ch].reindex(common).fillna(0)
        spend[ch] = spend[ch].reindex(common).fillna(0)

    # ── 2. Monte-Carlo paths per channel (intervals only) ───────────────────
    _log(f"\n  Sampling {N_SAMPLES} paths per channel (intervals only) …")
    paths = {}
    for i, ch in enumerate(channels):
        f = fc[ch]
        paths[ch] = _sample_paths(f["p10"].values, f["p50"].values, f["p90"].values,
                                   n_samples=N_SAMPLES, seed=SEED + i * 7)
    paths["blended"] = sum(paths[ch] for ch in channels)

    # Honest daily point = sum-of-P50 (deterministic). Intervals = MC percentiles.
    blended_p50_daily = sum(fc[ch]["p50"].values for ch in channels)
    fc["blended"] = pd.DataFrame({
        "actual": sum(fc[ch]["actual"].values for ch in channels),
        "p10":    np.percentile(paths["blended"], 10, axis=0),
        "p50":    blended_p50_daily,                                   # honest sum-of-P50
        "p90":    np.percentile(paths["blended"], 90, axis=0),
    }, index=common)
    _log("  Blended computed: P50=sum-of-P50 (honest), P10/P90=MC joint.")

    # ── 3. Daily output tables ──────────────────────────────────────────────
    # blended daily — add spend + daily P50 ROAS
    blended_spend_daily = sum(spend[ch].reindex(common).fillna(0).values for ch in channels)
    blended_daily = fc["blended"].copy()
    blended_daily["spend"]    = blended_spend_daily
    blended_daily["roas_p50"] = np.where(
        blended_spend_daily > 0,
        blended_daily["p50"].values / blended_spend_daily, np.nan)
    blended_daily.reset_index().rename(columns={"index": "date"}).to_csv(
        os.path.join(OUT_DIR, "blended_daily.csv"), index=False)

    ch_daily = []
    for ch in channels:
        for i, dt in enumerate(common):
            sp    = float(spend[ch].reindex(common).fillna(0).iloc[i])
            p50_r = float(fc[ch]["p50"].iloc[i])
            ch_daily.append({
                "date":     dt, "channel": ch_label[ch],
                "actual":   float(fc[ch]["actual"].iloc[i]),
                "p10":      float(np.percentile(paths[ch][:, i], 10)),
                "p50":      p50_r,                                     # honest daily P50
                "p90":      float(np.percentile(paths[ch][:, i], 90)),
                "spend":    sp,
                "roas_p50": round(p50_r / sp, 4) if sp > 0 else None, # daily P50 ROAS
            })
    pd.DataFrame(ch_daily).to_csv(os.path.join(OUT_DIR, "channel_daily.csv"), index=False)

    # ── 4. 30/60/90-day aggregates ──────────────────────────────────────────
    all_keys = channels + ["blended"]
    rev_rows, roas_rows, contrib_rows = [], [], []

    # honest deterministic window P50 per channel (sum of daily P50)
    def _det_p50(key, n):
        if key == "blended":
            return float(sum(fc[ch]["p50"].values[:n].sum() for ch in channels))
        return float(fc[key]["p50"].values[:n].sum())

    for h in HORIZONS:
        n = min(h, len(common))

        # Revenue — P50 honest (sum-of-P50), P10/P90 from MC
        for key in all_keys:
            label = ch_label.get(key, "Blended")
            actual_r = float(
                sum(fc[ch]["actual"].values[:n].sum() for ch in channels)
                if key == "blended" else fc[key]["actual"].values[:n].sum())
            p50_r          = _det_p50(key, n)
            p10_r, p90_r   = _window_interval(paths[key], n)
            rev_rows.append({
                "channel": label, "horizon": f"{h}d",
                "actual_revenue": round(actual_r, 1),
                "p10_revenue":    round(p10_r, 1),
                "p50_revenue":    round(p50_r, 1),
                "p90_revenue":    round(p90_r, 1),
                "WAPE_pct":       round(abs(p50_r - actual_r) / max(actual_r, 1) * 100, 2),
            })

        # ROAS — central = sum-of-P50 revenue / spend ; tails from MC paths
        sp_blended = sum(spend[ch].values[:n].sum() for ch in channels)
        for key in all_keys:
            label   = ch_label.get(key, "Blended")
            sp_key  = (sp_blended if key == "blended"
                       else float(spend[key].values[:n].sum()))
            actual_r = float(
                sum(fc[ch]["actual"].values[:n].sum() for ch in channels)
                if key == "blended" else fc[key]["actual"].values[:n].sum())
            if sp_key > 0:
                win        = paths[key][:, :n].sum(axis=1)
                roas_paths = win / sp_key
                roas_rows.append({
                    "channel":      label, "horizon": f"{h}d",
                    "actual_spend": round(sp_key, 1),
                    "actual_ROAS":  round(actual_r / sp_key, 3),
                    "p10_ROAS":     round(float(np.percentile(roas_paths, 10)), 3),
                    "p50_ROAS":     round(_det_p50(key, n) / sp_key, 3),   # honest central
                    "p90_ROAS":     round(float(np.percentile(roas_paths, 90)), 3),
                })

        # Channel contribution % (honest sum-of-P50 basis)
        blend_p50_h = _det_p50("blended", n)
        for ch in channels:
            ch_p50_h = _det_p50(ch, n)
            contrib_rows.append({
                "horizon": f"{h}d", "channel": ch_label[ch],
                "p50_revenue": round(ch_p50_h, 1),
                "share_pct":   round(ch_p50_h / max(blend_p50_h, 1) * 100, 1),
            })

    pd.DataFrame(rev_rows).to_csv(   os.path.join(OUT_DIR, "aggregate_revenue.csv"),     index=False)
    pd.DataFrame(roas_rows).to_csv(  os.path.join(OUT_DIR, "aggregate_roas.csv"),         index=False)
    pd.DataFrame(contrib_rows).to_csv(os.path.join(OUT_DIR, "channel_contribution.csv"), index=False)

    summary = {"revenue": rev_rows, "roas": roas_rows, "contribution": contrib_rows}
    with open(os.path.join(OUT_DIR, "mc_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    # ── 5. Print summary ────────────────────────────────────────────────────
    _log(f"\n{'─'*68}")
    _log("REVENUE (P10 / P50=honest sum-of-P50 / P90) — 30/60/90-day windows")
    _log(f"  {'Channel':<10}{'Horizon':>7}{'Actual':>12}{'P10':>12}{'P50':>12}{'P90':>12}{'WAPE%':>8}")
    for r in rev_rows:
        _log(f"  {r['channel']:<10}{r['horizon']:>7}"
             f"{r['actual_revenue']:>12,.0f}{r['p10_revenue']:>12,.0f}"
             f"{r['p50_revenue']:>12,.0f}{r['p90_revenue']:>12,.0f}"
             f"{r['WAPE_pct']:>8.1f}%")

    _log(f"\n{'─'*68}")
    _log("ROAS (P10 / P50=honest / P90) — 30/60/90-day windows")
    _log(f"  {'Channel':<10}{'Horizon':>7}{'Actual':>9}{'P10':>8}{'P50':>8}{'P90':>8}")
    for r in roas_rows:
        _log(f"  {r['channel']:<10}{r['horizon']:>7}"
             f"{r['actual_ROAS']:>9.2f}×{r['p10_ROAS']:>8.2f}×"
             f"{r['p50_ROAS']:>8.2f}×{r['p90_ROAS']:>8.2f}×")

    _log(f"\n{'─'*68}")
    _log("CHANNEL REVENUE SHARE (honest sum-of-P50)")
    _log(f"  {'Channel':<10}{'Horizon':>7}{'P50 Rev':>12}{'Share':>8}")
    for r in contrib_rows:
        _log(f"  {r['channel']:<10}{r['horizon']:>7}{r['p50_revenue']:>12,.0f}{r['share_pct']:>8.1f}%")

    _log(f"\n  Outputs → {OUT_DIR}/")
    _log(f"  Total wall time: {(time.time()-t0)/60:.1f} min")
    return summary


if __name__ == "__main__":
    run_coherent_forecast()
