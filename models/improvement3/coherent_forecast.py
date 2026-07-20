"""
Improvement 3 — Hierarchical Coherence + Monte-Carlo ROAS Engine
================================================================
Loads the best-model test forecasts from all 3 channels and produces:

1. COHERENCE (bottom-up):
   Campaign-type → Channel via summation (Google: per-type → channel).
   Channel → Blended total via Monte-Carlo path summation so that the
   blended P10/P90 reflect *joint* uncertainty, not the nonsensical sum
   of independent interval bounds.

2. MONTE-CARLO ENGINE:
   Per channel per day, samples N_SAMPLES revenue paths from a log-normal
   distribution fitted to (P10, P50, P90):
       mu    = log(P50 + 1)
       sigma = (log(P90+1) − log(P10+1)) / (2 × 1.2816)
   Channels are summed path-by-path → blended distribution.
   Note: channels are treated as independent (conservative; true positive
   correlation would narrow blended intervals).

3. ROAS DISTRIBUTIONS:
   For each sampled revenue path, ROAS = Σrevenue / Σspend (actual test spend).
   Produces P10/P50/P90 of ROAS at channel + blended level.
   "Never divide point forecasts" — FP&A paper §7.1.

4. 30/60/90-DAY AGGREGATE TABLES:
   Sum each path over the window → P10/P50/P90 of window totals.
   Revenue AND ROAS at every level.

PREREQUISITES (run in order):
    python -m models.google.baseline --tune
    python -m models.meta.baseline --tune
    python -m models.meta.ensemble
    python -m models.bing.improved   (or just models.bing.baseline)

Run:
    python -m models.improvement3.coherent_forecast

Outputs (models/improvement3/outputs/):
    blended_daily.csv          — daily blended P10/P50/P90 + actual
    channel_daily.csv          — daily per-channel MC P10/P50/P90
    aggregate_revenue.csv      — 30/60/90d revenue per channel + blended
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

OUT_DIR   = os.path.join(ROOT, "models", "improvement3", "outputs")
N_SAMPLES = 2000
SEED      = 42
HORIZONS  = [30, 60, 90]

os.makedirs(OUT_DIR, exist_ok=True)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Monte-Carlo helpers
# ─────────────────────────────────────────────────────────────────────────────

def _sample_paths(p10: np.ndarray, p50: np.ndarray, p90: np.ndarray,
                  n_samples: int = N_SAMPLES, seed: int = SEED) -> np.ndarray:
    """
    Sample n_samples revenue paths from a log-normal distribution fitted to
    (P10, P50, P90). Returns shape (n_samples, n_days), clipped to ≥ 0.

    Degenerate cases (P10 = P90 = 0, i.e. model predicts zero) → all paths 0.
    """
    rng = np.random.RandomState(seed)
    p10 = np.maximum(p10, 0.0)
    p50 = np.maximum(p50, 0.0)
    p90 = np.maximum(p90, 0.0)

    mu    = np.log1p(p50)
    sigma = (np.log1p(p90) - np.log1p(p10)) / (2.0 * 1.2816)
    sigma = np.maximum(sigma, 1e-6)  # floor so degenerate days stay at P50

    z     = rng.randn(n_samples, len(p50))                     # (S, T)
    paths = np.expm1(mu[None, :] + sigma[None, :] * z).clip(0)
    return paths


def _window_quantiles(paths: np.ndarray, n: int) -> tuple:
    """Sum first n days of each path → (p10, p50, p90) of window totals."""
    win = paths[:, :n].sum(axis=1)
    return (float(np.percentile(win, 10)),
            float(np.percentile(win, 50)),
            float(np.percentile(win, 90)))


# ─────────────────────────────────────────────────────────────────────────────
# Data loaders
# ─────────────────────────────────────────────────────────────────────────────

def _load_fc(channel: str) -> pd.DataFrame:
    """
    Load the best-model test forecast for a channel.
    Priority order per channel:
      Google → forecast_lgbm_test.csv (per-type, aggregated here to channel)
      Meta   → forecast_ensemble.csv  (Improvement 2 ensemble)
               fallback: forecast_lgbm_test.csv
      Bing   → forecast_sba.csv       (CrostonSBA, best RMSSE)
               fallback: forecast_intermittent_ensemble.csv
    Returns: date-indexed DataFrame with columns actual, p10, p50, p90.
    """
    def _agg(path):
        d = pd.read_csv(path, parse_dates=["date"])
        return (d.groupby("date")
                 .agg(actual=("actual","sum"), p10=("p10","sum"),
                      p50=("p50","sum"), p90=("p90","sum"))
                 .reset_index())

    if channel == "google":
        df = _agg(os.path.join(GOOGLE_OUT, "forecast_lgbm_test.csv"))

    elif channel == "meta":
        ens = os.path.join(META_OUT, "forecast_ensemble.csv")
        baseline = os.path.join(META_OUT, "forecast_lgbm_test.csv")
        path = ens if os.path.exists(ens) else baseline
        df = pd.read_csv(path, parse_dates=["date"])
        if "campaign_type" in df.columns:
            df = _agg(path)

    elif channel == "bing":
        # Intermittent ensemble (Model A) is best: CRPS=42.3, Winkler=658
        # Tweedie failed (coverage=54%, interval_width=23 — way too narrow for Bing spikes)
        ens = os.path.join(BING_OUT, "forecast_intermittent_ensemble.csv")
        sba = os.path.join(BING_OUT, "forecast_sba.csv")
        path = ens if os.path.exists(ens) else sba
        _log(f"  Bing: using {os.path.basename(path)}")
        df = pd.read_csv(path, parse_dates=["date"])

    else:
        raise ValueError(channel)

    return df.set_index("date").sort_index()


def _load_spend(channel: str) -> pd.Series:
    """Actual daily spend in the test period for a channel."""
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
    _log("IMPROVEMENT 3 — Hierarchical Coherence + Monte-Carlo ROAS Engine")
    _log("=" * 68)

    channels   = ["google", "meta", "bing"]
    ch_label   = {"google": "Google", "meta": "Meta", "bing": "Bing"}

    # ── 1. Load channel forecasts & spend ──────────────────────────────────
    fc    = {}
    spend = {}
    for ch in channels:
        try:
            fc[ch]    = _load_fc(ch)
            spend[ch] = _load_spend(ch)
            _log(f"  {ch_label[ch]:<8} forecast: {len(fc[ch])} test days | "
                 f"spend: ₹{spend[ch].sum():,.0f}")
        except FileNotFoundError as e:
            _log(f"  WARNING — {ch_label[ch]} forecast missing: {e}  → using zeros")
            fc[ch]    = pd.DataFrame({"actual":0,"p10":0,"p50":0,"p90":0}, index=pd.DatetimeIndex([]))
            spend[ch] = pd.Series(dtype=float)

    # Common date range (intersection across channels with data)
    common = None
    for ch in channels:
        if len(fc[ch]) > 0:
            common = fc[ch].index if common is None else common.intersection(fc[ch].index)
    if common is None or len(common) == 0:
        _log("ERROR: no common test dates — check that baseline models have been run.")
        return {}

    _log(f"\n  Common window: {common[0].date()} → {common[-1].date()}  ({len(common)} days)")
    for ch in channels:
        fc[ch]    = fc[ch].reindex(common).fillna(0)
        spend[ch] = spend[ch].reindex(common).fillna(0)

    # ── 2. Monte-Carlo paths per channel ────────────────────────────────────
    _log(f"\n  Sampling {N_SAMPLES} paths per channel …")
    paths = {}
    for i, ch in enumerate(channels):
        f = fc[ch]
        paths[ch] = _sample_paths(f["p10"].values, f["p50"].values, f["p90"].values,
                                   n_samples=N_SAMPLES, seed=SEED + i * 7)
        _log(f"  {ch_label[ch]:<8} paths: mean P50={f['p50'].mean():.1f}  "
             f"sigma_mean={paths[ch].std(axis=0).mean():.1f}")

    # Bottom-up coherence: blended = sum of channel paths (path-by-path)
    paths["blended"] = sum(paths[ch] for ch in channels)
    fc["blended"]    = pd.DataFrame({
        "actual": sum(fc[ch]["actual"].values for ch in channels),
        "p10":    np.percentile(paths["blended"], 10, axis=0),
        "p50":    np.percentile(paths["blended"], 50, axis=0),
        "p90":    np.percentile(paths["blended"], 90, axis=0),
    }, index=common)
    _log("  Blended paths computed (bottom-up coherence).")

    # ── 3. Daily output tables ──────────────────────────────────────────────
    fc["blended"].reset_index().rename(columns={"index":"date"}).to_csv(
        os.path.join(OUT_DIR, "blended_daily.csv"), index=False)

    ch_daily = []
    for ch in channels:
        for i, dt in enumerate(common):
            ch_daily.append({
                "date":    dt, "channel": ch_label[ch],
                "actual":  float(fc[ch]["actual"].iloc[i]),
                "p10":     float(np.percentile(paths[ch][:, i], 10)),
                "p50":     float(np.percentile(paths[ch][:, i], 50)),
                "p90":     float(np.percentile(paths[ch][:, i], 90)),
            })
    pd.DataFrame(ch_daily).to_csv(os.path.join(OUT_DIR, "channel_daily.csv"), index=False)

    # ── 4. 30/60/90-day revenue aggregates ─────────────────────────────────
    all_keys = channels + ["blended"]
    rev_rows, roas_rows, contrib_rows = [], [], []

    for h in HORIZONS:
        n = min(h, len(common))

        # Revenue
        for key in all_keys:
            label = ch_label.get(key, "Blended")
            actual_r = float(
                sum(fc[ch]["actual"].values[:n].sum() for ch in channels)
                if key == "blended" else fc[key]["actual"].values[:n].sum())
            p10_r, p50_r, p90_r = _window_quantiles(paths[key], n)
            rev_rows.append({
                "channel": label, "horizon": f"{h}d",
                "actual_revenue": round(actual_r, 1),
                "p10_revenue":    round(p10_r, 1),
                "p50_revenue":    round(p50_r, 1),
                "p90_revenue":    round(p90_r, 1),
                "WAPE_pct":       round(abs(p50_r - actual_r) / max(actual_r, 1) * 100, 2),
            })

        # ROAS — revenue_path / actual_spend (scalar per window)
        sp_blended = sum(spend[ch].values[:n].sum() for ch in channels)
        for key in all_keys:
            label   = ch_label.get(key, "Blended")
            sp_key  = (sp_blended if key == "blended"
                       else float(spend[key].values[:n].sum()))
            actual_r = float(
                sum(fc[ch]["actual"].values[:n].sum() for ch in channels)
                if key == "blended" else fc[key]["actual"].values[:n].sum())
            if sp_key > 0:
                win = paths[key][:, :n].sum(axis=1)
                roas_paths = win / sp_key
                roas_rows.append({
                    "channel":     label, "horizon": f"{h}d",
                    "actual_spend": round(sp_key, 1),
                    "actual_ROAS":  round(actual_r / sp_key, 3),
                    "p10_ROAS":     round(float(np.percentile(roas_paths, 10)), 3),
                    "p50_ROAS":     round(float(np.percentile(roas_paths, 50)), 3),
                    "p90_ROAS":     round(float(np.percentile(roas_paths, 90)), 3),
                })

        # Channel revenue contribution %
        blend_p50_h = sum(
            float(np.percentile(paths[ch][:, :n].sum(axis=1), 50))
            for ch in channels)
        for ch in channels:
            ch_p50_h = float(np.percentile(paths[ch][:, :n].sum(axis=1), 50))
            contrib_rows.append({
                "horizon": f"{h}d", "channel": ch_label[ch],
                "p50_revenue": round(ch_p50_h, 1),
                "share_pct":   round(ch_p50_h / max(blend_p50_h, 1) * 100, 1),
            })

    rev_df    = pd.DataFrame(rev_rows)
    roas_df   = pd.DataFrame(roas_rows)
    contrib_df = pd.DataFrame(contrib_rows)
    rev_df.to_csv(   os.path.join(OUT_DIR, "aggregate_revenue.csv"),     index=False)
    roas_df.to_csv(  os.path.join(OUT_DIR, "aggregate_roas.csv"),         index=False)
    contrib_df.to_csv(os.path.join(OUT_DIR, "channel_contribution.csv"), index=False)

    summary = {"revenue": rev_rows, "roas": roas_rows, "contribution": contrib_rows}
    with open(os.path.join(OUT_DIR, "mc_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    # ── 5. Print summary ────────────────────────────────────────────────────
    _log(f"\n{'─'*68}")
    _log("REVENUE (P10 / P50 / P90) — 30/60/90-day windows")
    _log(f"  {'Channel':<10}{'Horizon':>7}{'Actual':>12}{'P10':>12}{'P50':>12}{'P90':>12}{'WAPE%':>8}")
    for r in rev_rows:
        _log(f"  {r['channel']:<10}{r['horizon']:>7}"
             f"{r['actual_revenue']:>12,.0f}{r['p10_revenue']:>12,.0f}"
             f"{r['p50_revenue']:>12,.0f}{r['p90_revenue']:>12,.0f}"
             f"{r['WAPE_pct']:>8.1f}%")

    _log(f"\n{'─'*68}")
    _log("ROAS (P10 / P50 / P90) — 30/60/90-day windows")
    _log(f"  {'Channel':<10}{'Horizon':>7}{'Actual':>9}{'P10':>8}{'P50':>8}{'P90':>8}")
    for r in roas_df.to_dict("records"):
        _log(f"  {r['channel']:<10}{r['horizon']:>7}"
             f"{r['actual_ROAS']:>9.2f}×{r['p10_ROAS']:>8.2f}×"
             f"{r['p50_ROAS']:>8.2f}×{r['p90_ROAS']:>8.2f}×")

    _log(f"\n{'─'*68}")
    _log("CHANNEL REVENUE SHARE (P50-based)")
    _log(f"  {'Channel':<10}{'Horizon':>7}{'P50 Rev':>12}{'Share':>8}")
    for r in contrib_rows:
        _log(f"  {r['channel']:<10}{r['horizon']:>7}{r['p50_revenue']:>12,.0f}{r['share_pct']:>8.1f}%")

    _log(f"\n  Outputs → {OUT_DIR}/")
    _log(f"  Total wall time: {(time.time()-t0)/60:.1f} min")
    return summary


if __name__ == "__main__":
    run_coherent_forecast()
