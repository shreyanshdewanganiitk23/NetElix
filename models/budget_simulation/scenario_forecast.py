"""
Budget Simulation — Scenario Revenue & ROAS Forecasting
=======================================================
Given per-channel spend multipliers, re-runs recursive inference with modified spend
values and outputs P10/P50/P90 revenue + ROAS at 30/60/90d windows.

DECOUPLED RESPONSE MODEL (budgetresearch.md §8.2 Phase 1):
  The sim uses the SEPARATE, constrained response-model boosters
  (models/budget_simulation/response_outputs/<channel>/, trained by response_model.py),
  NOT the deployed forecaster's. Those use a concave Hill S=1 `sat_spend` feature +
  a monotone constraint, so the spend→revenue curve saturates instead of producing
  the increasing-returns artifact — while the deployed v6 forecaster stays untouched.

How it works (covariate sensitivity):
  spend is a known-future feature (log_spend, log_adstock_spend, sat_spend,
  budget_utilization). Scaling future spend by M shifts those features, which
  propagates through the recursive loop into revenue predictions. No retraining at
  sim time — uses the saved response-model boosters with their frozen per-channel K.

Bounds: [0.5×, 2.0×] baseline spend — tree models do not extrapolate reliably
  outside the training distribution. A warning is printed for out-of-bound inputs.

Bing note: Bing uses an ETS ensemble (no spend as a feature), so its simulation
  uses a linear elasticity approximation (spend ×M → revenue ×M). Bing is 0.3%
  of blended revenue, so this has negligible impact on the blended output.

Calibration anchor: the counterfactual loop drops the v6 calibration layers
  (they need observed actuals, which a scenario lacks), so the raw recursive level
  under-shoots the production forecast. A one-time per-channel scalar
  (anchor = Σ v6_p50 / Σ scenario@1.0×_p50, cached to anchors.json) re-levels every
  scenario so 1.0× reproduces the headline v6/v5 forecast exactly. The response-curve
  SHAPE (% deltas) is unchanged. Disable with --no-anchor; refresh with
  --recompute-anchors.

Usage:
    # Baseline (all channels at 1.0×)
    python -m models.budget_simulation.scenario_forecast

    # Custom spend multipliers
    python -m models.budget_simulation.scenario_forecast --google 1.2 --meta 0.8

    # Response curve sweep (one channel at a time, others fixed at 1.0×)
    python -m models.budget_simulation.scenario_forecast --sweep

    # Custom scenario + sweep
    python -m models.budget_simulation.scenario_forecast --google 1.2 --sweep

Outputs (models/budget_simulation/outputs/):
    scenario_<label>.csv    — daily P10/P50/P90 revenue per channel + blended
    scenario_summary.csv    — 30/60/90d revenue + ROAS for baseline vs scenario
    response_curve.csv      — sweep results: spend_mult → 90d P50 revenue per channel
"""
from __future__ import annotations
import argparse, os, sys, time, json
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from models.shared.features    import build_features, available_features
from models.shared.splits      import VAL_END
from models.shared.gpu         import get_xgb_device
from models.shared.saturation  import load_K
from models.google.baseline    import load_google, OUT_DIR as G_OUT, REVENUE_TYPES as G_TYPES
from models.meta.baseline      import load_meta,   OUT_DIR as M_OUT
from models.bing.baseline      import load_bing,   OUT_DIR as B_OUT

# Decoupled response model (constrained, saturating) — trained by response_model.py.
# The budget sim uses THESE boosters, NOT the deployed forecaster's, so the spend→
# revenue curve saturates while the deployed forecast stays untouched. Anchoring still
# reconciles the 1.0× level to the deployed v6 headline (forecast_v6.csv in G_OUT/M_OUT).
RESP_DIR    = os.path.join(ROOT, "models", "budget_simulation", "response_outputs")
OUT_DIR     = os.path.join(ROOT, "models", "budget_simulation", "outputs")
HORIZONS    = [30, 60, 90]
SWEEP_MULTS = [0.50, 0.65, 0.75, 0.85, 1.00, 1.15, 1.25, 1.50, 2.00]
SWEEP_QUICK = [0.50, 0.75, 1.00, 1.50, 2.00]   # --quick: 5 points, fewer feature rebuilds
MULT_BOUND  = (0.50, 2.00)
ANCHOR_FILE = os.path.join(OUT_DIR, "anchors.json")

# Detect GPU once at import — all XGBoost DMatrix predict calls use this device
_DEVICE = get_xgb_device()

os.makedirs(OUT_DIR, exist_ok=True)


def _log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _check_bound(mult, channel):
    lo, hi = MULT_BOUND
    if not (lo <= mult <= hi):
        print(f"  WARNING: {channel} multiplier {mult:.2f}× is outside safe range "
              f"[{lo:.2f}, {hi:.2f}] — tree models do not extrapolate reliably.")


def _load_bst(out_dir):
    import xgboost as xgb
    bst = {}
    for q in ("p10", "p50", "p90"):
        b = xgb.Booster()
        b.load_model(os.path.join(out_dir, f"xgb_{q}.json"))
        b.set_param({"device": _DEVICE})   # move inference to GPU if available
        bst[q] = b
    return bst


def _predict(bst, rows, feats):
    import xgboost as xgb
    dm = xgb.DMatrix(rows[feats].astype(np.float32), nthread=-1)
    return {q: np.expm1(bst[q].predict(dm)).clip(0) for q in ("p10", "p50", "p90")}


# ─────────────────────────────────────────────────────────────────────────────
# Channel recursive runners
# ─────────────────────────────────────────────────────────────────────────────

def _recursive(raw, bst, feats, spend_mult, types_filter, sat_K):
    """
    Shared recursive multi-step inference with future spend scaled by spend_mult.
    types_filter: list of campaign_types to include, or None for all.
    sat_K:        the response model's frozen per-channel Hill K (saturation=True).
    Returns a date-indexed DataFrame with columns p10, p50, p90, spend.
    No in-loop bias correction — revenue is not observable in a counterfactual
    scenario; the raw model response to spend change is the signal of interest.
    """
    work = raw.copy().sort_values(["campaign_id", "date"]).reset_index(drop=True)
    future = work["date"] > VAL_END
    work.loc[future, "spend"]   = work.loc[future, "spend"]  * spend_mult
    work.loc[future, "budget"]  = work.loc[future, "budget"] * spend_mult
    work.loc[future, "revenue"] = 0.0

    test_dates = sorted(raw.loc[raw["date"] > VAL_END, "date"].unique())

    def _idx(d):
        mask = work["date"] == d
        if types_filter:
            mask &= work["campaign_type"].isin(types_filter)
        return work.index[mask]

    by_date = {d: _idx(d) for d in test_dates}

    for d in test_dates:
        feat_d, _ = build_features(work, verbose=False, saturation=True, sat_K=sat_K)
        p50_pred  = _predict(bst, feat_d.loc[by_date[d]], feats)["p50"]
        work.loc[by_date[d], "revenue"] = p50_pred

    feat_fin, _ = build_features(work, verbose=False, saturation=True, sat_K=sat_K)
    te = feat_fin[feat_fin["date"] > VAL_END].copy()
    if types_filter:
        te = te[te["campaign_type"].isin(types_filter)]

    pr = _predict(bst, te, feats)
    te["p10"], te["p50"], te["p90"] = pr["p10"], pr["p50"], pr["p90"]

    ch = (te.groupby("date")
            .agg(p10=("p10", "sum"), p50=("p50", "sum"), p90=("p90", "sum"))
            .sort_index())

    sp_mask = future.values
    if types_filter:
        sp_mask = sp_mask & work["campaign_type"].isin(types_filter).values
    ch["spend"] = (work.loc[sp_mask]
                   .groupby("date")["spend"].sum()
                   .reindex(ch.index).fillna(0).values)
    return ch


def _resp_dir(channel: str) -> str:
    """Path to a channel's response-model artifacts; errors clearly if not trained yet."""
    d = os.path.join(RESP_DIR, channel)
    if not os.path.exists(os.path.join(d, "xgb_p50.json")):
        raise FileNotFoundError(
            f"Response model for '{channel}' not found in {d}. "
            f"Run `python -m models.budget_simulation.response_model` first.")
    return d


def _load_sat_K(channel: str) -> dict:
    K = load_K(os.path.join(_resp_dir(channel), "saturation_K.json"))
    if K is None:
        raise FileNotFoundError(f"saturation_K.json missing for '{channel}' — retrain response_model.")
    return K


def _run_google(spend_mult: float) -> pd.DataFrame:
    _check_bound(spend_mult, "Google")
    raw  = load_google(); raw["date"] = pd.to_datetime(raw["date"])
    d    = _resp_dir("google")
    bst  = _load_bst(d)
    K    = _load_sat_K("google")
    feat, _ = build_features(raw, verbose=False, saturation=True, sat_K=K)
    feats = list(bst["p50"].feature_names)   # exact response-model feature set/order
    return _recursive(raw, bst, feats, spend_mult, G_TYPES, K)


def _run_meta(spend_mult: float) -> pd.DataFrame:
    _check_bound(spend_mult, "Meta")
    raw  = load_meta(); raw["date"] = pd.to_datetime(raw["date"])
    d    = _resp_dir("meta")
    bst  = _load_bst(d)
    K    = _load_sat_K("meta")
    feats = list(bst["p50"].feature_names)   # Meta drops lag365 — use booster's own list
    return _recursive(raw, bst, feats, spend_mult, None, K)


def _run_bing(spend_mult: float) -> pd.DataFrame:
    """
    Bing uses an ETS ensemble (no spend feature) — linear elasticity approximation.
    Revenue scaled proportionally to spend. Spend loaded from raw data.
    """
    _check_bound(spend_mult, "Bing")
    fc = pd.read_csv(os.path.join(B_OUT, "forecast_v5.csv"), parse_dates=["date"])
    fc = fc.set_index("date").sort_index()

    raw = load_bing(); raw["date"] = pd.to_datetime(raw["date"])
    sp  = (raw[raw["date"] > VAL_END]
           .groupby("date")["spend"].sum()
           .reindex(fc.index).fillna(0))

    out = pd.DataFrame({
        "p10":   (fc["p10"]  * spend_mult).clip(0),
        "p50":   (fc["p50"]  * spend_mult).clip(0),
        "p90":   (fc["p90"]  * spend_mult).clip(0),
        "spend": sp * spend_mult,
    })
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Calibration anchor — reconcile scenario@1.0× to the v6/v5 production forecast
# ─────────────────────────────────────────────────────────────────────────────
# The scenario loop intentionally DROPS the v6 calibration layers (Google online
# bias-correction, Meta in-loop multiplicative correction) — they need observed
# actuals, which a counterfactual does not have. As a result the raw recursive
# level under-shoots the production forecast (e.g. Google 90d 556K vs v6 931K).
# We fix the LEVEL (not the shape) with a single per-channel scalar:
#     anchor_ch = Σ p50(v6/v5 forecast)  /  Σ p50(scenario @ 1.0×)
# applied to P10/P50/P90 of EVERY scenario for that channel. At 1.0× the scenario
# then reproduces the headline forecast exactly (window level); the response-curve
# SHAPE (the % deltas, which are already correct) is preserved. spend is the known
# input and is never scaled, so ROAS = anchored_revenue / spend also reconciles.

def _v6_window_p50(channel: str) -> float:
    """Total P50 revenue from the production v6 (Google/Meta) or v5 (Bing) forecast."""
    path = {"google": os.path.join(G_OUT, "forecast_v6.csv"),
            "meta":   os.path.join(M_OUT, "forecast_v6.csv"),
            "bing":   os.path.join(B_OUT, "forecast_v5.csv")}[channel]
    return float(pd.read_csv(path)["p50"].sum())


def _compute_anchors(force: bool = False) -> dict:
    """Per-channel level scalar (scenario@1.0× → production forecast). Cached to
    anchors.json — the recursive loop is deterministic, so caching is exact."""
    if os.path.exists(ANCHOR_FILE) and not force:
        a = json.load(open(ANCHOR_FILE))
        _log(f"Loaded calibration anchors: "
             + "  ".join(f"{k}={v:.3f}" for k, v in a.items()))
        return a

    _log("Computing calibration anchors (one-time: scenario@1.0× vs v6/v5 forecast)…")
    anchors = {}
    for ch, runner in [("google", _run_google), ("meta", _run_meta), ("bing", _run_bing)]:
        scen_p50 = float(runner(1.0)["p50"].sum())
        v6_p50   = _v6_window_p50(ch)
        anchors[ch] = (v6_p50 / scen_p50) if scen_p50 > 0 else 1.0
        _log(f"  {ch:<7}: v6={v6_p50:>11,.0f}  scenario@1.0×={scen_p50:>11,.0f}  "
             f"anchor={anchors[ch]:.4f}")
    json.dump(anchors, open(ANCHOR_FILE, "w"), indent=2)
    _log(f"  Anchors saved → {ANCHOR_FILE}")
    return anchors


# ─────────────────────────────────────────────────────────────────────────────
# Scenario runner
# ─────────────────────────────────────────────────────────────────────────────

def run_scenario(google_mult: float = 1.0,
                 meta_mult:   float = 1.0,
                 bing_mult:   float = 1.0,
                 label: str = "scenario",
                 anchors: dict | None = None) -> dict:
    """
    Run a spend scenario across all channels and return window-level results.
    Returns dict with keys: daily (df), windows (list of dicts).
    anchors: per-channel level scalars (see _compute_anchors); if None, no
    reconciliation is applied (raw recursive levels).
    """
    t0 = time.time()
    _log(f"[{label}] Google×{google_mult:.2f}  Meta×{meta_mult:.2f}  Bing×{bing_mult:.2f}")

    g = _run_google(google_mult)
    _log(f"  Google done ({time.time()-t0:.0f}s)")
    m = _run_meta(meta_mult)
    _log(f"  Meta done ({time.time()-t0:.0f}s)")
    b = _run_bing(bing_mult)
    _log(f"  Bing done ({time.time()-t0:.0f}s)")

    # Apply calibration anchor to revenue quantiles (level reconciliation; not spend)
    if anchors:
        for ch_df, key in [(g, "google"), (m, "meta"), (b, "bing")]:
            f = anchors.get(key, 1.0)
            for col in ("p10", "p50", "p90"):
                ch_df[col] = ch_df[col] * f

    common = g.index.intersection(m.index).intersection(b.index)
    g, m, b = g.reindex(common).fillna(0), m.reindex(common).fillna(0), b.reindex(common).fillna(0)

    blended = pd.DataFrame({
        "p10":   g["p10"]   + m["p10"]   + b["p10"],
        "p50":   g["p50"]   + m["p50"]   + b["p50"],
        "p90":   g["p90"]   + m["p90"]   + b["p90"],
        "spend": g["spend"] + m["spend"] + b["spend"],
    }, index=common)

    # Save daily output
    daily_rows = []
    for ch_label, ch_df in [("Google", g), ("Meta", m), ("Bing", b), ("Blended", blended)]:
        for dt in common:
            r = ch_df.loc[dt]
            daily_rows.append({"date": dt, "channel": ch_label, "scenario": label,
                                "google_mult": google_mult, "meta_mult": meta_mult, "bing_mult": bing_mult,
                                "p10": round(float(r["p10"]), 2), "p50": round(float(r["p50"]), 2),
                                "p90": round(float(r["p90"]), 2), "spend": round(float(r["spend"]), 2)})
    daily_df = pd.DataFrame(daily_rows)
    daily_df.to_csv(os.path.join(OUT_DIR, f"scenario_{label}.csv"), index=False)

    # Window summaries
    ch_map = {"Google": g, "Meta": m, "Bing": b, "Blended": blended}
    windows = []
    for h in HORIZONS:
        n = min(h, len(common))
        for ch_label, ch_df in ch_map.items():
            p50_rev = float(ch_df["p50"].values[:n].sum())
            p10_rev = float(ch_df["p10"].values[:n].sum())
            p90_rev = float(ch_df["p90"].values[:n].sum())
            sp      = float(ch_df["spend"].values[:n].sum())
            windows.append({
                "scenario": label,
                "channel":  ch_label,
                "horizon":  f"{h}d",
                "google_mult": google_mult, "meta_mult": meta_mult, "bing_mult": bing_mult,
                "spend":    round(sp, 0),
                "p10_rev":  round(p10_rev, 0),
                "p50_rev":  round(p50_rev, 0),
                "p90_rev":  round(p90_rev, 0),
                "p50_roas": round(p50_rev / sp, 3) if sp > 0 else None,
            })

    _log(f"  [{label}] complete in {time.time()-t0:.0f}s")
    return {"daily": daily_df, "windows": windows}


# ─────────────────────────────────────────────────────────────────────────────
# Response curve sweep
# ─────────────────────────────────────────────────────────────────────────────

def run_sweep(google_base: float = 1.0,
              meta_base:   float = 1.0,
              bing_base:   float = 1.0,
              quick: bool = False,
              anchors: dict | None = None) -> pd.DataFrame:
    """
    For each channel independently, sweep spend from 0.5× to 2.0× (others fixed at base).
    Returns a DataFrame: channel, spend_mult, p50_rev_30d/60d/90d, p50_roas_90d, spend_90d.
    """
    mults = SWEEP_QUICK if quick else SWEEP_MULTS
    _log(f"Running response curve sweep ({len(mults)} points × 3 channels = {len(mults)*3} runs) …")
    rows = []
    for sweep_ch, base_mults in [
        ("google", (None, meta_base, bing_base)),
        ("meta",   (google_base, None, bing_base)),
        ("bing",   (google_base, meta_base, None)),
    ]:
        _log(f"  Sweeping {sweep_ch} ({len(mults)} points) …")
        for mult in mults:
            gm = mult if sweep_ch == "google" else base_mults[0]
            mm = mult if sweep_ch == "meta"   else base_mults[1]
            bm = mult if sweep_ch == "bing"   else base_mults[2]
            res = run_scenario(gm, mm, bm, label=f"sweep_{sweep_ch}_{mult:.2f}", anchors=anchors)
            for w in res["windows"]:
                if w["channel"] == sweep_ch.capitalize() or \
                   (sweep_ch == "meta" and w["channel"] == "Meta"):
                    rows.append({
                        "sweep_channel": sweep_ch,
                        "spend_mult": mult,
                        "horizon": w["horizon"],
                        "spend": w["spend"],
                        "p50_revenue": w["p50_rev"],
                        "p50_roas": w["p50_roas"],
                    })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "response_curve.csv"), index=False)
    _log(f"  Sweep saved → {OUT_DIR}/response_curve.csv")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Print helpers
# ─────────────────────────────────────────────────────────────────────────────

def _print_scenario(windows: list, label: str):
    print(f"\n{'='*72}")
    print(f"  SCENARIO: {label}")
    print(f"{'='*72}")
    print(f"  {'Channel':<10} {'Horizon':>7} {'Spend':>10} {'P10 Rev':>12} {'P50 Rev':>12} {'P90 Rev':>12} {'P50 ROAS':>10}")
    print(f"  {'-'*70}")
    for w in windows:
        roas_str = f"{w['p50_roas']:.2f}×" if w["p50_roas"] else "  n/a"
        print(f"  {w['channel']:<10} {w['horizon']:>7} {w['spend']:>10,.0f} "
              f"{w['p10_rev']:>12,.0f} {w['p50_rev']:>12,.0f} {w['p90_rev']:>12,.0f} {roas_str:>10}")


def _print_comparison(base_windows: list, scen_windows: list, scen_label: str):
    base_map = {(w["channel"], w["horizon"]): w for w in base_windows}
    print(f"\n{'='*72}")
    print(f"  COMPARISON: Baseline vs {scen_label}")
    print(f"{'='*72}")
    print(f"  {'Channel':<10} {'Hor':>5} {'Base P50':>12} {'Scen P50':>12} {'Δ Rev':>10} {'Δ%':>7} {'Scen ROAS':>11}")
    print(f"  {'-'*70}")
    for w in scen_windows:
        key = (w["channel"], w["horizon"])
        if key not in base_map: continue
        b   = base_map[key]
        rev_delta = w["p50_rev"] - b["p50_rev"]
        rev_pct   = rev_delta / max(b["p50_rev"], 1) * 100
        roas_str  = f"{w['p50_roas']:.2f}×" if w["p50_roas"] else "   n/a"
        print(f"  {w['channel']:<10} {w['horizon']:>5} {b['p50_rev']:>12,.0f} "
              f"{w['p50_rev']:>12,.0f} {rev_delta:>+10,.0f} {rev_pct:>+7.1f}% {roas_str:>11}")


def _print_sweep(df: pd.DataFrame):
    print(f"\n{'='*72}")
    print("  RESPONSE CURVE — 90d P50 Revenue at different spend levels")
    print(f"{'='*72}")
    for ch in df["sweep_channel"].unique():
        sub = df[(df["sweep_channel"] == ch) & (df["horizon"] == "90d")]
        if sub.empty: continue
        baseline_rev = sub.loc[sub["spend_mult"] == 1.0, "p50_revenue"].values
        if len(baseline_rev) == 0: continue
        base = baseline_rev[0]
        print(f"\n  {ch.upper()}")
        print(f"  {'Spend Mult':>12} {'P50 Rev (90d)':>16} {'vs Baseline':>14} {'P50 ROAS':>12}")
        for _, r in sub.sort_values("spend_mult").iterrows():
            delta = r["p50_revenue"] - base
            pct   = delta / max(base, 1) * 100
            roas  = f"{r['p50_roas']:.2f}×" if r["p50_roas"] else "  n/a"
            print(f"  {r['spend_mult']:>12.2f}× {r['p50_revenue']:>16,.0f} {delta:>+10,.0f} ({pct:>+5.1f}%) {roas:>12}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Budget scenario & response curve forecasting")
    ap.add_argument("--google", type=float, default=1.0, help="Google spend multiplier (default 1.0)")
    ap.add_argument("--meta",   type=float, default=1.0, help="Meta spend multiplier (default 1.0)")
    ap.add_argument("--bing",   type=float, default=1.0, help="Bing spend multiplier (default 1.0)")
    ap.add_argument("--sweep",  action="store_true", help="Run response curve sweep per channel")
    ap.add_argument("--quick",  action="store_true", help="Sweep 5 points instead of 9 (faster demo)")
    ap.add_argument("--recompute-anchors", action="store_true",
                    help="Recompute calibration anchors (else load cached anchors.json)")
    ap.add_argument("--no-anchor", action="store_true",
                    help="Disable level reconciliation (raw recursive levels)")
    args = ap.parse_args()

    run_custom = not (args.google == 1.0 and args.meta == 1.0 and args.bing == 1.0)

    # Calibration anchors — reconcile scenario@1.0× to the v6/v5 production forecast
    anchors = None if args.no_anchor else _compute_anchors(force=args.recompute_anchors)

    # Always run baseline for comparison
    base_res = run_scenario(1.0, 1.0, 1.0, label="baseline", anchors=anchors)
    _print_scenario(base_res["windows"], "BASELINE (1.0× all channels)"
                    + ("" if anchors else "  [RAW — no anchor]"))

    # Save baseline summary
    pd.DataFrame(base_res["windows"]).to_csv(
        os.path.join(OUT_DIR, "scenario_summary.csv"), index=False)

    # Custom scenario (if not all 1.0×)
    if run_custom:
        label = f"G{args.google:.2f}_M{args.meta:.2f}_B{args.bing:.2f}"
        scen_res = run_scenario(args.google, args.meta, args.bing, label=label, anchors=anchors)
        _print_comparison(base_res["windows"], scen_res["windows"], label)
        # Append to summary CSV
        summary = pd.concat([
            pd.DataFrame(base_res["windows"]),
            pd.DataFrame(scen_res["windows"])
        ])
        summary.to_csv(os.path.join(OUT_DIR, "scenario_summary.csv"), index=False)

    # Sweep
    if args.sweep:
        sweep_df = run_sweep(args.google, args.meta, args.bing, quick=args.quick, anchors=anchors)
        _print_sweep(sweep_df)

    _log(f"All outputs → {OUT_DIR}/")
