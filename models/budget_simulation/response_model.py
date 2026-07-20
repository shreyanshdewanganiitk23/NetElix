"""
Budget-Simulation Response Model — constrained boosters for counterfactual what-ifs
===================================================================================
DECOUPLED from the deployed forecaster (budgetresearch.md §8.2 Phase 1).

WHY A SEPARATE MODEL
--------------------
The budget simulation needs a spend→revenue curve that SATURATES (concave,
diminishing returns). Imposing that (monotone constraint + Hill S=1 saturation
feature) on the deployed v6 boosters slightly degrades their forecast accuracy —
and those boosters are already validated/deployed. So instead of contaminating the
forecaster, we train a SEPARATE set of quantile boosters here, used ONLY by
scenario_forecast.py. The deployed forecaster (models/{google,meta}/forecast_v6.py)
stays byte-for-byte unchanged.

WHAT DIFFERS FROM THE DEPLOYED MODEL
------------------------------------
1. Features: build_features(saturation=True) → per-channel normalized adstock +
   Hill S=1 `sat_spend` (concave, bounded in (0,1)).
2. Monotone(+1) constraint on {log_spend, log_adstock_spend, sat_spend} so revenue
   is non-decreasing in spend but the curve bends over — no increasing-returns
   artifact (the elasticity-1.58 problem).
3. Everything else is matched to the deployed model: same tuned hyperparameters
   (loaded from the deployed model's best_params_quantile.json when present), same
   train/val split, same campaign-type filter, same Meta lag365 drop.

FROZEN-K (per channel)
----------------------
K (Hill half-saturation) is fit from each channel's REAL data and saved alongside
that channel's boosters. scenario_forecast loads the SAME per-channel K, so the
curve responds correctly when spend is scaled (see saturation.py for the proof).
Per-channel files avoid Google/Meta K tables clobbering each other.

PREREQUISITE: the deployed baselines should have been `--tune`d once (for
best_params); falls back to sensible defaults otherwise.
RUN:  python -m models.budget_simulation.response_model
OUT:  models/budget_simulation/response_outputs/<channel>/xgb_p10|p50|p90.json
      models/budget_simulation/response_outputs/<channel>/saturation_K.json
"""
from __future__ import annotations
import json, os, sys, time
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from models.shared.features   import build_features, available_features
from models.shared.splits     import TRAIN_END, VAL_END
from models.shared.gpu        import get_xgb_device
from models.shared.saturation import fit_K_from_raw, save_K
from models.google.baseline   import load_google, OUT_DIR as G_OUT, REVENUE_TYPES as G_TYPES
from models.meta.baseline     import load_meta,   OUT_DIR as M_OUT

RESP_DIR = os.path.join(ROOT, "models", "budget_simulation", "response_outputs")

# Revenue must be non-decreasing in these spend features; sat_spend's concavity then
# makes the fitted response bend over instead of running away.
SPEND_MONO_FEATS = {"log_spend", "log_adstock_spend", "sat_spend"}

# Per-channel config — mirrors the deployed baselines so the ONLY differences are the
# saturation features + the monotonicity prior.
#   drop_feats: features removed from the RESPONSE model only (deployed forecaster keeps them).
#   k_scale:    Hill-K multiplier (<1 = more saturated; see saturation.fit_K_from_raw).
#
# Drop unbounded spend features AND all revenue-lag/rolling/EWM features from the
# RESPONSE model. Revenue lags carry the demand-spend confounding (historically high
# spend ↔ high demand → high lags), giving the model an increasing-returns path that
# bypasses sat_spend. With only sat_spend + seasonality + camp_type, revenue response
# can ONLY flow through the bounded, concave sat_spend — the model physically cannot
# produce increasing returns, and the curve is smoothly concave (no lag-driven kinks).
#
# Applied to BOTH channels: Google needed it to kill the elasticity-1.58 artifact;
# Meta needed it too — the Phase-2 validation harness (experiments/budget_validation)
# found Meta's curve, while not increasing-returns, had a non-concave kink near 1.0×
# from the retained lag features (marginal revenue dipped at 0.75→1.0× then rose again).
# Dropping the lags gives Meta the same clean, smoothly-concave power-law curve as Google.
_RESPONSE_DROP = [
    "log_spend", "log_adstock_spend",          # unbounded spend proxies
    "revenue_lag1", "revenue_lag7",             # revenue lags — demand confounding
    "revenue_lag14", "revenue_lag28", "revenue_lag365",
    "revenue_roll7_mean", "revenue_roll7_std",  # rolling stats — same confounding
    "revenue_roll28_mean", "revenue_roll90_mean",
    "revenue_ewm7", "revenue_ewm28",            # EWM — same confounding
    "roas_lag1",                                # ROAS lag — spend/revenue ratio, also confounded
]
CHANNELS = {
    "google": dict(load=load_google, types=G_TYPES,
                   drop_feats=_RESPONSE_DROP, k_scale=1.0,
                   params=os.path.join(G_OUT, "best_params_quantile.json"),
                   default=dict(eta=0.03, max_depth=4, min_child_weight=10,
                                subsample=0.8, colsample_bytree=0.75, alpha=0.1)),
    "meta":   dict(load=load_meta,   types=None,
                   drop_feats=_RESPONSE_DROP, k_scale=1.0,
                   params=os.path.join(M_OUT, "best_params_quantile.json"),
                   default=dict(eta=0.03, max_depth=5, min_child_weight=10,
                                subsample=0.8, colsample_bytree=0.75, alpha=0.1)),
}


def _log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _params(cfg: dict, device: str) -> dict:
    """Reuse the deployed model's tuned hyperparameters when available."""
    if os.path.exists(cfg["params"]):
        p = json.load(open(cfg["params"]))
        _log(f"  Using tuned hyperparameters from {os.path.relpath(cfg['params'], ROOT)}")
    else:
        p = dict(cfg["default"])
        p["lambda"] = 0.1
        _log("  best_params_quantile.json not found — using deployed-model defaults")
    p.update(device=device, tree_method="hist")
    return p


def train_channel(channel: str, device: str) -> None:
    import xgboost as xgb
    cfg = CHANNELS[channel]
    out_dir = os.path.join(RESP_DIR, channel)
    os.makedirs(out_dir, exist_ok=True)
    _log(f"── {channel.upper()} response model ──")

    raw = cfg["load"](); raw["date"] = pd.to_datetime(raw["date"])

    # Freeze per-channel K from REAL data, then build the saturating feature set with it.
    K = fit_K_from_raw(raw, scale=cfg.get("k_scale", 1.0))
    save_K(K, path=os.path.join(out_dir, "saturation_K.json"))
    _log(f"  Frozen K: {len(K)} keys (k_scale={cfg.get('k_scale', 1.0)}) "
         f"→ {os.path.relpath(out_dir, ROOT)}/saturation_K.json")

    feat, _ = build_features(raw, verbose=False, saturation=True, sat_K=K)
    feat["log_revenue"] = np.log1p(feat["revenue"])

    feats = [f for f in available_features(feat) if f not in cfg["drop_feats"]]
    assert "sat_spend" in feats, "sat_spend missing — saturation features not built"
    _log(f"  Dropped from response model: {cfg['drop_feats']}")

    type_mask = feat["campaign_type"].isin(cfg["types"]) if cfg["types"] else pd.Series(True, index=feat.index)
    tr = feat[(feat["date"] <= TRAIN_END) & type_mask]
    va = feat[(feat["date"] > TRAIN_END) & (feat["date"] <= VAL_END) & type_mask]
    _log(f"  Features: {len(feats)} (sat_spend incl.)  Train: {len(tr):,}  Val: {len(va):,}")

    mono = "(" + ",".join("1" if f in SPEND_MONO_FEATS else "0" for f in feats) + ")"
    base = _params(cfg, device)
    base["monotone_constraints"] = mono
    _log(f"  Monotone(+1) on {sorted(SPEND_MONO_FEATS & set(feats))}")

    dtr = xgb.DMatrix(tr[feats].astype(np.float32), label=tr["log_revenue"].astype(np.float32))
    dva = xgb.DMatrix(va[feats].astype(np.float32), label=va["log_revenue"].astype(np.float32))

    for q, lab in [(0.1, "p10"), (0.5, "p50"), (0.9, "p90")]:
        t0 = time.time()
        bst = xgb.train(
            {**base, "objective": "reg:quantileerror", "quantile_alpha": q},
            dtr, num_boost_round=600,
            evals=[(dva, "val")],
            callbacks=[xgb.callback.EarlyStopping(rounds=50, save_best=True, maximize=False)],
            verbose_eval=False,
        )
        bst.save_model(os.path.join(out_dir, f"xgb_{lab}.json"))
        _log(f"  {lab}: best_iter={bst.best_iteration}  ({time.time()-t0:.1f}s)  → xgb_{lab}.json")

    _log(f"  {channel} response model saved → {os.path.relpath(out_dir, ROOT)}/")


def main():
    _log("=" * 60)
    _log("BUDGET-SIM RESPONSE MODEL (decoupled, monotone + Hill S=1)")
    _log("=" * 60)
    device = get_xgb_device()
    for ch in ("google", "meta"):
        train_channel(ch, device)
    _log(f"\nDone. Boosters → {os.path.relpath(RESP_DIR, ROOT)}/<channel>/")
    _log("Next: python -m models.budget_simulation.scenario_forecast --sweep --quick --recompute-anchors")


if __name__ == "__main__":
    main()
