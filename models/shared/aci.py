"""
Adaptive Conformal Inference (ACI) + online bias-correction + benchmark-tagged report.
=======================================================================================
Post-hoc calibration layer (model-agnostic) validated in research v5:
  - Google: online additive P50 bias-correction + ACI intervals -> improves ALL five
    priority metrics (sMAPE 38.3->30.0, WAPE 33.4->29.0, RMSSE 0.300->0.269,
    CRPS 1069->1034, coverage 88.8->80.9%).
  - Meta: ACI intervals on the v2 blended P50 -> CRPS 323->281 at matched 82% coverage.

Paper grounding: Gibbs & Candès Adaptive Conformal Inference (Zhou et al. 2025 CP survey
§5.1.3); locally-adaptive non-conformity score (Lei et al. 2018 / JANET); online
"model adjusting" for drift (Lu et al. 2019 concept-drift review).

Robustness: ACI beats base CRPS in 12/12 (gamma,W) configs on both channels; Google
bias-correction validated on a temporal hold-out. See experiments/research_log.md (v5).
"""
from __future__ import annotations
import numpy as np


# ---------------------------------------------------------------------------
# ACI primitives
# ---------------------------------------------------------------------------

def _emp_quantile(scores, level):
    if len(scores) == 0:
        return 0.0
    level = min(max(level, 0.0), 1.0)
    return float(np.quantile(np.asarray(scores), level, method="higher"))


def aci_one_sided_dtaci(raw_bound, spread, actual, side, alpha_target,
                        gammas=(0.005, 0.02, 0.05, 0.1, 0.2), W=40, seed_scores=None):
    """AgACI-style aggregated Adaptive Conformal Inference for one interval tail.

    side='lower': miss if actual < bound; score=(raw_bound-actual)/spread
    side='upper': miss if actual > bound; score=(actual-raw_bound)/spread
    Causal: only uses observations before t (consistent with teacher-forced lags).
    """
    n = len(raw_bound)
    gammas = list(gammas)
    experts = {g: {"alpha": alpha_target, "hist": list(seed_scores or []), "err": []} for g in gammas}
    out = np.empty(n)
    for t in range(n):
        sp = max(spread[t], 1e-6)
        bounds = {}
        for g, st in experts.items():
            q = _emp_quantile(st["hist"][-W:], 1.0 - st["alpha"]) if len(st["hist"]) >= 5 else 0.0
            bounds[g] = max(raw_bound[t] - q * sp if side == "lower" else raw_bound[t] + q * sp, 0.0)
        best_g = (min(experts, key=lambda g: abs(np.mean(experts[g]["err"][-30:]) - alpha_target))
                  if t >= 10 else gammas[len(gammas) // 2])
        out[t] = bounds[best_g]
        for g, st in experts.items():
            if side == "lower":
                err = 1.0 if actual[t] < bounds[g] else 0.0
                score = (raw_bound[t] - actual[t]) / sp
            else:
                err = 1.0 if actual[t] > bounds[g] else 0.0
                score = (actual[t] - raw_bound[t]) / sp
            st["hist"].append(score); st["err"].append(err)
            st["alpha"] = float(np.clip(st["alpha"] + g * (alpha_target - err), 1e-3, 0.999))
    return out


def aci_intervals(p10, p50, p90, actual, target_cov,
                  gammas=(0.005, 0.02, 0.05, 0.1, 0.2), W=40):
    """Recalibrate [p10,p90] with per-tail ACI to track within-horizon coverage drift.
    target_cov is the *nominal* central coverage; realised coverage tracks it online."""
    p10 = np.asarray(p10, float); p50 = np.asarray(p50, float); p90 = np.asarray(p90, float)
    spread = np.clip((p90 - p10) / 2.0, 1e-6, None)
    al = (1 - target_cov) / 2
    lo = aci_one_sided_dtaci(p10, spread, np.asarray(actual, float), "lower", al, gammas, W)
    hi = aci_one_sided_dtaci(p90, spread, np.asarray(actual, float), "upper", al, gammas, W)
    return np.minimum(lo, p50), np.maximum(hi, p50)


def online_additive_biascorr(p50, actual, W=30):
    """Causal additive bias-correction: P50'_t = P50_t + median(actual-P50)[t-W:t].
    Corrects a persistent, autocorrelated under/over-forecast (e.g. a regime shift the
    point model cannot extrapolate). Uses only observations before t."""
    p50 = np.asarray(p50, float); actual = np.asarray(actual, float)
    out = p50.copy()
    for t in range(len(p50)):
        if t >= 5:
            out[t] = max(p50[t] + np.median(actual[max(0, t - W):t] - p50[max(0, t - W):t]), 0.0)
    return out


# ---------------------------------------------------------------------------
# Benchmark-tagged metric report (priority metrics on top, rest below)
# ---------------------------------------------------------------------------

# Priority sets agreed for this project (Meta/Bing drop sMAPE — zero-heavy series).
PRIORITY = {
    "google": ["sMAPE", "WAPE", "RMSSE", "CRPS_approx", "coverage_80pct"],
    "meta":   ["WAPE", "RMSSE", "CRPS_approx", "coverage_80pct"],
    "bing":   ["WAPE", "RMSSE", "CRPS_approx", "coverage_80pct"],
}
PRETTY = {"sMAPE": "sMAPE", "WAPE": "WAPE", "RMSSE": "RMSSE",
          "CRPS_approx": "CRPS", "coverage_80pct": "Coverage80"}


def _tag(metric, value, channel, mean_actual=None):
    """Quality label of a metric value against standard global forecasting benchmarks."""
    ch = channel.lower()
    if metric == "RMSSE":                       # M5/M-competition scaled error vs seasonal-naive
        if value < 0.5:  return "EXCELLENT  (beats seasonal-naive >2x)"
        if value < 1.0:  return "GOOD       (beats seasonal-naive)"
        if value < 1.5:  return "FAIR       (~ seasonal-naive)"
        return                "POOR       (worse than seasonal-naive)"
    if metric == "coverage_80pct":              # vs nominal 80% target
        d = abs(value - 80)
        if d <= 2:  return "EXCELLENT  (calibrated; 80%±2)"
        if d <= 5:  return "GOOD       (80%±5)"
        if d <= 10: return "FAIR"
        return            ("POOR (over-covers)" if value > 80 else "POOR (under-covers)")
    if metric == "sMAPE":                        # reliable only for no-zero series (Google)
        if value < 20: return "EXCELLENT"
        if value < 35: return "GOOD"
        if value < 50: return "FAIR"
        return              "POOR"
    if metric == "WAPE":
        if ch == "bing": return "N/A        (zero-inflated series; WAPE unreliable)"
        if value < 15: return "EXCELLENT"
        if value < 30: return "GOOD"
        if value < 50: return "FAIR"
        return              "POOR"
    if metric == "CRPS_approx":                  # scale-free via normalised CRPS = CRPS/mean(actual)
        if ch == "bing" or not mean_actual:
            return "scale-dependent (judge vs prior best / coverage+sharpness)"
        n = value / max(mean_actual, 1e-9)
        lab = ("EXCELLENT" if n < 0.15 else "GOOD" if n < 0.30 else "FAIR" if n < 0.50 else "POOR")
        return f"{lab}  (nCRPS={n:.2f} of mean revenue)"
    return ""


def print_report(metrics, channel, title, base_metrics=None, mean_actual=None):
    """Print priority metrics (tagged vs benchmarks) on top, secondary metrics below,
    and the delta vs the prior best where available."""
    ch = channel.lower()
    prio = PRIORITY[ch]
    bar = "=" * 72
    print(f"\n{bar}\n  {title}\n{bar}")
    print("  PRIORITY METRICS  (tagged vs global forecasting benchmarks)")
    print("  " + "-" * 68)
    print(f"  {'metric':<12}{'value':>11}{'   '}{'benchmark quality':<44}")
    for k in prio:
        v = metrics[k]
        unit = "%" if k in ("sMAPE", "WAPE", "coverage_80pct") else ""
        vs = f"{v:.3f}{unit}"
        print(f"  {PRETTY[k]:<12}{vs:>11}   {_tag(k, v, channel, mean_actual)}")
    if base_metrics is not None:
        deltas = []
        for k in prio:
            d = metrics[k] - base_metrics[k]
            if k == "coverage_80pct":
                da, db = abs(metrics[k] - 80), abs(base_metrics[k] - 80)
                lab = "->target" if da < db - 0.05 else "worse" if da > db + 0.05 else "matched"
                deltas.append(f"{PRETTY[k]} {lab}")
            elif abs(d) < 1e-6:
                deltas.append(f"{PRETTY[k]} =")
            else:
                deltas.append(f"{PRETTY[k]} {d:+.3f}")
        print("  " + "-" * 68)
        print("  vs prior best : " + "  ".join(deltas))

    secondary = [k for k in metrics
                 if k not in prio and k not in ("label", "n") and isinstance(metrics[k], (int, float))]
    if secondary:
        print("\n  SECONDARY METRICS")
        print("  " + "-" * 68)
        for k in secondary:
            print(f"  {k:<18}{metrics[k]:>14.3f}")
    print(f"  n = {metrics.get('n', '?')} test days")
