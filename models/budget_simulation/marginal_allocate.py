"""
Marginal ROI Allocator — greedy equimarginal budget adjustment.
===============================================================
The SLSQP allocator (allocate.py) solves a full reoptimization from scratch.
For weekly budget decisions the question is simpler:
  "I have Rs X extra (or Rs X less) — where should it go?"

This module answers that question via marginal ROI ranking without re-running
the full optimizer.

EQUIMARGINAL PRINCIPLE:
  At the optimal spend vector x*, every interior channel has the same marginal
  revenue r_i'(x_i*) = lambda (the shadow price of the budget constraint).
  When we add delta to the total budget, the extra spend should go to whichever
  channel currently has the highest marginal ROI.

HILL S=1 MARGINAL ROI:
  r(x)  = Vmax * x / (K + x)
  r'(x) = Vmax * K / (K + x)^2

  Given a target lambda, the optimal new spend for channel i is:
    x_new = sqrt(Vmax_i * K_i / lambda) - K_i

  The greedy step for channel i: give it spend until its mROI drops to match
  the second channel. Then both proceed together (now both are "best"), and
  the remaining delta is split between them via a closed-form equimarginal formula.

LINEAR (BING):
  r(x) = slope_roas * x   (capped at spend_cap)
  r'(x) = slope_roas      (constant while x < spend_cap, 0 after)

BOUNDS:
  Lower bound = 0.5 * spend_1x  (channel cannot be cut below 50% of current)
  Upper bound = 2.0 * spend_1x  (or spend_cap for linear channels)

RUN:  python -m models.budget_simulation.marginal_allocate
OUT:  models/budget_simulation/outputs/marginal_allocation.json
"""

import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "models", "budget_simulation", "outputs")
CURVES_PATH = os.path.join(OUT_DIR, "fitted_curves.json")
ALLOC_PATH  = os.path.join(OUT_DIR, "allocation_max_response.json")

LB_MULT = 0.5
UB_MULT = 2.0


# ─────────────────────────────────────────────────────────────────────────────
# Response curve helpers
# ─────────────────────────────────────────────────────────────────────────────

def hill_revenue(x, Vmax, K):
    return Vmax * x / (K + x)


def hill_marg(x, Vmax, K):
    return Vmax * K / (K + x) ** 2


def channel_revenue(ch, x):
    if ch["form"] == "linear":
        return ch["slope_roas"] * min(x, ch["spend_cap"])
    return hill_revenue(x, ch["Vmax"], ch["K"])


def channel_marg(ch, x):
    if ch["form"] == "linear":
        if x >= ch["spend_cap"]:
            return 0.0
        return ch["slope_roas"]
    return hill_marg(x, ch["Vmax"], ch["K"])


def _hill_spend_at_lambda(Vmax, K, lam):
    """
    Invert r'(x) = lam for Hill S=1:
      x = sqrt(Vmax * K / lam) - K
    Returns the optimal spend level at marginal ROI = lam.
    """
    if lam <= 0:
        return float("inf")
    return math.sqrt(Vmax * K / lam) - K


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_data():
    curves_rep = json.load(open(CURVES_PATH))
    alloc_rep  = json.load(open(ALLOC_PATH))

    # Build channel list in the order: google, meta, bing (as in fitted_curves.json)
    channels = []
    for ch_name, c in curves_rep["curves"].items():
        if c.get("status") != "ok":
            print(f"  WARNING: skipping {ch_name} ({c.get('status')})")
            continue
        channels.append({"name": ch_name, **c})

    # Pull optimal spend x* from allocation_max_response.json
    alloc_by_name = {row["channel"]: row for row in alloc_rep["channels"]}
    for ch in channels:
        row = alloc_by_name[ch["name"]]
        ch["x_star"]  = float(row["opt_spend"])
        ch["x_1x"]    = float(ch["spend_1x"])
        ch["lb"]      = LB_MULT * ch["x_1x"]
        if ch["form"] == "linear":
            ch["ub"] = min(UB_MULT * ch["x_1x"], ch["spend_cap"])
        else:
            ch["ub"] = UB_MULT * ch["x_1x"]

    return channels, curves_rep["horizon"]


# ─────────────────────────────────────────────────────────────────────────────
# Equimarginal split: given N tied Hill channels at the same mROI level,
# split `remaining` delta across them so they all end at the same lambda*.
# ─────────────────────────────────────────────────────────────────────────────

def _split_remaining_equimarginal(hill_pairs, x_dict, ub_dict, remaining):
    """
    hill_pairs  : list of (name, ch_dict) for Hill channels at the same mROI tier
    x_dict      : current spend {name: float}
    ub_dict     : upper bound   {name: float}
    remaining   : total budget to allocate across these channels (float)

    Strategy: binary search for lambda* in (0, current_mROI) such that
      sum_i max(0, x_new_i(lambda*) - x_i) = remaining
    where x_new_i(lambda) = sqrt(Vmax_i * K_i / lambda) - K_i (clamped to UB).

    The key insight: lam_hi must be strictly BELOW the current mROI of any channel
    for total_give > 0. We set lam_hi = current_mROI * (1 - tiny_eps) which gives
    a small positive total, and we set lam_lo by computing the lambda at which
    total_give = remaining (using a coarser bracket).
    """
    if not hill_pairs:
        return {}

    # current mROI of each Hill channel (they should be nearly equal)
    cur_mroi = [hill_marg(x_dict[n], ch["Vmax"], ch["K"]) for n, ch in hill_pairs]
    min_cur_mroi = min(cur_mroi)

    def total_give_at_lam(lam):
        t = 0.0
        for name, ch in hill_pairs:
            x_new = _hill_spend_at_lambda(ch["Vmax"], ch["K"], lam)
            x_new = min(x_new, ub_dict[name])
            t += max(0.0, x_new - x_dict[name])
        return t

    # Maximum possible give (fill all to UB)
    max_give = sum(max(0.0, ub_dict[n] - x_dict[n]) for n, _ in hill_pairs)
    if max_give <= remaining:
        # Give everything to UBs
        return {n: max(0.0, ub_dict[n] - x_dict[n]) for n, _ in hill_pairs}

    # lam_hi: slightly below current min mROI so total_give > 0
    # At lam = min_cur_mroi the channel(s) give nothing.
    # Start lam_hi at something clearly small enough to give remaining.
    # We need: total_give(lam_hi) < remaining  AND  total_give(lam_lo) > remaining
    # Since total_give is decreasing in lam:
    #   lam_hi should give < remaining  → use current mROI (gives ~0)
    #   lam_lo should give > remaining

    # Set lam_hi just AT min_cur_mroi (gives ~0)
    lam_hi = min_cur_mroi

    # Set lam_lo by halving until total_give > remaining
    lam_lo = min_cur_mroi * 0.99   # 1% below current → small give
    for _ in range(100):
        if total_give_at_lam(lam_lo) >= remaining:
            break
        lam_lo *= 0.5

    # Binary search
    for _ in range(64):
        lam_mid = (lam_lo + lam_hi) / 2.0
        tg = total_give_at_lam(lam_mid)
        if tg > remaining:
            lam_lo = lam_mid   # too much spend → raise lambda
        else:
            lam_hi = lam_mid   # too little → lower lambda

    lam_star = (lam_lo + lam_hi) / 2.0
    gives = {}
    allocated = 0.0
    for name, ch in hill_pairs:
        x_new = _hill_spend_at_lambda(ch["Vmax"], ch["K"], lam_star)
        x_new = min(x_new, ub_dict[name])
        g = max(0.0, x_new - x_dict[name])
        gives[name] = g
        allocated += g

    # Distribute any tiny floating-point residual
    residual = remaining - allocated
    if abs(residual) > 1e-9:
        for name, ch in hill_pairs:
            room = ub_dict[name] - x_dict[name] - gives[name]
            if room > 1e-9:
                add = min(residual, room)
                gives[name] += add
                residual -= add
                if abs(residual) < 1e-9:
                    break

    return gives


def _split_remaining_cuts_equimarginal(hill_pairs, x_dict, lb_dict, remaining):
    """
    Mirror of _split_remaining_equimarginal but for cuts.
    We binary-search for lambda* > current_mROI such that
      sum_i max(0, x_i - x_new_i(lambda*)) = remaining
    """
    if not hill_pairs:
        return {}

    cur_mroi = [hill_marg(x_dict[n], ch["Vmax"], ch["K"]) for n, ch in hill_pairs]
    max_cur_mroi = max(cur_mroi)

    def total_cut_at_lam(lam):
        t = 0.0
        for name, ch in hill_pairs:
            x_new = _hill_spend_at_lambda(ch["Vmax"], ch["K"], lam)
            x_new = max(x_new, lb_dict[name])
            t += max(0.0, x_dict[name] - x_new)
        return t

    max_cut = sum(max(0.0, x_dict[n] - lb_dict[n]) for n, _ in hill_pairs)
    if max_cut <= remaining:
        return {n: max(0.0, x_dict[n] - lb_dict[n]) for n, _ in hill_pairs}

    # lam_lo = max_cur_mroi (cuts ~0)
    # lam_hi starts at 1% above, expanding until total_cut > remaining
    lam_lo = max_cur_mroi
    lam_hi = max_cur_mroi * 1.01
    for _ in range(100):
        if total_cut_at_lam(lam_hi) >= remaining:
            break
        lam_hi *= 2.0

    for _ in range(64):
        lam_mid = (lam_lo + lam_hi) / 2.0
        tc = total_cut_at_lam(lam_mid)
        if tc > remaining:
            lam_hi = lam_mid
        else:
            lam_lo = lam_mid

    lam_star = (lam_lo + lam_hi) / 2.0
    cuts = {}
    total_cut = 0.0
    for name, ch in hill_pairs:
        x_new = _hill_spend_at_lambda(ch["Vmax"], ch["K"], lam_star)
        x_new = max(x_new, lb_dict[name])
        c = max(0.0, x_dict[name] - x_new)
        cuts[name] = c
        total_cut += c

    residual = remaining - total_cut
    if abs(residual) > 1e-9:
        for name, ch in hill_pairs:
            room = x_dict[name] - lb_dict[name] - cuts[name]
            if room > 1e-9:
                add = min(residual, room)
                cuts[name] += add
                residual -= add
                if abs(residual) < 1e-9:
                    break

    return cuts


# ─────────────────────────────────────────────────────────────────────────────
# Greedy equimarginal increment allocation
# ─────────────────────────────────────────────────────────────────────────────

def allocate_increment(channels, delta):
    """
    Greedily allocate a positive increment delta (Rs) across channels using
    the equimarginal condition.

    For each iteration:
      - Find the channel with the highest current mROI.
      - Give it spend analytically until its mROI drops to match the next tier.
      - If the required give exceeds remaining, give only remaining.
      - Once two or more channels are at the same mROI, use the equimarginal
        binary-search split to distribute the remaining delta across all of them.

    Returns:
      allocs   — dict {channel_name: delta_spend}
      rev_gain — total incremental revenue from this allocation
      x_final  — dict {channel_name: final_spend}
    """
    x = {ch["name"]: ch["x_star"] for ch in channels}
    ch_map = {ch["name"]: ch for ch in channels}
    allocs = {ch["name"]: 0.0 for ch in channels}
    remaining = float(delta)

    # Tolerance below which two channels are considered "at the same mROI"
    # (used to decide when to call the equimarginal split instead of continuing
    # the single-step greedy)
    EQUAL_TOL = 1e-6  # absolute mROI difference

    while remaining > 1e-3:
        # Current mROI for every non-UB-capped channel
        mroi = {}
        for name, ch in ch_map.items():
            if x[name] >= ch["ub"] - 1e-6:
                mroi[name] = -1.0   # at upper bound
            else:
                mroi[name] = channel_marg(ch, x[name])

        # Sort by mROI descending, keep only those that can receive spend (v >= 0)
        active = sorted(
            [(n, v) for n, v in mroi.items() if v >= 0],
            key=lambda t: t[1],
            reverse=True
        )
        if not active:
            break

        best_name, best_mroi = active[0]
        best_ch = ch_map[best_name]

        # Channels at essentially the same top mROI (within EQUAL_TOL)
        tied = [(n, v) for n, v in active if best_mroi - v <= EQUAL_TOL]
        not_tied = [(n, v) for n, v in active if best_mroi - v > EQUAL_TOL]
        second_mroi = not_tied[0][1] if not_tied else 0.0

        if len(tied) == 1:
            # Single best channel — give it spend until its mROI hits second_mroi
            name = tied[0][0]
            ch = ch_map[name]
            if ch["form"] == "linear":
                # Constant mROI — fill to UB (or exhaust remaining)
                give = min(remaining, ch["ub"] - x[name])
                allocs[name] += give
                x[name] += give
                remaining -= give
            else:
                if second_mroi <= 0:
                    # No second tier — fill to UB
                    give = min(remaining, ch["ub"] - x[name])
                    allocs[name] += give
                    x[name] += give
                    remaining -= give
                else:
                    # How much to give until mROI(x_new) = second_mroi?
                    x_target = _hill_spend_at_lambda(ch["Vmax"], ch["K"], second_mroi)
                    x_target = min(x_target, ch["ub"])
                    give = max(0.0, x_target - x[name])
                    give = min(give, remaining)
                    allocs[name] += give
                    x[name] += give
                    remaining -= give

                    # After this step, if we still have budget, the best channel's
                    # mROI now equals second_mroi — we'll loop and handle them together
        else:
            # Multiple channels tied at the top — equimarginal split
            tied_hill   = [(n, ch_map[n]) for n, _ in tied if ch_map[n]["form"] != "linear"]
            tied_linear = [(n, ch_map[n]) for n, _ in tied if ch_map[n]["form"] == "linear"]

            # Linear channels get filled to UB first (constant mROI)
            for name, ch in tied_linear:
                give = min(remaining, ch["ub"] - x[name])
                give = max(0.0, give)
                allocs[name] += give
                x[name] += give
                remaining -= give

            if remaining < 1e-3:
                break

            if tied_hill:
                ub_dict = {n: ch_map[n]["ub"] for n, _ in tied_hill}
                gives = _split_remaining_equimarginal(tied_hill, x, ub_dict, remaining)
                for name in gives:
                    allocs[name] += gives[name]
                    x[name] += gives[name]
                remaining -= sum(gives.values())
                remaining = max(0.0, remaining)

    rev_gain = sum(
        channel_revenue(ch_map[name], x[name])
        - channel_revenue(ch_map[name], ch_map[name]["x_star"])
        for name in x
    )
    return allocs, rev_gain, x


# ─────────────────────────────────────────────────────────────────────────────
# Greedy equimarginal decrement allocation
# ─────────────────────────────────────────────────────────────────────────────

def allocate_decrement(channels, delta):
    """
    Greedily cut a positive decrement delta (Rs) from channels, cutting from
    the channel with the lowest current mROI first (least valuable spend goes first).

    Returns:
      cuts     — dict {channel_name: delta_cut}  (positive = amount cut)
      rev_loss — total incremental revenue lost (positive number)
      x_final  — dict {channel_name: final_spend}
    """
    x = {ch["name"]: ch["x_star"] for ch in channels}
    ch_map = {ch["name"]: ch for ch in channels}
    cuts = {ch["name"]: 0.0 for ch in channels}
    remaining = float(delta)

    EQUAL_TOL = 1e-6

    while remaining > 1e-3:
        mroi = {}
        for name, ch in ch_map.items():
            if x[name] <= ch["lb"] + 1e-6:
                mroi[name] = float("inf")   # at lower bound
            else:
                mroi[name] = channel_marg(ch, x[name])

        active = sorted(
            [(n, v) for n, v in mroi.items() if v < float("inf")],
            key=lambda t: t[1]   # ascending: worst first
        )
        if not active:
            break

        worst_name, worst_mroi = active[0]
        worst_ch = ch_map[worst_name]

        # Channels tied at the worst (bottom) mROI
        tied = [(n, v) for n, v in active if v - worst_mroi <= EQUAL_TOL]
        not_tied = [(n, v) for n, v in active if v - worst_mroi > EQUAL_TOL]
        second_mroi = not_tied[0][1] if not_tied else float("inf")

        if len(tied) == 1:
            name = tied[0][0]
            ch = ch_map[name]
            if ch["form"] == "linear":
                cut = min(remaining, x[name] - ch["lb"])
                cuts[name] += cut
                x[name] -= cut
                remaining -= cut
            else:
                if second_mroi == float("inf"):
                    cut = min(remaining, x[name] - ch["lb"])
                    cuts[name] += cut
                    x[name] -= cut
                    remaining -= cut
                else:
                    # Cut until mROI rises to second_mroi
                    x_target = _hill_spend_at_lambda(ch["Vmax"], ch["K"], second_mroi)
                    x_target = max(x_target, ch["lb"])
                    cut = max(0.0, x[name] - x_target)
                    cut = min(cut, remaining)
                    cuts[name] += cut
                    x[name] -= cut
                    remaining -= cut
        else:
            tied_hill   = [(n, ch_map[n]) for n, _ in tied if ch_map[n]["form"] != "linear"]
            tied_linear = [(n, ch_map[n]) for n, _ in tied if ch_map[n]["form"] == "linear"]

            # Linear channels: cut to LB first
            for name, ch in tied_linear:
                cut = min(remaining, x[name] - ch["lb"])
                cut = max(0.0, cut)
                cuts[name] += cut
                x[name] -= cut
                remaining -= cut

            if remaining < 1e-3:
                break

            if tied_hill:
                lb_dict = {n: ch_map[n]["lb"] for n, _ in tied_hill}
                cut_gives = _split_remaining_cuts_equimarginal(
                    tied_hill, x, lb_dict, remaining
                )
                for name in cut_gives:
                    cuts[name] += cut_gives[name]
                    x[name] -= cut_gives[name]
                remaining -= sum(cut_gives.values())
                remaining = max(0.0, remaining)

    rev_loss = sum(
        channel_revenue(ch_map[name], ch_map[name]["x_star"])
        - channel_revenue(ch_map[name], x[name])
        for name in x
    )
    return cuts, rev_loss, x


# ─────────────────────────────────────────────────────────────────────────────
# Printing helpers
# ─────────────────────────────────────────────────────────────────────────────

def print_marg_table(channels):
    print(f"\n{'='*72}")
    print("  CURRENT MARGINAL ROI AT OPTIMAL SPEND x*")
    print(f"  (shadow price from allocate.py: ~4.76 for Google and Meta)")
    print(f"{'='*72}")
    print(f"  {'Channel':<9} {'form':>12} {'x* (spend)':>13} {'mROI at x*':>12} {'UB':>12} {'LB':>12}")
    print(f"  {'-'*68}")
    for ch in channels:
        marg_val = channel_marg(ch, ch["x_star"])
        print(f"  {ch['name']:<9} {ch['form']:>12} {ch['x_star']:>13,.0f} "
              f"{marg_val:>12.4f} {ch['ub']:>12,.0f} {ch['lb']:>12,.0f}")
    print(f"  {'-'*68}")


def print_increment_result(delta, allocs, rev_gain, channels, x_final):
    ch_names = [ch["name"] for ch in channels]
    print(f"\n  INCREMENT  +Rs {delta:,.0f}")
    print(f"  {'Channel':<9} {'give (Rs)':>13} {'new spend':>13}")
    for name in ch_names:
        print(f"    {name:<9} {allocs[name]:>13,.0f} {x_final[name]:>13,.0f}")
    print(f"  Expected revenue gain: Rs {rev_gain:,.0f}")


def print_decrement_result(delta, cuts, rev_loss, channels, x_final):
    ch_names = [ch["name"] for ch in channels]
    print(f"\n  DECREMENT  -Rs {delta:,.0f}")
    print(f"  {'Channel':<9} {'cut (Rs)':>13} {'new spend':>13}")
    for name in ch_names:
        print(f"    {name:<9} {cuts[name]:>13,.0f} {x_final[name]:>13,.0f}")
    print(f"  Expected revenue loss: Rs {rev_loss:,.0f}")


def print_summary_table(channels, summary_rows):
    ch_names = [ch["name"] for ch in channels]
    col_w = 14
    print(f"\n{'='*72}")
    print("  SUMMARY: MARGINAL ALLOCATION ACROSS ALL SCENARIOS")
    print(f"{'='*72}")
    header = f"  {'delta':>10}" + "".join(f"{n:>{col_w}}" for n in ch_names) + f"{'rev impact':>{col_w}}"
    print(header)
    print(f"  {'-'*68}")
    for row in summary_rows:
        d = row["delta"]
        delta_str = f"+{d:,.0f}" if d > 0 else f"{d:,.0f}"
        line = f"  {delta_str:>10}"
        for name in ch_names:
            line += f"{row['allocs_or_cuts'][name]:>{col_w},.0f}"
        line += f"{row['rev_impact']:>{col_w},.0f}"
        print(line)
    print(f"  {'-'*68}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    if not os.path.exists(CURVES_PATH):
        raise FileNotFoundError(
            f"{CURVES_PATH} not found.\n"
            "Run: python -m models.budget_simulation.fit_response_curves"
        )
    if not os.path.exists(ALLOC_PATH):
        raise FileNotFoundError(
            f"{ALLOC_PATH} not found.\n"
            "Run: python -m models.budget_simulation.allocate --scenario max_response"
        )

    channels, horizon = load_data()

    print(f"\n  Marginal Allocator  |  horizon: {horizon}")
    print(f"  Loaded {len(channels)} channels: {[ch['name'] for ch in channels]}")

    # ── 1. Print current marginal ROI table ──────────────────────────────────
    print_marg_table(channels)

    # ── 2. Increments ────────────────────────────────────────────────────────
    increments = [5000, 10000, 25000, 50000]
    print(f"\n{'='*72}")
    print("  INCREMENTAL ALLOCATION (where to put extra budget)")
    print(f"{'='*72}")

    summary_rows = []

    for delta in increments:
        allocs, rev_gain, x_final = allocate_increment(channels, delta)
        print_increment_result(delta, allocs, rev_gain, channels, x_final)
        summary_rows.append({
            "delta": delta,
            "allocs_or_cuts": {k: round(v) for k, v in allocs.items()},
            "rev_impact": round(rev_gain),
            "x_final": x_final,
        })

    # ── 3. Decrements ────────────────────────────────────────────────────────
    decrements = [5000, 10000, 25000]
    print(f"\n{'='*72}")
    print("  DECREMENTAL ALLOCATION (where to cut when budget shrinks)")
    print(f"{'='*72}")

    for delta in decrements:
        cuts, rev_loss, x_final = allocate_decrement(channels, delta)
        print_decrement_result(delta, cuts, rev_loss, channels, x_final)
        summary_rows.append({
            "delta": -delta,
            "allocs_or_cuts": {name: -round(cuts[name]) for name in cuts},
            "rev_impact": -round(rev_loss),
            "x_final": x_final,
        })

    # ── 4. Summary table ─────────────────────────────────────────────────────
    print_summary_table(channels, summary_rows)

    # ── 5. Save JSON ─────────────────────────────────────────────────────────
    os.makedirs(OUT_DIR, exist_ok=True)

    output = {
        "horizon": horizon,
        "channels": [ch["name"] for ch in channels],
        "optimal_spend": {ch["name"]: ch["x_star"] for ch in channels},
        "marginal_roi_at_xstar": {
            ch["name"]: round(channel_marg(ch, ch["x_star"]), 4)
            for ch in channels
        },
        "bounds": {
            ch["name"]: {"lb": ch["lb"], "ub": ch["ub"]}
            for ch in channels
        },
        "scenarios": [],
    }

    for row in summary_rows:
        delta = row["delta"]
        direction = "increment" if delta > 0 else "decrement"
        output["scenarios"].append({
            "delta": delta,
            "direction": direction,
            "per_channel_adjustment": {
                name: round(row["allocs_or_cuts"][name], 2)
                for name in row["allocs_or_cuts"]
            },
            "final_spend": {
                name: round(row["x_final"][name], 2)
                for name in row["x_final"]
            },
            "marginal_revenue_impact": round(row["rev_impact"], 2),
        })

    out_path = os.path.join(OUT_DIR, "marginal_allocation.json")
    json.dump(output, open(out_path, "w"), indent=2)
    print(f"\n  Saved -> {os.path.relpath(out_path, ROOT)}")


if __name__ == "__main__":
    main()
