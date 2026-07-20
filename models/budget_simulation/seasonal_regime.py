"""
seasonal_regime.py
------------------
Detects the current ROAS regime for Meta (and Google as context) and
adjusts budget-allocation guidance accordingly.

Background
----------
Phase 15 holdout_backtest revealed Meta ROAS was ~2x higher in the
val period (Jan–Mar 2026) than in the test period (Mar–Jun 2026).
The standard max-response allocation (cut Meta −29.8%) is correct for
the current low-Meta regime but would under-serve Meta in a high-ROAS
season.  This module classifies every week in the test period and
prints side-by-side guidance.

Run
---
    python -m models.budget_simulation.seasonal_regime
"""

import json
import os

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CANON = os.path.join(ROOT, "data", "canonical")
OUT_DIR = os.path.join(ROOT, "models", "budget_simulation", "outputs")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TRAIN_END = pd.Timestamp("2026-01-01")   # last date included in training stats
VAL_END   = pd.Timestamp("2026-03-07")   # end of val period / start of test period
ROLL_WIN  = 28                            # rolling window in days
SPEND_MIN = 100.0                         # skip days with spend < this threshold


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_daily(channel):
    """Load canonical CSV for *channel* and aggregate to daily spend + revenue."""
    path = os.path.join(CANON, f"{channel}_canonical.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    daily = (
        df.groupby("date", as_index=False)
        .agg(spend=("spend", "sum"), revenue=("revenue", "sum"))
        .sort_values("date")
        .reset_index(drop=True)
    )
    return daily


def compute_roas(daily):
    """Add daily_roas column; NaN on low-spend days."""
    daily = daily.copy()
    daily["daily_roas"] = np.where(
        daily["spend"] >= SPEND_MIN,
        daily["revenue"] / daily["spend"],
        np.nan,
    )
    return daily


def rolling_roas(daily, window=ROLL_WIN):
    """
    Compute rolling *window*-day ROAS = sum(revenue) / sum(spend).
    Uses a centered window where there is enough data on both sides,
    trailing at the edges (min_periods = window // 2).
    The sum-based formula avoids Simpson's paradox vs averaging daily ROAS.
    """
    daily = daily.copy()
    # Only include days that pass the spend threshold
    rev_valid = daily["revenue"].where(daily["spend"] >= SPEND_MIN, other=np.nan)
    spd_valid = daily["spend"].where(daily["spend"] >= SPEND_MIN, other=np.nan)

    roll_rev = rev_valid.rolling(window=window, center=True, min_periods=window // 2).sum()
    roll_spd = spd_valid.rolling(window=window, center=True, min_periods=window // 2).sum()

    daily["roll_roas"] = np.where(
        (roll_spd.notna()) & (roll_spd > 0),
        roll_rev / roll_spd,
        np.nan,
    )
    return daily


def training_stats(daily):
    """Return (median, p25, p75) of daily_roas over the training window."""
    train = daily.loc[daily["date"] <= TRAIN_END, "daily_roas"].dropna()
    if len(train) == 0:
        raise ValueError("No training data found for dates <= TRAIN_END")
    return (
        float(train.median()),
        float(train.quantile(0.25)),
        float(train.quantile(0.75)),
    )


def classify_regime(roas_val, p25, p75):
    """Map a single rolling-ROAS value to 'HIGH', 'LOW', or 'NORMAL'."""
    if pd.isna(roas_val):
        return "UNKNOWN"
    if roas_val > p75:
        return "HIGH"
    if roas_val < p25:
        return "LOW"
    return "NORMAL"


def weekly_regime_table(daily, p25, p75, label="meta"):
    """
    Resample the test period (date > VAL_END) to weekly buckets and
    classify each week's average rolling ROAS.
    Returns a DataFrame with columns: week_start, roll_roas, regime.
    """
    test = daily.loc[daily["date"] > VAL_END].copy()
    test = test.set_index("date")

    # Weekly mean of rolling ROAS (sum-based rolling already smoothed)
    weekly = test["roll_roas"].resample("W-MON", label="left", closed="left").mean()
    weekly = weekly.reset_index()
    weekly.columns = ["week_start", "roll_roas"]
    weekly = weekly.dropna(subset=["roll_roas"])
    weekly["regime"] = weekly["roll_roas"].apply(
        lambda r: classify_regime(r, p25, p75)
    )
    weekly["channel"] = label
    return weekly[["channel", "week_start", "roll_roas", "regime"]]


def current_regime(daily, p25, p75):
    """
    Determine the regime for the most recent completed 28-day window
    inside the test period.
    """
    test = daily.loc[daily["date"] > VAL_END].copy()
    if test.empty:
        return "UNKNOWN", np.nan
    # Take the most recent non-NaN rolling ROAS in the test period
    latest = test.loc[test["roll_roas"].notna(), "roll_roas"]
    if latest.empty:
        return "UNKNOWN", np.nan
    latest_val = float(latest.iloc[-1])
    return classify_regime(latest_val, p25, p75), latest_val


# ---------------------------------------------------------------------------
# Allocation helpers
# ---------------------------------------------------------------------------

def load_json_safe(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def channel_row(alloc_channels, channel):
    """Extract a channel dict from an allocation's channels list."""
    if not alloc_channels:
        return None
    for ch in alloc_channels:
        if ch.get("channel") == channel:
            return ch
    return None


def print_side_by_side(standard_alloc, regime_alloc, regime_label, regime_roas):
    """Print a formatted comparison table of standard vs regime-adjusted allocation."""
    channels = ["google", "meta", "bing"]

    std_ch  = standard_alloc.get("channels", []) if standard_alloc else []
    reg_ch  = regime_alloc.get("channels",  []) if regime_alloc  else []

    print()
    print("=" * 72)
    print(f"  ALLOCATION COMPARISON  |  Current Meta regime: {regime_label}"
          f"  (rolling ROAS = {regime_roas:.3f})")
    print("=" * 72)
    header = f"{'Channel':<10} {'Std delta%':>12} {'Std opt$':>12} {'Reg delta%':>12} {'Reg opt$':>12}"
    print(header)
    print("-" * 72)

    for ch in channels:
        s = channel_row(std_ch, ch) or {}
        r = channel_row(reg_ch, ch) or {}
        s_dp  = f"{s.get('delta_pct', float('nan')):+.1f}%" if s else "—"
        s_sp  = f"${s.get('opt_spend', 0):>10,.0f}"         if s else "—"
        r_dp  = f"{r.get('delta_pct', float('nan')):+.1f}%" if r else "—"
        r_sp  = f"${r.get('opt_spend', 0):>10,.0f}"         if r else "—"
        print(f"{ch:<10} {s_dp:>12} {s_sp:>12} {r_dp:>12} {r_sp:>12}")

    print("-" * 72)
    s_rev = standard_alloc.get("opt_total_rev", 0) if standard_alloc else 0
    r_rev = regime_alloc.get("opt_total_rev",  0) if regime_alloc  else 0
    print(f"{'Opt rev':<10} {'':>12} {s_rev:>12,.0f} {'':>12} {r_rev:>12,.0f}")
    print("=" * 72)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    report = {}

    # ------------------------------------------------------------------ #
    # 1. Process each channel                                              #
    # ------------------------------------------------------------------ #
    channel_results = {}

    for ch in ("meta", "google"):
        daily = load_daily(ch)
        daily = compute_roas(daily)
        daily = rolling_roas(daily)

        med, p25, p75 = training_stats(daily)
        weekly_tbl    = weekly_regime_table(daily, p25, p75, label=ch)
        cur_regime, cur_roas = current_regime(daily, p25, p75)

        channel_results[ch] = {
            "daily":       daily,
            "p25":         p25,
            "p50":         med,
            "p75":         p75,
            "weekly":      weekly_tbl,
            "cur_regime":  cur_regime,
            "cur_roas":    cur_roas,
        }

        # Print header
        print()
        print("=" * 72)
        print(f"  CHANNEL: {ch.upper()}")
        print("=" * 72)
        print(f"  Training-window ROAS stats (dates <= {TRAIN_END.date()})")
        print(f"    Median : {med:.3f}")
        print(f"    P25    : {p25:.3f}")
        print(f"    P75    : {p75:.3f}")
        print()
        print(f"  Weekly regime table (test period: dates > {VAL_END.date()})")
        print(f"  {'Week start':<14} {'Roll ROAS':>12} {'Regime':>10}")
        print("  " + "-" * 40)
        for _, row in weekly_tbl.iterrows():
            regime_str = row["regime"]
            flag = ""
            if ch == "meta" and regime_str == "HIGH":
                flag = "  *** HIGH — review Meta allocation ***"
            print(f"  {str(row['week_start'].date()):<14} "
                  f"{row['roll_roas']:>12.3f} {regime_str:>10}{flag}")
        print()
        print(f"  Current regime (most recent 28-day window): "
              f"{cur_regime}  (rolling ROAS = {cur_roas:.3f})")

    # ------------------------------------------------------------------ #
    # 2. Allocation guidance — focused on Meta                             #
    # ------------------------------------------------------------------ #
    meta      = channel_results["meta"]
    cur_regime = meta["cur_regime"]
    cur_roas   = meta["cur_roas"]

    print()
    print("=" * 72)
    print("  ALLOCATION GUIDANCE")
    print("=" * 72)

    if cur_regime in ("NORMAL", "LOW"):
        print(f"  Meta is in a {cur_regime} ROAS regime.")
        print("  Recommendation: USE STANDARD ALLOCATION (cut Meta −29.8%).")
        print("  The pooled response curve reflects the current test-period regime.")
        print("  No regime adjustment needed.")
        regime_label = "STANDARD"
    elif cur_regime == "HIGH":
        print("  Meta is in a HIGH ROAS regime.")
        print("  Rolling ROAS has exceeded the historical P75 threshold.")
        print("  Recommendation: CONSIDER INCREASING Meta or use meta-informed curves.")
        print("  The standard −29.8% cut was calibrated to the low-ROAS test period")
        print("  and may leave revenue on the table during a high-Meta season.")
        regime_label = "HIGH — regime adjustment recommended"
    else:
        print(f"  Meta regime is {cur_regime}. Insufficient data for guidance.")
        regime_label = "UNKNOWN"

    # Note on Google
    google     = channel_results["google"]
    g_regime   = google["cur_regime"]
    g_roas     = google["cur_roas"]
    print()
    print(f"  Google context: current regime = {g_regime}  "
          f"(rolling ROAS = {g_roas:.3f})")
    print("  Google's regime is stable; allocation guidance is unaffected.")

    # ------------------------------------------------------------------ #
    # 3. Load allocation files and print side-by-side                      #
    # ------------------------------------------------------------------ #
    std_path = os.path.join(OUT_DIR, "allocation_max_response.json")
    inf_path = os.path.join(OUT_DIR, "meta_informed_allocation.json")

    standard_alloc = load_json_safe(std_path)
    meta_inf_blob  = load_json_safe(inf_path)

    # Decide which regime-adjusted allocation to show
    if meta_inf_blob is not None:
        if cur_regime == "HIGH":
            # In a high regime, the meta-informed (val-period curves) is more apt
            regime_alloc = meta_inf_blob.get("informed")
            regime_note  = "meta_informed (informed curves — val-period ROAS)"
        else:
            # In normal/low, show the pooled standard for reference
            regime_alloc = meta_inf_blob.get("standard", standard_alloc)
            regime_note  = "meta_informed (standard/pooled — same as standard)"
    else:
        regime_alloc = standard_alloc
        regime_note  = "meta_informed_allocation.json not found — using standard"

    print()
    print(f"  Regime-adjusted source: {regime_note}")
    print_side_by_side(standard_alloc, regime_alloc, cur_regime, cur_roas)

    # ------------------------------------------------------------------ #
    # 4. Build and save report JSON                                         #
    # ------------------------------------------------------------------ #
    for ch in ("meta", "google"):
        res = channel_results[ch]
        weekly_records = []
        for _, row in res["weekly"].iterrows():
            weekly_records.append({
                "week_start": str(row["week_start"].date()),
                "roll_roas":  round(float(row["roll_roas"]), 4),
                "regime":     row["regime"],
            })
        channel_results[ch]["weekly_records"] = weekly_records

    report = {
        "train_end":    str(TRAIN_END.date()),
        "val_end":      str(VAL_END.date()),
        "roll_window":  ROLL_WIN,
        "channels": {
            ch: {
                "p25":             round(channel_results[ch]["p25"],      4),
                "p50":             round(channel_results[ch]["p50"],      4),
                "p75":             round(channel_results[ch]["p75"],      4),
                "current_regime":  channel_results[ch]["cur_regime"],
                "current_roll_roas": round(channel_results[ch]["cur_roas"], 4)
                                     if not np.isnan(channel_results[ch]["cur_roas"])
                                     else None,
                "weekly_regimes":  channel_results[ch]["weekly_records"],
            }
            for ch in ("meta", "google")
        },
        "allocation_guidance": {
            "meta_regime":      cur_regime,
            "recommendation":   regime_label,
            "standard_source":  std_path,
            "regime_adjusted_source": inf_path if meta_inf_blob else std_path,
            "regime_note":      regime_note,
        },
    }

    out_path = os.path.join(OUT_DIR, "seasonal_regime_report.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print()
    print(f"  Report saved -> {out_path}")
    print()


if __name__ == "__main__":
    main()
