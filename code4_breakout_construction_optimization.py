
"""CODE 4 — BREAKOUT CONSTRUCTION OPTIMISATION

Rebuilds candidate setups from the repository's raw daily JSON files.
Does NOT use the Code 1 trade CSV to generate signals.

A1:
  - Signal is confirmed at the breakout-day close.
  - Varies base-duration band, base-width ceiling, breakout volume multiple,
    and breakout closing-range minimum one factor at a time.
  - Entry is next-session pivot stop/limit as in Code 1.

B/C:
  - Corrects an important timing flaw in the old Code 1 B/C evaluation.
  - The cheat-bar setup is known at the prior close. A stop entry at
    cheat-bar high + 0.05 is placed for the next session.
  - Does NOT condition the B/C entry on the next session's eventual close,
    final volume, delivery, or candle shape. Those are unknown at fill time.
  - Varies only pre-entry base duration and base width.

All outcomes use Code 1's exact eval_trade() rules (+1.5R before -1R,
25 sessions), including conservative entry-day ambiguity classification.

This is a one-factor-at-a-time discovery sweep, not a combinatorial optimiser.
All thresholds are ranked on IS only. OOS is report-only.
"""

import os
import glob
import time
import numpy as np
import pandas as pd

import code1_trade_classification_feature_extraction as c1

DATA_DIR = "data"
START_DATE = "2021-01-01"
CUTOFF_DATE = pd.Timestamp("2025-08-06")
MIN_TURNOVER_CURRENT = 5.0
MIN_TURNOVER_OTHER = 2.0
MIN_RISK_PCT = 0.01
MAX_RISK_PCT = 0.15

# Baseline is retained in every parameter family for direct comparison.
BASELINE = {"duration": (7, 25), "width_pct": 22.0,
            "volume_multiple": 1.05, "close_range_min": 0.0}

DURATION_BANDS = [
    (7, 7),
    (8, 8),
    (9, 9),
    (10, 10),
    (11, 11),
    (12, 12),
    (13, 13),
    (14, 14),
    (15, 15),
    (16, 16),
    (17, 17),
    (18, 18),
    (19, 19),
    (20, 20),
    (21, 21),
    (22, 22),
    (23, 23),
    (24, 24),
    (25, 25),
]
WIDTH_LIMITS = [8.0, 10.0, 12.0, 15.0, 18.0, 22.0]
VOLUME_MULTIPLES = [1.05, 1.20, 1.40, 1.60, 2.00]
CLOSE_RANGE_MINS = [0.50, 0.60, 0.70, 0.80]
BASE_DELIVERY_SKEW_FLOORS = [1.00, 1.25, 1.50, 2.00]
BASE_DELIVERY_SKEW_CEILINGS = [2.00, 3.00, 4.77, 6.00]
BASE_ABSORPTION_FLOORS = [0.50, 0.725, 1.00, 1.50]
SIGNAL_DELIVERY_SURGES = [1.00, 1.20, 1.40, 1.60]

OUTCOMES = {"SUCCESS_25D", "STOP_FIRST", "TIMEOUT_25D"}


def choose_shelf(highs, lows, i, duration_band, width_pct):
    """Shortest qualifying shelf using NumPy arrays (fast, no DataFrame slicing)."""
    lo, hi = duration_band
    for length in range(lo, hi + 1):
        if i - length < 0:
            continue
        sh = float(np.max(highs[i-length:i]))
        sl = float(np.min(lows[i-length:i]))
        if sl <= 0:
            continue
        spread = (sh - sl) / sl * 100.0
        if spread <= width_pct:
            return length, sh, sl, spread
    return None


def outcome_stats(frame):
    resolved = frame[frame.outcome_25d.isin(OUTCOMES)]
    n = len(resolved)
    if n == 0:
        return {"resolved_n": 0, "success_pct": np.nan, "stop_pct": np.nan,
                "timeout_pct": np.nan, "mean_r": np.nan, "profit_factor": np.nan,
                "total_r": np.nan}
    r = pd.to_numeric(resolved.realized_r, errors="coerce").dropna()
    wins = int((resolved.outcome_25d == "SUCCESS_25D").sum())
    stops = int((resolved.outcome_25d == "STOP_FIRST").sum())
    timeouts = int((resolved.outcome_25d == "TIMEOUT_25D").sum())
    gross_profit = float(r[r > 0].sum())
    gross_loss = float(-r[r < 0].sum())
    pf = gross_profit / gross_loss if gross_loss > 0 else (np.inf if gross_profit > 0 else np.nan)
    return {"resolved_n": n, "success_pct": round(wins / n * 100, 2),
            "stop_pct": round(stops / n * 100, 2),
            "timeout_pct": round(timeouts / n * 100, 2),
            "mean_r": round(float(r.mean()), 4) if len(r) else np.nan,
            "profit_factor": round(pf, 4) if np.isfinite(pf) else pf,
            "total_r": round(float(r.sum()), 3) if len(r) else np.nan}


def add_result(rows, scenario, family, method, symbol, signal_date,
               entry_idx, entry, stop, highs, lows, closes, dates,
               base_len, base_width_pct, volume_multiple=np.nan,
               close_range_min=np.nan):
    result = c1.eval_trade(highs, lows, closes, dates, entry_idx, entry, stop)
    rows.append({
        "scenario": scenario,
        "parameter_family": family,
        "entry_method": method,
        "symbol": symbol,
        "signal_date": str(signal_date),
        "split": "IS" if pd.Timestamp(signal_date) < CUTOFF_DATE else "OOS",
        "base_len": base_len,
        "base_width_pct": round(base_width_pct, 4),
        "volume_multiple": volume_multiple,
        "close_range_min": close_range_min,
        **result,
    })


def make_scenarios():
    scenarios = []
    # Common base structure sweeps apply to A1, B and C.
    scenarios.append({"id": "BASELINE", "family": "BASELINE",
                      "duration": (7, 25), "width": 22.0,
                      "volume": 1.05, "close_range": 0.0,
                      "methods": ("A1", "B", "C")})
    for lo, hi in DURATION_BANDS:
        scenarios.append({"id": f"DURATION_{lo}_{hi}", "family": "DURATION",
                          "duration": (lo, hi), "width": 22.0,
                          "volume": 1.05, "close_range": 0.0,
                          "methods": ("A1", "B", "C"), "base_skew": None,
                          "base_absorption": None, "signal_delivery_surge": None})
    for width in WIDTH_LIMITS:
        if width == 22.0:
            continue
        scenarios.append({"id": f"WIDTH_{width:g}", "family": "WIDTH",
                          "duration": (7, 25), "width": width,
                          "volume": 1.05, "close_range": 0.0,
                          "methods": ("A1", "B", "C"), "base_skew": None,
                          "base_absorption": None, "signal_delivery_surge": None})
    # Signal-close confirmation filters apply only to A1; B/C must not use
    # breakout-day close or final volume to decide an intraday fill.
    for mult in VOLUME_MULTIPLES:
        if mult == 1.05:
            continue
        scenarios.append({"id": f"VOLUME_{mult:g}X", "family": "BREAKOUT_VOLUME",
                          "duration": (7, 25), "width": 22.0,
                          "volume": mult, "close_range": 0.0,
                          "methods": ("A1",), "base_skew": None,
                          "base_absorption": None, "signal_delivery_surge": None})
    for cr in CLOSE_RANGE_MINS:
        scenarios.append({"id": f"CLOSE_RANGE_{cr:.2f}", "family": "CLOSE_RANGE",
                          "duration": (7, 25), "width": 22.0,
                          "volume": 1.05, "close_range": cr,
                          "methods": ("A1",), "base_skew": None,
                          "base_absorption": None, "signal_delivery_surge": None})
    for threshold in BASE_DELIVERY_SKEW_FLOORS:
        scenarios.append({"id": f"BASE_DELIVERY_SKEW_GE_{threshold:g}",
                          "family": "BASE_DELIVERY_SKEW", "duration": (7, 25),
                          "width": 22.0, "volume": 1.05, "close_range": 0.0,
                          "methods": ("A1", "B", "C"),
                          "base_skew": (">=", threshold),
                          "base_absorption": None, "signal_delivery_surge": None})
    for threshold in BASE_DELIVERY_SKEW_CEILINGS:
        scenarios.append({"id": f"BASE_DELIVERY_SKEW_LE_{threshold:g}",
                          "family": "BASE_DELIVERY_SKEW", "duration": (7, 25),
                          "width": 22.0, "volume": 1.05, "close_range": 0.0,
                          "methods": ("A1", "B", "C"),
                          "base_skew": ("<=", threshold),
                          "base_absorption": None, "signal_delivery_surge": None})
    for threshold in BASE_ABSORPTION_FLOORS:
        scenarios.append({"id": f"BASE_ABSORPTION_GE_{threshold:g}",
                          "family": "BASE_ABSORPTION", "duration": (7, 25),
                          "width": 22.0, "volume": 1.05, "close_range": 0.0,
                          "methods": ("A1", "B", "C"), "base_skew": None,
                          "base_absorption": (">=", threshold),
                          "signal_delivery_surge": None})
    for threshold in SIGNAL_DELIVERY_SURGES:
        scenarios.append({"id": f"SIGNAL_DELIVERY_SURGE_GE_{threshold:g}",
                          "family": "SIGNAL_DELIVERY_SURGE", "duration": (7, 25),
                          "width": 22.0, "volume": 1.05, "close_range": 0.0,
                          "methods": ("A1",), "base_skew": None,
                          "base_absorption": None,
                          "signal_delivery_surge": (">=", threshold)})
    return scenarios


def main():
    started = time.time()
    os.makedirs(DATA_DIR, exist_ok=True)
    stock_files = [p for p in sorted(glob.glob(os.path.join(DATA_DIR, "*.json")))
                   if c1.is_stock_json(p)]
    if not stock_files:
        raise RuntimeError("No raw stock JSON files found in data/. Code 4 requires the original daily data files, not only the Code 1 CSV artifact.")

    nifty = c1.load_nifty_benchmark()
    if not nifty.empty:
        nifty.index = pd.to_datetime(nifty.index)
    current_nifty750 = c1.load_nifty750_symbols()

    stock_frames = {}
    stock_audit, duplicate_audit, split_audit = [], [], []
    breadth_rows, turnover_rows = [], []
    print(f"Code 4: reading {len(stock_files)} stock JSON files", flush=True)

    for n, path in enumerate(stock_files, 1):
        symbol = os.path.splitext(os.path.basename(path))[0].upper()
        try:
            import json
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            cleaned = c1.clean_stock(raw, symbol, stock_audit, duplicate_audit, split_audit)
            if cleaned is None:
                continue
            frame = c1.add_indicators(cleaned).reset_index(drop=True)
            frame["date"] = pd.to_datetime(frame["date"])
            stock_frames[symbol] = frame
            for r in frame.dropna(subset=["sma50", "turnover50_prior_cr"])[
                    ["date", "close", "sma50", "turnover50_prior_cr"]].itertuples(index=False):
                breadth_rows.append((r.date, symbol, int(r.close >= r.sma50)))
                turnover_rows.append((r.date, symbol, r.turnover50_prior_cr))
        except Exception as exc:
            stock_audit.append({"symbol": symbol, "status": f"ERROR_{str(exc)[:120]}", "rows": 0})
        if n % 100 == 0 or n == len(stock_files):
            print(f"[READ] {n}/{len(stock_files)}; usable={len(stock_frames)}", flush=True)

    if not stock_frames:
        raise RuntimeError("No usable stock files after cleaning.")

    # Reproduce Code 1's historical top-750 liquidity proxy and breadth.
    historical_top750 = {}
    if turnover_rows:
        tdf = pd.DataFrame(turnover_rows, columns=["date", "symbol", "turnover"])
        tdf["rank"] = tdf.groupby("date").turnover.rank(ascending=False, method="min")
        for d, g in tdf[tdf["rank"] <= 750].groupby("date"):
            historical_top750[d] = set(g.symbol)
    breadth_all, breadth_n750 = {}, {}
    if breadth_rows:
        bdf = pd.DataFrame(breadth_rows, columns=["date", "symbol", "above50"])
        breadth_all = (bdf.groupby("date").above50.mean() * 100).to_dict()
        bn = bdf[bdf.symbol.isin(current_nifty750)]
        if not bn.empty:
            breadth_n750 = (bn.groupby("date").above50.mean() * 100).to_dict()

    scenarios = make_scenarios()
    result_rows = []
    print(f"Code 4: {len(scenarios)} one-factor scenarios", flush=True)

    for stock_no, (symbol, df) in enumerate(stock_frames.items(), 1):
        dates = df.date.to_numpy()
        highs = df.high.to_numpy(float)
        lows = df.low.to_numpy(float)
        closes = df.close.to_numpy(float)
        opens = df.open.to_numpy(float)
        volumes = df.volume.to_numpy(float)
        delivery_observed = df.delivery_observed.to_numpy(float)
        delivery_vol_clean = df.delivery_vol_clean.to_numpy(float)
        daily_absorption = df.daily_absorption.to_numpy(float)
        delivery_sma20_prior = df.delivery_sma20_prior.to_numpy(float)
        close_range = df.close_range_pct.to_numpy(float)

        for i in range(253, len(df) - 26):
            date = dates[i]
            if date < pd.Timestamp(START_DATE):
                continue

            row = df.iloc[i]
            prev = df.iloc[i - 1]
            is_n750 = symbol in current_nifty750
            is_top750 = symbol in historical_top750.get(date, set())
            turnover_min = MIN_TURNOVER_CURRENT if (is_n750 or is_top750) else MIN_TURNOVER_OTHER

            # Eligibility is checked at the information cutoff for each method:
            # A1 is confirmed at day-i close; B/C orders are placed after day i-1.
            a1_eligible = (
                np.isfinite(row.atr14_prior) and row.atr14_prior > 0 and
                np.isfinite(row.vol_sma20_prior) and row.vol_sma20_prior > 0 and
                np.isfinite(row.turnover50_prior_cr) and row.turnover50_prior_cr >= turnover_min and
                np.isfinite(row.sma200) and row.close >= 0.90 * row.sma200
            )
            bc_turnover_ok = (
                np.isfinite(prev.turnover50_prior_cr) and
                prev.turnover50_prior_cr >= turnover_min
            )
            bc_trend_ok = (
                np.isfinite(prev.sma200) and prev.close >= 0.90 * prev.sma200
            )
            bc_atr_ok = np.isfinite(prev.atr14_prior) and prev.atr14_prior > 0

            # Cache each distinct duration/width shelf once for this date.
            # Many scenarios share the same base definition.
            shelf_cache = {}
            base_metrics_cache = {}
            for sc in scenarios:
                cache_key = (sc["duration"], sc["width"])
                if cache_key not in shelf_cache:
                    shelf_cache[cache_key] = choose_shelf(
                        highs, lows, i, sc["duration"], sc["width"]
                    )
                shelf = shelf_cache[cache_key]
                if shelf is None:
                    continue
                base_len, pivot, base_low, width_pct = shelf
                atr = float(row.atr14_prior)

                metric_key = (sc["duration"], sc["width"])
                if metric_key not in shelf_cache or shelf_cache[metric_key] is None:
                    base_skew = np.nan
                    base_abs = np.nan
                else:
                    # Compute pre-entry base metrics once for each distinct shelf.
                    if metric_key not in base_metrics_cache:
                        start = i - base_len
                        obs = delivery_observed[start:i]
                        coverage = float(np.nanmean(obs)) if len(obs) else 0.0
                        up_del = 0.0
                        down_del = 0.0
                        for k in range(start + 1, i):
                            dv = delivery_vol_clean[k]
                            if delivery_observed[k] == 1 and np.isfinite(dv):
                                if closes[k] >= closes[k - 1]:
                                    up_del += dv
                                else:
                                    down_del += dv
                        skew = np.nan
                        if coverage >= c1.MIN_DELIVERY_COVERAGE:
                            skew = (up_del / down_del if down_del > 0 else
                                    (10.0 if up_del > 0 else np.nan))
                        abs_values = daily_absorption[start:i]
                        abs_cov = float(np.isfinite(abs_values).mean()) if len(abs_values) else 0.0
                        absorption = (float(np.nanmean(abs_values))
                                      if abs_cov >= c1.MIN_DELIVERY_COVERAGE else np.nan)
                        base_metrics_cache[metric_key] = (skew, absorption)
                    base_skew, base_abs = base_metrics_cache[metric_key]

                # Apply optional base-quality filters. Missing actual delivery
                # observations remain missing; they are never reconstructed.
                if sc.get("base_skew") is not None:
                    op, threshold = sc["base_skew"]
                    if not np.isfinite(base_skew):
                        continue
                    if (op == ">=" and base_skew < threshold) or (op == "<=" and base_skew > threshold):
                        continue
                if sc.get("base_absorption") is not None:
                    op, threshold = sc["base_absorption"]
                    if not np.isfinite(base_abs):
                        continue
                    if (op == ">=" and base_abs < threshold) or (op == "<=" and base_abs > threshold):
                        continue

                # A1: close-confirmed breakout; entry next session.
                if "A1" in sc["methods"] and a1_eligible:
                    delivery_surge_value = (
                        row.delivery_vol_clean / row.delivery_sma20_prior
                        if np.isfinite(row.delivery_vol_clean) and
                           np.isfinite(row.delivery_sma20_prior) and row.delivery_sma20_prior > 0
                        else np.nan
                    )
                    delivery_filter_ok = True
                    if sc.get("signal_delivery_surge") is not None:
                        op, threshold = sc["signal_delivery_surge"]
                        delivery_filter_ok = np.isfinite(delivery_surge_value) and (
                            delivery_surge_value >= threshold if op == ">=" else
                            delivery_surge_value <= threshold
                        )
                    if (delivery_filter_ok and row.close > pivot and row.close > row.open and
                        row.volume >= sc["volume"] * row.vol_sma20_prior and
                        row.close_range_pct >= sc["close_range"]):
                        entry_a = round(pivot, 2)
                        stop_a = round(min(float(row.low), base_low) * 0.995, 2)
                        add_result(result_rows, sc["id"], sc["family"], "A1", symbol,
                                   date, i + 1, entry_a, stop_a, highs, lows, closes, dates,
                                   base_len, width_pct, sc["volume"], sc["close_range"])

                # B/C: order is defined entirely from data available at prior close.
                # Do not require day-i close, final volume, delivery or candle shape.
                if (("B" in sc["methods"] or "C" in sc["methods"]) and
                    bc_turnover_ok and bc_trend_ok and bc_atr_ok):
                    prev_atr = prev.atr14_prior
                    prev_rng = float(prev.high - prev.low)
                    cheat = (prev_rng <= 0.75 * prev_atr and
                             prev.high >= base_low + 0.65 * (pivot - base_low) and
                             prev.high < pivot and prev.close < pivot)
                    if cheat:
                        entry_bc = round(float(prev.high) + 0.05, 2)
                        stop_b = round(float(prev.low) * 0.995, 2)
                        stop_c = round(entry_bc - 1.5 * float(prev_atr), 2)
                        if "B" in sc["methods"]:
                            add_result(result_rows, sc["id"], sc["family"], "B", symbol,
                                       prev.date, i, entry_bc, stop_b, highs, lows, closes, dates,
                                       base_len, width_pct)
                        if "C" in sc["methods"]:
                            add_result(result_rows, sc["id"], sc["family"], "C", symbol,
                                       date, i, entry_bc, stop_c, highs, lows, closes, dates,
                                       base_len, width_pct)

        if stock_no % 100 == 0 or stock_no == len(stock_frames):
            print(f"[SCAN] {stock_no}/{len(stock_frames)} stocks; records={len(result_rows):,}", flush=True)

    if not result_rows:
        raise RuntimeError("No candidate entries generated. Check raw data and filters.")

    trades = pd.DataFrame(result_rows)
    trades["outcome_25d"] = trades.outcome_25d.fillna("UNKNOWN")
    trades.to_csv(os.path.join(DATA_DIR, "code4_scenario_trades.csv"), index=False)

    summary_rows = []
    for (scenario, family, method, split), group in trades.groupby(
            ["scenario", "parameter_family", "entry_method", "split"], dropna=False):
        all_n = len(group)
        resolved = group[group.outcome_25d.isin(OUTCOMES)]
        ambiguous = int(group.outcome_25d.isin(["AMBIGUOUS", "AMBIGUOUS_ENTRY_DAY"]).sum())
        unfilled = int((group.outcome_25d == "UNFILLED_ENTRY").sum())
        invalid = int((group.outcome_25d == "INVALID_RISK").sum())
        incomplete = int((group.outcome_25d == "INCOMPLETE_25D").sum())
        summary_rows.append({
            "scenario": scenario, "parameter_family": family,
            "entry_method": method, "split": split,
            "candidate_records": all_n,
            "ambiguous_records": ambiguous,
            "unfilled_records": unfilled,
            "invalid_risk_records": invalid,
            "incomplete_25d_records": incomplete,
            "ambiguous_pct_of_candidates": round(100 * ambiguous / all_n, 2),
            **outcome_stats(resolved),
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(DATA_DIR, "code4_scenario_performance.csv"), index=False)

    # Candidate ranking: IS only, minimum 150 resolved trades, modest PF cap.
    is_rows = summary[(summary.split == "IS") & (summary.resolved_n >= 150)].copy()
    is_rows["rank_score"] = (
        is_rows.mean_r * np.sqrt(is_rows.resolved_n) *
        np.log1p(pd.to_numeric(is_rows.profit_factor, errors="coerce").clip(upper=5).fillna(0))
    )
    is_rows = is_rows.sort_values(["entry_method", "rank_score"], ascending=[True, False])
    is_rows["is_rank"] = is_rows.groupby("entry_method").cumcount() + 1
    is_rows.to_csv(os.path.join(DATA_DIR, "code4_is_candidate_ranking.csv"), index=False)

    # Join OOS for the exact same scenario; OOS is never involved in ranking.
    oos = summary[summary.split == "OOS"].copy()
    top = is_rows.merge(oos, on=["scenario", "parameter_family", "entry_method"],
                        how="left", suffixes=("_is", "_oos"))
    top.to_csv(os.path.join(DATA_DIR, "code4_ranked_is_oos.csv"), index=False)

    summary_path = os.path.join(DATA_DIR, "code4_optimization_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("CODE 4 — BREAKOUT CONSTRUCTION OPTIMISATION\n")
        f.write("===========================================\n")
        f.write(f"Raw stock files found: {len(stock_files)}\n")
        f.write(f"Stocks successfully cleaned: {len(stock_frames)}\n")
        f.write(f"Candidate entry records: {len(trades):,}\n")
        f.write(f"Chronological cutoff: {CUTOFF_DATE.date()}\n")
        f.write(f"IS candidate records: {(trades.split == 'IS').sum():,}\n")
        f.write(f"OOS candidate records: {(trades.split == 'OOS').sum():,}\n")
        f.write("\nTOP IS-RANKED SCENARIOS WITH OOS RESULTS\n")
        for method in ("A1", "B", "C"):
            f.write(f"\n{method}\n")
            group = top[top.entry_method == method].head(15)
            if group.empty:
                f.write("No scenario met the minimum sample requirement.\n")
                continue
            for _, r in group.iterrows():
                f.write(
                    f"Rank {int(r.is_rank)} {r.scenario}: "
                    f"IS N={int(r.resolved_n_is)}, IS PF={r.profit_factor_is}, "
                    f"IS MeanR={r.mean_r_is}; "
                    f"OOS N={r.get('resolved_n_oos', np.nan)}, "
                    f"OOS PF={r.get('profit_factor_oos', np.nan)}, "
                    f"OOS MeanR={r.get('mean_r_oos', np.nan)}\n"
                )
        f.write("\nMETHODOLOGY WARNINGS\n")
        f.write("- One-factor-at-a-time sweeps; no multi-parameter combination selected.\n")
        f.write("- A1 uses close-confirmed signal and next-session entry.\n")
        f.write("- B/C orders are simulated from prior-close cheat-bar information only;\n")
        f.write("  next-session close/final volume/delivery/candle data are not used to trigger them.\n")
        f.write("- Entry-day stop/target touches remain ambiguous using daily OHLC.\n")
        f.write("- IS ranks candidates; OOS is report-only.\n")
        f.write("- Historical top-750 is a turnover proxy, not historical index membership.\n")
        f.write("- Corporate-action heuristic and survivorship limitations remain.\n")
        f.write(f"\nRuntime minutes: {(time.time()-started)/60:.2f}\n")

    pd.DataFrame(stock_audit).to_csv(os.path.join(DATA_DIR, "code4_stock_audit.csv"), index=False)
    pd.DataFrame(split_audit).to_csv(os.path.join(DATA_DIR, "code4_corporate_action_audit.csv"), index=False)
    print("\nCODE 4 COMPLETE", flush=True)
    print(f"Candidate records: {len(trades):,}", flush=True)
    print(f"Runtime: {(time.time()-started)/60:.2f} minutes", flush=True)
    print("Outputs: code4_scenario_trades.csv, code4_scenario_performance.csv, "
          "code4_is_candidate_ranking.csv, code4_ranked_is_oos.csv, "
          "code4_optimization_summary.txt, code4_stock_audit.csv, "
          "code4_corporate_action_audit.csv", flush=True)


if __name__ == "__main__":
    main()
