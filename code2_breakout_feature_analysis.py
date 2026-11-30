
"""
CODE 2 — BREAKOUT FEATURE COMPARISON & STATISTICAL ANALYSIS

Run from repository root:
    python -u code2_breakout_feature_analysis.py

Input:
    data/breakout_trade_dataset.csv

Outputs in data/:
    code2_method_outcome_summary.csv
    code2_feature_comparison.csv
    code2_feature_bins.csv
    code2_split_summary.csv
    code2_data_quality.csv
    code2_analysis_summary.txt

- Analyses A1, B and C separately.
- Compares SUCCESS_25D, STOP_FIRST and TIMEOUT_25D.
- Ambiguous, unfilled, invalid-risk and incomplete records are audited separately.
- B/C exclude signal-session features unavailable at intraday entry.
- First 75% of unique dates = discovery/IS.
- Latest 25% = untouched descriptive OOS.
- Feature bins use IS data only.
- This is association analysis, not proof of causation.
"""

import os
import time
import numpy as np
import pandas as pd

try:
    from scipy.stats import mannwhitneyu, kruskal
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

DATA_DIR = "data"
INPUT_FILE = os.path.join(DATA_DIR, "breakout_trade_dataset.csv")
OUTCOMES = ["SUCCESS_25D", "STOP_FIRST", "TIMEOUT_25D"]
RESOLVED = OUTCOMES

# Strictly pre-entry features for same-session B/C.
# Signal-day closing-price-derived features are excluded.
PRE_ENTRY_FEATURES = [
    "is_current_nifty750",
    "is_historical_top750_liquidity_proxy",
    "base_len",
    "base_width_pct",
    "base_width_atr",
    "base_volume_avg",
    "base_volume_vs_prior20",
    "base_delivery_coverage",
    "base_delivery_up_down_skew",
    "base_absorption",
    "base_absorption_coverage",
    "delivery_pct_mean50_prior",
    "delivery_pct_std50_prior",
    "delivery_coverage20_prior",
    "delivery_coverage50_prior",
    "atr14_pct_close",
    "atr_contraction_5_to_14",
    "turnover50_prior_cr",
]

# Signal-close features are allowed for A1 because its entry is next session.
# These are NOT used for B/C.
A1_SIGNAL_CLOSE_FEATURES = [
    "volume_surge",
    "vdu_3d_min_ratio",
    "vdu_5d_min_ratio",
    "vdu_5d_avg_ratio",
    "delivery_surge",
    "delivery_pct_signal",
    "delivery_pct_z",
    "breakout_close_range",
    "breakout_body_atr",
    "breakout_upper_wick_atr",
    "breakout_lower_wick_atr",
    "breakout_gap_pct_descriptive_only",
    "nifty_above_sma50",
    "market_breadth_all_pct",
    "market_breadth_current_nifty750_pct",
    "delivery_observed_on_signal",
]


def profit_factor(values):
    x = pd.to_numeric(values, errors="coerce").dropna()
    gains = x[x > 0].sum()
    losses = abs(x[x < 0].sum())

    if losses == 0:
        return np.nan if gains == 0 else np.inf

    return gains / losses


def outcome_metrics(frame):
    n = len(frame)

    if n == 0:
        return {
            "resolved_n": 0,
            "success_n": 0,
            "stop_n": 0,
            "timeout_n": 0,
            "success_pct": np.nan,
            "stop_pct": np.nan,
            "timeout_pct": np.nan,
            "mean_r": np.nan,
            "median_r": np.nan,
            "profit_factor": np.nan,
        }

    counts = frame["outcome_25d"].value_counts()
    r = pd.to_numeric(frame["realized_r"], errors="coerce")

    return {
        "resolved_n": n,
        "success_n": int(counts.get("SUCCESS_25D", 0)),
        "stop_n": int(counts.get("STOP_FIRST", 0)),
        "timeout_n": int(counts.get("TIMEOUT_25D", 0)),
        "success_pct": 100 * counts.get("SUCCESS_25D", 0) / n,
        "stop_pct": 100 * counts.get("STOP_FIRST", 0) / n,
        "timeout_pct": 100 * counts.get("TIMEOUT_25D", 0) / n,
        "mean_r": r.mean(),
        "median_r": r.median(),
        "profit_factor": profit_factor(r),
    }


def cliffs_delta_from_u(u, n1, n2):
    if n1 == 0 or n2 == 0:
        return np.nan

    return (2.0 * u / (n1 * n2)) - 1.0


def compare_feature(values, labels):
    """Compare success vs stop-first and all three outcome groups."""

    temp = pd.DataFrame({
        "x": values,
        "label": labels
    })

    temp["x"] = pd.to_numeric(temp["x"], errors="coerce")
    temp = temp.dropna(subset=["x", "label"])

    success = temp.loc[
        temp.label == "SUCCESS_25D", "x"
    ]

    stopped = temp.loc[
        temp.label == "STOP_FIRST", "x"
    ]

    timeout = temp.loc[
        temp.label == "TIMEOUT_25D", "x"
    ]

    groups = [
        temp.loc[temp.label == k, "x"]
        for k in OUTCOMES
    ]

    out = {
        "success_n_feature": len(success),
        "stop_n_feature": len(stopped),
        "timeout_n_feature": len(timeout),

        "success_median": success.median(),
        "success_q25": success.quantile(.25),
        "success_q75": success.quantile(.75),

        "stop_median": stopped.median(),
        "stop_q25": stopped.quantile(.25),
        "stop_q75": stopped.quantile(.75),

        "timeout_median": timeout.median(),

        "missing_pct": 100 * (
            1 - len(temp) / max(len(labels), 1)
        ),

        "success_minus_stop_median": (
            success.median() - stopped.median()
            if len(success) and len(stopped)
            else np.nan
        ),

        "mann_whitney_p": np.nan,
        "cliffs_delta_success_vs_stop": np.nan,
        "kruskal_3group_p": np.nan,
    }

    if SCIPY_AVAILABLE and len(success) >= 5 and len(stopped) >= 5:
        try:
            u, p = mannwhitneyu(
                success,
                stopped,
                alternative="two-sided"
            )

            out["mann_whitney_p"] = p

            out["cliffs_delta_success_vs_stop"] = (
                cliffs_delta_from_u(
                    u,
                    len(success),
                    len(stopped)
                )
            )

        except Exception:
            pass

    if SCIPY_AVAILABLE and all(len(g) >= 5 for g in groups):
        try:
            out["kruskal_3group_p"] = kruskal(*groups).pvalue
        except Exception:
            pass

    return out


def make_method_summary(df, split_name):

    rows = []

    for method in ["A1", "B", "C"]:

        sub = df[df.entry_method == method]
        total = len(sub)

        for outcome, count in sub.outcome_25d.value_counts(
            dropna=False
        ).items():

            rows.append({
                "split": split_name,
                "entry_method": method,
                "outcome": outcome,
                "count": int(count),
                "pct_of_all_method_records": (
                    100 * count / total if total else np.nan
                ),
            })

        resolved = sub[
            sub.outcome_25d.isin(RESOLVED)
        ]

        rows.append({
            "split": split_name,
            "entry_method": method,
            "outcome": "ALL_RESOLVED_SUMMARY",
            "count": len(resolved),
            "pct_of_all_method_records": (
                100 * len(resolved) / total if total else np.nan
            ),
            **outcome_metrics(resolved),
        })

    return rows


def feature_bin_analysis(is_df, method, feature):
    """Create IS-only five-quantile bins."""

    x = pd.to_numeric(is_df[feature], errors="coerce")

    valid = is_df.loc[x.notna()].copy()

    if len(valid) < 40 or valid[feature].nunique() < 2:
        return []

    try:
        valid["_bin"] = pd.qcut(
            pd.to_numeric(valid[feature], errors="coerce"),
            q=5,
            duplicates="drop"
        )
    except Exception:
        return []

    rows = []

    for bin_label, group in valid.groupby(
        "_bin",
        observed=True
    ):

        resolved = group[
            group.outcome_25d.isin(RESOLVED)
        ]

        metrics = outcome_metrics(resolved)

        rows.append({
            "entry_method": method,
            "feature": feature,
            "is_quantile_bin": str(bin_label),
            "all_records_in_bin": len(group),
            **metrics,
        })

    return rows


def main():

    started = time.time()

    os.makedirs(DATA_DIR, exist_ok=True)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Missing {INPUT_FILE}. "
            "Run Code 1 first and place its CSV in data/."
        )

    print(f"[LOAD] Reading {INPUT_FILE}", flush=True)

    df = pd.read_csv(
        INPUT_FILE,
        low_memory=False
    )

    print(
        f"[LOAD COMPLETE] {len(df):,} rows; "
        f"{len(df.columns)} columns",
        flush=True
    )

    required = {
        "signal_date",
        "entry_method",
        "outcome_25d",
        "realized_r",
        "symbol",
        "event_id"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Trade dataset missing required columns: {sorted(missing)}"
        )

    df["signal_date"] = pd.to_datetime(
        df.signal_date,
        errors="coerce"
    )

    df["realized_r"] = pd.to_numeric(
        df.realized_r,
        errors="coerce"
    )

    df = df.dropna(
        subset=["signal_date"]
    ).copy()

    df["entry_method"] = df.entry_method.astype(str)
    df["outcome_25d"] = df.outcome_25d.astype(str)

    # Chronological split by unique signal dates.
    unique_dates = np.array(
        sorted(df.signal_date.unique())
    )

    if len(unique_dates) < 20:
        raise ValueError(
            "Too few unique signal dates for chronological split."
        )

    cut_index = min(
        max(int(len(unique_dates) * 0.75), 1),
        len(unique_dates) - 1
    )

    cutoff = pd.Timestamp(unique_dates[cut_index])

    df["split"] = np.where(
        df.signal_date < cutoff,
        "IS",
        "OOS"
    )

    is_df = df[df.split == "IS"].copy()
    oos_df = df[df.split == "OOS"].copy()

    print(
        f"[SPLIT] {len(unique_dates)} dates; "
        f"IS before {cutoff.date()} "
        f"({len(is_df):,} rows); "
        f"OOS from {cutoff.date()} "
        f"({len(oos_df):,} rows)",
        flush=True
    )

    # Data-quality and outcome accounting.
    quality_rows = []

    for method in ["A1", "B", "C"]:

        sub = df[df.entry_method == method]

        resolved = sub[
            sub.outcome_25d.isin(RESOLVED)
        ]

        quality_rows.append({

            "entry_method": method,
            "total_records": len(sub),
            "unique_symbols": sub.symbol.nunique(),
            "unique_events": sub.event_id.nunique(),
            "resolved_records": len(resolved),

            "ambiguous_records": int(
                sub.outcome_25d.isin([
                    "AMBIGUOUS",
                    "AMBIGUOUS_ENTRY_DAY"
                ]).sum()
            ),

            "unfilled_records": int(
                (sub.outcome_25d == "UNFILLED_ENTRY").sum()
            ),

            "invalid_risk_records": int(
                (sub.outcome_25d == "INVALID_RISK").sum()
            ),

            "incomplete_records": int(
                sub.outcome_25d.str.startswith("INCOMPLETE").sum()
            ),

            "missing_realized_r_pct": (
                100 * sub.realized_r.isna().mean()
            ),

            "first_signal_date": (
                sub.signal_date.min().date()
                if len(sub) else None
            ),

            "last_signal_date": (
                sub.signal_date.max().date()
                if len(sub) else None
            ),
        })

    quality = pd.DataFrame(quality_rows)

    quality.to_csv(
        os.path.join(DATA_DIR, "code2_data_quality.csv"),
        index=False
    )

    # Outcome summary: all data, IS and OOS.
    summary_rows = []

    for split_name, part in [
        ("ALL", df),
        ("IS", is_df),
        ("OOS", oos_df)
    ]:

        summary_rows.extend(
            make_method_summary(part, split_name)
        )

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        os.path.join(
            DATA_DIR,
            "code2_method_outcome_summary.csv"
        ),
        index=False
    )

    # Feature comparisons use IS only.
    comparison_rows = []
    bin_rows = []

    methods = ["A1", "B", "C"]

    for method in methods:

        part = is_df[
            (is_df.entry_method == method)
            & is_df.outcome_25d.isin(RESOLVED)
        ].copy()

        features = PRE_ENTRY_FEATURES.copy()

        if method == "A1":
            features += A1_SIGNAL_CLOSE_FEATURES

        features = [
            f for f in features
            if f in part.columns
        ]

        print(
            f"[FEATURES] {method}: {len(part):,} "
            f"resolved IS records; "
            f"testing {len(features)} eligible features.",
            flush=True
        )

        for j, feature in enumerate(features, 1):

            vals = pd.to_numeric(
                part[feature],
                errors="coerce"
            )

            if (
                vals.notna().sum() < 20
                or vals.nunique(dropna=True) < 2
            ):
                continue

            stats = compare_feature(
                vals,
                part.outcome_25d
            )

            comparison_rows.append({

                "entry_method": method,
                "feature": feature,
                "is_resolved_n": len(part),
                "feature_nonmissing_n": int(vals.notna().sum()),
                "feature_missing_pct": (
                    100 * vals.isna().mean()
                ),

                **stats,
            })

            bin_rows.extend(
                feature_bin_analysis(
                    part,
                    method,
                    feature
                )
            )

            if j % 10 == 0:
                print(
                    f"[FEATURES] {method}: "
                    f"{j}/{len(features)} checked",
                    flush=True
                )

    comparisons = pd.DataFrame(comparison_rows)

    if not comparisons.empty:

        comparisons["abs_cliffs_delta"] = (
            comparisons.cliffs_delta_success_vs_stop.abs()
        )

        comparisons = comparisons.sort_values(
            ["entry_method", "abs_cliffs_delta"],
            ascending=[True, False]
        )

    comparisons.to_csv(
        os.path.join(
            DATA_DIR,
            "code2_feature_comparison.csv"
        ),
        index=False
    )

    bins = pd.DataFrame(bin_rows)

    bins.to_csv(
        os.path.join(
            DATA_DIR,
            "code2_feature_bins.csv"
        ),
        index=False
    )

    # Chronological split details.
    split_rows = []

    for split_name, part in [
        ("IS", is_df),
        ("OOS", oos_df)
    ]:

        split_rows.append({

            "split": split_name,
            "cutoff_date": cutoff.date(),

            "first_date": (
                part.signal_date.min().date()
                if len(part) else None
            ),

            "last_date": (
                part.signal_date.max().date()
                if len(part) else None
            ),

            "unique_dates": part.signal_date.nunique(),
            "records": len(part),
            "unique_symbols": part.symbol.nunique(),
        })

    pd.DataFrame(split_rows).to_csv(
        os.path.join(
            DATA_DIR,
            "code2_split_summary.csv"
        ),
        index=False
    )

    # Human-readable summary.
    lines = [

        "CODE 2 — BREAKOUT FEATURE ANALYSIS",

        f"Input records: {len(df):,}",
        f"Unique signal dates: {len(unique_dates):,}",
        f"Chronological cutoff: {cutoff.date()}",

        f"IS records: {len(is_df):,}; "
        f"OOS records: {len(oos_df):,}",

        "",
        "OVERALL METHOD RESULTS (resolved outcomes only)",
    ]

    for method in methods:

        sub = df[
            (df.entry_method == method)
            & df.outcome_25d.isin(RESOLVED)
        ]

        m = outcome_metrics(sub)

        lines.append(
            f"{method}: N={m['resolved_n']}, "
            f"success={m['success_pct']:.1f}%, "
            f"stop={m['stop_pct']:.1f}%, "
            f"timeout={m['timeout_pct']:.1f}%, "
            f"MeanR={m['mean_r']:.3f}, "
            f"PF={m['profit_factor']:.3f}"
        )

    lines += [

        "",
        "INTERPRETATION NOTES",

        "- Feature comparison and quantile bins use IS only.",
        "- OOS is reported separately and is not used to choose features or bins.",
        "- B/C exclude signal-session close, volume, delivery, candle and breadth features.",
        "- Mann-Whitney p-values and Cliff's delta compare SUCCESS_25D vs STOP_FIRST.",
        "- Kruskal-Wallis p-values compare all three outcome groups.",
        "- These are observational associations; correlated/repeated trades are not independent.",
        "- No optimal thresholds or strategy combinations are selected in Code 2.",

        f"SciPy statistical tests available: {SCIPY_AVAILABLE}",
        f"Runtime minutes: {(time.time()-started)/60:.2f}",

        "",
        "OUTPUT FILES:",

        "code2_method_outcome_summary.csv",
        "code2_feature_comparison.csv",
        "code2_feature_bins.csv",
        "code2_split_summary.csv",
        "code2_data_quality.csv",
        "code2_analysis_summary.txt",
    ]

    summary_text = "\n".join(lines)

    with open(
        os.path.join(
            DATA_DIR,
            "code2_analysis_summary.txt"
        ),
        "w",
        encoding="utf-8"
    ) as f:

        f.write(summary_text)

    print("\n" + summary_text, flush=True)

    print(
        "\n[COMPLETE] Code 2 analysis finished.",
        flush=True
    )


if __name__ == "__main__":
    main()
