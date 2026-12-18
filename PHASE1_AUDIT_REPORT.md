# Phase 1 Repository Audit Report (`DRAMITBHOI/Nse-_data`)
**Generated:** 2026-12-18 18:33:52 UTC

## 1. Directory & File Inventory
| Directory | File Counts by Extension |
| :--- | :--- |
| `.` | `.py`: 11, `.json`: 2 |
| `.github` | `.workflowsyml`: 1 |
| `.github/.github/workflows` | `.yml`: 1 |
| `.github/workflows` | `.yml`: 8 |
| `.github/workflows/.github/workflows/.github/workflows` | `.yml`: 1 |
| `backtest_results` | `.json`: 2, `.csv`: 2, `.md`: 1 |
| `data` | `.json`: 3804, `.csv`: 18, `.md`: 2, `.gz`: 1, `.html`: 1 |
| `data/fno_history` | `.gz`: 72, `.json`: 1 |
| `data/quality_audit` | `.csv`: 4, `.md`: 3, `.json`: 1 |
| `scripts` | `.py`: 3 |

## 2. `data/*.json` Universe Breakdown
- **Total JSON files in `data/`:** 3804
- **Equity candidates (after regex filter):** 3553
- **Filtered non-equities (ETFs / BEES / LIQUID / GSEC / -RE / -BE):** 251
- **Corrupt or empty JSON files:** 1
- **Files containing Delivery columns (`DELIV_QTY`/`DELIV_PER`):** 0
- **Detected JSON structures:** `{'list_of_dicts': 3752, 'single_dict': 50, 'date_keyed_dict': 2}`
- **Top-level metadata keys seen:** `[]`
- **Row keys seen:** `['9D Avg Volume', '9D Deliv Cr/Day', 'Accumulation_Ratio', 'Active Span', 'Active_MultiDay_Watchlist', 'Active_Positions', 'Active_Positions_Count', 'Alert1_Sent', 'Alert2_Sent', 'Alerts', 'Audit Date', 'Audit_Date', 'Audit_Period', 'Audit_Timestamp', 'Average Post-Breakout Run', 'Average_Gain_Per_Win_%', 'Average_Holding_Period', 'Average_Loss_%', 'Average_Loss_Per_Loss_%', 'Average_Return_Per_Trade_%', 'Average_Win_%', 'Avg Detected Base', 'Avg Duration (Days)', 'Avg Gain %', 'Avg Loss %', 'Avg Post-Breakout Run', 'Avg_Holding_Period', 'Backtest Period', 'Backtest Timestamp', 'Base_Spread', 'Baseline Configuration', 'Baseline Definition', 'Benchmark_Highs', 'Breakouts_All_Day', 'Bucket Breakdown', 'Candidates', 'Category', 'Clearance_Pct', 'Coiling', 'Coiling_Watchlist', 'Combined Metrics', 'Comparison Summary', 'Configuration', 'Consecutive_Hits', 'Cumulative_Metrics', 'Daily_History', 'Date', 'Delivery_Surge', 'Distribution_Rule_Comparison', 'Divergence Span', 'Duration (Days)', 'Duration Sec', 'EOD_Summary_Sent', 'Elapsed_Minutes', 'Execution Duration Sec', 'Execution Logs', 'Exit_2_2_Calibrated', 'Exit_2_Original', 'Exit_Breakdown', 'Exit_Engines', 'Exit_Reason_Breakdown', 'Factors Analyzed', 'Fresh_Triggers', 'Fresh_Triggers_Count', 'Generated At', 'Generated Timestamp', 'Hit +15% Before -7% (Success %)', 'Hit +15% First (Win %)', 'Hit -7% Stop First', 'Hit -7% Stop First (Failure %)', 'Industry', 'LTP (₹)', 'Last_Updated', 'Latest_Day_Matrix', 'Latest_Ground_Truth', 'Latest_Session_Date', 'Leaderboards', 'Losers_Avg_Holding', 'Losers_Cut_Avg', 'Losing_Trades', 'Master_Confirmed_Breakouts', 'Max_Gain_%', 'Max_Gain_Single_Trade', 'Max_Gain_Symbol', 'Max_Loss_%', 'Max_Loss_Single_Trade', 'Max_Loss_Symbol', 'Median Post-Breakout Run', 'Metrics', 'Min Base Constraint', 'Net_Cumulative_Return_%', 'Nifty50_Intraday_%', 'OBV Gain %', 'Optimal Configuration', 'Optimizer Timestamp', 'P/E', 'Payoff_Ratio', 'Price Drop %', 'Profit Factor', 'Profit_Factor', 'Pure_20_EMA', 'Range_Closeness', 'Rank Config', 'Recent Optimal Trades', 'Recent Trades', 'Recent Trades Absorption', 'Recent Trades Mode 1', 'Recent Trades Mode 2', 'Recent Trades Sample', 'Recent Trades Scan A', 'Report', 'Required Dot Density', 'Results', 'Risk %', 'Sample Outliers', 'Sample Trades', 'Sample Trades (Variant 1)', 'Sample Trades (Variant 2)', 'Sample Trades (Variant 3)', 'Sample_Triggers', 'Scan Timestamp', 'Scan_Timestamp', 'Sensitivity Run Time', 'Shelf_Spread', 'Signal', 'Stop Loss (₹)', 'Strategy Config', 'Strategy_Specs', 'Strongest Timeframe', 'Summary', 'Summary Metrics', 'Swing High (₹)', 'Symbol', 'Target Universe', 'Target_Universe', 'Timestamp', 'Top 10 Optimal Strategies', 'Top 20 Win Rate Presets', 'Top 25 Leaderboard', 'Top Ranked Presets', 'Top_10_Compounders', 'Top_15_Exit_2_2_Winners', 'Total Candidates', 'Total Combinations Tested', 'Total Found', 'Total Live Candidates', 'Total Models Tested', 'Total Permutations Tested', 'Total Presets Tested', 'Total Setups', 'Total Triggers', 'Total Universe Tested', 'Total_Breakouts', 'Total_Sessions_Audited', 'Total_Trades', 'Total_Triggers_Analyzed', 'Trades', 'Universe', 'Universe Size', 'VDU_Depth', 'Valid Candidates', 'Viable Configurations Count', 'Visualizer Data', 'Watchlist', 'Watchlist_Count', 'Win Rate %', 'Win_Rate_%', 'Winners_Avg_Holding', 'Winners_Held_Avg', 'Winning_Trades', 'Yearly Performance', '_date_key', 'active_trailing_positions', 'active_triggers', 'added_date', 'baseline_win_rate', 'baseline_win_rate_pct', 'category', 'close', 'coiling_watchlist', 'conviction_score_buckets', 'deliv_pct', 'deliv_pct_reported', 'deliv_pct_source', 'delivery_vol', 'delivery_vol_reported', 'delivery_vol_source', 'engine', 'entry_date', 'entry_price', 'exit_alert_sent', 'exit_comparisons', 'exit_model_benchmarks', 'exit_price', 'exit_reason', 'feature_metrics', 'fresh_triggers', 'hard_sl', 'head_to_head_totals', 'high', 'industry', 'iteration', 'last_atr', 'last_close', 'last_completed_date', 'low', 'market_cap_comparison', 'market_regime', 'max_allowed_open', 'open', 'peak_close', 'peak_gain_%', 'pivot_ceiling', 'pre_breakout_watch', 'price', 'qty', 'qualified', 'qualify_date', 'recent_trades_run3', 'recent_trades_run5', 'reclaim_comparisons', 'regime_comparison', 'report_generated', 'risk_%', 'scan_time', 'scan_time_utc', 'setup', 'shelf_high', 'shelf_spread_%', 'status', 'stop_loss', 'symbol', 'time', 'total_breakouts_analyzed', 'total_setups', 'total_tickers_scanned', 'total_triggers', 'total_watchlist', 'trail_type', 'universe', 'vdu_ratio', 'vdu_under_count', 'volume']`

### Top 10 Latest Update Dates Across `data/*.json`
| Last Recorded Date | Number of Symbols |
| :--- | :--- |
| `2026-09-04` | 3 |
| `AGARWALEYE` | 1 |
| `UNIINFO` | 1 |
| `2026-10-28` | 1 |
| `2026-11-10` | 1 |
| `2026-11-17` | 1 |
| `2026-10-29` | 1 |
| `2026-10-30` | 1 |
| `2026-10-20` | 1 |

### Earliest History Months (YYYY-MM) Across `data/*.json`
| Earliest Month | Number of Symbols |
| :--- | :--- |
| `2026-09` | 3 |
| `2026-10` | 4 |
| `2026-11` | 2 |
| `AGARWAL` | 1 |
| `SRIKPRI` | 1 |

## 3. Sample JSON Schema (`data/ABB.json`)
- **Structure:** `list_of_dicts` (1543 rows)
- **Metadata:** `{}`
```json
// First Row:
{
  "time": "2021-01-01",
  "open": 1212.0,
  "high": 1238.5,
  "low": 1212.0,
  "close": 1232.7,
  "volume": 95451,
  "delivery_vol": 53210,
  "deliv_pct": 55.8
}
// Last Row:
{
  "time": "2026-12-18",
  "open": 7600.0,
  "high": 7670.0,
  "low": 7507.5,
  "close": 7507.5,
  "volume": 300950,
  "delivery_vol": 140902,
  "deliv_pct": 46.8,
  "delivery_vol_reported": true,
  "deliv_pct_reported": true,
  "delivery_vol_source": "NSE_REPORTED",
  "deliv_pct_source": "NSE_REPORTED"
}
```

## 4. Corporate Action (Split/Bonus) Check
Checked benchmark symbols (`TATASTEEL`, `VBL`, `INFY`, `WIPRO`, `TRENT`, `HDFCBANK`, `TCS`, `ITC`, `BAJFINANCE`) for single-day close jumps/drops >= 40%:
> **No >=40% single-day jumps detected** among the checked symbols (either already split/bonus-adjusted, or column names did not match auto-detection—verify the sample row keys above).

## 5. Detected F&O, Fundamentals & Index Files
### F&O Related Files
- `.github/workflows/fno_coverage_audit.yml`
- `.github/workflows/wf_fno_sync.yml`
- `build_fno_history.py`
- `data/fno_history/fno_2021_01.csv.gz`
- `data/fno_history/fno_2021_02.csv.gz`
- `data/fno_history/fno_2021_03.csv.gz`
- `data/fno_history/fno_2021_04.csv.gz`
- `data/fno_history/fno_2021_05.csv.gz`
- `data/fno_history/fno_2021_06.csv.gz`
- `data/fno_history/fno_2021_07.csv.gz`
- `data/fno_history/fno_2021_08.csv.gz`
- `data/fno_history/fno_2021_09.csv.gz`
- `data/fno_history/fno_2021_10.csv.gz`
- `data/fno_history/fno_2021_11.csv.gz`
- `data/fno_history/fno_2021_12.csv.gz`
- `data/fno_history/fno_2022_01.csv.gz`
- `data/fno_history/fno_2022_02.csv.gz`
- `data/fno_history/fno_2022_03.csv.gz`
- `data/fno_history/fno_2022_04.csv.gz`
- `data/fno_history/fno_2022_05.csv.gz`
- `data/fno_history/fno_2022_06.csv.gz`
- `data/fno_history/fno_2022_07.csv.gz`
- `data/fno_history/fno_2022_08.csv.gz`
- `data/fno_history/fno_2022_09.csv.gz`
- `data/fno_history/fno_2022_10.csv.gz`
- `data/fno_history/fno_2022_11.csv.gz`
- `data/fno_history/fno_2022_12.csv.gz`
- `data/fno_history/fno_2023_01.csv.gz`
- `data/fno_history/fno_2023_02.csv.gz`
- `data/fno_history/fno_2023_03.csv.gz`
- `data/fno_history/fno_2023_04.csv.gz`
- `data/fno_history/fno_2023_05.csv.gz`
- `data/fno_history/fno_2023_06.csv.gz`
- `data/fno_history/fno_2023_07.csv.gz`
- `data/fno_history/fno_2023_08.csv.gz`
- `data/fno_history/fno_2023_09.csv.gz`
- `data/fno_history/fno_2023_10.csv.gz`
- `data/fno_history/fno_2023_11.csv.gz`
- `data/fno_history/fno_2023_12.csv.gz`
- `data/fno_history/fno_2024_01.csv.gz`
- `data/fno_history/fno_2024_02.csv.gz`
- `data/fno_history/fno_2024_03.csv.gz`
- `data/fno_history/fno_2024_04.csv.gz`
- `data/fno_history/fno_2024_05.csv.gz`
- `data/fno_history/fno_2024_06.csv.gz`
- `data/fno_history/fno_2024_07.csv.gz`
- `data/fno_history/fno_2024_08.csv.gz`
- `data/fno_history/fno_2024_09.csv.gz`
- `data/fno_history/fno_2024_10.csv.gz`
- `data/fno_history/fno_2024_11.csv.gz`
- `data/fno_history/fno_2024_12.csv.gz`
- `data/fno_history/fno_2025_01.csv.gz`
- `data/fno_history/fno_2025_02.csv.gz`
- `data/fno_history/fno_2025_03.csv.gz`
- `data/fno_history/fno_2025_04.csv.gz`
- `data/fno_history/fno_2025_05.csv.gz`
- `data/fno_history/fno_2025_06.csv.gz`
- `data/fno_history/fno_2025_07.csv.gz`
- `data/fno_history/fno_2025_08.csv.gz`
- `data/fno_history/fno_2025_09.csv.gz`
- `data/fno_history/fno_2025_10.csv.gz`
- `data/fno_history/fno_2025_11.csv.gz`
- `data/fno_history/fno_2025_12.csv.gz`
- `data/fno_history/fno_2026_01.csv.gz`
- `data/fno_history/fno_2026_02.csv.gz`
- `data/fno_history/fno_2026_03.csv.gz`
- `data/fno_history/fno_2026_04.csv.gz`
- `data/fno_history/fno_2026_05.csv.gz`
- `data/fno_history/fno_2026_06.csv.gz`
- `data/fno_history/fno_2026_07.csv.gz`
- `data/fno_history/fno_2026_08.csv.gz`
- `data/fno_history/fno_2026_09.csv.gz`
- `data/fno_history/fno_2026_10.csv.gz`
- `data/fno_history/fno_2026_11.csv.gz`
- `data/fno_history/fno_2026_12.csv.gz`
- `data/fno_history/manifest.json`
- `data/quality_audit/fno_coverage_status.md`
- `sync_fno_history_v2.py`

### Fundamentals Related Files
- `.github/workflows/update_fundamentals.yml`
- `update_fundamentals.py`

### Nifty 750 / Index Files
- `.github/workflows/wf_su750.yml`
- `.github/workflows/wf_suN750.yml`
- `Swing_ultra750.py`
- `Swing_ultraN750.py`
- `swing_ultra750_results.json`
- `swing_ultraN750_results.json`
- `update_nifty_benchmark.py`

### Scripts & Workflows
- `.github/.github/workflows/wf_scan_gap.yml`
- `.github/workflows/.github/workflows/.github/workflows/daily_scan.yml`
- `.github/workflows/daily_stock_update.yml`
- `.github/workflows/fno_coverage_audit.yml`
- `.github/workflows/init.yml`
- `.github/workflows/phase1_audit.yml`
- `.github/workflows/update_fundamentals.yml`
- `.github/workflows/wf_fno_sync.yml`
- `.github/workflows/wf_su750.yml`
- `.github/workflows/wf_suN750.yml`
- `Swing_ultra750.py`
- `Swing_ultraN750.py`
- `audit_data.py`
- `build_fno_history.py`
- `init_history.py`
- `intraday_live_scanner.py`
- `phase1_repo_audit.py`
- `scripts/analyze_v_reversal_distributions.py`
- `scripts/derive_launchpad_dataset.py`
- `scripts/derive_v_reversal_dataset.py`
- `sync_fno_history_v2.py`
- `update_all_stocks.py`
- `update_fundamentals.py`
- `update_nifty_benchmark.py`
