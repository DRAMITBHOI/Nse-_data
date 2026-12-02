# Calendar-aware cash audit implementation status

Date: 2026-12-02

## Implemented

- Added `audit_nontrading_dates.py` at repository root in commit `1670128c539ee8cbb3d02a393a40ac69a566e949`.
- The script reads the existing raw cash JSON files and `data/nse_equity_holidays_2021_2026.csv`.
- Full-closure dates and weekends are treated as non-trading dates.
- `SPECIAL_SESSION` dates (Muhurat sessions) remain eligible trading sessions.
- Each non-trading row is compared with the most recent prior eligible cash session using OHLCV and available delivery fields.
- Outputs are designed to be written to:
  - `data/quality_audit/cash_nontrading_date_rows.csv`
  - `data/quality_audit/cash_nontrading_date_summary.csv`
  - updated `data/quality_audit/quality_audit_summary.json`
- Raw source JSON files are never modified.
- Added `.github/workflows/calendar_cash_audit.yml` in commit `03af4e439e9afcd70494b260b81eadcbefa4e8de` to run the audit and upload those reports as a workflow artifact.

## Execution status

The workflow file and script are present on the default branch, but the GitHub workflow-run lookup returned no run for either commit. Therefore **the audit has not yet been verified as executed** and no date-level result counts are claimed.

Next: establish why the Actions run was not created or invoke the workflow manually once Actions is available; inspect the generated artifact and validate counts before using the results in strategy research.
