#!/usr/bin/env python3
"""Read-only NSE cash non-trading-date audit.

Reads raw cash JSON and the NSE equity holiday calendar. Never edits source data.
Writes row-level and date-level CSV reports plus an update to the audit summary.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

DATA = Path("data")
OUT = DATA / "quality_audit"
CALENDAR = DATA / "nse_equity_holidays_2021_2026.csv"
EXCLUDED = {
    "nifty750.json", "nifty50.json", "nifty.json", "NIFTY.json",
    "NIFTY50.json", "fundamentals.json", "yahoo_fundamentals.json",
    "accuracy_audit_log.json",
}
NON_MARKET_TOKENS = (
    "REPORT", "RESULT", "SCANNER", "WATCHLIST", "LEADERBOARD", "SWEEP",
    "AUDIT", "BACKTEST", "CHAMPION", "HISTORY", "SUMMARY", "PARAMETER",
    "CANDIDATE", "COMPARE", "OPTIMIZATION", "PROGRESS", "TRADES", "PLAN",
)
PRICE_VOLUME = ("open", "high", "low", "close", "volume")
COMPARE_FIELDS = PRICE_VOLUME + ("delivery_vol", "deliv_pct")


def load_calendar():
    closed, special = {}, {}
    with CALENDAR.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["session_type"] == "CLOSED":
                closed[row["date"]] = row["reason"]
            elif row["session_type"] == "SPECIAL_SESSION":
                special[row["date"]] = row["reason"]
    return closed, special


def date_key(row):
    raw = row.get("time")
    if not raw:
        return None
    try:
        return str(raw)[:10] if date.fromisoformat(str(raw)[:10]) else None
    except (TypeError, ValueError):
        return None


def same_value(a, b):
    if a is None or b is None:
        return a is None and b is None
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a).strip() == str(b).strip()


def exact_previous_copy(current, previous):
    return all(same_value(current.get(k), previous.get(k)) for k in COMPARE_FIELDS)


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not CALENDAR.exists():
        raise SystemExit(f"Missing exchange calendar: {CALENDAR}")
    closed, special = load_calendar()
    row_reports, by_date = [], defaultdict(Counter)
    symbol_count = 0
    nontrading_total = 0
    special_rows = 0

    for path in sorted(DATA.glob("*.json")):
        if path.name in EXCLUDED:
            continue
        symbol = path.stem.upper()
        if any(token in symbol for token in NON_MARKET_TOKENS):
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(raw, list) or not raw:
            continue
        dated = []
        for row in raw:
            if not isinstance(row, dict):
                continue
            d = date_key(row)
            if d:
                dated.append((d, row))
        if not dated:
            continue
        dated.sort(key=lambda x: x[0])
        symbol_count += 1
        last_eligible = None
        for d, row in dated:
            weekday = date.fromisoformat(d).weekday()
            is_weekend = weekday >= 5
            is_closed = d in closed
            is_special = d in special
            if is_special:
                special_rows += 1
            # Explicit exchange special sessions override the weekday/weekend
            # rule: valid NSE sessions have occurred on Saturdays and Sundays.
            if is_special or not (is_weekend or is_closed):
                last_eligible = (d, row)
                continue

            nontrading_total += 1
            if is_weekend:
                category = "WEEKEND_ROW"
                reason = "Weekend"
            else:
                category = "NONTRADING_DATE_ROW"
                reason = closed[d]
            prev_date, prev_row = last_eligible if last_eligible else (None, {})
            is_exact = bool(prev_date and exact_previous_copy(row, prev_row))
            candidate_special_date = None
            current_date = date.fromisoformat(d)
            for offset in (1, 2):
                candidate = (current_date - __import__("datetime").timedelta(days=offset)).isoformat()
                if candidate in special:
                    candidate_special_date = candidate
                    break
            if is_exact:
                category = "HOLIDAY_GHOST_EXACT_PREV_SESSION"
            elif candidate_special_date:
                category = "NONTRADING_DATE_ROW_AFTER_SPECIAL_SESSION"
            report = {
                "symbol": symbol,
                "date": d,
                "classification": category,
                "reason": reason,
                "previous_eligible_session": prev_date,
                "candidate_special_session_source_date": candidate_special_date,
                "exact_previous_session_copy": is_exact,
            }
            for field in COMPARE_FIELDS:
                report[field] = row.get(field)
                report["previous_" + field] = prev_row.get(field)
            row_reports.append(report)
            by_date[d][category] += 1
            by_date[d]["TOTAL_NONTRADING_ROWS"] += 1

    OUT.mkdir(parents=True, exist_ok=True)
    fields = [
        "symbol", "date", "classification", "reason",
        "previous_eligible_session", "candidate_special_session_source_date",
        "exact_previous_session_copy",
    ]
    for field in COMPARE_FIELDS:
        fields.extend([field, "previous_" + field])
    write_csv(OUT / "cash_nontrading_date_rows.csv", row_reports, fields)

    summary_rows = []
    for d in sorted(by_date):
        c = by_date[d]
        summary_rows.append({
            "date": d,
            "holiday_or_weekend_rows": c["TOTAL_NONTRADING_ROWS"],
            "exact_previous_session_copies": c["HOLIDAY_GHOST_EXACT_PREV_SESSION"],
            "other_closed_date_rows": c["NONTRADING_DATE_ROW"],
            "weekend_rows": c["WEEKEND_ROW"],
            "rows_after_special_session_candidate": c["NONTRADING_DATE_ROW_AFTER_SPECIAL_SESSION"],
        })
    write_csv(
        OUT / "cash_nontrading_date_summary.csv",
        summary_rows,
        ["date", "holiday_or_weekend_rows", "exact_previous_session_copies",
         "other_closed_date_rows", "weekend_rows", "rows_after_special_session_candidate"],
    )

    summary_path = OUT / "quality_audit_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary["calendar_audit"] = {
        "calendar_file": str(CALENDAR),
        "closed_dates_in_calendar": len(closed),
        "special_session_dates_in_calendar": len(special),
        "cash_symbols_scanned": symbol_count,
        "cash_nontrading_date_rows": nontrading_total,
        "cash_nontrading_dates_with_rows": len(by_date),
        "cash_holiday_ghost_exact_previous_session_rows": sum(
            c["HOLIDAY_GHOST_EXACT_PREV_SESSION"] for c in by_date.values()
        ),
        "cash_closed_date_nonmatching_rows": sum(
            c["NONTRADING_DATE_ROW"] for c in by_date.values()
        ),
        "cash_weekend_rows": sum(c["WEEKEND_ROW"] for c in by_date.values()),
        "cash_rows_after_special_session_candidate": sum(
            c["NONTRADING_DATE_ROW_AFTER_SPECIAL_SESSION"] for c in by_date.values()
        ),
        "cash_special_session_rows": special_rows,
        "classification_note": (
            "Raw source JSON is unchanged. Exact copy compares OHLCV and available "
            "delivery fields against the most recent prior eligible cash session. "
            "SPECIAL_SESSION dates are treated as eligible trading sessions."
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["calendar_audit"], indent=2))


if __name__ == "__main__":
    main()
