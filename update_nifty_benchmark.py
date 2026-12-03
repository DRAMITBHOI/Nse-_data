#!/usr/bin/env python3
"""Download and validate NIFTY 50 daily OHLC for relative-strength features.

Primary fallback source: Yahoo Finance chart endpoint for ^NSEI. This is an
unofficial distribution of the NIFTY 50 price index, not TRI. The downloader
uses bounded date chunks, validates OHLC/date coverage, and only replaces the
existing file after the entire history passes validation.
"""
from __future__ import annotations

import json
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import requests

OUT = Path("data/nifty.json")
START = date(2021, 1, 1)
TICKER = "^NSEI"
ENDPOINT = "https://query1.finance.yahoo.com/v8/finance/chart/" + quote(TICKER, safe="")
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
    "Accept": "application/json,text/plain,*/*",
}


def chunks(start: date, end: date):
    cur = start
    while cur <= end:
        nxt = min(cur + timedelta(days=350), end)
        yield cur, nxt
        cur = nxt + timedelta(days=1)


def main() -> None:
    end = date.today()
    session = requests.Session()
    session.headers.update(HEADERS)
    rows_by_date = {}

    for start, stop in chunks(START, end):
        # Yahoo's period2 is exclusive; add one day to include stop.
        params = {
            "period1": int(datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc).timestamp()),
            "period2": int(datetime.combine(stop + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc).timestamp()),
            "interval": "1d",
            "events": "history",
        }
        response = session.get(ENDPOINT, params=params, timeout=(15, 60))
        response.raise_for_status()
        try:
            payload = response.json()
        except requests.exceptions.JSONDecodeError as exc:
            raise RuntimeError(
                f"Yahoo Finance returned non-JSON for {start} to {stop}; "
                f"HTTP {response.status_code}, content-type={response.headers.get('Content-Type')}, "
                f"body-prefix={response.text[:300]!r}"
            ) from exc

        result = (payload.get("chart") or {}).get("result")
        error = (payload.get("chart") or {}).get("error")
        if error or not result:
            raise RuntimeError(f"Yahoo Finance returned no chart data for {start} to {stop}: {error}")
        item = result[0]
        timestamps = item.get("timestamp") or []
        quote_data = item.get("indicators", {}).get("quote", [{}])[0]
        arrays = [quote_data.get(k) or [] for k in ("open", "high", "low", "close")]
        if any(len(a) != len(timestamps) for a in arrays):
            raise RuntimeError(f"Yahoo OHLC array length mismatch for {start} to {stop}")

        for ts, opn, high, low, close in zip(timestamps, *arrays):
            if any(v is None for v in (opn, high, low, close)):
                continue
            dt = datetime.fromtimestamp(int(ts), tz=timezone.utc).date()
            if not (0 < low <= min(opn, close) <= max(opn, close) <= high):
                raise RuntimeError(f"Invalid NIFTY OHLC on {dt}: {(opn, high, low, close)}")
            rows_by_date[dt.isoformat()] = {
                "time": dt.isoformat(),
                "open": round(float(opn), 4),
                "high": round(float(high), 4),
                "low": round(float(low), 4),
                "close": round(float(close), 4),
            }
        print(f"Fetched {start} to {stop}: {len(timestamps)} daily bars")
        time.sleep(1.0)

    rows = [rows_by_date[k] for k in sorted(rows_by_date)]
    if len(rows) < 1200:
        raise RuntimeError(f"NIFTY history too short: {len(rows)} rows")
    first = date.fromisoformat(rows[0]["time"])
    last = date.fromisoformat(rows[-1]["time"])
    if first > date(2021, 2, 1):
        raise RuntimeError(f"NIFTY history starts too late: {first}")
    if (end - last).days > 7:
        raise RuntimeError(f"NIFTY history is stale: last={last}, today={end}")
    if len(rows) != len(rows_by_date):
        raise RuntimeError("Duplicate NIFTY dates detected")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rows, separators=(",", ":")) + "\\n", encoding="utf-8")
    tmp.replace(OUT)
    print(
        f"Saved {len(rows)} NIFTY 50 daily rows: {first} to {last} "
        f"({OUT}; Yahoo Finance ^NSEI price-index OHLC, not TRI)."
    )


if __name__ == "__main__":
    main()
