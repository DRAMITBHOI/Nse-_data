#!/usr/bin/env python3
"""Download official NIFTY 50 daily price-index OHLC from NSE Indices.

Writes data/nifty.json in the simple schema consumed by Code 1:
[{time: YYYY-MM-DD, open, high, low, close}, ...].

Requests are chunked below the provider's 365-day limit. Existing data is
replaced only after the full response passes coverage, uniqueness and
freshness checks. This is price-return index data, not TRI.
"""
from __future__ import annotations

import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

OUT = Path("data/nifty.json")
START = date(2021, 1, 1)
ENDPOINT = "https://www.niftyindices.com/Backpage.aspx/getHistoricaldatatabletoString"
HEADERS = {
    "Content-Type": "application/json; charset=UTF-8",
    "X-Requested-With": "XMLHttpRequest",
    "Referer": "https://www.niftyindices.com/reports/historical-data",
    "Origin": "https://www.niftyindices.com",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/127.0 Safari/537.36",
}


def chunks(start: date, end: date):
    cur = start
    while cur <= end:
        nxt = min(cur + timedelta(days=350), end)
        yield cur, nxt
        cur = nxt + timedelta(days=1)


def parse_date(value: str) -> date:
    return datetime.strptime(value.strip(), "%d %b %Y").date()


def main() -> None:
    end = date.today()
    session = requests.Session()
    session.headers.update(HEADERS)
    rows_by_date = {}

    # Warm a first-party session; automated cold requests may receive an HTML challenge.
    try:
        landing = session.get("https://www.niftyindices.com/reports/historical-data", timeout=(5, 20))
        print(f"Landing page bootstrap: HTTP {landing.status_code}, content-type={landing.headers.get('Content-Type')}")
    except requests.RequestException as exc:
        print(f"Landing-page bootstrap unavailable; continuing: {exc}")

    for start, stop in chunks(START, end):
        inner = (
            "{'name':'NIFTY 50',"
            f"'startDate':'{start:%d %b %Y}',"
            f"'endDate':'{stop:%d %b %Y}',"
            "'indexName':'NIFTY 50'}"
        )
        response = session.post(
            ENDPOINT, json={"cinfo": inner}, timeout=(15, 90)
        )
        response.raise_for_status()
        try:
            payload = response.json()
        except requests.exceptions.JSONDecodeError as exc:
            preview = response.text[:500].replace("\\n", " ")
            raise RuntimeError(
                f"Nifty Indices returned non-JSON for {start} to {stop}; "
                f"HTTP {response.status_code}, "
                f"content-type={response.headers.get('Content-Type')}, "
                f"body-prefix={preview!r}"
            ) from exc
        raw = payload.get("d", "[]")
        if isinstance(raw, str):
            if raw.lower() == "false":
                raw = "[]"
            records = json.loads(raw)
        else:
            records = raw

        if not isinstance(records, list):
            raise RuntimeError(f"Unexpected NIFTY 50 response for {start} to {stop}")
        for rec in records:
            dt = parse_date(str(rec.get("HistoricalDate", "")))
            close = float(str(rec.get("CLOSE", "")).replace(",", ""))
            opn = float(str(rec.get("OPEN", close)).replace(",", ""))
            high = float(str(rec.get("HIGH", close)).replace(",", ""))
            low = float(str(rec.get("LOW", close)).replace(",", ""))
            if not (0 < low <= min(opn, close) <= max(opn, close) <= high):
                raise RuntimeError(f"Invalid NIFTY OHLC on {dt}: {rec}")
            rows_by_date[dt.isoformat()] = {
                "time": dt.isoformat(),
                "open": opn,
                "high": high,
                "low": low,
                "close": close,
            }
        time.sleep(0.6)

    rows = [rows_by_date[k] for k in sorted(rows_by_date)]
    if len(rows) < 1000:
        raise RuntimeError(f"NIFTY history too short: {len(rows)} rows")
    first = date.fromisoformat(rows[0]["time"])
    last = date.fromisoformat(rows[-1]["time"])
    if first > date(2021, 2, 1):
        raise RuntimeError(f"NIFTY history starts too late: {first}")
    if (end - last).days > 7:
        raise RuntimeError(f"NIFTY history is stale: last={last}, today={end}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rows, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(OUT)
    print(
        f"Saved {len(rows)} NIFTY 50 daily rows: {first} to {last} "
        f"({OUT}; official NSE Indices price-return close)."
    )


if __name__ == "__main__":
    main()
