#!/usr/bin/env python3
"""
Build a compact, normalized daily NSE F&O history from official NSE bhavcopies.

Coverage: 2021-01-01 onward.
Legacy bhavcopy is used through 2024-07-05; UDiFF is used from 2024-07-08.
Stores every stock/index futures expiry and expiry-level options positioning
summaries (total and within +/-5% of the underlying) in monthly gzip CSV files.

The existing data/fno_history.json is deliberately left untouched for backward
compatibility with older experiments.
"""
from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path("data")
STORE_DIR = DATA_DIR / "fno_history"
MANIFEST_PATH = STORE_DIR / "manifest.json"
DEFAULT_START = date(2021, 1, 1)
UDIFF_START = date(2024, 7, 8)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/127.0 Safari/537.36",
    "Accept": "text/csv,application/zip,application/octet-stream,*/*",
    "Referer": "https://www.nseindia.com/",
}

INSTRUMENT_MAP = {
    "IDF": "FUTIDX", "IDO": "OPTIDX",
    "STF": "FUTSTK", "STO": "OPTSTK",
}
ALLOWED_INSTRUMENTS = {"FUTIDX", "OPTIDX", "FUTSTK", "OPTSTK"}

OUTPUT_COLUMNS = [
    "trade_date", "symbol", "instrument", "expiry", "source_format",
    "underlying_close", "close", "settle", "contracts", "turnover",
    "open_interest", "oi_change", "lot_size",
    "call_oi", "put_oi", "call_oi_change", "put_oi_change",
    "call_contracts", "put_contracts", "call_turnover", "put_turnover",
    "atm5_call_oi", "atm5_put_oi", "atm5_call_oi_change",
    "atm5_put_oi_change", "atm5_call_contracts", "atm5_put_contracts",
    "pcr_oi",
]


def month_dates(start: date, end: date):
    cur = date(start.year, start.month, 1)
    while cur <= end:
        next_month = date(cur.year + (cur.month == 12), 1 if cur.month == 12 else cur.month + 1, 1)
        yield cur, min(end, next_month - timedelta(days=1))
        cur = next_month


def archive_urls(day: date) -> list[str]:
    if day >= UDIFF_START:
        filename = f"BhavCopy_NSE_FO_0_0_0_{day:%Y%m%d}_F_0000.csv.zip"
        suffix = f"content/fo/{filename}"
    else:
        mon = day.strftime("%b").upper()
        filename = f"fo{day:%d}{mon}{day:%Y}bhav.csv.zip"
        suffix = f"content/historical/DERIVATIVES/{day:%Y}/{mon}/{filename}"
    return [
        f"https://archives.nseindia.com/{suffix}",
        f"https://nsearchives.nseindia.com/{suffix}",
    ]


def fetch_bhavcopy(day: date, session: requests.Session):
    """Return (dataframe, source_format), or (None, 'no_archive') for NSE 404s."""
    all_hosts_404 = True
    last_error = None
    for url in archive_urls(day):
        for attempt in range(3):
            try:
                response = session.get(url, headers=HEADERS, timeout=50)
                if response.status_code == 404:
                    break
                all_hosts_404 = False
                if response.status_code != 200:
                    last_error = f"HTTP {response.status_code} for {url}"
                    if response.status_code in (429, 500, 502, 503, 504):
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    break
                if not response.content.startswith(b"PK"):
                    last_error = f"Non-ZIP response for {url}"
                    time.sleep(1.0 * (attempt + 1))
                    continue
                with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                    csv_names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
                    if not csv_names:
                        raise ValueError(f"No CSV member in NSE archive: {url}")
                    with archive.open(csv_names[0]) as member:
                        frame = pd.read_csv(member, low_memory=False)
                cols = {str(c).strip().upper() for c in frame.columns}
                if "TCKRSYMB" in cols and "FININSTRMTP" in cols:
                    return frame, "UDIFF"
                if "SYMBOL" in cols and "INSTRUMENT" in cols:
                    return frame, "LEGACY"
                raise ValueError(f"Unrecognized NSE F&O schema for {day}: {list(frame.columns)[:12]}")
            except (requests.RequestException, zipfile.BadZipFile, ValueError) as exc:
                all_hosts_404 = False
                last_error = str(exc)
                time.sleep(1.0 * (attempt + 1))
    if all_hosts_404:
        return None, "no_archive"
    raise RuntimeError(f"Could not download valid NSE F&O bhavcopy for {day}: {last_error}")


def normalize_bhavcopy(raw: pd.DataFrame, day: date, source_format: str) -> pd.DataFrame:
    raw = raw.copy()
    raw.columns = [str(c).strip().upper() for c in raw.columns]

    if source_format == "UDIFF":
        instrument = raw["FININSTRMTP"].astype(str).str.strip().map(INSTRUMENT_MAP)
        out = pd.DataFrame({
            "trade_date": day.isoformat(),
            "symbol": raw["TCKRSYMB"].astype(str).str.strip().str.upper(),
            "instrument": instrument,
            "expiry": pd.to_datetime(raw["XPRYDT"], errors="coerce").dt.strftime("%Y-%m-%d"),
            "option_type": raw.get("OPTNTP", pd.Series("", index=raw.index)).astype(str).str.strip().str.upper(),
            "strike": pd.to_numeric(raw.get("STRKPRIC", 0), errors="coerce"),
            "open": pd.to_numeric(raw.get("OPNPRIC", 0), errors="coerce"),
            "high": pd.to_numeric(raw.get("HGHPRIC", 0), errors="coerce"),
            "low": pd.to_numeric(raw.get("LWPRIC", 0), errors="coerce"),
            "close": pd.to_numeric(raw.get("CLSPRIC", 0), errors="coerce"),
            "settle": pd.to_numeric(raw.get("STTLMPRIC", 0), errors="coerce"),
            "contracts": pd.to_numeric(raw.get("TTLTRADGVOL", 0), errors="coerce"),
            "turnover": pd.to_numeric(raw.get("TTLTRFVAL", 0), errors="coerce"),
            "oi": pd.to_numeric(raw.get("OPNINTRST", 0), errors="coerce"),
            "oi_change": pd.to_numeric(raw.get("CHNGINOPNINTRST", 0), errors="coerce"),
            "underlying_close": pd.to_numeric(raw.get("UNDRLYGPRIC", 0), errors="coerce"),
            "lot_size": pd.to_numeric(raw.get("NEWBRDLOTQTY", 0), errors="coerce"),
        })
    else:
        out = pd.DataFrame({
            "trade_date": day.isoformat(),
            "symbol": raw["SYMBOL"].astype(str).str.strip().str.upper(),
            "instrument": raw["INSTRUMENT"].astype(str).str.strip().str.upper(),
            "expiry": pd.to_datetime(raw["EXPIRY_DT"], errors="coerce", dayfirst=True).dt.strftime("%Y-%m-%d"),
            "option_type": raw.get("OPTION_TYP", pd.Series("", index=raw.index)).astype(str).str.strip().str.upper(),
            "strike": pd.to_numeric(raw.get("STRIKE_PR", 0), errors="coerce"),
            "open": pd.to_numeric(raw.get("OPEN", 0), errors="coerce"),
            "high": pd.to_numeric(raw.get("HIGH", 0), errors="coerce"),
            "low": pd.to_numeric(raw.get("LOW", 0), errors="coerce"),
            "close": pd.to_numeric(raw.get("CLOSE", 0), errors="coerce"),
            "settle": pd.to_numeric(raw.get("SETTLE_PR", 0), errors="coerce"),
            "contracts": pd.to_numeric(raw.get("CONTRACTS", 0), errors="coerce"),
            "turnover": pd.to_numeric(raw.get("VAL_INLAKH", 0), errors="coerce") * 100000.0,
            "oi": pd.to_numeric(raw.get("OPEN_INT", 0), errors="coerce"),
            "oi_change": pd.to_numeric(raw.get("CHG_IN_OI", 0), errors="coerce"),
            "underlying_close": float("nan"),
            "lot_size": float("nan"),
        })

    numeric = ["strike", "open", "high", "low", "close", "settle", "contracts",
               "turnover", "oi", "oi_change", "underlying_close", "lot_size"]
    for col in numeric:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["contracts"] = out["contracts"].fillna(0)
    out["oi"] = out["oi"].fillna(0)
    out["oi_change"] = out["oi_change"].fillna(0)
    out = out[out["instrument"].isin(ALLOWED_INSTRUMENTS)]
    out = out[(out["symbol"] != "") & out["expiry"].notna()]
    out = out[(out["contracts"] > 0) | (out["oi"] > 0)]
    return out


def summarize_day(raw: pd.DataFrame, day: date, source_format: str) -> pd.DataFrame:
    data = normalize_bhavcopy(raw, day, source_format)
    if data.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    result = []
    futures = data[data["instrument"].isin(["FUTSTK", "FUTIDX"])].copy()
    options = data[data["instrument"].isin(["OPTSTK", "OPTIDX"])].copy()

    near_future = {}
    for (symbol, instrument), group in futures.groupby(["symbol", "instrument"]):
        ordered = group.sort_values("expiry")
        if not ordered.empty:
            near_future[(symbol, instrument)] = float(ordered.iloc[0]["close"] or 0)

    for row in futures.itertuples(index=False):
        result.append({
            "trade_date": day.isoformat(), "symbol": row.symbol,
            "instrument": row.instrument, "expiry": row.expiry,
            "source_format": source_format,
            "underlying_close": row.underlying_close if pd.notna(row.underlying_close) else row.close,
            "close": row.close, "settle": row.settle, "contracts": row.contracts,
            "turnover": row.turnover, "open_interest": row.oi,
            "oi_change": row.oi_change, "lot_size": row.lot_size,
        })

    if not options.empty:
        for (symbol, instrument, expiry), group in options.groupby(["symbol", "instrument", "expiry"]):
            fut_type = "FUTSTK" if instrument == "OPTSTK" else "FUTIDX"
            underlying_values = group["underlying_close"].dropna()
            underlying_values = underlying_values[underlying_values > 0]
            underlying = float(underlying_values.iloc[0]) if not underlying_values.empty else near_future.get((symbol, fut_type), float("nan"))

            calls = group[group["option_type"] == "CE"]
            puts = group[group["option_type"] == "PE"]
            if pd.notna(underlying) and underlying > 0:
                atm = (group["strike"] > 0) & ((group["strike"] / underlying - 1.0).abs() <= 0.05)
                atm_calls = group[atm & (group["option_type"] == "CE")]
                atm_puts = group[atm & (group["option_type"] == "PE")]
            else:
                atm_calls = group.iloc[0:0]
                atm_puts = group.iloc[0:0]

            call_oi = float(calls["oi"].sum())
            put_oi = float(puts["oi"].sum())
            result.append({
                "trade_date": day.isoformat(), "symbol": symbol,
                "instrument": instrument, "expiry": expiry,
                "source_format": source_format, "underlying_close": underlying,
                "call_oi": call_oi, "put_oi": put_oi,
                "call_oi_change": float(calls["oi_change"].sum()),
                "put_oi_change": float(puts["oi_change"].sum()),
                "call_contracts": float(calls["contracts"].sum()),
                "put_contracts": float(puts["contracts"].sum()),
                "call_turnover": float(calls["turnover"].sum()),
                "put_turnover": float(puts["turnover"].sum()),
                "atm5_call_oi": float(atm_calls["oi"].sum()),
                "atm5_put_oi": float(atm_puts["oi"].sum()),
                "atm5_call_oi_change": float(atm_calls["oi_change"].sum()),
                "atm5_put_oi_change": float(atm_puts["oi_change"].sum()),
                "atm5_call_contracts": float(atm_calls["contracts"].sum()),
                "atm5_put_contracts": float(atm_puts["contracts"].sum()),
                "pcr_oi": (put_oi / call_oi) if call_oi > 0 else None,
            })

    frame = pd.DataFrame(result)
    return frame.reindex(columns=OUTPUT_COLUMNS)


def atomic_json(path: Path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    temp.replace(path)


def load_manifest():
    if not MANIFEST_PATH.exists():
        return {"schema_version": 1, "coverage": {}}
    try:
        obj = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if not isinstance(obj.get("coverage"), dict):
            obj["coverage"] = {}
        return obj
    except Exception:
        raise RuntimeError(f"Could not read existing F&O manifest: {MANIFEST_PATH}")


def load_partition(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    frame = pd.read_csv(path, compression="gzip", low_memory=False)
    return frame.reindex(columns=OUTPUT_COLUMNS)


def save_partition(frame: pd.DataFrame, path: Path):
    if frame.empty:
        if path.exists():
            path.unlink()
        return
    frame = frame.reindex(columns=OUTPUT_COLUMNS)
    frame = frame.sort_values(["trade_date", "symbol", "instrument", "expiry"])
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False, compression="gzip")
    temp.replace(path)


def run(start: date, end: date, recheck_days: int):
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    coverage = manifest["coverage"]
    cutoff = end - timedelta(days=max(0, recheck_days))
    session = requests.Session()
    session.headers.update(HEADERS)

    total_downloaded = 0
    total_no_archive = 0
    total_rows = 0

    for month_start, month_end in month_dates(start, end):
        partition_path = STORE_DIR / f"fno_{month_start:%Y_%m}.csv.gz"
        partition = load_partition(partition_path)
        dates = []
        cur = max(start, month_start)
        last = min(end, month_end)
        while cur <= last:
            if cur.weekday() < 5:
                dates.append(cur)
            cur += timedelta(days=1)

        changed = False
        for day in dates:
            key = day.isoformat()
            existing_status = coverage.get(key, {}).get("status")
            force_recheck = day >= cutoff
            if existing_status in {"downloaded", "no_archive"} and not force_recheck:
                continue

            raw, source_format = fetch_bhavcopy(day, session)
            partition = partition[partition["trade_date"].astype(str) != key]
            if raw is None:
                coverage[key] = {"status": "no_archive", "checked_at": datetime.utcnow().isoformat(timespec="seconds") + "Z"}
                total_no_archive += 1
            else:
                daily = summarize_day(raw, day, source_format)
                if daily.empty:
                    coverage[key] = {"status": "empty_file", "rows": 0, "source_format": source_format,
                                     "checked_at": datetime.utcnow().isoformat(timespec="seconds") + "Z"}
                else:
                    partition = pd.concat([partition, daily], ignore_index=True)
                    coverage[key] = {"status": "downloaded", "rows": int(len(daily)), "source_format": source_format,
                                     "checked_at": datetime.utcnow().isoformat(timespec="seconds") + "Z"}
                    total_downloaded += 1
                    total_rows += len(daily)
                changed = True
            changed = True
            print(f"{key}: {coverage[key]['status']} ({coverage[key].get('rows', 0)} normalized rows)")
            time.sleep(0.20)

        if changed:
            save_partition(partition, partition_path)
            manifest["schema_version"] = 1
            manifest["coverage"] = coverage
            manifest["updated_at_utc"] = datetime.utcnow().isoformat(timespec="seconds") + "Z"
            atomic_json(MANIFEST_PATH, manifest)
            print(f"Saved {partition_path.name}: {len(partition):,} rows")

    manifest["coverage"] = coverage
    manifest["updated_at_utc"] = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    atomic_json(MANIFEST_PATH, manifest)
    print("F&O sync finished.")
    print(f"Downloaded trading dates this run: {total_downloaded}")
    print(f"Dates with no NSE archive this run: {total_no_archive}")
    print(f"Normalized rows downloaded this run: {total_rows:,}")
    print(f"Manifest entries: {len(coverage):,}")
    print(f"Monthly data directory: {STORE_DIR}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-date", default=DEFAULT_START.isoformat())
    parser.add_argument("--to-date", default=date.today().isoformat())
    parser.add_argument("--recheck-days", type=int, default=7)
    args = parser.parse_args()
    start = date.fromisoformat(args.from_date)
    end = date.fromisoformat(args.to_date)
    if end < start:
        raise SystemExit("--to-date must be on or after --from-date")
    run(start, end, args.recheck_days)


if __name__ == "__main__":
    main()
