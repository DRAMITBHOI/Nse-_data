#!/usr/bin/env python3
"""Read-only F&O archive and field coverage audit. Preserves null vs zero."""
import csv, json
from pathlib import Path
import pandas as pd

DATA = Path("data")
FNO = DATA / "fno_history"
OUT = DATA / "quality_audit"
CALENDAR = DATA / "nse_equity_holidays_2021_2026.csv"
NUMERIC = ["contracts", "open_interest", "oi_change", "turnover", "call_oi", "put_oi", "pcr_oi"]
KEYS = ["trade_date", "symbol", "instrument", "expiry", "source_format"]


def main():
    manifest = json.loads((FNO / "manifest.json").read_text(encoding="utf-8"))
    coverage = manifest.get("coverage", {})
    closed, special = {}, {}
    with CALENDAR.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["session_type"] == "CLOSED":
                closed[r["date"]] = r["reason"]
            elif r["session_type"] == "SPECIAL_SESSION":
                special[r["date"]] = r["reason"]

    parts, errors = [], []
    for p in sorted(FNO.glob("fno_*.csv.gz")):
        try:
            d = pd.read_csv(p, compression="gzip", low_memory=False)
            d["partition_file"] = p.name
            parts.append(d)
        except Exception as e:
            errors.append({"file": p.name, "error": str(e)[:200]})
    if not parts:
        raise SystemExit("No readable F&O partitions")
    df = pd.concat(parts, ignore_index=True)
    for c in NUMERIC:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["trade_date", "expiry"]:
        df[c] = pd.to_datetime(df[c], errors="coerce").dt.strftime("%Y-%m-%d")

    field_rows = []
    group_cols = ["source_format", "instrument"]
    for keys, g in df.groupby(group_cols, dropna=False):
        row = {"source_format": keys[0], "instrument": keys[1], "rows": len(g),
               "unique_symbols": g["symbol"].nunique(), "unique_dates": g["trade_date"].nunique()}
        for c in NUMERIC:
            if c not in g:
                continue
            v = g[c]
            row[c + "_nonnull"] = int(v.notna().sum())
            row[c + "_null"] = int(v.isna().sum())
            row[c + "_nonnull_pct"] = round(100 * v.notna().mean(), 3)
            row[c + "_zero"] = int((v == 0).sum())
            row[c + "_negative"] = int((v < 0).sum())
        field_rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(field_rows).to_csv(OUT / "fno_field_coverage_by_source_instrument.csv", index=False)

    daily = (df.groupby(["trade_date", "instrument"], dropna=False)
             .agg(rows=("symbol", "size"), unique_symbols=("symbol", "nunique"))
             .reset_index())
    for c in NUMERIC:
        if c in df:
            cov = df.groupby(["trade_date", "instrument"])[c].apply(lambda s: round(100*s.notna().mean(), 3)).rename(c + "_nonnull_pct")
            daily = daily.merge(cov.reset_index(), on=["trade_date", "instrument"], how="left")
    daily.to_csv(OUT / "fno_daily_coverage_by_instrument.csv", index=False)

    symbol = (df.groupby(["symbol", "instrument", "source_format"], dropna=False)
              .agg(rows=("trade_date", "size"), first_date=("trade_date", "min"),
                   last_date=("trade_date", "max"), unique_dates=("trade_date", "nunique"))
              .reset_index())
    symbol.to_csv(OUT / "fno_symbol_coverage.csv", index=False)

    no_archive = []
    for d, info in sorted(coverage.items()):
        if info.get("status") != "no_archive":
            continue
        weekday = pd.Timestamp(d).weekday()
        if d in closed:
            classification = "NSE_CASH_FULL_DAY_CLOSED"
        elif d in special:
            classification = "NSE_SPECIAL_SESSION"
        elif weekday >= 5:
            classification = "WEEKEND"
        else:
            classification = "OPEN_WEEKDAY_FNO_ARCHIVE_GAP"
        no_archive.append({"date": d, "classification": classification,
                           "calendar_reason": closed.get(d) or special.get(d) or "",
                           "checked_at": info.get("checked_at")})
    pd.DataFrame(no_archive).to_csv(OUT / "fno_no_archive_reconciliation.csv", index=False)

    overall = {}
    for c in NUMERIC:
        if c in df:
            v = df[c]
            overall[c] = {"nonnull": int(v.notna().sum()), "null": int(v.isna().sum()),
                          "nonnull_pct": round(100*v.notna().mean(), 3),
                          "zero": int((v == 0).sum()), "negative": int((v < 0).sum())}
    status_counts = pd.Series([v.get("status", "missing") for v in coverage.values()]).value_counts().to_dict()
    summary = {
        "manifest_dates": len(coverage), "manifest_status_counts": {str(k): int(v) for k,v in status_counts.items()},
        "partition_files": len(parts), "partition_rows": len(df),
        "rows_by_instrument": {str(k): int(v) for k,v in df["instrument"].value_counts().items()},
        "rows_by_source_instrument": {str(k): int(v) for k,v in df.groupby(group_cols).size().items()},
        "field_coverage_overall": overall,
        "no_archive_classification_counts": {str(k): int(v) for k,v in pd.Series([r["classification"] for r in no_archive]).value_counts().items()},
        "no_archive_open_weekday_gaps": [r["date"] for r in no_archive if r["classification"] == "OPEN_WEEKDAY_FNO_ARCHIVE_GAP"],
        "partition_errors": errors,
        "null_policy": "Null is unavailable/unknown and is never converted to zero. Zero counts are reported separately."
    }
    (OUT / "fno_coverage_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
