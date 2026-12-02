#!/usr/bin/env python3
"""Build a conservative price/volume research panel with explicit data eligibility.

Raw JSON is read-only. Suspect delivery does not remove otherwise valid price/volume.
Holiday/weekend rows are quarantined; special exchange sessions are retained and
flagged so the research engine can handle their volume and signal eligibility.
"""
from __future__ import annotations
import csv, json, math
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

DATA = Path("data")
OUT = DATA / "research_panel"
CALENDAR = DATA / "nse_equity_holidays_2021_2026.csv"
UNIVERSE = DATA / "nifty750.json"
TOLERANCE_PP = 2.0
REQUIRED_PRICE = ("open", "high", "low", "close", "volume")
DELIVERY_FIELDS = ("delivery_vol", "deliv_pct")


def number(x):
    if x is None or isinstance(x, bool) or x == "":
        return None
    try:
        y = float(x)
        return y if math.isfinite(y) else None
    except (TypeError, ValueError):
        return None


def load_calendar():
    closed, special = {}, {}
    with CALENDAR.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["session_type"] == "CLOSED":
                closed[row["date"]] = row["reason"]
            elif row["session_type"] == "SPECIAL_SESSION":
                special[row["date"]] = row["reason"]
    return closed, special


def possible_shifted_special(d, special):
    dt = date.fromisoformat(d)
    for offset in (1, 2):
        candidate = (dt - timedelta(days=offset)).isoformat()
        if candidate in special:
            return candidate
    return None


def main():
    symbols = sorted(set(json.loads(UNIVERSE.read_text(encoding="utf-8"))))
    closed, special = load_calendar()
    OUT.mkdir(parents=True, exist_ok=True)
    exclusions, symbol_summary = [], []
    totals = Counter()

    for symbol in symbols:
        source = DATA / f"{symbol}.json"
        if not source.exists():
            totals["missing_symbol_files"] += 1
            exclusions.append({"symbol": symbol, "date": "", "reason": "SOURCE_FILE_MISSING"})
            continue
        try:
            raw = json.loads(source.read_text(encoding="utf-8"))
        except Exception as e:
            totals["unreadable_symbol_files"] += 1
            exclusions.append({"symbol": symbol, "date": "", "reason": "SOURCE_JSON_ERROR:" + str(e)[:160]})
            continue
        if not isinstance(raw, list):
            totals["invalid_source_roots"] += 1
            exclusions.append({"symbol": symbol, "date": "", "reason": "SOURCE_ROOT_NOT_LIST"})
            continue

        seen = set()
        accepted = []
        local = Counter()
        for idx, row in enumerate(raw):
            totals["raw_rows"] += 1
            if not isinstance(row, dict):
                local["excluded_non_object"] += 1
                continue
            d = str(row.get("time", ""))[:10]
            try:
                session_date = date.fromisoformat(d)
            except ValueError:
                local["excluded_invalid_date"] += 1
                exclusions.append({"symbol": symbol, "date": d, "reason": "INVALID_DATE"})
                continue
            if d in seen:
                local["excluded_duplicate_symbol_date"] += 1
                exclusions.append({"symbol": symbol, "date": d, "reason": "DUPLICATE_SYMBOL_DATE"})
                continue
            seen.add(d)

            if d in closed or (session_date.weekday() >= 5 and d not in special):
                candidate = possible_shifted_special(d, special)
                reason = "OFFICIAL_NSE_FULL_DAY_CLOSURE" if d in closed else "WEEKEND_NONTRADING_DATE"
                if candidate:
                    reason = "NONTRADING_DATE_AFTER_SPECIAL_SESSION_CANDIDATE:" + candidate
                local["quarantined_nontrading_rows"] += 1
                exclusions.append({"symbol": symbol, "date": d, "reason": reason})
                continue

            vals = {k: number(row.get(k)) for k in REQUIRED_PRICE}
            missing = [k for k, v in vals.items() if v is None]
            if missing:
                local["excluded_missing_price_fields"] += 1
                exclusions.append({"symbol": symbol, "date": d, "reason": "MISSING_PRICE_FIELDS:" + ",".join(missing)})
                continue
            o, h, l, close = (vals[k] for k in ("open", "high", "low", "close"))
            vol = vals["volume"]
            if min(o, h, l, close) <= 0 or h < max(o, l, close) or l > min(o, h, close):
                local["excluded_invalid_ohlc"] += 1
                exclusions.append({"symbol": symbol, "date": d, "reason": "INVALID_OHLC"})
                continue
            if vol < 0:
                local["excluded_negative_volume"] += 1
                exclusions.append({"symbol": symbol, "date": d, "reason": "NEGATIVE_VOLUME"})
                continue

            session_reason = special.get(d)
            if session_reason:
                if "Muhurat" in session_reason:
                    session_type = "MUHURAT_SHORT"
                    regular_signal = False
                    volume_eligible = False
                elif ("Union Budget" in session_reason) or ("Special live trading session" in session_reason):
                    session_type = "SPECIAL_FULL_DAY"
                    regular_signal = True
                    volume_eligible = vol > 0
                else:
                    session_type = "SPECIAL_LIVE"
                    regular_signal = False
                    volume_eligible = False
            else:
                session_type = "REGULAR"
                regular_signal = vol > 0
                volume_eligible = vol > 0

            delivery = number(row.get("delivery_vol"))
            deliv_pct = number(row.get("deliv_pct"))
            vol_reported = row.get("delivery_vol_reported")
            pct_reported = row.get("deliv_pct_reported")
            delivery_volume_reported = True if vol_reported is True else (False if vol_reported is False else None)
            delivery_pct_reported = True if pct_reported is True else (False if pct_reported is False else None)
            delivery_ok = False
            diff_pp = None
            if delivery_volume_reported is True and delivery_pct_reported is True:
                if delivery is not None and deliv_pct is not None and vol > 0 and 0 <= delivery <= vol and 0 <= deliv_pct <= 100:
                    diff_pp = abs(delivery / vol * 100.0 - deliv_pct)
                    delivery_ok = diff_pp <= TOLERANCE_PP

            row_out = dict(row)
            row_out["_research"] = {
                "price_eligible": True,
                "volume_eligible": bool(volume_eligible),
                "signal_eligible": bool(regular_signal),
                "session_type": session_type,
                "delivery_volume_reported": delivery_volume_reported,
                "delivery_pct_reported": delivery_pct_reported,
                "delivery_signal_eligible": bool(delivery_ok),
                "delivery_pct_difference_pp": round(diff_pp, 4) if diff_pp is not None else None,
                "fno_features_joined": False,
                "source_provenance": "explicit flags only; absent flags remain unknown",
            }
            accepted.append(row_out)
            local["price_eligible_rows"] += 1
            if volume_eligible:
                local["volume_eligible_rows"] += 1
            if session_type != "REGULAR":
                local["special_session_rows_retained"] += 1
            if delivery_volume_reported is True:
                local["delivery_volume_reported_rows"] += 1
            if delivery_pct_reported is True:
                local["delivery_pct_reported_rows"] += 1
            if delivery_ok:
                local["delivery_signal_eligible_rows"] += 1

        accepted.sort(key=lambda x: str(x.get("time", ""))[:10])
        (OUT / f"{symbol}.json").write_text(
            json.dumps(accepted, separators=(",", ":"), ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        totals.update(local)
        symbol_summary.append({"symbol": symbol, "raw_rows": len(raw),
                               **{k: int(v) for k, v in local.items()}})

    with (DATA / "research_panel_exclusions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["symbol", "date", "reason"])
        w.writeheader()
        w.writerows(exclusions)
    with (DATA / "research_panel_symbol_summary.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["symbol", "raw_rows"] + sorted({k for x in symbol_summary for k in x if k not in ("symbol", "raw_rows")})
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(symbol_summary)

    manifest = {
        "universe_symbols": len(symbols),
        "symbols_written": len(symbol_summary),
        "calendar_closed_dates": len(closed),
        "calendar_special_session_dates": len(special),
        "raw_rows": int(totals["raw_rows"]),
        "price_eligible_rows": int(totals["price_eligible_rows"]),
        "volume_eligible_rows": int(totals["volume_eligible_rows"]),
        "quarantined_nontrading_rows": int(totals["quarantined_nontrading_rows"]),
        "special_session_rows_retained": int(totals["special_session_rows_retained"]),
        "delivery_volume_reported_rows": int(totals["delivery_volume_reported_rows"]),
        "delivery_pct_reported_rows": int(totals["delivery_pct_reported_rows"]),
        "delivery_signal_eligible_rows": int(totals["delivery_signal_eligible_rows"]),
        "other_counts": {k: int(v) for k,v in totals.items()},
        "policy": {
            "raw_files_modified": False,
            "price_volume_baseline": "Valid OHLCV retained independently of delivery availability or mismatch",
            "delivery": "Eligible only when both explicit reported flags are true and delivery quantity/percentage reconcile within tolerance; absent provenance is unknown",
            "special_sessions": "Retained with session_type; short Muhurat sessions are excluded from volume baselines and regular breakout signal generation; full-day special live sessions remain eligible",
            "closed_dates": "Quarantined; rows following a special session are marked as candidate misdated special-session records, not automatically shifted",
            "null_policy": "Missing delivery remains null; never impute or convert to zero",
            "universe_bias": "Uses current NIFTY750 constituent list; survivorship bias remains",
        },
        "output_directory": str(OUT),
        "exclusions_file": "data/research_panel_exclusions.csv",
        "symbol_summary_file": "data/research_panel_symbol_summary.csv",
    }
    (DATA / "research_panel_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
