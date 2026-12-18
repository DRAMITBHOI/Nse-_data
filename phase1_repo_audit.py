import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(".")
DATA_DIR = ROOT / "data"
REPORT_PATH = ROOT / "PHASE1_AUDIT_REPORT.md"

DATE_KEY_CANDIDATES = ["date", "DATE", "DATE1", "timestamp", "TIMESTAMP", "Date", "dt"]
CLOSE_KEY_CANDIDATES = ["close", "CLOSE", "CLOSE_PRICE", "Close", "adj_close", "last"]
OPEN_KEY_CANDIDATES = ["open", "OPEN", "OPEN_PRICE", "Open"]
DELIV_KEY_CANDIDATES = ["deliv_qty", "DELIV_QTY", "delivery_qty", "deliv_per", "DELIV_PER", "delivery_pct"]

NON_EQUITY_PATTERNS = re.compile(
    r"(ETF|BEES|LIQUID|GSEC|BOND|GOLD|SILVER|NIFTY|SENSEX|IETF|SETF|NETF|-RE$|-BE$|-SM$|-ST$)",
    re.IGNORECASE,
)

SPLIT_CHECK_SYMBOLS = ["TATASTEEL", "VBL", "INFY", "WIPRO", "TRENT", "HDFCBANK", "TCS", "ITC", "BAJFINANCE"]


def find_key(d: dict, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in d:
            return c
    lower_map = {k.lower(): k for k in d.keys()}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None


def extract_records(obj) -> tuple[str, list[dict], dict]:
    """Returns (structure_type, list_of_row_dicts, top_level_metadata)."""
    if isinstance(obj, list):
        return "list_of_dicts", [r for r in obj if isinstance(r, dict)], {}
    if isinstance(obj, dict):
        # Check common wrapper keys
        for k in ["data", "history", "records", "prices", "ohlc", "candles", "rows"]:
            if k in obj and isinstance(obj[k], list):
                meta = {mk: mv for mk, mv in obj.items() if mk != k and not isinstance(mv, (list, dict))}
                return f"dict_with_list[{k}]", [r for r in obj[k] if isinstance(r, dict)], meta
        # Check date-keyed dictionary: {"2024-01-01": {...}, ...}
        sample_keys = list(obj.keys())[:5]
        if sample_keys and all(isinstance(obj[k], dict) for k in sample_keys):
            rows = []
            for dk, dv in obj.items():
                row = dict(dv)
                row.setdefault("_date_key", dk)
                rows.append(row)
            return "date_keyed_dict", rows, {}
        return "single_dict", [obj], {}
    return type(obj).__name__, [], {}


def parse_date_safe(val) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(s[:19] if "T" in fmt else s[:11], fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return s[:10] if len(s) >= 10 else s


def scan_repo_tree() -> list[str]:
    lines = []
    dir_stats = defaultdict(Counter)
    for path in ROOT.rglob("*"):
        if ".git" in path.parts or "__pycache__" in path.parts:
            continue
        if path.is_file():
            rel_parent = str(path.parent)
            if rel_parent.startswith("data" + os.sep) or rel_parent == "data":
                top = str(Path(*path.parts[:2])) if len(path.parts) > 2 else "data"
            else:
                top = rel_parent
            dir_stats[top][path.suffix.lower() or "<no_ext>"] += 1

    lines.append("| Directory | File Counts by Extension |")
    lines.append("| :--- | :--- |")
    for d in sorted(dir_stats.keys()):
        ext_summary = ", ".join(f"`{ext}`: {cnt}" for ext, cnt in dir_stats[d].most_common())
        lines.append(f"| `{d}` | {ext_summary} |")
    return lines


def audit_data_jsons():
    if not DATA_DIR.exists():
        return ["`data/` directory not found."], {}, []

    json_files = sorted(DATA_DIR.glob("*.json"))
    stats = {
        "total": len(json_files),
        "equity_candidates": 0,
        "non_equity_filtered": 0,
        "corrupt_or_empty": 0,
        "has_delivery": 0,
        "structures": Counter(),
        "top_keys_sample": set(),
        "row_keys_sample": set(),
        "latest_dates": Counter(),
        "earliest_dates": Counter(),
    }

    split_events = []
    sample_snippet = None

    for fpath in json_files:
        sym = fpath.stem
        is_non_eq = bool(NON_EQUITY_PATTERNS.search(sym))
        if is_non_eq:
            stats["non_equity_filtered"] += 1
        else:
            stats["equity_candidates"] += 1

        try:
            with open(fpath, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except Exception:
            stats["corrupt_or_empty"] += 1
            continue

        struct_type, rows, meta = extract_records(raw)
        stats["structures"][struct_type] += 1
        if meta:
            stats["top_keys_sample"].update(meta.keys())

        if not rows:
            stats["corrupt_or_empty"] += 1
            continue

        first_row = rows[0]
        last_row = rows[-1]
        stats["row_keys_sample"].update(first_row.keys())

        # Capture one clean sample snippet
        if sample_snippet is None and sym in ("ACC", "ABB", "RELIANCE", "TCS", "INFY"):
            sample_snippet = {
                "symbol": sym,
                "structure": struct_type,
                "meta": meta,
                "total_rows": len(rows),
                "first_row": first_row,
                "last_row": last_row,
            }

        dk = find_key(last_row, DATE_KEY_CANDIDATES) or ("_date_key" if "_date_key" in last_row else None)
        ck = find_key(last_row, CLOSE_KEY_CANDIDATES)
        deliv_k = find_key(last_row, DELIV_KEY_CANDIDATES)
        if deliv_k:
            stats["has_delivery"] += 1

        if dk:
            d_min = parse_date_safe(first_row.get(dk))
            d_max = parse_date_safe(last_row.get(dk))
            if d_min:
                stats["earliest_dates"][d_min[:7]] += 1
            if d_max:
                stats["latest_dates"][d_max] += 1

        # Split/bonus jump detection on key check symbols
        if ck and dk and sym in SPLIT_CHECK_SYMBOLS:
            prev_c = None
            prev_d = None
            for r in rows:
                try:
                    c = float(r.get(ck))
                except (TypeError, ValueError):
                    continue
                d = parse_date_safe(r.get(dk))
                if prev_c and prev_c > 0 and c > 0:
                    ratio = c / prev_c
                    if ratio <= 0.60 or ratio >= 1.67:
                        split_events.append((sym, prev_d, round(prev_c, 2), d, round(c, 2), round((ratio - 1) * 100, 1)))
                prev_c = c
                prev_d = d

    return stats, sample_snippet, split_events


def scan_special_files():
    """Finds F&O, Fundamentals, Nifty 750, and Workflow files across the repo."""
    fno_files, fund_files, index_files, scripts = [], [], [], []
    for p in ROOT.rglob("*"):
        if ".git" in p.parts or "__pycache__" in p.parts or not p.is_file():
            continue
        if p.parent == DATA_DIR:
            continue
        name_l = str(p).lower()
        if any(k in name_l for k in ["fno", "fo_", "_fo", "futures", "derivative", "oi_"]):
            fno_files.append(str(p))
        if any(k in name_l for k in ["fund", "yahoo", "yf_", "balance", "fundamental"]):
            fund_files.append(str(p))
        if any(k in name_l for k in ["nifty", "750", "universe", "index", "constituent"]):
            index_files.append(str(p))
        if p.suffix in (".py", ".yml", ".yaml"):
            scripts.append(str(p))
    return sorted(fno_files), sorted(fund_files), sorted(index_files), sorted(scripts)


def main():
    now_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    tree_lines = scan_repo_tree()
    stats, sample, split_events = audit_data_jsons()
    fno_files, fund_files, index_files, scripts = scan_special_files()

    out = [
        "# Phase 1 Repository Audit Report (`DRAMITBHOI/Nse-_data`)",
        f"**Generated:** {now_str}",
        "",
        "## 1. Directory & File Inventory",
        *tree_lines,
        "",
        "## 2. `data/*.json` Universe Breakdown",
        f"- **Total JSON files in `data/`:** {stats['total']}",
        f"- **Equity candidates (after regex filter):** {stats['equity_candidates']}",
        f"- **Filtered non-equities (ETFs / BEES / LIQUID / GSEC / -RE / -BE):** {stats['non_equity_filtered']}",
        f"- **Corrupt or empty JSON files:** {stats['corrupt_or_empty']}",
        f"- **Files containing Delivery columns (`DELIV_QTY`/`DELIV_PER`):** {stats['has_delivery']}",
        f"- **Detected JSON structures:** `{dict(stats['structures'])}`",
        f"- **Top-level metadata keys seen:** `{sorted(stats['top_keys_sample'])}`",
        f"- **Row keys seen:** `{sorted(stats['row_keys_sample'])}`",
        "",
        "### Top 10 Latest Update Dates Across `data/*.json`",
        "| Last Recorded Date | Number of Symbols |",
        "| :--- | :--- |",
    ]
    for d, cnt in stats["latest_dates"].most_common(10):
        out.append(f"| `{d}` | {cnt} |")

    out.extend([
        "",
        "### Earliest History Months (YYYY-MM) Across `data/*.json`",
        "| Earliest Month | Number of Symbols |",
        "| :--- | :--- |",
    ])
    for m, cnt in sorted(stats["earliest_dates"].items())[:12]:
        out.append(f"| `{m}` | {cnt} |")

    if sample:
        out.extend([
            "",
            f"## 3. Sample JSON Schema (`data/{sample['symbol']}.json`)",
            f"- **Structure:** `{sample['structure']}` ({sample['total_rows']} rows)",
            f"- **Metadata:** `{json.dumps(sample['meta'])}`",
            "```json",
            "// First Row:",
            json.dumps(sample["first_row"], indent=2),
            "// Last Row:",
            json.dumps(sample["last_row"], indent=2),
            "```",
        ])

    out.extend([
        "",
        "## 4. Corporate Action (Split/Bonus) Check",
        "Checked benchmark symbols (`" + "`, `".join(SPLIT_CHECK_SYMBOLS) + "`) for single-day close jumps/drops >= 40%:",
    ])
    if split_events:
        out.append("| Symbol | Prev Date | Prev Close | Jump Date | New Close | % Change |")
        out.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
        for sym, pd_, pc, d, c, pct in split_events:
            out.append(f"| `{sym}` | {pd_} | {pc} | {d} | {c} | **{pct}%** |")
        out.append("")
        out.append("> **Verdict:** Large single-day price discontinuities were detected. Your OHLC history is **likely raw (unadjusted)** and will need a split/bonus adjustment factor layer before computing 20-day/50-day rolling highs and delivery ratios.")
    else:
        out.append("> **No >=40% single-day jumps detected** among the checked symbols (either already split/bonus-adjusted, or column names did not match auto-detection—verify the sample row keys above).")

    out.extend([
        "",
        "## 5. Detected F&O, Fundamentals & Index Files",
        "### F&O Related Files",
        *([f"- `{f}`" for f in fno_files] or ["- *(None detected outside `data/`)*"]),
        "",
        "### Fundamentals Related Files",
        *([f"- `{f}`" for f in fund_files] or ["- *(None detected outside `data/`)*"]),
        "",
        "### Nifty 750 / Index Files",
        *([f"- `{f}`" for f in index_files] or ["- *(None detected outside `data/`)*"]),
        "",
        "### Scripts & Workflows",
        *([f"- `{f}`" for f in scripts] or ["- *(None detected)*"]),
        "",
    ])

    REPORT_PATH.write_text("\n".join(out), encoding="utf-8")
    print(f"Audit complete. Report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
