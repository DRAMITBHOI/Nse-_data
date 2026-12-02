#!/usr/bin/env python3
"""Read-only quality audit for NSE cash OHLC/delivery and normalized F&O history.

Does not modify source market data. Writes audit reports under data/quality_audit/.
Delivery provenance is deliberately marked unknown unless the source schema proves it.
"""
from __future__ import annotations
import json, math, glob
from pathlib import Path
import pandas as pd

DATA = Path("data")
OUT = DATA / "quality_audit"
EXCLUDED = {
    "nifty750.json","nifty50.json","nifty.json","NIFTY.json","NIFTY50.json",
    "fundamentals.json","yahoo_fundamentals.json","accuracy_audit_log.json",
}
NON_MARKET_TOKENS = (
    "REPORT","RESULT","SCANNER","WATCHLIST","LEADERBOARD","SWEEP","AUDIT",
    "BACKTEST","CHAMPION","HISTORY","SUMMARY","PARAMETER","CANDIDATE",
    "COMPARE","OPTIMIZATION","PROGRESS","TRADES","PLAN",
)
REQUIRED_CASH = {"time","open","high","low","close","volume"}
FNO_REQUIRED = {"trade_date","symbol","instrument","expiry","source_format","contracts","open_interest","oi_change"}

def num(s):
    return pd.to_numeric(s, errors="coerce")

def cash_audit():
    rows=[]; bad=[]; repeated=[]; delivery_mismatches=[]
    files=sorted(p for p in DATA.glob("*.json") if p.name not in EXCLUDED)
    for path in files:
        sym=path.stem.upper()
        if any(token in sym for token in NON_MARKET_TOKENS):
            continue
        try:
            raw=json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw,list) or not raw:
                continue
            df=pd.DataFrame(raw)
            missing=sorted(REQUIRED_CASH-set(df.columns))
            if missing:
                continue
            df["date"]=pd.to_datetime(df["time"],errors="coerce").dt.strftime("%Y-%m-%d")
            valid_dates=df["date"].dropna()
            dup_mask=df["date"].notna() & df["date"].duplicated(keep=False)
            duplicate_dates=int(df.loc[dup_mask,"date"].nunique())
            duplicate_rows=int(dup_mask.sum())
            exact_duplicate_rows=int(df.duplicated().sum())
            ordered_raw=df.dropna(subset=["date"]).sort_values("date").copy()
            ohlcv_cols=[x for x in ["open","high","low","close","volume"] if x in ordered_raw]
            repeated_mask=(ordered_raw[ohlcv_cols].eq(ordered_raw[ohlcv_cols].shift()).all(axis=1) & ordered_raw["date"].ne(ordered_raw["date"].shift())) if ohlcv_cols else pd.Series(False,index=ordered_raw.index)
            consecutive_identical_ohlcv=int(repeated_mask.sum())
            for idx in ordered_raw.index[repeated_mask]:
                pos=ordered_raw.index.get_loc(idx)
                prev=ordered_raw.iloc[pos-1]
                cur=ordered_raw.loc[idx]
                repeated.append({
                    "symbol":sym,"previous_date":prev["date"],"date":cur["date"],
                    **{col:cur[col] for col in ohlcv_cols}
                })
            for c in ["open","high","low","close","volume","delivery_vol","deliv_pct"]:
                if c in df: df[c]=num(df[c])
            for c in ["delivery_vol","deliv_pct"]:
                if c not in df: df[c]=float("nan")
            o=df[["open","high","low","close","volume","delivery_vol","deliv_pct"]]
            invalid_numeric=int(df[["open","high","low","close","volume"]].isna().any(axis=1).sum())
            positive=(df[["open","high","low","close"]]>0).all(axis=1)
            bad_range=(df["high"] < df[["open","close","low"]].max(axis=1)) | (df["low"] > df[["open","close","high"]].min(axis=1))
            negative_volume=int((df["volume"]<0).sum())
            bad_ohlc=int((~positive | bad_range | (df["high"]<=0) | (df["low"]<=0)).sum())
            deliv_present=df["delivery_vol"].notna()
            deliv_positive=deliv_present & (df["delivery_vol"]>0)
            deliv_gt_vol=int((deliv_present & (df["delivery_vol"]>df["volume"]*1.001)).sum())
            deliv_negative=int((deliv_present & (df["delivery_vol"]<0)).sum())
            ratio=(df["delivery_vol"]/df["volume"].where(df["volume"]>0))*100
            pct_valid=df["deliv_pct"].notna() & ratio.notna()
            mismatch_mask=pct_valid & ((ratio-df["deliv_pct"]).abs()>1.0)
            pct_mismatch=int(mismatch_mask.sum())
            if mismatch_mask.any():
                for _, mismatch_row in df.loc[mismatch_mask].iterrows():
                    delivery_mismatches.append({
                        "symbol":sym,"date":mismatch_row["date"],
                        "volume":mismatch_row["volume"],
                        "delivery_vol":mismatch_row["delivery_vol"],
                        "reported_deliv_pct":mismatch_row["deliv_pct"],
                        "calculated_deliv_pct":round(float(ratio.loc[mismatch_row.name]),3),
                        "difference_pp":round(float(abs(ratio.loc[mismatch_row.name]-mismatch_row["deliv_pct"])),3),
                    })
            zero_delivery_pct=int((deliv_present & (df["delivery_vol"]==0)).sum())
            ordered=df.dropna(subset=["date"]).sort_values("date")
            close=ordered["close"]
            ret=close.pct_change()
            extreme_returns=int((ret.abs()>0.35).sum())
            rows.append({
                "symbol":sym,"raw_rows":len(df),"unique_valid_dates":int(valid_dates.nunique()),
                "first_date":valid_dates.min() if len(valid_dates) else None,
                "last_date":valid_dates.max() if len(valid_dates) else None,
                "duplicate_dates":duplicate_dates,"duplicate_rows":duplicate_rows,
                "exact_duplicate_rows":exact_duplicate_rows,"consecutive_identical_ohlcv_rows":consecutive_identical_ohlcv,"invalid_numeric_rows":invalid_numeric,
                "invalid_ohlc_rows":bad_ohlc,"negative_volume_rows":negative_volume,
                "delivery_nonnull_pct":round(100*deliv_present.mean(),2),
                "delivery_positive_pct":round(100*deliv_positive.mean(),2),
                "delivery_zero_rows":zero_delivery_pct,"delivery_gt_volume_rows":deliv_gt_vol,
                "delivery_negative_rows":deliv_negative,"delivery_pct_mismatch_gt1pp":pct_mismatch,
                "delivery_provenance":"UNKNOWN_FROM_CURRENT_SCHEMA",
                "extreme_close_to_close_moves_gt35pct":extreme_returns,
            })
        except Exception as e:
            bad.append({"symbol":sym,"issue":"parse_error","detail":str(e)[:180]})
    frame=pd.DataFrame(rows)
    OUT.mkdir(parents=True,exist_ok=True)
    frame.to_csv(OUT/"cash_symbol_audit.csv",index=False)
    pd.DataFrame(bad,columns=["symbol","issue","detail"]).to_csv(OUT/"cash_file_errors.csv",index=False)
    pd.DataFrame(repeated).to_csv(OUT/"cash_repeated_ohlcv_pairs.csv",index=False)
    mismatch_frame=pd.DataFrame(delivery_mismatches)
    mismatch_frame.to_csv(OUT/"cash_delivery_pct_mismatches.csv",index=False)
    return frame,bad,repeated,mismatch_frame

def fno_audit():
    manifest_path=DATA/"fno_history"/"manifest.json"
    if not manifest_path.exists():
        return {"error":"manifest_missing"}
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    coverage=manifest.get("coverage",{})
    status_counts=pd.Series([v.get("status","missing") for v in coverage.values()]).value_counts().to_dict()
    format_counts=pd.Series([v.get("source_format","unknown") for v in coverage.values() if v.get("source_format")]).value_counts().to_dict()
    files=sorted((DATA/"fno_history").glob("fno_*.csv.gz"))
    parts=[]; file_errors=[]
    for path in files:
        try:
            df=pd.read_csv(path,compression="gzip",low_memory=False)
            missing=sorted(FNO_REQUIRED-set(df.columns))
            if missing: file_errors.append({"file":path.name,"issue":"missing_columns","detail":",".join(missing)})
            else: parts.append(df)
        except Exception as e:
            file_errors.append({"file":path.name,"issue":"unreadable_gzip_csv","detail":str(e)[:180]})
    if parts:
        allf=pd.concat(parts,ignore_index=True)
        key=["trade_date","symbol","instrument","expiry"]
        duplicate_keys=int(allf.duplicated(key).sum()) if set(key).issubset(allf.columns) else -1
        invalid_instr=sorted(set(allf["instrument"].dropna().astype(str))-{"FUTIDX","OPTIDX","FUTSTK","OPTSTK"})
        trade=pd.to_datetime(allf["trade_date"],errors="coerce")
        expiry=pd.to_datetime(allf["expiry"],errors="coerce")
        date_mismatch=int((trade.isna()|expiry.isna()).sum())
        expiry_before_trade=int((expiry<trade).sum())
        numeric_issues={}
        for c in ["contracts","open_interest","oi_change","turnover","call_oi","put_oi","pcr_oi"]:
            if c in allf:
                v=pd.to_numeric(allf[c],errors="coerce")
                numeric_issues[c]={"null":int(v.isna().sum()),"negative":int((v<0).sum())}
        by_inst=allf["instrument"].value_counts(dropna=False).to_dict()
        source_by_inst=allf.groupby(["source_format","instrument"]).size().to_dict() if "source_format" in allf else {}
        first=trade.min(); last=trade.max()
        row_count=len(allf)
    else:
        duplicate_keys=-1;invalid_instr=[];date_mismatch=-1;expiry_before_trade=-1
        numeric_issues={};by_inst={};source_by_inst={};first=last=None;row_count=0
    result={
        "manifest_days":len(coverage),"manifest_status_counts":status_counts,
        "manifest_format_counts":format_counts,"partition_files":len(files),
        "partition_rows":row_count,"partition_first_trade_date":str(first.date()) if pd.notna(first) else None,
        "partition_last_trade_date":str(last.date()) if pd.notna(last) else None,
        "duplicate_daily_symbol_instrument_expiry_keys":duplicate_keys,
        "invalid_instruments":invalid_instr,"invalid_trade_or_expiry_dates":date_mismatch,
        "expiry_before_trade_date_rows":expiry_before_trade,"rows_by_instrument":by_inst,
        "rows_by_source_and_instrument":{str(k):int(v) for k,v in source_by_inst.items()},
        "numeric_checks":numeric_issues,"partition_errors":file_errors,
        "no_archive_dates":[d for d,v in coverage.items() if v.get("status")=="no_archive"],
        "empty_file_dates":[d for d,v in coverage.items() if v.get("status")=="empty_file"],
    }
    return result

def main():
    cash,bad,repeated,delivery_mismatches=cash_audit()
    fno=fno_audit()
    repeated_by_date=pd.DataFrame(repeated)
    repeated_counts=(
        repeated_by_date.groupby("date").size().sort_values(ascending=False).head(20).to_dict()
        if not repeated_by_date.empty else {}
    )
    mismatch_counts=(
        delivery_mismatches.groupby("date").size().sort_values(ascending=False).to_dict()
        if not delivery_mismatches.empty else {}
    )
    summary={
        "cash_files_audited":int(len(cash)),"cash_file_errors":len(bad),
        "cash_raw_rows":int(cash["raw_rows"].sum()) if len(cash) else 0,
        "cash_duplicate_dates_symbol_count":int((cash["duplicate_dates"]>0).sum()) if len(cash) else 0,
        "cash_duplicate_rows":int(cash["duplicate_rows"].sum()) if len(cash) else 0,
        "cash_consecutive_identical_ohlcv_rows":int(cash["consecutive_identical_ohlcv_rows"].sum()) if len(cash) else 0,
        "cash_invalid_ohlc_rows":int(cash["invalid_ohlc_rows"].sum()) if len(cash) else 0,
        "cash_delivery_pct_mismatch_rows_gt1pp":int(cash["delivery_pct_mismatch_gt1pp"].sum()) if len(cash) else 0,
        "cash_delivery_pct_mismatch_dates":{str(k):int(v) for k,v in mismatch_counts.items()},
        "cash_repeated_ohlcv_top_dates":{str(k):int(v) for k,v in repeated_counts.items()},
        "cash_delivery_gt_volume_rows":int(cash["delivery_gt_volume_rows"].sum()) if len(cash) else 0,
        "cash_delivery_provenance":"UNKNOWN_FROM_CURRENT_SCHEMA; do not assume every delivery value is an observed exchange value",
        "fno":fno,
    }
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"quality_audit_summary.json").write_text(json.dumps(summary,indent=2,default=str),encoding="utf-8")
    print(json.dumps(summary,indent=2,default=str))
if __name__=="__main__": main()
