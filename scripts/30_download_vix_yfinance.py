"""Download CBOE VIX index daily history from yfinance.

VIX is the 30-day forward-looking annualized IV computed from listed SPX
options — analogous to DVOL for BTC. Output schema matches the original
DVOL parquet (timestamp, open, high, low, close) so downstream scripts can
swap with minimal edits.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yfinance as yf


DEFAULT_OUT = Path("data/raw/yfinance")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="1990-01-02")
    ap.add_argument("--end", default="2026-05-01")
    ap.add_argument("--out_dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"fetching ^VIX  {args.start} → {args.end}  daily")
    df = yf.download("^VIX", start=args.start, end=args.end,
                     interval="1d", auto_adjust=False, progress=False)
    if df.empty:
        raise RuntimeError("yfinance returned empty VIX dataframe")
    if isinstance(df.columns, pd.MultiIndex):
        df = df.droplevel(-1, axis=1)

    df = df.reset_index()
    ts_col = "Datetime" if "Datetime" in df.columns else "Date"
    ts = pd.to_datetime(df[ts_col])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("UTC")
    else:
        ts = ts.dt.tz_convert("UTC")
    out = pd.DataFrame({
        "timestamp": ts.dt.tz_localize(None),
        "open": df["Open"].astype("float32"),
        "high": df["High"].astype("float32"),
        "low": df["Low"].astype("float32"),
        "close": df["Close"].astype("float32"),
    }).sort_values("timestamp").reset_index(drop=True)

    s = pd.Timestamp(args.start).strftime("%Y-%m-%d")
    e = pd.Timestamp(args.end).strftime("%Y-%m-%d")
    out_path = out_dir / f"vix_daily_{s}_{e}.parquet"
    out.to_parquet(out_path, index=False)
    print(f"  saved {len(out)} rows → {out_path}")
    print(f"  range: {out['timestamp'].min()} → {out['timestamp'].max()}")
    print(f"  close: mean={out['close'].mean():.2f}  "
          f"min={out['close'].min():.2f}  max={out['close'].max():.2f}")


if __name__ == "__main__":
    main()
