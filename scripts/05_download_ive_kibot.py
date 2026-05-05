"""Download Kibot 1-minute IVE bid/ask data, RTH-filter, and shard per year.

Source: free Kibot guest endpoint
    https://api.kibot.com/?action=history&symbol=IVE&interval=tickbidask1&bp=1&user=guest

Format: 10 columns, no header
    Date(MM/DD/YYYY), Time(HH:MM), AskO, AskH, AskL, AskC, BidO, BidH, BidL, BidC

(The Kibot doc page claims the column order is bid-then-ask, but every row in
the actual file has the FIRST OHLC group ≥ the second — so the first group is
ask and the second is bid. We use mid = (AskC + BidC) / 2 as the bar price.)

NO volume column. The original BTC pipeline used volume-weighted KDE; we adapt
to count-weighted (uniform per-minute weight). Validated separately by
06_validate_count_vs_volume_pdf.py.

Output: data/raw/kibot/IVE/{YYYY}/bars_1m.parquet with columns
    [timestamp (UTC, naive ns), price, ask_close, bid_close]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import requests


URL = ("https://api.kibot.com/?action=history&symbol=IVE"
       "&interval=tickbidask1&bp=1&user=guest")
DEFAULT_OUT = Path("data/raw/kibot/IVE")
DEFAULT_CACHE = Path("data/raw/kibot/_cache/ive_tickbidask1.csv")


def download(cache_path: Path, force: bool = False) -> Path:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not force:
        sz_mb = cache_path.stat().st_size / 1e6
        print(f"using cached file: {cache_path}  ({sz_mb:.1f} MB)")
        return cache_path

    print(f"downloading from Kibot (large; ~hundreds of MB)…")
    with requests.get(URL, stream=True, timeout=600) as r:
        r.raise_for_status()
        total = 0
        with cache_path.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if not chunk:
                    continue
                f.write(chunk)
                total += len(chunk)
                if total % (50 << 20) < (1 << 20):
                    print(f"  {total / 1e6:.0f} MB…")
    print(f"  saved {total / 1e6:.1f} MB → {cache_path}")
    return cache_path


def parse_and_shard(cache_path: Path, out_root: Path,
                    start_date: str, end_date: str) -> None:
    """Stream-parse, RTH-filter (09:30–16:00 ET), date-filter, write per-year parquet."""
    cols = ["date", "time", "ask_o", "ask_h", "ask_l", "ask_c",
            "bid_o", "bid_h", "bid_l", "bid_c"]
    use_cols = ["date", "time", "ask_c", "bid_c"]
    dtypes = {"date": "string", "time": "string",
              "ask_c": "float32", "bid_c": "float32"}

    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    print(f"parsing {cache_path}  →  shard by year, range {start_date} … {end_date}")
    chunks = pd.read_csv(cache_path, header=None, names=cols, usecols=use_cols,
                         dtype=dtypes, chunksize=2_000_000)

    by_year: dict[str, list[pd.DataFrame]] = {}
    total_in = 0
    total_out = 0

    for ci, df in enumerate(chunks):
        total_in += len(df)
        ts_local = pd.to_datetime(df["date"] + " " + df["time"],
                                  format="%m/%d/%Y %H:%M",
                                  errors="coerce")
        df = df.assign(ts_local=ts_local).dropna(subset=["ts_local"])
        df["ts_local"] = df["ts_local"].dt.tz_localize(
            "America/New_York", nonexistent="shift_forward", ambiguous="NaT")
        df = df.dropna(subset=["ts_local"])

        # RTH 09:30–16:00 ET. Kibot files include some pre/post-market — keep RTH.
        et = df["ts_local"].dt
        rth_mask = ((et.hour > 9) | ((et.hour == 9) & (et.minute >= 30))) & (et.hour < 16)
        df = df[rth_mask]
        if df.empty:
            continue

        df["timestamp"] = df["ts_local"].dt.tz_convert("UTC").dt.tz_localize(None)
        df = df[(df["timestamp"] >= start_ts) & (df["timestamp"] < end_ts)]
        if df.empty:
            continue

        df["price"] = (df["ask_c"].astype(np.float32) + df["bid_c"].astype(np.float32)) / 2.0
        out = df[["timestamp", "price", "ask_c", "bid_c"]].rename(
            columns={"ask_c": "ask_close", "bid_c": "bid_close"})

        out["_yr"] = out["timestamp"].dt.year.astype(str)
        for yr, sub in out.groupby("_yr"):
            by_year.setdefault(yr, []).append(sub.drop(columns=["_yr"]))

        total_out += len(out)
        if (ci + 1) % 5 == 0:
            print(f"  chunks parsed: {ci+1}, in={total_in:,}, kept={total_out:,}")

    out_root.mkdir(parents=True, exist_ok=True)
    print(f"\nwriting {len(by_year)} year-parquets to {out_root}")
    for yr, parts in sorted(by_year.items()):
        df = pd.concat(parts, ignore_index=True).sort_values("timestamp")
        df = df.drop_duplicates(subset=["timestamp"])
        out_dir = out_root / yr
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "bars_1m.parquet"
        df.to_parquet(out_path, index=False)
        print(f"  {yr}: {len(df):,} bars → {out_path}")

    print(f"\ndone. total kept: {total_out:,} bars across {len(by_year)} years.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2026-05-01")
    ap.add_argument("--out_root", default=str(DEFAULT_OUT))
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--force_download", action="store_true")
    args = ap.parse_args()

    cache_path = Path(args.cache)
    out_root = Path(args.out_root)
    download(cache_path, force=args.force_download)
    parse_and_shard(cache_path, out_root, args.start, args.end)


if __name__ == "__main__":
    main()
