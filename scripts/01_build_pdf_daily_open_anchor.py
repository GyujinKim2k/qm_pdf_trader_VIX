"""Build per-trading-day open-anchored PDFs from Kibot IVE 1-min bars.

For each NY-local trading day:
  - anchor_open = price of the day's first 1-min bar (09:30 ET)
  - For every bar in that day: x = log(price / anchor_open), clipped to grid.
  - Histogram with COUNT weights (no volume column in Kibot tickbidask1; the
    01_validate_count_vs_volume_pdf.py probe shows count-weighting ≈ volume-
    weighting on this data).
  - Smooth with a 1-D Gaussian kernel via FFT, normalize to a density.

Output (per year):
  data/processed/IVE_pdf_daily_logretOpen_uw_nx128_kde/{YYYY}/
    pdfs_{YYYY}.npy         (T, 128) float32
    anchors_open_{YYYY}.npy (T,)     float32
    times_{YYYY}.npy        (T,)     datetime64[ns]   (each day's 09:30 ET in UTC)
    x_grid_{YYYY}.npy       (128,)   float32
    meta_{YYYY}.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd


@dataclass
class Cfg:
    symbol: str = "IVE"
    raw_root: str = "data/raw/kibot/IVE"
    out_root: str = "data/processed/IVE_pdf_daily_logretOpen_uw_nx128_kde"
    years: Optional[List[str]] = None

    # PDF grid — rescaled for daily SPX log-returns (incl. 2020-03 tails ≈ ±0.12).
    # Original BTC was [-0.08, +0.08] on 2-hour windows.
    nx: int = 128
    x_min: float = -0.12
    x_max: float = +0.12

    # KDE bandwidth in x-units. Original 0.003 on 0.16-wide grid (rel ≈ 0.019);
    # 0.0045 on 0.24-wide grid keeps the same relative width.
    bandwidth: float = 0.0045

    # If a day has zero kept bars (shouldn't happen for IVE), what to do?
    empty_window: str = "carry"  # "carry" or "uniform"


def gaussian_kernel_1d(dx: float, bandwidth: float, truncate: float = 4.0) -> np.ndarray:
    sigma_bins = bandwidth / dx
    rad = int(np.ceil(truncate * sigma_bins))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma_bins) ** 2)
    k /= k.sum()
    return k.astype(np.float64)


def fft_convolve_same_rows(H: np.ndarray, k: np.ndarray) -> np.ndarray:
    T, Nx = H.shape
    Lk = len(k)
    nfft = 1 << int(np.ceil(np.log2(Nx + Lk - 1)))
    Hf = np.fft.rfft(H, n=nfft, axis=1)
    kpad = np.zeros(nfft, dtype=np.float64)
    kpad[:Lk] = k
    kf = np.fft.rfft(kpad)
    Y = np.fft.irfft(Hf * kf[None, :], n=nfft, axis=1)
    full = Y[:, : (Nx + Lk - 1)]
    start = (Lk - 1) // 2
    return full[:, start : start + Nx]


def build_one_year(cfg: Cfg, year: str) -> dict:
    raw_path = Path(cfg.raw_root) / year / "bars_1m.parquet"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing raw bars: {raw_path}")
    out_dir = Path(cfg.out_root) / year
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(raw_path, columns=["timestamp", "price"])
    # 'timestamp' is UTC-naive; group by NY-local date.
    et = df["timestamp"].dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    df = df.assign(date_et=et.dt.date)

    grid = np.linspace(cfg.x_min, cfg.x_max, cfg.nx, dtype=np.float64)
    dx = float(grid[1] - grid[0])

    days = sorted(df["date_et"].unique())
    T = len(days)
    if T == 0:
        raise RuntimeError(f"No trading days found in {raw_path}")

    H = np.zeros((T, cfg.nx), dtype=np.float64)
    anchors_open = np.zeros(T, dtype=np.float32)
    times = np.empty(T, dtype="datetime64[ns]")

    for i, day in enumerate(days):
        sub = df[df["date_et"] == day]
        if len(sub) < 5:
            continue
        prices = sub["price"].to_numpy(dtype=np.float64)
        anchor = float(prices[0])
        if anchor <= 0 or not np.isfinite(anchor):
            continue
        anchors_open[i] = np.float32(anchor)
        # Use the day's first 09:30 ET timestamp (already in UTC-naive ns)
        times[i] = np.datetime64(sub["timestamp"].iloc[0], "ns")

        x = np.log(prices / anchor)
        x = np.clip(x, cfg.x_min, cfg.x_max)
        b = np.floor((x - cfg.x_min) / dx).astype(np.int64)
        b = np.clip(b, 0, cfg.nx - 1)
        # COUNT weights — uniform per minute (Kibot tickbidask1 has no volume).
        H[i] = np.bincount(b, minlength=cfg.nx).astype(np.float64)

    # KDE smoothing
    k = gaussian_kernel_1d(dx=dx, bandwidth=cfg.bandwidth)
    Hs = fft_convolve_same_rows(H, k)

    # Normalize to density
    pdfs = np.zeros((T, cfg.nx), dtype=np.float32)
    prev_pdf: Optional[np.ndarray] = None
    n_empty = 0
    for i in range(T):
        s = float(Hs[i].sum())
        if s <= 0:
            n_empty += 1
            if cfg.empty_window == "carry" and prev_pdf is not None:
                pdf = prev_pdf
            else:
                pdf = np.ones(cfg.nx, dtype=np.float32) / np.float32(cfg.nx * dx)
        else:
            pdf = (Hs[i] / (s * dx)).astype(np.float32)
        pdfs[i] = pdf
        prev_pdf = pdf

    masses = pdfs.sum(axis=1) * dx
    print(f"[{year}] T={T} days, n_empty={n_empty}, "
          f"mass mean/min/max = {masses.mean():.6f}, {masses.min():.6f}, {masses.max():.6f}")

    np.save(out_dir / f"pdfs_{year}.npy", pdfs)
    np.save(out_dir / f"anchors_open_{year}.npy", anchors_open)
    np.save(out_dir / f"times_{year}.npy", times)
    np.save(out_dir / f"x_grid_{year}.npy", grid.astype(np.float32))

    meta = {
        "symbol": cfg.symbol,
        "year": year,
        "T": int(T),
        "nx": int(cfg.nx),
        "window": "1 trading day (RTH 09:30-16:00 ET)",
        "x_definition": "x = log(price / first_minute_open_of_day)",
        "anchor_definition": "first 1-min bar's mid (ask_close+bid_close)/2",
        "x_min": float(cfg.x_min),
        "x_max": float(cfg.x_max),
        "dx": float(dx),
        "kde_implementation": "count-weighted (uniform per minute) histogram + Gaussian (FFT)",
        "bandwidth": float(cfg.bandwidth),
        "empty_window": cfg.empty_window,
        "raw_root": cfg.raw_root,
        "n_empty": int(n_empty),
    }
    with open(out_dir / f"meta_{year}.json", "w") as f:
        json.dump(meta, f, indent=2)

    return {"year": year, "T": T, "n_empty": n_empty}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="*", default=None,
                    help="Years to build (default: every subdir under raw_root).")
    ap.add_argument("--raw_root", default=Cfg.raw_root)
    ap.add_argument("--out_root", default=Cfg.out_root)
    args = ap.parse_args()

    cfg = Cfg(raw_root=args.raw_root, out_root=args.out_root)
    if args.years is None:
        years = sorted([p.name for p in Path(cfg.raw_root).iterdir() if p.is_dir()])
    else:
        years = list(args.years)

    print(f"Building daily PDFs for {len(years)} years: {years[0]}..{years[-1]}")
    for y in years:
        build_one_year(cfg, y)
    print("All years done.")


if __name__ == "__main__":
    main()
