"""Re-anchor open-anchored daily PDFs to their per-day median.

For each day's PDF p_orig(x) on the shared grid:
  1. Compute median μ via numerical CDF interpolation.
  2. Build centered PDF p_centered(x) = p_orig(x + μ) on the same grid.
  3. Save medians_{YYYY}.npy alongside the existing per-year outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SRC_ROOT = Path("data/processed/IVE_pdf_daily_logretOpen_uw_nx128_kde")
DST_ROOT = Path("data/processed/IVE_pdf_daily_logretMedian_uw_nx128_kde")


def cdf_quantile(pdf: np.ndarray, x_grid: np.ndarray, dx: float, q: float) -> float:
    cdf = np.cumsum(pdf * dx)
    cdf = np.clip(cdf, 0.0, 1.0)
    idx_hi = int(np.searchsorted(cdf, q))
    idx_hi = min(idx_hi, len(cdf) - 1)
    idx_lo = max(idx_hi - 1, 0)
    cdf_lo, cdf_hi = cdf[idx_lo], cdf[idx_hi]
    if cdf_hi - cdf_lo < 1e-12:
        return float(x_grid[idx_hi])
    w = (q - cdf_lo) / (cdf_hi - cdf_lo)
    return float(x_grid[idx_lo] + w * (x_grid[idx_hi] - x_grid[idx_lo]))


def center_pdf(pdf: np.ndarray, x_grid: np.ndarray, dx: float, median: float) -> np.ndarray:
    shifted_x = x_grid + median
    centered = np.interp(shifted_x, x_grid, pdf, left=0.0, right=0.0)
    mass = float(centered.sum() * dx)
    if mass < 1e-9:
        return pdf.copy()
    return centered / mass


def process_year(year: str, src: Path, dst: Path, dry_run: bool = False) -> dict:
    src_year = src / year
    dst_year = dst / year
    if not dry_run:
        dst_year.mkdir(parents=True, exist_ok=True)

    pdfs = np.load(src_year / f"pdfs_{year}.npy")
    x_grid = np.load(src_year / f"x_grid_{year}.npy")
    anchors = np.load(src_year / f"anchors_open_{year}.npy")
    times = np.load(src_year / f"times_{year}.npy")
    dx = float(x_grid[1] - x_grid[0])
    half_grid = 0.5 * (x_grid[-1] - x_grid[0])

    T, nx = pdfs.shape
    medians = np.zeros(T, dtype=np.float32)
    centered = np.zeros_like(pdfs)
    n_degenerate = 0

    for t in range(T):
        m = cdf_quantile(pdfs[t], x_grid, dx, q=0.5)
        medians[t] = m
        if abs(m) > half_grid:
            n_degenerate += 1
            centered[t] = pdfs[t]
            continue
        centered[t] = center_pdf(pdfs[t], x_grid, dx, m)

    stats = {
        "year": year,
        "n_windows": int(T),
        "n_degenerate": int(n_degenerate),
        "median_mean": float(medians.mean()),
        "median_std": float(medians.std()),
        "median_min": float(medians.min()),
        "median_max": float(medians.max()),
    }
    if dry_run:
        return stats

    np.save(dst_year / f"pdfs_{year}.npy", centered.astype(np.float32))
    np.save(dst_year / f"medians_{year}.npy", medians)
    np.save(dst_year / f"x_grid_{year}.npy", x_grid.astype(np.float32))
    np.save(dst_year / f"anchors_open_{year}.npy", anchors.astype(np.float32))
    np.save(dst_year / f"times_{year}.npy", times)

    src_meta_path = src_year / f"meta_{year}.json"
    meta = {}
    if src_meta_path.exists():
        with open(src_meta_path) as f:
            meta = json.load(f)
    meta.update({
        "centered_at_median": True,
        "source_dataset": str(src),
        "n_windows": int(T),
        "n_degenerate": int(n_degenerate),
    })
    with open(dst_year / f"meta_{year}.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)

    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="*", default=None,
                    help="Years to process (default: every subdir under SRC_ROOT)")
    ap.add_argument("--src", default=str(SRC_ROOT))
    ap.add_argument("--dst", default=str(DST_ROOT))
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    if args.years is None:
        years = sorted([p.name for p in src.iterdir() if p.is_dir()])
    else:
        years = args.years

    print(f"Source: {src}")
    print(f"Dest:   {dst}")
    print(f"Years:  {len(years)}  ({years[0]}..{years[-1]})")
    print(f"Dry run: {args.dry_run}\n")

    total_T = 0
    total_deg = 0
    for y in years:
        s = process_year(y, src, dst, dry_run=args.dry_run)
        total_T += s["n_windows"]
        total_deg += s["n_degenerate"]
        print(f"  {y}: T={s['n_windows']:>4d} deg={s['n_degenerate']:>3d}  "
              f"med μ={s['median_mean']:+.5f} σ={s['median_std']:.5f} "
              f"range=({s['median_min']:+.4f}, {s['median_max']:+.4f})")

    print(f"\nTotal: {total_T} days, {total_deg} degenerate.")


if __name__ == "__main__":
    main()
