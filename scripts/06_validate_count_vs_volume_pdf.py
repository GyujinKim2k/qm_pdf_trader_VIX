"""Validate count-weighted PDFs ≈ volume-weighted PDFs on the same bars.

The Kibot tickbidask1 endpoint we use for IVE 1-min history has no volume
column, so the original BTC pipeline's volume-weighted KDE becomes count-
weighted (uniform per-minute weight). To check this is acceptable, we pull
recent IVE 1-min bars from yfinance (which DOES have volume) and build per-
day PDFs both ways from the same bars/grid, then compare.

Decision rule (heuristic): if the median symmetric-KL across days < 0.05 nats
and the relative |Δstd|/std < 0.05, count-weighting is fine.

Output: console report + plot saved to plots/count_vs_volume_pdf.png
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[0]))
# Reuse the original PDF helpers (importing from the script directly is hacky
# but avoids touching unported code). The functions are pure utilities.
import importlib.util as _ilu

_helpers_path = (
    Path(__file__).resolve().parents[1] / "scripts" / "01_build_pdf_120m_open_anchor.py"
)
# Fallback: helpers may not exist yet on first run; redefine inline.
try:
    spec = _ilu.spec_from_file_location("_pdf_helpers", _helpers_path)
    _h = _ilu.module_from_spec(spec)
    spec.loader.exec_module(_h)
    gaussian_kernel_1d = _h.gaussian_kernel_1d
    fft_convolve_same_rows = _h.fft_convolve_same_rows
except Exception:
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


# Grid params chosen to match the planned VIX-fork PDF builder.
NX = 128
X_MIN = -0.12
X_MAX = +0.12
BANDWIDTH = 0.0045


def fetch_ive_1min(period: str = "5d") -> pd.DataFrame:
    df = yf.download("IVE", period=period, interval="1m",
                     auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df = df.droplevel(-1, axis=1)
    df = df.copy()
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[["Open", "High", "Low", "Close", "Volume"]].rename(
        columns={"Open": "open", "High": "high", "Low": "low",
                 "Close": "close", "Volume": "volume"}
    )
    # Restrict to RTH 13:30–20:00 UTC == 09:30–16:00 ET (DST-naive approximation).
    et = df.index.tz_convert("America/New_York")
    rth = (et.hour > 9) | ((et.hour == 9) & (et.minute >= 30))
    rth &= et.hour < 16
    df = df[rth]
    df["date_et"] = et[rth].date
    return df


def build_pdf_one_day(prices: np.ndarray, weights: np.ndarray,
                      grid: np.ndarray, dx: float, kernel: np.ndarray) -> np.ndarray:
    """Build a single-day PDF: histogram (weighted) → KDE smooth → normalize."""
    anchor = prices[0]
    x = np.log(prices / anchor)
    x = np.clip(x, X_MIN, X_MAX)
    b = np.floor((x - X_MIN) / dx).astype(np.int64)
    b = np.clip(b, 0, NX - 1)
    H = np.bincount(b, weights=weights, minlength=NX).astype(np.float64)
    Hs = fft_convolve_same_rows(H[None, :], kernel)[0]
    s = float(Hs.sum())
    if s <= 0:
        return np.ones(NX, dtype=np.float64) / (NX * dx)
    return Hs / (s * dx)


def sym_kl(p: np.ndarray, q: np.ndarray, dx: float, eps: float = 1e-12) -> float:
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)
    kl_pq = float((p * np.log(p / q)).sum() * dx)
    kl_qp = float((q * np.log(q / p)).sum() * dx)
    return 0.5 * (kl_pq + kl_qp)


def moments(p: np.ndarray, grid: np.ndarray, dx: float) -> tuple[float, float]:
    mean = float((p * grid).sum() * dx)
    var = float((p * (grid - mean) ** 2).sum() * dx)
    return mean, float(np.sqrt(max(var, 0.0)))


def main():
    out_dir = Path("plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Fetching IVE 1-min from yfinance (last 5 days)…")
    df = fetch_ive_1min(period="5d")
    print(f"  {len(df)} bars, dates: {sorted(set(df['date_et']))}")
    print(f"  volume: median={int(df['volume'].median()):,d}, "
          f"min={int(df['volume'].min()):,d}, max={int(df['volume'].max()):,d}")

    grid = np.linspace(X_MIN, X_MAX, NX, dtype=np.float64)
    dx = float(grid[1] - grid[0])
    kernel = gaussian_kernel_1d(dx=dx, bandwidth=BANDWIDTH)

    rows = []
    pdfs_by_day: dict = {}

    for date, day_df in df.groupby("date_et"):
        if len(day_df) < 30:
            print(f"  skip {date}: only {len(day_df)} bars")
            continue
        prices = day_df["close"].to_numpy(dtype=np.float64)
        vols = day_df["volume"].to_numpy(dtype=np.float64)

        pdf_count = build_pdf_one_day(prices, np.ones_like(prices), grid, dx, kernel)
        pdf_volw = build_pdf_one_day(prices, vols, grid, dx, kernel)

        l2 = float(np.sqrt(((pdf_count - pdf_volw) ** 2).sum() * dx))
        kl = sym_kl(pdf_count, pdf_volw, dx)
        mu_c, sd_c = moments(pdf_count, grid, dx)
        mu_v, sd_v = moments(pdf_volw, grid, dx)
        rel_d_sd = abs(sd_c - sd_v) / max(sd_v, 1e-12)

        rows.append({
            "date": str(date), "n_bars": len(day_df),
            "L2": l2, "sym_KL_nats": kl,
            "mean_count": mu_c, "mean_vol": mu_v,
            "std_count": sd_c, "std_vol": sd_v,
            "rel_d_std": rel_d_sd,
        })
        pdfs_by_day[str(date)] = (pdf_count, pdf_volw)

    res = pd.DataFrame(rows)
    if res.empty:
        print("No usable days. Try a longer period.")
        return
    print("\nPer-day comparison:")
    print(res.to_string(index=False, float_format=lambda v: f"{v: .5f}"))

    print("\nSummary:")
    print(f"  median sym-KL  = {res['sym_KL_nats'].median():.4f} nats   (target < 0.05)")
    print(f"  median |Δstd|/std = {res['rel_d_std'].median():.4f}        (target < 0.05)")
    print(f"  median |Δmean| = {(res['mean_count'] - res['mean_vol']).abs().median():.6f}")

    verdict = "PASS" if (res['sym_KL_nats'].median() < 0.05
                          and res['rel_d_std'].median() < 0.05) else "FAIL"
    print(f"  verdict: {verdict}")

    # Plot side-by-side per day.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(pdfs_by_day)
    cols = min(n, 3)
    rowsp = (n + cols - 1) // cols
    fig, axes = plt.subplots(rowsp, cols, figsize=(5 * cols, 3 * rowsp), squeeze=False)
    for i, (date, (pc, pv)) in enumerate(pdfs_by_day.items()):
        ax = axes[i // cols][i % cols]
        ax.plot(grid, pc, label="count-weighted", lw=1.5)
        ax.plot(grid, pv, label="volume-weighted", lw=1.5, alpha=0.85)
        ax.set_title(f"{date}  (sym-KL={res.iloc[i]['sym_KL_nats']:.4f})")
        ax.set_xlabel("log-return vs day open")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_xlim(-0.025, 0.025)  # focus on bulk of mass for daily SPX
    for j in range(n, rowsp * cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle("Count-weighted vs Volume-weighted intraday IVE PDFs")
    fig.tight_layout()
    out_png = out_dir / "count_vs_volume_pdf.png"
    fig.savefig(out_png, dpi=130)
    print(f"\nplot: {out_png}")


if __name__ == "__main__":
    main()
