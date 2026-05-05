"""VIX gradient backtest — port of dvol_gradient_backtest.py for daily / VIX.

Strategy: every Nth window, compute signal = pred_std − σ_implied_1d.
Take a (synthetic) position in VIX, hold N business days (default 5 = 1
week), close, observe ΔVIX, accumulate PnL.

Non-overlapping by default (step = 5 trading days). PnL is in VIX index
points and is directly proportional to VIX-futures PnL up to the term-
structure factor (which we omit since we report relative metrics).

Caveats:
    - Synthetic ΔVIX (no bid-ask, no VIX-futures contango/carry).
    - Continuous z-position calibrated using train-period stats only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qm_pdf_trader.data.splits import IVE_VIX_SPLIT
from qm_pdf_trader.data.dataset import PDFSequenceDataset

# Reuse helpers we already wrote in probe_vix_gradient.py.
import importlib.util
_probe = Path(__file__).resolve().parent / "probe_vix_gradient.py"
spec = importlib.util.spec_from_file_location("_probe_vix", _probe)
_p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_p)
load_model = _p.load_model
collect_window_data = _p.collect_window_data


DATA = "data/processed/IVE_pdf_daily_logretMedian_uw_nx128_kde"
VIX_PATH = "data/raw/yfinance/vix_daily_1990-01-02_2026-05-01.parquet"
N_DAYS_PER_YEAR = 252
TRADING_DAYS_PER_WEEK = 5


def collect_signal_and_vix(model, ds, horizon, device, cfg, vix_df, hold_days: int):
    """Per window: signal = pred_std − σ_implied_1d, vix_now, vix_future (hold days)."""
    pred_std, realized, times = collect_window_data(model, ds, horizon, device, cfg)

    vix_df = vix_df.copy()
    vix_df["timestamp"] = pd.to_datetime(vix_df["timestamp"], utc=True).astype(
        "datetime64[ns, UTC]"
    )
    vix_df = vix_df[["timestamp", "close"]].sort_values("timestamp")

    def asof(ts):
        df_ts = pd.DataFrame({"timestamp": ts}).sort_values("timestamp")
        merged = pd.merge_asof(
            df_ts, vix_df, on="timestamp", direction="backward",
            tolerance=pd.Timedelta("5D"),
        )
        return merged["close"].to_numpy()

    vix_now = asof(times)
    if np.isnan(vix_now).any():
        n = int(np.isnan(vix_now).sum())
        raise RuntimeError(f"VIX@now missing for {n} windows")

    sigma_imp_1d = (vix_now / 100.0) / np.sqrt(N_DAYS_PER_YEAR)
    future_times = times + pd.tseries.offsets.BDay(hold_days)
    vix_fut = asof(future_times)

    signal = pred_std - sigma_imp_1d
    return signal, vix_now, vix_fut


def evaluate_positions(positions, vix_now, vix_fut, valid, n_periods_per_year):
    delta = vix_fut - vix_now
    pnl = positions * delta
    mask = valid & np.isfinite(pnl) & (positions != 0)
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "tot": 0.0, "mean": 0.0, "hit": 0.0, "sh_ann": 0.0, "max_dd": 0.0}
    pnl_active = pnl[mask]
    cumpnl = np.cumsum(pnl_active)
    max_dd = float((np.maximum.accumulate(cumpnl) - cumpnl).max())
    sh = float(pnl_active.mean() / max(pnl_active.std(), 1e-12))
    sh_ann = sh * np.sqrt(n_periods_per_year)
    return {
        "n": n,
        "tot": float(pnl_active.sum()),
        "mean": float(pnl_active.mean()),
        "hit": float(np.mean(pnl_active > 0)),
        "sh_ann": sh_ann,
        "max_dd": max_dd,
    }


def make_strategies(signal, valid_mask, train_mu, train_sigma, q_long=0.30, q_short=0.30):
    n = len(signal)
    pos = {}
    pos["always_long"] = np.where(valid_mask, +1.0, 0.0)
    pos["always_short"] = np.where(valid_mask, -1.0, 0.0)
    pos["sign(signal)"] = np.where(valid_mask, np.sign(signal), 0.0)

    valid_signals = signal[valid_mask]
    if len(valid_signals) >= 5:
        long_cut = np.quantile(valid_signals, 1.0 - q_long)
        short_cut = np.quantile(valid_signals, q_short)
        pos[f"long_top_{int(q_long*100)}%"] = np.where(
            valid_mask & (signal > long_cut), +1.0, 0.0
        )
        pos[f"longshort_{int(q_long*100)}/{int(q_short*100)}%"] = np.where(
            valid_mask, np.where(signal > long_cut, +1.0,
                                 np.where(signal < short_cut, -1.0, 0.0)),
            0.0,
        )

    z = (signal - train_mu) / max(train_sigma, 1e-12)
    z = np.clip(z, -1.0, 1.0)
    pos["continuous_z (train-cal)"] = np.where(valid_mask, z, 0.0)
    return pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--hold_days", type=int, default=TRADING_DAYS_PER_WEEK,
                    help="Hold a position for N business days (matches step_windows).")
    ap.add_argument("--step_windows", type=int, default=TRADING_DAYS_PER_WEEK,
                    help="Window step between non-overlapping trades.")
    ap.add_argument("--q_long", type=float, default=0.30)
    ap.add_argument("--q_short", type=float, default=0.30)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.checkpoint, device)
    context_len = cfg.get("context_len", 1)
    vix_df = pd.read_parquet(VIX_PATH)

    n_periods_per_year = max(1, int(round(N_DAYS_PER_YEAR / args.step_windows)))
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Step: every {args.step_windows} days, hold {args.hold_days} days "
          f"({n_periods_per_year} periods/yr).")

    # Train stats for continuous z-sizing
    train_ds = PDFSequenceDataset(
        DATA, IVE_VIX_SPLIT.train_months,
        context_len=context_len, horizon=args.horizon,
    )
    sig_tr, vix_now_tr, vix_fut_tr = collect_signal_and_vix(
        model, train_ds, args.horizon, device, cfg, vix_df, args.hold_days,
    )
    train_mu = float(sig_tr.mean())
    train_sigma = float(sig_tr.std())
    print(f"Train signal stats: mu={train_mu:+.6f}  sigma={train_sigma:.6f}")

    splits = {"train": (sig_tr, vix_now_tr, vix_fut_tr)}
    for name, keys in [("val", IVE_VIX_SPLIT.val_months),
                       ("test", IVE_VIX_SPLIT.test_months)]:
        ds = PDFSequenceDataset(DATA, keys, context_len=context_len, horizon=args.horizon)
        splits[name] = collect_signal_and_vix(
            model, ds, args.horizon, device, cfg, vix_df, args.hold_days,
        )

    for split_name, (sig, vix_now, vix_fut) in splits.items():
        n_win = len(sig)
        entry_mask = np.zeros(n_win, dtype=bool)
        entry_mask[::args.step_windows] = True
        valid_mask = entry_mask & np.isfinite(vix_fut)
        delta_valid = (vix_fut - vix_now)[valid_mask]
        print(f"\n[{split_name}]  windows={n_win}  trades={int(valid_mask.sum())}  "
              f"ΔVIX/trade: mean={delta_valid.mean():+.3f}  std={delta_valid.std():.3f}")

        positions = make_strategies(
            sig, valid_mask, train_mu, train_sigma,
            q_long=args.q_long, q_short=args.q_short,
        )

        print(f"  {'strategy':<28} {'n':>4} {'tot_pnl':>9} {'mean':>8} "
              f"{'hit':>5} {'sh_ann':>7} {'maxDD':>7}")
        print(f"  {'-'*28} {'-'*4} {'-'*9} {'-'*8} {'-'*5} {'-'*7} {'-'*7}")
        for name, p in positions.items():
            r = evaluate_positions(p, vix_now, vix_fut, valid_mask, n_periods_per_year)
            print(
                f"  {name:<28} {r['n']:>4d} {r['tot']:>+9.3f} {r['mean']:>+8.4f} "
                f"{r['hit']*100:>4.1f}% {r['sh_ann']:>+7.2f} {r['max_dd']:>7.3f}"
            )


if __name__ == "__main__":
    main()
