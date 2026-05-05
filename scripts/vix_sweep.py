"""VIX-gradient parameter sweep — port of dvol_sweep.py.

Caches per-window pred_std, σ_imp_1d, rolling_realized once per split. Then
loops over:
    holding ∈ {1d, 2d, 5d, 10d, 21d}             trading-day hold periods
    q_long  ∈ {0.50, 0.30, 0.20, 0.10, 0.05}     long top-q fraction
    signal  ∈ {vs_implied, surprise}             two predictor signals

Each cell: non-overlapping trades stepped by `holding`, long-only-top-q.
Reports Sharpe annualized + mean PnL per trade for each (signal × hold × q ×
split), and flags cells where train + val + test are *all* positive as the
robust-edge candidates.

PnL units: VIX index points (synthetic; ignores VIX-futures spread/contango).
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

HOLDINGS = [1, 2, 5, 10, 21]              # trading days
QUANTILES = [0.50, 0.30, 0.20, 0.10, 0.05]
ROLLING_K = 21                            # ~1-month rolling realized RMS


def rolling_realized_std(realized: np.ndarray, k: int) -> np.ndarray:
    rms = np.full_like(realized, np.nan, dtype=np.float64)
    sq = realized * realized
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    for i in range(k, len(realized)):
        rms[i] = np.sqrt(csum[i] - csum[i - k]) / np.sqrt(k)
    return rms


def cache_split(model, ds, horizon, device, cfg, vix_df):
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
    sigma_imp_1d = (vix_now / 100.0) / np.sqrt(N_DAYS_PER_YEAR)
    futures = {h: asof(times + pd.tseries.offsets.BDay(h)) for h in HOLDINGS}
    rolling = rolling_realized_std(realized, ROLLING_K)
    return {
        "pred_std": pred_std,
        "sigma_imp_1d": sigma_imp_1d,
        "rolling_real": rolling,
        "vix_now": vix_now,
        "vix_fut": futures,
        "n": len(pred_std),
    }


def evaluate_long_top_q(signal, vix_now, vix_fut, step_win, q_long):
    n = len(signal)
    entry_mask = np.zeros(n, dtype=bool)
    entry_mask[::step_win] = True
    valid = entry_mask & np.isfinite(vix_fut) & np.isfinite(signal)
    valid_signals = signal[valid]
    if len(valid_signals) < 5:
        return None
    cutoff = float(np.quantile(valid_signals, 1.0 - q_long))
    long_mask = valid & (signal > cutoff)
    n_tr = int(long_mask.sum())
    if n_tr < 2:
        return {"n": n_tr, "tot": 0.0, "mean": 0.0, "hit": 0.0, "sh_ann": 0.0}
    pnl = (vix_fut - vix_now)[long_mask]
    if pnl.std() < 1e-12:
        return {"n": n_tr, "tot": float(pnl.sum()), "mean": float(pnl.mean()),
                "hit": float((pnl > 0).mean()), "sh_ann": 0.0}
    n_per_year = N_DAYS_PER_YEAR / step_win
    sh_ann = float(pnl.mean() / pnl.std() * np.sqrt(n_per_year))
    return {
        "n": n_tr,
        "tot": float(pnl.sum()),
        "mean": float(pnl.mean()),
        "hit": float((pnl > 0).mean()),
        "sh_ann": sh_ann,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--horizon", type=int, default=5)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.checkpoint, device)
    context_len = cfg.get("context_len", 1)
    vix_df = pd.read_parquet(VIX_PATH)

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Holdings (trading days): {HOLDINGS}  Quantiles: {QUANTILES}")
    print(f"Rolling-realized window: {ROLLING_K} trading days")

    splits = {}
    for name, keys in [("train", IVE_VIX_SPLIT.train_months),
                       ("val",   IVE_VIX_SPLIT.val_months),
                       ("test",  IVE_VIX_SPLIT.test_months)]:
        ds = PDFSequenceDataset(DATA, keys, context_len=context_len, horizon=args.horizon)
        splits[name] = cache_split(model, ds, args.horizon, device, cfg, vix_df)
        print(f"  {name}: cached n={splits[name]['n']}")

    signals_per_split = {
        name: {
            "vs_implied": c["pred_std"] - c["sigma_imp_1d"],
            "surprise":   c["pred_std"] - c["rolling_real"],
        }
        for name, c in splits.items()
    }

    print(f"\n{'='*112}")
    print(f"LONG-ONLY-TOP-Q SWEEP   (signal × hold × q  →  train | val | test:  Sharpe_ann | mean_PnL | n_trades)")
    print(f"{'='*112}")
    for sig_name in ("vs_implied", "surprise"):
        print(f"\n  Signal: {sig_name}")
        print(f"  {'hold':>5}  {'q':>5}  | "
              f"{'train_sh':>8} {'tr_mean':>8} {'tr_n':>5}  | "
              f"{'val_sh':>7} {'val_mean':>9} {'val_n':>5}  | "
              f"{'test_sh':>8} {'test_mean':>10} {'test_n':>6}  | {'robust?':>8}")
        print(f"  {'-'*5}  {'-'*5}  | "
              f"{'-'*8} {'-'*8} {'-'*5}  | "
              f"{'-'*7} {'-'*9} {'-'*5}  | "
              f"{'-'*8} {'-'*10} {'-'*6}  | {'-'*8}")
        for h_days in HOLDINGS:
            for q in QUANTILES:
                cells = {}
                for split_name in ("train", "val", "test"):
                    c = splits[split_name]
                    sig = signals_per_split[split_name][sig_name]
                    r = evaluate_long_top_q(
                        sig, c["vix_now"], c["vix_fut"][h_days], h_days, q,
                    )
                    cells[split_name] = r
                if any(c is None for c in cells.values()):
                    continue
                robust = (
                    cells["train"]["mean"] > 0
                    and cells["val"]["mean"] > 0
                    and cells["test"]["mean"] > 0
                )
                tag = "✓" if robust else ""
                hold_label = f"{h_days}d"
                print(
                    f"  {hold_label:>5}  {q:>5.2f}  | "
                    f"{cells['train']['sh_ann']:>+8.2f} {cells['train']['mean']:>+8.3f} "
                    f"{cells['train']['n']:>5d}  | "
                    f"{cells['val']['sh_ann']:>+7.2f} {cells['val']['mean']:>+9.3f} "
                    f"{cells['val']['n']:>5d}  | "
                    f"{cells['test']['sh_ann']:>+8.2f} {cells['test']['mean']:>+10.3f} "
                    f"{cells['test']['n']:>6d}  | {tag:>8}"
                )


if __name__ == "__main__":
    main()
