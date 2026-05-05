"""Test whether the model's predicted vol forecasts changes in VIX.

Direct port of probe_dvol_gradient.py, adapted to:
  - daily windows (one PDF per RTH trading day)
  - VIX (daily close) as the implied-vol index, in lieu of DVOL
  - N_DAYS_PER_YEAR = 252 for annualization
  - prediction horizons in trading days

If pred_vol carries information that the option market hasn't priced in, then
pred_vol[t] should correlate with VIX[t+H] − VIX[t] for some forecast horizon
H. Three candidate predictor signals are tested:
    naive       : pred_std[t]                         raw vol forecast
    surprise    : pred_std[t] − rolling_realized[t]   forecast minus persistence
    vs_implied  : pred_std[t] − σ_imp_1d[t]           forecast minus market

against VIX change at horizons H ∈ {1d, 2d, 5d, 10d, 21d}.

Reports per (signal × H × split) the Pearson correlation, sign hit rate
(does the signal correctly predict the direction of VIX change), and sample
size after dropping the tail.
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
from qm_pdf_trader.qm.model import QMPDFModel, MultiLagQMPDFModel
from qm_pdf_trader.qm.h_encoder import build_h_encoder
from qm_pdf_trader.qm.combination import build_combiner
from qm_pdf_trader.qm.trading_head import TradingHead
from qm_pdf_trader.backtest.signals import pdf_variance


DATA = "data/processed/IVE_pdf_daily_logretMedian_uw_nx128_kde"
VIX_PATH = "data/raw/yfinance/vix_daily_1990-01-02_2026-05-01.parquet"
N_DAYS_PER_YEAR = 252

# Forecast horizons in trading days.
HORIZONS_DAYS = [1, 2, 5, 10, 21]


def load_model(checkpoint_path: str, device: torch.device) -> tuple:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    n_lags = cfg.get("n_lags", 1)

    if n_lags > 1 and cfg.get("h_encoder_type") is not None:
        h_encoder = build_h_encoder(cfg)
        combiner = build_combiner(cfg)
        drift_feature_dim = cfg.get("drift_feature_dim", 0)
        trading_head = None
        if cfg.get("use_trading_head", False):
            trading_head = TradingHead(
                temporal_dim=cfg["h_encoder_hidden"],
                hidden_dim=cfg.get("trading_head_hidden", 32),
                drift_dim=drift_feature_dim,
            )
        model = MultiLagQMPDFModel(
            nx=cfg["nx"], bandwidth=cfg["bandwidth"],
            phase_hidden=cfg["phase_hidden"],
            dt=cfg["dt"], learnable_dt=cfg["learnable_dt"],
            n_lags=n_lags, h_encoder=h_encoder, combiner=combiner,
            trading_head=trading_head,
            drift_feature_dim=drift_feature_dim,
            direction_head_dim=cfg.get("direction_head_dim", 0),
            direction_context_len=(
                cfg.get("context_len", 0)
                if cfg.get("median_feature_dim", 0) > 0 else 0
            ),
            direction_time_dim=cfg.get("direction_time_dim", 0),
        ).to(device)
    else:
        h_encoder = None
        if cfg.get("h_encoder_type") is not None:
            h_encoder = build_h_encoder(cfg)
        model = QMPDFModel(
            nx=cfg["nx"], bandwidth=cfg["bandwidth"],
            phase_hidden=cfg["phase_hidden"],
            dt=cfg["dt"], learnable_dt=cfg["learnable_dt"],
            h_encoder=h_encoder,
        ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg


def collect_window_data(model, ds, horizon, device, cfg):
    """Per window: pred_std (1d log-return units), realized log return, time."""
    drift_dim = cfg.get("drift_feature_dim", 0)
    median_dim = cfg.get("median_feature_dim", 0)
    direction_time_dim = cfg.get("direction_time_dim", 0)
    has_dir_head = getattr(model, "direction_head", None) is not None

    rows = []
    with torch.no_grad():
        for i in range(len(ds)):
            s = ds[i]
            x_grid = s["x_grid"].to(device)
            dx = float(s["dx"])
            ctx = s["x_pdfs"].unsqueeze(0).to(device)
            x_med = s["x_medians"].unsqueeze(0).to(device)

            kw = {"horizon": horizon, "dx": dx}
            if drift_dim or has_dir_head:
                kw["anchors"] = s["anchors"].unsqueeze(0).to(device)
            if median_dim:
                kw["context_medians"] = x_med
            if direction_time_dim:
                kw["target_time_feats"] = s["y_time_feats"].unsqueeze(0).to(device)
            out = model(ctx, **kw)

            centered = out["pred_pdfs"][:, 0]
            var = pdf_variance(centered, x_grid, dx).clamp(min=1e-12).item()
            pred_std = float(np.sqrt(var))

            anchors = s["anchors"].numpy()
            o0 = float(anchors[ds.context_len])
            o1 = float(anchors[ds.context_len + 1])
            r = float(np.log(o1 / o0))
            rows.append((pred_std, r))

    pred_stds = np.asarray([r[0] for r in rows])
    realized = np.asarray([r[1] for r in rows])
    entry_idx = [ds._indices[i] + ds.context_len for i in range(len(ds))]
    times_ns = ds.times[entry_idx]
    return pred_stds, realized, pd.to_datetime(times_ns, utc=True)


def align_vix_now_and_future(window_times, vix_df):
    """For each window time, return vix[t] AND vix[t+H_d] for H_d in HORIZONS_DAYS.

    VIX is daily — we use the latest close at-or-before each query time, with
    a tolerance of 5 days to absorb weekends, holidays, and the IVE 09:30-ET
    timestamp vs VIX 16:00-ET timestamp offset.
    """
    vix_df = vix_df.copy()
    vix_df["timestamp"] = pd.to_datetime(vix_df["timestamp"], utc=True).astype(
        "datetime64[ns, UTC]"
    )
    vix_df = vix_df[["timestamp", "close"]].sort_values("timestamp")

    def asof(ts):
        df_ts = pd.DataFrame({"timestamp": ts}).sort_values("timestamp")
        merged = pd.merge_asof(
            df_ts, vix_df,
            on="timestamp", direction="backward",
            tolerance=pd.Timedelta("5D"),
        )
        return merged["close"].to_numpy()

    vix_now = asof(window_times)
    if np.isnan(vix_now).any():
        n = int(np.isnan(vix_now).sum())
        raise RuntimeError(f"VIX@now missing for {n} windows")

    futures = {}
    # business-day timedelta avoids landing on weekends without a close.
    for h in HORIZONS_DAYS:
        future_times = window_times + pd.tseries.offsets.BDay(h)
        futures[h] = asof(future_times)
    return vix_now, futures


def rolling_realized_std(realized: np.ndarray, k: int = 21) -> np.ndarray:
    """Rolling RMS of past k log-returns; first k entries are nan."""
    rms = np.full_like(realized, np.nan, dtype=np.float64)
    sq = realized * realized
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    for i in range(k, len(realized)):
        rms[i] = np.sqrt(csum[i] - csum[i - k]) / np.sqrt(k)
    return rms


def safe_corr(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 5:
        return float("nan"), 0
    xm, ym = x[mask], y[mask]
    if xm.std() < 1e-12 or ym.std() < 1e-12:
        return float("nan"), int(mask.sum())
    return float(np.corrcoef(xm, ym)[0, 1]), int(mask.sum())


def sign_hit(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 5:
        return float("nan")
    xm, ym = x[mask], y[mask]
    return float(np.mean(np.sign(xm) == np.sign(ym)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--horizon", type=int, default=5,
                    help="Model rollout horizon for inference (days).")
    ap.add_argument("--rolling_k", type=int, default=21,
                    help="Window for rolling realized RMS (in trading days).")
    ap.add_argument("--vix_path", default=VIX_PATH)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.checkpoint, device)
    context_len = cfg.get("context_len", 1)
    vix_df = pd.read_parquet(args.vix_path)

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Rolling-realized window: {args.rolling_k} trading days")
    print(f"Forecast horizons (trading days): {HORIZONS_DAYS}")

    splits = {
        "train": IVE_VIX_SPLIT.train_months,
        "val":   IVE_VIX_SPLIT.val_months,
        "test":  IVE_VIX_SPLIT.test_months,
    }

    for split_name, keys in splits.items():
        ds = PDFSequenceDataset(DATA, keys, context_len=context_len, horizon=args.horizon)
        pred_std, realized, times = collect_window_data(model, ds, args.horizon, device, cfg)
        vix_now, vix_fut = align_vix_now_and_future(times, vix_df)
        sigma_imp_1d = (vix_now / 100.0) / np.sqrt(N_DAYS_PER_YEAR)
        rolling_real = rolling_realized_std(realized, args.rolling_k)

        signals = {
            "naive_pred_std":         pred_std,
            "surprise (pred − roll)": pred_std - rolling_real,
            "vs_implied (pred − σ_imp_1d)": pred_std - sigma_imp_1d,
        }

        print(f"\n[{split_name}]  n={len(pred_std)}")
        print(f"  VIX@now: mean={vix_now.mean():.2f}  rolling_real ann (×√{N_DAYS_PER_YEAR:d}): "
              f"mean={(np.nanmean(rolling_real) * np.sqrt(N_DAYS_PER_YEAR) * 100):.2f}%")
        head = "  " + f"{'signal':<32} | " + "  ".join(f"{f'H={h}d':<14}" for h in HORIZONS_DAYS)
        print(head)
        print("  " + "-" * 32 + " | " + "  ".join("-" * 14 for _ in HORIZONS_DAYS))
        for sig_name, sig_vec in signals.items():
            cells = []
            for h in HORIZONS_DAYS:
                vix_change = vix_fut[h] - vix_now
                c, n = safe_corr(sig_vec, vix_change)
                sh = sign_hit(sig_vec - np.nanmean(sig_vec), vix_change)
                cells.append(f"{c:+.3f}/{sh*100:>4.1f}%")
            print(f"  {sig_name:<32} | " + "  ".join(f"{c:<14}" for c in cells))


if __name__ == "__main__":
    main()
