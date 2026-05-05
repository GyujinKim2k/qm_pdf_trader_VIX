"""Script 10: Train the QM Hamiltonian model (two-head: shape + direction).

Defaults reflect the canonical two-head pipeline: median-anchored PDFs with
attention encoder, n_lags=6, drift features on, signal-loss balanced, and
direction head supervised by NMSE on the per-window median.

Curriculum learning schedule:
    Phase 1 (epochs 0-49):    horizon=1,  lr=3e-4
    Phase 2 (epochs 50-99):   horizon=5,  lr=1e-4
    Phase 3 (epochs 100-149): horizon=20, lr=3e-5

Usage (canonical two-head training):
    python scripts/10_train_qm_hamiltonian.py \
        --split extended --output_dir runs/<run_name>
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from qm_pdf_trader.data.splits import IVE_VIX_SPLIT
from qm_pdf_trader.data.dataset import PDFSequenceDataset
from qm_pdf_trader.qm.model import QMPDFModel, MultiLagQMPDFModel
from qm_pdf_trader.qm.h_encoder import build_h_encoder
from qm_pdf_trader.qm.combination import build_combiner
from qm_pdf_trader.qm.trading_head import TradingHead
from qm_pdf_trader.losses.rollout_loss import RolloutLoss
from qm_pdf_trader.utils.seed import seed_everything
from qm_pdf_trader.utils.logging import MetricLogger


@dataclass
class TrainConfig:
    # Data
    data_root: str = "data/processed/IVE_pdf_daily_logretMedian_uw_nx128_kde"
    context_len: int = 24

    # Model
    nx: int = 128
    bandwidth: int = 5
    phase_hidden: int = 32
    dt: float = 1.0
    learnable_dt: bool = False

    # H-encoder
    h_encoder_type: str = "attention"
    h_encoder_hidden: int = 32
    h_encoder_attn_heads: int = 4
    h_encoder_attn_layers: int = 2
    h_encoder_attn_dropout: float = 0.1

    # Multi-lag superposition
    n_lags: int = 6
    combiner_type: str = "mlp"

    # Loss
    base_loss: str = "cramer"
    gamma: float = 0.95
    lambda_spectral: float = 0.01
    lambda_signal: float = 0.05
    signal_warmup_epoch: int = 50
    signal_weights: dict[str, float] | None = None
    lambda_pnl: float = 0.0
    pnl_warmup_epoch: int = 50
    pnl_cost_bps: float = 5.0
    pnl_fill_sharpness: float = 100.0
    use_trading_head: bool = False
    trading_head_hidden: int = 32
    # A1: exogenous drift features (log-return lags into the H-encoder)
    drift_feature_dim: int = 4
    # Two-head architecture: median embedding into encoder + direction head
    median_feature_dim: int = 1
    direction_head_dim: int = 64
    direction_time_dim: int = 4
    lambda_direction: float = 1.0

    # Training
    batch_size: int = 64
    weight_decay: float = 1e-4
    seed: int = 42
    patience: int = 15

    # Curriculum: list of (epochs, horizon, lr)
    curriculum: list[tuple[int, int, float]] | None = None

    # Output
    output_dir: str = "runs/qm_vix_train"

    def __post_init__(self):
        if self.curriculum is None:
            self.curriculum = [
                (50, 1, 3e-4),
                (50, 5, 1e-4),
                (50, 20, 3e-5),
            ]


def train_epoch(
    model: QMPDFModel,
    loader: DataLoader,
    loss_fn: RolloutLoss,
    optimizer: torch.optim.Optimizer,
    horizon: int,
    device: torch.device,
    use_context: bool = False,
    context_len: int = 1,
    use_trading_head: bool = False,
    drift_feature_dim: int = 0,
    use_medians: bool = False,
) -> dict:
    model.train()
    total_loss = 0.0
    total_signal_loss = 0.0
    total_pnl_loss = 0.0
    total_mean_pnl = 0.0
    total_fill_rate = 0.0
    total_abs_dir = 0.0
    total_direction_loss = 0.0
    n_batches = 0

    needs_anchors = use_trading_head or drift_feature_dim > 0

    for batch in loader:
        x_pdfs = batch["x_pdfs"].to(device)  # (B, context_len, nx)
        y_pdfs = batch["y_pdfs"].to(device)  # (B, horizon, nx)
        x_grid = batch["x_grid"][0].to(device)  # (nx,)
        dx = batch["dx"][0].item()
        anchors = batch["anchors"].to(device) if needs_anchors else None

        x_medians = y_medians = y_time_feats = None
        if use_medians:
            x_medians = batch["x_medians"].to(device)  # (B, context_len)
            y_medians = batch["y_medians"].to(device)  # (B, horizon)
            y_time_feats = batch["y_time_feats"].to(device)  # (B, horizon, time_dim)

        if use_context:
            model_input = x_pdfs             # (B, context_len, nx)
        else:
            model_input = x_pdfs[:, -1]      # (B, nx) legacy

        current_pdf = x_pdfs[:, -1]          # always last PDF for loss

        optimizer.zero_grad()
        model_kwargs = {"horizon": horizon, "dx": dx}
        if use_trading_head:
            model_kwargs["x_grid"] = x_grid
        if needs_anchors:
            model_kwargs["anchors"] = anchors
        if x_medians is not None:
            model_kwargs["context_medians"] = x_medians
        if y_time_feats is not None:
            model_kwargs["target_time_feats"] = y_time_feats
        out = model(model_input, **model_kwargs)
        loss_dict = loss_fn(
            out, y_pdfs, dx,
            x_grid=x_grid, current_pdf=current_pdf,
            anchors=anchors, context_len=context_len,
            target_medians=y_medians,
        )
        loss = loss_dict["total_loss"]
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        if "signal_loss" in loss_dict:
            total_signal_loss += loss_dict["signal_loss"]
        if "pnl_loss" in loss_dict:
            total_pnl_loss += loss_dict["pnl_loss"]
            total_mean_pnl += loss_dict["mean_pnl"]
            total_fill_rate += loss_dict["fill_rate"]
            total_abs_dir += loss_dict["mean_abs_direction"]
        if "direction_loss" in loss_dict:
            total_direction_loss += loss_dict["direction_loss"]
        n_batches += 1

    result = {"train_loss": total_loss / max(n_batches, 1)}
    if total_signal_loss > 0:
        result["train_signal_loss"] = total_signal_loss / max(n_batches, 1)
    if total_pnl_loss != 0.0:
        result["train_pnl_loss"] = total_pnl_loss / max(n_batches, 1)
        result["train_mean_pnl"] = total_mean_pnl / max(n_batches, 1)
        result["train_fill_rate"] = total_fill_rate / max(n_batches, 1)
        result["train_abs_dir"] = total_abs_dir / max(n_batches, 1)
    if total_direction_loss > 0:
        result["train_direction_loss"] = total_direction_loss / max(n_batches, 1)
    return result


@torch.no_grad()
def eval_epoch(
    model: QMPDFModel,
    loader: DataLoader,
    loss_fn: RolloutLoss,
    horizon: int,
    device: torch.device,
    use_context: bool = False,
    context_len: int = 1,
    use_trading_head: bool = False,
    drift_feature_dim: int = 0,
    use_medians: bool = False,
) -> dict:
    model.eval()
    total_loss = 0.0
    total_signal_loss = 0.0
    total_pnl_loss = 0.0
    total_mean_pnl = 0.0
    total_fill_rate = 0.0
    total_abs_dir = 0.0
    total_direction_loss = 0.0
    all_step_losses = []
    all_per_signal = {}
    all_per_step_dir: list[list[float]] = []
    unitarity_frob = 0.0
    n_batches = 0

    needs_anchors = use_trading_head or drift_feature_dim > 0

    for batch in loader:
        x_pdfs = batch["x_pdfs"].to(device)
        y_pdfs = batch["y_pdfs"].to(device)
        x_grid = batch["x_grid"][0].to(device)
        dx = batch["dx"][0].item()
        anchors = batch["anchors"].to(device) if needs_anchors else None

        x_medians = y_medians = y_time_feats = None
        if use_medians:
            x_medians = batch["x_medians"].to(device)
            y_medians = batch["y_medians"].to(device)
            y_time_feats = batch["y_time_feats"].to(device)

        if use_context:
            model_input = x_pdfs
        else:
            model_input = x_pdfs[:, -1]

        current_pdf = x_pdfs[:, -1]

        model_kwargs = {"horizon": horizon, "dx": dx}
        if use_trading_head:
            model_kwargs["x_grid"] = x_grid
        if needs_anchors:
            model_kwargs["anchors"] = anchors
        if x_medians is not None:
            model_kwargs["context_medians"] = x_medians
        if y_time_feats is not None:
            model_kwargs["target_time_feats"] = y_time_feats
        out = model(model_input, **model_kwargs)
        loss_dict = loss_fn(
            out, y_pdfs, dx,
            x_grid=x_grid, current_pdf=current_pdf,
            anchors=anchors, context_len=context_len,
            target_medians=y_medians,
        )

        total_loss += loss_dict["total_loss"].item()
        all_step_losses.append(loss_dict["per_step_losses"])
        unitarity_frob = loss_dict["unitarity_frob"]
        if "signal_loss" in loss_dict:
            total_signal_loss += loss_dict["signal_loss"]
            for k, v in loss_dict["per_signal"].items():
                all_per_signal[k] = all_per_signal.get(k, 0.0) + v
        if "pnl_loss" in loss_dict:
            total_pnl_loss += loss_dict["pnl_loss"]
            total_mean_pnl += loss_dict["mean_pnl"]
            total_fill_rate += loss_dict["fill_rate"]
            total_abs_dir += loss_dict["mean_abs_direction"]
        if "direction_loss" in loss_dict:
            total_direction_loss += loss_dict["direction_loss"]
            all_per_step_dir.append(loss_dict["per_step_direction"])
        n_batches += 1

    avg_loss = total_loss / max(n_batches, 1)

    # Average per-step losses
    avg_step = [0.0] * horizon
    for sl in all_step_losses:
        for k, v in enumerate(sl):
            avg_step[k] += v
    avg_step = [s / max(n_batches, 1) for s in avg_step]

    # Cramer-only loss for early stopping
    cramer_only = sum(
        (0.95 ** k) * s for k, s in enumerate(avg_step)
    )

    result = {
        "val_loss": avg_loss,
        "val_cramer": cramer_only,
        "per_step_losses": avg_step,
        "unitarity_frob": unitarity_frob,
        "spectral_penalty": loss_dict["spectral_penalty"],
    }
    if total_signal_loss > 0:
        result["val_signal_loss"] = total_signal_loss / max(n_batches, 1)
        result["per_signal"] = {
            k: v / max(n_batches, 1) for k, v in all_per_signal.items()
        }
    if total_pnl_loss != 0.0:
        result["val_pnl_loss"] = total_pnl_loss / max(n_batches, 1)
        result["val_mean_pnl"] = total_mean_pnl / max(n_batches, 1)
        result["val_fill_rate"] = total_fill_rate / max(n_batches, 1)
        result["val_abs_dir"] = total_abs_dir / max(n_batches, 1)
    if total_direction_loss > 0:
        result["val_direction_loss"] = total_direction_loss / max(n_batches, 1)
        if all_per_step_dir:
            steps = [0.0] * horizon
            for psd in all_per_step_dir:
                for k, v in enumerate(psd):
                    steps[k] += v
            result["per_step_direction"] = [
                s / len(all_per_step_dir) for s in steps
            ]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bandwidth", type=int, default=5)
    parser.add_argument("--phase_hidden", type=int, default=32)
    parser.add_argument("--base_loss", type=str, default="cramer")
    parser.add_argument("--lambda_spectral", type=float, default=0.01)
    parser.add_argument("--lambda_signal", type=float, default=0.05)
    parser.add_argument("--signal_warmup_epoch", type=int, default=50)
    # Per-signal weights (non-location defaults from DEFAULT_SIGNAL_WEIGHTS).
    # Explicit zero disables the signal (no computation, no gradient).
    parser.add_argument("--signal_weight_expected_return", type=float, default=0.0)
    parser.add_argument("--signal_weight_risk_reward", type=float, default=0.0)
    parser.add_argument("--signal_weight_log_variance", type=float, default=1.0)
    parser.add_argument("--signal_weight_skewness", type=float, default=1.0)
    parser.add_argument("--signal_weight_tail_ratio", type=float, default=3.0)
    parser.add_argument("--signal_weight_cvar_down", type=float, default=2.0)
    parser.add_argument("--signal_weight_cvar_up", type=float, default=2.0)
    parser.add_argument("--signal_weight_entropy", type=float, default=1.0)
    parser.add_argument("--signal_weight_divergence", type=float, default=0.0)
    parser.add_argument("--lambda_pnl", type=float, default=0.0)
    parser.add_argument("--pnl_warmup", type=int, default=50)
    parser.add_argument("--pnl_cost_bps", type=float, default=5.0)
    parser.add_argument("--pnl_fill_sharpness", type=float, default=100.0)
    parser.add_argument("--use_trading_head", action="store_true")
    parser.add_argument("--trading_head_hidden", type=int, default=32)
    parser.add_argument("--drift_feature_dim", type=int, default=4,
                        help="Exogenous drift features (log-return lags). "
                             "0=off, or 4 for k in {1,2,4,8}.")
    parser.add_argument("--median_feature_dim", type=int, default=1,
                        help="Pass per-window medians as a token-additive "
                             "embedding in the encoder. 1 = enable on the "
                             "median-anchored dataset.")
    parser.add_argument("--direction_head_dim", type=int, default=64,
                        help="Hidden dim for the direction (median) head. "
                             "0 = no direction head.")
    parser.add_argument("--direction_time_dim", type=int, default=4,
                        help="Per-step time-feature dim into direction head "
                             "(4 = sin/cos day-of-week + sin/cos day-of-year).")
    parser.add_argument("--lambda_direction", type=float, default=1.0,
                        help="Weight of NMSE(pred_medians, target_medians).")
    parser.add_argument("--data_root", type=str,
                        default="data/processed/IVE_pdf_daily_logretMedian_uw_nx128_kde",
                        help="Path to processed PDF dataset root.")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="runs/qm_vix_train")
    parser.add_argument("--split", type=str, default="ive_vix",
                        choices=["ive_vix"])
    # H-encoder args
    parser.add_argument("--h_encoder", type=str, default="attention",
                        choices=["cnn", "attention"],
                        help="H-encoder type")
    parser.add_argument("--context_len", type=int, default=24,
                        help="Context window size")
    parser.add_argument("--h_encoder_hidden", type=int, default=32)
    parser.add_argument("--h_encoder_attn_heads", type=int, default=4)
    parser.add_argument("--h_encoder_attn_layers", type=int, default=2)
    parser.add_argument("--h_encoder_attn_dropout", type=float, default=0.1)
    # Multi-lag args
    parser.add_argument("--n_lags", type=int, default=6,
                        help="Number of lag unitaries (1=single-lag, >1=multi-lag)")
    parser.add_argument("--combiner", type=str, default="mlp",
                        choices=["mlp", "fixed"],
                        help="Wavefunction combination method")
    args = parser.parse_args()

    split = IVE_VIX_SPLIT
    use_context = args.h_encoder is not None

    cfg = TrainConfig(
        bandwidth=args.bandwidth,
        phase_hidden=args.phase_hidden,
        base_loss=args.base_loss,
        lambda_spectral=args.lambda_spectral,
        lambda_signal=args.lambda_signal,
        signal_warmup_epoch=args.signal_warmup_epoch,
        signal_weights={
            "expected_return": args.signal_weight_expected_return,
            "risk_reward": args.signal_weight_risk_reward,
            "log_variance": args.signal_weight_log_variance,
            "skewness": args.signal_weight_skewness,
            "tail_ratio": args.signal_weight_tail_ratio,
            "cvar_down": args.signal_weight_cvar_down,
            "cvar_up": args.signal_weight_cvar_up,
            "entropy": args.signal_weight_entropy,
            "divergence": args.signal_weight_divergence,
        },
        lambda_pnl=args.lambda_pnl,
        pnl_warmup_epoch=args.pnl_warmup,
        pnl_cost_bps=args.pnl_cost_bps,
        pnl_fill_sharpness=args.pnl_fill_sharpness,
        use_trading_head=args.use_trading_head,
        trading_head_hidden=args.trading_head_hidden,
        drift_feature_dim=args.drift_feature_dim,
        median_feature_dim=args.median_feature_dim,
        direction_head_dim=args.direction_head_dim,
        direction_time_dim=args.direction_time_dim,
        lambda_direction=args.lambda_direction,
        data_root=args.data_root,
        batch_size=args.batch_size,
        seed=args.seed,
        output_dir=args.output_dir,
        context_len=args.context_len if use_context else 1,
        h_encoder_type=args.h_encoder,
        h_encoder_hidden=args.h_encoder_hidden,
        h_encoder_attn_heads=args.h_encoder_attn_heads,
        h_encoder_attn_layers=args.h_encoder_attn_layers,
        h_encoder_attn_dropout=args.h_encoder_attn_dropout,
        n_lags=args.n_lags,
        combiner_type=args.combiner,
    )

    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    # Model
    if cfg.n_lags > 1 and cfg.h_encoder_type is not None:
        # Multi-lag superposition model
        h_encoder = build_h_encoder(asdict(cfg))
        combiner = build_combiner(asdict(cfg))
        trading_head = None
        if cfg.use_trading_head:
            trading_head = TradingHead(
                temporal_dim=cfg.h_encoder_hidden,
                hidden_dim=cfg.trading_head_hidden,
                drift_dim=cfg.drift_feature_dim,
            )
            print(
                f"TradingHead: temporal_dim={cfg.h_encoder_hidden}, "
                f"hidden={cfg.trading_head_hidden}, "
                f"drift_dim={cfg.drift_feature_dim}"
            )
        # Direction head sees raw context_medians when median_feature_dim>0,
        # so its input width depends on context_len at construction time.
        direction_context_len = (
            cfg.context_len if cfg.median_feature_dim > 0 else 0
        )
        model = MultiLagQMPDFModel(
            nx=cfg.nx,
            bandwidth=cfg.bandwidth,
            phase_hidden=cfg.phase_hidden,
            dt=cfg.dt,
            learnable_dt=cfg.learnable_dt,
            n_lags=cfg.n_lags,
            h_encoder=h_encoder,
            combiner=combiner,
            trading_head=trading_head,
            drift_feature_dim=cfg.drift_feature_dim,
            direction_head_dim=cfg.direction_head_dim,
            direction_context_len=direction_context_len,
            direction_time_dim=cfg.direction_time_dim,
        ).to(device)
        print(f"Multi-lag model: n_lags={cfg.n_lags}, combiner={cfg.combiner_type}")
        print(f"H-encoder: {cfg.h_encoder_type}, context_len={cfg.context_len}")
        if cfg.drift_feature_dim > 0:
            print(f"Drift features: dim={cfg.drift_feature_dim}")
        if cfg.median_feature_dim > 0 or cfg.direction_head_dim > 0:
            print(
                f"Two-head: median_feature_dim={cfg.median_feature_dim}, "
                f"direction_head_dim={cfg.direction_head_dim}, "
                f"lambda_direction={cfg.lambda_direction}"
            )
    else:
        h_encoder = None
        if cfg.h_encoder_type is not None:
            h_encoder = build_h_encoder(asdict(cfg))
            print(f"H-encoder: {cfg.h_encoder_type}, context_len={cfg.context_len}")
        model = QMPDFModel(
            nx=cfg.nx,
            bandwidth=cfg.bandwidth,
            phase_hidden=cfg.phase_hidden,
            dt=cfg.dt,
            learnable_dt=cfg.learnable_dt,
            h_encoder=h_encoder,
        ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # Loss
    loss_fn = RolloutLoss(
        base_loss=cfg.base_loss,
        gamma=cfg.gamma,
        lambda_spectral=cfg.lambda_spectral,
        lambda_signal=cfg.lambda_signal,
        signal_weights=cfg.signal_weights,
        lambda_pnl=cfg.lambda_pnl,
        pnl_cost_bps=cfg.pnl_cost_bps,
        pnl_fill_sharpness=cfg.pnl_fill_sharpness,
        lambda_direction=cfg.lambda_direction,
    )
    target_lambda_signal = cfg.lambda_signal
    target_lambda_pnl = cfg.lambda_pnl

    # Logger
    logger = MetricLogger(out_dir / "logs")

    # Curriculum training
    global_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0

    for phase_idx, (n_epochs, horizon, lr) in enumerate(cfg.curriculum):
        print(f"\n{'='*60}")
        print(f"Curriculum Phase {phase_idx+1}: horizon={horizon}, lr={lr}, epochs={n_epochs}")
        print(f"{'='*60}")

        # Build datasets with current horizon
        train_ds = PDFSequenceDataset(
            cfg.data_root, split.train_months,
            context_len=cfg.context_len, horizon=horizon,
        )
        val_ds = PDFSequenceDataset(
            cfg.data_root, split.val_months,
            context_len=cfg.context_len, horizon=horizon,
        )

        print(f"  Train: {len(train_ds)} windows, Val: {len(val_ds)} windows")

        train_loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, shuffle=True,
            num_workers=0, drop_last=True,
        )
        val_loader = DataLoader(
            val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0,
        )

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=cfg.weight_decay,
        )

        # Reset patience for new phase
        patience_counter = 0
        best_phase_val = float("inf")

        for epoch in range(n_epochs):
            # Signal loss warmup
            if target_lambda_signal > 0 and loss_fn.signal_loss is not None:
                warmup = cfg.signal_warmup_epoch
                ramp_len = 10
                if global_epoch < warmup:
                    loss_fn.lambda_signal = 0.0
                elif global_epoch < warmup + ramp_len:
                    frac = (global_epoch - warmup) / ramp_len
                    loss_fn.lambda_signal = target_lambda_signal * frac
                else:
                    loss_fn.lambda_signal = target_lambda_signal

            # PnL loss warmup
            if target_lambda_pnl > 0 and loss_fn.pnl_loss is not None:
                warmup = cfg.pnl_warmup_epoch
                ramp_len = 10
                if global_epoch < warmup:
                    loss_fn.lambda_pnl = 0.0
                elif global_epoch < warmup + ramp_len:
                    frac = (global_epoch - warmup) / ramp_len
                    loss_fn.lambda_pnl = target_lambda_pnl * frac
                else:
                    loss_fn.lambda_pnl = target_lambda_pnl

            use_medians = (
                cfg.median_feature_dim > 0
                or cfg.direction_head_dim > 0
                or cfg.lambda_direction > 0
            )
            train_metrics = train_epoch(
                model, train_loader, loss_fn, optimizer, horizon, device,
                use_context=use_context,
                context_len=cfg.context_len,
                use_trading_head=cfg.use_trading_head,
                drift_feature_dim=cfg.drift_feature_dim,
                use_medians=use_medians,
            )
            val_metrics = eval_epoch(
                model, val_loader, loss_fn, horizon, device,
                use_context=use_context,
                context_len=cfg.context_len,
                use_trading_head=cfg.use_trading_head,
                drift_feature_dim=cfg.drift_feature_dim,
                use_medians=use_medians,
            )

            # Log
            log_kwargs = dict(
                phase=phase_idx + 1,
                horizon=horizon,
                lr=lr,
                train_loss=train_metrics["train_loss"],
                val_loss=val_metrics["val_loss"],
                unitarity_frob=val_metrics["unitarity_frob"],
                spectral_penalty=val_metrics["spectral_penalty"],
            )
            if "train_signal_loss" in train_metrics:
                log_kwargs["train_signal_loss"] = train_metrics["train_signal_loss"]
            if "val_signal_loss" in val_metrics:
                log_kwargs["val_signal_loss"] = val_metrics["val_signal_loss"]
            if "train_pnl_loss" in train_metrics:
                log_kwargs["train_pnl_loss"] = train_metrics["train_pnl_loss"]
                log_kwargs["train_mean_pnl"] = train_metrics["train_mean_pnl"]
                log_kwargs["train_fill_rate"] = train_metrics["train_fill_rate"]
                log_kwargs["train_abs_dir"] = train_metrics["train_abs_dir"]
            if "val_pnl_loss" in val_metrics:
                log_kwargs["val_pnl_loss"] = val_metrics["val_pnl_loss"]
                log_kwargs["val_mean_pnl"] = val_metrics["val_mean_pnl"]
                log_kwargs["val_fill_rate"] = val_metrics["val_fill_rate"]
                log_kwargs["val_abs_dir"] = val_metrics["val_abs_dir"]
            logger.log(global_epoch, **log_kwargs)
            logger.flush()  # persist per-epoch so we can tail metrics.csv mid-phase

            if (epoch + 1) % 5 == 0 or epoch == 0:
                step_str = ", ".join(
                    f"s{k+1}={v:.6f}" for k, v in enumerate(val_metrics["per_step_losses"][:5])
                )
                sig_str = ""
                if "val_signal_loss" in val_metrics:
                    sig_str = f" | sig={val_metrics['val_signal_loss']:.4f}"
                pnl_str = ""
                if "val_mean_pnl" in val_metrics:
                    pnl_str = (
                        f" | pnl={val_metrics['val_mean_pnl']:+.5f}"
                        f" fill={val_metrics['val_fill_rate']:.3f}"
                        f" |d|={val_metrics['val_abs_dir']:.2f}"
                    )
                dir_str = ""
                if "val_direction_loss" in val_metrics:
                    dir_str = f" | dir={val_metrics['val_direction_loss']:.4f}"
                print(
                    f"  Epoch {global_epoch:3d} | "
                    f"train={train_metrics['train_loss']:.6f} | "
                    f"val={val_metrics['val_loss']:.6f} | "
                    f"unit={val_metrics['unitarity_frob']:.2e}"
                    f"{sig_str}{pnl_str}{dir_str} | "
                    f"{step_str}"
                )

            # Early stopping
            val_cramer = val_metrics["val_cramer"]
            if val_cramer < best_phase_val:
                best_phase_val = val_cramer
                patience_counter = 0
                torch.save({
                    "epoch": global_epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_cramer,
                    "config": asdict(cfg),
                }, out_dir / "best_model.pt")
                best_val_loss = val_cramer
            else:
                patience_counter += 1
                if patience_counter >= cfg.patience:
                    print(f"  Early stopping at epoch {global_epoch}")
                    break

            global_epoch += 1

        logger.flush()

    # Save final model
    torch.save({
        "epoch": global_epoch,
        "model_state_dict": model.state_dict(),
        "val_loss": best_val_loss,
        "config": asdict(cfg),
    }, out_dir / "final_model.pt")

    logger.close()
    print(f"\nTraining complete. Best val loss: {best_val_loss:.6f}")
    print(f"Outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
