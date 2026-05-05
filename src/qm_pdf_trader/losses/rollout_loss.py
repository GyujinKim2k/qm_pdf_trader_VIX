"""Rollout loss: aggregates per-step losses with temporal discount + spectral penalty.

Optionally includes signal alignment loss to supervise trading-relevant PDF statistics.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .wasserstein import wasserstein1_1d, cramer_distance_1d
from .signal_loss import SignalAlignmentLoss
from .pnl_loss import PnLLoss
from .direction_loss import MedianRegressionLoss


_LOSS_FNS = {
    "wasserstein1": wasserstein1_1d,
    "cramer": cramer_distance_1d,
}


class RolloutLoss(nn.Module):
    """Aggregate loss over a multi-step rollout.

    L = sum_{k=0}^{horizon-1} gamma^k * loss_fn(pred_k, target_k)
      + lambda_spectral * spectral_penalty(H)
      + lambda_signal * signal_alignment_loss(pred, target)

    Supports both single H (N, N) and batched H (batch, N, N).
    """

    def __init__(
        self,
        base_loss: str = "cramer",
        gamma: float = 0.95,
        lambda_spectral: float = 0.01,
        lambda_signal: float = 0.0,
        signal_weights: dict[str, float] | None = None,
        lambda_pnl: float = 0.0,
        pnl_cost_bps: float = 5.0,
        pnl_fill_sharpness: float = 100.0,
        lambda_direction: float = 0.0,
    ) -> None:
        super().__init__()
        if base_loss not in _LOSS_FNS:
            raise ValueError(f"Unknown loss: {base_loss}. Choose from {list(_LOSS_FNS)}")
        self.loss_fn = _LOSS_FNS[base_loss]
        self.gamma = gamma
        self.lambda_spectral = lambda_spectral
        self.lambda_signal = lambda_signal
        self.lambda_pnl = lambda_pnl
        self.lambda_direction = lambda_direction

        if lambda_signal > 0:
            self.signal_loss = SignalAlignmentLoss(
                signal_weights=signal_weights, gamma=gamma,
            )
        else:
            self.signal_loss = None

        if lambda_pnl > 0:
            self.pnl_loss = PnLLoss(
                cost_bps=pnl_cost_bps,
                fill_sharpness=pnl_fill_sharpness,
            )
        else:
            self.pnl_loss = None

        if lambda_direction > 0:
            self.direction_loss = MedianRegressionLoss(gamma=gamma)
        else:
            self.direction_loss = None

    def forward(
        self,
        model_output: dict,
        target_pdfs: torch.Tensor,
        dx: float,
        x_grid: torch.Tensor | None = None,
        current_pdf: torch.Tensor | None = None,
        anchors: torch.Tensor | None = None,
        context_len: int | None = None,
        direction_override: torch.Tensor | None = None,
        target_medians: torch.Tensor | None = None,
    ) -> dict:
        pred_pdfs = model_output["pred_pdfs"]  # (batch, horizon, nx)
        H = model_output["H"]
        U = model_output["U"]

        horizon = pred_pdfs.shape[1]
        per_step = []

        for k in range(horizon):
            step_loss = self.loss_fn(pred_pdfs[:, k], target_pdfs[:, k], dx)
            per_step.append(step_loss.mean())

        # Discounted sum
        total = torch.zeros(1, device=pred_pdfs.device, dtype=pred_pdfs.dtype)
        for k, sl in enumerate(per_step):
            total = total + (self.gamma ** k) * sl

        # Spectral penalty — supports (N,N), (batch,N,N), (batch,n_lags,N,N)
        if H.dim() == 2:
            eigvals = torch.linalg.eigvalsh(H)
            probs = torch.softmax(eigvals.real ** 2, dim=-1)
            sp = -(probs * torch.log(probs + 1e-12)).sum(dim=-1)
            sp_penalty = -sp
        elif H.dim() == 4:
            # Multi-lag: (batch, n_lags, N, N) → flatten to (B*L, N, N)
            BL = H.shape[0] * H.shape[1]
            H_flat = H.reshape(BL, H.shape[-2], H.shape[-1])
            eigvals = torch.linalg.eigvalsh(H_flat)  # (B*L, N)
            probs = torch.softmax(eigvals.real ** 2, dim=-1)
            sp = -(probs * torch.log(probs + 1e-12)).sum(dim=-1)
            sp_penalty = -sp.mean()
        else:
            eigvals = torch.linalg.eigvalsh(H)  # (batch, N)
            probs = torch.softmax(eigvals.real ** 2, dim=-1)  # (batch, N)
            sp = -(probs * torch.log(probs + 1e-12)).sum(dim=-1)  # (batch,)
            sp_penalty = -sp.mean()

        total = total + self.lambda_spectral * sp_penalty

        # Unitarity check (monitoring, not in loss)
        if U.dim() == 2:
            N = U.shape[0]
            I = torch.eye(N, dtype=U.dtype, device=U.device)
            unitarity_frob = torch.norm(U.conj().T @ U - I, p="fro").item()
        elif U.dim() == 4:
            # Multi-lag: (batch, n_lags, N, N)
            N = U.shape[-1]
            I = torch.eye(N, dtype=U.dtype, device=U.device)
            BL = U.shape[0] * U.shape[1]
            U_flat = U.reshape(BL, N, N)
            UdU = U_flat.conj().transpose(-2, -1) @ U_flat
            unitarity_frob = torch.norm(
                UdU - I.unsqueeze(0), p="fro", dim=(-2, -1)
            ).mean().item()
        else:
            N = U.shape[-1]
            I = torch.eye(N, dtype=U.dtype, device=U.device).unsqueeze(0)
            UdU = U.conj().transpose(-2, -1) @ U
            unitarity_frob = torch.norm(
                UdU - I, p="fro", dim=(-2, -1)
            ).mean().item()

        result = {
            "total_loss": total,
            "per_step_losses": [s.item() for s in per_step],
            "spectral_penalty": sp_penalty.item(),
            "unitarity_frob": unitarity_frob,
        }

        # Signal alignment loss
        if self.signal_loss is not None and self.lambda_signal > 0:
            sig_out = self.signal_loss(
                pred_pdfs, target_pdfs, current_pdf, x_grid, dx,
            )
            result["total_loss"] = result["total_loss"] + self.lambda_signal * sig_out["signal_loss"]
            result["signal_loss"] = sig_out["signal_loss"].item()
            result["per_signal"] = sig_out["per_signal"]

        # PnL loss (limit-order trading head)
        if self.pnl_loss is not None and self.lambda_pnl > 0:
            direction = model_output.get("direction")
            entry_x = model_output.get("entry_x")
            exit_x = model_output.get("exit_x")  # may be None in Phase 1
            direction_raw = model_output.get("direction_raw")
            if (
                direction is not None
                and entry_x is not None
                and anchors is not None
                and x_grid is not None
                and context_len is not None
            ):
                pnl_out = self.pnl_loss(
                    direction,
                    entry_x,
                    target_pdfs,
                    anchors,
                    context_len,
                    x_grid,
                    dx,
                    exit_x=exit_x,
                    direction_raw=direction_raw,
                    direction_override=direction_override,
                )
                result["total_loss"] = result["total_loss"] + self.lambda_pnl * pnl_out["pnl_loss"]
                result["pnl_loss"] = pnl_out["pnl_loss"].item()
                result["mean_pnl"] = pnl_out["mean_pnl"].item()
                result["fill_rate"] = pnl_out["fill_rate"].item()
                result["mean_abs_direction"] = pnl_out["mean_abs_direction"].item()
                result["direction_aux_loss"] = pnl_out["direction_aux_loss"].item()

        # Direction (median) regression loss — independent of trading head.
        if self.direction_loss is not None and self.lambda_direction > 0:
            pred_medians = model_output.get("pred_medians")
            if pred_medians is not None and target_medians is not None:
                dir_out = self.direction_loss(pred_medians, target_medians)
                result["total_loss"] = (
                    result["total_loss"]
                    + self.lambda_direction * dir_out["direction_loss"]
                )
                result["direction_loss"] = dir_out["direction_loss"].item()
                result["per_step_direction"] = dir_out["per_step_direction"]

        return result
