"""Differentiable PnL loss for the limit-order trading head (v2 round-trip).

Trade semantics:
  - At end of context window `t`, the model outputs (direction, entry_x,
    exit_x). entry_x is a log-return vs O_{t+1}; exit_x is a log-return vs
    O_{t+2}.
  - An entry limit order is placed at O_{t+1} * exp(entry_x) during window t+1.
  - An exit limit order is placed at O_{t+2} * exp(exit_x) during window t+2.
  - Fill probabilities use the physical CDF of the actual (target) PDFs:
        long entry:  entry_fill = cdf_{t+1}(entry_x)
        long exit:   exit_fill  = 1 - cdf_{t+2}(exit_x)   (sells into rally)
        short entry: entry_fill = 1 - cdf_{t+1}(entry_x)
        short exit:  exit_fill  = cdf_{t+2}(exit_x)        (covers into dip)
    Joint round-trip fill = entry_fill * exit_fill (independent windows).
  - Round-trip log return:
        r_rt = log((O_{t+2} * exp(exit_x)) / (O_{t+1} * exp(entry_x)))
             = log(O_{t+2}/O_{t+1}) + exit_x - entry_x
             = r_open + exit_x - entry_x
  - Signed PnL per sample:
        pnl = direction * total_fill * r_rt - 2 * cost * total_fill * |dir|
    (two crossings, so twice the transaction cost).

Fallback: when exit_x is None (e.g. curriculum Phase 1 with horizon=1), the
loss degrades gracefully to the v1 single-leg formula with one cost crossing.

Aux loss (C):
  When both direction_raw and direction_override are provided, an auxiliary
  MSE(direction_raw, direction_override) loss is added with weight
  lambda_direction_aux. This is needed because overriding `direction` cuts the
  PnL gradient path through the tanh neuron; without the aux term, the neuron
  never learns anything before the warmstart ends.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..backtest.signals import cdf_at_x


class PnLLoss(nn.Module):
    """Negative-PnL loss (round-trip) for the trading head.

    Args:
        cost_bps: per-fill transaction cost in basis points (1 bps = 1e-4).
        fill_sharpness: kept for API compat; unused (physical CDF fill model).
        lambda_direction_aux: weight of the MSE aux loss on direction_raw
            against direction_override (used during warm-start).
    """

    def __init__(
        self,
        cost_bps: float = 5.0,
        fill_sharpness: float = 100.0,  # unused; kept for API compat
        lambda_direction_aux: float = 0.0,
    ) -> None:
        super().__init__()
        self.cost = cost_bps * 1e-4
        self.fill_sharpness = fill_sharpness
        self.lambda_direction_aux = lambda_direction_aux

    def forward(
        self,
        direction: torch.Tensor,
        entry_x: torch.Tensor,
        target_pdfs: torch.Tensor,
        anchors: torch.Tensor,
        context_len: int,
        x_grid: torch.Tensor,
        dx: float,
        exit_x: torch.Tensor | None = None,
        direction_raw: torch.Tensor | None = None,
        direction_override: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            direction: (batch,) — effective direction (may be the override)
            entry_x: (batch,) — log-return vs O_{t+1}
            target_pdfs: (batch, horizon, nx) — actual future PDFs
            anchors: (batch, context_len + horizon + 1)
            context_len: number of context windows
            x_grid: (nx,)
            dx: grid spacing
            exit_x: (batch,) or None — log-return vs O_{t+2}. If None, loss
                falls back to the single-leg v1 formula.
            direction_raw: (batch,) or None — pre-override tanh output.
            direction_override: (batch,) or None — label target for aux loss.
        """
        pdf_next = target_pdfs[:, 0]  # (B, nx) — fills the entry window
        o_next = anchors[:, context_len]             # O_{t+1}
        o_after = anchors[:, context_len + 1]        # O_{t+2}
        r_open = (o_after / o_next).log()            # (B,)

        # Entry-side physical fill probability
        cdf_entry = cdf_at_x(pdf_next, x_grid, dx, entry_x)  # (B,)
        long_entry_fill = cdf_entry
        short_entry_fill = 1.0 - cdf_entry
        w_long = 0.5 * (direction + 1.0)  # [0,1], smooth in direction
        entry_fill = w_long * long_entry_fill + (1.0 - w_long) * short_entry_fill

        if exit_x is not None and target_pdfs.shape[1] >= 2:
            # Round-trip formula
            pdf_exit_win = target_pdfs[:, 1]  # (B, nx)
            cdf_exit = cdf_at_x(pdf_exit_win, x_grid, dx, exit_x)  # (B,)
            long_exit_fill = 1.0 - cdf_exit   # long sells into rally (above)
            short_exit_fill = cdf_exit        # short covers into dip (below)
            exit_fill = w_long * long_exit_fill + (1.0 - w_long) * short_exit_fill

            total_fill = entry_fill * exit_fill
            raw_pnl = direction * (r_open + exit_x - entry_x)
            # Two crossings => 2 * cost
            pnl = total_fill * raw_pnl - 2.0 * self.cost * total_fill * direction.abs()
            fill_for_metric = total_fill
        else:
            # v1 single-leg fallback
            raw_pnl = direction * (r_open - entry_x)
            pnl = entry_fill * raw_pnl - self.cost * entry_fill * direction.abs()
            fill_for_metric = entry_fill

        loss = -pnl.mean()

        # Direction warm-start aux loss
        aux_loss_val = torch.zeros((), device=pnl.device, dtype=pnl.dtype)
        if (
            self.lambda_direction_aux > 0
            and direction_raw is not None
            and direction_override is not None
        ):
            aux_loss_val = (
                direction_raw - direction_override.to(direction_raw.dtype)
            ).pow(2).mean()
            loss = loss + self.lambda_direction_aux * aux_loss_val

        return {
            "pnl_loss": loss,
            "mean_pnl": pnl.mean().detach(),
            "fill_rate": fill_for_metric.mean().detach(),
            "mean_abs_direction": direction.abs().mean().detach(),
            "direction_aux_loss": aux_loss_val.detach(),
        }
