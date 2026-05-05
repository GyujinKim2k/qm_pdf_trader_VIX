"""Trading head: maps model internals to a limit-order trading decision.

v2 outputs three values:
    - direction in [-1, +1] (tanh)         — long/short/flat
    - entry_q_raw in [0, 1] (sigmoid)      — tightness of entry limit
    - exit_q_raw  in [0, 1] (sigmoid)      — tightness of exit limit

Effective quantiles are mapped asymmetrically by direction. For entry, a long
dip-buys (q < 0.5) and a short rip-sells (q > 0.5):

    entry_quantile = 0.5 - 0.5 * direction * (1 - entry_q_raw)

For exit the mapping is mirrored, so a long sells into a rally (q > 0.5) and a
short covers into a dip (q < 0.5):

    exit_quantile  = 0.5 + 0.5 * direction * (1 - exit_q_raw)

Inputs:
    - temporal_feat (batch, temporal_dim) — from H-encoder.
    - pred_pdf      (batch, nx)            — first-horizon predicted PDF.
    - exit_pdf      (batch, nx) or None    — second-horizon predicted PDF, used
                                             only when horizon >= 2. If None the
                                             head returns exit_x=None so the
                                             PnL loss can fall back to the
                                             single-leg formula.
    - drift_feats   (batch, drift_dim) or None — exogenous log-return lags; the
                                                 direction neuron's primary
                                                 source of inter-window signal.
    - direction_override (batch,) or None  — if present, replaces the tanh
                                             output for downstream quantile
                                             mapping during training warm-up.

Output dict keys:
    direction        (batch,)  — effective direction (override if provided)
    direction_raw    (batch,)  — the model's actual tanh output (needed for
                                 aux MSE warmstart loss)
    entry_q_raw      (batch,)
    entry_quantile   (batch,)
    entry_x          (batch,)  — log-return vs O_{t+1}
    exit_q_raw       (batch,)  — always present
    exit_quantile    (batch,) or None
    exit_x           (batch,) or None — log-return vs O_{t+2}
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..backtest.signals import (
    expected_return,
    pdf_variance,
    pdf_skewness,
    tail_probability_ratio,
    pdf_quantile,
)


def _compute_pdf_features(pdf: torch.Tensor, x_grid: torch.Tensor, dx: float) -> torch.Tensor:
    """Return a (batch, 4) tensor of [mean, std, skew, log_tail_ratio]."""
    mean = expected_return(pdf, x_grid, dx)
    var = pdf_variance(pdf, x_grid, dx)
    std = var.clamp(min=1e-12).sqrt()
    skew = pdf_skewness(pdf, x_grid, dx)
    tail = tail_probability_ratio(pdf, x_grid, dx, threshold=0.02)
    log_tail = tail.clamp(min=1e-6).log()
    return torch.stack([mean, std, skew, log_tail], dim=-1)


class TradingHead(nn.Module):
    """MLP trading head on top of MultiLagQMPDFModel.

    Args:
        temporal_dim: width of the H-encoder temporal feature.
        hidden_dim: MLP hidden width.
        n_pdf_features: number of PDF moment features (default 4 per PDF; when
            `use_exit_pdf=True` the head consumes 4+4=8 features).
        drift_dim: number of exogenous scalar features (e.g. log-return lags)
            appended to the input. Must match the model's drift_feature_dim.
        use_exit_pdf: if True, the head always expects exit_pdf to be provided
            during training/inference with horizon>=2. If False, the exit_x
            output is still produced when exit_pdf is available but the head
            will not feature-engineer the exit PDF moments.
    """

    def __init__(
        self,
        temporal_dim: int,
        hidden_dim: int = 32,
        n_pdf_features: int = 4,
        drift_dim: int = 0,
        use_exit_pdf: bool = True,
    ) -> None:
        super().__init__()
        self.drift_dim = drift_dim
        self.use_exit_pdf = use_exit_pdf
        # Entry PDF moments + (optional) exit PDF moments + drift
        pdf_feat_dim = n_pdf_features * (2 if use_exit_pdf else 1)
        in_dim = temporal_dim + pdf_feat_dim + drift_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )
        # Zero-init final layer biases so direction starts at 0 (flat) and
        # entry/exit q_raw start at 0.5 (neutral tightness).
        with torch.no_grad():
            nn.init.xavier_uniform_(self.net[-1].weight, gain=0.1)
            self.net[-1].bias.zero_()

    def forward(
        self,
        temporal_feat: torch.Tensor,
        pred_pdf: torch.Tensor,
        x_grid: torch.Tensor,
        dx: float,
        exit_pdf: torch.Tensor | None = None,
        drift_feats: torch.Tensor | None = None,
        direction_override: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            temporal_feat: (batch, temporal_dim)
            pred_pdf: (batch, nx) — first-horizon predicted PDF
            x_grid: (nx,)
            dx: grid spacing
            exit_pdf: (batch, nx) or None — second-horizon predicted PDF
            drift_feats: (batch, drift_dim) or None
            direction_override: (batch,) or None — replaces tanh output
                for downstream quantile mapping during training warm-up.
        """
        entry_feats = _compute_pdf_features(pred_pdf, x_grid, dx)  # (B, 4)

        feat_parts: list[torch.Tensor] = [temporal_feat, entry_feats]

        if self.use_exit_pdf:
            if exit_pdf is not None:
                exit_feats = _compute_pdf_features(exit_pdf, x_grid, dx)
            else:
                # horizon=1 fallback: repeat entry moments as a neutral prior.
                exit_feats = entry_feats
            feat_parts.append(exit_feats)

        if self.drift_dim > 0:
            assert drift_feats is not None, (
                "drift_feats required when TradingHead was built with drift_dim>0"
            )
            feat_parts.append(drift_feats)

        h = torch.cat(feat_parts, dim=-1)
        out = self.net(h)  # (batch, 3)

        direction_raw = torch.tanh(out[:, 0])
        entry_q_raw = torch.sigmoid(out[:, 1])
        exit_q_raw = torch.sigmoid(out[:, 2])

        if direction_override is not None:
            direction = direction_override.to(out.dtype)
        else:
            direction = direction_raw

        # Entry: longs want a dip (low q), shorts want a rip (high q).
        entry_quantile = 0.5 - 0.5 * direction * (1.0 - entry_q_raw)
        entry_quantile = entry_quantile.clamp(1e-4, 1.0 - 1e-4)
        entry_x = pdf_quantile(pred_pdf, x_grid, dx, entry_quantile)

        result: dict[str, torch.Tensor | None] = {
            "direction": direction,
            "direction_raw": direction_raw,
            "entry_q_raw": entry_q_raw,
            "entry_quantile": entry_quantile,
            "entry_x": entry_x,
            "exit_q_raw": exit_q_raw,
        }

        if exit_pdf is not None:
            # Exit: longs sell into a rally (high q), shorts cover into a dip.
            exit_quantile = 0.5 + 0.5 * direction * (1.0 - exit_q_raw)
            exit_quantile = exit_quantile.clamp(1e-4, 1.0 - 1e-4)
            exit_x = pdf_quantile(exit_pdf, x_grid, dx, exit_quantile)
            result["exit_quantile"] = exit_quantile
            result["exit_x"] = exit_x
        else:
            result["exit_quantile"] = None
            result["exit_x"] = None

        return result
