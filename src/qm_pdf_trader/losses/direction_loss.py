"""Direction (median) regression loss for the two-head architecture.

Supervises the model's per-horizon-step median predictions against the
empirical median of each target window. Uses NMSE so the loss is auto-scaled
to target variance — the raw MSE would be ~10^-5 (vs Cramér ~10^-4) and get
drowned in the total.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MedianRegressionLoss(nn.Module):
    """Temporally-discounted normalized MSE on per-horizon median predictions.

    Args:
        gamma: temporal discount per horizon step (matches RolloutLoss.gamma).
        eps: floor on target variance to avoid division blow-up.
    """

    def __init__(self, gamma: float = 0.95, eps: float = 1e-8) -> None:
        super().__init__()
        self.gamma = gamma
        self.eps = eps

    def forward(
        self, pred_medians: torch.Tensor, target_medians: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            pred_medians: (batch, horizon)
            target_medians: (batch, horizon)
        Returns:
            dict with 'direction_loss' (scalar, ~O(1)) and 'per_step_direction'.
        """
        horizon = pred_medians.shape[1]
        loss = torch.zeros(1, device=pred_medians.device, dtype=pred_medians.dtype)
        per_step: list[torch.Tensor] = []
        for k in range(horizon):
            mse_k = (pred_medians[:, k] - target_medians[:, k]).pow(2).mean()
            scale_k = target_medians[:, k].var().clamp(min=self.eps)
            step = mse_k / scale_k
            per_step.append(step)
            loss = loss + (self.gamma ** k) * step
        return {
            "direction_loss": loss,
            "per_step_direction": [s.item() for s in per_step],
        }
