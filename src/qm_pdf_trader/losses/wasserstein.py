"""Wasserstein and Cramer distance losses for 1D PDFs."""

from __future__ import annotations

import torch


def wasserstein1_1d(
    pred_pdf: torch.Tensor, target_pdf: torch.Tensor, dx: float
) -> torch.Tensor:
    """1D Wasserstein-1 distance via CDF difference.

    W1 = dx * sum_i |CDF_pred(x_i) - CDF_target(x_i)|

    Args:
        pred_pdf: shape (..., N)
        target_pdf: shape (..., N)
        dx: grid spacing
    Returns:
        distance: shape (...), scalar per batch element
    """
    cdf_pred = torch.cumsum(pred_pdf * dx, dim=-1)
    cdf_target = torch.cumsum(target_pdf * dx, dim=-1)
    return torch.sum(torch.abs(cdf_pred - cdf_target) * dx, dim=-1)


def cramer_distance_1d(
    pred_pdf: torch.Tensor, target_pdf: torch.Tensor, dx: float
) -> torch.Tensor:
    """Cramer distance: integral of (CDF_pred - CDF_target)^2.

    Smoother gradients than Wasserstein-1.

    Args:
        pred_pdf: shape (..., N)
        target_pdf: shape (..., N)
        dx: grid spacing
    Returns:
        distance: shape (...), scalar per batch element
    """
    cdf_pred = torch.cumsum(pred_pdf * dx, dim=-1)
    cdf_target = torch.cumsum(target_pdf * dx, dim=-1)
    return torch.sum((cdf_pred - cdf_target) ** 2 * dx, dim=-1)
