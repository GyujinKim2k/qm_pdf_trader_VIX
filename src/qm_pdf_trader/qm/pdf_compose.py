"""PDF reconstruction: compose centered shape PDFs with predicted medians.

The two-head model predicts (shape_centered, median). To get the full PDF on
the absolute log-return axis, shift the centered shape rightward by the
median: p_full(x) = shape(x − median).

On a uniform grid, the shift is implemented as differentiable linear
interpolation. Mass that falls outside the grid is dropped (left=right=0)
and the result is renormalized to unit mass.

This mirrors the offline rebuild in scripts/02_build_pdf_120m_median_anchor.py
but lives in torch so gradients can flow back to pred_median during training.
"""

from __future__ import annotations

import torch


def reconstruct_full_pdf(
    centered_pdf: torch.Tensor,
    median: torch.Tensor,
    x_grid: torch.Tensor,
    dx: float,
    eps: float = 1e-9,
) -> torch.Tensor:
    """Differentiable shift of a centered PDF by a per-sample median.

    Args:
        centered_pdf: (..., nx) — PDFs whose median is at x=0.
        median: (...,)  — per-sample shift to apply (broadcastable to leading
            dims of ``centered_pdf``).
        x_grid: (nx,) — *uniform* grid (linspace).
        dx: scalar grid spacing.
        eps: floor on the post-shift integral to guard renormalization.

    Returns:
        full_pdf: (..., nx) — centered_pdf evaluated at x_grid − median,
        renormalized to integrate to 1 on the original grid.
    """
    nx = centered_pdf.shape[-1]
    x0 = x_grid[0]
    # Continuous bin position of (x − median) in the centered grid:
    # i = (x − median − x0) / dx, where x = x_grid.
    shifted = (x_grid.unsqueeze(0) - median.unsqueeze(-1) - x0) / dx  # (..., nx)
    shifted = shifted.expand(*centered_pdf.shape[:-1], nx).contiguous()

    idx_lo = shifted.floor().clamp(0, nx - 1).long()
    idx_hi = (idx_lo + 1).clamp(0, nx - 1)
    w = (shifted - idx_lo.float()).clamp(0.0, 1.0)

    # Out-of-grid positions get mass 0.
    in_bounds = (shifted >= 0) & (shifted <= nx - 1)
    in_bounds = in_bounds.to(centered_pdf.dtype)

    pdf_lo = torch.gather(centered_pdf, -1, idx_lo)
    pdf_hi = torch.gather(centered_pdf, -1, idx_hi)
    full = (pdf_lo + w * (pdf_hi - pdf_lo)) * in_bounds  # (..., nx)

    # Renormalize defensively (interp + edge truncation can change total mass).
    mass = (full.sum(dim=-1, keepdim=True) * dx).clamp(min=eps)
    return full / mass
