"""Full-PDF signal extraction for trading decisions."""

from __future__ import annotations

import torch


def expected_return(
    pred_pdfs: torch.Tensor, x_grid: torch.Tensor, dx: float
) -> torch.Tensor:
    """E[x] = integral x * pdf(x) dx.

    Args:
        pred_pdfs: shape (..., N)
        x_grid: shape (N,)
        dx: grid spacing
    Returns:
        shape (...)
    """
    return (pred_pdfs * x_grid).sum(dim=-1) * dx


def pdf_variance(
    pred_pdfs: torch.Tensor, x_grid: torch.Tensor, dx: float
) -> torch.Tensor:
    """Var[x] from the predicted PDF."""
    mean = expected_return(pred_pdfs, x_grid, dx)
    return ((x_grid - mean.unsqueeze(-1)) ** 2 * pred_pdfs).sum(dim=-1) * dx


def pdf_entropy(
    pred_pdfs: torch.Tensor, dx: float, eps: float = 1e-8
) -> torch.Tensor:
    """Shannon entropy of the PDF. Higher = more uncertain."""
    p = pred_pdfs * dx  # probability mass per bin
    p = p.clamp(min=eps)
    return -(p * torch.log(p)).sum(dim=-1)


def pdf_skewness(
    pred_pdfs: torch.Tensor, x_grid: torch.Tensor, dx: float, eps: float = 1e-12
) -> torch.Tensor:
    """Third standardized moment."""
    mean = expected_return(pred_pdfs, x_grid, dx)
    var = pdf_variance(pred_pdfs, x_grid, dx)
    std = torch.sqrt(var.clamp(min=eps))
    m3 = ((x_grid - mean.unsqueeze(-1)) ** 3 * pred_pdfs).sum(dim=-1) * dx
    return m3 / (std ** 3)


def pdf_kurtosis(
    pred_pdfs: torch.Tensor, x_grid: torch.Tensor, dx: float, eps: float = 1e-12
) -> torch.Tensor:
    """Fourth standardized moment (excess kurtosis)."""
    mean = expected_return(pred_pdfs, x_grid, dx)
    var = pdf_variance(pred_pdfs, x_grid, dx).clamp(min=eps)
    m4 = ((x_grid - mean.unsqueeze(-1)) ** 4 * pred_pdfs).sum(dim=-1) * dx
    return m4 / (var ** 2) - 3.0


def risk_reward_ratio(
    pred_pdfs: torch.Tensor, x_grid: torch.Tensor, dx: float, eps: float = 1e-12
) -> torch.Tensor:
    """Ratio of expected upside to expected downside from the full PDF.

    upside   = integral_{x>0} x * pdf(x) dx
    downside = integral_{x<0} |x| * pdf(x) dx
    ratio    = upside / (downside + eps)
    """
    positive_mask = (x_grid > 0).float()
    negative_mask = (x_grid < 0).float()

    upside = (pred_pdfs * x_grid * positive_mask).sum(dim=-1) * dx
    downside = (pred_pdfs * (-x_grid) * negative_mask).sum(dim=-1) * dx

    return upside / (downside + eps)


def tail_probability_ratio(
    pred_pdfs: torch.Tensor,
    x_grid: torch.Tensor,
    dx: float,
    threshold: float = 0.02,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Ratio of right tail to left tail probability mass.

    right_tail = P(x > +threshold)
    left_tail  = P(x < -threshold)
    """
    right_mask = (x_grid > threshold).float()
    left_mask = (x_grid < -threshold).float()

    right_tail = (pred_pdfs * right_mask).sum(dim=-1) * dx
    left_tail = (pred_pdfs * left_mask).sum(dim=-1) * dx

    return right_tail / (left_tail + eps)


def pdf_quantile(
    pdf: torch.Tensor,
    x_grid: torch.Tensor,
    dx: float,
    q: torch.Tensor | float,
) -> torch.Tensor:
    """x-value at the q-th quantile of ``pdf``.

    Differentiable w.r.t. ``pdf`` via linear interpolation on the cumulative
    mass. Bin index selection is non-differentiable but ``x_grid`` is a static
    buffer, so gradients still flow through the interpolation weights that
    depend on the local CDF values (which depend on ``pdf``).

    Args:
        pdf: shape (..., N).
        x_grid: shape (N,).
        dx: grid spacing.
        q: scalar or tensor broadcastable to ``pdf`` batch dims.
    Returns:
        x-values at quantile q, shape matching ``pdf`` batch dims.
    """
    mass = pdf * dx  # (..., N)
    cdf = torch.cumsum(mass, dim=-1)  # (..., N)

    if not torch.is_tensor(q):
        q = torch.as_tensor(q, dtype=cdf.dtype, device=cdf.device)
    # Broadcast q to cdf batch shape
    while q.dim() < cdf.dim() - 1:
        q = q.unsqueeze(-1) if q.dim() > 0 else q.unsqueeze(0)
    q_b = q.expand(cdf.shape[:-1]).unsqueeze(-1).contiguous()  # (..., 1)

    # First index where cdf >= q
    # searchsorted is non-differentiable but indices feed into interp weights
    # that ARE differentiable through cdf.
    idx_hi = torch.searchsorted(cdf, q_b).clamp(max=cdf.shape[-1] - 1)  # (..., 1)
    idx_lo = (idx_hi - 1).clamp(min=0)

    cdf_hi = torch.gather(cdf, -1, idx_hi)  # (..., 1)
    cdf_lo = torch.gather(cdf, -1, idx_lo)  # (..., 1)
    x_hi = x_grid[idx_hi.squeeze(-1)].unsqueeze(-1)  # (..., 1)
    x_lo = x_grid[idx_lo.squeeze(-1)].unsqueeze(-1)

    denom = (cdf_hi - cdf_lo).clamp(min=1e-12)
    w = ((q_b - cdf_lo) / denom).clamp(0.0, 1.0)
    x_q = x_lo + w * (x_hi - x_lo)
    return x_q.squeeze(-1)


def cdf_at_x(
    pdf: torch.Tensor,
    x_grid: torch.Tensor,
    dx: float,
    x_val: torch.Tensor,
) -> torch.Tensor:
    """CDF(x_val) of ``pdf``, differentiable via linear interpolation.

    Args:
        pdf: shape (..., N).
        x_grid: shape (N,). Must be uniformly spaced.
        dx: grid spacing.
        x_val: x-values at which to evaluate the CDF. Shape broadcastable to
            pdf batch dims.
    Returns:
        CDF values in [0, 1] with shape matching pdf batch dims.
    """
    mass = pdf * dx
    cdf = torch.cumsum(mass, dim=-1)  # (..., N)

    if not torch.is_tensor(x_val):
        x_val = torch.as_tensor(x_val, dtype=cdf.dtype, device=cdf.device)
    x_val_b = x_val.expand(cdf.shape[:-1]).unsqueeze(-1)  # (..., 1)

    x_min = x_grid[0]
    # Continuous bin index from x value (uniform grid)
    idx_f = ((x_val_b - x_min) / dx).clamp(0.0, cdf.shape[-1] - 1)
    idx_hi = idx_f.ceil().long().clamp(max=cdf.shape[-1] - 1)
    idx_lo = idx_f.floor().long().clamp(min=0)
    w = (idx_f - idx_lo.float()).clamp(0.0, 1.0)

    cdf_hi = torch.gather(cdf, -1, idx_hi)
    cdf_lo = torch.gather(cdf, -1, idx_lo)
    return (cdf_lo + w * (cdf_hi - cdf_lo)).squeeze(-1).clamp(0.0, 1.0)


def cvar(
    pred_pdfs: torch.Tensor,
    x_grid: torch.Tensor,
    dx: float,
    quantile: float = 0.05,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Conditional Value at Risk (CVaR) for lower and upper tails.

    Returns:
        cvar_down: E[x | x < VaR_q]   (expected loss in worst quantile)
        cvar_up:   E[x | x > VaR_{1-q}] (expected gain in best quantile)
    """
    # CDF
    mass = pred_pdfs * dx  # (batch, N)
    cdf = torch.cumsum(mass, dim=-1)

    # Lower CVaR: average x where CDF < quantile
    lower_mask = (cdf < quantile).float()
    lower_mass = (lower_mask * mass).sum(dim=-1).clamp(min=eps)
    cvar_down = (lower_mask * mass * x_grid).sum(dim=-1) / lower_mass

    # Upper CVaR: average x where CDF > 1 - quantile
    upper_mask = (cdf > 1.0 - quantile).float()
    upper_mass = (upper_mask * mass).sum(dim=-1).clamp(min=eps)
    cvar_up = (upper_mask * mass * x_grid).sum(dim=-1) / upper_mass

    return cvar_down, cvar_up


def multi_horizon_agreement(
    pred_pdfs: torch.Tensor, x_grid: torch.Tensor, dx: float
) -> torch.Tensor:
    """Fraction of horizons that agree on direction (positive vs negative E[x]).

    Args:
        pred_pdfs: shape (batch, horizon, N)
        x_grid: shape (N,)
        dx: grid spacing
    Returns:
        agreement: shape (batch,), in [0, 1]
    """
    # E[x] per step
    means = expected_return(pred_pdfs, x_grid, dx)  # (batch, horizon)
    signs = torch.sign(means)
    # Fraction that agree with the majority sign
    majority = torch.sign(signs.sum(dim=-1, keepdim=True))
    agree = (signs == majority).float().mean(dim=-1)
    return agree


def pdf_divergence_from_current(
    pred_pdfs: torch.Tensor, current_pdf: torch.Tensor, dx: float
) -> torch.Tensor:
    """Cramer distance between predicted PDFs and the current (input) PDF.

    Measures how much the predicted distribution has shifted.

    Args:
        pred_pdfs: shape (batch, horizon, N) or (batch, N)
        current_pdf: shape (batch, N)
        dx: grid spacing
    Returns:
        divergence: shape matching pred_pdfs batch dims
    """
    if pred_pdfs.dim() == 3:
        current = current_pdf.unsqueeze(1).expand_as(pred_pdfs)
    else:
        current = current_pdf

    cdf_pred = torch.cumsum(pred_pdfs * dx, dim=-1)
    cdf_curr = torch.cumsum(current * dx, dim=-1)
    return ((cdf_pred - cdf_curr) ** 2 * dx).sum(dim=-1)


def compute_all_signals(
    pred_pdfs: torch.Tensor,
    current_pdf: torch.Tensor,
    x_grid: torch.Tensor,
    dx: float,
    tail_threshold: float = 0.02,
) -> dict[str, torch.Tensor]:
    """Compute all full-PDF signals in one pass.

    Args:
        pred_pdfs: shape (batch, horizon, N)
        current_pdf: shape (batch, N) -- the input PDF
        x_grid: shape (N,)
        dx: grid spacing
        tail_threshold: threshold for tail probability calculation
    Returns:
        dict of signal tensors
    """
    # Per-step signals (computed on each horizon step)
    er = expected_return(pred_pdfs, x_grid, dx)  # (batch, horizon)
    rr = risk_reward_ratio(pred_pdfs, x_grid, dx)  # (batch, horizon)
    tr = tail_probability_ratio(pred_pdfs, x_grid, dx, tail_threshold)
    ent = pdf_entropy(pred_pdfs, dx)  # (batch, horizon)
    skew = pdf_skewness(pred_pdfs, x_grid, dx)
    div = pdf_divergence_from_current(pred_pdfs, current_pdf, dx)
    cvar_down, cvar_up = cvar(pred_pdfs, x_grid, dx)

    # Multi-horizon
    agreement = multi_horizon_agreement(pred_pdfs, x_grid, dx)

    return {
        "expected_return": er,         # (batch, horizon)
        "risk_reward": rr,             # (batch, horizon)
        "tail_ratio": tr,              # (batch, horizon)
        "entropy": ent,                # (batch, horizon)
        "skewness": skew,              # (batch, horizon)
        "divergence": div,             # (batch, horizon)
        "cvar_down": cvar_down,        # (batch, horizon)
        "cvar_up": cvar_up,            # (batch, horizon)
        "horizon_agreement": agreement, # (batch,)
    }
