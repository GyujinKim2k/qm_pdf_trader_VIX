"""Banded Hermitian Hamiltonian assembly and Cayley unitary transform.

The assembly function takes raw parameter vectors and builds Hermitian matrices.
This is used by H-encoders that output raw params from neural networks.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def compute_n_h_params(n: int, bandwidth: int) -> int:
    """Number of raw floats needed to parameterize a banded Hermitian matrix.

    diag: n reals
    off-diag k=1..bandwidth: (n-k) reals + (n-k) imags each
    """
    n_diag = n
    n_offdiag = 2 * sum(n - k for k in range(1, bandwidth + 1))
    return n_diag + n_offdiag


def assemble_banded_hermitian(
    raw_params: torch.Tensor, n: int, bandwidth: int,
) -> torch.Tensor:
    """Assemble raw parameter vector(s) into banded Hermitian matrix/matrices.

    Vectorized — no Python loop over batch elements.

    Args:
        raw_params: shape (n_params,) or (batch, n_params)
        n: matrix dimension
        bandwidth: number of off-diagonal bands
    Returns:
        H: shape (n, n) or (batch, n, n), complex128, Hermitian
    """
    batched = raw_params.dim() == 2
    if not batched:
        raw_params = raw_params.unsqueeze(0)

    B = raw_params.shape[0]
    device = raw_params.device
    cdtype = torch.complex128 if raw_params.dtype == torch.float64 else torch.complex64
    fdtype = torch.float64 if raw_params.dtype == torch.float64 else torch.float32

    H = torch.zeros(B, n, n, dtype=cdtype, device=device)

    # Diagonal: use advanced indexing (vectorized across batch)
    idx = 0
    diag_vals = raw_params[:, idx:idx + n].to(cdtype)  # (B, n)
    idx += n
    diag_idx = torch.arange(n, device=device)
    H[:, diag_idx, diag_idx] = diag_vals

    # Off-diagonal bands
    for k in range(1, bandwidth + 1):
        size = n - k
        real = raw_params[:, idx:idx + size].to(fdtype)
        idx += size
        imag = raw_params[:, idx:idx + size].to(fdtype)
        idx += size
        upper = real + 1j * imag  # (B, size)

        band_idx = torch.arange(size, device=device)
        # Upper triangle
        H[:, band_idx, band_idx + k] = upper
        # Lower triangle (conjugate)
        H[:, band_idx + k, band_idx] = upper.conj()

    if not batched:
        return H.squeeze(0)
    return H


def cayley_unitary(H: torch.Tensor, dt: float = 1.0) -> torch.Tensor:
    """Compute Cayley unitary: U = (I - i*dt/2*H)^{-1} (I + i*dt/2*H).

    Exactly unitary for Hermitian H. Differentiable through torch.linalg.solve.
    Supports both single (N, N) and batched (batch, N, N) input.

    Args:
        H: shape (N, N) or (batch, N, N), complex Hermitian matrix
        dt: time step
    Returns:
        U: same shape as H, complex unitary matrix
    """
    if H.dim() == 2:
        N = H.shape[0]
        I = torch.eye(N, dtype=H.dtype, device=H.device)
    else:
        N = H.shape[-1]
        I = torch.eye(N, dtype=H.dtype, device=H.device).unsqueeze(0)

    A = I - 0.5j * dt * H
    B = I + 0.5j * dt * H
    U = torch.linalg.solve(A, B)
    return U


# ── Legacy class (for loading old checkpoints) ─────────────────────

class BandedHermitianH(nn.Module):
    """Static banded Hermitian H (legacy). Use H-encoders for new models."""

    def __init__(self, n: int = 128, bandwidth: int = 5) -> None:
        super().__init__()
        self.n = n
        self.bandwidth = bandwidth
        self.diag = nn.Parameter(torch.zeros(n))
        self.bands_real = nn.ParameterList()
        self.bands_imag = nn.ParameterList()
        for k in range(1, bandwidth + 1):
            self.bands_real.append(nn.Parameter(torch.zeros(n - k) * 0.01))
            self.bands_imag.append(nn.Parameter(torch.zeros(n - k) * 0.01))

    def forward(self) -> torch.Tensor:
        cdtype = torch.complex128 if self.diag.dtype == torch.float64 else torch.complex64
        fdtype = torch.float64 if self.diag.dtype == torch.float64 else torch.float32
        H = torch.zeros(self.n, self.n, dtype=cdtype,
                         device=self.diag.device)
        H.diagonal().copy_(self.diag.to(fdtype))
        for k_idx, k in enumerate(range(1, self.bandwidth + 1)):
            real = self.bands_real[k_idx].to(fdtype)
            imag = self.bands_imag[k_idx].to(fdtype)
            upper = real + 1j * imag
            H.diagonal(k).copy_(upper)
            H.diagonal(-k).copy_(upper.conj())
        return H
