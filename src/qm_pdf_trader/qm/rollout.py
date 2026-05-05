"""Multi-step wavefunction evolution."""

from __future__ import annotations

import torch

from .lift import psi_to_pdf


def rollout(psi_0: torch.Tensor, U: torch.Tensor, n_steps: int) -> torch.Tensor:
    """Evolve wavefunction psi_0 for n_steps using unitary U.

    psi_{t+1} = U @ psi_t

    Supports both shared U (N, N) and per-sample batched U (batch, N, N).

    Args:
        psi_0: shape (batch, N), complex initial wavefunction
        U: shape (N, N) or (batch, N, N), complex unitary matrix
        n_steps: number of evolution steps
    Returns:
        psi_trajectory: shape (batch, n_steps, N), complex
    """
    batched_U = U.dim() == 3
    trajectory = []
    psi = psi_0
    for _ in range(n_steps):
        if batched_U:
            psi = torch.einsum("bij,bj->bi", U, psi)
        else:
            psi = torch.einsum("ij,bj->bi", U, psi)
        trajectory.append(psi)
    return torch.stack(trajectory, dim=1)


def rollout_to_pdfs(
    psi_0: torch.Tensor, U: torch.Tensor, n_steps: int
) -> torch.Tensor:
    """Evolve and extract PDFs at each step.

    Returns:
        pdfs: shape (batch, n_steps, N), real non-negative
    """
    traj = rollout(psi_0, U, n_steps)
    return psi_to_pdf(traj)
