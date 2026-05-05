"""PDF <-> wavefunction conversions and phase encoder."""

from __future__ import annotations

import torch
import torch.nn as nn


def pdf_to_amplitude(pdf: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Convert PDF to wavefunction amplitude: sqrt(pdf).

    Args:
        pdf: shape (..., N), non-negative
        eps: floor to avoid sqrt(0) gradient issues
    Returns:
        amplitude: shape (..., N), real, non-negative
    """
    return torch.sqrt(pdf.clamp(min=eps))


def amplitude_phase_to_psi(
    amplitude: torch.Tensor, phase: torch.Tensor
) -> torch.Tensor:
    """Combine real amplitude and phase into complex wavefunction.

    psi = amplitude * exp(i * phase)

    Args:
        amplitude: shape (..., N), real
        phase: shape (..., N), real (radians)
    Returns:
        psi: shape (..., N), complex
    """
    cdtype = torch.complex128 if amplitude.dtype == torch.float64 else torch.complex64
    return amplitude.to(cdtype) * torch.exp(
        1j * phase.to(cdtype)
    )


def psi_to_pdf(psi: torch.Tensor) -> torch.Tensor:
    """Extract PDF from wavefunction: |psi|^2.

    Args:
        psi: shape (..., N), complex
    Returns:
        pdf: shape (..., N), real, non-negative
    """
    return (psi * psi.conj()).real


class PhaseEncoder(nn.Module):
    """Learns phase phi(x) from the amplitude via a 1D-CNN.

    Uses a narrow bottleneck (hidden_dim << nx) to regularize the
    underconstrained phase. Convolutions maintain spatial locality.

    Args:
        nx: grid size (128)
        hidden_dim: bottleneck channel width (default 32)
        n_layers: number of conv layers (default 3)
    """

    def __init__(self, nx: int = 128, hidden_dim: int = 32, n_layers: int = 3) -> None:
        super().__init__()
        layers: list[nn.Module] = []

        # Input: (batch, 1, nx) -> (batch, hidden_dim, nx)
        layers.append(nn.Conv1d(1, hidden_dim, kernel_size=5, padding=2))
        layers.append(nn.GELU())

        for _ in range(n_layers - 2):
            layers.append(nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2))
            layers.append(nn.GELU())

        # Output: (batch, hidden_dim, nx) -> (batch, 1, nx)
        layers.append(nn.Conv1d(hidden_dim, 1, kernel_size=5, padding=2))

        self.net = nn.Sequential(*layers)

    def forward(self, amplitude: torch.Tensor) -> torch.Tensor:
        """
        Args:
            amplitude: shape (batch, nx)
        Returns:
            phase: shape (batch, nx), values in [-pi, pi]
        """
        # (batch, nx) -> (batch, 1, nx)
        x = amplitude.unsqueeze(1)
        x = self.net(x)
        # (batch, 1, nx) -> (batch, nx)
        x = x.squeeze(1)
        # Bound to [-pi, pi]
        return torch.pi * torch.tanh(x)
