"""Autoregressive multi-lag wavefunction rollout.

Each prediction step superposes wavefunctions from multiple past PDFs,
each evolved through its own lag-specific unitary operator.
"""

from __future__ import annotations

import torch

from .lift import PhaseEncoder, pdf_to_amplitude, amplitude_phase_to_psi
from .combination import WavefunctionCombiner


def multi_lag_rollout(
    context_tail: torch.Tensor,
    U_all: torch.Tensor,
    phase_encoder: PhaseEncoder,
    combiner: WavefunctionCombiner,
    combiner_features: torch.Tensor,
    horizon: int,
    dx: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Autoregressive multi-lag rollout.

    At each step, the n_lags most recent PDFs are lifted to wavefunctions,
    evolved through lag-specific unitaries, and superposed.  The resulting
    PDF is appended to the lag buffer for subsequent steps.

    Args:
        context_tail: (batch, n_lags, nx) last n_lags context PDFs
                      ordered oldest-first: [..., t-2, t-1, t]
        U_all: (batch, n_lags, nx, nx) per-lag unitary operators
               U_all[:, 0] = U for oldest lag, U_all[:, n_lags-1] = U for newest
        phase_encoder: shared PhaseEncoder
        combiner: WavefunctionCombiner instance
        combiner_features: (batch, hidden_dim) temporal features for combiner
        horizon: number of future steps to predict
        dx: grid spacing for PDF normalization
    Returns:
        pred_pdfs: (batch, horizon, nx)
        psi_combined_all: (batch, horizon, nx) complex — combined wavefunctions
    """
    batch, n_lags, nx = context_tail.shape

    # Initialize lag buffer: list of (batch, nx) tensors, oldest first
    lag_buffer = list(context_tail.unbind(dim=1))

    pred_pdfs = []
    psi_combined_all = []
    for _ in range(horizon):
        # Stack lag buffer → (batch, n_lags, nx)
        lag_stack = torch.stack(lag_buffer, dim=1)

        # Vectorized lift: all lags at once
        amplitudes = pdf_to_amplitude(lag_stack)  # (batch, n_lags, nx)
        amp_flat = amplitudes.reshape(batch * n_lags, nx).float()
        phase_flat = phase_encoder(amp_flat)  # (batch*n_lags, nx)
        phases = phase_flat.reshape(batch, n_lags, nx)
        psi_all = amplitude_phase_to_psi(amplitudes, phases)  # (batch, n_lags, nx) complex

        # Vectorized evolution: U_all (batch, n_lags, nx, nx) @ psi (batch, n_lags, nx)
        psi_evolved = torch.einsum("blij,blj->bli", U_all, psi_all)

        # Combine via superposition
        psi_combined = combiner(psi_evolved, combiner_features)  # (batch, nx)
        psi_combined_all.append(psi_combined)

        # Born rule + normalization
        pred_pdf = (psi_combined * psi_combined.conj()).real
        pred_pdf = pred_pdf / (pred_pdf.sum(dim=-1, keepdim=True) * dx + 1e-12)

        pred_pdfs.append(pred_pdf)

        # Shift lag buffer: drop oldest, append prediction (detached)
        lag_buffer = lag_buffer[1:] + [pred_pdf.detach()]

    return (
        torch.stack(pred_pdfs, dim=1),          # (batch, horizon, nx)
        torch.stack(psi_combined_all, dim=1),   # (batch, horizon, nx) complex
    )
