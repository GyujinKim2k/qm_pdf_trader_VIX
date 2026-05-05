"""Wavefunction combination strategies for multi-lag superposition.

Combiners take a stack of independently-evolved wavefunctions and produce
a single combined wavefunction via superposition with learned weights.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class WavefunctionCombiner(nn.Module, ABC):
    """Abstract base for wavefunction combination."""

    @abstractmethod
    def forward(
        self,
        psi_evolved: torch.Tensor,
        context_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            psi_evolved: (batch, n_lags, nx) complex evolved wavefunctions
            context_features: (batch, hidden_dim) temporal features from H-encoder
        Returns:
            psi_combined: (batch, nx) complex
        """
        ...


class MLPCombiner(WavefunctionCombiner):
    """Context-dependent complex combination weights via MLP.

    Outputs unnormalized complex weights to preserve quantum interference.
    Initialized to equal-weight real averaging (α_k = 1/n_lags + 0j).
    """

    def __init__(self, n_lags: int, hidden_dim: int) -> None:
        super().__init__()
        self.n_lags = n_lags
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * n_lags),
        )
        # Init: real parts ≈ 1/n_lags, imag ≈ 0 → starts as equal average
        nn.init.zeros_(self.mlp[-1].weight)
        with torch.no_grad():
            self.mlp[-1].bias[:n_lags] = 1.0 / n_lags
            self.mlp[-1].bias[n_lags:] = 0.0

    def forward(
        self,
        psi_evolved: torch.Tensor,
        context_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.mlp(context_features)  # (batch, 2*n_lags)
        alpha = torch.complex(
            out[:, :self.n_lags], out[:, self.n_lags:],
        )  # (batch, n_lags)
        # Weighted superposition: (batch, n_lags, 1) * (batch, n_lags, nx) → sum
        return (alpha.unsqueeze(-1) * psi_evolved).sum(dim=1)


class FixedCombiner(WavefunctionCombiner):
    """Learnable but context-independent complex weights (baseline)."""

    def __init__(self, n_lags: int) -> None:
        super().__init__()
        self.alpha_real = nn.Parameter(torch.full((n_lags,), 1.0 / n_lags))
        self.alpha_imag = nn.Parameter(torch.zeros(n_lags))

    def forward(
        self,
        psi_evolved: torch.Tensor,
        context_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        alpha = torch.complex(self.alpha_real, self.alpha_imag)  # (n_lags,)
        return (alpha.unsqueeze(0).unsqueeze(-1) * psi_evolved).sum(dim=1)


def build_combiner(config: dict) -> WavefunctionCombiner:
    """Factory: build combiner from config dict."""
    ctype = config.get("combiner_type", "mlp")
    n_lags = config["n_lags"]

    if ctype == "mlp":
        return MLPCombiner(n_lags=n_lags, hidden_dim=config["h_encoder_hidden"])
    elif ctype == "fixed":
        return FixedCombiner(n_lags=n_lags)
    else:
        raise ValueError(f"Unknown combiner_type: {ctype}")
