"""Hamiltonian encoders: map context PDFs → raw Hamiltonian parameters.

Base class defines the interface; subclasses implement specific architectures.
All encoders output a flat vector of raw params that is assembled into a
Hermitian matrix by assemble_banded_hermitian().

Designed for extensibility: swap CNN → Attention by subclassing.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from .hamiltonian import compute_n_h_params


class HamiltonianEncoder(nn.Module, ABC):
    """Abstract base for Hamiltonian parameter encoders.

    Subclasses take a context window of PDFs and produce raw
    Hamiltonian parameters.  When n_lags > 1, the encoder outputs
    concatenated params for each lag: (batch, n_lags * n_h_params).

    Args:
        nx: grid dimension (128)
        bandwidth: Hamiltonian bandwidth (5)
        n_lags: number of lag-specific Hamiltonians to produce (default 1)
    """

    def __init__(
        self, nx: int, bandwidth: int, n_lags: int = 1, drift_dim: int = 0,
        median_dim: int = 0,
    ) -> None:
        super().__init__()
        self.nx = nx
        self.bandwidth = bandwidth
        self.n_h_params = compute_n_h_params(nx, bandwidth)
        self.n_lags = n_lags
        self.drift_dim = drift_dim
        self.median_dim = median_dim

    @abstractmethod
    def forward(
        self,
        context_pdfs: torch.Tensor,
        drift_feats: torch.Tensor | None = None,
        context_medians: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            context_pdfs: shape (batch, context_len, nx)
            drift_feats: optional (batch, drift_dim) exogenous scalar features
            context_medians: optional (batch, context_len) per-window medians
        Returns:
            raw_params: shape (batch, n_lags * n_h_params)
        """
        ...

    def forward_with_features(
        self,
        context_pdfs: torch.Tensor,
        drift_feats: torch.Tensor | None = None,
        context_medians: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw params and temporal feature vector.

        Default implementation returns (forward(x), None).
        Subclasses should override to provide real features.
        """
        return (
            self.forward(
                context_pdfs,
                drift_feats=drift_feats,
                context_medians=context_medians,
            ),
            None,
        )


class CNNHamiltonianEncoder(HamiltonianEncoder):
    """1D-CNN encoder: spatial features per PDF → temporal aggregation → H params.

    Stage 1 (spatial): Shared Conv1d applied to each PDF independently.
                       Extracts per-PDF feature vector via adaptive pooling.
    Stage 2 (temporal): Causal Conv1d over the sequence of features.
                        Takes the last timestep output.
    Stage 3 (projection): Per-lag linear heads to raw Hamiltonian parameters.

    Args:
        nx: grid dimension (128)
        bandwidth: Hamiltonian bandwidth (5)
        hidden_dim: channel width for spatial and temporal convs (default 32)
        temporal_kernel: kernel size for temporal conv (default 3)
        n_lags: number of lag-specific Hamiltonians (default 1)
    """

    def __init__(
        self,
        nx: int = 128,
        bandwidth: int = 5,
        hidden_dim: int = 32,
        temporal_kernel: int = 3,
        n_lags: int = 1,
        drift_dim: int = 0,
    ) -> None:
        super().__init__(nx, bandwidth, n_lags=n_lags, drift_dim=drift_dim)
        self.hidden_dim = hidden_dim

        # Stage 1: spatial encoder (shared across time steps)
        self.spatial = nn.Sequential(
            nn.Conv1d(1, hidden_dim, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),  # (B, hidden_dim, 1)
        )

        # Stage 2: temporal encoder (causal conv)
        self.temporal_pad = temporal_kernel - 1  # left-pad for causal
        self.temporal = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=temporal_kernel),
            nn.GELU(),
        )

        # Optional drift MLP: embeds exogenous scalar features (log return lags)
        # into hidden_dim and concats with temporal_feat before projection.
        if drift_dim > 0:
            self.drift_mlp = nn.Sequential(
                nn.Linear(drift_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            proj_in_dim = 2 * hidden_dim
        else:
            self.drift_mlp = None
            proj_in_dim = hidden_dim
        self._proj_in_dim = proj_in_dim

        # Stage 3: per-lag projection heads
        self.proj_heads = nn.ModuleList([
            nn.Linear(proj_in_dim, self.n_h_params) for _ in range(n_lags)
        ])

        # Small init so initial H ≈ 0 → U ≈ I → pred ≈ input (safe start)
        for head in self.proj_heads:
            nn.init.xavier_uniform_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Remap old 'proj' keys to 'proj_heads.0' for backward compat."""
        old_w = prefix + "proj.weight"
        old_b = prefix + "proj.bias"
        if old_w in state_dict:
            state_dict[prefix + "proj_heads.0.weight"] = state_dict.pop(old_w)
        if old_b in state_dict:
            state_dict[prefix + "proj_heads.0.bias"] = state_dict.pop(old_b)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _encode(
        self,
        context_pdfs: torch.Tensor,
        drift_feats: torch.Tensor | None = None,
        context_medians: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Shared backbone: context_pdfs (+ optional drift) → features.

        Note: context_medians is accepted for API compatibility with
        AttentionHamiltonianEncoder; the CNN encoder ignores it.

        Returns:
            temporal_feat: (batch, hidden_dim) — always, used by combiner &
                (jointly with drift_emb) by the trading head. This width is
                stable regardless of drift_dim so downstream modules don't
                have to know about drift.
            proj_feat: (batch, proj_in_dim) — fed to the per-lag projection
                heads. Equals temporal_feat when drift_dim=0; otherwise
                [temporal_feat || drift_mlp(drift_feats)].
        """
        del context_medians  # unused in CNN encoder
        B, T, nx = context_pdfs.shape

        # Stage 1: spatial features per PDF
        x = context_pdfs.reshape(B * T, 1, nx)
        x = self.spatial(x)          # (B*T, hidden_dim, 1)
        x = x.squeeze(-1)            # (B*T, hidden_dim)
        x = x.reshape(B, T, self.hidden_dim)  # (B, T, hidden_dim)

        # Stage 2: temporal aggregation
        x = x.transpose(1, 2)        # (B, hidden_dim, T)
        x = nn.functional.pad(x, (self.temporal_pad, 0))
        x = self.temporal(x)         # (B, hidden_dim, T)
        temporal_feat = x[:, :, -1]  # (B, hidden_dim)

        # Stage 2b: concat drift embedding if present
        if self.drift_mlp is not None:
            assert drift_feats is not None, (
                "drift_feats required when h_encoder was built with drift_dim>0"
            )
            drift_emb = self.drift_mlp(drift_feats)  # (B, hidden_dim)
            proj_feat = torch.cat([temporal_feat, drift_emb], dim=-1)
        else:
            proj_feat = temporal_feat
        return temporal_feat, proj_feat

    def forward(
        self,
        context_pdfs: torch.Tensor,
        drift_feats: torch.Tensor | None = None,
        context_medians: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            context_pdfs: (batch, context_len, nx)
            drift_feats: optional (batch, drift_dim)
            context_medians: optional (batch, context_len) — ignored by CNN
        Returns:
            raw_params: (batch, n_lags * n_h_params)
        """
        _, proj_feat = self._encode(
            context_pdfs, drift_feats=drift_feats,
            context_medians=context_medians,
        )
        return torch.cat([head(proj_feat) for head in self.proj_heads], dim=-1)

    def forward_with_features(
        self,
        context_pdfs: torch.Tensor,
        drift_feats: torch.Tensor | None = None,
        context_medians: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw params and the stable-width temporal feature.

        Returns:
            raw_params: (batch, n_lags * n_h_params)
            temporal_feat: (batch, hidden_dim) — unchanged by drift_dim, so
                downstream combiner/trading_head need no re-wiring when drift
                is toggled on/off.
        """
        temporal_feat, proj_feat = self._encode(
            context_pdfs, drift_feats=drift_feats,
            context_medians=context_medians,
        )
        raw_params = torch.cat(
            [head(proj_feat) for head in self.proj_heads], dim=-1,
        )
        return raw_params, temporal_feat


class AttentionHamiltonianEncoder(HamiltonianEncoder):
    """Self-attention encoder over the context window.

    Conv stem compresses each PDF (nx) → hidden_dim per timestep (cheaper than
    attending over nx directly, and keeps a per-PDF token granularity). A
    causal Transformer encoder with sinusoidal positions then attends across
    the context_len tokens. We take the last position to mirror the CNN's
    last-timestep choice — selection beats averaging for per-window regime
    cues.

    Stage 1 (spatial stem): same Conv1d → AdaptiveAvgPool1d as the CNN.
    Stage 2 (temporal): sinusoidal pos + TransformerEncoder (causal, pre-LN).
    Stage 3 (drift concat + projection): identical to CNN encoder.
    """

    def __init__(
        self,
        nx: int = 128,
        bandwidth: int = 5,
        hidden_dim: int = 32,
        n_lags: int = 1,
        drift_dim: int = 0,
        median_dim: int = 0,
        attn_heads: int = 4,
        attn_layers: int = 2,
        attn_dropout: float = 0.1,
    ) -> None:
        super().__init__(
            nx, bandwidth, n_lags=n_lags, drift_dim=drift_dim,
            median_dim=median_dim,
        )
        self.hidden_dim = hidden_dim

        # Stage 1: spatial stem (matches CNNHamiltonianEncoder verbatim)
        self.spatial = nn.Sequential(
            nn.Conv1d(1, hidden_dim, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),  # (B, hidden_dim, 1)
        )

        # Optional per-window median embedding: each token gets its scalar
        # median lifted to hidden_dim and added to the conv-stem output.
        if median_dim > 0:
            self.median_embed = nn.Sequential(
                nn.Linear(1, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        else:
            self.median_embed = None

        # Stage 2: causal Transformer encoder over the T tokens
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=attn_heads,
            dim_feedforward=4 * hidden_dim,
            dropout=attn_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.attn = nn.TransformerEncoder(encoder_layer, num_layers=attn_layers)

        # Optional drift MLP: same pattern as CNN encoder
        if drift_dim > 0:
            self.drift_mlp = nn.Sequential(
                nn.Linear(drift_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            proj_in_dim = 2 * hidden_dim
        else:
            self.drift_mlp = None
            proj_in_dim = hidden_dim
        self._proj_in_dim = proj_in_dim

        # Stage 3: per-lag projection heads (same as CNN)
        self.proj_heads = nn.ModuleList([
            nn.Linear(proj_in_dim, self.n_h_params) for _ in range(n_lags)
        ])

        # Same small init: initial H ≈ 0 → U ≈ I → pred ≈ input (safe start).
        for head in self.proj_heads:
            nn.init.xavier_uniform_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)

    @staticmethod
    def _sinusoidal_pos(seq_len: int, d_model: int, device, dtype) -> torch.Tensor:
        pos = torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, device=device, dtype=dtype)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(seq_len, d_model, device=device, dtype=dtype)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe  # (T, d_model)

    def _encode(
        self,
        context_pdfs: torch.Tensor,
        drift_feats: torch.Tensor | None = None,
        context_medians: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """context_pdfs (+ optional drift / medians) → (temporal_feat, proj_feat).

        Returns:
            temporal_feat: (B, hidden_dim) — last-token attention output.
            proj_feat: (B, proj_in_dim) — fed to the per-lag heads.
        """
        B, T, nx = context_pdfs.shape

        # Stage 1: per-PDF spatial features
        x = context_pdfs.reshape(B * T, 1, nx)
        x = self.spatial(x)            # (B*T, hidden_dim, 1)
        x = x.squeeze(-1)              # (B*T, hidden_dim)
        x = x.reshape(B, T, self.hidden_dim)  # (B, T, hidden_dim)

        # Stage 1b: per-window median embedding (added to the spatial token).
        if self.median_embed is not None:
            assert context_medians is not None, (
                "context_medians required when h_encoder was built with median_dim>0"
            )
            med_tok = self.median_embed(
                context_medians.unsqueeze(-1)
            )  # (B, T, hidden_dim)
            x = x + med_tok

        # Stage 2: sinusoidal pos + causal self-attention
        pe = self._sinusoidal_pos(T, self.hidden_dim, x.device, x.dtype)
        x = x + pe.unsqueeze(0)        # (B, T, hidden_dim)
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1,
        )
        x = self.attn(x, mask=causal_mask, is_causal=True)  # (B, T, hidden_dim)
        temporal_feat = x[:, -1, :]    # (B, hidden_dim)

        # Stage 3a: drift concat
        if self.drift_mlp is not None:
            assert drift_feats is not None, (
                "drift_feats required when h_encoder was built with drift_dim>0"
            )
            drift_emb = self.drift_mlp(drift_feats)
            proj_feat = torch.cat([temporal_feat, drift_emb], dim=-1)
        else:
            proj_feat = temporal_feat
        return temporal_feat, proj_feat

    def forward(
        self,
        context_pdfs: torch.Tensor,
        drift_feats: torch.Tensor | None = None,
        context_medians: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, proj_feat = self._encode(
            context_pdfs, drift_feats=drift_feats,
            context_medians=context_medians,
        )
        return torch.cat([head(proj_feat) for head in self.proj_heads], dim=-1)

    def forward_with_features(
        self,
        context_pdfs: torch.Tensor,
        drift_feats: torch.Tensor | None = None,
        context_medians: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        temporal_feat, proj_feat = self._encode(
            context_pdfs, drift_feats=drift_feats,
            context_medians=context_medians,
        )
        raw_params = torch.cat(
            [head(proj_feat) for head in self.proj_heads], dim=-1,
        )
        return raw_params, temporal_feat


def build_h_encoder(config: dict) -> HamiltonianEncoder:
    """Factory: build H-encoder from config dict.

    Args:
        config: must contain 'nx', 'bandwidth', 'h_encoder_type'.
                For 'cnn': also 'h_encoder_hidden'.
    """
    enc_type = config.get("h_encoder_type", "cnn")
    nx = config["nx"]
    bw = config["bandwidth"]

    n_lags = config.get("n_lags", 1)

    if enc_type == "cnn":
        return CNNHamiltonianEncoder(
            nx=nx,
            bandwidth=bw,
            hidden_dim=config.get("h_encoder_hidden", 32),
            n_lags=n_lags,
            drift_dim=config.get("drift_feature_dim", 0),
        )
    elif enc_type == "attention":
        return AttentionHamiltonianEncoder(
            nx=nx,
            bandwidth=bw,
            hidden_dim=config.get("h_encoder_hidden", 32),
            n_lags=n_lags,
            drift_dim=config.get("drift_feature_dim", 0),
            median_dim=config.get("median_feature_dim", 0),
            attn_heads=config.get("h_encoder_attn_heads", 4),
            attn_layers=config.get("h_encoder_attn_layers", 2),
            attn_dropout=config.get("h_encoder_attn_dropout", 0.1),
        )
    else:
        raise ValueError(f"Unknown h_encoder_type: {enc_type}")
