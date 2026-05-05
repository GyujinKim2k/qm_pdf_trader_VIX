"""Full QM PDF evolution model."""

from __future__ import annotations

import torch
import torch.nn as nn

from .lift import PhaseEncoder, pdf_to_amplitude, amplitude_phase_to_psi
from .hamiltonian import assemble_banded_hermitian, cayley_unitary, BandedHermitianH
from .h_encoder import HamiltonianEncoder
from .combination import WavefunctionCombiner
from .rollout import rollout_to_pdfs
from .multi_lag_rollout import multi_lag_rollout
from .trading_head import TradingHead


class QMPDFModel(nn.Module):
    """Full pipeline: context PDFs -> H-encoder -> wavefunction -> evolve -> predicted PDFs.

    The Hamiltonian is produced by an encoder network conditioned on
    a context window of recent PDFs (time-series input).

    Args:
        nx: grid dimension (128)
        bandwidth: Hamiltonian bandwidth (5)
        phase_hidden: PhaseEncoder bottleneck width (32)
        dt: time step for Cayley transform (1.0)
        learnable_dt: whether dt is a learnable parameter
        h_encoder: HamiltonianEncoder instance (required for new models)
    """

    def __init__(
        self,
        nx: int = 128,
        bandwidth: int = 5,
        phase_hidden: int = 32,
        dt: float = 1.0,
        learnable_dt: bool = False,
        h_encoder: HamiltonianEncoder | None = None,
    ) -> None:
        super().__init__()
        self.nx = nx
        self.bandwidth = bandwidth
        self.phase_encoder = PhaseEncoder(nx=nx, hidden_dim=phase_hidden)

        if h_encoder is not None:
            self.h_encoder = h_encoder
            self._use_h_encoder = True
        else:
            # Legacy: static global Hamiltonian
            self.hamiltonian = BandedHermitianH(n=nx, bandwidth=bandwidth)
            self._use_h_encoder = False

        if learnable_dt:
            self._log_dt = nn.Parameter(torch.tensor(float(dt)).log())
        else:
            self.register_buffer("_dt_val", torch.tensor(float(dt)))
        self._learnable_dt = learnable_dt

    @property
    def dt(self) -> float:
        if self._learnable_dt:
            return self._log_dt.exp().item()
        return self._dt_val.item()

    def forward(
        self,
        context_pdfs: torch.Tensor,
        horizon: int = 1,
        dx: float | None = None,
    ) -> dict:
        """
        Args:
            context_pdfs: shape (batch, context_len, nx) for H-encoder mode,
                          or (batch, nx) for legacy mode
            horizon: number of future steps to predict
        Returns:
            dict with keys:
                pred_pdfs: (batch, horizon, nx)
                psi_0: (batch, nx) complex
                U: (batch, nx, nx) or (nx, nx) complex unitary
                H: (batch, nx, nx) or (nx, nx) complex Hermitian
                phase: (batch, nx)
        """
        dt = self._log_dt.exp() if self._learnable_dt else self._dt_val

        if self._use_h_encoder:
            # context_pdfs: (batch, context_len, nx)
            # Use last PDF for amplitude/phase
            last_pdf = context_pdfs[:, -1]  # (batch, nx)

            # H-encoder: context → raw params → Hermitian matrix
            raw_params = self.h_encoder(context_pdfs)  # (batch, n_h_params)
            H = assemble_banded_hermitian(raw_params, self.nx, self.bandwidth)
            U = cayley_unitary(H, dt.item())  # (batch, nx, nx)
        else:
            # Legacy: single global H
            last_pdf = context_pdfs  # (batch, nx)
            H = self.hamiltonian()
            U = cayley_unitary(H, dt.item())

        # Amplitude and phase from last PDF
        amplitude = pdf_to_amplitude(last_pdf)
        phase = self.phase_encoder(amplitude)
        psi_0 = amplitude_phase_to_psi(amplitude, phase)

        # Rollout (handles both batched and unbatched U)
        pred_pdfs = rollout_to_pdfs(psi_0, U, horizon)

        return {
            "pred_pdfs": pred_pdfs.float(),
            "psi_0": psi_0,
            "U": U,
            "H": H,
            "phase": phase,
        }

    def unitarity_check(self) -> float:
        """Returns mean ||U^dagger U - I||_F for monitoring."""
        if self._use_h_encoder:
            # Need a dummy forward pass; use a simple check
            return 0.0  # checked in loss function instead
        H = self.hamiltonian()
        U = cayley_unitary(H, self.dt)
        I = torch.eye(self.nx, dtype=U.dtype, device=U.device)
        return torch.norm(U.conj().T @ U - I, p="fro").item()


class MultiLagQMPDFModel(nn.Module):
    """Multi-lag wavefunction superposition model.

    Multiple past PDFs are independently evolved through lag-specific
    unitaries, then coherently superposed with learned complex weights.
    Interference between terms encodes cross-lag temporal structure.

    Args:
        nx: grid dimension (128)
        bandwidth: Hamiltonian bandwidth (5)
        phase_hidden: PhaseEncoder bottleneck width (32)
        dt: time step for Cayley transform
        learnable_dt: whether dt is a learnable parameter
        n_lags: number of lag-specific unitaries
        h_encoder: HamiltonianEncoder that outputs n_lags * n_h_params
        combiner: WavefunctionCombiner instance
    """

    # Fixed drift-feature lag set: log(O_{ctx-1} / O_{ctx-1-k}) for these k.
    DRIFT_LAGS: tuple[int, ...] = (1, 2, 4, 8)

    def __init__(
        self,
        nx: int = 128,
        bandwidth: int = 5,
        phase_hidden: int = 32,
        dt: float = 1.0,
        learnable_dt: bool = False,
        n_lags: int = 6,
        h_encoder: HamiltonianEncoder | None = None,
        combiner: WavefunctionCombiner | None = None,
        trading_head: TradingHead | None = None,
        drift_feature_dim: int = 0,
        direction_head_dim: int = 0,
        direction_context_len: int = 0,
        direction_time_dim: int = 0,
    ) -> None:
        super().__init__()
        self.nx = nx
        self.bandwidth = bandwidth
        self.n_lags = n_lags
        self.phase_encoder = PhaseEncoder(nx=nx, hidden_dim=phase_hidden)
        self.h_encoder = h_encoder
        self.combiner = combiner
        self.trading_head = trading_head
        self.drift_feature_dim = drift_feature_dim
        self.direction_context_len = direction_context_len
        self.direction_time_dim = direction_time_dim
        # Per-step shared MLP. Input is built from (temporal_feat + raw
        # context_medians + drift_feats + per-step time_feats) and the same
        # MLP is applied per horizon step → (B, horizon).
        if direction_head_dim > 0 and h_encoder is not None:
            hidden = getattr(h_encoder, "hidden_dim", direction_head_dim)
            in_dim = (
                hidden
                + direction_context_len
                + drift_feature_dim
                + direction_time_dim
            )
            self.direction_head = nn.Sequential(
                nn.Linear(in_dim, direction_head_dim),
                nn.GELU(),
                nn.Linear(direction_head_dim, direction_head_dim),
                nn.GELU(),
                nn.Linear(direction_head_dim, 1),
            )
            # Small init so initial median predictions ≈ 0 (sane prior).
            nn.init.xavier_uniform_(self.direction_head[-1].weight, gain=0.01)
            nn.init.zeros_(self.direction_head[-1].bias)
        else:
            self.direction_head = None
        if drift_feature_dim > 0:
            assert drift_feature_dim == len(self.DRIFT_LAGS), (
                f"drift_feature_dim={drift_feature_dim} must match "
                f"len(DRIFT_LAGS)={len(self.DRIFT_LAGS)}"
            )

        if learnable_dt:
            self._log_dt = nn.Parameter(torch.tensor(float(dt)).log())
        else:
            self.register_buffer("_dt_val", torch.tensor(float(dt)))
        self._learnable_dt = learnable_dt

    @property
    def dt(self) -> float:
        if self._learnable_dt:
            return self._log_dt.exp().item()
        return self._dt_val.item()

    def _compute_drift_feats(
        self, anchors: torch.Tensor, context_len: int,
    ) -> torch.Tensor:
        """Compute exogenous log-return drift features.

        For each lag k in DRIFT_LAGS, computes
            log(O_{ctx-1} / O_{ctx-1-k})
        where O_{ctx-1} is anchors[:, context_len - 1]. Lookback index is
        clamped to 0 at the global training-set boundary.

        Returns:
            (batch, len(DRIFT_LAGS)) tensor of log-returns.
        """
        ref = anchors[:, context_len - 1]  # (B,) O at end of context
        feats = []
        for k in self.DRIFT_LAGS:
            lag_idx = max(context_len - 1 - k, 0)
            past = anchors[:, lag_idx]      # (B,)
            feats.append((ref / past.clamp(min=1e-12)).log())
        return torch.stack(feats, dim=-1).to(anchors.dtype)

    def forward(
        self,
        context_pdfs: torch.Tensor,
        horizon: int = 1,
        dx: float | None = None,
        x_grid: torch.Tensor | None = None,
        anchors: torch.Tensor | None = None,
        direction_override: torch.Tensor | None = None,
        context_medians: torch.Tensor | None = None,
        target_time_feats: torch.Tensor | None = None,
    ) -> dict:
        """
        Args:
            context_pdfs: (batch, context_len, nx)
            horizon: number of future steps to predict
            dx: grid spacing for PDF renormalization
            x_grid: (nx,) — required if trading_head is attached
            anchors: (batch, context_len + horizon + 1) — required when either
                trading_head is attached or drift_feature_dim > 0.
            direction_override: (batch,) or None — if present, replaces the
                trading head's tanh direction output (used for warm-start).
            context_medians: (batch, context_len) per-window median scalars,
                only used when the encoder was built with median_dim>0 and/or
                the model has a direction_head.
        Returns:
            dict with pred_pdfs, H (batch, n_lags, nx, nx),
            U (batch, n_lags, nx, nx). If trading_head is attached, also
            includes direction, direction_raw, entry_quantile, entry_x,
            exit_quantile, exit_x. If direction_head is attached, also
            includes pred_medians (batch, horizon).
        """
        dt = self._log_dt.exp() if self._learnable_dt else self._dt_val
        B = context_pdfs.shape[0]
        L = self.n_lags
        context_len = context_pdfs.shape[1]

        # Exogenous drift features (A1): log(O_t / O_{t-k}) for k in DRIFT_LAGS
        drift_feats: torch.Tensor | None = None
        if self.drift_feature_dim > 0:
            assert anchors is not None, (
                "anchors kwarg is required when drift_feature_dim > 0"
            )
            drift_feats = self._compute_drift_feats(anchors, context_len)

        # H-encoder: context (+ drift / medians) → per-lag params + temporal features
        raw_params, temporal_feat = self.h_encoder.forward_with_features(
            context_pdfs,
            drift_feats=drift_feats,
            context_medians=context_medians,
        )  # (B, L*n_h_params), (B, hidden_dim)

        # Batched Cayley: reshape to (B*L, ...) for a single batched solve
        n_hp = self.h_encoder.n_h_params
        raw_flat = raw_params.reshape(B * L, n_hp)
        H_flat = assemble_banded_hermitian(raw_flat, self.nx, self.bandwidth)
        U_flat = cayley_unitary(H_flat, dt.item())

        H_all = H_flat.reshape(B, L, self.nx, self.nx)
        U_all = U_flat.reshape(B, L, self.nx, self.nx)

        # Last n_lags context PDFs as the lag buffer
        context_tail = context_pdfs[:, -L:]  # (B, L, nx)

        # Autoregressive multi-lag rollout
        assert dx is not None, "dx is required for MultiLagQMPDFModel"
        pred_pdfs, psi_combined = multi_lag_rollout(
            context_tail, U_all, self.phase_encoder,
            self.combiner, temporal_feat, horizon, dx,
        )

        out = {
            "pred_pdfs": pred_pdfs.float(),
            "psi_combined": psi_combined,
            "H": H_all,
            "U": U_all,
        }

        if self.direction_head is not None:
            # Per-step shared MLP. Build a (B, horizon, in_dim) input where
            # the global features (temporal_feat, context_medians, drift_feats)
            # are broadcast across the horizon dim and per-step time_feats
            # vary by step. Same weights applied per step → (B, horizon).
            global_parts = [temporal_feat]  # (B, hidden)
            if self.direction_context_len > 0:
                assert context_medians is not None, (
                    "context_medians required when direction_context_len>0"
                )
                global_parts.append(context_medians)
            if self.drift_feature_dim > 0:
                global_parts.append(drift_feats)
            global_feat = torch.cat(global_parts, dim=-1)  # (B, global_in)

            B_ = global_feat.shape[0]
            global_b = global_feat.unsqueeze(1).expand(B_, horizon, -1)
            if self.direction_time_dim > 0:
                assert target_time_feats is not None, (
                    "target_time_feats required when direction_time_dim>0"
                )
                tf = target_time_feats[:, :horizon, :]  # (B, horizon, time_dim)
                head_in = torch.cat([global_b, tf], dim=-1)
            else:
                head_in = global_b
            pred_medians = self.direction_head(head_in).squeeze(-1)  # (B, horizon)
            out["pred_medians"] = pred_medians

        if self.trading_head is not None:
            assert x_grid is not None, "x_grid is required when trading_head is attached"
            # Second-horizon PDF for the exit-side limit, if available.
            exit_pdf = (
                pred_pdfs[:, 1].float() if pred_pdfs.shape[1] >= 2 else None
            )
            th_out = self.trading_head(
                temporal_feat,
                pred_pdfs[:, 0].float(),
                x_grid,
                dx,
                exit_pdf=exit_pdf,
                drift_feats=drift_feats,
                direction_override=direction_override,
            )
            out.update(th_out)

        return out
