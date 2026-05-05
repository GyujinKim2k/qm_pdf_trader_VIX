"""Signal alignment loss: supervise trading-relevant PDF statistics.

Signals are computed per window and per horizon step, then aligned by
normalized MSE (NMSE) against the target PDF's own statistics. Used as an
auxiliary loss on top of the Cramer base loss.

The default weight profile is **non-location** (this project's shape-focus
phase): location-dependent signals (expected_return, risk_reward) are weight
0 so the loss does not chase per-window drift, which is a near-coinflip at
1-window horizon. To re-enable location terms, pass non-zero weights for
"expected_return" or "risk_reward" via the ``signal_weights`` kwarg.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..backtest.signals import (
    expected_return,
    risk_reward_ratio,
    tail_probability_ratio,
    pdf_entropy,
    pdf_variance,
    pdf_skewness,
    cvar,
    pdf_divergence_from_current,
)


DEFAULT_SIGNAL_WEIGHTS = {
    # Location-dependent (off by default in shape-focus phase)
    "expected_return": 0.0,
    "risk_reward": 0.0,
    # Shape (non-location)
    "log_variance": 1.0,
    "skewness": 1.0,
    "tail_ratio": 3.0,
    "cvar_down": 2.0,
    "cvar_up": 2.0,
    "entropy": 1.0,
    # Redundant with Cramer base loss (off by default)
    "divergence": 0.0,
}


def _normalized_mse(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """MSE normalized by target variance so different-scale signals contribute equally."""
    mse = (pred - target).pow(2).mean()
    scale = target.var().clamp(min=eps)
    return mse / scale


class SignalAlignmentLoss(nn.Module):
    """Penalizes mismatch in per-window PDF signals between pred and target.

    Ratio signals (risk_reward, tail_ratio) are log-transformed before MSE.
    Variance is log-transformed for scale-robustness. Total is averaged by
    the sum of active (non-zero) weights so it stays ~O(1).

    Args:
        signal_weights: per-signal weight dict. Signals with weight <= 0 are
            skipped entirely (no computation, no gradient). Defaults to the
            non-location profile in DEFAULT_SIGNAL_WEIGHTS.
        gamma: temporal discount per horizon step (matches RolloutLoss.gamma).
        tail_threshold: x-value threshold for tail probability ratio.
        cvar_quantile: quantile for CVaR (lower/upper tail means).
    """

    def __init__(
        self,
        signal_weights: dict[str, float] | None = None,
        gamma: float = 0.95,
        tail_threshold: float = 0.02,
        cvar_quantile: float = 0.05,
    ) -> None:
        super().__init__()
        self.weights = (
            signal_weights if signal_weights is not None
            else DEFAULT_SIGNAL_WEIGHTS.copy()
        )
        self.gamma = gamma
        self.tail_threshold = tail_threshold
        self.cvar_quantile = cvar_quantile
        # Only active (positive-weight) signals contribute to the divisor
        self._weight_sum = sum(w for w in self.weights.values() if w > 0)

    def _active(self, name: str) -> bool:
        return self.weights.get(name, 0.0) > 0

    def forward(
        self,
        pred_pdfs: torch.Tensor,
        target_pdfs: torch.Tensor,
        current_pdf: torch.Tensor,
        x_grid: torch.Tensor,
        dx: float,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            pred_pdfs: (batch, horizon, nx)
            target_pdfs: (batch, horizon, nx)
            current_pdf: (batch, nx) -- the input PDF
            x_grid: (nx,)
            dx: grid spacing
        Returns:
            dict with 'signal_loss' (scalar, ~O(1)) and 'per_signal' breakdown
        """
        horizon = pred_pdfs.shape[1]
        per_signal: dict[str, float] = {}
        total = torch.zeros(1, device=pred_pdfs.device, dtype=pred_pdfs.dtype)

        if self._weight_sum == 0:
            # All weights zero — return a zero loss with no gradient side effects.
            return {"signal_loss": total, "per_signal": per_signal}

        # Cache mean/variance once — reused by skewness too
        pred_mean = expected_return(pred_pdfs, x_grid, dx)
        tgt_mean = expected_return(target_pdfs, x_grid, dx)
        pred_var = pdf_variance(pred_pdfs, x_grid, dx).clamp(min=1e-12)
        tgt_var = pdf_variance(target_pdfs, x_grid, dx).clamp(min=1e-12)

        # --- expected_return (location; off by default) ---
        if self._active("expected_return"):
            loss_er = self._discounted_nmse(pred_mean, tgt_mean, horizon)
            total = total + self.weights["expected_return"] * loss_er
            per_signal["expected_return"] = loss_er.item()

        # --- risk_reward_ratio (location-leaning ratio; off by default) ---
        if self._active("risk_reward"):
            pred_rr = torch.log(
                risk_reward_ratio(pred_pdfs, x_grid, dx).clamp(min=1e-6)
            )
            tgt_rr = torch.log(
                risk_reward_ratio(target_pdfs, x_grid, dx).clamp(min=1e-6)
            )
            loss_rr = self._discounted_nmse(pred_rr, tgt_rr, horizon)
            total = total + self.weights["risk_reward"] * loss_rr
            per_signal["risk_reward"] = loss_rr.item()

        # --- log_variance (shape; main scale signal) ---
        if self._active("log_variance"):
            loss_lv = self._discounted_nmse(
                pred_var.log(), tgt_var.log(), horizon,
            )
            total = total + self.weights["log_variance"] * loss_lv
            per_signal["log_variance"] = loss_lv.item()

        # --- skewness (shape; standardized 3rd moment) ---
        if self._active("skewness"):
            pred_sk = pdf_skewness(pred_pdfs, x_grid, dx)
            tgt_sk = pdf_skewness(target_pdfs, x_grid, dx)
            loss_sk = self._discounted_nmse(pred_sk, tgt_sk, horizon)
            total = total + self.weights["skewness"] * loss_sk
            per_signal["skewness"] = loss_sk.item()

        # --- tail_probability_ratio (log-ratio) ---
        if self._active("tail_ratio"):
            pred_tr = torch.log(tail_probability_ratio(
                pred_pdfs, x_grid, dx, self.tail_threshold,
            ).clamp(min=1e-6))
            tgt_tr = torch.log(tail_probability_ratio(
                target_pdfs, x_grid, dx, self.tail_threshold,
            ).clamp(min=1e-6))
            loss_tr = self._discounted_nmse(pred_tr, tgt_tr, horizon)
            total = total + self.weights["tail_ratio"] * loss_tr
            per_signal["tail_ratio"] = loss_tr.item()

        # --- cvar_down, cvar_up (tail means) ---
        need_cvar = self._active("cvar_down") or self._active("cvar_up")
        if need_cvar:
            pred_cvd, pred_cvu = cvar(
                pred_pdfs, x_grid, dx, quantile=self.cvar_quantile,
            )
            tgt_cvd, tgt_cvu = cvar(
                target_pdfs, x_grid, dx, quantile=self.cvar_quantile,
            )
            if self._active("cvar_down"):
                loss_cvd = self._discounted_nmse(pred_cvd, tgt_cvd, horizon)
                total = total + self.weights["cvar_down"] * loss_cvd
                per_signal["cvar_down"] = loss_cvd.item()
            if self._active("cvar_up"):
                loss_cvu = self._discounted_nmse(pred_cvu, tgt_cvu, horizon)
                total = total + self.weights["cvar_up"] * loss_cvu
                per_signal["cvar_up"] = loss_cvu.item()

        # --- entropy (additive signal) ---
        if self._active("entropy"):
            pred_ent = pdf_entropy(pred_pdfs, dx)
            tgt_ent = pdf_entropy(target_pdfs, dx)
            loss_ent = self._discounted_nmse(pred_ent, tgt_ent, horizon)
            total = total + self.weights["entropy"] * loss_ent
            per_signal["entropy"] = loss_ent.item()

        # --- divergence from current (off by default — Cramer already covers) ---
        if self._active("divergence"):
            pred_div = pdf_divergence_from_current(pred_pdfs, current_pdf, dx)
            tgt_div = pdf_divergence_from_current(target_pdfs, current_pdf, dx)
            loss_div = self._discounted_nmse(pred_div, tgt_div, horizon)
            total = total + self.weights["divergence"] * loss_div
            per_signal["divergence"] = loss_div.item()

        # Average by active-weight sum so total stays ~O(1)
        total = total / self._weight_sum

        return {"signal_loss": total, "per_signal": per_signal}

    def _discounted_nmse(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        horizon: int,
    ) -> torch.Tensor:
        """Temporally-discounted normalized MSE across horizon steps.

        Args:
            pred: (batch, horizon)
            target: (batch, horizon)
        """
        loss = torch.zeros(1, device=pred.device, dtype=pred.dtype)
        for k in range(horizon):
            step_loss = _normalized_mse(pred[:, k], target[:, k])
            loss = loss + (self.gamma ** k) * step_loss
        return loss
