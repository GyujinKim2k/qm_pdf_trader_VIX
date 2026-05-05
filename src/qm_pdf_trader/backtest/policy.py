"""Full-PDF trading policy: converts predicted PDFs into continuous positions."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .signals import compute_all_signals


@dataclass
class PolicyConfig:
    """Configuration for the full-PDF policy."""

    min_risk_reward: float = 1.2        # minimum risk_reward to enter a trade
    min_informativeness: float = 0.001  # minimum PDF divergence from current
    tail_threshold: float = 0.02        # x-value for tail probability calc
    max_position: float = 1.0           # cap on position size
    horizon_agreement_min: float = 0.6  # fraction of horizons that must agree
    entropy_scale: float = 1.0          # scale factor for entropy-based sizing


class FullPDFPolicy:
    """Converts full predicted PDF into position direction and sizing.

    Decision logic:
        1. Compute risk_reward ratio from the full PDF shape
        2. Compute tail_ratio for directional bias
        3. Check multi-horizon agreement (if horizon > 1)
        4. Direction: sign based on risk_reward and tail_ratio
        5. Size: scaled by informativeness and certainty (inverse entropy)
        6. Filter: skip trade if informativeness < threshold or agreement too low
    """

    def __init__(self, config: PolicyConfig | None = None) -> None:
        self.cfg = config or PolicyConfig()

    @torch.no_grad()
    def __call__(
        self,
        pred_pdfs: torch.Tensor,
        current_pdf: torch.Tensor,
        x_grid: torch.Tensor,
        dx: float,
    ) -> torch.Tensor:
        """Compute position signal from predicted PDFs.

        Args:
            pred_pdfs: shape (batch, horizon, nx)
            current_pdf: shape (batch, nx)
            x_grid: shape (nx,)
            dx: grid spacing
        Returns:
            positions: shape (batch,), values in [-max_position, +max_position]
        """
        signals = compute_all_signals(
            pred_pdfs, current_pdf, x_grid, dx,
            tail_threshold=self.cfg.tail_threshold,
        )

        batch = pred_pdfs.shape[0]

        # Average risk_reward across horizons
        rr = signals["risk_reward"].mean(dim=-1)  # (batch,)
        tr = signals["tail_ratio"].mean(dim=-1)   # (batch,)
        div = signals["divergence"].mean(dim=-1)   # (batch,)
        ent = signals["entropy"].mean(dim=-1)      # (batch,)
        agreement = signals["horizon_agreement"]   # (batch,)

        # Direction: based on whether risk_reward > 1 (favor long) or < 1 (favor short)
        # Modulated by tail_ratio
        rr_signal = rr - 1.0  # positive = upside-biased
        tr_signal = torch.log(tr + 1e-12)  # log(tail_ratio): positive = right-heavy
        direction = torch.sign(rr_signal + 0.5 * tr_signal)

        # Magnitude: based on strength of edge
        rr_strength = torch.abs(rr_signal).clamp(max=2.0) / 2.0  # normalize to [0, 1]

        # Informativeness: how much did the predicted PDF shift from current?
        info_strength = (div / (div.max() + 1e-12)).clamp(max=1.0)

        # Entropy: lower entropy = more certain = larger position
        ent_min = ent.min()
        ent_max = ent.max()
        ent_range = (ent_max - ent_min).clamp(min=1e-12)
        certainty = 1.0 - (ent - ent_min) / ent_range  # [0, 1], 1 = most certain

        # Combine into position size
        raw_size = rr_strength * (0.5 + 0.5 * info_strength) * (0.5 + 0.5 * certainty)
        position = direction * raw_size * self.cfg.max_position

        # Filters
        # 1. Skip if informativeness too low
        low_info = div < self.cfg.min_informativeness
        position = position.masked_fill(low_info, 0.0)

        # 2. Skip if risk_reward too close to 1
        low_rr = torch.abs(rr_signal) < (self.cfg.min_risk_reward - 1.0)
        position = position.masked_fill(low_rr, 0.0)

        # 3. Skip if horizon agreement too low
        low_agree = agreement < self.cfg.horizon_agreement_min
        position = position.masked_fill(low_agree, 0.0)

        # Clamp final position
        return position.clamp(-self.cfg.max_position, self.cfg.max_position)
