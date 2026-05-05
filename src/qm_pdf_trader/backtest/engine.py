"""Backtesting engine for PDF-based trading."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BacktestResult:
    """Container for backtest results."""

    pnl: np.ndarray              # per-window PnL
    cumulative_pnl: np.ndarray   # cumulative PnL
    positions: np.ndarray        # position at each window
    times: np.ndarray            # timestamps
    sharpe: float                # annualized Sharpe ratio
    max_drawdown: float          # maximum drawdown
    total_return: float          # total cumulative return
    win_rate: float              # fraction of profitable trades
    n_trades: int                # number of non-zero positions
    avg_position_size: float     # average absolute position size


class BacktestEngine:
    """Vectorized backtester for 120-minute windows.

    PnL for window t: position_t * (anchor_{t+1} / anchor_t - 1) - costs

    Args:
        transaction_cost_bps: cost per trade in basis points
        slippage_bps: slippage per trade in basis points
    """

    def __init__(
        self,
        transaction_cost_bps: float = 5.0,
        slippage_bps: float = 1.0,
    ) -> None:
        self.tc_frac = transaction_cost_bps / 10_000
        self.slip_frac = slippage_bps / 10_000

    def run(
        self,
        positions: np.ndarray,
        anchors_open: np.ndarray,
        times: np.ndarray,
    ) -> BacktestResult:
        """Run backtest.

        Args:
            positions: shape (T,), position at each window
            anchors_open: shape (T,), opening price at each window
            times: shape (T,), timestamps
        Returns:
            BacktestResult
        """
        T = len(positions)
        assert len(anchors_open) == T
        assert len(times) == T

        # Returns between consecutive windows
        returns = np.diff(anchors_open) / anchors_open[:-1]  # (T-1,)

        # PnL = position * return - costs
        pos = positions[:-1]  # position at window t, applied to return t->t+1
        raw_pnl = pos * returns

        # Transaction costs on position changes
        pos_changes = np.abs(np.diff(np.concatenate([[0], pos])))
        costs = pos_changes * (self.tc_frac + self.slip_frac)
        pnl = raw_pnl - costs

        cumulative = np.cumsum(pnl)

        # Metrics
        traded = np.abs(pos) > 1e-6
        n_trades = int(traded.sum())

        if n_trades > 0:
            trade_pnl = pnl[traded]
            win_rate = float((trade_pnl > 0).sum()) / n_trades
        else:
            win_rate = 0.0

        # Annualized Sharpe (120m windows -> ~4380 per year)
        windows_per_year = 365 * 24 / 2  # 120m windows
        if pnl.std() > 1e-12:
            sharpe = float(pnl.mean() / pnl.std() * np.sqrt(windows_per_year))
        else:
            sharpe = 0.0

        # Max drawdown
        peak = np.maximum.accumulate(cumulative)
        drawdown = peak - cumulative
        max_dd = float(drawdown.max()) if len(drawdown) > 0 else 0.0

        total_return = float(cumulative[-1]) if len(cumulative) > 0 else 0.0
        avg_pos = float(np.abs(pos).mean()) if len(pos) > 0 else 0.0

        return BacktestResult(
            pnl=pnl,
            cumulative_pnl=cumulative,
            positions=pos,
            times=times[:-1],
            sharpe=sharpe,
            max_drawdown=max_dd,
            total_return=total_return,
            win_rate=win_rate,
            n_trades=n_trades,
            avg_position_size=avg_pos,
        )

    def summary(self, result: BacktestResult) -> str:
        """Pretty-print backtest metrics."""
        return (
            f"{'='*50}\n"
            f"Backtest Summary\n"
            f"{'='*50}\n"
            f"Total Return:      {result.total_return:+.6f}\n"
            f"Sharpe Ratio:      {result.sharpe:.4f}\n"
            f"Max Drawdown:      {result.max_drawdown:.6f}\n"
            f"Win Rate:          {result.win_rate:.2%}\n"
            f"Trades:            {result.n_trades}\n"
            f"Avg Position Size: {result.avg_position_size:.4f}\n"
            f"{'='*50}"
        )
