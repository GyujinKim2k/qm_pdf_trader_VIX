"""Synthetic DVF (DVOL futures) pricer from DVOL spot.

Under OU dynamics  dX = κ(μ − X) dt + σ dW,  the no-arb futures price is

    DVF(t, T) = E_t[DVOL(T)] = μ + (DVOL(t) − μ) · exp(−κ(T − t)).

In our DVOL data, training-period μ (~57.8%) is biased upward by the 2022
post-FTX regime — using it on val/test (mean ~40%) produces predictions
that diverge from the live DVF mark (basis ≈ 0). A regime-adaptive μ
(rolling local median) tracks the live observation much better.

Three pricers are exposed:
    martingale         DVF(t, T) = DVOL(t)               (matches live obs)
    fixed_ou(κ, μ)     uses given OU params (training fit by default)
    rolling_ou(κ, win) μ = trailing median of DVOL over last `win` hours
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_ou_params(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


def dvf_martingale(dvol_now: np.ndarray, hours_to_expiry: np.ndarray | float) -> np.ndarray:
    """DVF(t, T) = DVOL(t). Matches live observation when basis ≈ 0."""
    return np.asarray(dvol_now, dtype=np.float64)


def dvf_fixed_ou(
    dvol_now: np.ndarray,
    hours_to_expiry: np.ndarray | float,
    kappa: float,
    mu: float,
) -> np.ndarray:
    """OU futures price with fixed parameters."""
    dvol = np.asarray(dvol_now, dtype=np.float64)
    tte = np.asarray(hours_to_expiry, dtype=np.float64)
    decay = np.exp(-kappa * tte)
    return mu + (dvol - mu) * decay


def rolling_median(x: np.ndarray, window: int) -> np.ndarray:
    """O(n log w) rolling median; first `window-1` entries are NaN."""
    n = len(x)
    out = np.full(n, np.nan)
    if n < window:
        return out
    # Simple sliding-window via numpy (acceptable for our hourly series)
    for i in range(window - 1, n):
        out[i] = float(np.median(x[i - window + 1 : i + 1]))
    return out


def dvf_rolling_ou(
    dvol_series: np.ndarray,
    hours_to_expiry: np.ndarray | float,
    kappa: float,
    window_hours: int = 90 * 24,
    fallback_mu: float | None = None,
) -> np.ndarray:
    """OU futures price with regime-adaptive μ (rolling median of DVOL).

    For each time t, μ_t = median(DVOL[t-window_hours : t]).
    """
    dvol = np.asarray(dvol_series, dtype=np.float64)
    mu_series = rolling_median(dvol, window_hours)
    # Forward-fill initial NaNs with the global median or fallback
    if np.any(np.isnan(mu_series)):
        global_mu = fallback_mu if fallback_mu is not None else float(np.median(dvol))
        mu_series = np.where(np.isnan(mu_series), global_mu, mu_series)
    tte = np.asarray(hours_to_expiry, dtype=np.float64)
    if tte.ndim == 0:
        tte = np.full_like(dvol, float(tte))
    decay = np.exp(-kappa * tte)
    return mu_series + (dvol - mu_series) * decay


def dvf_change(
    dvol_now: float, dvol_future: float,
    tte_entry_hr: float, tte_exit_hr: float,
    kappa: float, mu: float,
) -> float:
    """ΔDVF over a hold period, given DVOL at entry and exit.

    DVF(t, T)        = μ + (DVOL_now − μ) · exp(−κ × tte_entry)
    DVF(t+h, T)      = μ + (DVOL_future − μ) · exp(−κ × tte_exit)
    ΔDVF             = DVF(t+h, T) − DVF(t, T)
    """
    decay_entry = float(np.exp(-kappa * tte_entry_hr))
    decay_exit = float(np.exp(-kappa * tte_exit_hr))
    return (
        (dvol_future - mu) * decay_exit - (dvol_now - mu) * decay_entry
    )
