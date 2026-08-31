"""Small shared calculations used by more than one section."""

from __future__ import annotations

import numpy as np

from ..config import TRADING_DAYS

__all__ = ["annualise_rate", "cagr", "overlapping_period_returns"]


def annualise_rate(annual_rf: float) -> float:
    """Compound, not divide: (1+rf)^(1/252)-1."""
    return (1.0 + annual_rf) ** (1.0 / TRADING_DAYS) - 1.0


def cagr(equity: np.ndarray, years: float) -> float:
    if years <= 0 or equity.size == 0 or equity[-1] <= 0:
        return float("nan")
    return float(equity[-1] ** (1.0 / years) - 1.0)


def overlapping_period_returns(returns: np.ndarray, window: int) -> np.ndarray:
    """Compounded `window`-day returns, in log space: O(T), no drift."""
    if returns.size <= window:
        return np.empty(0)
    log_cum = np.concatenate(([0.0], np.cumsum(np.log1p(returns))))
    return np.expm1(log_cum[window:] - log_cum[:-window])
