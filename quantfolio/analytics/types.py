"""Result records: what each calculation hands back.

Every one is frozen. A statistic that has been computed should not be mutable;
if something wants a different number it should call the calculation again with
different inputs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..estimators import CovarianceEstimator
from ..features.rolling_volatility import RollingVolatility
from .rebalancing import RebalanceMode

__all__ = ["Analytics", "FrontierResult", "HoldingStats", "PerformanceStats",
           "RiskStats"]


@dataclass(frozen=True)
class PerformanceStats:
    total_return: float
    benchmark_total_return: float
    cagr: float
    benchmark_cagr: float
    ann_volatility: float
    benchmark_ann_volatility: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    max_dd_peak: pd.Timestamp
    max_dd_trough: pd.Timestamp
    max_dd_recovery: pd.Timestamp | None
    max_dd_days: int
    portfolio_beta: float
    tracking_error: float
    information_ratio: float
    years: float
    rebalance: RebalanceMode
    turnover_annual: float      # one-way, as a fraction of NAV
    cost_bps: float             # round-trip cost charged on turnover


@dataclass(frozen=True)
class RiskStats:
    confidence: float
    var_daily: float
    cvar_daily: float
    var_monthly: float
    cvar_monthly: float
    var_daily_benchmark: float
    #: Owned by quantfolio.features.rolling_volatility -- window, both
    #: series and the period mean travel together rather than as four fields
    #: that could drift apart.
    rolling: RollingVolatility
    drawdown: pd.Series
    monthly_returns: pd.Series
    #: How many observations actually sit in the tail the VaR is measured from.
    #: At 99% on three years that is single digits, and a CVaR averaged over
    #: eight numbers deserves to be labelled as such.
    tail_count_daily: int
    tail_count_monthly: int
    n_observations: int


@dataclass(frozen=True)
class HoldingStats:
    frame: pd.DataFrame          # one row per holding, display-ready
    correlation: pd.DataFrame
    portfolio_sigma: float       # annualised, from the risk decomposition
    estimator: CovarianceEstimator
    shrinkage: float             # Ledoit-Wolf intensity; 0 for the sample estimate
    condition_number: float      # of the covariance actually used
    obs_per_asset: float         # T/N -- how much data backs the estimate


@dataclass(frozen=True)
class FrontierResult:
    cloud_return: np.ndarray
    cloud_volatility: np.ndarray
    cloud_sharpe: np.ndarray
    curve_return: np.ndarray
    curve_volatility: np.ndarray
    current: tuple[float, float, float]        # (vol, ret, sharpe)
    max_sharpe: tuple[float, float, float]
    min_vol: tuple[float, float, float]
    max_sharpe_weights: np.ndarray
    min_vol_weights: np.ndarray
    n_portfolios: int
    seed: int
    tangency_defined: bool       # False when no asset out-earns the risk-free rate
    max_weight: float            # cap applied to the solved optima


@dataclass(frozen=True)
class Analytics:
    labels: list[str]
    weights: np.ndarray
    risk_free: float
    portfolio_returns: pd.Series
    benchmark_returns: pd.Series
    portfolio_equity: pd.Series
    benchmark_equity: pd.Series
    performance: PerformanceStats
    risk: RiskStats
    holdings: HoldingStats
    frontier: FrontierResult
    compute_ms: float
    engine_label: str
