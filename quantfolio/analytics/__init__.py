"""Domain calculations: everything the dashboard displays.

    types.py         the result records
    rebalancing.py   RebalanceMode, the drifting-weights path, turnover
    helpers.py       shared calculations
    performance.py   returns, ratios, drawdown, active risk
    risk.py          VaR, CVaR, drawdown curve, rolling volatility
    holdings.py      correlation, Euler risk shares, beta
    frontier.py      Monte-Carlo cloud, solved frontier, three optima
    compute.py       runs all four and bundles the result

Conventions (README has the reasoning): returns are simple daily; volatility is
daily sigma x sqrt(252); the annualised-return tile is CAGR; Sharpe and Sortino
come from daily excess returns; the frontier uses classical mean-variance units.
"""

from __future__ import annotations

from ..estimators import CovarianceEstimator
from .compute import compute
from .frontier import compute_frontier
from .holdings import compute_holdings
from .performance import compute_performance
from .rebalancing import RebalanceMode, portfolio_path, rebalance_flags
from .risk import compute_risk
from .types import (
    Analytics,
    FrontierResult,
    HoldingStats,
    PerformanceStats,
    RiskStats,
)

__all__ = [
    "Analytics",
    "CovarianceEstimator",
    "FrontierResult",
    "HoldingStats",
    "PerformanceStats",
    "RebalanceMode",
    "RiskStats",
    "compute",
    "compute_frontier",
    "compute_holdings",
    "compute_performance",
    "compute_risk",
    "portfolio_path",
    "rebalance_flags",
]
