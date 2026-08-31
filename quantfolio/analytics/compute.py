"""Orchestration: run every section once and bundle the results.

The order matters, because later steps reuse earlier ones -- the equity curve
built for performance is handed to the risk section rather than rebuilt, and
the covariance is estimated once and shared by holdings and frontier.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .. import engine
from ..config import TRADING_DAYS
from ..data import MarketData
from ..estimators import CovarianceEstimator, estimate_covariance
from .frontier import compute_frontier
from .holdings import compute_holdings
from .performance import compute_performance
from .rebalancing import RebalanceMode, portfolio_path
from .risk import compute_risk
from .types import Analytics

__all__ = ["compute"]


def compute(
    market: MarketData,
    weights: np.ndarray,
    *,
    risk_free: float,
    var_confidence: float,
    rolling_window: int,
    n_portfolios: int,
    seed: int,
    curve_points: int = 60,
    rebalance: RebalanceMode = RebalanceMode.BUY_HOLD,
    cost_bps: float = 0.0,
    cov_estimator: CovarianceEstimator = CovarianceEstimator.SAMPLE,
    max_weight: float = 1.0,
) -> Analytics:
    """Run every section. Weights must already be normalised and aligned to
    ``market.symbols``."""
    started = time.perf_counter()

    R = market.returns_matrix()
    bench = market.benchmark_vector()
    index = market.returns.index
    labels = market.labels
    w = np.ascontiguousarray(weights, dtype=np.float64)

    if w.size != R.shape[1]:
        raise ValueError(
            f"got {w.size} weights for {R.shape[1]} holdings -- these must align")

    port, turnover = portfolio_path(R, w, index, rebalance, cost_bps)

    perf, port_eq, bench_eq = compute_performance(port, bench, index, risk_free,
                                           rebalance, turnover, cost_bps)
    risk = compute_risk(port, bench, port_eq, index, var_confidence, rolling_window)

    # The engine computes the sample covariance; the estimator layer decides
    # whether to shrink it. Keeping those apart means both backends still agree
    # bit for bit on the kernel, and the statistical choice stays visible.
    sample_cov = engine.covariance(R)
    daily_cov, shrinkage = estimate_covariance(R, sample_cov, cov_estimator)
    ann_cov = daily_cov * TRADING_DAYS
    mu = R.mean(axis=0) * TRADING_DAYS

    holdings = compute_holdings(R, bench, w, labels, ann_cov, cov_estimator, shrinkage)
    frontier = compute_frontier(mu, ann_cov, w, risk_free, n_portfolios, seed,
                         curve_points, max_weight)

    return Analytics(
        labels=labels,
        weights=w,
        risk_free=risk_free,
        portfolio_returns=pd.Series(port, index=index, name="Portfolio"),
        benchmark_returns=pd.Series(bench, index=index, name=market.benchmark_label),
        portfolio_equity=pd.Series(port_eq, index=index, name="Portfolio"),
        benchmark_equity=pd.Series(bench_eq, index=index, name=market.benchmark_label),
        performance=perf,
        risk=risk,
        holdings=holdings,
        frontier=frontier,
        compute_ms=(time.perf_counter() - started) * 1000.0,
        engine_label=engine.describe().label,
    )
