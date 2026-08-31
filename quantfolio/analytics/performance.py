"""Performance: returns, risk-adjusted ratios, drawdown, active risk.

Sharpe and Sortino come from daily *excess* returns against a compounded
risk-free rate, not from `(CAGR - rf) / sigma`. The two differ by the usual
geometric-versus-arithmetic drag; both are right, and they answer slightly
different questions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import engine
from ..config import TRADING_DAYS
from .helpers import annualise_rate, cagr
from .rebalancing import RebalanceMode
from .types import PerformanceStats

__all__ = ["compute_performance"]


def compute_performance(port: np.ndarray, bench: np.ndarray, index: pd.DatetimeIndex,
                 risk_free: float, rebalance: RebalanceMode, turnover: float,
                 cost_bps: float) -> tuple[PerformanceStats, np.ndarray, np.ndarray]:
    port_eq = engine.equity_curve(port, 1.0)
    bench_eq = engine.equity_curve(bench, 1.0)

    n = port.size
    years = n / TRADING_DAYS
    rf_d = annualise_rate(risk_free)
    excess = port - rf_d

    ann_vol = float(np.std(port, ddof=1) * np.sqrt(TRADING_DAYS))
    bench_vol = float(np.std(bench, ddof=1) * np.sqrt(TRADING_DAYS))

    ex_sd = float(np.std(excess, ddof=1))
    sharpe = float(excess.mean() / ex_sd * np.sqrt(TRADING_DAYS)) if ex_sd > 0 else float("nan")

    dsd = engine.downside_deviation(port, rf_d)
    sortino = (float(excess.mean() * TRADING_DAYS / (dsd * np.sqrt(TRADING_DAYS)))
               if dsd > 0 else float("nan"))

    dd = engine.max_drawdown(port_eq)
    annual_growth = cagr(port_eq, years)
    calmar = (float(annual_growth / abs(dd.depth))
              if dd.depth < 0 else float("nan"))

    recovery = index[dd.recovery_idx] if dd.recovery_idx >= 0 else None
    dd_days = int((index[dd.trough_idx] - index[dd.peak_idx]).days)

    # Portfolio beta and the active-risk pair, all against the benchmark.
    b = engine.beta(port.reshape(-1, 1), bench)
    active = port - bench
    te = float(np.std(active, ddof=1) * np.sqrt(TRADING_DAYS))
    info_ratio = float(active.mean() * TRADING_DAYS / te) if te > 0 else float("nan")

    stats = PerformanceStats(
        total_return=float(port_eq[-1] - 1.0),
        benchmark_total_return=float(bench_eq[-1] - 1.0),
        cagr=annual_growth,
        benchmark_cagr=cagr(bench_eq, years),
        ann_volatility=ann_vol,
        benchmark_ann_volatility=bench_vol,
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        max_drawdown=float(dd.depth),
        max_dd_peak=index[dd.peak_idx],
        max_dd_trough=index[dd.trough_idx],
        max_dd_recovery=recovery,
        max_dd_days=dd_days,
        portfolio_beta=float(b.beta[0]),
        tracking_error=te,
        information_ratio=info_ratio,
        years=years,
        rebalance=rebalance,
        turnover_annual=turnover,
        cost_bps=cost_bps,
    )
    return stats, port_eq, bench_eq
