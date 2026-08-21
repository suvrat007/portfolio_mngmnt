"""Turns a MarketData bundle plus weights into every number the dashboard shows.

Conventions (see README for the reasoning): returns are simple daily; volatility
is daily sigma x sqrt(252); the annualised-return tile is CAGR; Sharpe and
Sortino come from daily excess returns, not from CAGR; the frontier uses
classical mean-variance units (mu x 252, Sigma x 252); monthly VaR uses
overlapping 21-day windows.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

from . import engine
from .config import MONTH_DAYS, TRADING_DAYS
from .data import MarketData
from .estimators import CovarianceEstimator, condition_number, estimate_covariance

__all__ = [
    "Analytics",
    "CovarianceEstimator",
    "FrontierResult",
    "HoldingStats",
    "PerformanceStats",
    "RebalanceMode",
    "RiskStats",
    "compute",
]


class RebalanceMode(str, Enum):
    """How the book is maintained between the start and end of the window.

    This is not a detail. `R @ w` -- the obvious way to build a portfolio
    return series, and what this app did originally -- assumes you trade back
    to target weights EVERY day. On a 3-year equal-weight book of five NSE
    large caps that assumption is worth 1.55 points of total return against
    buy-and-hold, and implies ~3,400% annual one-way turnover, which at 15 bps
    would cost about 5 points a year that the model was not charging.

    So it is a user-facing choice with a stated cost, defaulting to the one
    that assumes least: buy and hold.
    """

    BUY_HOLD = "buy_hold"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    DAILY = "daily"

    @property
    def label(self) -> str:
        return {
            RebalanceMode.BUY_HOLD: "Buy & hold",
            RebalanceMode.MONTHLY: "Monthly",
            RebalanceMode.QUARTERLY: "Quarterly",
            RebalanceMode.DAILY: "Daily",
        }[self]


# --------------------------------------------------------------------------- #
# Result records
# --------------------------------------------------------------------------- #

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
    rolling_window: int
    rolling_vol: pd.Series
    rolling_vol_benchmark: pd.Series
    rolling_vol_mean: float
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


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _daily_rf(annual_rf: float) -> float:
    """Compound, not divide: (1+rf)^(1/252)-1."""
    return (1.0 + annual_rf) ** (1.0 / TRADING_DAYS) - 1.0


def _cagr(equity: np.ndarray, years: float) -> float:
    if years <= 0 or equity.size == 0 or equity[-1] <= 0:
        return float("nan")
    return float(equity[-1] ** (1.0 / years) - 1.0)


def _rebalance_flags(index: pd.DatetimeIndex,
                     mode: RebalanceMode) -> np.ndarray:
    """Sessions on which the book is traded back to target weights."""
    flags = np.zeros(len(index), dtype=bool)
    if mode is RebalanceMode.BUY_HOLD:
        return flags
    if mode is RebalanceMode.DAILY:
        flags[:] = True
        return flags

    period = index.to_period("M" if mode is RebalanceMode.MONTHLY else "Q")
    # First session of each new period, skipping t=0 (already at target).
    flags[1:] = period[1:] != period[:-1]
    return flags


def _portfolio_path(R: np.ndarray, w: np.ndarray, index: pd.DatetimeIndex,
                    mode: RebalanceMode,
                    cost_bps: float) -> tuple[np.ndarray, float]:
    """Portfolio return series under an explicit rebalancing policy.

    Returns ``(daily_returns, annualised_one_way_turnover)``. Holdings drift
    with their own returns between rebalance dates; on a rebalance the book is
    traded back to `w` and the cost is charged against that day's return.
    """
    T = R.shape[0]
    # No fast path for the daily case: `R @ w` is equivalent (a parity test
    # pins that) but reports no turnover, and turnover is precisely the number
    # that makes the daily assumption visible. A few ms is worth it.
    flags = _rebalance_flags(index, mode)
    value = w.astype(float).copy()          # starts at target, sums to 1
    out = np.empty(T)
    turnover_total = 0.0

    for t in range(T):
        start_total = value.sum()
        value = value * (1.0 + R[t])
        end_total = value.sum()
        ret = end_total / start_total - 1.0 if start_total > 0 else 0.0

        if flags[t] and end_total > 0.0:
            target = w * end_total
            turnover = float(np.abs(target - value).sum() / end_total)
            turnover_total += turnover
            cost = turnover * cost_bps / 1e4
            ret = (1.0 + ret) * (1.0 - cost) - 1.0
            end_total *= (1.0 - cost)
            value = w * end_total

        out[t] = ret

    years = max(T / TRADING_DAYS, 1e-9)
    return out, turnover_total / years


def _overlapping_period_returns(returns: np.ndarray, window: int) -> np.ndarray:
    """Compounded `window`-day returns, in log space: O(T), no drift."""
    if returns.size <= window:
        return np.empty(0)
    log_cum = np.concatenate(([0.0], np.cumsum(np.log1p(returns))))
    return np.expm1(log_cum[window:] - log_cum[:-window])


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #

def _performance(port: np.ndarray, bench: np.ndarray, index: pd.DatetimeIndex,
                 risk_free: float, rebalance: RebalanceMode, turnover: float,
                 cost_bps: float) -> tuple[PerformanceStats, np.ndarray, np.ndarray]:
    port_eq = engine.equity_curve(port, 1.0)
    bench_eq = engine.equity_curve(bench, 1.0)

    n = port.size
    years = n / TRADING_DAYS
    rf_d = _daily_rf(risk_free)
    excess = port - rf_d

    ann_vol = float(np.std(port, ddof=1) * np.sqrt(TRADING_DAYS))
    bench_vol = float(np.std(bench, ddof=1) * np.sqrt(TRADING_DAYS))

    ex_sd = float(np.std(excess, ddof=1))
    sharpe = float(excess.mean() / ex_sd * np.sqrt(TRADING_DAYS)) if ex_sd > 0 else float("nan")

    dsd = engine.downside_deviation(port, rf_d)
    sortino = (float(excess.mean() * TRADING_DAYS / (dsd * np.sqrt(TRADING_DAYS)))
               if dsd > 0 else float("nan"))

    dd = engine.max_drawdown(port_eq)
    cagr = _cagr(port_eq, years)
    calmar = float(cagr / abs(dd.depth)) if dd.depth < 0 else float("nan")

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
        cagr=cagr,
        benchmark_cagr=_cagr(bench_eq, years),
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


def _risk(port: np.ndarray, bench: np.ndarray, port_eq: np.ndarray,
          index: pd.DatetimeIndex, confidence: float, window: int) -> RiskStats:
    daily = engine.hist_var(port, confidence)
    bench_daily = engine.hist_var(bench, confidence)

    monthly = _overlapping_period_returns(port, MONTH_DAYS)
    if monthly.size:
        m = engine.hist_var(monthly, confidence)
        var_m, cvar_m = m.var, m.cvar
        tail_m = int((monthly <= -var_m).sum())
    else:
        var_m = cvar_m = float("nan")
        tail_m = 0
    tail_d = int((port <= -daily.var).sum())

    window = int(min(window, port.size))
    scale = np.sqrt(TRADING_DAYS)
    roll = pd.Series(engine.rolling_std(port, window, 1) * scale, index=index)
    roll_b = pd.Series(engine.rolling_std(bench, window, 1) * scale, index=index)

    return RiskStats(
        confidence=confidence,
        var_daily=daily.var,
        cvar_daily=daily.cvar,
        var_monthly=var_m,
        cvar_monthly=cvar_m,
        var_daily_benchmark=bench_daily.var,
        rolling_window=window,
        rolling_vol=roll,
        rolling_vol_benchmark=roll_b,
        rolling_vol_mean=float(np.nanmean(roll.to_numpy())),
        drawdown=pd.Series(engine.drawdown(port_eq), index=index),
        monthly_returns=pd.Series(monthly),
        tail_count_daily=tail_d,
        tail_count_monthly=tail_m,
        n_observations=int(port.size),
    )


def _holdings(R: np.ndarray, bench: np.ndarray, weights: np.ndarray,
              labels: list[str], ann_cov: np.ndarray,
              estimator: CovarianceEstimator, shrinkage: float) -> HoldingStats:
    corr = engine.correlation(R)
    b = engine.beta(R, bench)
    rc = engine.risk_contribution(weights, ann_cov)

    ann_vol = np.sqrt(np.clip(np.diag(ann_cov), 0.0, None))
    ann_ret = R.mean(axis=0) * TRADING_DAYS

    frame = pd.DataFrame({
        "Holding": labels,
        "Weight": weights,
        "Risk share": rc.pct,
        "Beta": b.beta,
        "Alpha": b.alpha * TRADING_DAYS,
        "R2": b.r2,
        "Ann. return": ann_ret,
        "Ann. volatility": ann_vol,
        "MCTR": rc.mctr,
        "CCTR": rc.cctr,
    })
    # Concentration read: risk carried per unit of capital.
    frame["Risk / weight"] = np.where(
        frame["Weight"] > 1e-12, frame["Risk share"] / frame["Weight"], np.nan)

    T, N = R.shape
    return HoldingStats(
        frame=frame,
        correlation=pd.DataFrame(corr, index=labels, columns=labels),
        portfolio_sigma=rc.sigma,
        estimator=estimator,
        shrinkage=shrinkage,
        condition_number=condition_number(ann_cov),
        obs_per_asset=T / max(N, 1),
    )


def _frontier(mu: np.ndarray, ann_cov: np.ndarray, weights: np.ndarray,
              risk_free: float, n_portfolios: int, seed: int,
              curve_points: int, max_weight: float) -> FrontierResult:
    cloud_r, cloud_v, cloud_s, _ = engine.random_portfolios(
        mu, ann_cov, n_portfolios, seed, risk_free, want_weights=False)

    tangency_defined = bool(np.any(mu - risk_free > 0.0))

    # The cap only binds the solved optima. The Monte-Carlo cloud stays
    # uncapped: it is the unconstrained opportunity set, and clipping it would
    # quietly redraw the picture the optima are being compared against.
    kwargs = {"max_weight": max_weight} if max_weight < 1.0 else {}
    w_ms = engine.max_sharpe(mu, ann_cov, risk_free, **kwargs)
    w_mv = engine.min_variance(ann_cov, **kwargs)

    def point(w: np.ndarray) -> tuple[float, float, float]:
        r = float(w @ mu)
        v = float(np.sqrt(max(float(w @ ann_cov @ w), 0.0)))
        s = float((r - risk_free) / v) if v > 0 else float("nan")
        return v, r, s

    curve = engine.efficient_frontier(mu, ann_cov, curve_points)

    return FrontierResult(
        cloud_return=cloud_r,
        cloud_volatility=cloud_v,
        cloud_sharpe=cloud_s,
        curve_return=curve.ret,
        curve_volatility=curve.vol,
        current=point(weights),
        max_sharpe=point(w_ms),
        min_vol=point(w_mv),
        max_sharpe_weights=w_ms,
        min_vol_weights=w_mv,
        n_portfolios=n_portfolios,
        seed=seed,
        tangency_defined=tangency_defined,
        max_weight=max_weight,
    )


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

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

    port, turnover = _portfolio_path(R, w, index, rebalance, cost_bps)

    perf, port_eq, bench_eq = _performance(port, bench, index, risk_free,
                                           rebalance, turnover, cost_bps)
    risk = _risk(port, bench, port_eq, index, var_confidence, rolling_window)

    # The engine computes the sample covariance; the estimator layer decides
    # whether to shrink it. Keeping those apart means both backends still agree
    # bit for bit on the kernel, and the statistical choice stays visible.
    sample_cov = engine.covariance(R)
    daily_cov, shrinkage = estimate_covariance(R, sample_cov, cov_estimator)
    ann_cov = daily_cov * TRADING_DAYS
    mu = R.mean(axis=0) * TRADING_DAYS

    holdings = _holdings(R, bench, w, labels, ann_cov, cov_estimator, shrinkage)
    frontier = _frontier(mu, ann_cov, w, risk_free, n_portfolios, seed,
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
