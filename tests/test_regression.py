"""Golden-value regression tests.

The invariant tests prove the maths is self-consistent; they do not prove it is
*unchanged*. A refactor that moves Sharpe from 1.20 to 1.14 passes every one of
them. These pin actual numbers on a fixed synthetic fixture, so a change in any
metric has to be deliberate.

If one of these fails, either you changed a definition on purpose -- in which
case update the constant in the same commit and say why -- or you broke
something.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from quantfolio.analytics import RebalanceMode, _portfolio_path, compute
from quantfolio.data.types import MarketData, Vintage

SEED = 20260808
N_ASSETS = 4
N_OBS = 760


@pytest.fixture(scope="module")
def market() -> MarketData:
    """A deterministic market. Never touches the network."""
    rng = np.random.default_rng(SEED)
    idx = pd.bdate_range("2023-01-02", periods=N_OBS, name="session_date")

    factor = rng.normal(0.0004, 0.009, size=(N_OBS, 1))
    loadings = rng.uniform(0.6, 1.3, size=(1, N_ASSETS))
    idio = rng.normal(0.0, 0.010, size=(N_OBS, N_ASSETS))
    asset_ret = factor * loadings + idio

    cols = [f"A{i}.NS" for i in range(N_ASSETS)]
    prices = pd.DataFrame(100 * np.cumprod(1 + asset_ret, axis=0),
                          index=idx, columns=cols)
    bench = pd.Series(100 * np.cumprod(1 + factor.ravel()), index=idx)

    returns = prices.pct_change().dropna()
    return MarketData(
        prices=prices,
        prices_traded=prices,
        returns=returns,
        benchmark_prices=bench,
        benchmark_returns=bench.pct_change().reindex(returns.index),
        benchmark_label="Synthetic",
        benchmark_symbol="^SYN",
        vintage=Vintage(as_of=dt.date(2026, 1, 1),
                        fetched_at=dt.datetime(2026, 1, 1),
                        sources=("test",)),
    )


@pytest.fixture(scope="module")
def analytics(market):
    w = np.full(N_ASSETS, 1.0 / N_ASSETS)
    return compute(market, w, risk_free=0.065, var_confidence=0.95,
                   rolling_window=30, n_portfolios=4000, seed=SEED,
                   rebalance=RebalanceMode.BUY_HOLD, cost_bps=0.0)


# --------------------------------------------------------------------------- #
# Pinned values
# --------------------------------------------------------------------------- #

GOLDEN_PERFORMANCE = {
    "total_return":     0.5986259,
    "cagr":             0.1685497,
    "ann_volatility":   0.1777110,
    "sharpe":           0.6110624,
    "sortino":          0.8890264,
    "calmar":           1.4990215,
    "max_drawdown":    -0.1124398,
    "portfolio_beta":   1.1046298,
    "tracking_error":   0.0840173,
}

GOLDEN_RISK = {
    "var_daily":     0.0177806,
    "cvar_daily":    0.0219022,
    "var_monthly":   0.0509338,
    "cvar_monthly":  0.0632986,
}


@pytest.mark.parametrize("field,expected", sorted(GOLDEN_PERFORMANCE.items()))
def test_performance_is_unchanged(analytics, field, expected):
    actual = getattr(analytics.performance, field)
    assert actual == pytest.approx(expected, abs=1e-6), (
        f"{field} moved from {expected} to {actual}")


@pytest.mark.parametrize("field,expected", sorted(GOLDEN_RISK.items()))
def test_risk_is_unchanged(analytics, field, expected):
    actual = getattr(analytics.risk, field)
    assert actual == pytest.approx(expected, abs=1e-6), (
        f"{field} moved from {expected} to {actual}")


def test_holdings_frame_is_unchanged(analytics):
    frame = analytics.holdings.frame
    assert list(frame["Holding"]) == ["A0", "A1", "A2", "A3"]
    np.testing.assert_allclose(frame["Risk share"].to_numpy(),
                               [0.2777920, 0.2499056, 0.1987771, 0.2735253],
                               atol=1e-6)
    np.testing.assert_allclose(frame["Beta"].to_numpy(),
                               [1.2741669, 1.0612721, 0.8297897, 1.2094992],
                               atol=1e-6)
    assert frame["Risk share"].sum() == pytest.approx(1.0, abs=1e-12)


def test_frontier_optima_are_unchanged(analytics):
    f = analytics.frontier
    vol, ret, sharpe = f.max_sharpe
    assert (vol, ret, sharpe) == pytest.approx(
        (0.1993002, 0.2513259, 0.9349007), abs=1e-6)

    vol, ret, sharpe = f.min_vol
    assert (vol, ret, sharpe) == pytest.approx(
        (0.1688902, 0.1398784, 0.4433552), abs=1e-6)


# --------------------------------------------------------------------------- #
# Rebalancing
# --------------------------------------------------------------------------- #

def test_daily_rebalance_equals_the_matrix_product(market):
    """`R @ w` is the daily-rebalanced case. The drifting loop must reproduce
    it exactly, or the two definitions have diverged."""
    R = market.returns_matrix()
    w = np.full(N_ASSETS, 1.0 / N_ASSETS)
    path, _ = _portfolio_path(R, w, market.returns.index,
                              RebalanceMode.DAILY, 0.0)
    np.testing.assert_allclose(path, R @ w, rtol=1e-12, atol=1e-15)


def test_buy_and_hold_differs_from_daily(market):
    """The gap this whole feature exists to expose."""
    R = market.returns_matrix()
    w = np.full(N_ASSETS, 1.0 / N_ASSETS)
    bh, t_bh = _portfolio_path(R, w, market.returns.index,
                               RebalanceMode.BUY_HOLD, 0.0)
    daily, t_daily = _portfolio_path(R, w, market.returns.index,
                                     RebalanceMode.DAILY, 0.0)

    assert t_bh == 0.0
    assert t_daily > 1.0                      # >100% turnover a year
    assert abs(np.prod(1 + bh) - np.prod(1 + daily)) > 1e-4


def test_costs_only_reduce_return(market):
    R = market.returns_matrix()
    w = np.full(N_ASSETS, 1.0 / N_ASSETS)
    for mode in (RebalanceMode.MONTHLY, RebalanceMode.QUARTERLY,
                 RebalanceMode.DAILY):
        free, _ = _portfolio_path(R, w, market.returns.index, mode, 0.0)
        costed, _ = _portfolio_path(R, w, market.returns.index, mode, 15.0)
        assert np.prod(1 + costed) < np.prod(1 + free)


def test_turnover_ordering_is_sane(market):
    """Trade more often, turn over more."""
    R = market.returns_matrix()
    w = np.full(N_ASSETS, 1.0 / N_ASSETS)
    turnovers = {
        mode: _portfolio_path(R, w, market.returns.index, mode, 0.0)[1]
        for mode in RebalanceMode
    }
    assert (turnovers[RebalanceMode.BUY_HOLD]
            < turnovers[RebalanceMode.QUARTERLY]
            < turnovers[RebalanceMode.MONTHLY]
            < turnovers[RebalanceMode.DAILY])


def test_buy_and_hold_matches_a_direct_computation(market):
    """Independent check: buy-and-hold is just the weighted sum of each
    asset's own growth path."""
    R = market.returns_matrix()
    w = np.full(N_ASSETS, 1.0 / N_ASSETS)
    path, _ = _portfolio_path(R, w, market.returns.index,
                              RebalanceMode.BUY_HOLD, 0.0)

    direct = (np.cumprod(1 + R, axis=0) @ w)[-1] - 1.0
    assert np.prod(1 + path) - 1.0 == pytest.approx(direct, abs=1e-12)
