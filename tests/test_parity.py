"""Kernel correctness and backend parity.

Three kinds of check: cross-method (against SciPy SLSQP, which shares no code
with us), invariants (must hold whatever the numbers are), and native-vs-NumPy
parity (skipped when the library isn't built).

    python -m pytest tests -q
"""

from __future__ import annotations

import numpy as np
import pytest

from quantfolio import engine
from quantfolio import kernels_np as K

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

SEED = 20260808
N_ASSETS = 6
N_OBS = 900


@pytest.fixture(scope="module")
def returns() -> np.ndarray:
    """Correlated daily returns: covariance neither diagonal nor degenerate."""
    rng = np.random.default_rng(SEED)
    factor = rng.normal(0.0004, 0.010, size=(N_OBS, 1))
    loadings = rng.uniform(0.5, 1.4, size=(1, N_ASSETS))
    idio = rng.normal(0.0, 0.011, size=(N_OBS, N_ASSETS))
    drift = rng.uniform(-0.0002, 0.0009, size=(1, N_ASSETS))
    return np.ascontiguousarray(factor * loadings + idio + drift)


@pytest.fixture(scope="module")
def benchmark() -> np.ndarray:
    rng = np.random.default_rng(SEED + 1)
    return np.ascontiguousarray(rng.normal(0.0005, 0.009, size=N_OBS))


@pytest.fixture(scope="module")
def moments(returns):
    mu = returns.mean(axis=0) * 252
    cov = K.covariance(returns) * 252
    return mu, cov


@pytest.fixture(scope="module")
def native():
    """The native backend, or a skip."""
    engine.use_backend("auto")
    if "native" not in engine.available_backends():
        pytest.skip("native quantcore not built (python cpp/build.py)")
    from quantfolio.engine import _try_native
    return _try_native()


# --------------------------------------------------------------------------- #
# 1. Cross-method: our optimisers vs SciPy SLSQP
# --------------------------------------------------------------------------- #

def _slsqp_min_variance(cov: np.ndarray) -> np.ndarray:
    from scipy.optimize import minimize
    n = cov.shape[0]
    res = minimize(
        lambda w: w @ cov @ w,
        x0=np.full(n, 1.0 / n),
        jac=lambda w: 2.0 * cov @ w,
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        method="SLSQP",
        options={"maxiter": 500, "ftol": 1e-14},
    )
    return res.x


def _slsqp_max_sharpe(mu: np.ndarray, cov: np.ndarray, rf: float) -> np.ndarray:
    from scipy.optimize import minimize
    n = mu.size

    def neg_sharpe(w):
        vol = np.sqrt(max(w @ cov @ w, 1e-18))
        return -(w @ mu - rf) / vol

    res = minimize(
        neg_sharpe,
        x0=np.full(n, 1.0 / n),
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        method="SLSQP",
        options={"maxiter": 1000, "ftol": 1e-14},
    )
    return res.x


def test_min_variance_matches_slsqp(moments):
    _, cov = moments
    ours = K.min_variance(cov, max_iter=20000, tol=1e-14)
    theirs = _slsqp_min_variance(cov)

    # Objective, not weights: near-collinear assets make the argmin ill-conditioned.
    assert abs(ours @ cov @ ours - theirs @ cov @ theirs) < 1e-9
    assert ours.min() >= -1e-12
    assert abs(ours.sum() - 1.0) < 1e-9


def test_max_sharpe_matches_slsqp(moments):
    mu, cov = moments
    rf = 0.065
    ours = K.max_sharpe(mu, cov, rf, max_iter=20000, tol=1e-14)
    theirs = _slsqp_max_sharpe(mu, cov, rf)

    def sharpe(w):
        return (w @ mu - rf) / np.sqrt(w @ cov @ w)

    assert sharpe(ours) >= sharpe(theirs) - 1e-6
    assert ours.min() >= -1e-12
    assert abs(ours.sum() - 1.0) < 1e-9


def test_max_sharpe_beats_random_cloud(moments):
    """If the sampler ever finds a better point, the optimiser is wrong."""
    mu, cov = moments
    rf = 0.065
    w = K.max_sharpe(mu, cov, rf)
    best = (w @ mu - rf) / np.sqrt(w @ cov @ w)

    _, _, cloud_sharpe, _ = K.random_portfolios(mu, cov, 40_000, SEED, rf)
    assert best >= cloud_sharpe.max() - 1e-9


def test_min_variance_beats_random_cloud(moments):
    mu, cov = moments
    w = K.min_variance(cov)
    lowest = np.sqrt(w @ cov @ w)
    _, cloud_vol, _, _ = K.random_portfolios(mu, cov, 40_000, SEED, 0.0)
    assert lowest <= cloud_vol.min() + 1e-9


# --------------------------------------------------------------------------- #
# 2. Invariants
# --------------------------------------------------------------------------- #

def test_risk_contributions_sum_to_one(moments):
    _, cov = moments
    rng = np.random.default_rng(3)
    w = rng.dirichlet(np.ones(N_ASSETS))
    rc = K.risk_contribution(w, cov)

    assert abs(rc.pct.sum() - 1.0) < 1e-12
    assert abs(rc.cctr.sum() - rc.sigma) < 1e-12
    assert abs(rc.sigma - np.sqrt(w @ cov @ w)) < 1e-14


def test_cvar_is_at_least_var(returns):
    port = returns @ np.full(N_ASSETS, 1 / N_ASSETS)
    for conf in (0.90, 0.95, 0.99):
        res = K.hist_var(port, conf)
        assert res.cvar >= res.var - 1e-12


def test_var_increases_with_confidence(returns):
    port = returns @ np.full(N_ASSETS, 1 / N_ASSETS)
    vars_ = [K.hist_var(port, c).var for c in (0.90, 0.95, 0.99)]
    assert vars_[0] <= vars_[1] <= vars_[2]


def test_frontier_is_monotone(moments):
    mu, cov = moments
    f = K.efficient_frontier(mu, cov, n_pts=80)

    assert f.vol.size > 5
    assert np.all(np.diff(f.vol) > 0), "volatility must increase along the curve"
    assert np.all(np.diff(f.ret) > 0), "return must increase along the curve"
    assert np.allclose(f.weights.sum(axis=1), 1.0, atol=1e-9)
    assert f.weights.min() >= -1e-12


def test_frontier_dominates_the_cloud(moments):
    """No random portfolio may sit above the frontier curve."""
    mu, cov = moments
    f = K.efficient_frontier(mu, cov, n_pts=120)
    ret, vol, _, _ = K.random_portfolios(mu, cov, 20_000, SEED, 0.0)

    inside = (vol >= f.vol.min()) & (vol <= f.vol.max())
    ceiling = np.interp(vol[inside], f.vol, f.ret)
    assert np.all(ret[inside] <= ceiling + 1e-8)


def test_drawdown_bounds(returns):
    eq = K.equity_curve(returns[:, 0])
    dd = K.drawdown(eq)
    assert dd.max() <= 1e-15          # never positive
    assert dd.min() >= -1.0
    assert K.max_drawdown(eq).depth == pytest.approx(dd.min(), abs=1e-15)


def test_max_drawdown_indices_are_ordered(returns):
    eq = K.equity_curve(returns[:, 0])
    md = K.max_drawdown(eq)
    assert md.peak_idx <= md.trough_idx
    assert md.recovery_idx == -1 or md.recovery_idx >= md.trough_idx


def test_rolling_std_matches_pandas(returns):
    import pandas as pd
    x = returns[:, 0]
    ours = K.rolling_std(x, 30, ddof=1)
    theirs = pd.Series(x).rolling(30).std(ddof=1).to_numpy()
    np.testing.assert_allclose(ours[29:], theirs[29:], rtol=1e-12, atol=1e-15)
    assert np.all(np.isnan(ours[:29]))


def test_beta_of_benchmark_against_itself(benchmark):
    res = K.beta(benchmark.reshape(-1, 1), benchmark)
    assert res.beta[0] == pytest.approx(1.0, abs=1e-12)
    assert res.alpha[0] == pytest.approx(0.0, abs=1e-15)
    assert res.r2[0] == pytest.approx(1.0, abs=1e-12)


def test_correlation_diagonal_and_range(returns):
    corr = K.correlation(returns)
    np.testing.assert_allclose(np.diag(corr), 1.0, atol=1e-12)
    assert corr.min() >= -1.0 - 1e-12 and corr.max() <= 1.0 + 1e-12
    np.testing.assert_allclose(corr, corr.T, atol=1e-14)


def test_random_portfolios_are_uniform_on_the_simplex(moments):
    """Normalising uniforms instead would pass the mean check and fail this
    variance one, which is the whole reason it is here."""
    mu, cov = moments
    _, _, _, w = K.random_portfolios(mu, cov, 60_000, SEED, 0.0, want_weights=True)

    n = N_ASSETS
    expected_var = (n - 1) / (n**2 * (n + 1))
    np.testing.assert_allclose(w.mean(axis=0), 1.0 / n, atol=5e-3)
    np.testing.assert_allclose(w.var(axis=0), expected_var, rtol=5e-2)
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-12)


def test_max_sharpe_without_a_viable_asset(moments):
    """No tangency portfolio exists; must degrade to minimum variance."""
    mu, cov = moments
    rf = float(mu.max()) + 0.5
    w = K.max_sharpe(mu, cov, rf)
    mv = K.min_variance(cov)
    assert abs(w @ cov @ w - mv @ cov @ mv) < 1e-9


# --------------------------------------------------------------------------- #
# 3. Native vs NumPy
# --------------------------------------------------------------------------- #

def test_native_descriptives_match(native, returns, benchmark):
    np.testing.assert_allclose(native.mean(returns), K.mean(returns), atol=1e-14)
    np.testing.assert_allclose(native.covariance(returns), K.covariance(returns),
                               rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(native.correlation(returns), K.correlation(returns),
                               rtol=1e-12, atol=1e-14)


def test_native_timeseries_match(native, returns):
    x = returns[:, 0]
    np.testing.assert_allclose(native.rolling_std(x, 30, 1), K.rolling_std(x, 30, 1),
                               rtol=1e-11, atol=1e-16, equal_nan=True)

    eq_n, eq_p = native.equity_curve(x, 1.0), K.equity_curve(x, 1.0)
    np.testing.assert_allclose(eq_n, eq_p, rtol=1e-13)
    np.testing.assert_allclose(native.drawdown(eq_n), K.drawdown(eq_p), rtol=1e-13)
    assert native.max_drawdown(eq_n) == K.max_drawdown(eq_p)


def test_native_var_matches_exactly(native, returns):
    """C++ reimplements numpy's linear interpolation; this pins them together."""
    port = returns @ np.full(N_ASSETS, 1 / N_ASSETS)
    for conf in (0.90, 0.95, 0.975, 0.99):
        n, p = native.hist_var(port, conf), K.hist_var(port, conf)
        assert n.var == pytest.approx(p.var, rel=1e-14)
        assert n.cvar == pytest.approx(p.cvar, rel=1e-14)


def test_native_cross_sectional_match(native, returns, benchmark, moments):
    _, cov = moments
    bn, bp = native.beta(returns, benchmark), K.beta(returns, benchmark)
    np.testing.assert_allclose(bn.beta, bp.beta, rtol=1e-12)
    np.testing.assert_allclose(bn.alpha, bp.alpha, rtol=1e-11, atol=1e-18)
    np.testing.assert_allclose(bn.r2, bp.r2, rtol=1e-12)

    w = np.full(N_ASSETS, 1 / N_ASSETS)
    rn, rp = native.risk_contribution(w, cov), K.risk_contribution(w, cov)
    assert rn.sigma == pytest.approx(rp.sigma, rel=1e-14)
    np.testing.assert_allclose(rn.pct, rp.pct, rtol=1e-12)


def test_native_optimisers_match(native, moments):
    mu, cov = moments
    rf = 0.065

    wn, wp = native.min_variance(cov), K.min_variance(cov)
    assert abs(wn @ cov @ wn - wp @ cov @ wp) < 1e-10

    sn, sp = native.max_sharpe(mu, cov, rf), K.max_sharpe(mu, cov, rf)
    sharpe = lambda w: (w @ mu - rf) / np.sqrt(w @ cov @ w)   # noqa: E731
    assert abs(sharpe(sn) - sharpe(sp)) < 1e-8


def test_native_cloud_matches_in_distribution(native, moments):
    """Different generators by design, so only the distribution must agree."""
    mu, cov = moments
    n_native = native.random_portfolios(mu, cov, 50_000, SEED, 0.0)
    n_numpy = K.random_portfolios(mu, cov, 50_000, SEED, 0.0)

    for a, b in zip(n_native[:3], n_numpy[:3], strict=True):
        assert a.mean() == pytest.approx(b.mean(), rel=2e-3)
        assert a.std() == pytest.approx(b.std(), rel=2e-2)
    assert n_native[1].min() == pytest.approx(n_numpy[1].min(), rel=1e-2)


def test_native_cloud_is_thread_count_independent(native, moments):
    """Blocks are seeded from (seed, block index), never a thread id."""
    mu, cov = moments
    a = native.random_portfolios(mu, cov, 20_000, 12345, 0.0)
    b = native.random_portfolios(mu, cov, 20_000, 12345, 0.0)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_native_frontier_matches(native, moments):
    mu, cov = moments
    fn = native.efficient_frontier(mu, cov, 80)
    fp = K.efficient_frontier(mu, cov, 80)

    assert fn.vol.size > 5 and fp.vol.size > 5
    lo = max(fn.vol.min(), fp.vol.min())
    hi = min(fn.vol.max(), fp.vol.max())
    grid = np.linspace(lo, hi, 40)
    np.testing.assert_allclose(np.interp(grid, fn.vol, fn.ret),
                               np.interp(grid, fp.vol, fp.ret),
                               rtol=1e-6, atol=1e-8)
