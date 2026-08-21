"""Covariance estimation and constrained optimisation.

The shrinkage tests check properties *and* the thing shrinkage is actually for:
lower realised out-of-sample variance when there is little data per asset. The
constraint tests pin our capped optimisers against SciPy's SLSQP, which shares
no code with them.
"""

from __future__ import annotations

import numpy as np
import pytest

from quantfolio import kernels_np as K
from quantfolio.estimators import (
    CovarianceEstimator,
    condition_number,
    estimate_covariance,
    ledoit_wolf,
)


def simulate(T: int, N: int, seed: int) -> np.ndarray:
    """One common factor with heterogeneous loadings and idiosyncratic vols,
    so the constant-correlation target is close but not correct."""
    rng = np.random.default_rng(seed)
    factor = rng.normal(0.0, 0.010, (T, 1))
    loadings = rng.uniform(0.3, 1.8, (1, N))
    idio = rng.normal(0.0, 1.0, (T, N)) * rng.uniform(0.004, 0.020, (1, N))
    return factor * loadings + idio


# --------------------------------------------------------------------------- #
# Ledoit-Wolf properties
# --------------------------------------------------------------------------- #

def test_shrinkage_intensity_is_a_proportion():
    for seed in range(6):
        _, delta = ledoit_wolf(simulate(200, 15, seed))
        assert 0.0 <= delta <= 1.0


def test_shrunk_matrix_is_a_valid_covariance():
    cov, _ = ledoit_wolf(simulate(120, 25, 1))
    assert np.allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > 0.0     # positive definite


def test_shrinkage_falls_as_data_grows():
    """More observations, less need for the structured target."""
    deltas = [ledoit_wolf(simulate(T, 10, 3))[1]
              for T in (60, 250, 1000, 5000)]
    assert deltas[-1] < deltas[0]
    assert deltas[-1] < 0.10


def test_shrinkage_preserves_individual_variances():
    """The constant-correlation target keeps each asset's own variance and
    only replaces the correlations."""
    R = simulate(300, 12, 4)
    sample = K.covariance(R)
    shrunk, delta = ledoit_wolf(R)
    assert delta > 0.0
    np.testing.assert_allclose(np.diag(shrunk), np.diag(sample), rtol=1e-10)


def test_shrinkage_improves_conditioning():
    R = simulate(80, 40, 5)
    assert condition_number(ledoit_wolf(R)[0]) < condition_number(K.covariance(R))


def test_sample_path_is_untouched():
    """The SAMPLE estimator must return exactly what the engine produced --
    that is what keeps backend parity meaningful."""
    R = simulate(200, 8, 6)
    sample = K.covariance(R)
    out, delta = estimate_covariance(R, sample, CovarianceEstimator.SAMPLE)
    assert delta == 0.0
    np.testing.assert_array_equal(out, sample)


def test_shrinkage_lowers_out_of_sample_variance_when_data_is_thin():
    """The claim shrinkage actually makes: estimate on one window, measure
    realised volatility on the next. Only asserted in the regime where the
    theory says it should hold (T/N around 1.5); at T/N = 12 the difference is
    noise, which is why the app does not enable it by default."""
    sample_vol, shrunk_vol = [], []
    for trial in range(40):
        R = simulate(310, 40, 4000 + trial)
        train, test = R[:60], R[60:]
        w_s = K.min_variance(K.covariance(train))
        w_l = K.min_variance(ledoit_wolf(train)[0])
        sample_vol.append(np.std(test @ w_s, ddof=1))
        shrunk_vol.append(np.std(test @ w_l, ddof=1))

    improvement = (np.mean(sample_vol) - np.mean(shrunk_vol)) / np.mean(sample_vol)
    assert improvement > 0.005, f"expected >0.5% improvement, got {improvement:.3%}"


def test_shrinkage_is_negligible_when_data_is_plentiful():
    """The honest counterpart: with a long window and few holdings it barely
    moves, and the UI should not pretend otherwise."""
    R = simulate(2000, 5, 77)
    sample = K.covariance(R)
    shrunk, delta = ledoit_wolf(R)
    assert delta < 0.10
    np.testing.assert_allclose(shrunk, sample, rtol=0.12, atol=1e-9)


# --------------------------------------------------------------------------- #
# Capped simplex projection
# --------------------------------------------------------------------------- #

def test_capped_projection_respects_its_set():
    rng = np.random.default_rng(9)
    for _ in range(30):
        n = int(rng.integers(4, 20))
        cap = float(rng.uniform(1.0 / n + 0.01, 0.9))
        w = K._project_capped_simplex(rng.normal(size=n), cap)
        assert w.min() >= -1e-12
        assert w.max() <= cap + 1e-9
        assert abs(w.sum() - 1.0) < 1e-9


def test_capped_projection_matches_plain_projection_when_slack():
    v = np.array([0.5, 0.2, 0.2, 0.1])
    np.testing.assert_allclose(K._project_capped_simplex(v, 1.0),
                               K._project_simplex(v), atol=1e-12)


def test_infeasible_cap_falls_back_to_equal_weight():
    """cap * N < 1 describes an empty set; diverging would be worse."""
    w = K._project_capped_simplex(np.array([1.0, 0.0, 0.0, 0.0]), 0.1)
    np.testing.assert_allclose(w, np.full(4, 0.25))


# --------------------------------------------------------------------------- #
# Constrained optimisers vs SLSQP
# --------------------------------------------------------------------------- #

def _slsqp_min_variance(cov, cap):
    from scipy.optimize import minimize
    n = cov.shape[0]
    res = minimize(lambda w: w @ cov @ w, np.full(n, 1.0 / n),
                   jac=lambda w: 2.0 * cov @ w, bounds=[(0.0, cap)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                   method="SLSQP", options={"maxiter": 800, "ftol": 1e-16})
    return res.x


def _slsqp_max_sharpe(mu, cov, rf, cap):
    from scipy.optimize import minimize
    n = mu.size

    def neg(w):
        return -(w @ mu - rf) / np.sqrt(max(w @ cov @ w, 1e-18))

    best = None
    for x0 in (np.full(n, 1.0 / n), np.clip(np.maximum(mu - rf, 0.0), 0.0, cap)):
        x0 = x0 / x0.sum() if x0.sum() > 0 else np.full(n, 1.0 / n)
        res = minimize(neg, x0, bounds=[(0.0, cap)] * n,
                       constraints=[{"type": "eq",
                                     "fun": lambda w: w.sum() - 1.0}],
                       method="SLSQP", options={"maxiter": 1000, "ftol": 1e-14})
        if best is None or res.fun < best.fun:
            best = res
    return best.x


@pytest.mark.parametrize("cap", [0.15, 0.25, 0.50])
def test_capped_min_variance_matches_slsqp(cap):
    R = simulate(400, 12, 21)
    cov = K.covariance(R) * 252
    ours = K.min_variance(cov, max_weight=cap)
    theirs = _slsqp_min_variance(cov, cap)

    assert ours.max() <= cap + 1e-9
    assert abs(ours.sum() - 1.0) < 1e-9
    assert ours @ cov @ ours <= theirs @ cov @ theirs + 1e-10


@pytest.mark.parametrize("seed,cap", [(31, 0.15), (32, 0.20), (33, 0.35)])
def test_capped_max_sharpe_matches_slsqp(seed, cap):
    R = simulate(400, 12, seed)
    mu = R.mean(axis=0) * 252
    cov = K.covariance(R) * 252
    rf = 0.065

    ours = K.max_sharpe(mu, cov, rf, max_weight=cap)
    theirs = _slsqp_max_sharpe(mu, cov, rf, cap)

    def sharpe(w):
        return (w @ mu - rf) / np.sqrt(w @ cov @ w)

    assert ours.max() <= cap + 1e-9
    assert abs(ours.sum() - 1.0) < 1e-9
    assert sharpe(ours) >= sharpe(theirs) - 1e-6


def test_cap_actually_binds():
    """Without a cap this universe concentrates; with one it cannot."""
    R = simulate(400, 12, 41)
    mu = R.mean(axis=0) * 252
    cov = K.covariance(R) * 252

    uncapped = K.max_sharpe(mu, cov, 0.065)
    capped = K.max_sharpe(mu, cov, 0.065, max_weight=0.15)

    assert uncapped.max() > 0.15
    assert capped.max() <= 0.15 + 1e-9
    assert int((capped > 0.01).sum()) > int((uncapped > 0.01).sum())


def test_capping_cannot_improve_sharpe():
    """A constraint can only cost you; this catches a projection that
    accidentally leaves the feasible set."""
    R = simulate(400, 10, 51)
    mu = R.mean(axis=0) * 252
    cov = K.covariance(R) * 252
    rf = 0.065

    def sharpe(w):
        return (w @ mu - rf) / np.sqrt(w @ cov @ w)

    free = sharpe(K.max_sharpe(mu, cov, rf))
    for cap in (0.5, 0.3, 0.2):
        assert sharpe(K.max_sharpe(mu, cov, rf, max_weight=cap)) <= free + 1e-9
