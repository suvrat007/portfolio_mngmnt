"""Covariance estimators.

Kept apart from `engine` on purpose: the engine computes *kernels* (both
backends must agree bit for bit), whereas this module makes a *statistical
choice* about which estimate to feed the optimiser. Shrinkage sits on top of
whatever sample covariance the active backend produced.

Why it matters here: with N assets and T days the sample covariance estimates
N(N+1)/2 parameters, and mean-variance optimisation is famously good at loading
onto whichever of them is noisiest. That is why an unregularised max-Sharpe on
this app's default universe returns 100% of a single stock -- not a bug, just
what the estimator deserves.
"""

from __future__ import annotations

from enum import Enum

import numpy as np

__all__ = [
    "CovarianceEstimator",
    "condition_number",
    "estimate_covariance",
    "ledoit_wolf",
]


class CovarianceEstimator(str, Enum):
    SAMPLE = "sample"
    LEDOIT_WOLF = "ledoit_wolf"

    @property
    def label(self) -> str:
        return {"sample": "Sample", "ledoit_wolf": "Ledoit–Wolf"}[self.value]


def condition_number(cov: np.ndarray) -> float:
    """Ratio of largest to smallest eigenvalue. High means ill-conditioned,
    which is where optimiser weights become unstable."""
    eig = np.linalg.eigvalsh(np.asarray(cov, dtype=np.float64))
    lo = float(eig.min())
    hi = float(eig.max())
    return float(hi / lo) if lo > 1e-300 else float("inf")


def ledoit_wolf(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit–Wolf shrinkage toward a constant-correlation target.

    Returns ``(shrunk_covariance, delta)`` where delta in [0, 1] is the
    shrinkage intensity the data itself implies -- 0 means the sample estimate
    is trustworthy, 1 means discard it entirely for the structured target.

    Follows Ledoit & Wolf (2004), "Honey, I Shrunk the Sample Covariance
    Matrix". The target keeps each asset's own variance and replaces every
    pairwise correlation with the average one, which is the right structure for
    equities: individual variances are estimated reasonably well, pairwise
    correlations are not.

    The estimator is unit-agnostic; pass daily returns and annualise after, or
    the shrinkage intensity will be computed on a rescaled matrix (it is
    scale-equivariant, but keeping it on raw returns is the convention).
    """
    X = np.asarray(returns, dtype=np.float64)
    T, N = X.shape
    if T < 3 or N < 2:
        return np.cov(X, rowvar=False, ddof=1).reshape(N, N), 0.0

    # The derivation is in terms of the 1/T (biased) estimator throughout; the
    # result is converted back to the ddof=1 scale the rest of the app uses.
    Xc = X - X.mean(axis=0)
    S = (Xc.T @ Xc) / T

    var = np.diag(S).copy()
    std = np.sqrt(np.clip(var, 1e-300, None))
    outer_std = np.outer(std, std)

    # Average pairwise correlation, excluding the diagonal.
    r_bar = float((np.sum(S / outer_std) - N) / (N * (N - 1)))

    # Target: keep each asset's own variance, replace every correlation with
    # the average one. Individual variances are estimated tolerably; pairwise
    # correlations are what the sample gets badly wrong.
    F = r_bar * outer_std
    np.fill_diagonal(F, var)

    # pi -- summed asymptotic variances of the sample covariance entries.
    Xc2 = Xc ** 2
    pi_mat = (Xc2.T @ Xc2) / T - 2.0 * S * S + S ** 2
    pi = float(pi_mat.sum())

    # rho -- asymptotic covariance between the sample estimate and the target.
    # theta[i, j] = (1/T) sum_t y_ti^3 y_tj - s_ii * s_ij, diagonal excluded.
    term1 = ((Xc ** 3).T @ Xc) / T
    theta = term1 - var[:, None] * S
    np.fill_diagonal(theta, 0.0)

    scale = np.outer(1.0 / std, std)          # std_j / std_i
    rho = float(np.trace(pi_mat)) + r_bar * float(np.sum(scale * theta))

    # gamma -- how far the target sits from the sample estimate.
    gamma = float(((S - F) ** 2).sum())
    if gamma <= 0.0:
        return S * (T / (T - 1)), 0.0

    delta = float(min(1.0, max(0.0, ((pi - rho) / gamma) / T)))

    shrunk = delta * F + (1.0 - delta) * S
    return shrunk * (T / (T - 1)), delta


def estimate_covariance(returns: np.ndarray, sample_cov: np.ndarray,
                        method: CovarianceEstimator
                        ) -> tuple[np.ndarray, float]:
    """Dispatch. `sample_cov` comes from the active engine backend so the
    SAMPLE path stays bit-identical to whatever the kernels produced."""
    if method is CovarianceEstimator.LEDOIT_WOLF:
        return ledoit_wolf(returns)
    return np.asarray(sample_cov, dtype=np.float64), 0.0
