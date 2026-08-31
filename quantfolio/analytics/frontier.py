"""The mean-variance opportunity set: cloud, solved frontier, three optima.

The Monte-Carlo cloud stays uncapped even when the optima are constrained: it
is the unconstrained opportunity set, and clipping it would quietly redraw the
picture the optima are being compared against.
"""

from __future__ import annotations

import numpy as np

from .. import engine
from .types import FrontierResult

__all__ = ["compute_frontier"]


def compute_frontier(mu: np.ndarray, ann_cov: np.ndarray, weights: np.ndarray,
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
