"""Per-holding attribution: correlation, Euler risk shares, beta.

The number that makes this section worth having is `Risk / weight` -- how much
more (or less) risk a name carries than its share of capital.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import engine
from ..config import TRADING_DAYS
from ..estimators import CovarianceEstimator, condition_number
from .types import HoldingStats

__all__ = ["compute_holdings"]


def compute_holdings(R: np.ndarray, bench: np.ndarray, weights: np.ndarray,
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
