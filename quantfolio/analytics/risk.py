"""Tail risk: VaR, CVaR, the drawdown curve and rolling volatility.

Monthly VaR uses overlapping 21-session windows rather than ~36 non-overlapping
calendar months -- far more observations in the tail, which is the part being
estimated. The cost is autocorrelated samples, which matters for a confidence
interval and not for the point estimate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import engine
from ..config import MONTH_DAYS
from ..features.rolling_volatility import compute as compute_rolling_volatility
from .helpers import overlapping_period_returns
from .types import RiskStats

__all__ = ["compute_risk"]


def compute_risk(port: np.ndarray, bench: np.ndarray, port_eq: np.ndarray,
          index: pd.DatetimeIndex, confidence: float, window: int) -> RiskStats:
    daily = engine.hist_var(port, confidence)
    bench_daily = engine.hist_var(bench, confidence)

    monthly = overlapping_period_returns(port, MONTH_DAYS)
    if monthly.size:
        m = engine.hist_var(monthly, confidence)
        var_m, cvar_m = m.var, m.cvar
        tail_m = int((monthly <= -var_m).sum())
    else:
        var_m = cvar_m = float("nan")
        tail_m = 0
    tail_d = int((port <= -daily.var).sum())

    rolling = compute_rolling_volatility(port, bench, index, window)

    return RiskStats(
        confidence=confidence,
        var_daily=daily.var,
        cvar_daily=daily.cvar,
        var_monthly=var_m,
        cvar_monthly=cvar_m,
        var_daily_benchmark=bench_daily.var,
        rolling=rolling,
        drawdown=pd.Series(engine.drawdown(port_eq), index=index),
        monthly_returns=pd.Series(monthly),
        tail_count_daily=tail_d,
        tail_count_monthly=tail_m,
        n_observations=int(port.size),
    )
