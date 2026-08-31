"""The maths: a trailing standard deviation, annualised.

One function, one result record. Everything it needs arrives as arguments --
it reads no globals and touches no Streamlit, so it can be called from a test
or a notebook exactly as the app calls it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ... import engine
from . import constants as C

__all__ = ["RollingVolatility", "compute"]


@dataclass(frozen=True)
class RollingVolatility:
    """Everything downstream needs about this statistic, computed once.

    Both series are annualised fractions (0.125 = 12.5%), indexed by session
    date, with the first `window - 1` entries NaN because a trailing window
    cannot exist before it has filled.
    """

    window: int                  # sessions actually used, after clamping
    portfolio: pd.Series         # (T,) annualised sigma
    benchmark: pd.Series         # (T,) annualised sigma
    mean: float                  # period average of `portfolio`, NaNs ignored

    @property
    def latest(self) -> float:
        """Most recent reading, or NaN if the window never filled."""
        values = self.portfolio.to_numpy()
        return float(values[-1]) if values.size else float("nan")


def compute(portfolio_returns: np.ndarray, benchmark_returns: np.ndarray,
            index: pd.DatetimeIndex, window: int) -> RollingVolatility:
    """Trailing volatility for the portfolio and its benchmark.

    `window` is clamped to the sample length: asking for a 120-day window on 60
    days of history is a user mistake, not a reason to fail the render. The
    clamped value is returned so every label reports what was actually used.
    """
    window = int(min(window, portfolio_returns.size))
    scale = np.sqrt(C.ANNUALISATION)

    portfolio = pd.Series(
        engine.rolling_std(portfolio_returns, window, C.DDOF) * scale,
        index=index, name=C.PORTFOLIO_NAME)
    benchmark = pd.Series(
        engine.rolling_std(benchmark_returns, window, C.DDOF) * scale,
        index=index, name="Benchmark")

    return RollingVolatility(
        window=window,
        portfolio=portfolio,
        benchmark=benchmark,
        # nanmean, not mean: the leading NaNs are structural, not missing data.
        mean=float(np.nanmean(portfolio.to_numpy())),
    )
