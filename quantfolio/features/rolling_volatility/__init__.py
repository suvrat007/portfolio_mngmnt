"""Rolling volatility: trailing standard deviation of returns, annualised.

Public surface is deliberately small -- the result record, the calculation, the
figure, and the two Streamlit entry points. Everything else is internal.

    from quantfolio.features import rolling_volatility as rvol

    result = rvol.compute(port, bench, index, window=30)
    chart  = rvol.build_chart(result, "Nifty 50")
"""

from __future__ import annotations

from . import constants
from .chart import build as build_chart
from .compute import RollingVolatility, compute
from .panel import card_title, render, window_control

__all__ = [
    "RollingVolatility",
    "build_chart",
    "card_title",
    "compute",
    "constants",
    "render",
    "window_control",
]
