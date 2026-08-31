"""The figure: two lines and a period-average reference, plus its table twin.

Takes a `RollingVolatility` and returns a `Chart`. It does no maths -- if a
number is not already on the result record, it does not belong on the chart.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from ...viz import Chart, base_layout, style_axes
from . import constants as C
from .compute import RollingVolatility

__all__ = ["build"]

#: Percentage points, for display only. The result record stays in fractions.
_AS_PERCENT = 100.0


def build(result: RollingVolatility, benchmark_label: str) -> Chart:
    """Portfolio against its benchmark on one axis -- same unit, same scale."""
    portfolio = result.portfolio * _AS_PERCENT
    benchmark = result.benchmark * _AS_PERCENT
    mean = result.mean * _AS_PERCENT

    fig = go.Figure(layout=base_layout(C.CHART_HEIGHT, legend=True))

    # Benchmark first so the portfolio draws over it where they overlap.
    fig.add_trace(go.Scatter(
        x=benchmark.index, y=benchmark.to_numpy(), name=benchmark_label,
        mode="lines",
        line=dict(color=C.BENCHMARK_COLOUR, width=C.BENCHMARK_WIDTH),
        hovertemplate=C.HOVER_TEMPLATE.format(name=benchmark_label),
    ))
    fig.add_trace(go.Scatter(
        x=portfolio.index, y=portfolio.to_numpy(), name=C.PORTFOLIO_NAME,
        mode="lines",
        line=dict(color=C.PORTFOLIO_COLOUR, width=C.PORTFOLIO_WIDTH),
        hovertemplate=C.HOVER_TEMPLATE.format(name=C.PORTFOLIO_NAME),
    ))

    fig.add_hline(
        y=mean,
        line=dict(color=C.MEAN_LINE_COLOUR, width=C.MEAN_LINE_WIDTH),
        annotation_text=C.MEAN_LINE_LABEL.format(value=mean),
        annotation_position=C.MEAN_LINE_POSITION,
        annotation_font=dict(color=C.MEAN_LINE_TEXT_COLOUR,
                             size=C.MEAN_LINE_TEXT_SIZE),
    )

    style_axes(fig, y_title=C.Y_AXIS_TITLE.format(window=result.window))
    fig.update_yaxes(ticksuffix=C.Y_TICK_SUFFIX)

    return Chart(fig, _table(portfolio, benchmark, benchmark_label),
                 C.CAPTION.format(window=result.window, mean=mean))


def _table(portfolio: pd.Series, benchmark: pd.Series,
           benchmark_label: str) -> pd.DataFrame:
    """The same numbers, readable without colour or hover.

    Leading NaNs are dropped: the window had not filled, so there is no value
    to report rather than a missing one.
    """
    return pd.DataFrame({
        C.TABLE_DATE_COLUMN: portfolio.index.date,
        C.TABLE_PORTFOLIO_COLUMN: portfolio.to_numpy().round(C.TABLE_DECIMALS),
        C.TABLE_BENCHMARK_COLUMN.format(label=benchmark_label):
            benchmark.to_numpy().round(C.TABLE_DECIMALS),
    }).dropna()
