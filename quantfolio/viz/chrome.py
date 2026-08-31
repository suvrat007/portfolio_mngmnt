"""The parts every figure shares: the result record, layout, axes, labels.

House rules enforced here so no individual chart has to remember them: one
y-axis per plot, hairline solid grid one step off the surface, recessive axis
ink, a legend only when there are two or more series, and a bottom margin that
actually contains the x-axis band.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ..config import THEME as T

__all__ = ["HOVER", "Chart", "base_layout", "endpoint_label", "pct", "style_axes"]


@dataclass(frozen=True)
class Chart:
    """What every chart builder returns.

    The table is not optional. It is how a value stays readable when colour or
    hover is unavailable, so a builder that cannot produce one is a builder
    that should not ship.
    """

    fig: go.Figure
    table: pd.DataFrame
    caption: str = ""


#: Tooltip styling, shared so hover never looks different between two charts.
HOVER = dict(
    bgcolor=T.card_hover,
    bordercolor=T.border_strong,
    font=dict(color=T.ink, size=12, family=T.font),
)

# Layout constants. Named because "28" appearing in four functions is how
# spacing drifts apart over time.
MARGIN_RIGHT = 16
MARGIN_TOP_WITH_LEGEND = 28
MARGIN_TOP_PLAIN = 12
X_AXIS_BAND = 28          # room the tick labels need below the plot
AXIS_LABEL_SIZE = 11
BODY_TEXT_SIZE = 12


def base_layout(height: int = 320, *, legend: bool = False,
                hovermode: str = "x unified", margin_l: int = 8,
                margin_b: int = 8) -> go.Layout:
    """Layout every figure starts from.

    `margin_b` is added to the x-axis band rather than replacing it: a fixed
    height that excludes the tick labels gives the card its own little scroll
    bar, which is the single most common way a dashboard chart goes wrong.
    """
    return go.Layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=T.font, size=BODY_TEXT_SIZE, color=T.ink_secondary),
        margin=dict(
            l=margin_l,
            r=MARGIN_RIGHT,
            t=MARGIN_TOP_WITH_LEGEND if legend else MARGIN_TOP_PLAIN,
            b=margin_b + X_AXIS_BAND,
        ),
        hovermode=hovermode,
        hoverlabel=HOVER,
        showlegend=legend,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=T.ink_secondary, size=BODY_TEXT_SIZE),
            itemsizing="constant",
        ),
        dragmode="pan",
    )


def style_axes(fig: go.Figure, *, x_title: str = "", y_title: str = "",
               y_tickformat: str | None = None, x_grid: bool = False,
               y_grid: bool = True, zeroline: bool = False) -> go.Figure:
    """Recessive grid and axes. Solid, never dashed -- a dashed grid reads as a
    projection or a threshold when it is neither."""
    fig.update_xaxes(
        title=dict(text=x_title, font=dict(size=AXIS_LABEL_SIZE, color=T.ink_muted)),
        showgrid=x_grid, gridcolor=T.grid, gridwidth=1,
        showline=True, linecolor=T.axis, linewidth=1,
        zeroline=False, ticks="outside", ticklen=4, tickcolor=T.axis,
        tickfont=dict(size=AXIS_LABEL_SIZE, color=T.ink_muted),
        showspikes=False,
    )
    fig.update_yaxes(
        title=dict(text=y_title, font=dict(size=AXIS_LABEL_SIZE, color=T.ink_muted)),
        showgrid=y_grid, gridcolor=T.grid, gridwidth=1,
        showline=False, zeroline=zeroline, zerolinecolor=T.axis, zerolinewidth=1,
        ticks="", tickfont=dict(size=AXIS_LABEL_SIZE, color=T.ink_muted),
        tickformat=y_tickformat,
    )
    return fig


def endpoint_label(fig: go.Figure, x, y, text: str, color: str,
                   yshift: int = 0) -> None:
    """Direct label on a series endpoint. Selective by design -- a number on
    every point is chaos and goes unread."""
    fig.add_annotation(
        x=x, y=y, text=f"<b>{text}</b>", showarrow=False,
        xanchor="left", xshift=8, yshift=yshift,
        font=dict(color=color, size=BODY_TEXT_SIZE, family=T.font),
        bgcolor="rgba(0,0,0,0)",
    )


def pct(value: float, digits: int = 1) -> str:
    """Fraction to a display percentage; an em dash for anything non-finite."""
    return "—" if not np.isfinite(value) else f"{value * 100:.{digits}f}%"
