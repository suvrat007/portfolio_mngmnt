"""The Streamlit surface: the sidebar control and the card.

Everything in this file writes to the page. Nothing in it calculates. Keeping
the two apart is what lets `compute.py` and `chart.py` be exercised by a test
with no Streamlit runtime at all.
"""

from __future__ import annotations

import streamlit as st

from ...viz import Chart
from . import constants as C
from .chart import build
from .compute import RollingVolatility

__all__ = ["card_title", "render", "window_control"]


def window_control() -> int:
    """The sidebar slider. Returns the chosen window in sessions."""
    return st.slider(
        C.SLIDER_LABEL,
        min_value=C.WINDOW_MIN,
        max_value=C.WINDOW_MAX,
        value=C.WINDOW_DEFAULT,
        step=C.WINDOW_STEP,
        help=C.SLIDER_HELP,
    )


def card_title(result: RollingVolatility) -> str:
    """Heading for the card. Uses the clamped window, not the requested one."""
    return C.CARD_TITLE.format(window=result.window)


def render(result: RollingVolatility, benchmark_label: str,
           card: callable) -> Chart:
    """Draw the card.

    `card` is the shell renderer the page supplies (heading, figure, caption,
    table expander). Injecting it keeps this module ignorant of the page's
    layout conventions while still owning its own title, icon and key.
    """
    chart = build(result, benchmark_label)
    card(chart, card_title(result), C.CARD_ICON, key=C.CHART_KEY)
    return chart
