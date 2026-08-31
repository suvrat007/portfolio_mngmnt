"""Every literal this feature uses -- numbers, labels, help text, formats.

Nothing else in the feature contains a bare string or a magic number. If you
want to change what the slider says, how wide the lines are, or how the caption
reads, it is in this file and only this file.

Grouped by where the value shows up, not by type, so the block you need is the
one next to the thing you are looking at.
"""

from __future__ import annotations

from typing import Final

from ...config import PALETTE, THEME, TRADING_DAYS

# --------------------------------------------------------------------------- #
# The statistic itself
# --------------------------------------------------------------------------- #

#: Sessions in the trailing window. 30 is roughly six trading weeks -- long
#: enough to be a volatility estimate, short enough to still move.
WINDOW_DEFAULT: Final[int] = 30
WINDOW_MIN: Final[int] = 10
WINDOW_MAX: Final[int] = 120
WINDOW_STEP: Final[int] = 5

#: Sample standard deviation. The kernel takes ddof explicitly rather than
#: assuming, because the population form is defensible for a full census and
#: this is a sample.
DDOF: Final[int] = 1

#: Daily sigma is multiplied by sqrt(252) here and nowhere else. The kernels
#: stay unit-agnostic; annualisation is the caller's job.
ANNUALISATION: Final[int] = TRADING_DAYS


# --------------------------------------------------------------------------- #
# Sidebar control
# --------------------------------------------------------------------------- #

SLIDER_LABEL: Final[str] = "Rolling volatility window (days)"
SLIDER_HELP: Final[str] = (
    "Sessions in the trailing window. Shorter reacts faster and is noisier; "
    "longer is smoother and lags."
)


# --------------------------------------------------------------------------- #
# Card
# --------------------------------------------------------------------------- #

CARD_TITLE: Final[str] = "Rolling {window}-day volatility"
CARD_ICON: Final[str] = "activity"
CHART_KEY: Final[str] = "rvol"


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #

CHART_HEIGHT: Final[int] = 260

PORTFOLIO_NAME: Final[str] = "Portfolio"
PORTFOLIO_COLOUR: Final[str] = PALETTE.series_1
BENCHMARK_COLOUR: Final[str] = PALETTE.series_2

#: The portfolio is the subject, so it carries the heavier stroke. Both stay
#: thin -- thick saturated lines read loud at dashboard scale.
PORTFOLIO_WIDTH: Final[float] = 2.0
BENCHMARK_WIDTH: Final[float] = 1.5

HOVER_TEMPLATE: Final[str] = "%{{y:.1f}}%<extra>{name}</extra>"

Y_AXIS_TITLE: Final[str] = "{window}-day annualised"
Y_TICK_SUFFIX: Final[str] = "%"

#: Period-average reference line. Solid hairline: a dashed rule would read as a
#: threshold or a forecast, and it is neither.
MEAN_LINE_COLOUR: Final[str] = THEME.border_strong
MEAN_LINE_WIDTH: Final[float] = 1.0
MEAN_LINE_LABEL: Final[str] = "avg {value:.1f}%"
MEAN_LINE_POSITION: Final[str] = "top left"
MEAN_LINE_TEXT_COLOUR: Final[str] = THEME.ink_muted
MEAN_LINE_TEXT_SIZE: Final[int] = 11


# --------------------------------------------------------------------------- #
# Table twin and caption
# --------------------------------------------------------------------------- #

TABLE_DATE_COLUMN: Final[str] = "Date"
TABLE_PORTFOLIO_COLUMN: Final[str] = "Portfolio (%)"
TABLE_BENCHMARK_COLUMN: Final[str] = "{label} (%)"
TABLE_DECIMALS: Final[int] = 2

CAPTION: Final[str] = (
    "Trailing {window}-day standard deviation, annualised. "
    "Period average {mean:.1f}%."
)
