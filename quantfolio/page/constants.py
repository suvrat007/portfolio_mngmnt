"""Page-level literals: metadata, widget config, session keys, copy.

Anything the page says or configures, said once here. Feature-owned literals
live in that feature's own `constants.py` instead -- this file holds only what
the page itself is responsible for.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

_ROOT = Path(__file__).resolve().parents[2]

# --------------------------------------------------------------------------- #
# Page metadata
# --------------------------------------------------------------------------- #

PAGE_TITLE: Final[str] = "Portfolio Risk Analytics"
PAGE_SUBTITLE: Final[str] = "Mean-variance and tail-risk analytics for NSE equities"
PAGE_LAYOUT: Final[str] = "wide"
SIDEBAR_STATE: Final[str] = "expanded"

#: A generated mark rather than an emoji: the default chart glyph renders in
#: full colour and reads louder than anything on the page.
FAVICON: Final[Path] = _ROOT / "assets" / "favicon.png"
FAVICON_FALLBACK: Final[str] = "•"

BRAND_NAME: Final[str] = "Quantfolio"
BRAND_SUBTITLE: Final[str] = "NSE risk analytics v{version}"


# --------------------------------------------------------------------------- #
# Plotly
# --------------------------------------------------------------------------- #

PLOTLY_CONFIG: Final[dict] = {
    "displaylogo": False,
    "scrollZoom": True,
    "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
    "toImageButtonOptions": {"format": "png", "scale": 2,
                             "filename": "portfolio-analytics"},
}


# --------------------------------------------------------------------------- #
# Session-state keys
# --------------------------------------------------------------------------- #

#: One weight input per holding, keyed by symbol.
WEIGHT_KEY: Final[str] = "w__{}"
ACTIVE_SYMBOLS_KEY: Final[str] = "_active_symbols"
TICKER_TEXT_KEY: Final[str] = "_ticker_text"
PRESET_KEY: Final[str] = "_preset"


# --------------------------------------------------------------------------- #
# Table and expander sizing
# --------------------------------------------------------------------------- #

TABLE_VIEW_LABEL: Final[str] = "Table view"
TABLE_ROW_HEIGHT: Final[int] = 36
TABLE_HEADER_HEIGHT: Final[int] = 40
TABLE_MAX_HEIGHT: Final[int] = 320
QUALITY_TABLE_HEIGHT: Final[int] = 300


# --------------------------------------------------------------------------- #
# Copy
# --------------------------------------------------------------------------- #

SPINNER_FETCHING: Final[str] = "Fetching prices…"

EMPTY_NO_HOLDINGS_TITLE: Final[str] = "No holdings yet"
EMPTY_NO_HOLDINGS_BODY: Final[str] = (
    "Add NSE ticker symbols in the sidebar to build a portfolio."
)
EMPTY_NO_DATA_TITLE: Final[str] = "Nothing to analyse"
EMPTY_NO_DATA_BODY: Final[str] = (
    "No usable price history came back for those symbols and dates. "
    "Check the tickers, or widen the date range."
)

ISSUES_DROPPED_TITLE: Final[str] = "Dropped from the portfolio"
ISSUES_NOTES_TITLE: Final[str] = "Non-blocking notes"
RESCALED_NOTE: Final[str] = (
    "Weights did not sum to 100%, so they were rescaled proportionally. "
    "The relative mix is unchanged."
)

FOOTER_PROVENANCE: Final[str] = (
    "Prices from Yahoo Finance (as-traded), corporate actions applied in-house "
    "as of {as_of:%d %b %Y} · compute engine: {engine} · "
    "{trading_days} trading days per annum · seed {seed}"
)
FOOTER_DISCLAIMER: Final[str] = (
    "Past performance does not indicate future results. "
    "This is an analytical tool, not investment advice."
)
