"""Design tokens and domain constants.

`Theme` is the visual chassis. `Palette` is the data colours -- validated
against the card surface (#111113), not chosen freely. Do not add a hue without
re-running the check; see docs/palette-validation.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

# --------------------------------------------------------------------------- #
# Visual chassis
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Theme:
    # Surfaces
    page: str = "#09090b"
    card: str = "#111113"
    card_hover: str = "#161619"
    inset: str = "#0d0d0f"
    sidebar: str = "#0b0b0d"

    # Hairlines
    border: str = "#232326"
    border_strong: str = "#2e2e33"
    grid: str = "#1c1c20"
    axis: str = "#2a2a30"

    # Ink
    ink: str = "#fafafa"
    ink_secondary: str = "#a1a1aa"
    ink_muted: str = "#71717a"

    # Geometry
    radius: str = "14px"
    radius_sm: str = "10px"
    radius_pill: str = "999px"

    font: str = ('ui-sans-serif, system-ui, -apple-system, "Segoe UI", '
                 'Roboto, "Helvetica Neue", Arial, sans-serif')
    font_mono: str = ('ui-monospace, "SF Mono", "Cascadia Mono", '
                      '"JetBrains Mono", Consolas, monospace')


THEME: Final = Theme()


# --------------------------------------------------------------------------- #
# Data colours (validated -- see module docstring)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Palette:
    # Categorical slots, in fixed order. Assigned by entity, never by rank.
    series_1: str = "#3987e5"   # blue    -- portfolio, primary single series
    series_2: str = "#d95926"   # orange  -- benchmark, max-Sharpe marker
    series_3: str = "#199e70"   # aqua    -- min-volatility marker
    negative: str = "#e66767"   # red     -- drawdown / loss magnitude

    # Sequential ramp (one hue, monotone lightness). Ordered low -> high so the
    # bright end sits forward on a dark surface.
    sequential: tuple[str, ...] = (
        "#1c5cab", "#2a78d6", "#3987e5", "#5598e7",
        "#86b6ef", "#b7d3f6", "#cde2fb",
    )

    # Diverging: two poles that read as opposite + a neutral (not hued) middle.
    diverging_low: str = "#3987e5"
    diverging_mid: str = "#2a2a30"
    diverging_high: str = "#e66767"

    # Status. Reserved for state; never reused as a series colour.
    good: str = "#0ca30c"
    warning: str = "#fab219"
    critical: str = "#d03b3b"

    def diverging_scale(self) -> list[list]:
        """Symmetric blue -> neutral -> red ramp for correlation matrices."""
        return [
            [0.00, self.diverging_low],
            [0.25, "#2a5f9e"],
            [0.50, self.diverging_mid],
            [0.75, "#b4514f"],
            [1.00, self.diverging_high],
        ]

    def sequential_scale(self) -> list[list]:
        n = len(self.sequential)
        return [[i / (n - 1), c] for i, c in enumerate(self.sequential)]


PALETTE: Final = Palette()


# --------------------------------------------------------------------------- #
# Domain constants
# --------------------------------------------------------------------------- #

TRADING_DAYS: Final[int] = 252
MONTH_DAYS: Final[int] = 21

#: Yahoo Finance suffix for NSE-listed equities.
NSE_SUFFIX: Final[str] = ".NS"

#: Benchmark label -> Yahoo symbol. Nifty 50 leads; it is the default.
BENCHMARKS: Final[dict[str, str]] = {
    "Nifty 50": "^NSEI",
    "Nifty Bank": "^NSEBANK",
    "Nifty Midcap 150": "NIFTY_MIDCAP_150.NS",
    "BSE Sensex": "^BSESN",
    "Nifty IT": "^CNXIT",
}

DEFAULT_BENCHMARK: Final[str] = "Nifty 50"

#: Liquid large-caps across sectors, so a first run shows something meaningful.
DEFAULT_TICKERS: Final[list[str]] = [
    "RELIANCE", "TCS", "HDFCBANK", "ITC", "SUNPHARMA",
]

#: Indian 10Y G-Sec proxy for Sharpe/Sortino and tangency. Editable in the UI.
DEFAULT_RISK_FREE: Final[float] = 0.065

DEFAULT_LOOKBACK_YEARS: Final[int] = 3
# Rolling-volatility defaults moved to
# quantfolio/features/rolling_volatility/constants.py -- a feature owns its
# own literals. This file keeps only what more than one feature shares.
DEFAULT_VAR_CONFIDENCE: Final[float] = 0.95
DEFAULT_N_PORTFOLIOS: Final[int] = 5_000
DEFAULT_SEED: Final[int] = 20_260_808

#: NSE closes 15:30 IST, which is 10:00 UTC. A session is treated as settled
#: an hour after that. Before it, the day's bar is still moving and must not be
#: cached as final -- a date-only rule would call a bar captured at 21:00 IST
#: provisional purely because it shares a calendar date with the fetch.
SETTLEMENT_UTC_HOUR: Final[int] = 11

#: How long a fetch stays authoritative. The coverage check asks whether the
#: exchange calendar expects sessions the cache lacks -- but the vendor is often
#: behind the calendar (its newest bar can be a day or two old), so that check
#: alone made every render refetch and receive nothing new. This bounds it: if
#: we asked recently, what they gave us is what they have.
CACHE_COOLDOWN_HOURS: Final[int] = 6

#: Calendar days of staleness tolerated before the cache is considered not to
#: cover the requested window. Only used when the exchange calendar is absent.
CACHE_STALENESS_DAYS: Final[int] = 5

#: Minimum observations before the analytics are worth showing at all.
MIN_OBSERVATIONS: Final[int] = 60
