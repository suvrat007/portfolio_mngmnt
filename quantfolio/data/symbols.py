"""Symbol normalisation and weight handling.

Note the deliberate split: `symbol` is a vendor/exchange key and is what the
store partitions on; `display_symbol()` is presentation only. In a real system
the join key would be the ISIN -- NSE symbols get renamed and reused, so a
ticker is not a stable identity. That is a data-model note, not a change to
make here, but it is why these two functions are kept apart.
"""

from __future__ import annotations

import re

import numpy as np

from ..config import NSE_SUFFIX

__all__ = [
    "display_symbol",
    "normalise_ticker",
    "normalise_weights",
    "parse_tickers",
]

_SPLIT = re.compile(r"[,\s;]+")
#: Already carries an exchange suffix or an index caret.
_HAS_EXCHANGE = re.compile(r"(\.[A-Z]{2,3}$)|^\^")
#: Conservative NSE symbol charset. Anything else is not a ticker, and letting
#: it through would put user-controlled text into markup downstream.
_VALID = re.compile(r"^[A-Z0-9&\-]{1,20}(\.[A-Z]{2,3})?$|^\^[A-Z0-9]{1,20}$")


def normalise_ticker(symbol: str) -> str:
    """``' reliance '`` -> ``'RELIANCE.NS'``; leaves ``^NSEI``/``X.BO`` alone.

    Returns "" for anything that is not a plausible symbol.
    """
    s = symbol.strip().upper()
    if not s:
        return ""
    if not _HAS_EXCHANGE.search(s):
        s = f"{s}{NSE_SUFFIX}"
    return s if _VALID.match(s) else ""


def display_symbol(symbol: str) -> str:
    """Inverse of :func:`normalise_ticker`, for labels and axes."""
    return symbol[:-len(NSE_SUFFIX)] if symbol.endswith(NSE_SUFFIX) else symbol


def parse_tickers(raw: str) -> list[str]:
    """Split free-form input into normalised symbols, order-preserving."""
    seen: dict[str, None] = {}
    for token in _SPLIT.split(raw or ""):
        sym = normalise_ticker(token)
        if sym:
            seen.setdefault(sym, None)
    return list(seen)


def normalise_weights(weights: dict[str, float]) -> tuple[dict[str, float], bool]:
    """Scale weights to sum to 1. Returns ``(weights, was_rescaled)``.

    All-zero input falls back to equal weight rather than dividing by zero deep
    inside the risk decomposition.
    """
    total = float(sum(weights.values()))
    if not np.isfinite(total) or abs(total) < 1e-12:
        n = len(weights) or 1
        return {k: 1.0 / n for k in weights}, True
    if abs(total - 1.0) < 1e-9:
        return dict(weights), False
    return {k: v / total for k, v in weights.items()}, True
