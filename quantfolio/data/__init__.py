"""Data layer: providers, storage, quality gates, point-in-time adjustment.

The public surface is deliberately small -- `load_market_data` plus the symbol
helpers. Everything else is an implementation detail of the pipeline.

Pipeline: provider (as-traded bars + corporate actions) -> store (immutable
raw, idempotent curated) -> contracts (DQ gates) -> adjust (point-in-time) ->
MarketData.
"""

from __future__ import annotations

from .adjust import adjusted_close, adjustment_factors, reconciliation_error
from .calendar import coverage, expected_sessions
from .contracts import validate
from .providers import PriceProvider, ProviderError, get_provider
from .service import load_market_data
from .store import PriceStore
from .symbols import display_symbol, normalise_ticker, normalise_weights, parse_tickers
from .types import (
    DataIssue,
    MarketData,
    PriceFetch,
    QualityCheck,
    QualityReport,
    Severity,
    Vintage,
)

__all__ = [
    "DataIssue",
    "MarketData",
    "PriceFetch",
    "PriceProvider",
    "PriceStore",
    "ProviderError",
    "QualityCheck",
    "QualityReport",
    "Severity",
    "Vintage",
    "adjusted_close",
    "adjustment_factors",
    "coverage",
    "display_symbol",
    "expected_sessions",
    "get_provider",
    "load_market_data",
    "normalise_ticker",
    "normalise_weights",
    "parse_tickers",
    "reconciliation_error",
    "validate",
]
