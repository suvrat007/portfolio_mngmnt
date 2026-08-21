"""Core records passed between the data-layer stages.

Nothing here imports a provider, a store or Streamlit -- these are the shapes
every other module in `quantfolio.data` agrees on.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd

__all__ = [
    "DataIssue",
    "MarketData",
    "PriceFetch",
    "QualityCheck",
    "QualityReport",
    "Severity",
    "Vintage",
]


class Severity(str, Enum):
    """ERROR drops the instrument; WARN keeps it and tells the user."""

    ERROR = "error"
    WARN = "warn"
    INFO = "info"


@dataclass(frozen=True)
class DataIssue:
    symbol: str
    reason: str
    severity: Severity = Severity.ERROR


@dataclass(frozen=True)
class QualityCheck:
    """One gate, one verdict. `n_affected` is rows, not instruments."""

    name: str
    passed: bool
    severity: Severity
    detail: str
    n_affected: int = 0

    @property
    def status(self) -> str:
        return "pass" if self.passed else self.severity.value


@dataclass(frozen=True)
class QualityReport:
    symbol: str
    checks: list[QualityCheck] = field(default_factory=list)

    @property
    def failed(self) -> list[QualityCheck]:
        return [c for c in self.checks if not c.passed]

    @property
    def blocking(self) -> list[QualityCheck]:
        return [c for c in self.failed if c.severity is Severity.ERROR]

    @property
    def ok(self) -> bool:
        return not self.blocking


@dataclass(frozen=True)
class PriceFetch:
    """What a provider returns: as-traded bars plus the corporate actions.

    Deliberately NOT adjusted. Adjustment is derived later, as of a stated
    vintage, so a historical window reproduces instead of drifting every time
    the issuer pays a dividend.
    """

    symbol: str
    source: str
    fetched_at: dt.datetime
    bars: pd.DataFrame       # index=session_date; open/high/low/close/volume
    actions: pd.DataFrame    # index=ex_date; dividend, split_ratio

    #: What the vendor has ALREADY applied to `bars`. Conventions differ, and
    #: getting this wrong double-adjusts: Yahoo's "unadjusted" close is in
    #: fact split-adjusted, so re-applying a 1:2 bonus turns a +0.5% day into
    #: +101%. Declared per provider rather than assumed.
    adjusted_for: frozenset[str] = frozenset()

    @property
    def empty(self) -> bool:
        return self.bars is None or self.bars.empty


@dataclass(frozen=True)
class Vintage:
    """Which data produced a number, and when.

    `as_of` is the corporate-action cutoff: only actions with ex_date <= as_of
    are applied. Two runs with the same `as_of` give the same prices even if
    months apart -- that is the whole point.
    """

    as_of: dt.date
    fetched_at: dt.datetime
    sources: tuple[str, ...]
    rows_ingested: int = 0
    from_cache: bool = False
    #: True when the most recent session was still trading when captured.
    provisional: bool = False

    def label(self) -> str:
        origin = "cache" if self.from_cache else "live"
        state = "provisional" if self.provisional else "settled"
        return f"EOD {self.as_of:%d %b %Y} · {state} · {origin}"


@dataclass(frozen=True)
class MarketData:
    """The single bundle every downstream layer reads."""

    prices: pd.DataFrame          # (T x N) point-in-time adjusted close
    prices_traded: pd.DataFrame   # (T x N) as-traded close, for display/audit
    returns: pd.DataFrame         # (T-1 x N) simple daily returns
    benchmark_prices: pd.Series
    benchmark_returns: pd.Series
    benchmark_label: str
    benchmark_symbol: str
    vintage: Vintage
    issues: list[DataIssue] = field(default_factory=list)
    quality: dict[str, QualityReport] = field(default_factory=dict)

    @property
    def symbols(self) -> list[str]:
        return list(self.prices.columns)

    @property
    def labels(self) -> list[str]:
        from .symbols import display_symbol
        return [display_symbol(s) for s in self.prices.columns]

    @property
    def n_obs(self) -> int:
        return len(self.returns)

    @property
    def start(self) -> dt.date:
        return self.prices.index[0].date()

    @property
    def end(self) -> dt.date:
        return self.prices.index[-1].date()

    def returns_matrix(self) -> np.ndarray:
        return np.ascontiguousarray(self.returns.to_numpy(dtype=np.float64))

    def benchmark_vector(self) -> np.ndarray:
        return np.ascontiguousarray(
            self.benchmark_returns.to_numpy(dtype=np.float64))

    def warnings(self) -> list[DataIssue]:
        return [i for i in self.issues if i.severity is Severity.WARN]

    def errors(self) -> list[DataIssue]:
        return [i for i in self.issues if i.severity is Severity.ERROR]
