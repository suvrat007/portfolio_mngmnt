"""Data-quality gates at the curated boundary.

Every instrument passes through `validate()` before it reaches the analytics
layer. ERROR checks drop the instrument; WARN checks keep it and surface a note
in the UI. Failures carry a row count, so "7 stale closes" is actionable and
"bad data" is not.

Design note: rejects are reported, not silently dropped. The previous version
of this layer had exactly one gate -- "did we get at least 60 rows" -- which
passes happily on a series of repeated stale prices.
"""

from __future__ import annotations

import pandas as pd

from ..config import MIN_OBSERVATIONS
from .calendar import coverage
from .types import PriceFetch, QualityCheck, QualityReport, Severity

__all__ = ["EXTREME_RETURN", "MAX_STALE_RUN", "panel_truncation", "validate"]

#: A daily move beyond this is almost always an unapplied corporate action
#: rather than a real print. Indian large caps have circuit limits well inside it.
EXTREME_RETURN = 0.20

#: Consecutive identical closes. A genuine limit-locked stock can repeat once
#: or twice; a long run means the vendor is replaying its last known price.
MAX_STALE_RUN = 3

#: Zero-volume sessions tolerated before it means something.
MAX_ZERO_VOLUME_SHARE = 0.02


def _check(name, passed, severity, detail, n=0) -> QualityCheck:
    return QualityCheck(name, passed, severity, detail, n)


def validate(fetch: PriceFetch, adjusted: pd.Series) -> QualityReport:
    """Run every gate for one instrument."""
    checks: list[QualityCheck] = []
    bars = fetch.bars
    close = bars["close"].astype(float)

    # -- structural: these are ERRORs, they make the series unusable ------- #
    n = len(close)
    checks.append(_check(
        "min_observations", n >= MIN_OBSERVATIONS, Severity.ERROR,
        f"{n} sessions (need {MIN_OBSERVATIONS})", max(0, MIN_OBSERVATIONS - n)))

    dupes = int(bars.index.duplicated().sum())
    checks.append(_check("no_duplicate_sessions", dupes == 0, Severity.ERROR,
                         f"{dupes} duplicate session dates", dupes))

    checks.append(_check(
        "sessions_monotonic", bool(bars.index.is_monotonic_increasing),
        Severity.ERROR, "session dates must be sorted ascending"))

    nulls = int(close.isna().sum())
    checks.append(_check("no_null_close", nulls == 0, Severity.ERROR,
                         f"{nulls} null closes", nulls))

    nonpos = int((close <= 0).sum())
    checks.append(_check("positive_prices", nonpos == 0, Severity.ERROR,
                         f"{nonpos} non-positive closes", nonpos))

    # -- plausibility: WARN, the data is usable but someone should look ---- #
    ret = adjusted.pct_change().dropna()
    extreme = int((ret.abs() > EXTREME_RETURN).sum())
    checks.append(_check(
        "no_extreme_returns", extreme == 0, Severity.WARN,
        f"{extreme} moves beyond {EXTREME_RETURN:.0%} "
        f"(suggests an unapplied corporate action)", extreme))

    stale_run = _longest_stale_run(close)
    checks.append(_check(
        "no_stale_prices", stale_run <= MAX_STALE_RUN, Severity.WARN,
        f"longest run of identical closes: {stale_run} sessions", stale_run))

    # Indices carry no volume by construction, and a handful of zero-volume
    # sessions in a liquid stock is not actionable. Only a material share is.
    zero_vol = int((bars["volume"].fillna(0) <= 0).sum()) if "volume" in bars else 0
    share = zero_vol / max(n, 1)
    is_index = fetch.symbol.startswith("^")
    checks.append(_check(
        "has_volume", is_index or share <= MAX_ZERO_VOLUME_SHARE, Severity.WARN,
        ("volume not reported for this instrument" if is_index else
         f"{zero_vol} of {n} sessions ({share:.1%}) report no volume"),
        zero_vol))

    # -- coverage against the exchange calendar ---------------------------- #
    cov = coverage(bars.index)
    checks.append(_check(
        "session_coverage", not cov.suspicious, Severity.WARN,
        cov.summary() + (f" · longest gap {cov.longest_gap} weekdays"
                         if cov.suspicious else ""),
        len(cov.missing)))

    return QualityReport(fetch.symbol, checks)


def _longest_stale_run(close: pd.Series) -> int:
    """Longest run of consecutive identical closes."""
    if len(close) < 2:
        return 0
    same = (close.diff() == 0).to_numpy()
    best = run = 0
    for flag in same:
        run = run + 1 if flag else 0
        best = max(best, run)
    return int(best)


def panel_truncation(first_valid: dict[str, pd.Timestamp],
                     joined_start: pd.Timestamp) -> list[tuple[str, int]]:
    """Instruments whose history is cut short by the common-calendar join.

    An inner join across holdings silently truncates every symbol to the
    shortest one: add a recently-listed stock to a five-year portfolio and all
    of them collapse to that listing date, while the UI still says "5Y". This
    returns the days lost per symbol so the caller can say so out loud.
    """
    losses = []
    for sym, first in first_valid.items():
        lost = (joined_start - first).days
        if lost > 5:
            losses.append((sym, int(lost)))
    return sorted(losses, key=lambda t: -t[1])
