"""Expected NSE trading sessions, for coverage checks.

`exchange_calendars` has no XNSE calendar, but it has XBOM (BSE), and the two
Indian exchanges keep the same holiday list and hours -- so XBOM is a sound
proxy for NSE session dates. When the package is absent we degrade to a gap
heuristic rather than guessing at holidays.

Coverage is reported, never enforced as an equality. Observed sessions can
legitimately exceed the calendar (Muhurat trading, special sessions) and the
calendar's forward years are projections, so a two-sided advisory check is the
honest gate. Only a long unexplained gap is treated as a real defect.
"""

from __future__ import annotations

import datetime as dt
import itertools
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

__all__ = ["CalendarMode", "SessionCoverage", "coverage", "expected_sessions"]

#: A run of missing weekdays longer than this is a vendor outage, not a holiday.
#: The longest NSE holiday cluster (Diwali week) stays under it.
MAX_PLAUSIBLE_GAP = 5


@dataclass(frozen=True)
class CalendarMode:
    name: str
    exact: bool
    detail: str


@dataclass(frozen=True)
class SessionCoverage:
    mode: CalendarMode
    observed: int
    expected: int | None
    missing: list[dt.date]
    longest_gap: int

    @property
    def suspicious(self) -> bool:
        """True only for evidence of a real hole, not for holiday noise."""
        return self.longest_gap > MAX_PLAUSIBLE_GAP

    def summary(self) -> str:
        if self.expected is None:
            return (f"{self.observed} sessions · longest gap {self.longest_gap} "
                    f"weekdays ({self.mode.name})")
        delta = self.observed - self.expected
        sign = f"{delta:+d}" if delta else "matches"
        return (f"{self.observed} sessions vs {self.expected} expected "
                f"({sign}) · {self.mode.name}")


@lru_cache(maxsize=1)
def _calendar():
    try:
        import exchange_calendars as xc
        return xc.get_calendar("XBOM")
    except Exception:
        return None


def expected_sessions(start: dt.date, end: dt.date) -> tuple[pd.DatetimeIndex | None,
                                                             CalendarMode]:
    cal = _calendar()
    if cal is None:
        return None, CalendarMode(
            "weekday heuristic", False,
            "exchange_calendars not installed; gaps checked by run length only")
    try:
        sessions = cal.sessions_in_range(pd.Timestamp(start), pd.Timestamp(end))
        return pd.DatetimeIndex(sessions).tz_localize(None), CalendarMode(
            "XBOM calendar", True, "BSE calendar used as the NSE proxy")
    except Exception as exc:
        return None, CalendarMode("weekday heuristic", False, f"calendar error: {exc}")


def coverage(index: pd.DatetimeIndex) -> SessionCoverage:
    """Compare an observed session index against the exchange calendar."""
    if len(index) == 0:
        return SessionCoverage(CalendarMode("none", False, "empty index"),
                               0, None, [], 0)

    observed = pd.DatetimeIndex(index).normalize()
    start, end = observed[0].date(), observed[-1].date()
    expected, mode = expected_sessions(start, end)

    # Longest run of consecutive absent weekdays -- the provider-outage signal.
    weekdays = pd.bdate_range(start, end)
    absent = weekdays.difference(observed)
    longest = 0
    if len(absent):
        run = 1
        for prev, cur in itertools.pairwise(absent):
            run = run + 1 if (cur - prev).days <= 3 else 1
            longest = max(longest, run)
        longest = max(longest, 1)

    missing: list[dt.date] = []
    n_expected = None
    if expected is not None:
        n_expected = len(expected)
        missing = [d.date() for d in expected.difference(observed)]

    return SessionCoverage(mode, len(observed), n_expected, missing, longest)
