"""Corporate-action adjustment, derived as of a stated vintage.

A vendor's "adjusted close" is rewritten every time the issuer pays a dividend:
TCS's 2023-08-21 close moves 8.85% between the as-traded and adjusted series,
and moves again with each new dividend.

Worth being precise about what that does and does not break. Back-adjustment
for an action *after* a window rescales every price in it by the same constant,
so returns -- and total return, volatility, Sharpe -- are invariant. Measured
across four vintages of a fixed window, all three agree to every digit. What is
restated is the price *level*.

So the reasons to store as-traded prices plus actions and derive adjustment
here, rather than storing a vendor's adjusted series:

1. Level reproducibility -- charts, "value of Rs X invested", any stored price
   snapshot, all of which silently change under a vendor-adjusted series.
2. Vendor revisions -- if a price is corrected or a missed action backfilled,
   returns *do* change. Immutable raw partitions make that detectable by diff;
   overwriting an adjusted series makes it invisible.
3. Audit -- being able to state exactly which inputs produced a number.

Method is standard back-adjustment: an action scales every price strictly
before its ex-date, so the most recent price equals the traded price. Only
actions with ex_date <= `as_of` are applied.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

__all__ = ["adjusted_close", "adjustment_factors", "reconciliation_error"]


def adjustment_factors(bars: pd.DataFrame, actions: pd.DataFrame,
                       as_of: dt.date | pd.Timestamp | None = None,
                       adjusted_for: frozenset[str] = frozenset()) -> pd.Series:
    """Multiplicative back-adjustment factor per session.

    Splits and dividends are applied in chronological order; the dividend
    factor uses the previous close, per market convention.

    `adjusted_for` names what the vendor already applied, so those actions
    are skipped. Not optional book-keeping: Yahoo's "unadjusted" close is
    split-adjusted, and applying a 1:2 bonus on top of it turned a +0.49%
    day into +101%. The quality gate caught it; this parameter is the fix.
    """
    close = bars["close"].astype(float)
    factor = pd.Series(1.0, index=bars.index, name="adj_factor")
    if actions is None or actions.empty:
        return factor

    cutoff = pd.Timestamp(as_of) if as_of is not None else bars.index[-1]
    acts = actions[pd.DatetimeIndex(actions.index) <= cutoff].sort_index()

    for ex_date, row in acts.iterrows():
        # First session on or after the ex-date; everything strictly before is
        # what gets scaled.
        pos = int(close.index.searchsorted(pd.Timestamp(ex_date)))
        if pos <= 0 or pos > len(close):
            continue                     # action predates (or postdates) our window

        f = 1.0
        ratio = float(row.get("split_ratio", 0.0) or 0.0)
        if ratio > 0.0 and "split" not in adjusted_for:
            f /= ratio

        dividend = float(row.get("dividend", 0.0) or 0.0)
        if dividend > 0.0 and "dividend" not in adjusted_for:
            prev_close = float(close.iloc[pos - 1])
            if prev_close > 0.0:
                f *= max(prev_close - dividend, 1e-9) / prev_close

        factor.iloc[:pos] *= f

    return factor


def adjusted_close(bars: pd.DataFrame, actions: pd.DataFrame,
                   as_of: dt.date | pd.Timestamp | None = None,
                   adjusted_for: frozenset[str] = frozenset()) -> pd.Series:
    """Close scaled by the point-in-time adjustment factor."""
    return (bars["close"].astype(float)
            * adjustment_factors(bars, actions, as_of, adjusted_for)
            ).rename("adj_close")


def reconciliation_error(derived: pd.Series, reference: pd.Series) -> float:
    """Max relative deviation between our adjusted series and a vendor's.

    Used as a cross-source reconciliation gate: we compute adjustment
    ourselves, then check it ties out against the vendor's own number. A
    divergence means our action history is incomplete, and that is worth
    knowing before it reaches a chart.
    """
    a, b = derived.align(reference, join="inner")
    if a.empty:
        return float("nan")
    # Compare in return space: levels differ by a constant when the vendor's
    # action history starts earlier than ours, but returns must agree.
    ra, rb = a.pct_change().dropna(), b.pct_change().dropna()
    ra, rb = ra.align(rb, join="inner")
    if ra.empty:
        return float("nan")
    return float(np.nanmax(np.abs(ra - rb)))
