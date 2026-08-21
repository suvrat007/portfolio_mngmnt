"""Data-layer tests: symbols, adjustment, quality gates, store, calendar.

No network. Every fixture is constructed, so a failure here is our bug and not
the vendor having a bad morning.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from quantfolio.data import (
    adjusted_close,
    adjustment_factors,
    coverage,
    normalise_ticker,
    normalise_weights,
    parse_tickers,
    reconciliation_error,
)
from quantfolio.data.contracts import panel_truncation, validate
from quantfolio.data.store import PriceStore
from quantfolio.data.types import PriceFetch, Severity

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

def make_bars(n: int = 300, start: str = "2024-01-01",
              price: float = 100.0, seed: int = 0) -> pd.DataFrame:
    """A clean synthetic price series on business days."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n, name="session_date")
    close = price * np.cumprod(1 + rng.normal(0.0004, 0.01, n))
    return pd.DataFrame(
        {"open": close, "high": close * 1.005, "low": close * 0.995,
         "close": close, "volume": rng.integers(1e5, 1e6, n).astype(float)},
        index=idx)


def make_fetch(bars: pd.DataFrame, actions: pd.DataFrame | None = None,
               symbol: str = "TEST.NS",
               adjusted_for: frozenset = frozenset()) -> PriceFetch:
    if actions is None:
        actions = pd.DataFrame(columns=["dividend", "split_ratio"],
                               index=pd.DatetimeIndex([], name="ex_date"))
    # Fetched after the last session, so nothing is provisional.
    fetched = dt.datetime.combine(
        bars.index[-1].date() + dt.timedelta(days=1), dt.time(18, 0))
    return PriceFetch(symbol, "test", fetched, bars, actions, adjusted_for)


# --------------------------------------------------------------------------- #
# Symbols
# --------------------------------------------------------------------------- #

def test_parse_tickers_normalises_and_dedupes():
    assert parse_tickers(" reliance, TCS\nreliance ") == ["RELIANCE.NS", "TCS.NS"]


def test_parse_tickers_preserves_order():
    assert parse_tickers("c, a, b") == ["C.NS", "A.NS", "B.NS"]


def test_normalise_ticker_leaves_qualified_symbols_alone():
    assert normalise_ticker("^NSEI") == "^NSEI"
    assert normalise_ticker("TCS.BO") == "TCS.BO"
    assert normalise_ticker("tcs") == "TCS.NS"


@pytest.mark.parametrize("hostile", [
    "<img src=x onerror=alert(1)>",
    "AB<C",
    "'; DROP TABLE prices; --",
    "<script>",
    "A" * 40,
])
def test_normalise_ticker_rejects_non_symbols(hostile):
    """Ticker text is free-form user input that ends up in markup. Reject at
    the boundary rather than relying on every downstream call to escape."""
    assert normalise_ticker(hostile) == ""


def test_normalise_weights_rescales_and_reports():
    w, rescaled = normalise_weights({"A": 30.0, "B": 70.0})
    assert rescaled and w["A"] == pytest.approx(0.3)


def test_normalise_weights_leaves_unit_sum_alone():
    w, rescaled = normalise_weights({"A": 0.4, "B": 0.6})
    assert not rescaled and w == {"A": 0.4, "B": 0.6}


def test_normalise_weights_all_zero_falls_back_to_equal():
    w, rescaled = normalise_weights({"A": 0.0, "B": 0.0})
    assert rescaled and w == {"A": 0.5, "B": 0.5}


# --------------------------------------------------------------------------- #
# Corporate-action adjustment
# --------------------------------------------------------------------------- #

def test_no_actions_means_no_adjustment():
    bars = make_bars()
    np.testing.assert_allclose(
        adjusted_close(bars, None if False else make_fetch(bars).actions),
        bars["close"], rtol=0, atol=0)


def test_split_scales_only_prior_prices():
    bars = make_bars(n=10)
    ex = bars.index[5]
    actions = pd.DataFrame({"dividend": [0.0], "split_ratio": [2.0]},
                           index=pd.DatetimeIndex([ex], name="ex_date"))
    adj = adjusted_close(bars, actions)

    # Before the ex-date: halved. On and after: untouched.
    np.testing.assert_allclose(adj.iloc[:5], bars["close"].iloc[:5] / 2.0)
    np.testing.assert_allclose(adj.iloc[5:], bars["close"].iloc[5:])


def test_dividend_uses_previous_close():
    bars = make_bars(n=10)
    ex = bars.index[4]
    div = 5.0
    actions = pd.DataFrame({"dividend": [div], "split_ratio": [0.0]},
                           index=pd.DatetimeIndex([ex], name="ex_date"))
    prev = bars["close"].iloc[3]
    expected = (prev - div) / prev

    adj = adjusted_close(bars, actions)
    np.testing.assert_allclose(adj.iloc[:4], bars["close"].iloc[:4] * expected)
    np.testing.assert_allclose(adj.iloc[4:], bars["close"].iloc[4:])


def test_adjusted_for_skips_what_the_vendor_already_applied():
    """The bug this parameter exists for: Yahoo's 'unadjusted' close is
    already split-adjusted, so re-applying a 1:2 bonus turned a +0.5% day
    into +101%."""
    bars = make_bars(n=10)
    ex = bars.index[5]
    actions = pd.DataFrame({"dividend": [0.0], "split_ratio": [2.0]},
                           index=pd.DatetimeIndex([ex], name="ex_date"))

    naive = adjusted_close(bars, actions)
    aware = adjusted_close(bars, actions, adjusted_for=frozenset({"split"}))

    assert abs(naive.pct_change().iloc[5]) > 0.9      # the phantom +100%
    np.testing.assert_allclose(aware, bars["close"])  # correctly a no-op


def test_as_of_excludes_later_actions():
    bars = make_bars(n=20)
    early, late = bars.index[5], bars.index[15]
    actions = pd.DataFrame(
        {"dividend": [0.0, 0.0], "split_ratio": [2.0, 2.0]},
        index=pd.DatetimeIndex([early, late], name="ex_date"))

    both = adjustment_factors(bars, actions, as_of=bars.index[-1])
    one = adjustment_factors(bars, actions, as_of=bars.index[10])

    assert both.iloc[0] == pytest.approx(0.25)     # two 1:2 splits applied
    assert one.iloc[0] == pytest.approx(0.5)       # only the first


def test_later_actions_do_not_change_earlier_returns():
    """Back-adjustment for an action after a window rescales it uniformly, so
    returns are invariant. This is why a fixed window reproduces."""
    bars = make_bars(n=40)
    late = bars.index[35]
    actions = pd.DataFrame({"dividend": [0.0], "split_ratio": [2.0]},
                           index=pd.DatetimeIndex([late], name="ex_date"))

    before = adjusted_close(bars, actions, as_of=bars.index[30]).iloc[:30]
    after = adjusted_close(bars, actions, as_of=bars.index[-1]).iloc[:30]

    assert not np.allclose(before, after)                    # levels differ
    np.testing.assert_allclose(before.pct_change().dropna(),
                               after.pct_change().dropna())  # returns do not


def test_reconciliation_error_detects_a_divergence():
    bars = make_bars(n=50)
    a = bars["close"]
    b = a.copy()
    b.iloc[20] *= 1.05
    assert reconciliation_error(a, a) == pytest.approx(0.0, abs=1e-15)
    assert reconciliation_error(a, b) > 0.04


# --------------------------------------------------------------------------- #
# Quality gates
# --------------------------------------------------------------------------- #

def test_clean_series_passes_every_gate():
    bars = make_bars()
    report = validate(make_fetch(bars), bars["close"])
    assert report.ok
    assert not [c for c in report.failed if c.severity is Severity.ERROR]


def test_short_history_is_blocking():
    bars = make_bars(n=10)
    report = validate(make_fetch(bars), bars["close"])
    assert not report.ok
    assert any(c.name == "min_observations" for c in report.blocking)


def test_null_and_nonpositive_close_are_blocking():
    bars = make_bars()
    bars.loc[bars.index[3], "close"] = np.nan
    bars.loc[bars.index[4], "close"] = -1.0
    report = validate(make_fetch(bars), bars["close"])
    names = {c.name for c in report.blocking}
    assert {"no_null_close", "positive_prices"} & names


def test_stale_prices_are_flagged():
    """A vendor replaying its last known price passed the old 'at least 60
    rows' check without complaint."""
    bars = make_bars()
    bars.iloc[10:20, bars.columns.get_loc("close")] = bars["close"].iloc[9]
    report = validate(make_fetch(bars), bars["close"])
    stale = next(c for c in report.checks if c.name == "no_stale_prices")
    assert not stale.passed and stale.n_affected >= 9
    assert report.ok        # a warning, not a drop


def test_extreme_return_is_flagged():
    bars = make_bars()
    close = bars["close"].copy()
    close.iloc[50] *= 2.0
    report = validate(make_fetch(bars), close)
    check = next(c for c in report.checks if c.name == "no_extreme_returns")
    assert not check.passed


def test_duplicate_sessions_are_blocking():
    bars = make_bars(n=100)
    bars = pd.concat([bars, bars.iloc[[50]]]).sort_index()
    report = validate(make_fetch(bars), bars["close"])
    assert any(c.name == "no_duplicate_sessions" for c in report.blocking)


def test_panel_truncation_reports_lost_history():
    first = {"OLD.NS": pd.Timestamp("2020-01-01"),
             "NEW.NS": pd.Timestamp("2024-06-01")}
    lost = panel_truncation(first, pd.Timestamp("2024-06-01"))
    assert lost and lost[0][0] == "OLD.NS" and lost[0][1] > 1000


# --------------------------------------------------------------------------- #
# Calendar
# --------------------------------------------------------------------------- #

def test_coverage_flags_a_long_gap():
    idx = pd.bdate_range("2024-01-01", periods=60)
    holed = idx.delete(range(20, 30))          # ten missing weekdays
    assert coverage(holed).suspicious


def test_coverage_tolerates_holiday_length_gaps():
    idx = pd.bdate_range("2024-01-01", periods=60)
    assert not coverage(idx.delete(range(20, 22))).suspicious


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #

def test_write_is_idempotent(tmp_path):
    store = PriceStore(tmp_path, seed=False)
    fetch = make_fetch(make_bars(n=100))

    store.write(fetch)
    first = len(store.read_prices("TEST.NS"))
    store.write(fetch)
    store.write(fetch)

    assert len(store.read_prices("TEST.NS")) == first


def test_upsert_merges_new_sessions(tmp_path):
    store = PriceStore(tmp_path, seed=False)
    bars = make_bars(n=100)
    store.write(make_fetch(bars.iloc[:60]))
    store.write(make_fetch(bars.iloc[40:]))
    assert len(store.read_prices("TEST.NS")) == 100


def test_restatement_is_detected(tmp_path):
    """A value that moves on a date we already stored is a vendor
    restatement, and the manifest has to record that it happened."""
    store = PriceStore(tmp_path, seed=False)
    bars = make_bars(n=100)
    store.write(make_fetch(bars))

    revised = bars.copy()
    revised.iloc[10, revised.columns.get_loc("close")] *= 1.02
    stats = store.write(make_fetch(revised))

    assert stats.rows_changed == 1


def test_reingest_reports_no_false_restatements(tmp_path):
    store = PriceStore(tmp_path, seed=False)
    fetch = make_fetch(make_bars(n=100))
    store.write(fetch)
    assert store.write(fetch).rows_changed == 0


def test_adjusted_for_survives_the_round_trip(tmp_path):
    """Losing this on a cache hit silently reintroduced double-adjustment."""
    store = PriceStore(tmp_path, seed=False)
    bars = make_bars(n=100)
    store.write(make_fetch(bars, adjusted_for=frozenset({"split"})))
    loaded = store.load("TEST.NS", bars.index[0].date(), bars.index[-1].date())
    assert loaded is not None
    assert loaded.adjusted_for == frozenset({"split"})


def test_load_returns_only_value_columns(tmp_path):
    store = PriceStore(tmp_path, seed=False)
    bars = make_bars(n=100)
    store.write(make_fetch(bars))
    loaded = store.load("TEST.NS", bars.index[0].date(), bars.index[-1].date())
    assert set(loaded.bars.columns) == {"open", "high", "low", "close", "volume"}


def test_load_misses_when_cache_starts_too_late(tmp_path):
    store = PriceStore(tmp_path, seed=False)
    store.write(make_fetch(make_bars(n=100, start="2024-06-01")))
    assert store.load("TEST.NS", dt.date(2020, 1, 1), dt.date(2025, 1, 1)) is None


def test_raw_partitions_are_immutable(tmp_path):
    """Raw is the replay log: a second ingest on another date must not
    overwrite what the first one recorded."""
    store = PriceStore(tmp_path, seed=False)
    bars = make_bars(n=100)
    store.write(make_fetch(bars))

    later = PriceFetch("TEST.NS", "test", dt.datetime(2020, 1, 2), bars,
                       make_fetch(bars).actions, frozenset())
    store.write(later)

    raw_files = list((tmp_path / "raw").rglob("*.parquet"))
    assert len(raw_files) == 2


def test_manifest_is_written(tmp_path):
    store = PriceStore(tmp_path, seed=False)
    path = store.write_manifest("abc123", {"run_id": "abc123", "rows": 10})
    assert path.exists() and "abc123" in path.read_text(encoding="utf-8")


def test_load_misses_when_cache_stops_short(tmp_path):
    """A cache that starts early enough but ends before the requested window
    must not be served: without this check a seeded lake would keep returning
    the same stale window forever and never pick up a new session."""
    store = PriceStore(tmp_path, seed=False)
    bars = make_bars(n=100, start="2024-01-01")
    store.write(make_fetch(bars))

    last = bars.index[-1].date()
    assert store.load("TEST.NS", bars.index[0].date(), last) is not None
    assert store.load("TEST.NS", bars.index[0].date(),
                      last + dt.timedelta(days=60)) is None


def test_weekend_does_not_invalidate_the_cache(tmp_path):
    """The counterpart: no trading sessions were missed, so no refetch."""
    store = PriceStore(tmp_path, seed=False)
    bars = make_bars(n=100, start="2024-01-01")
    store.write(make_fetch(bars))

    friday = bars.index[-1].date()
    assert friday.weekday() == 4, "fixture should end on a Friday"
    for extra in (1, 2):          # Saturday, Sunday
        assert store.load("TEST.NS", bars.index[0].date(),
                          friday + dt.timedelta(days=extra)) is not None


def test_provisional_depends_on_settlement_not_calendar_date(tmp_path):
    """A bar fetched after the exchange settled is final, even though the fetch
    shares a calendar date with the session."""
    from quantfolio.data.store import is_provisional
    session = dt.date(2026, 8, 21)
    mid = dt.datetime(2026, 8, 21, 8, 0, tzinfo=dt.UTC)   # 13:30 IST
    after = dt.datetime(2026, 8, 21, 14, 0, tzinfo=dt.UTC)  # 19:30 IST
    assert is_provisional(session, mid)
    assert not is_provisional(session, after)
