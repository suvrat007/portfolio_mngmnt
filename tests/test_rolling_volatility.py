"""The rolling-volatility feature, tested in isolation.

Note what this file does not need: no Streamlit runtime, no MarketData, no
network, no `compute()` from analytics. A feature package that can only be
exercised through the whole app is not really a module.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantfolio.features import rolling_volatility as rvol
from quantfolio.features.rolling_volatility import constants as C


@pytest.fixture
def sample():
    """250 sessions of returns for a portfolio and a benchmark."""
    rng = np.random.default_rng(7)
    index = pd.bdate_range("2024-01-01", periods=250, name="session_date")
    port = rng.normal(0.0004, 0.011, 250)
    bench = rng.normal(0.0003, 0.008, 250)
    return port, bench, index


# --------------------------------------------------------------------------- #
# compute
# --------------------------------------------------------------------------- #

def test_returns_annualised_series_indexed_by_session(sample):
    port, bench, index = sample
    result = rvol.compute(port, bench, index, C.WINDOW_DEFAULT)

    assert result.window == C.WINDOW_DEFAULT
    assert len(result.portfolio) == len(index)
    assert result.portfolio.index.equals(index)


def test_leading_window_is_nan(sample):
    """A trailing window cannot exist before it has filled."""
    port, bench, index = sample
    result = rvol.compute(port, bench, index, 30)

    assert result.portfolio.iloc[:29].isna().all()
    assert result.portfolio.iloc[29:].notna().all()


def test_annualisation_is_applied_once(sample):
    """The kernel returns daily sigma; this feature scales it by sqrt(252)."""
    port, bench, index = sample
    result = rvol.compute(port, bench, index, 30)

    daily = pd.Series(port).rolling(30).std(ddof=C.DDOF)
    expected = daily.iloc[-1] * np.sqrt(C.ANNUALISATION)
    assert result.portfolio.iloc[-1] == pytest.approx(expected, rel=1e-10)


def test_window_is_clamped_to_the_sample(sample):
    """Asking for more window than history is a user mistake, not a crash."""
    port, bench, index = sample
    result = rvol.compute(port[:40], bench[:40], index[:40], 120)

    assert result.window == 40
    assert np.isfinite(result.portfolio.iloc[-1])


def test_mean_ignores_the_leading_nans(sample):
    port, bench, index = sample
    result = rvol.compute(port, bench, index, 30)

    assert np.isfinite(result.mean)
    assert result.mean == pytest.approx(
        np.nanmean(result.portfolio.to_numpy()), rel=1e-12)


def test_latest_is_the_last_reading(sample):
    port, bench, index = sample
    result = rvol.compute(port, bench, index, 30)
    assert result.latest == pytest.approx(result.portfolio.iloc[-1])


def test_a_calmer_series_reports_lower_volatility(sample):
    """Sanity: half the dispersion, roughly half the volatility."""
    _, _, index = sample
    rng = np.random.default_rng(11)
    loud = rng.normal(0.0, 0.020, 250)
    calm = rng.normal(0.0, 0.010, 250)

    result = rvol.compute(loud, calm, index, 60)
    assert result.portfolio.iloc[-1] > result.benchmark.iloc[-1]


# --------------------------------------------------------------------------- #
# chart
# --------------------------------------------------------------------------- #

def test_chart_has_two_series_and_a_table_twin(sample):
    port, bench, index = sample
    chart = rvol.build_chart(rvol.compute(port, bench, index, 30), "Nifty 50")

    assert len(chart.fig.data) == 2
    assert {t.name for t in chart.fig.data} == {C.PORTFOLIO_NAME, "Nifty 50"}
    assert not chart.table.empty
    assert chart.caption


def test_chart_table_drops_the_unfilled_window(sample):
    port, bench, index = sample
    chart = rvol.build_chart(rvol.compute(port, bench, index, 30), "Nifty 50")
    assert len(chart.table) == len(index) - 29


def test_chart_labels_report_the_clamped_window(sample):
    """If the window was clamped, every label must say so -- otherwise the
    card claims a window the data never had."""
    port, bench, index = sample
    result = rvol.compute(port[:40], bench[:40], index[:40], 120)
    chart = rvol.build_chart(result, "Nifty 50")

    assert "40" in chart.caption
    assert "40" in rvol.card_title(result)
    assert "120" not in chart.caption
