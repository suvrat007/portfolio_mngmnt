"""The render sequence: input, fetch, compute, draw.

Read top to bottom and you have the whole page. Each step is one call; the
detail lives in the module that owns it.
"""

from __future__ import annotations

import numpy as np
import streamlit as st

from .. import engine, ui
from ..analytics import Analytics, compute
from ..config import TRADING_DAYS
from ..data import load_market_data, normalise_weights
from . import constants as C
from . import sections, sidebar
from .shell import empty_page, footer, quality_panel, render_issues

__all__ = ["run"]


@st.cache_data(show_spinner=False, max_entries=16,
               hash_funcs={"quantfolio.data.types.MarketData":
                           lambda m: (tuple(m.symbols), m.start, m.end,
                                      m.n_obs, m.vintage.fetched_at)})
def _cached_compute(market, weights_key: tuple, **kwargs) -> Analytics:
    """Streamlit re-runs the whole script on every widget change, so without
    this a nudge of the rolling-volatility slider re-solves the entire
    frontier. `weights_key` is a tuple because ndarray is unhashable."""
    return compute(market, np.asarray(weights_key, dtype=np.float64), **kwargs)


def _header(market, analytics: Analytics, benchmark: str, info) -> None:
    ui.page_header(
        C.PAGE_TITLE,
        f"{len(market.symbols)} NSE holdings benchmarked to {benchmark}",
        [
            ui.pill(f"{market.start:%d %b %Y} — {market.end:%d %b %Y}", "calendar"),
            ui.pill(market.vintage.label(), "database",
                    live=not market.vintage.provisional),
            ui.pill(f"{info.label} · {analytics.compute_ms:.0f} ms", "cpu",
                    live=info.is_native),
        ],
    )


def run() -> None:
    ui.inject_css()
    params = sidebar.render()

    if not params["symbols"]:
        empty_page(C.EMPTY_NO_HOLDINGS_TITLE, C.EMPTY_NO_HOLDINGS_BODY)
        return

    with st.spinner(C.SPINNER_FETCHING):
        market = load_market_data(params["symbols"], params["benchmark"],
                                  params["start"], params["end"])

    if market is None:
        empty_page(C.EMPTY_NO_DATA_TITLE, C.EMPTY_NO_DATA_BODY, icon="alert")
        return

    # Percent -> fraction, so `normalise_weights` only reports a real rescale.
    kept = {s: params["weights_pct"].get(s, 0.0) / 100.0 for s in market.symbols}
    weights, rescaled = normalise_weights(kept)
    ordered = np.array([weights[s] for s in market.symbols], dtype=np.float64)

    info = engine.describe()
    analytics = _cached_compute(
        market, tuple(ordered.tolist()),
        risk_free=params["risk_free"],
        var_confidence=params["var_conf"],
        rolling_window=params["rolling_window"],
        n_portfolios=params["n_portfolios"],
        seed=params["seed"],
        rebalance=params["rebalance"],
        cost_bps=params["cost_bps"],
        cov_estimator=params["cov_estimator"],
        max_weight=params["max_weight"],
    )

    _header(market, analytics, params["benchmark"], info)
    render_issues(market)
    if rescaled:
        ui.note(C.RESCALED_NOTE)
    quality_panel(market)

    sections.overview(analytics, params["benchmark"])
    sections.risk(analytics)
    sections.holdings(analytics, params["benchmark"])
    sections.frontier(analytics, sidebar.apply_weights)

    footer(as_of=market.vintage.as_of, engine_version=info.version,
           trading_days=TRADING_DAYS, seed=params["seed"])
