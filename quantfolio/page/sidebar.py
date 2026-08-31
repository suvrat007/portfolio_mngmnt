"""The sidebar: every input the page takes, and the dict it hands back.

Reads widgets, returns plain values. It does not fetch, calculate or draw --
`main()` takes the dict from here and passes it on.
"""

from __future__ import annotations

import datetime as dt
from typing import Final

import numpy as np
import streamlit as st

from .. import __version__, engine, ui
from ..analytics import CovarianceEstimator, RebalanceMode
from ..config import (
    BENCHMARKS,
    DEFAULT_BENCHMARK,
    DEFAULT_LOOKBACK_YEARS,
    DEFAULT_N_PORTFOLIOS,
    DEFAULT_RISK_FREE,
    DEFAULT_SEED,
    DEFAULT_TICKERS,
    DEFAULT_VAR_CONFIDENCE,
)
from ..data import display_symbol, parse_tickers
from ..features import rolling_volatility as rvol
from . import constants as C

__all__ = ["render"]

# --------------------------------------------------------------------------- #
# Copy and widget bounds. Everything the sidebar says lives here.
# --------------------------------------------------------------------------- #

TICKERS_LABEL: Final[str] = "NSE ticker symbols"
TICKERS_HELP: Final[str] = (
    "Comma, space or newline separated. The .NS suffix is added automatically "
    "— RELIANCE and RELIANCE.NS both work."
)
TICKERS_PLACEHOLDER: Final[str] = "RELIANCE, TCS, HDFCBANK"
TICKERS_HEIGHT: Final[int] = 88
TICKERS_EMPTY_HINT: Final[str] = "Add at least one ticker to begin."

WEIGHT_MIN: Final[float] = 0.0
WEIGHT_MAX: Final[float] = 100.0
WEIGHT_STEP: Final[float] = 1.0
WEIGHT_FORMAT: Final[str] = "%.2f"
WEIGHT_DECIMALS: Final[int] = 4
RESET_WEIGHTS_LABEL: Final[str] = "Reset to equal weight"

LOOKBACK_PRESETS: Final[list[str]] = ["1Y", "3Y", "5Y", "10Y", "Custom"]
LOOKBACK_YEARS: Final[dict[str, int]] = {"1Y": 1, "3Y": 3, "5Y": 5, "10Y": 10}
LOOKBACK_DEFAULT: Final[str] = "3Y"
CUSTOM_PRESET: Final[str] = "Custom"
DATE_FROM_LABEL: Final[str] = "From"
DATE_TO_LABEL: Final[str] = "To"
WINDOW_CAPTION: Final[str] = "{start:%d %b %Y} → {end:%d %b %Y}"

REBALANCE_LABEL: Final[str] = "Rebalancing policy"
REBALANCE_HELP: Final[str] = (
    "How the book is maintained. Daily assumes you trade back to target every "
    "session — convenient arithmetic, but it implies enormous turnover that a "
    "costless model never charges you for."
)
COST_LABEL: Final[str] = "Round-trip cost (bps)"
COST_HELP: Final[str] = (
    "Charged against turnover on each rebalance. Indian equity all-in costs "
    "land near 15 bps round trip for retail size."
)
COST_DEFAULT: Final[float] = 15.0
COST_MIN: Final[float] = 0.0
COST_MAX: Final[float] = 200.0

BENCHMARK_LABEL: Final[str] = "Benchmark index"

ASSUMPTIONS_LABEL: Final[str] = "Assumptions"
RISK_FREE_LABEL: Final[str] = "Risk-free rate (annual %)"
RISK_FREE_HELP: Final[str] = (
    "Used for Sharpe, Sortino and the tangency portfolio. Defaults to roughly "
    "the Indian 10Y G-Sec."
)
RISK_FREE_MAX: Final[float] = 25.0
RISK_FREE_STEP: Final[float] = 0.25

VAR_LABEL: Final[str] = "VaR confidence"
VAR_OPTIONS: Final[list[float]] = [0.90, 0.95, 0.975, 0.99]

PORTFOLIOS_LABEL: Final[str] = "Monte-Carlo portfolios"
PORTFOLIOS_OPTIONS: Final[list[int]] = [
    1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000,
]

SEED_LABEL: Final[str] = "Random seed"
SEED_HELP: Final[str] = (
    "Fixed seed keeps the cloud reproducible between reruns and between "
    "backends."
)
SEED_MAX: Final[int] = 2**31 - 1

ESTIMATOR_LABEL: Final[str] = "Covariance estimator"
ESTIMATOR_HELP: Final[str] = (
    "Ledoit-Wolf shrinks the sample covariance toward a constant-correlation "
    "target. It earns its keep when there is little data per asset (T/N below "
    "~4); with a long window and few holdings it barely moves the answer."
)

MAX_WEIGHT_LABEL: Final[str] = "Max weight per holding (optima)"
MAX_WEIGHT_HELP: Final[str] = (
    "Caps the solved max-Sharpe and minimum-volatility portfolios. The "
    "Monte-Carlo cloud stays uncapped — it is the unconstrained opportunity set."
)
MAX_WEIGHT_MIN: Final[int] = 10
MAX_WEIGHT_MAX: Final[int] = 100
MAX_WEIGHT_STEP: Final[int] = 5
MAX_WEIGHT_FORMAT: Final[str] = "%d%%"

BACKEND_LABEL: Final[str] = "Backend"
BACKEND_NAMES: Final[dict[str, str]] = {"native": "C++ core", "numpy": "NumPy"}
BACKEND_BUILD_HINT: Final[str] = "Build the native core: `python cpp/build.py`"

GROUPS: Final[dict[str, tuple[str, str]]] = {
    "holdings": ("Holdings", "layers"),
    "weights": ("Portfolio weights", "sliders"),
    "window": ("Window", "calendar"),
    "rebalancing": ("Rebalancing", "scale"),
    "benchmark": ("Benchmark", "target"),
    "model": ("Model", "sliders"),
    "compute": ("Compute", "cpu"),
}

_PERCENT = 100.0


# --------------------------------------------------------------------------- #
# Callbacks -- the only place widget state is written
# --------------------------------------------------------------------------- #

def _equalise_weights() -> None:
    """Writing widget state is legal here: callbacks run before the rerun."""
    symbols = st.session_state.get(C.ACTIVE_SYMBOLS_KEY, [])
    if symbols:
        share = round(_PERCENT / len(symbols), WEIGHT_DECIMALS)
        for symbol in symbols:
            st.session_state[C.WEIGHT_KEY.format(symbol)] = share


def apply_weights(weights: np.ndarray) -> None:
    """Write solved optimal weights back into the inputs."""
    symbols = st.session_state.get(C.ACTIVE_SYMBOLS_KEY, [])
    # strict=False on purpose: the ticker list can change between the run that
    # produced these weights and this callback.
    for symbol, weight in zip(symbols, weights, strict=False):
        st.session_state[C.WEIGHT_KEY.format(symbol)] = round(
            float(weight) * _PERCENT, WEIGHT_DECIMALS)


# --------------------------------------------------------------------------- #
# Blocks
# --------------------------------------------------------------------------- #

def _date_range(preset: str) -> tuple[dt.date, dt.date]:
    today = dt.date.today()
    years = LOOKBACK_YEARS.get(preset, DEFAULT_LOOKBACK_YEARS)
    try:
        start = today.replace(year=today.year - years)
    except ValueError:                    # 29 Feb
        start = today.replace(year=today.year - years, day=28)
    return start, today


def _holdings() -> list[str]:
    ui.sidebar_group(*GROUPS["holdings"])
    raw = st.text_area(
        TICKERS_LABEL,
        value=st.session_state.get(C.TICKER_TEXT_KEY, ", ".join(DEFAULT_TICKERS)),
        key=C.TICKER_TEXT_KEY,
        height=TICKERS_HEIGHT,
        help=TICKERS_HELP,
        placeholder=TICKERS_PLACEHOLDER,
    )
    symbols = parse_tickers(raw)
    st.session_state[C.ACTIVE_SYMBOLS_KEY] = symbols
    return symbols


def _weights(symbols: list[str]) -> dict[str, float]:
    ui.sidebar_group(*GROUPS["weights"])
    equal = round(_PERCENT / len(symbols), WEIGHT_DECIMALS)

    weights: dict[str, float] = {}
    for symbol in symbols:
        key = C.WEIGHT_KEY.format(symbol)
        # Seed the default before the widget exists, then let `key` drive it.
        # Passing both `value=` and `key=` gives two sources of truth that
        # disagree the moment a callback writes the key.
        if key not in st.session_state:
            st.session_state[key] = equal

        label, field = st.columns([1.05, 1], gap="small")
        with label:
            ui.weight_symbol(display_symbol(symbol))
        weights[symbol] = field.number_input(
            f"Weight for {display_symbol(symbol)}",
            min_value=WEIGHT_MIN, max_value=WEIGHT_MAX, step=WEIGHT_STEP,
            key=key, label_visibility="collapsed", format=WEIGHT_FORMAT,
        )

    ui.allocation_total(sum(weights.values()))
    st.button(RESET_WEIGHTS_LABEL, on_click=_equalise_weights, width="stretch")
    return weights


def _window() -> tuple[dt.date, dt.date]:
    ui.sidebar_group(*GROUPS["window"])
    preset = st.segmented_control(
        "Lookback", LOOKBACK_PRESETS,
        default=st.session_state.get(C.PRESET_KEY, LOOKBACK_DEFAULT),
        key=C.PRESET_KEY, label_visibility="collapsed",
    ) or LOOKBACK_DEFAULT

    if preset == CUSTOM_PRESET:
        default_start, default_end = _date_range(LOOKBACK_DEFAULT)
        left, right = st.columns(2, gap="small")
        start = left.date_input(DATE_FROM_LABEL, value=default_start,
                                max_value=dt.date.today(), key="_start")
        end = right.date_input(DATE_TO_LABEL, value=default_end,
                               max_value=dt.date.today(), key="_end")
        return start, end

    start, end = _date_range(preset)
    st.caption(WINDOW_CAPTION.format(start=start, end=end))
    return start, end


def _rebalancing() -> tuple[RebalanceMode, float]:
    ui.sidebar_group(*GROUPS["rebalancing"])
    mode = st.selectbox(
        REBALANCE_LABEL, list(RebalanceMode),
        index=list(RebalanceMode).index(RebalanceMode.BUY_HOLD),
        format_func=lambda m: m.label,
        key="_rebalance", label_visibility="collapsed", help=REBALANCE_HELP,
    )
    cost = st.number_input(
        COST_LABEL, min_value=COST_MIN, max_value=COST_MAX,
        value=COST_DEFAULT, step=1.0, format="%.0f",
        disabled=mode is RebalanceMode.BUY_HOLD, help=COST_HELP,
    )
    return mode, float(cost)


def _model_assumptions() -> dict:
    ui.sidebar_group(*GROUPS["model"])
    with st.expander(ASSUMPTIONS_LABEL, expanded=False):
        risk_free = st.number_input(
            RISK_FREE_LABEL, min_value=0.0, max_value=RISK_FREE_MAX,
            value=DEFAULT_RISK_FREE * _PERCENT, step=RISK_FREE_STEP,
            format="%.2f", help=RISK_FREE_HELP,
        ) / _PERCENT
        var_conf = st.select_slider(
            VAR_LABEL, options=VAR_OPTIONS, value=DEFAULT_VAR_CONFIDENCE,
            format_func=lambda v: f"{v * _PERCENT:.1f}%",
        )
        rolling_window = rvol.window_control()
        n_portfolios = st.select_slider(
            PORTFOLIOS_LABEL, options=PORTFOLIOS_OPTIONS,
            value=DEFAULT_N_PORTFOLIOS, format_func=lambda v: f"{v:,}",
        )
        seed = st.number_input(SEED_LABEL, min_value=0, max_value=SEED_MAX,
                               value=DEFAULT_SEED, step=1, help=SEED_HELP)
        estimator = st.selectbox(
            ESTIMATOR_LABEL, list(CovarianceEstimator), index=0,
            format_func=lambda e: e.label, help=ESTIMATOR_HELP,
        )
        max_weight = st.slider(
            MAX_WEIGHT_LABEL, min_value=MAX_WEIGHT_MIN, max_value=MAX_WEIGHT_MAX,
            value=MAX_WEIGHT_MAX, step=MAX_WEIGHT_STEP,
            format=MAX_WEIGHT_FORMAT, help=MAX_WEIGHT_HELP,
        ) / _PERCENT

    return {
        "risk_free": risk_free,
        "var_conf": var_conf,
        "rolling_window": rolling_window,
        "n_portfolios": int(n_portfolios),
        "seed": int(seed),
        "cov_estimator": estimator,
        "max_weight": float(max_weight),
    }


def _backend() -> None:
    ui.sidebar_group(*GROUPS["compute"])
    options = engine.available_backends()
    chosen = st.radio(
        BACKEND_LABEL, options,
        format_func=lambda o: BACKEND_NAMES.get(o, o),
        horizontal=True, label_visibility="collapsed",
        index=len(options) - 1 if "native" in options else 0,
        key="_backend",
    )
    st.caption(engine.use_backend(chosen).detail)
    if "native" not in options:
        st.caption(BACKEND_BUILD_HINT)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def render() -> dict:
    """Draw the sidebar and return every parameter the page needs."""
    with st.sidebar:
        ui.brand(C.BRAND_NAME, C.BRAND_SUBTITLE.format(version=__version__))

        symbols = _holdings()
        if not symbols:
            st.caption(TICKERS_EMPTY_HINT)
            return {"symbols": []}

        weights = _weights(symbols)
        start, end = _window()
        rebalance, cost_bps = _rebalancing()

        ui.sidebar_group(*GROUPS["benchmark"])
        benchmark = st.selectbox(
            BENCHMARK_LABEL, list(BENCHMARKS),
            index=list(BENCHMARKS).index(DEFAULT_BENCHMARK),
            key="_benchmark", label_visibility="collapsed",
        )

        params = _model_assumptions()
        _backend()

    return {
        "symbols": symbols,
        "weights_pct": weights,
        "start": start,
        "end": end,
        "benchmark": benchmark,
        "rebalance": rebalance,
        "cost_bps": cost_bps,
        **params,
    }
