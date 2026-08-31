"""The four dashboard sections.

Each takes an `Analytics` and draws. No calculation happens here -- if a number
is not already on the bundle, it does not belong on the page.

These will migrate into `quantfolio/features/` one at a time, the way rolling
volatility already has. Until then their copy lives at the top of this file
rather than inline at the call sites.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
import streamlit as st

from .. import charts, ui
from ..analytics import Analytics, CovarianceEstimator, RebalanceMode
from ..features import rolling_volatility as rvol
from . import constants as C
from .shell import chart_card, table_view

__all__ = ["frontier", "holdings", "overview", "risk"]

# --------------------------------------------------------------------------- #
# Copy
# --------------------------------------------------------------------------- #

OVERVIEW_TITLE: Final[str] = "Portfolio Overview"
RISK_TITLE: Final[str] = "Risk Analysis"
HOLDINGS_TITLE: Final[str] = "Holdings Analysis"
FRONTIER_TITLE: Final[str] = "Efficient Frontier"

CUMULATIVE_SUB: Final[str] = (
    "Both series rebased to 0% at the start of the window, so a single axis is "
    "honest."
)
VAR_SUB: Final[str] = (
    "Historical VaR is a quantile of this shape — no normality assumed, which "
    "is the point."
)
CORRELATION_SUB: Final[str] = (
    "Fixed −1…+1 scale with a neutral midpoint, so 'uncorrelated' reads as "
    "nothing."
)
RISK_CONTRIB_SUB: Final[str] = (
    "Euler decomposition: each holding's share of total portfolio volatility."
)
FRONTIER_SUB: Final[str] = (
    "Cloud shaded by Sharpe. The solid curve is the solved long-only frontier; "
    "the thin ray is the capital market line from the risk-free rate through "
    "the tangency portfolio."
)
THIN_DATA_NOTE: Final[str] = (
    "Only <strong>{obs:.1f}</strong> observations per asset back this "
    "covariance estimate, and the optimiser is sensitive to its noisiest "
    "entries. Ledoit–Wolf shrinkage (sidebar → Model) measurably improves "
    "out-of-sample results in this regime."
)
OPTIMA_EXPANDER: Final[str] = "Optimal weights — and apply them"
OPTIMA_CAVEAT: Final[str] = (
    "These are in-sample optima: they describe the window you selected, not "
    "the future. Treat them as a diagnostic of how far the current mix sits "
    "from the frontier, not as advice."
)
APPLY_MAX_SHARPE: Final[str] = "Apply max-Sharpe weights"
APPLY_MIN_VOL: Final[str] = "Apply min-volatility weights"

#: Fewer tail observations than this and the VaR estimate deserves a caveat.
THIN_TAIL_THRESHOLD: Final[int] = 20
#: Below this many observations per asset, shrinkage measurably helps.
THIN_DATA_THRESHOLD: Final[float] = 4.0

_PERCENT = 100.0


# --------------------------------------------------------------------------- #
# 1 -- Overview
# --------------------------------------------------------------------------- #

def overview(a: Analytics, benchmark: str) -> None:
    p = a.performance

    policy = p.rebalance.label.lower()
    if p.rebalance is not RebalanceMode.BUY_HOLD:
        policy += f" · {p.turnover_annual:.0%} turnover/yr @ {p.cost_bps:.0f} bps"
    ui.section(1, OVERVIEW_TITLE,
               f"{p.years:.1f} years · {len(a.portfolio_returns):,} sessions "
               f"· {policy}")

    cols = st.columns(6, gap="small")
    excess = p.total_return - p.benchmark_total_return
    cagr_gap = p.cagr - p.benchmark_cagr
    vol_gap = p.ann_volatility - p.benchmark_ann_volatility

    with cols[0]:
        ui.metric("Total return", ui.fmt_pct(p.total_return), icon="wallet",
                  delta=ui.fmt_pct(excess, signed=True),
                  direction="up" if excess >= 0 else "down",
                  foot=f"vs {benchmark}")
    with cols[1]:
        ui.metric("Annualised return", ui.fmt_pct(p.cagr), icon="trending-up",
                  delta=ui.fmt_pct(cagr_gap, signed=True),
                  direction="up" if cagr_gap >= 0 else "down",
                  foot="CAGR vs benchmark")
    with cols[2]:
        ui.metric("Annualised volatility", ui.fmt_pct(p.ann_volatility),
                  icon="activity", delta=ui.fmt_pct(vol_gap, signed=True),
                  direction="down" if vol_gap <= 0 else "up",
                  foot="lower is calmer")
    with cols[3]:
        ui.metric("Sharpe ratio", ui.fmt_ratio(p.sharpe), icon="gauge",
                  foot=f"excess of {ui.fmt_pct(a.risk_free)} risk-free")
    with cols[4]:
        ui.metric("Sortino ratio", ui.fmt_ratio(p.sortino), icon="shield",
                  foot="downside deviation only")
    with cols[5]:
        ui.metric("Maximum drawdown", ui.fmt_pct(p.max_drawdown),
                  icon="trend-down-arrow", delta=f"{p.max_dd_days}d",
                  direction="down", foot=f"trough {p.max_dd_trough:%b %Y}")

    st.write("")
    left, right = st.columns([2.6, 1], gap="small")
    with left:
        chart_card(charts.cumulative_return(a, benchmark),
                   f"Portfolio vs {benchmark}", "trending-up",
                   key="cum", sub=CUMULATIVE_SUB)
    with right, st.container(border=True):
        ui.card_head("Allocation", "grid")
        donut = charts.weight_donut(a)
        st.plotly_chart(donut.fig, width="stretch",
                        config=C.PLOTLY_CONFIG, key="donut")
        table_view(donut.table)
        c1, c2 = st.columns(2)
        with c1:
            ui.metric("Calmar", ui.fmt_ratio(p.calmar), icon="scale",
                      foot="CAGR ÷ max drawdown", tight=True)
        with c2:
            ui.metric("Beta", ui.fmt_ratio(p.portfolio_beta), icon="target",
                      foot=f"vs {benchmark}", tight=True)


# --------------------------------------------------------------------------- #
# 2 -- Risk
# --------------------------------------------------------------------------- #

def risk(a: Analytics) -> None:
    r = a.risk
    conf = f"{r.confidence * _PERCENT:.0f}%"
    ui.section(2, RISK_TITLE, f"historical VaR at {conf} confidence")

    thin = r.tail_count_daily < THIN_TAIL_THRESHOLD
    cols = st.columns(4, gap="small")

    with cols[0]:
        ui.metric(f"Daily VaR ({conf})", ui.fmt_pct(r.var_daily, 2), icon="alert",
                  foot=f"from {r.tail_count_daily} tail obs "
                       f"of {r.n_observations:,}")
    with cols[1]:
        ui.metric(f"Daily CVaR ({conf})", ui.fmt_pct(r.cvar_daily, 2),
                  icon="alert", delta="thin tail" if thin else None,
                  direction="down" if thin else "flat",
                  foot=f"mean of {r.tail_count_daily} observations")
    with cols[2]:
        ui.metric(f"Monthly VaR ({conf})", ui.fmt_pct(r.var_monthly, 2),
                  icon="calendar",
                  foot=f"21-day overlapping · {r.tail_count_monthly} tail obs")
    with cols[3]:
        rel = (r.var_daily / r.var_daily_benchmark
               if r.var_daily_benchmark else np.nan)
        safer = rel <= 1
        ui.metric("VaR vs benchmark", ui.fmt_ratio(rel) + "×", icon="scale",
                  direction="down" if safer else "up",
                  delta="safer" if safer else "riskier",
                  foot="portfolio ÷ index daily VaR")

    st.write("")
    left, right = st.columns(2, gap="small")
    with left:
        chart_card(charts.drawdown(a), "Drawdown over time",
                   "trend-down-arrow", key="dd")
    with right:
        rvol.render(r.rolling, a.benchmark_returns.name, chart_card)

    chart_card(charts.var_distribution(a), "Daily return distribution",
               "candles", key="var", sub=VAR_SUB)


# --------------------------------------------------------------------------- #
# 3 -- Holdings
# --------------------------------------------------------------------------- #

def holdings(a: Analytics, benchmark: str) -> None:
    h = a.holdings

    note = (f"{len(a.labels)} holdings · σ {ui.fmt_pct(h.portfolio_sigma)} · "
            f"{h.estimator.label} covariance")
    if h.shrinkage > 0:
        note += f" (δ {h.shrinkage:.2f})"
    note += f" · T/N {h.obs_per_asset:.0f}"
    ui.section(3, HOLDINGS_TITLE, note)

    if (h.obs_per_asset < THIN_DATA_THRESHOLD
            and h.estimator is CovarianceEstimator.SAMPLE):
        ui.note(THIN_DATA_NOTE.format(obs=h.obs_per_asset), warn=True)

    left, right = st.columns([1, 1.15], gap="small")
    with left:
        chart_card(charts.correlation_heatmap(a), "Correlation matrix", "grid",
                   key="corr", sub=CORRELATION_SUB)
    with right:
        chart_card(charts.risk_contribution(a),
                   "Risk contribution vs capital weight", "scale",
                   key="rc", sub=RISK_CONTRIB_SUB)

    chart_card(charts.beta_bars(a, benchmark), f"Beta vs {benchmark}",
               "target", key="beta")


# --------------------------------------------------------------------------- #
# 4 -- Efficient frontier
# --------------------------------------------------------------------------- #

def frontier(a: Analytics, apply_weights) -> None:
    """`apply_weights` is the sidebar callback that writes solved weights back
    into the inputs -- injected so this module never touches session state."""
    f = a.frontier
    ui.section(4, FRONTIER_TITLE,
               f"{f.n_portfolios:,} simulated portfolios · {a.engine_label}")

    with st.container(border=True):
        ui.card_head("Mean-variance opportunity set", "scatter", sub=FRONTIER_SUB)
        chart = charts.efficient_frontier(a)
        st.plotly_chart(chart.fig, width="stretch",
                        config=C.PLOTLY_CONFIG, key="frontier")
        ui.chart_caption(chart.caption)
        table_view(chart.table)

        _frontier_metrics(f)
        _optimal_weights(a, f, apply_weights)


def _frontier_metrics(f) -> None:
    cur_vol, cur_ret, cur_sharpe = f.current
    ms_vol, ms_ret, ms_sharpe = f.max_sharpe
    mv_vol, mv_ret, mv_sharpe = f.min_vol

    st.write("")
    cols = st.columns(3, gap="small")
    with cols[0]:
        ui.metric("Your portfolio", ui.fmt_ratio(cur_sharpe), icon="wallet",
                  foot=f"μ {ui.fmt_pct(cur_ret)} · σ {ui.fmt_pct(cur_vol)}",
                  tight=True)
    with cols[1]:
        gap = ms_sharpe - cur_sharpe
        ui.metric("Maximum Sharpe", ui.fmt_ratio(ms_sharpe), icon="spark",
                  delta=ui.fmt_ratio(gap, 2) if np.isfinite(gap) else None,
                  direction="up" if gap > 0 else "flat",
                  foot=f"μ {ui.fmt_pct(ms_ret)} · σ {ui.fmt_pct(ms_vol)}",
                  tight=True)
    with cols[2]:
        ui.metric("Minimum volatility", ui.fmt_ratio(mv_sharpe), icon="shield",
                  delta=ui.fmt_pct(mv_vol - cur_vol, signed=True),
                  direction="down" if mv_vol <= cur_vol else "up",
                  foot=f"μ {ui.fmt_pct(mv_ret)} · σ {ui.fmt_pct(mv_vol)}",
                  tight=True)


def _optimal_weights(a: Analytics, f, apply_weights) -> None:
    with st.expander(OPTIMA_EXPANDER):
        table = pd.DataFrame({
            "Holding": a.labels,
            "Current (%)": (a.weights * _PERCENT).round(2),
            "Max Sharpe (%)": (f.max_sharpe_weights * _PERCENT).round(2),
            "Min volatility (%)": (f.min_vol_weights * _PERCENT).round(2),
        })
        st.dataframe(table, width="stretch", hide_index=True)

        left, right, _ = st.columns([1, 1, 2], gap="small")
        left.button(APPLY_MAX_SHARPE, width="stretch", type="primary",
                    disabled=not f.tangency_defined,
                    on_click=apply_weights, args=(f.max_sharpe_weights,))
        right.button(APPLY_MIN_VOL, width="stretch",
                     on_click=apply_weights, args=(f.min_vol_weights,))
        st.caption(OPTIMA_CAVEAT)
