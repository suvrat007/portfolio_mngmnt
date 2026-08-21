"""Portfolio Risk Analytics -- Streamlit entry point: layout and wiring only.

    streamlit run app.py
"""

from __future__ import annotations

import datetime as dt
import html
from pathlib import Path

import numpy as np
import streamlit as st

from quantfolio import __version__, charts, engine, ui
from quantfolio.analytics import Analytics, CovarianceEstimator, RebalanceMode, compute
from quantfolio.config import (
    BENCHMARKS,
    DEFAULT_BENCHMARK,
    DEFAULT_LOOKBACK_YEARS,
    DEFAULT_N_PORTFOLIOS,
    DEFAULT_RISK_FREE,
    DEFAULT_ROLLING_WINDOW,
    DEFAULT_SEED,
    DEFAULT_TICKERS,
    DEFAULT_VAR_CONFIDENCE,
    TRADING_DAYS,
)
from quantfolio.data import (
    Severity,
    display_symbol,
    load_market_data,
    normalise_weights,
    parse_tickers,
)

_FAVICON = Path(__file__).resolve().parent / "assets" / "favicon.png"

st.set_page_config(
    page_title="Portfolio Risk Analytics",
    # A generated mark rather than an emoji: the default chart glyph renders in
    # full colour and reads louder than anything on the page.
    page_icon=str(_FAVICON) if _FAVICON.exists() else "•",
    layout="wide",
    initial_sidebar_state="expanded",
)

PLOTLY_CONFIG = {
    "displaylogo": False,
    "scrollZoom": True,
    "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
    "toImageButtonOptions": {"format": "png", "scale": 2,
                             "filename": "portfolio-analytics"},
}

WEIGHT_KEY = "w__{}"


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

def _equalise_weights() -> None:
    """Writing widget state is legal here: callbacks run before the rerun."""
    symbols = st.session_state.get("_active_symbols", [])
    if symbols:
        share = round(100.0 / len(symbols), 4)
        for sym in symbols:
            st.session_state[WEIGHT_KEY.format(sym)] = share


def _apply_weights(weights: np.ndarray) -> None:
    symbols = st.session_state.get("_active_symbols", [])
    # strict=False on purpose: the ticker list can change between the run
    # that produced these weights and this callback.
    for sym, w in zip(symbols, weights, strict=False):
        st.session_state[WEIGHT_KEY.format(sym)] = round(float(w) * 100.0, 4)


def _date_range(preset: str) -> tuple[dt.date, dt.date]:
    today = dt.date.today()
    years = {"1Y": 1, "3Y": 3, "5Y": 5, "10Y": 10}.get(preset, DEFAULT_LOOKBACK_YEARS)
    try:
        start = today.replace(year=today.year - years)
    except ValueError:                    # 29 Feb
        start = today.replace(year=today.year - years, day=28)
    return start, today


def sidebar() -> dict:
    with st.sidebar:
        ui.brand("Quantfolio", f"NSE risk analytics v{__version__}")

        # -- holdings ------------------------------------------------------ #
        ui.sidebar_group("Holdings", "layers")
        raw = st.text_area(
            "NSE ticker symbols",
            value=st.session_state.get("_ticker_text", ", ".join(DEFAULT_TICKERS)),
            key="_ticker_text",
            height=88,
            help="Comma, space or newline separated. The .NS suffix is added "
                 "automatically — RELIANCE and RELIANCE.NS both work.",
            placeholder="RELIANCE, TCS, HDFCBANK",
        )
        symbols = parse_tickers(raw)
        st.session_state["_active_symbols"] = symbols

        if not symbols:
            st.caption("Add at least one ticker to begin.")
            return {"symbols": []}

        # -- weights ------------------------------------------------------- #
        ui.sidebar_group("Portfolio weights", "sliders")
        equal = round(100.0 / len(symbols), 4)

        weights_pct: dict[str, float] = {}
        for sym in symbols:
            key = WEIGHT_KEY.format(sym)
            # Seed the default before the widget exists, then let `key` drive
            # it. Passing both `value=` and `key=` gives two sources of truth
            # that disagree the moment a callback writes the key.
            if key not in st.session_state:
                st.session_state[key] = equal

            cols = st.columns([1.05, 1], gap="small")
            cols[0].markdown(
                f'<div style="padding-top:.42rem;font-size:.8125rem;'
                f'color:#fafafa;font-weight:520">{display_symbol(sym)}</div>',
                unsafe_allow_html=True,
            )
            weights_pct[sym] = cols[1].number_input(
                f"Weight for {display_symbol(sym)}",
                min_value=0.0, max_value=100.0, step=1.0,
                key=key, label_visibility="collapsed", format="%.2f",
            )

        total = sum(weights_pct.values())
        colour = "#0ca30c" if abs(total - 100.0) < 0.05 else "#fab219"
        st.markdown(
            f'<div style="display:flex;justify-content:space-between;'
            f'font-size:.719rem;color:#71717a;margin:.35rem 0 .5rem">'
            f'<span>Total allocated</span>'
            f'<span style="color:{colour};font-weight:600">{total:.2f}%</span></div>',
            unsafe_allow_html=True,
        )
        st.button("Reset to equal weight", on_click=_equalise_weights,
                  width="stretch")

        # -- window & benchmark -------------------------------------------- #
        ui.sidebar_group("Window", "calendar")
        preset = st.segmented_control(
            "Lookback", ["1Y", "3Y", "5Y", "10Y", "Custom"],
            default=st.session_state.get("_preset", "3Y"), key="_preset",
            label_visibility="collapsed",
        ) or "3Y"

        if preset == "Custom":
            default_start, default_end = _date_range("3Y")
            c1, c2 = st.columns(2, gap="small")
            start = c1.date_input("From", value=default_start,
                                  max_value=dt.date.today(), key="_start")
            end = c2.date_input("To", value=default_end,
                                max_value=dt.date.today(), key="_end")
        else:
            start, end = _date_range(preset)
            st.caption(f"{start:%d %b %Y} → {end:%d %b %Y}")

        ui.sidebar_group("Rebalancing", "scale")
        rebalance = st.selectbox(
            "Rebalancing policy",
            list(RebalanceMode),
            index=list(RebalanceMode).index(RebalanceMode.BUY_HOLD),
            format_func=lambda m: m.label,
            key="_rebalance", label_visibility="collapsed",
            help="How the book is maintained. Daily assumes you trade back to "
                 "target every session -- convenient arithmetic, but it implies "
                 "enormous turnover that a costless model never charges you for.",
        )
        cost_bps = st.number_input(
            "Round-trip cost (bps)", min_value=0.0, max_value=200.0,
            value=15.0, step=1.0, format="%.0f",
            disabled=rebalance is RebalanceMode.BUY_HOLD,
            help="Charged against turnover on each rebalance. Indian equity "
                 "all-in costs land near 15 bps round trip for retail size.",
        )

        ui.sidebar_group("Benchmark", "target")
        benchmark = st.selectbox(
            "Benchmark index", list(BENCHMARKS),
            index=list(BENCHMARKS).index(DEFAULT_BENCHMARK),
            key="_benchmark", label_visibility="collapsed",
        )

        # -- model parameters ---------------------------------------------- #
        ui.sidebar_group("Model", "sliders")
        with st.expander("Assumptions", expanded=False):
            risk_free = st.number_input(
                "Risk-free rate (annual %)", min_value=0.0, max_value=25.0,
                value=DEFAULT_RISK_FREE * 100, step=0.25, format="%.2f",
                help="Used for Sharpe, Sortino and the tangency portfolio. "
                     "Defaults to roughly the Indian 10Y G-Sec.",
            ) / 100.0
            var_conf = st.select_slider(
                "VaR confidence", options=[0.90, 0.95, 0.975, 0.99],
                value=DEFAULT_VAR_CONFIDENCE,
                format_func=lambda v: f"{v * 100:.1f}%",
            )
            rolling_window = st.slider(
                "Rolling volatility window (days)", min_value=10, max_value=120,
                value=DEFAULT_ROLLING_WINDOW, step=5,
            )
            n_portfolios = st.select_slider(
                "Monte-Carlo portfolios",
                options=[1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000],
                value=DEFAULT_N_PORTFOLIOS,
                format_func=lambda v: f"{v:,}",
            )
            seed = st.number_input("Random seed", min_value=0, max_value=2**31 - 1,
                                   value=DEFAULT_SEED, step=1,
                                   help="Fixed seed keeps the cloud reproducible "
                                        "between reruns and between backends.")
            cov_estimator = st.selectbox(
                "Covariance estimator", list(CovarianceEstimator),
                index=0, format_func=lambda e: e.label,
                help="Ledoit-Wolf shrinks the sample covariance toward a "
                     "constant-correlation target. It earns its keep when "
                     "there is little data per asset (T/N below ~4); with a "
                     "long window and few holdings it barely moves the answer.",
            )
            max_weight = st.slider(
                "Max weight per holding (optima)", min_value=10, max_value=100,
                value=100, step=5, format="%d%%",
                help="Caps the solved max-Sharpe and minimum-volatility "
                     "portfolios. The Monte-Carlo cloud stays uncapped — it is "
                     "the unconstrained opportunity set.",
            ) / 100.0

        # -- compute backend ----------------------------------------------- #
        ui.sidebar_group("Compute", "cpu")
        options = engine.available_backends()
        labels = {"native": "C++ core", "numpy": "NumPy"}
        chosen = st.radio(
            "Backend", options, format_func=lambda o: labels.get(o, o),
            horizontal=True, label_visibility="collapsed",
            index=len(options) - 1 if "native" in options else 0,
            key="_backend",
        )
        info = engine.use_backend(chosen)
        st.caption(info.detail)
        if "native" not in options:
            st.caption("Build the native core: `python cpp/build.py`")

    return {
        "symbols": symbols,
        "weights_pct": weights_pct,
        "start": start,
        "end": end,
        "benchmark": benchmark,
        "risk_free": risk_free,
        "var_conf": var_conf,
        "rolling_window": rolling_window,
        "n_portfolios": int(n_portfolios),
        "seed": int(seed),
        "rebalance": rebalance,
        "cost_bps": float(cost_bps),
        "cov_estimator": cov_estimator,
        "max_weight": float(max_weight),
    }


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #

def _chart_card(chart: charts.Chart, title: str, icon: str, *, key: str,
                sub: str = "") -> None:
    """Card shell: heading, figure, caption, table twin behind an expander."""
    with st.container(border=True):
        ui.card_head(title, icon, sub)
        st.plotly_chart(chart.fig, width="stretch",
                        config=PLOTLY_CONFIG, key=key)
        if chart.caption:
            st.markdown(
                f'<div class="qf-card-sub" style="margin-top:-.35rem">'
                f'{chart.caption}</div>', unsafe_allow_html=True)
        with st.expander("Table view"):
            st.dataframe(chart.table, width="stretch", hide_index=True,
                         height=min(320, 36 * len(chart.table) + 40))


def section_overview(a: Analytics, benchmark: str) -> None:
    p0 = a.performance
    policy = f"{p0.rebalance.label.lower()}"
    if p0.rebalance is not RebalanceMode.BUY_HOLD:
        policy += (f" · {p0.turnover_annual:.0%} turnover/yr "
                   f"@ {p0.cost_bps:.0f} bps")
    ui.section(1, "Portfolio Overview",
               f"{a.performance.years:.1f} years · "
               f"{len(a.portfolio_returns):,} sessions · {policy}")
    p = a.performance

    cols = st.columns(6, gap="small")
    excess = p.total_return - p.benchmark_total_return
    with cols[0]:
        ui.metric("Total return", ui.fmt_pct(p.total_return),
                  icon="wallet",
                  delta=ui.fmt_pct(excess, signed=True),
                  direction="up" if excess >= 0 else "down",
                  foot=f"vs {benchmark}")
    with cols[1]:
        d = p.cagr - p.benchmark_cagr
        ui.metric("Annualised return", ui.fmt_pct(p.cagr),
                  icon="trending-up",
                  delta=ui.fmt_pct(d, signed=True),
                  direction="up" if d >= 0 else "down",
                  foot="CAGR vs benchmark")
    with cols[2]:
        d = p.ann_volatility - p.benchmark_ann_volatility
        ui.metric("Annualised volatility", ui.fmt_pct(p.ann_volatility),
                  icon="activity",
                  delta=ui.fmt_pct(d, signed=True),
                  direction="down" if d <= 0 else "up",
                  foot="lower is calmer")
    with cols[3]:
        ui.metric("Sharpe ratio", ui.fmt_ratio(p.sharpe), icon="gauge",
                  foot=f"excess of {ui.fmt_pct(a.risk_free)} risk-free")
    with cols[4]:
        ui.metric("Sortino ratio", ui.fmt_ratio(p.sortino), icon="shield",
                  foot="downside deviation only")
    with cols[5]:
        ui.metric("Maximum drawdown", ui.fmt_pct(p.max_drawdown),
                  icon="trend-down-arrow",
                  delta=f"{p.max_dd_days}d",
                  direction="down",
                  foot=f"trough {p.max_dd_trough:%b %Y}")

    st.write("")
    left, right = st.columns([2.6, 1], gap="small")
    with left:
        _chart_card(charts.cumulative_return(a, benchmark),
                    f"Portfolio vs {benchmark}", "trending-up",
                    key="cum", sub="Both series rebased to 0% at the start of "
                                   "the window, so a single axis is honest.")
    with right, st.container(border=True):
        ui.card_head("Allocation", "grid")
        donut = charts.weight_donut(a)
        st.plotly_chart(donut.fig, width="stretch",
                        config=PLOTLY_CONFIG, key="donut")
        with st.expander("Table view"):
            st.dataframe(donut.table, width="stretch", hide_index=True)
        c1, c2 = st.columns(2)
        with c1:
            ui.metric("Calmar", ui.fmt_ratio(p.calmar), icon="scale",
                      foot="CAGR ÷ max drawdown", tight=True)
        with c2:
            ui.metric("Beta", ui.fmt_ratio(p.portfolio_beta), icon="target",
                      foot=f"vs {benchmark}", tight=True)


def section_risk(a: Analytics) -> None:
    r = a.risk
    conf = f"{r.confidence * 100:.0f}%"
    ui.section(2, "Risk Analysis", f"historical VaR at {conf} confidence")

    cols = st.columns(4, gap="small")
    thin = r.tail_count_daily < 20
    with cols[0]:
        ui.metric(f"Daily VaR ({conf})", ui.fmt_pct(r.var_daily, 2),
                  icon="alert",
                  foot=f"from {r.tail_count_daily} tail obs "
                       f"of {r.n_observations:,}")
    with cols[1]:
        ui.metric(f"Daily CVaR ({conf})", ui.fmt_pct(r.cvar_daily, 2),
                  icon="alert",
                  delta="thin tail" if thin else None,
                  direction="down" if thin else "flat",
                  foot=f"mean of {r.tail_count_daily} observations")
    with cols[2]:
        ui.metric(f"Monthly VaR ({conf})", ui.fmt_pct(r.var_monthly, 2),
                  icon="calendar",
                  foot=f"21-day overlapping · {r.tail_count_monthly} tail obs")
    with cols[3]:
        rel = r.var_daily / r.var_daily_benchmark if r.var_daily_benchmark else np.nan
        ui.metric("VaR vs benchmark", ui.fmt_ratio(rel) + "×", icon="scale",
                  direction="down" if rel <= 1 else "up",
                  delta="safer" if rel <= 1 else "riskier",
                  foot="portfolio ÷ index daily VaR")

    st.write("")
    left, right = st.columns(2, gap="small")
    with left:
        _chart_card(charts.drawdown(a), "Drawdown over time", "trend-down-arrow",
                    key="dd")
    with right:
        _chart_card(charts.rolling_volatility(a, a.benchmark_returns.name),
                    f"Rolling {r.rolling_window}-day volatility", "activity",
                    key="rvol")

    _chart_card(charts.var_distribution(a),
                "Daily return distribution", "candles", key="var",
                sub="Historical VaR is a quantile of this shape — no normality "
                    "assumed, which is the point.")


def section_holdings(a: Analytics, benchmark: str) -> None:
    h = a.holdings
    note = (f"{len(a.labels)} holdings · σ {ui.fmt_pct(h.portfolio_sigma)} · "
            f"{h.estimator.label} covariance")
    if h.shrinkage > 0:
        note += f" (δ {h.shrinkage:.2f})"
    note += f" · T/N {h.obs_per_asset:.0f}"
    ui.section(3, "Holdings Analysis", note)

    if (h.obs_per_asset < 4
            and h.estimator is CovarianceEstimator.SAMPLE):
        ui.note(
            f"Only <strong>{h.obs_per_asset:.1f}</strong> observations per asset "
            f"back this covariance estimate, and the optimiser is sensitive to "
            f"its noisiest entries. Ledoit–Wolf shrinkage (sidebar → Model) "
            f"measurably improves out-of-sample results in this regime.",
            warn=True)

    left, right = st.columns([1, 1.15], gap="small")
    with left:
        _chart_card(charts.correlation_heatmap(a), "Correlation matrix", "grid",
                    key="corr",
                    sub="Fixed −1…+1 scale with a neutral midpoint, so "
                        "'uncorrelated' reads as nothing.")
    with right:
        _chart_card(charts.risk_contribution(a),
                    "Risk contribution vs capital weight", "scale",
                    key="rc",
                    sub="Euler decomposition: each holding's share of total "
                        "portfolio volatility.")

    _chart_card(charts.beta_bars(a, benchmark), f"Beta vs {benchmark}", "target",
                key="beta")


def section_frontier(a: Analytics) -> None:
    f = a.frontier
    ui.section(4, "Efficient Frontier",
               f"{f.n_portfolios:,} simulated portfolios · {a.engine_label}")

    with st.container(border=True):
        ui.card_head(
            "Mean-variance opportunity set", "scatter",
            sub="Cloud shaded by Sharpe. The solid curve is the solved "
                "long-only frontier; the thin ray is the capital market line "
                "from the risk-free rate through the tangency portfolio.")
        chart = charts.efficient_frontier(a)
        st.plotly_chart(chart.fig, width="stretch",
                        config=PLOTLY_CONFIG, key="frontier")
        st.markdown(
            f'<div class="qf-card-sub" style="margin-top:-.35rem">'
            f'{chart.caption}</div>', unsafe_allow_html=True)
        with st.expander("Table view"):
            st.dataframe(chart.table, width="stretch", hide_index=True)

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

        with st.expander("Optimal weights — and apply them"):
            import pandas as pd

            table = pd.DataFrame({
                "Holding": a.labels,
                "Current (%)": (a.weights * 100).round(2),
                "Max Sharpe (%)": (f.max_sharpe_weights * 100).round(2),
                "Min volatility (%)": (f.min_vol_weights * 100).round(2),
            })
            st.dataframe(table, width="stretch", hide_index=True)

            b1, b2, _ = st.columns([1, 1, 2], gap="small")
            b1.button("Apply max-Sharpe weights", width="stretch",
                      type="primary", disabled=not f.tangency_defined,
                      on_click=_apply_weights, args=(f.max_sharpe_weights,))
            b2.button("Apply min-volatility weights", width="stretch",
                      on_click=_apply_weights, args=(f.min_vol_weights,))
            st.caption(
                "These are in-sample optima: they describe the window you "
                "selected, not the future. Treat them as a diagnostic of how "
                "far the current mix sits from the frontier, not as advice.")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

@st.cache_data(show_spinner=False, max_entries=16,
               hash_funcs={"quantfolio.data.types.MarketData":
                           lambda m: (tuple(m.symbols), m.start, m.end,
                                      m.n_obs, m.vintage.fetched_at)})
def _cached_compute(market, weights_key: tuple, **kwargs) -> Analytics:
    """Streamlit re-runs the whole script on every widget change, so without
    this a nudge of the rolling-volatility slider re-solves the entire
    frontier. Keyed on the market bundle plus every parameter that reaches
    `compute`; `weights_key` is a tuple because ndarray is unhashable."""
    return compute(market, np.asarray(weights_key, dtype=np.float64), **kwargs)


def _render_issues(market) -> None:
    """Errors, warnings and notes, kept apart -- a dropped ticker and a stale
    print are not the same event. All interpolated text is escaped: symbols
    originate in a free-text box."""
    # Warnings are diagnostic, not blocking, so they live in the quality panel
    # rather than pushing the actual dashboard below the fold. Only a dropped
    # holding or a note about the data being provisional surfaces up here.
    groups = [
        (Severity.ERROR, market.errors(), "Dropped from the portfolio", True),
        (Severity.INFO, [i for i in market.issues if i.severity is Severity.INFO],
         "", False),
    ]
    for severity, items, title, warn in groups:
        if not items:
            continue
        if severity is Severity.INFO:
            for issue in items:
                ui.note(html.escape(issue.reason))
            continue
        rows = "".join(
            f"<li><strong>{html.escape(display_symbol(i.symbol))}</strong> — "
            f"{html.escape(i.reason)}</li>" for i in items)
        ui.note(f"{title}:<ul style='margin:.35rem 0 0 1rem'>{rows}</ul>",
                warn=warn)


def _quality_panel(market) -> None:
    """Every gate, every instrument. The audit view of the ingest."""
    import pandas as pd

    rows = []
    for sym, report in market.quality.items():
        for check in report.checks:
            rows.append({"Instrument": display_symbol(sym),
                         "Check": check.name,
                         "Status": check.status,
                         "Detail": check.detail,
                         "Rows": check.n_affected})
    if not rows:
        return
    frame = pd.DataFrame(rows)
    n_fail = int((frame["Status"] != "pass").sum())
    label = (f"Data quality — {len(frame)} checks across "
             f"{len(market.quality)} instruments"
             + (f", {n_fail} flagged" if n_fail else ", all clear"))
    with st.expander(label):
        warnings = market.warnings()
        if warnings:
            rows_html = "".join(
                f"<li><strong>{html.escape(display_symbol(i.symbol))}</strong> — "
                f"{html.escape(i.reason)}</li>" for i in warnings)
            ui.note(f"Non-blocking notes:<ul style='margin:.35rem 0 0 1rem'>"
                    f"{rows_html}</ul>", warn=True)
            st.write("")
        st.dataframe(frame, width="stretch", hide_index=True, height=300)
        v = market.vintage
        st.caption(
            f"Sources: {', '.join(v.sources)} · {v.rows_ingested:,} rows ingested "
            f"· corporate actions applied as of {v.as_of:%d %b %Y} · "
            f"fetched {v.fetched_at:%d %b %Y %H:%M} UTC"
            + (" · last session still trading" if v.provisional else ""))


def main() -> None:
    ui.inject_css()
    params = sidebar()

    if not params["symbols"]:
        ui.page_header("Portfolio Risk Analytics",
                       "Mean-variance and tail-risk analytics for NSE equities",
                       [])
        ui.empty_state(
            "No holdings yet",
            "Add NSE ticker symbols in the sidebar to build a portfolio.")
        return

    with st.spinner("Fetching prices…"):
        market = load_market_data(
            params["symbols"], params["benchmark"], params["start"], params["end"])

    if market is None:
        ui.page_header("Portfolio Risk Analytics",
                       "Mean-variance and tail-risk analytics for NSE equities", [])
        ui.empty_state(
            "Nothing to analyse",
            "No usable price history came back for those symbols and dates. "
            "Check the tickers, or widen the date range.", icon="alert")
        return

    # Percent -> fraction, so `normalise_weights` only reports a real rescale.
    kept = {s: params["weights_pct"].get(s, 0.0) / 100.0 for s in market.symbols}
    weights, rescaled = normalise_weights(kept)
    w = np.array([weights[s] for s in market.symbols], dtype=np.float64)

    info = engine.describe()
    a = _cached_compute(
        market, tuple(w.tolist()),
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

    ui.page_header(
        "Portfolio Risk Analytics",
        f"{len(market.symbols)} NSE holdings benchmarked to {params['benchmark']}",
        [
            ui.pill(f"{market.start:%d %b %Y} — {market.end:%d %b %Y}", "calendar"),
            ui.pill(market.vintage.label(), "database",
                    live=not market.vintage.provisional),
            ui.pill(f"{info.label} · {a.compute_ms:.0f} ms", "cpu",
                    live=info.is_native),
        ],
    )

    _render_issues(market)
    if rescaled:
        ui.note("Weights did not sum to 100%, so they were rescaled "
                "proportionally. The relative mix is unchanged.")

    _quality_panel(market)

    section_overview(a, params["benchmark"])
    section_risk(a)
    section_holdings(a, params["benchmark"])
    section_frontier(a)

    st.write("")
    st.markdown(
        f'<div style="font-size:.688rem;color:#52525b;border-top:1px solid #232326;'
        f'padding-top:.8rem;margin-top:1.2rem;line-height:1.7">'
        f'Prices from Yahoo Finance (as-traded), corporate actions applied '
        f'in-house as of {market.vintage.as_of:%d %b %Y} · '
        f'compute engine: {info.version} · '
        f'{TRADING_DAYS} trading days per annum · '
        f'seed {params["seed"]}<br>'
        f'Past performance does not indicate future results. This is an '
        f'analytical tool, not investment advice.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
