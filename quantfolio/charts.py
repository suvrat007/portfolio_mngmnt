"""Plotly figures. Each builder returns a Chart: a figure plus its table twin.

House rules: one y-axis per plot; colour follows the entity, never the rank; a
legend for two or more series plus a direct label on the endpoint that matters;
hairline solid grid; a 2px surface ring on overlapping markers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .analytics import Analytics
from .config import PALETTE as P
from .config import THEME as T

__all__ = [
    "Chart",
    "beta_bars",
    "correlation_heatmap",
    "cumulative_return",
    "drawdown",
    "efficient_frontier",
    "risk_contribution",
    "rolling_volatility",
    "var_distribution",
    "weight_donut",
]


@dataclass(frozen=True)
class Chart:
    fig: go.Figure
    table: pd.DataFrame
    caption: str = ""


# --------------------------------------------------------------------------- #
# Shared chrome
# --------------------------------------------------------------------------- #

_HOVER = dict(
    bgcolor=T.card_hover,
    bordercolor=T.border_strong,
    font=dict(color=T.ink, size=12, family=T.font),
)


def _base(height: int = 320, *, legend: bool = False, hovermode="x unified",
          margin_l: int = 8, margin_b: int = 8) -> go.Layout:
    """Layout every figure starts from; bottom margin holds the x-axis band."""
    return go.Layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=T.font, size=12, color=T.ink_secondary),
        margin=dict(l=margin_l, r=16, t=28 if legend else 12, b=margin_b + 28),
        hovermode=hovermode,
        hoverlabel=_HOVER,
        showlegend=legend,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
            bgcolor="rgba(0,0,0,0)", font=dict(color=T.ink_secondary, size=12),
            itemsizing="constant",
        ),
        dragmode="pan",
    )


def _axes(fig: go.Figure, *, x_title: str = "", y_title: str = "",
          y_tickformat: str | None = None, x_grid: bool = False,
          y_grid: bool = True, zeroline: bool = False) -> go.Figure:
    fig.update_xaxes(
        title=dict(text=x_title, font=dict(size=11, color=T.ink_muted)),
        showgrid=x_grid, gridcolor=T.grid, gridwidth=1,
        showline=True, linecolor=T.axis, linewidth=1,
        zeroline=False, ticks="outside", ticklen=4, tickcolor=T.axis,
        tickfont=dict(size=11, color=T.ink_muted),
        showspikes=False,
    )
    fig.update_yaxes(
        title=dict(text=y_title, font=dict(size=11, color=T.ink_muted)),
        showgrid=y_grid, gridcolor=T.grid, gridwidth=1,
        showline=False, zeroline=zeroline, zerolinecolor=T.axis, zerolinewidth=1,
        ticks="", tickfont=dict(size=11, color=T.ink_muted),
        tickformat=y_tickformat,
    )
    return fig


def _endpoint_label(fig: go.Figure, x, y, text: str, color: str,
                    yshift: int = 0) -> None:
    """Direct label on a series endpoint. Selective by design."""
    fig.add_annotation(
        x=x, y=y, text=f"<b>{text}</b>", showarrow=False,
        xanchor="left", xshift=8, yshift=yshift,
        font=dict(color=color, size=12, family=T.font),
        bgcolor="rgba(0,0,0,0)",
    )


def _pct(v: float, digits: int = 1) -> str:
    return "—" if not np.isfinite(v) else f"{v * 100:.{digits}f}%"


# --------------------------------------------------------------------------- #
# Section 1 -- overview
# --------------------------------------------------------------------------- #

def cumulative_return(a: Analytics, benchmark_label: str) -> Chart:
    """Portfolio vs benchmark, both rebased to 0% at t0 -- one axis, one unit."""
    port = (a.portfolio_equity - 1.0) * 100.0
    bench = (a.benchmark_equity - 1.0) * 100.0

    fig = go.Figure(layout=_base(340, legend=True, margin_l=8))
    fig.add_trace(go.Scatter(
        x=bench.index, y=bench.to_numpy(), name=benchmark_label,
        mode="lines", line=dict(color=P.series_2, width=2),
        hovertemplate="%{y:.2f}%<extra>" + benchmark_label + "</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=port.index, y=port.to_numpy(), name="Portfolio",
        mode="lines", line=dict(color=P.series_1, width=2),
        fill="tozeroy", fillcolor="rgba(57,135,229,0.10)",
        hovertemplate="%{y:.2f}%<extra>Portfolio</extra>",
    ))

    _endpoint_label(fig, port.index[-1], port.iloc[-1],
                    f"{port.iloc[-1]:.0f}%", P.series_1)
    _endpoint_label(fig, bench.index[-1], bench.iloc[-1],
                    f"{bench.iloc[-1]:.0f}%", P.series_2)

    fig.update_layout(margin=dict(l=8, r=64, t=28, b=36))
    _axes(fig, y_title="Cumulative return", y_tickformat=".0f", zeroline=True)
    fig.update_yaxes(ticksuffix="%")

    table = pd.DataFrame({
        "Date": port.index.date,
        "Portfolio (%)": port.to_numpy().round(2),
        f"{benchmark_label} (%)": bench.to_numpy().round(2),
    })
    excess = port.iloc[-1] - bench.iloc[-1]
    return Chart(fig, table,
                 f"Growth of ₹1 rebased to 0%. Portfolio finished "
                 f"{excess:+.1f} pts against {benchmark_label}.")


# --------------------------------------------------------------------------- #
# Section 2 -- risk
# --------------------------------------------------------------------------- #

def drawdown(a: Analytics) -> Chart:
    """Underwater curve. One series, so no legend: the title names it."""
    dd = a.risk.drawdown * 100.0
    perf = a.performance

    fig = go.Figure(layout=_base(260))
    fig.add_trace(go.Scatter(
        x=dd.index, y=dd.to_numpy(), name="Drawdown",
        mode="lines", line=dict(color=P.negative, width=1.5),
        fill="tozeroy", fillcolor="rgba(230,103,103,0.14)",
        hovertemplate="%{y:.2f}%<extra>Drawdown</extra>",
    ))

    # Label the one point the chart exists to show.
    fig.add_trace(go.Scatter(
        x=[perf.max_dd_trough], y=[perf.max_drawdown * 100.0],
        mode="markers", showlegend=False, hoverinfo="skip",
        marker=dict(size=9, color=P.negative, line=dict(color=T.card, width=2)),
    ))
    fig.add_annotation(
        x=perf.max_dd_trough, y=perf.max_drawdown * 100.0,
        text=f"<b>{_pct(perf.max_drawdown, 1)}</b>",
        showarrow=False, yshift=-18,
        font=dict(color=T.ink, size=12, family=T.font),
    )

    _axes(fig, y_title="Peak-to-trough", zeroline=True)
    fig.update_yaxes(ticksuffix="%")

    table = pd.DataFrame({"Date": dd.index.date,
                          "Drawdown (%)": dd.to_numpy().round(2)})
    recovered = ("recovered " + a.performance.max_dd_recovery.strftime("%d %b %Y")
                 if perf.max_dd_recovery is not None else "not yet recovered")
    return Chart(fig, table,
                 f"Worst decline {_pct(perf.max_drawdown)} over {perf.max_dd_days} "
                 f"days to {perf.max_dd_trough.strftime('%d %b %Y')} — {recovered}.")


def rolling_volatility(a: Analytics, benchmark_label: str) -> Chart:
    """Annualised volatility over a trailing window, portfolio vs benchmark."""
    r = a.risk
    port = r.rolling_vol * 100.0
    bench = r.rolling_vol_benchmark * 100.0

    fig = go.Figure(layout=_base(260, legend=True))
    fig.add_trace(go.Scatter(
        x=bench.index, y=bench.to_numpy(), name=benchmark_label,
        mode="lines", line=dict(color=P.series_2, width=1.5),
        hovertemplate="%{y:.1f}%<extra>" + benchmark_label + "</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=port.index, y=port.to_numpy(), name="Portfolio",
        mode="lines", line=dict(color=P.series_1, width=2),
        hovertemplate="%{y:.1f}%<extra>Portfolio</extra>",
    ))

    # Period average. Solid hairline; a dashed rule would read as a threshold.
    mean_pct = r.rolling_vol_mean * 100.0
    fig.add_hline(y=mean_pct, line=dict(color=T.border_strong, width=1),
                  annotation_text=f"avg {mean_pct:.1f}%",
                  annotation_position="top left",
                  annotation_font=dict(color=T.ink_muted, size=11))

    _axes(fig, y_title=f"{r.rolling_window}-day annualised")
    fig.update_yaxes(ticksuffix="%")

    table = pd.DataFrame({
        "Date": port.index.date,
        "Portfolio (%)": port.to_numpy().round(2),
        f"{benchmark_label} (%)": bench.to_numpy().round(2),
    }).dropna()
    return Chart(fig, table,
                 f"Trailing {r.rolling_window}-day standard deviation, "
                 f"annualised. Period average {mean_pct:.1f}%.")


def var_distribution(a: Analytics) -> Chart:
    """Daily return distribution with the VaR and CVaR cut points marked."""
    r = a.risk
    returns = a.portfolio_returns.to_numpy() * 100.0
    var_x = -r.var_daily * 100.0
    cvar_x = -r.cvar_daily * 100.0
    conf_pct = r.confidence * 100.0

    fig = go.Figure(layout=_base(260, hovermode="closest", margin_b=12))
    fig.add_trace(go.Histogram(
        x=returns, nbinsx=70, name="Daily returns",
        marker=dict(color=P.series_1, line=dict(color=T.card, width=1)),
        opacity=0.9,
        hovertemplate="%{x:.2f}%<br>%{y} days<extra></extra>",
    ))
    for x, label, colour in ((var_x, f"VaR {conf_pct:.0f}%", P.warning),
                             (cvar_x, "CVaR", P.critical)):
        fig.add_vline(
            x=x, line=dict(color=colour, width=2),
            annotation_text=f"<b>{label}</b> {abs(x):.2f}%",
            annotation_position="top left" if x == cvar_x else "top right",
            annotation_font=dict(color=T.ink, size=11),
        )

    _axes(fig, x_title="Daily return", y_title="Trading days", x_grid=False)
    fig.update_xaxes(ticksuffix="%")

    table = pd.DataFrame({
        "Horizon": ["Daily", "Monthly (21d)"],
        f"VaR {conf_pct:.0f}% (%)": [round(r.var_daily * 100, 2),
                                     round(r.var_monthly * 100, 2)],
        "CVaR (%)": [round(r.cvar_daily * 100, 2), round(r.cvar_monthly * 100, 2)],
    })
    return Chart(fig, table,
                 f"On {100 - conf_pct:.0f} days in 100 the portfolio lost more "
                 f"than {_pct(r.var_daily, 2)}; on those days it averaged "
                 f"{_pct(r.cvar_daily, 2)}.")


# --------------------------------------------------------------------------- #
# Section 3 -- holdings
# --------------------------------------------------------------------------- #

def correlation_heatmap(a: Analytics) -> Chart:
    """Diverging blue -> grey -> red, fixed at [-1, 1].

    Fixed, because an auto-scaled correlation matrix makes 0.6 and 0.95 look
    equally alarming. Values live in the tooltip and table, not in every cell.
    """
    corr = a.holdings.correlation
    labels = list(corr.columns)

    # Mask the diagonal. It is 1.0 by construction, carries no information, and
    # as the brightest cells in the grid it pulls the eye away from the
    # off-diagonal values that are the entire point of the chart.
    z = corr.to_numpy().astype(float).copy()
    np.fill_diagonal(z, np.nan)

    fig = go.Figure(layout=_base(max(260, 46 * len(labels) + 90),
                                 hovermode="closest", margin_l=8, margin_b=0))
    fig.add_trace(go.Heatmap(
        z=z, x=labels, y=labels,
        zmin=-1.0, zmax=1.0, zmid=0.0,
        colorscale=P.diverging_scale(),
        xgap=2, ygap=2,                       # surface gap, not a border
        hovertemplate="%{y} · %{x}<br><b>%{z:.2f}</b><extra></extra>",
        colorbar=dict(
            title=dict(text="ρ", font=dict(color=T.ink_muted, size=11)),
            tickfont=dict(color=T.ink_muted, size=10),
            outlinewidth=0, thickness=10, len=0.85,
            tickvals=[-1, -0.5, 0, 0.5, 1],
        ),
    ))
    fig.update_xaxes(showgrid=False, showline=False, ticks="",
                     tickfont=dict(size=11, color=T.ink_secondary), side="bottom")
    fig.update_yaxes(showgrid=False, showline=False, ticks="",
                     tickfont=dict(size=11, color=T.ink_secondary),
                     autorange="reversed")

    off_diag = z[~np.eye(len(labels), dtype=bool)]
    avg = float(np.nanmean(off_diag)) if off_diag.size else float("nan")
    return Chart(fig, corr.round(3).reset_index(names="Holding"),
                 f"Average pairwise correlation {avg:.2f} (diagonal omitted — "
                 f"it is 1.0 by definition). Lower is where the "
                 f"diversification benefit comes from.")


def risk_contribution(a: Analytics) -> Chart:
    """Capital share against risk share -- the concentration read."""
    df = a.holdings.frame.sort_values("Risk share", ascending=True)
    n = len(df)

    fig = go.Figure(layout=_base(max(240, 44 * n + 90), legend=True,
                                 hovermode="closest", margin_l=8, margin_b=8))
    fig.add_trace(go.Bar(
        y=df["Holding"], x=df["Weight"] * 100.0, name="Capital weight",
        orientation="h", marker=dict(color=P.series_2, line=dict(width=0)),
        hovertemplate="%{y} · capital %{x:.1f}%<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        y=df["Holding"], x=df["Risk share"] * 100.0, name="Risk share",
        orientation="h", marker=dict(color=P.series_1, line=dict(width=0)),
        hovertemplate="%{y} · risk %{x:.1f}%<extra></extra>",
    ))
    fig.update_layout(barmode="group", bargap=0.46, bargroupgap=0.22)

    _axes(fig, x_title="Share of portfolio", x_grid=True, y_grid=False)
    fig.update_xaxes(ticksuffix="%")

    out = df[["Holding", "Weight", "Risk share", "Risk / weight", "MCTR"]].copy()
    out["Weight"] = (out["Weight"] * 100).round(2)
    out["Risk share"] = (out["Risk share"] * 100).round(2)
    out["Risk / weight"] = out["Risk / weight"].round(2)
    out["MCTR"] = out["MCTR"].round(4)
    out = out.rename(columns={"Weight": "Weight (%)", "Risk share": "Risk share (%)"})

    worst = df.loc[df["Risk / weight"].idxmax()] if n else None
    note = (f"{worst['Holding']} carries {worst['Risk / weight']:.2f}× its capital "
            f"share in risk." if worst is not None else "")
    return Chart(fig, out.iloc[::-1].reset_index(drop=True),
                 f"Euler decomposition of portfolio volatility. {note}")


def beta_bars(a: Analytics, benchmark_label: str) -> Chart:
    """One series, one colour: shading by bar length double-encodes."""
    df = a.holdings.frame.sort_values("Beta", ascending=True)
    n = len(df)

    fig = go.Figure(layout=_base(max(240, 44 * n + 90), hovermode="closest",
                                 margin_l=8, margin_b=8))
    fig.add_trace(go.Bar(
        y=df["Holding"], x=df["Beta"], orientation="h", name="Beta",
        marker=dict(color=P.series_1, line=dict(width=0)),
        text=[f"{b:.2f}" for b in df["Beta"]],
        textposition="outside", cliponaxis=False,
        textfont=dict(color=T.ink_secondary, size=11),
        hovertemplate=("%{y}<br>β %{x:.2f}"
                       "<br>R² %{customdata:.2f}<extra></extra>"),
        customdata=df["R2"],
    ))
    fig.update_layout(bargap=0.62)

    fig.add_vline(x=1.0, line=dict(color=T.border_strong, width=1),
                  annotation_text="market β=1", annotation_position="top",
                  annotation_font=dict(color=T.ink_muted, size=11))

    _axes(fig, x_title=f"Beta vs {benchmark_label}", x_grid=True, y_grid=False)
    fig.update_xaxes(rangemode="tozero")

    out = df[["Holding", "Beta", "Alpha", "R2"]].copy()
    out["Beta"] = out["Beta"].round(3)
    out["Alpha"] = (out["Alpha"] * 100).round(2)
    out["R2"] = out["R2"].round(3)
    out = out.rename(columns={"Alpha": "Ann. alpha (%)", "R2": "R²"})

    return Chart(fig, out.iloc[::-1].reset_index(drop=True),
                 f"OLS beta on daily returns against {benchmark_label}. "
                 f"Portfolio beta {a.performance.portfolio_beta:.2f}.")


def weight_donut(a: Analytics) -> Chart:
    """Capital allocation, part-to-whole at a glance."""
    df = a.holdings.frame.sort_values("Weight", ascending=False)
    n = len(df)

    # A ramp is legitimate here: ordered categories, composition not comparison.
    steps = P.sequential[::-1]
    colours = [steps[min(i, len(steps) - 1)] for i in range(n)]

    fig = go.Figure(layout=_base(240, hovermode="closest", margin_l=0, margin_b=0))
    fig.add_trace(go.Pie(
        labels=df["Holding"], values=df["Weight"] * 100.0,
        hole=0.68, sort=False, direction="clockwise",
        marker=dict(colors=colours, line=dict(color=T.card, width=2)),
        textinfo="none",
        hovertemplate="%{label}<br><b>%{value:.1f}%</b><extra></extra>",
    ))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
    fig.add_annotation(
        text=f"<b>{n}</b><br><span style='font-size:11px'>holdings</span>",
        showarrow=False, font=dict(color=T.ink, size=22, family=T.font),
    )

    out = df[["Holding", "Weight"]].copy()
    out["Weight"] = (out["Weight"] * 100).round(2)
    return Chart(fig, out.rename(columns={"Weight": "Weight (%)"}).reset_index(drop=True),
                 "Capital allocation across holdings.")


# --------------------------------------------------------------------------- #
# Section 4 -- the centrepiece
# --------------------------------------------------------------------------- #

def efficient_frontier(a: Analytics) -> Chart:
    """Monte-Carlo cloud, solved frontier, and the three portfolios that matter.

    Colour does two jobs, kept apart: the cloud is sequential (one blue hue by
    Sharpe, with a scale legend), the three highlights are identity (hue +
    symbol + direct label, so never colour alone). "Your portfolio" takes
    primary ink -- a fourth hue fails all-pairs separation against this set.
    """
    f = a.frontier
    vol = f.cloud_volatility * 100.0
    ret = f.cloud_return * 100.0

    fig = go.Figure(layout=_base(560, legend=True, hovermode="closest",
                                 margin_l=8, margin_b=14))

    # -- the cloud --------------------------------------------------------- #
    fig.add_trace(go.Scattergl(
        x=vol, y=ret, mode="markers", name="Random portfolios",
        marker=dict(
            size=4.5, opacity=0.5,
            color=f.cloud_sharpe, colorscale=P.sequential_scale(),
            showscale=True,
            colorbar=dict(
                title=dict(text="Sharpe", font=dict(color=T.ink_muted, size=11)),
                tickfont=dict(color=T.ink_muted, size=10),
                outlinewidth=0, thickness=10, len=0.55, y=0.5, x=1.02,
            ),
        ),
        hovertemplate=("σ %{x:.1f}%  ·  μ %{y:.1f}%"
                       "<br>Sharpe %{marker.color:.2f}<extra></extra>"),
    ))

    # -- solved frontier --------------------------------------------------- #
    if f.curve_volatility.size:
        fig.add_trace(go.Scatter(
            x=f.curve_volatility * 100.0, y=f.curve_return * 100.0,
            mode="lines", name="Efficient frontier",
            line=dict(color=T.ink, width=2),
            hovertemplate="σ %{x:.1f}%  ·  μ %{y:.1f}%<extra>Frontier</extra>",
        ))

    # -- capital market line ----------------------------------------------- #
    ms_vol, ms_ret, ms_sharpe = f.max_sharpe
    if f.tangency_defined and ms_vol > 0:
        x_max = float(max(vol.max(), ms_vol * 100.0) * 1.05)
        fig.add_trace(go.Scatter(
            x=[0.0, x_max],
            y=[a.risk_free * 100.0, (a.risk_free + ms_sharpe * x_max / 100.0) * 100.0],
            mode="lines", name="Capital market line",
            line=dict(color=T.ink_muted, width=1),
            hoverinfo="skip",
        ))

    # -- the three portfolios ---------------------------------------------- #
    cur_vol, cur_ret, cur_sharpe = f.current
    mv_vol, mv_ret, mv_sharpe = f.min_vol

    def marker(x, y, name, colour, symbol, size):
        fig.add_trace(go.Scatter(
            x=[x * 100.0], y=[y * 100.0], mode="markers", name=name,
            marker=dict(
                symbol=symbol, size=size, color=colour,
                line=dict(color=T.card, width=2),   # surface ring, not a border
            ),
            hovertemplate=(f"<b>{name}</b><br>σ %{{x:.2f}}%"
                           "<br>μ %{y:.2f}%<extra></extra>"),
        ))

    marker(mv_vol, mv_ret, "Minimum volatility", P.series_3, "diamond", 15)
    if f.tangency_defined:
        marker(ms_vol, ms_ret, "Maximum Sharpe", P.series_2, "star", 19)
    marker(cur_vol, cur_ret, "Your portfolio", T.ink, "circle", 14)

    # Min-vol and the current portfolio routinely land on top of each other, so
    # labels are pushed apart on both axes; centred, one box hid the other's marker.
    for x, y, text, colour, ax_off, ay_off in (
        (mv_vol, mv_ret, f"Min vol · {mv_sharpe:.2f}", P.series_3, -62, 40),
        (ms_vol, ms_ret, f"Max Sharpe · {ms_sharpe:.2f}", P.series_2, -8, -36),
        (cur_vol, cur_ret, f"You · {cur_sharpe:.2f}", T.ink, 66, -38),
    ):
        if text.startswith("Max Sharpe") and not f.tangency_defined:
            continue
        fig.add_annotation(
            x=x * 100.0, y=y * 100.0, ax=ax_off, ay=ay_off,
            text=f"<b>{text}</b>", showarrow=True, arrowhead=0,
            arrowwidth=1, arrowcolor=T.border_strong,
            font=dict(color=colour, size=12, family=T.font),
            bgcolor=T.card, borderpad=4, opacity=0.98,
        )

    fig.update_layout(margin=dict(l=8, r=88, t=34, b=48))
    _axes(fig, x_title="Annualised volatility", y_title="Annualised return",
          x_grid=True)
    fig.update_xaxes(ticksuffix="%")
    fig.update_yaxes(ticksuffix="%")

    rows = [
        ("Your portfolio", cur_vol, cur_ret, cur_sharpe),
        ("Minimum volatility", mv_vol, mv_ret, mv_sharpe),
    ]
    if f.tangency_defined:
        rows.insert(1, ("Maximum Sharpe", ms_vol, ms_ret, ms_sharpe))

    table = pd.DataFrame(rows, columns=["Portfolio", "Volatility (%)",
                                        "Return (%)", "Sharpe"])
    table["Volatility (%)"] = (table["Volatility (%)"] * 100).round(2)
    table["Return (%)"] = (table["Return (%)"] * 100).round(2)
    table["Sharpe"] = table["Sharpe"].round(3)

    gap = ms_sharpe - cur_sharpe if f.tangency_defined else float("nan")
    note = (f"Rebalancing to the tangency weights would add {gap:+.2f} to Sharpe."
            if np.isfinite(gap) else
            "No holding out-earns the risk-free rate over this window, so no "
            "tangency portfolio exists.")
    return Chart(fig, table,
                 f"{f.n_portfolios:,} sampled portfolios (seed {f.seed}). {note}")
