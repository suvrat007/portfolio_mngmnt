"""Reusable page furniture: the card shell, callouts, the quality panel, footer.

These are the pieces every section reaches for. They know about Streamlit's
layout primitives; they do not know about any particular statistic.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import ui
from ..data import Severity, display_symbol
from ..viz import Chart
from . import constants as C

__all__ = ["chart_card", "empty_page", "footer", "quality_panel",
           "render_issues", "table_view"]


def table_view(table: pd.DataFrame, *, height: int | None = None) -> None:
    """The table twin behind an expander. Every chart gets one."""
    if height is None:
        height = min(C.TABLE_MAX_HEIGHT,
                     C.TABLE_ROW_HEIGHT * len(table) + C.TABLE_HEADER_HEIGHT)
    with st.expander(C.TABLE_VIEW_LABEL):
        st.dataframe(table, width="stretch", hide_index=True, height=height)


def chart_card(chart: Chart, title: str, icon: str, *, key: str,
               sub: str = "") -> None:
    """Card shell: heading, figure, caption, table twin.

    Passed into feature panels so a feature owns its title and icon without
    also owning the page's layout conventions.
    """
    with st.container(border=True):
        ui.card_head(title, icon, sub)
        st.plotly_chart(chart.fig, width="stretch",
                        config=C.PLOTLY_CONFIG, key=key)
        if chart.caption:
            ui.chart_caption(chart.caption)
        table_view(chart.table)


def empty_page(title: str, body: str, icon: str = "candles") -> None:
    """Header plus an empty state, for the two paths that render no data."""
    ui.page_header(C.PAGE_TITLE, C.PAGE_SUBTITLE, [])
    ui.empty_state(title, body, icon)


def render_issues(market) -> None:
    """Blocking errors and informational notes.

    Warnings deliberately do not appear here -- they are diagnostic, and
    surfacing them at the top pushed the dashboard below the fold. They live in
    the quality panel instead.
    """
    errors = market.errors()
    if errors:
        ui.issue_list(
            C.ISSUES_DROPPED_TITLE,
            [(display_symbol(i.symbol), i.reason) for i in errors],
            warn=True,
        )
    for issue in market.issues:
        if issue.severity is Severity.INFO:
            ui.note(issue.reason)


def quality_panel(market) -> None:
    """Every gate, every instrument: the audit view of the ingest."""
    rows = [
        {
            "Instrument": display_symbol(symbol),
            "Check": check.name,
            "Status": check.status,
            "Detail": check.detail,
            "Rows": check.n_affected,
        }
        for symbol, report in market.quality.items()
        for check in report.checks
    ]
    if not rows:
        return

    frame = pd.DataFrame(rows)
    flagged = int((frame["Status"] != "pass").sum())
    label = (f"Data quality — {len(frame)} checks across "
             f"{len(market.quality)} instruments"
             + (f", {flagged} flagged" if flagged else ", all clear"))

    with st.expander(label):
        warnings = market.warnings()
        if warnings:
            ui.issue_list(
                C.ISSUES_NOTES_TITLE,
                [(display_symbol(i.symbol), i.reason) for i in warnings],
                warn=True,
            )
            st.write("")
        st.dataframe(frame, width="stretch", hide_index=True,
                     height=C.QUALITY_TABLE_HEIGHT)
        st.caption(_vintage_caption(market.vintage))


def _vintage_caption(vintage) -> str:
    caption = (f"Sources: {', '.join(vintage.sources)} · "
               f"{vintage.rows_ingested:,} rows ingested · "
               f"corporate actions applied as of {vintage.as_of:%d %b %Y} · "
               f"fetched {vintage.fetched_at:%d %b %Y %H:%M} UTC")
    if vintage.provisional:
        caption += " · last session still trading"
    return caption


def footer(*, as_of, engine_version: str, trading_days: int, seed: int) -> None:
    """Provenance and the disclaimer."""
    st.write("")
    ui.footer([
        C.FOOTER_PROVENANCE.format(as_of=as_of, engine=engine_version,
                                   trading_days=trading_days, seed=seed),
        C.FOOTER_DISCLAIMER,
    ])
