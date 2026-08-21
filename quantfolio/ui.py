"""Presentational primitives: card, metric, badge and section chrome.

Icons are inlined SVG on a 16px stroke grid. Deltas always carry an arrow glyph
and a written comparison, never colour alone.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Literal

import numpy as np
import streamlit as st

__all__ = [
    "ICONS",
    "brand",
    "card_head",
    "empty_state",
    "fmt_money",
    "fmt_pct",
    "fmt_ratio",
    "inject_css",
    "metric",
    "note",
    "page_header",
    "section",
    "sidebar_group",
]

_ASSETS = Path(__file__).resolve().parent.parent / "assets"

_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" '
        'viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '{p}</svg>')

_PATHS: dict[str, str] = {
    "trending-up": '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/>',
    "trending-down": '<polyline points="22 17 13.5 8.5 8.5 13.5 2 7"/><polyline points="16 17 22 17 22 11"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "gauge": '<path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>',
    "trend-down-arrow": '<path d="M12 5v14"/><path d="m19 12-7 7-7-7"/>',
    "layers": '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m6.08 10.37-3.48 1.6a1 1 0 0 0 0 1.81l8.6 3.91a2 2 0 0 0 1.65 0l8.58-3.9a1 1 0 0 0 0-1.83l-3.5-1.59"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "grid": '<rect width="7" height="7" x="3" y="3" rx="1"/><rect width="7" height="7" x="14" y="3" rx="1"/><rect width="7" height="7" x="14" y="14" rx="1"/><rect width="7" height="7" x="3" y="14" rx="1"/>',
    "scatter": '<path d="M3 3v16a2 2 0 0 0 2 2h16"/><circle cx="9" cy="15" r="1.4"/><circle cx="13" cy="9" r="1.4"/><circle cx="18" cy="6" r="1.4"/><circle cx="8" cy="9" r="1.4"/>',
    "calendar": '<path d="M8 2v4"/><path d="M16 2v4"/><rect width="18" height="18" x="3" y="4" rx="2"/><path d="M3 10h18"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/>',
    "cpu": '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "wallet": '<path d="M19 7V4a1 1 0 0 0-1-1H5a2 2 0 0 0 0 4h15a1 1 0 0 1 1 1v4h-3a2 2 0 0 0 0 4h3a1 1 0 0 0 1-1v-2a1 1 0 0 0-1-1"/><path d="M3 5v14a2 2 0 0 0 2 2h15a1 1 0 0 0 1-1v-4"/>',
    "scale": '<path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="M7 21h10"/><path d="M12 3v18"/><path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/>',
    "sliders": '<line x1="4" x2="4" y1="21" y2="14"/><line x1="4" x2="4" y1="10" y2="3"/><line x1="12" x2="12" y1="21" y2="12"/><line x1="12" x2="12" y1="8" y2="3"/><line x1="20" x2="20" y1="21" y2="16"/><line x1="20" x2="20" y1="12" y2="3"/><line x1="1" x2="7" y1="14" y2="14"/><line x1="9" x2="15" y1="8" y2="8"/><line x1="17" x2="23" y1="16" y2="16"/>',
    "candles": '<path d="M9 5v4"/><rect width="4" height="6" x="7" y="9" rx="1"/><path d="M9 15v2"/><path d="M17 3v2"/><rect width="4" height="8" x="15" y="5" rx="1"/><path d="M17 13v3"/><path d="M3 3v16a2 2 0 0 0 2 2h16"/>',
    "spark": '<path d="M9.94 14.06a3 3 0 1 1 4.12-4.12"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/>',
}


def ICONS(name: str, size: int = 16) -> str:
    """Inline SVG markup for `name`, or an empty string if unknown."""
    path = _PATHS.get(name)
    return _SVG.format(s=size, p=path) if path else ""


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #

def fmt_pct(value: float, digits: int = 1, signed: bool = False) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    sign = "+" if signed and value > 0 else ""
    return f"{sign}{value * 100:.{digits}f}%"


def fmt_ratio(value: float, digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def fmt_money(value: float, symbol: str = "₹") -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{symbol}{value:,.2f}"


# --------------------------------------------------------------------------- #
# Chrome
# --------------------------------------------------------------------------- #

def inject_css() -> None:
    css = (_ASSETS / "styles.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def brand(name: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="qf-brand">'
        f'  <div class="qf-brand-mark">{ICONS("candles", 17)}</div>'
        f'  <div class="qf-brand-text">'
        f'    <div class="qf-brand-name">{html.escape(name)}</div>'
        f'    <div class="qf-brand-sub">{html.escape(subtitle)}</div>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def sidebar_group(label: str, icon: str = "") -> None:
    st.markdown(
        f'<div class="qf-group">{ICONS(icon, 13)}{html.escape(label)}</div>',
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str, pills: list[str]) -> None:
    st.markdown(
        f'<div class="qf-header">'
        f'  <div>'
        f'    <h1 class="qf-title">{html.escape(title)}</h1>'
        f'    <div class="qf-subtitle">{html.escape(subtitle)}</div>'
        f'  </div>'
        f'  <div class="qf-header-right">{"".join(pills)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def pill(text: str, icon: str = "", *, live: bool | None = None) -> str:
    """Header chip. `live` adds a status dot (True = green, False = grey)."""
    dot = ""
    if live is not None:
        dot = f'<span class="qf-dot{"" if live else " is-fallback"}"></span>'
    klass = "qf-pill is-live" if live else "qf-pill"
    return (f'<span class="{klass}">{dot}{ICONS(icon, 13)}'
            f'{html.escape(text)}</span>')


def section(index: int, title: str, note: str = "") -> None:
    note_html = f'<span class="qf-section-note">{html.escape(note)}</span>' if note else ""
    st.markdown(
        f'<div class="qf-section">'
        f'  <span class="qf-section-index">{index:02d}</span>'
        f'  <span class="qf-section-title">{html.escape(title)}</span>'
        f'  {note_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def card_head(title: str, icon: str = "", sub: str = "") -> None:
    sub_html = f'<div class="qf-card-sub">{html.escape(sub)}</div>' if sub else ""
    st.markdown(
        f'<div class="qf-card-head">'
        f'  <div class="qf-card-title">{ICONS(icon, 15)}{html.escape(title)}</div>'
        f'  {sub_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def metric(
    label: str,
    value: str,
    *,
    icon: str = "",
    delta: str | None = None,
    direction: Literal["up", "down", "flat"] = "flat",
    foot: str = "",
    tight: bool = False,
) -> None:
    """A stat tile. `delta` gets an arrow glyph; `foot` names the baseline."""
    arrow = {"up": "&#9650;", "down": "&#9660;", "flat": "&#8212;"}[direction]
    delta_html = ""
    if delta:
        delta_html = (f'<span class="qf-delta is-{direction}">{arrow}&nbsp;'
                      f'{html.escape(delta)}</span>')
    foot_html = f"<span>{html.escape(foot)}</span>" if foot else ""
    foot_block = (f'<div class="qf-metric-foot">{delta_html}{foot_html}</div>'
                  if (delta_html or foot_html) else "")

    st.markdown(
        f'<div class="qf-metric">'
        f'  <div class="qf-metric-label">{ICONS(icon, 14)}{html.escape(label)}</div>'
        f'  <div class="qf-metric-value{" is-tight" if tight else ""}">'
        f'{html.escape(value)}</div>'
        f'  {foot_block}'
        f'</div>',
        unsafe_allow_html=True,
    )


def note(text_html: str, *, warn: bool = False) -> None:
    """Inline callout. Takes pre-built HTML so callers can bold a figure."""
    st.markdown(
        f'<div class="qf-note{" is-warn" if warn else ""}">{text_html}</div>',
        unsafe_allow_html=True,
    )


def empty_state(title: str, body: str, icon: str = "candles") -> None:
    st.markdown(
        f'<div class="qf-empty">'
        f'  <div style="color:#3f3f46">{ICONS(icon, 34)}</div>'
        f'  <h3>{html.escape(title)}</h3>'
        f'  <p>{html.escape(body)}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )
