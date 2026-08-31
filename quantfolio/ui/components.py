"""Every piece of markup the app emits.

The rule this file exists to enforce: **no inline styles anywhere**. A
component picks a class from `constants.py`; `assets/styles.css` decides what
it looks like. Before this split, `app.py` carried raw `<div style="...">`
blocks with hard-coded hex colours, which meant the theme lived in two places
and only one of them was the theme.

Second rule: everything interpolated is escaped. Ticker symbols come from a
free-text box and end up inside this markup.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Literal

import streamlit as st

from . import constants as C
from .icons import ICONS

__all__ = [
    "allocation_total",
    "brand",
    "card_head",
    "chart_caption",
    "empty_state",
    "footer",
    "inject_css",
    "issue_list",
    "metric",
    "note",
    "page_header",
    "pill",
    "section",
    "sidebar_group",
    "weight_symbol",
]

_ASSETS = Path(__file__).resolve().parents[2] / "assets"


def _write(markup: str) -> None:
    """Every component funnels through here, so `unsafe_allow_html` appears
    once in the codebase rather than at twenty call sites."""
    st.markdown(markup, unsafe_allow_html=True)


def inject_css() -> None:
    """Load the stylesheet. Called once, first thing on the page."""
    _write(f"<style>{(_ASSETS / 'styles.css').read_text(encoding='utf-8')}</style>")


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

def brand(name: str, subtitle: str) -> None:
    _write(
        f'<div class="{C.BRAND}">'
        f'  <div class="{C.BRAND_MARK}">{ICONS("candles", C.ICON_BRAND)}</div>'
        f'  <div class="{C.BRAND_TEXT}">'
        f'    <div class="{C.BRAND_NAME}">{html.escape(name)}</div>'
        f'    <div class="{C.BRAND_SUB}">{html.escape(subtitle)}</div>'
        f'  </div>'
        f'</div>'
    )


def sidebar_group(label: str, icon: str = "") -> None:
    _write(f'<div class="{C.GROUP}">{ICONS(icon, C.ICON_GROUP)}'
           f'{html.escape(label)}</div>')


def weight_symbol(symbol: str) -> None:
    """The ticker label beside a weight input."""
    _write(f'<div class="{C.WEIGHT_SYMBOL}">{html.escape(symbol)}</div>')


def allocation_total(total: float) -> None:
    """Running total of the weight inputs.

    Colour is a hint, not the message -- the number itself is always shown, so
    the state is readable without it.
    """
    off = abs(total - 100.0) >= C.ALLOCATION_TOLERANCE
    state = C.ALLOC_OFF if off else C.ALLOC_OK
    _write(
        f'<div class="{C.ALLOC_TOTAL}">'
        f'<span>{C.ALLOCATION_LABEL}</span>'
        f'<span class="{C.ALLOC_VALUE} {state}">'
        f'{C.ALLOCATION_FORMAT.format(total=total)}</span>'
        f'</div>'
    )


# --------------------------------------------------------------------------- #
# Page chrome
# --------------------------------------------------------------------------- #

def page_header(title: str, subtitle: str, pills: list[str]) -> None:
    _write(
        f'<div class="{C.HEADER}">'
        f'  <div>'
        f'    <h1 class="{C.TITLE}">{html.escape(title)}</h1>'
        f'    <div class="{C.SUBTITLE}">{html.escape(subtitle)}</div>'
        f'  </div>'
        f'  <div class="{C.HEADER_RIGHT}">{"".join(pills)}</div>'
        f'</div>'
    )


def pill(text: str, icon: str = "", *, live: bool | None = None) -> str:
    """Header chip. Returns markup rather than writing it -- the header takes
    a list of them. `live` adds a status dot."""
    dot = ""
    if live is not None:
        dot = f'<span class="{C.DOT if live else C.DOT_FALLBACK}"></span>'
    klass = C.PILL_LIVE if live else C.PILL
    return (f'<span class="{klass}">{dot}{ICONS(icon, C.ICON_PILL)}'
            f'{html.escape(text)}</span>')


def section(index: int, title: str, note: str = "") -> None:
    note_html = (f'<span class="{C.SECTION_NOTE}">{html.escape(note)}</span>'
                 if note else "")
    _write(
        f'<div class="{C.SECTION}">'
        f'  <span class="{C.SECTION_INDEX}">'
        f'{C.SECTION_INDEX_FORMAT.format(index=index)}</span>'
        f'  <span class="{C.SECTION_TITLE}">{html.escape(title)}</span>'
        f'  {note_html}'
        f'</div>'
    )


# --------------------------------------------------------------------------- #
# Cards
# --------------------------------------------------------------------------- #

def card_head(title: str, icon: str = "", sub: str = "") -> None:
    sub_html = f'<div class="{C.CARD_SUB}">{html.escape(sub)}</div>' if sub else ""
    _write(
        f'<div class="{C.CARD_HEAD}">'
        f'  <div class="{C.CARD_TITLE}">{ICONS(icon, C.ICON_CARD)}'
        f'{html.escape(title)}</div>'
        f'  {sub_html}'
        f'</div>'
    )


def chart_caption(text: str) -> None:
    """The one-line "so what" under a figure."""
    _write(f'<div class="{C.CARD_SUB} {C.CARD_CAPTION}">{html.escape(text)}</div>')


def metric(label: str, value: str, *, icon: str = "", delta: str | None = None,
           direction: Literal["up", "down", "flat"] = "flat",
           foot: str = "", tight: bool = False) -> None:
    """A stat tile.

    The delta carries an arrow glyph and `foot` names the baseline, so neither
    the sign nor what it is measured against rests on colour.
    """
    delta_html = ""
    if delta:
        delta_html = (f'<span class="{C.DELTA} is-{direction}">'
                      f'{C.ARROWS[direction]}{C.NBSP}{html.escape(delta)}</span>')
    foot_html = f"<span>{html.escape(foot)}</span>" if foot else ""
    foot_block = (f'<div class="{C.METRIC_FOOT}">{delta_html}{foot_html}</div>'
                  if (delta_html or foot_html) else "")
    tight_class = f" {C.METRIC_VALUE_TIGHT}" if tight else ""

    _write(
        f'<div class="{C.METRIC}">'
        f'  <div class="{C.METRIC_LABEL}">{ICONS(icon, C.ICON_METRIC)}'
        f'{html.escape(label)}</div>'
        f'  <div class="{C.METRIC_VALUE}{tight_class}">{html.escape(value)}</div>'
        f'  {foot_block}'
        f'</div>'
    )


# --------------------------------------------------------------------------- #
# Callouts
# --------------------------------------------------------------------------- #

def note(text_html: str, *, warn: bool = False) -> None:
    """Inline callout. Takes pre-built HTML so a caller can bold a figure --
    which makes escaping the caller's job for this one function."""
    warn_class = f" {C.NOTE_WARN}" if warn else ""
    _write(f'<div class="{C.NOTE}{warn_class}">{text_html}</div>')


def issue_list(title: str, items: list[tuple[str, str]], *,
               warn: bool = False) -> None:
    """A callout wrapping `(subject, detail)` pairs as a list.

    Escaping happens here rather than at the call site: these subjects are
    ticker symbols, which originate in a text box the user controls.
    """
    rows = "".join(
        f"<li><strong>{html.escape(subject)}</strong> — {html.escape(detail)}</li>"
        for subject, detail in items
    )
    heading = f"{html.escape(title)}:" if title else ""
    note(f'{heading}<ul class="{C.NOTE_LIST}">{rows}</ul>', warn=warn)


def empty_state(title: str, body: str, icon: str = "candles") -> None:
    _write(
        f'<div class="{C.EMPTY}">'
        f'  <div class="{C.EMPTY_ICON}">{ICONS(icon, C.ICON_EMPTY)}</div>'
        f'  <h3>{html.escape(title)}</h3>'
        f'  <p>{html.escape(body)}</p>'
        f'</div>'
    )


def footer(lines: list[str]) -> None:
    """Provenance and the disclaimer, at the bottom of the page."""
    body = "<br>".join(html.escape(line) for line in lines)
    _write(f'<div class="{C.FOOTER}">{body}</div>')
