"""The design layer: every piece of markup the app emits.

    constants.py    CSS class names, icon sizes, glyphs, copy
    icons.py        the inline SVG set
    format.py       how a number becomes text
    components.py   the markup itself -- no inline styles, everything escaped

Nothing here calculates. Nothing outside here writes HTML.
"""

from __future__ import annotations

from . import constants
from .components import (
    allocation_total,
    brand,
    card_head,
    chart_caption,
    empty_state,
    footer,
    inject_css,
    issue_list,
    metric,
    note,
    page_header,
    pill,
    section,
    sidebar_group,
    weight_symbol,
)
from .format import fmt_money, fmt_pct, fmt_ratio
from .icons import ICONS

__all__ = [
    "ICONS",
    "allocation_total",
    "brand",
    "card_head",
    "chart_caption",
    "constants",
    "empty_state",
    "fmt_money",
    "fmt_pct",
    "fmt_ratio",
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
