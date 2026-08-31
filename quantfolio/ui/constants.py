"""Literals the design layer uses: class names, icon sizes, glyphs, copy.

Every CSS class the Python emits is named here rather than typed as a string
at each call site. That is what makes a rename in `assets/styles.css` a
find-and-replace in one file instead of a hunt through the markup.
"""

from __future__ import annotations

from typing import Final

# --------------------------------------------------------------------------- #
# CSS classes -- these must match assets/styles.css
# --------------------------------------------------------------------------- #

BRAND: Final[str] = "qf-brand"
BRAND_MARK: Final[str] = "qf-brand-mark"
BRAND_TEXT: Final[str] = "qf-brand-text"
BRAND_NAME: Final[str] = "qf-brand-name"
BRAND_SUB: Final[str] = "qf-brand-sub"

GROUP: Final[str] = "qf-group"

HEADER: Final[str] = "qf-header"
TITLE: Final[str] = "qf-title"
SUBTITLE: Final[str] = "qf-subtitle"
HEADER_RIGHT: Final[str] = "qf-header-right"

PILL: Final[str] = "qf-pill"
PILL_LIVE: Final[str] = "qf-pill is-live"
DOT: Final[str] = "qf-dot"
DOT_FALLBACK: Final[str] = "qf-dot is-fallback"

SECTION: Final[str] = "qf-section"
SECTION_INDEX: Final[str] = "qf-section-index"
SECTION_TITLE: Final[str] = "qf-section-title"
SECTION_NOTE: Final[str] = "qf-section-note"

CARD_HEAD: Final[str] = "qf-card-head"
CARD_TITLE: Final[str] = "qf-card-title"
CARD_SUB: Final[str] = "qf-card-sub"
CARD_CAPTION: Final[str] = "qf-card-caption"

METRIC: Final[str] = "qf-metric"
METRIC_LABEL: Final[str] = "qf-metric-label"
METRIC_VALUE: Final[str] = "qf-metric-value"
METRIC_VALUE_TIGHT: Final[str] = "is-tight"
METRIC_FOOT: Final[str] = "qf-metric-foot"
DELTA: Final[str] = "qf-delta"

NOTE: Final[str] = "qf-note"
NOTE_WARN: Final[str] = "is-warn"
NOTE_LIST: Final[str] = "qf-note-list"

EMPTY: Final[str] = "qf-empty"
EMPTY_ICON: Final[str] = "qf-empty-icon"

WEIGHT_SYMBOL: Final[str] = "qf-weight-symbol"
ALLOC_TOTAL: Final[str] = "qf-alloc-total"
ALLOC_VALUE: Final[str] = "qf-alloc-value"
ALLOC_OK: Final[str] = "is-ok"
ALLOC_OFF: Final[str] = "is-off"

FOOTER: Final[str] = "qf-footer"


# --------------------------------------------------------------------------- #
# Icon sizes -- the design uses four, so there are four names
# --------------------------------------------------------------------------- #

ICON_BRAND: Final[int] = 17
ICON_GROUP: Final[int] = 13
ICON_PILL: Final[int] = 13
ICON_METRIC: Final[int] = 14
ICON_CARD: Final[int] = 15
ICON_EMPTY: Final[int] = 34


# --------------------------------------------------------------------------- #
# Glyphs
# --------------------------------------------------------------------------- #

#: A delta never relies on colour alone. Every one ships with an arrow, and the
#: caller supplies a written baseline alongside it.
ARROW_UP: Final[str] = "&#9650;"
ARROW_DOWN: Final[str] = "&#9660;"
ARROW_FLAT: Final[str] = "&#8212;"

ARROWS: Final[dict[str, str]] = {
    "up": ARROW_UP,
    "down": ARROW_DOWN,
    "flat": ARROW_FLAT,
}

NBSP: Final[str] = "&nbsp;"


# --------------------------------------------------------------------------- #
# Copy
# --------------------------------------------------------------------------- #

#: Tolerance before the allocation total stops reading as "100%".
ALLOCATION_TOLERANCE: Final[float] = 0.05
ALLOCATION_LABEL: Final[str] = "Total allocated"
ALLOCATION_FORMAT: Final[str] = "{total:.2f}%"

SECTION_INDEX_FORMAT: Final[str] = "{index:02d}"
