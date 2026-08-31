"""Shared charting chassis.

The pieces every figure is built from, kept apart from any particular chart so
a feature package can use them without importing `charts.py` and dragging in
nine unrelated builders.
"""

from __future__ import annotations

from .chrome import (
    HOVER,
    Chart,
    base_layout,
    endpoint_label,
    pct,
    style_axes,
)

__all__ = [
    "HOVER",
    "Chart",
    "base_layout",
    "endpoint_label",
    "pct",
    "style_axes",
]
