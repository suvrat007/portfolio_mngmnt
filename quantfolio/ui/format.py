"""Number formatting for display.

One place for every "how does a number become text" decision, so a percentage
looks the same on a stat tile as it does in a caption. Non-finite values render
as an em dash rather than "nan" -- a missing number should look missing.
"""

from __future__ import annotations

import numpy as np

__all__ = ["fmt_money", "fmt_pct", "fmt_ratio"]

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
