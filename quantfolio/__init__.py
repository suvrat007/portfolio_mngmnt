"""quantfolio -- portfolio risk and mean-variance analytics for NSE equities.

Layering, outermost first: app.py -> ui -> charts -> analytics -> data/engine
-> cpp/. Nothing below `analytics` imports Streamlit except `data`, and that
only for its cache decorator.
"""

from __future__ import annotations

__version__ = "1.0.0"

__all__ = ["__version__"]
