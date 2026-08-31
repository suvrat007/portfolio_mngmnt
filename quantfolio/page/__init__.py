"""The page layer: everything that draws the Streamlit app.

    constants.py   page metadata, widget config, session keys, copy
    sidebar.py     every input, and the dict it returns
    sections.py    the four dashboard sections
    shell.py       reusable furniture -- card, callouts, quality panel, footer
    main.py        the render sequence

`app.py` at the repo root is a four-line entry point that calls `main.run()`.
"""

from __future__ import annotations

from .main import run

__all__ = ["run"]
