"""Portfolio Risk Analytics -- Streamlit entry point.

    streamlit run app.py

Everything the page does lives in `quantfolio.page`. This file exists to call
`set_page_config` before any other Streamlit command, which Streamlit requires,
and then hand over.
"""

from __future__ import annotations

import streamlit as st

from quantfolio.page import constants as C

st.set_page_config(
    page_title=C.PAGE_TITLE,
    page_icon=str(C.FAVICON) if C.FAVICON.exists() else C.FAVICON_FALLBACK,
    layout=C.PAGE_LAYOUT,
    initial_sidebar_state=C.SIDEBAR_STATE,
)

from quantfolio.page import run  # noqa: E402  -- must follow set_page_config

if __name__ == "__main__":
    run()
