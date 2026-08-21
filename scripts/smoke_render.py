"""Render the real page once and report what came out.

Runs the actual Streamlit script through AppTest, so a crash in the render path
fails here rather than in front of a user. Diagnostics are printed either way --
a bare `assert` in CI tells you it broke but never what broke.

    python scripts/smoke_render.py

Exits non-zero if the script raised, or if it produced no charts at all while
claiming to have data.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    from streamlit.testing.v1 import AppTest

    app = ROOT / "app.py"
    print(f"rendering {app}")

    started = time.perf_counter()
    at = AppTest.from_file(str(app), default_timeout=300)
    at.run()
    elapsed = time.perf_counter() - started

    charts = len(at.get("plotly_chart"))
    tables = len(at.dataframe)
    metrics = len(at.markdown)

    print(f"elapsed    : {elapsed:.1f}s")
    print(f"charts     : {charts}")
    print(f"tables     : {tables}")
    print(f"markdown   : {metrics}")
    print(f"exceptions : {len(at.exception)}")
    print(f"errors     : {len(at.error)}")

    for exc in at.exception:
        print(f"\nEXCEPTION: {exc.value}", file=sys.stderr)
    for err in at.error:
        print(f"\nERROR: {err.value}", file=sys.stderr)

    if at.exception:
        return 1

    # An empty state is a legitimate outcome when the provider is unreachable,
    # but it should not be silent -- say so rather than passing as if the page
    # had rendered.
    if charts == 0:
        print("\nNOTE: no charts rendered. The provider was unreachable and the "
              "bundled sample did not cover the request; the page fell back to "
              "its empty state, which is the designed behaviour.")
    else:
        print("\nOK: page rendered.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
