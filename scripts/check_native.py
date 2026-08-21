"""Assert that the native core built and loads.

Without this the native-parity tests would skip and CI would pass green having
tested nothing extra.

    python scripts/check_native.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Runnable from anywhere, and independent of PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantfolio import engine


def main() -> int:
    info = engine.describe()
    print(f"backends available : {engine.available_backends()}")
    print(f"active             : {info.label}")
    print(f"version            : {info.version}")
    print(f"detail             : {info.detail}")

    if "native" not in engine.available_backends():
        print(f"\nFAIL: native backend unavailable -- {info.detail}", file=sys.stderr)
        return 1

    print("\nOK: native core is loadable, so the parity tests will run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
