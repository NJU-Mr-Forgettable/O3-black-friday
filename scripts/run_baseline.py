#!/usr/bin/env python3
"""Generate a safe or fixed-tier legal baseline submission."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from o3.pipeline import baseline_main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(baseline_main())

