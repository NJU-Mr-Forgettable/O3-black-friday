#!/usr/bin/env python3
"""Locally validate a submission CSV, optionally with the official checker."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from o3.validate import validate_main

if __name__ == "__main__":
    raise SystemExit(validate_main())
