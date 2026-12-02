"""Generate the constrained discount plan submission."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from o3.pipeline import optimize_main


if __name__ == "__main__":
    raise SystemExit(optimize_main())
