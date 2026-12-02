#!/usr/bin/env python3
"""Print stable structural diagnostics for both competition batches."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from o3.data import read_constraints, read_skus, summarize_history  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    args = parser.parse_args()

    result = {}
    for batch in ("开发自测包", "正式盲评包"):
        batch_dir = args.data_root / batch
        constraints = read_constraints(batch_dir)
        skus = read_skus(batch_dir)
        result[batch] = {
            **summarize_history(batch_dir),
            "promo_skus": len(skus),
            "promo_stock": sum(sku.promo_stock for sku in skus),
            "subsidy_budget": constraints["subsidy_budget"],
            "promo_dates": constraints["promo_dates"],
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

