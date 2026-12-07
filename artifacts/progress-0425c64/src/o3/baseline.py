"""Reproducible fixed-tier baseline submission generator."""

from __future__ import annotations

import csv
from pathlib import Path

from .data import ensure_safe_output, read_constraints, read_skus
from .pricing import MIN_MARGIN, TIERS, legal_tier_at_most, margin_ok, price_of

__all__ = [
    "MIN_MARGIN",
    "TIERS",
    "legal_tier_at_most",
    "margin_ok",
    "price_of",
    "write_uniform_submission",
]


def write_uniform_submission(
    data_dir: str | Path,
    output: str | Path,
    target_discount: float = 0.2,
) -> int:
    """Write one legal tier per SKU for all seven dates and return row count."""
    data_path = Path(data_dir).expanduser().resolve()
    output_path = ensure_safe_output(output, data_path)
    constraints = read_constraints(data_path)
    skus = read_skus(data_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["sku_id", "date", "discount"])
        for sku in skus:
            discount = legal_tier_at_most(sku, target_discount)
            for date in constraints["promo_dates"]:
                writer.writerow([sku.sku_id, date, f"{discount:.1f}"])
                count += 1
    return count
