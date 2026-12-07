"""Dependency-free, reproducible baseline submission generator."""

from __future__ import annotations

import csv
from pathlib import Path

from .data import Sku, read_constraints, read_skus


TIERS = (0.0, 0.1, 0.2, 0.3, 0.5)
MIN_MARGIN = 0.05


def price_of(orig_price: float, discount: float) -> float:
    """Match the official integer-cent price rounding implementation."""
    cents = int(round(orig_price * 100))
    multiplier = int(round((1 - discount) * 10_000))
    return ((cents * multiplier + 5_000) // 10_000) / 100.0


def margin_ok(sku: Sku, discount: float) -> bool:
    price_cents = int(round(price_of(sku.orig_price, discount) * 100))
    cost_cents = int(round(sku.cost * 100))
    return (price_cents - cost_cents) * 100 >= int(MIN_MARGIN * 100) * price_cents


def legal_tier_at_most(sku: Sku, target_discount: float) -> float:
    if target_discount not in TIERS:
        raise ValueError(f"目标折扣必须是 {TIERS} 之一")
    target_index = TIERS.index(target_discount)
    for index in range(target_index, -1, -1):
        if margin_ok(sku, TIERS[index]):
            return TIERS[index]
    raise ValueError(f"{sku.sku_id} 即使原价销售也无法满足最低毛利")


def write_uniform_submission(
    data_dir: str | Path,
    output: str | Path,
    target_discount: float = 0.2,
) -> int:
    """Write one legal tier per SKU for all seven dates and return row count."""
    data_path = Path(data_dir).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    constraints = read_constraints(data_path)
    skus = read_skus(data_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    protected_inputs = {
        (data_path / name).resolve()
        for name in ("history.csv", "promo_skus.csv", "constraints.json", "sample_submission.csv")
    }
    if output_path in protected_inputs:
        raise ValueError("输出路径不能覆盖官方数据文件")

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

