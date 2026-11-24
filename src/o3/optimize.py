"""Optimization contracts shared by demand, elasticity, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PricingDecision:
    sku_id: str
    date: str
    discount: float
    expected_sales: float | None = None


def validate_decisions(decisions: list[PricingDecision]) -> None:
    seen: set[tuple[str, str]] = set()
    for item in decisions:
        key = (item.sku_id, item.date)
        if key in seen:
            raise ValueError(f"重复 SKU/日期：{key}")
        seen.add(key)
        if item.discount not in (0.0, 0.1, 0.2, 0.3, 0.5):
            raise ValueError(f"非法折扣档：{item.discount}")
        if item.expected_sales is not None and item.expected_sales < 0:
            raise ValueError(f"预期销量不能为负：{item}")

