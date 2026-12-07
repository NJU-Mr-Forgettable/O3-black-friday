"""Price-response model boundary owned by the elasticity workstream."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PriceResponse:
    sku_id: str
    date: str
    discount: float
    demand_multiplier: float


def validate_responses(responses: list[PriceResponse]) -> None:
    for item in responses:
        if item.discount not in (0.0, 0.1, 0.2, 0.3, 0.5):
            raise ValueError(f"非法折扣档：{item.discount}")
        if item.demand_multiplier < 0:
            raise ValueError(f"需求倍率不能为负：{item}")

