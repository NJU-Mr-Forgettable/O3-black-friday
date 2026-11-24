"""Base-demand model boundary owned by the demand workstream."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DemandEstimate:
    sku_id: str
    date: str
    mean: float
    lower: float
    upper: float


def validate_estimates(estimates: list[DemandEstimate]) -> None:
    """Validate the shared output contract without prescribing a model."""
    for item in estimates:
        if not (0 <= item.lower <= item.mean <= item.upper):
            raise ValueError(f"需求区间不合法：{item}")

