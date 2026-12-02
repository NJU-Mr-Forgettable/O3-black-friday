"""Legal discount tiers and gross-margin rules shared by baseline and optimizer."""

from __future__ import annotations

from .data import Sku

TIERS: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.5)
MIN_MARGIN = 0.05


def price_of(orig_price: float, discount: float) -> float:
    """Return the promo price in yuan, matching the official cent rounding."""
    cents = int(round(orig_price * 100))
    multiplier = int(round((1 - discount) * 10_000))
    return ((cents * multiplier + 5_000) // 10_000) / 100.0


def margin_ok(sku: Sku, discount: float, min_margin: float = MIN_MARGIN) -> bool:
    """True when the tier's gross margin is at least ``min_margin``."""
    price_cents = int(round(price_of(sku.orig_price, discount) * 100))
    cost_cents = int(round(sku.cost * 100))
    margin_bp = int(round(min_margin * 10_000))
    return (price_cents - cost_cents) * 10_000 >= margin_bp * price_cents


def legal_tiers(sku: Sku, min_margin: float = MIN_MARGIN) -> tuple[float, ...]:
    """Margin-feasible tiers in ascending discount order."""
    return tuple(tier for tier in TIERS if margin_ok(sku, tier, min_margin))


def legal_tier_at_most(
    sku: Sku,
    target_discount: float,
    min_margin: float = MIN_MARGIN,
) -> float:
    """Deepest legal tier no deeper than ``target_discount``."""
    if target_discount not in TIERS:
        raise ValueError(f"目标折扣必须是 {TIERS} 之一")
    for index in range(TIERS.index(target_discount), -1, -1):
        if margin_ok(sku, TIERS[index], min_margin):
            return TIERS[index]
    raise ValueError(f"{sku.sku_id} 即使原价销售也无法满足最低毛利")
