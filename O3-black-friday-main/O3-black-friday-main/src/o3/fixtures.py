"""Deterministic synthetic data package and artifact generators.

The official data package never enters Git, so integration tests, stress
tests and offline one-click runs use these seeded generators instead.
Outputs follow the exact schemas consumed by ``o3.data``, ``o3.pipeline``
and the official submission format, and are bit-for-bit reproducible for a
given seed.
"""

from __future__ import annotations

import csv
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .pricing import TIERS

CATEGORIES = ("女装", "男装", "鞋靴", "箱包", "配饰")
SUBCATEGORIES = ("上衣", "裤装", "裙装", "外套", "内搭")

DEFAULT_PROMO_START = "2025-11-22"
DEFAULT_HISTORY_DAYS = 90
DEFAULT_DEV_BUDGET = 735100.0
DEFAULT_OFFICIAL_BUDGET = 661600.0

PROMO_SKU_COLUMNS = (
    "sku_id",
    "category",
    "sub_category",
    "price_band",
    "orig_price",
    "cost",
    "promo_stock",
)

HISTORY_COLUMNS = (
    "sku_id",
    "date",
    "category",
    "sub_category",
    "price_band",
    "orig_price",
    "cost",
    "price_test",
    "site_event",
    "stock_available",
    "sales",
)

__all__ = [
    "promo_dates",
    "make_skus",
    "write_demand_artifact",
    "write_response_artifact",
    "write_synthetic_batch",
]


def promo_dates(start: str = DEFAULT_PROMO_START, count: int = 7) -> tuple[str, ...]:
    """Return ``count`` consecutive promo dates starting at ``start``."""
    first = date.fromisoformat(start)
    return tuple((first + timedelta(days=index)).isoformat() for index in range(count))


def make_skus(
    rng: np.random.Generator,
    n_skus: int = 1000,
    *,
    violation_ratio: float = 0.0,
) -> list[dict]:
    """Build ``n_skus`` synthetic promo SKU records with seeded randomness.

    By default every SKU keeps a cost that satisfies the 5% gross-margin
    floor even at full price, so both the baseline and optimizer paths run
    on the fixture. ``violation_ratio`` is the fraction of SKUs whose cost
    is pushed above the original price, simulating the margin-violating
    SKUs the optimizer must flag and zero instead of crashing.
    """
    skus: list[dict] = []
    violation_count = int(round(n_skus * violation_ratio))
    for index in range(n_skus):
        orig_price = round(float(rng.uniform(9.9, 500.0)), 2)
        if index < violation_count:
            cost = round(orig_price * float(rng.uniform(1.01, 1.10)), 2)
        else:
            cost = round(orig_price * float(rng.uniform(0.30, 0.94)), 2)
        skus.append(
            {
                "sku_id": f"N{index:04d}",
                "category": CATEGORIES[index % len(CATEGORIES)],
                "sub_category": SUBCATEGORIES[index % len(SUBCATEGORIES)],
                "price_band": int(rng.integers(1, 6)),
                "orig_price": orig_price,
                "cost": cost,
                "promo_stock": int(rng.integers(0, 3000)),
            }
        )
    return skus


def write_synthetic_batch(
    root: str | Path,
    *,
    seed: int = 20261124,
    n_skus: int = 1000,
    subsidy_budget: float = DEFAULT_OFFICIAL_BUDGET,
    promo_start: str = DEFAULT_PROMO_START,
    history_days: int = DEFAULT_HISTORY_DAYS,
    violation_ratio: float = 0.0,
) -> dict:
    """Write ``history.csv``, ``promo_skus.csv`` and ``constraints.json`` under ``root``.

    Returns a summary dict with ``sku_ids`` and ``promo_dates`` so callers
    can generate matching demand/response artifacts for the same batch.
    """
    rng = np.random.default_rng(seed)
    target = Path(root).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    dates = promo_dates(promo_start)
    skus = make_skus(rng, n_skus, violation_ratio=violation_ratio)

    constraints = {"promo_dates": list(dates), "subsidy_budget": float(subsidy_budget)}
    (target / "constraints.json").write_text(
        json.dumps(constraints, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with (target / "promo_skus.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PROMO_SKU_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(skus)

    first_promo_day = date.fromisoformat(promo_start)
    history_rows = 0
    with (target / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(list(HISTORY_COLUMNS))
        for sku in skus:
            for offset in range(history_days):
                day = (first_promo_day - timedelta(days=history_days - offset)).isoformat()
                price_test = int(rng.choice([0, 0, 1, 2]))
                site_event = int(rng.integers(0, 2))
                base_rate = float(rng.uniform(0.5, 6.0)) * (1.25 if price_test else 1.0)
                sales = int(rng.poisson(base_rate))
                stock_available = int(rng.integers(0, 200))
                writer.writerow(
                    [
                        sku["sku_id"],
                        day,
                        sku["category"],
                        sku["sub_category"],
                        sku["price_band"],
                        sku["orig_price"],
                        sku["cost"],
                        price_test,
                        site_event,
                        stock_available,
                        sales,
                    ]
                )
                history_rows += 1

    return {
        "root": str(target),
        "seed": seed,
        "skus": n_skus,
        "sku_ids": [sku["sku_id"] for sku in skus],
        "history_rows": history_rows,
        "promo_dates": list(dates),
        "subsidy_budget": float(subsidy_budget),
    }


def write_demand_artifact(
    path: str | Path,
    sku_ids: list[str],
    dates: list[str],
    *,
    seed: int = 20261124,
    mean_range: tuple[float, float] = (1.0, 50.0),
    noise: float = 0.2,
) -> Path:
    """Write a ``sku_id,date,mean,lower,upper`` demand artifact CSV."""
    rng = np.random.default_rng(seed)
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["sku_id", "date", "mean", "lower", "upper"])
        for sku_id in sku_ids:
            for day_index, day in enumerate(dates):
                # mild ramp into Black Friday keeps the fixture realistic
                mean = float(rng.uniform(*mean_range)) * (1.0 + 0.05 * day_index)
                half = mean * noise
                writer.writerow(
                    [sku_id, day, f"{mean:.6f}", f"{max(0.0, mean - half):.6f}", f"{mean + half:.6f}"]
                )
    return target


def write_response_artifact(
    path: str | Path,
    sku_ids: list[str],
    dates: list[str],
    *,
    seed: int = 20261124,
    tier_uplifts: dict[float, tuple[float, float]] | None = None,
) -> Path:
    """Write a ``sku_id,date,discount,demand_multiplier`` response artifact CSV."""
    rng = np.random.default_rng(seed)
    if tier_uplifts is None:
        tier_uplifts = {
            0.0: (1.0, 1.0),
            0.1: (1.15, 1.45),
            0.2: (1.35, 1.85),
            0.3: (1.55, 2.05),
            0.5: (0.90, 1.35),
        }
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["sku_id", "date", "discount", "demand_multiplier"])
        for sku_id in sku_ids:
            for day in dates:
                for tier in TIERS:
                    low, high = tier_uplifts[tier]
                    multiplier = 1.0 if tier == 0.0 else float(rng.uniform(low, high))
                    writer.writerow([sku_id, day, f"{tier:.1f}", f"{multiplier:.6f}"])
    return target
