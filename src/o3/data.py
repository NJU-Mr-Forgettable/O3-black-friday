"""Read and validate the immutable competition data package."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REQUIRED_BATCH_FILES = ("history.csv", "promo_skus.csv", "constraints.json")
PROTECTED_BATCH_FILES = (
    "history.csv",
    "promo_skus.csv",
    "constraints.json",
    "sample_submission.csv",
)


@dataclass(frozen=True)
class Sku:
    sku_id: str
    category: str
    sub_category: str
    price_band: int
    orig_price: float
    cost: float
    promo_stock: int


def validate_batch_dir(data_dir: str | Path) -> Path:
    """Return a resolved batch directory or raise a useful error."""
    path = Path(data_dir).expanduser().resolve()
    missing = [name for name in REQUIRED_BATCH_FILES if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"数据目录缺少文件：{', '.join(missing)}；目录={path}")
    return path


def ensure_safe_output(output: str | Path, data_dir: str | Path) -> Path:
    """Return the resolved output path, rejecting official input files."""
    data_path = Path(data_dir).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    protected = {(data_path / name).resolve() for name in PROTECTED_BATCH_FILES}
    if output_path in protected:
        raise ValueError("输出路径不能覆盖官方数据文件")
    return output_path


def read_constraints(data_dir: str | Path) -> dict[str, Any]:
    path = validate_batch_dir(data_dir)
    with (path / "constraints.json").open(encoding="utf-8") as handle:
        constraints = json.load(handle)
    dates = constraints.get("promo_dates")
    if not isinstance(dates, list) or len(dates) != 7 or len(set(dates)) != 7:
        raise ValueError("constraints.json 中 promo_dates 必须是七个不重复日期")
    return constraints


def read_skus(data_dir: str | Path) -> list[Sku]:
    path = validate_batch_dir(data_dir)
    with (path / "promo_skus.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = [
            Sku(
                sku_id=row["sku_id"],
                category=row["category"],
                sub_category=row["sub_category"],
                price_band=int(row["price_band"]),
                orig_price=float(row["orig_price"]),
                cost=float(row["cost"]),
                promo_stock=int(row["promo_stock"]),
            )
            for row in csv.DictReader(handle)
        ]
    if len(rows) != 1000 or len({row.sku_id for row in rows}) != len(rows):
        raise ValueError(f"promo_skus.csv 应包含 1000 个不重复 SKU，实际为 {len(rows)}")
    return rows


def summarize_history(data_dir: str | Path) -> dict[str, Any]:
    path = validate_batch_dir(data_dir)
    row_count = 0
    skus: set[str] = set()
    categories: set[str] = set()
    sub_categories: set[str] = set()
    price_tests: dict[str, int] = {}
    events: dict[str, int] = {}
    stock_zero = 0
    sellout_rows = 0

    with (path / "history.csv").open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            row_count += 1
            skus.add(row["sku_id"])
            categories.add(row["category"])
            sub_categories.add(row["sub_category"])
            price_tests[row["price_test"]] = price_tests.get(row["price_test"], 0) + 1
            events[row["site_event"]] = events.get(row["site_event"], 0) + 1
            stock = int(row["stock_available"])
            sales = int(row["sales"])
            stock_zero += stock == 0
            sellout_rows += stock > 0 and sales >= stock

    return {
        "rows": row_count,
        "skus": len(skus),
        "categories": len(categories),
        "sub_categories": len(sub_categories),
        "price_test": price_tests,
        "site_event": events,
        "stock_zero_rows": stock_zero,
        "positive_stock_sellout_rows": sellout_rows,
    }

