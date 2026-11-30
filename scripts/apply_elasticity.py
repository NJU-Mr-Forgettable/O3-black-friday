#!/usr/bin/env python3
"""Apply the fitted price response to task-1 base demand.

This is the hand-off between task 2 and task 3: given the task-1 base CSV
(``sku_id,date,mean,...``) and a discount plan (``sku_id,date,discount``),
write expected sales and a rough GMV/subsidy summary.  It does not choose
discounts and does not apply the stock cap; task 3 owns both.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from o3.baseline import price_of  # noqa: E402
from o3.elasticity import TIERS, PriceResponseModel  # noqa: E402


def read_base(path: Path, sku_id: list[str]) -> tuple[list[str], np.ndarray]:
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("base demand CSV 为空")
    if "mean" not in rows[0]:
        raise ValueError("base demand 需要 mean 列（一号 run_demand.py 的输出）")
    dates = sorted({row["date"] for row in rows})
    if len(dates) != 7:
        raise ValueError(f"base demand 需要 7 个日期，实际为 {len(dates)}")
    index = {sid: i for i, sid in enumerate(sku_id)}
    day_index = {day: t for t, day in enumerate(dates)}
    base = np.full((len(sku_id), 7), np.nan)
    for row in rows:
        if row["sku_id"] in index and row["date"] in day_index:
            base[index[row["sku_id"]], day_index[row["date"]]] = float(row["mean"])
    if np.isnan(base).any():
        raise ValueError(f"base demand 缺少 {int(np.isnan(base).sum())} 个 sku-day")
    if (base < 0).any():
        raise ValueError("base demand 不能为负")
    return dates, base


def read_discounts(path: Path, sku_id: list[str], dates: list[str]) -> np.ndarray:
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    index = {sid: i for i, sid in enumerate(sku_id)}
    day_index = {day: t for t, day in enumerate(dates)}
    q = np.full((len(sku_id), 7), np.nan)
    for row in rows:
        if row["sku_id"] in index and row["date"] in day_index:
            q[index[row["sku_id"]], day_index[row["date"]]] = float(row["discount"])
    if np.isnan(q).any():
        raise ValueError(f"折扣方案缺少 {int(np.isnan(q).sum())} 个 sku-day")
    allowed = np.asarray(TIERS)
    bad = ~np.isin(np.round(q, 6), np.round(allowed, 6))
    if bad.any():
        raise ValueError(f"有 {int(bad.sum())} 个折扣不在 {TIERS} 中")
    return q


def main() -> int:
    parser = argparse.ArgumentParser(description="把二号倍率应用到一号原价需求")
    parser.add_argument("--params", required=True, type=Path)
    parser.add_argument("--base-demand", required=True, type=Path)
    parser.add_argument("--discounts", type=Path, help="三号的折扣 CSV（sku_id,date,discount）")
    parser.add_argument("--uniform", type=float, help="没有 --discounts 时，用统一折扣生成")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    model = PriceResponseModel.load(args.params)
    dates, base = read_base(args.base_demand, list(model.sku_id))
    if args.discounts:
        q = read_discounts(args.discounts, list(model.sku_id), dates)
    elif args.uniform is not None:
        if args.uniform not in TIERS:
            parser.error(f"--uniform 必须是 {TIERS} 之一")
        q = np.full((model.n, 7), args.uniform)
    else:
        parser.error("需要 --discounts 或 --uniform")

    sales = model.exp_sales(base, q)
    price = np.array([[price_of(float(p), float(d)) for d in tier] for p, tier in zip(model.P0, q)])
    gmv = float(np.sum(price * sales))
    subsidy = float(np.sum((model.P0[:, None] - price) * sales))
    report = {
        "rows": int(model.n * 7),
        "base_units": float(base.sum()),
        "expected_units": float(sales.sum()),
        "gmv": gmv,
        "subsidy": subsidy,
        "average_discount": float(np.mean(q)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["sku_id", "date", "discount", "exp_sales"])
        for i, sku_id in enumerate(model.sku_id):
            for t, day in enumerate(dates):
                writer.writerow([sku_id, day, f"{q[i, t]:.1f}", f"{sales[i, t]:.6f}"])
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print(
        f"{model.n} SKU | GMV={gmv:,.0f} subsidy={subsidy:,.0f} "
        f"units={sales.sum():,.0f} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
