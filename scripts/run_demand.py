#!/usr/bin/env python3
"""Generate task 1 forecasts and optionally report historical holdout metrics."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from o3.demand import (
    DEMAND_VARIANTS, DemandConfig, DemandEstimate, DemandModel, History,
    fit_demand, forecast_batch, validate_estimates,
)


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    total = float(actual.sum())
    return {
        "actual_total": total,
        "predicted_total": float(predicted.sum()),
        "wape": float(np.abs(predicted - actual).sum() / total),
        "total_bias": float(predicted.sum() / total - 1),
    }


def regular_sales_baseline(history: History) -> np.ndarray:
    days = np.flatnonzero(history.event == "regular")[-28:]
    stocked = history.stock[:, days] > 0
    return (history.sales[:, days] * stocked).sum(axis=1) / np.maximum(stocked.sum(axis=1), 1)


def historical_holdout(model: DemandModel) -> dict:
    history = model.history
    periods = []
    for phase in ("regular", "warmup"):
        length = 7
        candidates = [
            start for start in range(21, len(history.dates) - length + 1)
            if np.all(history.event[start:start + length] == phase)
        ]
        if candidates:
            periods.append((phase, phase, candidates[-1], candidates[-1] + length))
    event_days = np.flatnonzero(history.event == "event")
    if len(event_days):
        runs = np.split(event_days, np.flatnonzero(np.diff(event_days) != 1) + 1)
        for run in runs[1:]:
            start, end = int(run[0]), int(run[-1]) + 1
            key = "event" if end - 1 == event_days[-1] else f"event_{history.dates[start].isoformat()}"
            periods.append((key, "event", start, end))
    windows = {}
    for key, phase, start, end in periods:
        training, test = history.window(0, start), history.window(start, end)
        fitted = fit_demand(training, model.config)
        neutral, _, _ = fitted.forecast(test.dates, phase)
        # Known historical prices are used only to map forecasts back to the observed price regime.
        predicted_sales = neutral * fitted.history_price_multiplier(test.log_discount)
        reference = np.broadcast_to(regular_sales_baseline(training)[:, None], test.sales.shape)
        uncensored = test.stock > test.sales
        windows[key] = {
            "start": test.dates[0].isoformat(),
            "end": test.dates[-1].isoformat(),
            "uncensored_rows": int(uncensored.sum()),
            "forecast": metrics(test.sales[uncensored], predicted_sales[uncensored]),
            "trailing_regular_sales": metrics(test.sales[uncensored], reference[uncensored]),
        }
    return windows


def compare_development(data_dir: Path, model: DemandModel, dates: tuple[date, ...], mean: np.ndarray) -> dict:
    with (data_dir / "development_scenario.json").open(encoding="utf-8") as handle:
        scenario = json.load(handle)
    if scenario.get("batch") != "development" or scenario["dates"] != [day.isoformat() for day in dates]:
        raise ValueError("公开场景批次或日期与当前预测不匹配")
    index = {sku_id: i for i, sku_id in enumerate(scenario["sku_id"])}
    if set(index) != {sku.sku_id for sku in model.history.skus}:
        raise ValueError("公开场景的 SKU 与当前预测不匹配")
    actual = np.asarray(scenario["base"])[[index[sku.sku_id] for sku in model.history.skus]]
    reference = np.broadcast_to(regular_sales_baseline(model.history)[:, None], mean.shape)
    categories = np.asarray([sku.category for sku in model.history.skus])
    by_category = {
        category: metrics(actual[categories == category], mean[categories == category])
        for category in np.unique(categories)
    }
    category_absolute_error = sum(
        abs(item["predicted_total"] - item["actual_total"]) for item in by_category.values()
    )
    return {
        "forecast": metrics(actual, mean),
        "trailing_regular_sales": metrics(actual, reference),
        "daily_total": metrics(actual.sum(axis=0), mean.sum(axis=0)),
        "category_total_wape": category_absolute_error / float(actual.sum()),
        "by_category": by_category,
        "by_day": {
            day.isoformat(): metrics(actual[:, t], mean[:, t])
            for t, day in enumerate(dates)
        },
    }


def late_demand_weights(mean: np.ndarray) -> np.ndarray:
    """Shift demand toward the last two days while preserving each SKU total."""
    weights = np.ones(mean.shape[1])
    weights[-2:] = 1.25
    total = mean.sum(axis=1, keepdims=True)
    weighted_total = (mean * weights).sum(axis=1, keepdims=True)
    scale = np.divide(total, weighted_total, out=np.ones_like(total), where=weighted_total > 0)
    return scale * weights


def write_forecast(output: Path, estimates: list[DemandEstimate]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("sku_id", "date", "mean", "lower", "upper"))
        writer.writeheader()
        writer.writerows(asdict(estimate) for estimate in estimates)


def main() -> int:
    parser = argparse.ArgumentParser(description="预测全体原价、库存不限时的大促需求")
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", default=ROOT / "configs" / "demand.json", type=Path)
    parser.add_argument("--variant", choices=DEMAND_VARIANTS, help="覆盖配置中的模型版本，用于对照实验")
    parser.add_argument("--deep-discount-scale", type=float, help="覆盖深折扣斜率，设为 1 使用线性校正")
    parser.add_argument("--report", type=Path, help="输出汇总和历史回测 JSON")
    parser.add_argument("--late-scenario-out", type=Path, help="另存总量相同、最后两天更集中的需求 CSV")
    parser.add_argument("--compare-development", action="store_true", help="仅在开发批对照公开原价需求真值")
    args = parser.parse_args()
    data_dir, output = args.data_dir.resolve(), args.out.resolve()
    report = args.report.resolve() if args.report else None
    late_output = args.late_scenario_out.resolve() if args.late_scenario_out else None
    paths_and_extensions = [(output, ".csv"), (late_output, ".csv"), (report, ".json")]
    paths = [path for path, _ in paths_and_extensions if path is not None]
    if len(set(paths)) != len(paths):
        parser.error("各输出需要使用不同路径")
    for path, extension in paths_and_extensions:
        if path is None:
            continue
        if path.suffix.lower() != extension:
            parser.error(f"输出 {path.name} 需要 {extension} 扩展名")
        if path.is_relative_to(data_dir) or path == args.config.resolve():
            parser.error("输出路径不能覆盖配置或写入官方数据包")
    if args.compare_development and (not report or not (data_dir / "development_scenario.json").is_file()):
        parser.error("--compare-development 需要开发包和 --report")

    config = DemandConfig.load(args.config)
    if args.variant:
        config = replace(config, variant=args.variant)
    if args.deep_discount_scale is not None:
        if not 0 <= args.deep_discount_scale <= 1:
            parser.error("--deep-discount-scale 必须在 0 和 1 之间")
        config = replace(config, deep_discount_scale=args.deep_discount_scale)
    model, dates, estimates = forecast_batch(data_dir, config)
    mean, lower, upper = model.forecast(dates, "promo")
    summary = {
        "rows": len(estimates),
        "variant": config.variant,
        "configuration": asdict(config),
        "own_relative_price_coefficient": float(model.price_coefficients[0]),
        "category_price_coefficient": float(model.price_coefficients[1]),
        "scenario_band_ratio": model.band,
        "event_ramp_power": model.ramp_power,
        "estimated_total_by_day": {day.isoformat(): float(mean[:, t].sum()) for t, day in enumerate(dates)},
        "estimated_total": float(mean.sum()),
        "sku_count_above_promo_stock": int(sum(
            total > sku.promo_stock for total, sku in zip(mean.sum(axis=1), model.history.skus)
        )),
    }
    if report:
        summary["historical_holdout"] = historical_holdout(model)
        if args.compare_development:
            summary["development_reference"] = compare_development(data_dir, model, dates, mean)

    if late_output:
        weights = late_demand_weights(mean)
        late_estimates = [
            replace(estimate, mean=estimate.mean * weight,
                    lower=estimate.lower * weight, upper=estimate.upper * weight)
            for estimate, weight in zip(estimates, weights.ravel(), strict=True)
        ]
        validate_estimates(late_estimates)
        late_mean = mean * weights
        summary["last_two_days"] = {
            "regular_forecast_units": float(mean[:, -2:].sum()),
            "late_scenario_units": float(late_mean[:, -2:].sum()),
            "late_scenario_total": float(late_mean.sum()),
        }
        write_forecast(late_output, late_estimates)
    write_forecast(output, estimates)
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(estimates)} rows | unconstrained units: {mean.sum():.1f} | "
          f"scenarios: {lower.sum():.1f}–{upper.sum():.1f} | {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
