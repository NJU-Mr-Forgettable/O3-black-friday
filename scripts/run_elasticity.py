#!/usr/bin/env python3
"""Fit and validate the task-2 price-response model.

Examples
--------
Fit the development batch and compare with the public truth:

    python scripts/run_elasticity.py `
      --data-dir "O3_inspect/O3_赢在黑五_资料包/开发自测包" `
      --out artifacts/elasticity/development.json `
      --tiers-out artifacts/elasticity/development-tiers.csv `
      --report artifacts/elasticity/development-report.json `
      --validate-dev

Fit the official batch (no truth available):

    python scripts/run_elasticity.py `
      --data-dir "O3_inspect/O3_赢在黑五_资料包/正式盲评包" `
      --out artifacts/elasticity/official.json `
      --tiers-out artifacts/elasticity/official-tiers.csv `
      --report artifacts/elasticity/official-report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from o3.baseline import margin_ok, price_of  # noqa: E402
from o3.data import read_constraints, read_skus  # noqa: E402
from o3.elasticity import (  # noqa: E402
    KNOT,
    TIERS,
    ElasticityConfig,
    PriceResponseModel,
    fit_elasticity,
    sat_transform,
)


def _true_multiplier(
    scenario: dict, q: np.ndarray, sku_order: list[str]
) -> np.ndarray:
    """Exact multiplier implied by the public development parameters."""
    index = {sku_id: i for i, sku_id in enumerate(scenario["sku_id"])}
    order = np.array([index[sku_id] for sku_id in sku_order])
    sub = np.asarray(scenario["sub"], int)[order]
    cat = np.asarray(scenario["cat"], int)[order]
    P0 = np.asarray(scenario["P0"], float)[order]
    e = np.asarray(scenario["e"], float)[order]
    beta_sub = np.asarray(scenario["beta"], float)
    eta_sub = np.asarray(scenario["eta"], float)
    sat_pool = np.asarray(scenario["sat"], float)
    weights = np.asarray(scenario["w"], float)[order]
    wn = weights / np.bincount(sub, weights)[sub]
    m = np.asarray(scenario["m"], float)
    beta = beta_sub[sub]
    eta = eta_sub[sub]
    sat = sat_pool[cat]

    out = np.empty((len(sku_order), 7))
    for t in range(7):
        q_t = np.clip(q[:, t], 0, 0.5)
        price = np.round(P0 * (1.0 - q_t) + 1e-9, 2)
        ell = np.log(np.maximum(price, 0.01) / P0)
        x = -np.where(ell >= KNOT, ell, KNOT + sat * (ell - KNOT))
        denominator = np.bincount(sub, wn * np.exp(beta * x), minlength=beta_sub.size)
        group_x = np.bincount(sub, wn * x, minlength=beta_sub.size)
        out[:, t] = np.exp(
            (beta + e * m[t]) * x - np.log(denominator[sub]) + eta * group_x[sub]
        )
    return out


def _error(pred: np.ndarray, true: np.ndarray) -> dict:
    diff = pred - true
    log_diff = np.log(np.maximum(pred, 1e-9)) - np.log(np.maximum(true, 1e-9))
    corr = (
        float(np.corrcoef(pred.ravel(), true.ravel())[0, 1])
        if pred.std() > 0 and true.std() > 0
        else float("nan")
    )
    return {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "bias": float(np.mean(diff)),
        "mape": float(np.mean(np.abs(diff) / np.maximum(np.abs(true), 1e-9))),
        "log_rmse": float(np.sqrt(np.mean(log_diff**2))),
        "corr": corr,
    }


def validate_development(model: PriceResponseModel, data_dir: Path, draws: int = 20) -> dict:
    path = data_dir / "development_scenario.json"
    with path.open(encoding="utf-8") as handle:
        scenario = json.load(handle)
    if scenario.get("batch") != "development":
        raise ValueError("--validate-dev 需要开发批的 development_scenario.json")
    index = {sku_id: i for i, sku_id in enumerate(scenario["sku_id"])}
    if set(index) != set(model.sku_id):
        raise ValueError("开发场景 SKU 与模型 SKU 不一致")
    order = [sku_id for sku_id in model.sku_id]
    truth_e = np.asarray(scenario["e"], float)[[index[s] for s in order]]
    pred_e = model.e

    report: dict = {
        "parameters": {
            "e_corr": float(np.corrcoef(pred_e, truth_e)[0, 1]),
            "e_rmse": float(np.sqrt(np.mean((pred_e - truth_e) ** 2))),
            "e_bias": float(np.mean(pred_e - truth_e)),
            "e_true_mean": float(truth_e.mean()),
            "e_pred_mean": float(pred_e.mean()),
        },
        "surfaces": {},
    }

    names = [f"uniform_{int(d * 100)}" for d in TIERS] + ["random_sku_day", "random_sub_uniform"]
    rng = np.random.default_rng(20261124)
    n = model.n
    strategies = {}
    for k, discount in enumerate(TIERS):
        strategies[names[k]] = np.full((n, 7), discount)
    strategies["random_sku_day"] = rng.choice(np.asarray(TIERS), size=(n, 7))
    random_sub = np.empty((n, 7))
    for t in range(7):
        for sub in range(int(model.sub.max()) + 1):
            random_sub[model.sub == sub, t] = rng.choice(np.asarray(TIERS))
    strategies["random_sub_uniform"] = random_sub

    base = np.asarray(scenario["base"], float)[[index[s] for s in order]]
    P0 = model.P0
    for name, q in strategies.items():
        true_m = _true_multiplier(scenario, q, order)
        pred_m = model.multiplier_matrix(q)
        stats = _error(pred_m, true_m)
        prices = np.array([[price_of(float(p), float(d)) for d in TIERS] for p in P0])
        tier_index = np.argmin(np.abs(q[..., None] - np.asarray(TIERS)), axis=2)
        price = np.take_along_axis(prices, tier_index, axis=1)
        gmv_true = float(np.sum(price * base * true_m))
        gmv_pred = float(np.sum(price * base * pred_m))
        stats["gmv_true"] = gmv_true
        stats["gmv_pred"] = gmv_pred
        stats["gmv_rel"] = (gmv_pred - gmv_true) / gmv_true
        stats["aggregate_ratio_by_day"] = [
            float(np.exp(np.mean(np.log(pred_m[:, t]) - np.log(true_m[:, t])))) for t in range(7)
        ]
        report["surfaces"][name] = stats
    report["parameters"]["beta_pred"] = float(model.beta_sub[0])
    report["parameters"]["beta_true_mean"] = float(np.mean(scenario["beta"]))
    report["parameters"]["eta_pred"] = float(model.eta_sub[0])
    report["parameters"]["eta_true_mean"] = float(np.mean(scenario["eta"]))
    report["parameters"]["sat_pred_mean"] = float(model.sat_cat.mean())
    report["parameters"]["sat_true_mean"] = float(np.mean(scenario["sat"]))
    return report


def write_tiers(output: Path, model: PriceResponseModel, dates: list[str]) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    table = model.tier_table()
    count = 0
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["sku_id", "date", "discount", "multiplier"])
        for i, sku_id in enumerate(model.sku_id):
            for t, day in enumerate(dates):
                for k, discount in enumerate(TIERS):
                    writer.writerow([sku_id, day, f"{discount:.1f}", f"{table[i, t, k]:.6f}"])
                    count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description="拟合二号价格响应模型")
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="参数 JSON")
    parser.add_argument("--config", default=ROOT / "configs" / "elasticity.json", type=Path)
    parser.add_argument("--tiers-out", type=Path, help="SKU x 日期 x 档位倍率 CSV")
    parser.add_argument("--report", type=Path, help="诊断/验证 JSON")
    parser.add_argument("--validate-dev", action="store_true", help="仅开发批：对照公开真值")
    parser.add_argument("--base-demand", type=Path, help="一号 CSV；仅用于检查对齐")
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    constraints = read_constraints(data_dir)
    config = ElasticityConfig.load(args.config)
    model = fit_elasticity(data_dir, config, verbose=True)

    model.save(args.out)
    summary: dict = {"rows": model.n * 7, "diagnostics": model.diagnostics}
    if args.tiers_out:
        summary["tiers_rows"] = write_tiers(args.tiers_out, model, constraints["promo_dates"])
    if args.base_demand:
        with args.base_demand.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        index = {sku_id: i for i, sku_id in enumerate(model.sku_id)}
        day_index = {day: t for t, day in enumerate(constraints["promo_dates"])}
        covered = sum(
            1 for row in rows
            if row["sku_id"] in index and row["date"] in day_index
        )
        summary["base_demand_rows"] = len(rows)
        summary["base_demand_aligned_rows"] = covered
        summary["base_demand_total"] = float(
            sum(
                float(row["mean"]) for row in rows
                if row["sku_id"] in index and row["date"] in day_index
            )
        )
    if args.validate_dev:
        summary["development"] = validate_development(model, data_dir)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print(
        f"{model.n} SKU | e mean={model.e.mean():.3f} | "
        f"a_reg={model.diagnostics['a_reg']:.3f} | saved {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
