"""Stable entry points that assemble models and write submissions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .baseline import write_uniform_submission
from .data import ensure_safe_output, read_constraints, read_skus
from .demand import DemandEstimate
from .elasticity import PriceResponse
from .optimize import build_problem, solve, write_submission


def baseline_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="生成可复现的合法固定档基线")
    parser.add_argument("--data-dir", required=True, type=Path, help="开发自测包或正式盲评包目录")
    parser.add_argument("--out", required=True, type=Path, help="输出 CSV")
    parser.add_argument("--discount", type=float, default=0.2, help="目标折扣：0/0.1/0.2/0.3/0.5")
    parser.add_argument("--safe", action="store_true", help="全部原价，等价于 --discount 0")
    return parser


def baseline_main(argv: list[str] | None = None) -> int:
    args = baseline_parser().parse_args(argv)
    discount = 0.0 if args.safe else args.discount
    rows = write_uniform_submission(args.data_dir, args.out, discount)
    print(f"已生成 {args.out}：{rows} 行，目标折扣={discount:g}")
    return 0


def optimize_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="在毛利、七天共享库存与补贴预算约束下生成折扣方案"
    )
    parser.add_argument("--data-dir", required=True, type=Path, help="开发自测包或正式盲评包目录")
    parser.add_argument("--out", required=True, type=Path, help="输出提交 CSV")
    parser.add_argument(
        "--demand",
        required=True,
        type=Path,
        help="需求预测 CSV：sku_id,date,mean[,lower,upper]",
    )
    parser.add_argument(
        "--responses",
        required=True,
        type=Path,
        help="价格响应 CSV：sku_id,date,discount,demand_multiplier",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=None,
        help="补贴硬上限；缺省时取 constraints.json 的 subsidy_budget 减安全余量",
    )
    parser.add_argument(
        "--budget-reserve",
        type=float,
        default=None,
        help="自动预算的安全余量；缺省时读取 configs/default.json 的 optimizer.subsidy_reserve",
    )
    parser.add_argument("--min-margin", type=float, default=0.05, help="最低毛利率，默认 0.05")
    return parser


def _default_config() -> dict:
    path = Path(__file__).resolve().parents[2] / "configs" / "default.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _optional_float(value: str | None, default: float) -> float:
    if value is None or not str(value).strip():
        return default
    return float(value)


def load_estimates(path: str | Path) -> list[DemandEstimate]:
    """Read the demand workstream's CSV artifact."""
    artifact = Path(path).expanduser()
    with artifact.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = {"sku_id", "date", "mean"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{artifact} 缺少列：{', '.join(sorted(missing))}")
        rows: list[DemandEstimate] = []
        for raw in reader:
            mean = float(raw["mean"])
            rows.append(
                DemandEstimate(
                    sku_id=raw["sku_id"],
                    date=raw["date"],
                    mean=mean,
                    lower=_optional_float(raw.get("lower"), mean),
                    upper=_optional_float(raw.get("upper"), mean),
                )
            )
    if not rows:
        raise ValueError(f"{artifact} 没有数据行")
    return rows


def load_responses(path: str | Path) -> list[PriceResponse]:
    """Read the elasticity workstream's CSV artifact."""
    artifact = Path(path).expanduser()
    required = {"sku_id", "date", "discount", "demand_multiplier"}
    with artifact.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{artifact} 缺少列：{', '.join(sorted(missing))}")
        rows: list[PriceResponse] = []
        for raw in reader:
            rows.append(
                PriceResponse(
                    sku_id=raw["sku_id"],
                    date=raw["date"],
                    discount=float(raw["discount"]),
                    demand_multiplier=float(raw["demand_multiplier"]),
                )
            )
    if not rows:
        raise ValueError(f"{artifact} 没有数据行")
    return rows


def optimize_main(argv: list[str] | None = None) -> int:
    args = optimize_parser().parse_args(argv)
    constraints = read_constraints(args.data_dir)
    skus = read_skus(args.data_dir)
    dates = tuple(sorted(constraints["promo_dates"]))

    config = _default_config()
    reserve_default = float(config.get("optimizer", {}).get("subsidy_reserve", 0.0))
    reserve = args.budget_reserve if args.budget_reserve is not None else reserve_default

    if args.budget is None:
        nominal = float(constraints.get("subsidy_budget", 0.0))
        if nominal <= 0:
            raise ValueError("constraints.json 未提供 subsidy_budget，请用 --budget 显式指定")
        budget = nominal - reserve
        source = f"{nominal:,.2f} 减安全余量 {reserve:,.2f}"
    else:
        budget = args.budget
        source = "命令行 --budget"
    if budget <= 0:
        raise ValueError(f"补贴预算必须为正数，当前为 {budget:.2f}")

    problem = build_problem(
        skus=skus,
        dates=dates,
        estimates=load_estimates(args.demand),
        responses=load_responses(args.responses),
        subsidy_budget=budget,
        min_margin=args.min_margin,
    )
    result = solve(problem)

    output = ensure_safe_output(args.out, args.data_dir)
    write_submission(result, output)
    print(
        f"已生成 {output}：{result.row_count} 行；GMV={result.gmv:,.2f}；"
        f"补贴={result.subsidy:,.2f}/{budget:,.2f}（{source}）；"
        f"售罄 SKU={result.stockout_count}；毛利违规={len(result.violations)}"
    )
    return 0
