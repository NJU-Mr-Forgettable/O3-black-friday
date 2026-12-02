#!/usr/bin/env python3
"""Stress-test the full pricing chain on seeded synthetic packages.

Runs the assembled pipeline at full scale (1,000 SKUs x 7 days x 5 tiers)
under random demand curves, tight and loose subsidy budgets, stockouts and
margin-violating SKUs, and verifies for every scenario:

- the plan covers exactly 1,000 x 7 rows with legal tiers only;
- the subsidy never exceeds the budget;
- GMV is never worse than the all-full-price plan;
- identical inputs reproduce the identical plan (determinism);
- the written CSV passes the local submission validator.
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from o3.data import read_constraints, read_skus  # noqa: E402
from o3.fixtures import (  # noqa: E402
    write_demand_artifact,
    write_response_artifact,
    write_synthetic_batch,
)
from o3.optimize import (  # noqa: E402
    PricingDecision,
    build_problem,
    evaluate,
    solve,
    write_submission,
)
from o3.pipeline import load_estimates, load_responses  # noqa: E402
from o3.pricing import TIERS  # noqa: E402
from o3.validate import validate_submission  # noqa: E402

OFFICIAL_BUDGET = 661600.0
BUDGET_FRACTIONS = (0.02, 0.20, 1.00)  # tight, medium, loose by seed mod 3
CHECK_KEYS = (
    "row_count",
    "budget_ok",
    "tiers_legal",
    "not_worse_than_full_price",
    "deterministic",
    "validation_ok",
)


def run_scenario(seed: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="o3-stress-") as temporary:
        root = Path(temporary)
        write_synthetic_batch(
            root, seed=seed, n_skus=1000, subsidy_budget=OFFICIAL_BUDGET, violation_ratio=0.05
        )
        constraints = read_constraints(root)
        skus = read_skus(root)
        dates = constraints["promo_dates"]
        sku_ids = [sku.sku_id for sku in skus]

        demand_path = write_demand_artifact(root / "demand.csv", sku_ids, dates, seed=seed * 31 + 7)
        response_path = write_response_artifact(
            root / "responses.csv", sku_ids, dates, seed=seed * 131 + 17
        )
        estimates = load_estimates(demand_path)
        responses = load_responses(response_path)

        budget = OFFICIAL_BUDGET * BUDGET_FRACTIONS[seed % 3]
        started = time.perf_counter()
        problem = build_problem(skus, dates, estimates, responses, subsidy_budget=budget)
        result = solve(problem)
        elapsed = time.perf_counter() - started

        output = root / "submission.csv"
        write_submission(result, output)
        report = validate_submission(output, root)

        zero_plan = [
            PricingDecision(sku.sku_id, day, 0.0) for sku in skus for day in dates
        ]
        zero_result = evaluate(problem, zero_plan)

        problem_again = build_problem(skus, dates, estimates, responses, subsidy_budget=budget)
        result_again = solve(problem_again)

        return {
            "seed": seed,
            "budget": budget,
            "gmv": result.gmv,
            "subsidy": result.subsidy,
            "stockouts": result.stockout_count,
            "violations": len(result.violations),
            "elapsed": elapsed,
            "row_count": result.row_count == 1000 * 7,
            "budget_ok": result.subsidy <= budget + 1e-6,
            "tiers_legal": all(
                discount in TIERS for plan in result.plans for discount in plan.discounts
            ),
            "not_worse_than_full_price": result.gmv + 1e-6 >= zero_result.gmv,
            "deterministic": math.isclose(result.gmv, result_again.gmv, rel_tol=0.0, abs_tol=1e-9)
            and all(
                plan.discounts == again.discounts
                for plan, again in zip(result.plans, result_again.plans)
            ),
            "validation_ok": report.ok,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=int, default=3, help="场景数，默认 3")
    parser.add_argument("--quick", action="store_true", help="只跑 1 个场景")
    parser.add_argument("--seed", type=int, default=20261124, help="基础种子，默认 20261124")
    parser.add_argument("--time-limit", type=float, default=900.0, help="总时长上限（秒），默认 900")
    args = parser.parse_args()

    seeds = [args.seed + index for index in range(1 if args.quick else args.scenarios)]
    results: list[dict] = []
    total_started = time.perf_counter()
    for seed in seeds:
        outcome = run_scenario(seed)
        results.append(outcome)
        passed = all(outcome[key] for key in CHECK_KEYS)
        print(
            f"seed={outcome['seed']:>9} 预算={outcome['budget']:>9,.0f} "
            f"GMV={outcome['gmv']:>12,.2f} 补贴={outcome['subsidy']:>10,.2f} "
            f"售罄={outcome['stockouts']:>4} 违规={outcome['violations']:>4} "
            f"耗时={outcome['elapsed']:6.2f}s {'通过' if passed else '失败'}"
        )
    total = time.perf_counter() - total_started

    failed = [outcome for outcome in results if not all(outcome[key] for key in CHECK_KEYS)]
    print(
        f"\n场景 {len(results)}；通过 {len(results) - len(failed)}；失败 {len(failed)}；"
        f"总耗时 {total:.2f}s（限 {args.time_limit:.0f}s）"
    )
    if failed:
        for outcome in failed:
            details = "、".join(key for key in CHECK_KEYS if not outcome[key])
            print(f"  失败场景 seed={outcome['seed']}：{details}")
        return 1
    if total > args.time_limit:
        print(f"超出时间限制 {args.time_limit:.0f}s")
        return 1
    print("压力测试全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
