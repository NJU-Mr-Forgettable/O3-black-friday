#!/usr/bin/env python3
"""Generate a seeded synthetic data package for offline integration runs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from o3.fixtures import (  # noqa: E402
    DEFAULT_DEV_BUDGET,
    DEFAULT_OFFICIAL_BUDGET,
    write_demand_artifact,
    write_response_artifact,
    write_synthetic_batch,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="生成的数据包根目录，如 data/synthetic")
    parser.add_argument("--seed", type=int, default=20261124, help="随机种子，默认 20261124")
    parser.add_argument("--skus", type=int, default=1000, help="SKU 数量，默认 1000")
    parser.add_argument("--history-days", type=int, default=90, help="历史天数，默认 90")
    parser.add_argument(
        "--violation-ratio",
        type=float,
        default=0.0,
        help="成本高于原价（毛利违规）的 SKU 占比，默认 0；仅用于压力测试",
    )
    parser.add_argument(
        "--with-artifacts",
        action="store_true",
        help="同时生成需求与价格响应样例 CSV（供一键运行演练）",
    )
    args = parser.parse_args()

    batches = (
        ("开发自测包", DEFAULT_DEV_BUDGET),
        ("正式盲评包", DEFAULT_OFFICIAL_BUDGET),
    )
    for name, budget in batches:
        summary = write_synthetic_batch(
            args.out / name,
            seed=args.seed,
            n_skus=args.skus,
            subsidy_budget=budget,
            history_days=args.history_days,
            violation_ratio=args.violation_ratio,
        )
        print(
            f"已生成 {name}：{summary['skus']} SKU；"
            f"历史 {summary['history_rows']} 行；"
            f"预算 {summary['subsidy_budget']:,.0f}；"
            f"促销日期 {summary['promo_dates'][0]} ~ {summary['promo_dates'][-1]}"
        )
        if args.with_artifacts:
            artifact_dir = args.out / name / "artifacts"
            write_demand_artifact(
                artifact_dir / "demand.csv",
                summary["sku_ids"],
                summary["promo_dates"],
                seed=args.seed,
            )
            write_response_artifact(
                artifact_dir / "responses.csv",
                summary["sku_ids"],
                summary["promo_dates"],
                seed=args.seed,
            )
            print(f"  → {artifact_dir / 'demand.csv'}、{artifact_dir / 'responses.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
