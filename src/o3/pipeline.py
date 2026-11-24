"""Stable entry points that assemble models and write submissions."""

from __future__ import annotations

import argparse
from pathlib import Path

from .baseline import write_uniform_submission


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

