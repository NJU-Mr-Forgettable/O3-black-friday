#!/usr/bin/env python3
"""Estimate the per-SKU/date/tier price-response artifact from official history."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from o3.estimate import fit_elasticity, load_history, save_params, write_responses  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path, help="开发自测包或正式盲评包目录")
    parser.add_argument("--out", type=Path, default=Path("artifacts") / "responses.csv")
    parser.add_argument("--params-out", type=Path, default=Path("artifacts") / "elasticity_params.json")
    args = parser.parse_args()

    with (args.data_dir / "constraints.json").open(encoding="utf-8") as handle:
        dates = list(json.load(handle)["promo_dates"])
    data = load_history(args.data_dir)
    params = fit_elasticity(data)
    output = write_responses(params, dates, args.out)
    save_params(params, args.params_out)
    print(f"已生成 {output}：{1000 * 7 * 5} 行（1000 SKU × 7 天 × 5 档）")
    print(f"参数已保存：{args.params_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
