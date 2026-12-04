#!/usr/bin/env python3
"""Estimate the 1000 x 7 base-demand artifact from official history."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from o3.estimate import fit_demand, load_history  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path, help="开发自测包或正式盲评包目录")
    parser.add_argument("--out", type=Path, default=Path("artifacts") / "demand.csv")
    parser.add_argument("--params", type=Path, default=Path("artifacts") / "elasticity_params.json")
    args = parser.parse_args()

    with (args.data_dir / "constraints.json").open(encoding="utf-8") as handle:
        dates = list(json.load(handle)["promo_dates"])
    with args.params.open(encoding="utf-8") as handle:
        params = json.load(handle)
    import numpy as np

    data = load_history(args.data_dir)
    for key in ("e", "beta", "eta", "wn", "own", "sub"):
        params[key] = np.asarray(params[key], float if key != "sub" else int)
    output = fit_demand(params, data, dates, args.out)
    print(f"已生成 {output}：7000 行（1000 SKU × 7 天）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
