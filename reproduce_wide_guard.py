"""Train both models and regenerate the wide-guard price plan from official data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import time
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
ART = Path("artifacts")
DATA_NAME = "O3_赢在黑五_资料包"
BATCH_NAMES = {"development": "开发自测包", "official": "正式盲评包"}
RAW = ART / "progress-0425c64" / "data" / "raw" / DATA_NAME
MAIN = ART / "perf-main"
ALT = ART / "perf-alt"
GUARD = ART / "perf-guard"
ELASTICITY = ART / "review-pr1" / "artifacts" / "elasticity"
EXPECTED = {"development": "6028550a3211b3c03f63e6f0159cb9aede5cf2efae0ad098de6b4fa0d38b7452",
            "official": "0c673943c30e6ce1dfef3136d0fb8c824b4f1bc4359a1525dd004b15dff1a98e"}
FILES = ("history.csv", "promo_skus.csv", "constraints.json", "check_submission.py", "rules.py")


def run(script, *args):
    print(f"➜ {script} {' '.join(map(str, args))}", flush=True)
    child_env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-X", "utf8", str(script), *map(str, args)], cwd=ROOT, env=child_env, check=True)


def prepare_data(args, batches):
    data_root = args.data_root
    if data_root is not None and (data_root / DATA_NAME).is_dir():
        data_root = data_root / DATA_NAME
    if data_root is not None and (data_root / "history.csv").is_file() and len(batches) != 1:
        raise ValueError("Path points to one batch; set --batch official or --batch development.")
    archive = ZipFile(args.data_zip, metadata_encoding="gbk") if args.data_zip else None
    try:
        for batch in batches:
            split = BATCH_NAMES[batch]
            destination = ROOT / RAW / split
            destination.mkdir(parents=True, exist_ok=True)
            extra = ("development_scenario.json",) if batch == "development" else ()
            for name in (*FILES, *extra):
                path = destination / name
                if archive is not None:
                    matching = [member for member in archive.namelist()
                                if PurePosixPath(member).parts[-2:] == (split, name)]
                    if len(matching) != 1:
                        raise ValueError(f"Expected one archive member for {split}/{name}: {matching}")
                    path.write_bytes(archive.read(matching[0]))
                else:
                    batch_root = data_root if (data_root / "history.csv").is_file() else data_root / split
                    source = batch_root / name
                    if source.resolve() != path.resolve():
                        shutil.copyfile(source, path)
    finally:
        if archive is not None:
            archive.close()


def generate(batch):
    dataset = RAW / BATCH_NAMES[batch]
    demand = ART / "demand" / f"{batch}.csv"
    run("scripts/run_demand.py", "--data-dir", dataset, "--out", demand, "--report", demand.with_suffix(".json"),
        "--config", "configs/demand.json")
    run(ART / "review-pr1" / "scripts" / "run_elasticity.py", "--data-dir", dataset,
        "--out", ELASTICITY / f"{batch}.json", "--tiers-out", ELASTICITY / f"{batch}-tiers.csv",
        "--report", ELASTICITY / f"{batch}-report.json", "--base-demand", demand)
    run(ART / "reproduce-start" / "rebuild_start.py", "--batch", batch)

    for label, penalty, objective, reserve in (("balanced035", .35, "balanced", 4000),
                                               ("balanced015", .15, "balanced", 4000),
                                               ("normal065", .65, "normal-tilt", 4000),
                                               ("stress025", .25, "stress-tilt", 9000)):
        run(MAIN / "search.py", batch, label, "--penalty", penalty, "--objective", objective, "--reserve", reserve)

    def plan(stage, label):
        return stage / f"{batch}-{label}.csv"

    portfolio = plan(ALT, "portfolio")
    shrink = plan(ALT, "portfolio-shrink")
    guard = "severe" if batch == "official" else "late"
    run(ALT / "category_portfolios.py", batch, "--guard", guard)
    run(ALT / "category_portfolios.py", batch, "--guard", guard, "--passes", 5,
        "--model-e-scale", .90, "--label", "portfolio-shrink")
    frontier_shrink = shrink
    if batch == "development":
        run(ALT / "category_portfolios.py", batch, "--guard", "severe", "--passes", 5,
            "--model-e-scale", .90, "--label", "portfolio-shrink-severe")
        frontier_shrink = plan(ALT, "portfolio-shrink-severe")
    run(GUARD / "probe.py", batch, "--steps", 48)
    run(GUARD / "probe.py", batch, "--warm", "--steps", 240)
    run(GUARD / "probe.py", batch, "--resume-deep", "--outer-guard", "--steps", 64)

    weekly35 = plan(MAIN, "balanced035")
    run(MAIN / "assemble.py", batch, "mix-hardest", f"weekly035={weekly35}",
        f"weekly015={plan(MAIN, 'balanced015')}", f"weekly065={plan(MAIN, 'normal065')}",
        f"stress025={plan(MAIN, 'stress025')}", f"portfolio={portfolio}", f"repair={plan(GUARD, 'candidate')}",
        f"deep={plan(GUARD, 'deep-candidate')}", f"shrink={shrink}",
        "--reserve", 4000, "--hardest", "--sigma", .20, "--shrink", .90)

    mix = plan(MAIN, "mix-hardest")
    outer = plan(GUARD, "outer-candidate")
    frontier = plan(MAIN, "frontier")
    grid = plan(MAIN, "grid-guard")
    run(MAIN / "frontier.py", batch, "frontier", frontier_shrink, mix, outer, weekly35,
        "--shrink", .85, "--sigma", .25, "--outer-reserve", 3000)
    run(MAIN / "frontier.py", batch, "grid-guard", frontier_shrink, mix, outer, frontier,
        "--grid", "--shrink", .90, "--sigma", .20, "--outer-reserve", 2500)
    run(MAIN / "frontier.py", batch, "wide-guard", grid, frontier_shrink, outer, frontier,
        "--wide-grid", "--shrink", .90, "--sigma", .20, "--outer-reserve", 2500)

    final = plan(MAIN, "wide-guard")
    run(dataset / "check_submission.py", final, "--dir", dataset)
    return final


def assignments(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    result = {(row["sku_id"], row["date"]): float(row["discount"]) for row in rows}
    if len(rows) != 7000 or len(result) != 7000:
        raise ValueError(f"Expected 7000 unique sku_id/date keys in {path}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--data-zip", type=Path, help="Official O3.zip")
    inputs.add_argument("--data-root", type=Path, help="Extracted official data root or single batch directory")
    parser.add_argument("--batch", choices=("both", *BATCH_NAMES), default="official")
    parser.add_argument("--compare-official", type=Path, help="Compare every keyed discount to an independent reference CSV")
    args = parser.parse_args()
    if args.batch == "development" and args.compare_official:
        parser.error("--compare-official requires the official batch")
    batches = tuple(BATCH_NAMES) if args.batch == "both" else (args.batch,)
    started = time.perf_counter()
    print(sys.version, {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "numba", "llvmlite")}, flush=True)
    prepare_data(args, batches)
    manifest = {}
    for batch in batches:
        final = generate(batch)
        digest = hashlib.sha256((ROOT / final).read_bytes()).hexdigest()
        row = {"path": final.as_posix(), "rows": len(assignments(ROOT / final)), "sha256": digest,
               "expected_sha256": EXPECTED[batch], "byte_match": digest == EXPECTED[batch]}
        if batch == "official" and args.compare_official:
            actual, expected = assignments(ROOT / final), assignments(args.compare_official)
            row["tier_mismatches"] = sum(actual.get(key) != expected.get(key) for key in actual.keys() | expected.keys())
            if row["tier_mismatches"]:
                print(json.dumps(row, indent=2), flush=True)
                raise SystemExit("Official SKU-date discount comparison failed.")
        manifest[batch] = row
        print(json.dumps(row, indent=2), flush=True)
    manifest["seconds"] = round(time.perf_counter() - started, 2)
    (ROOT / ART / "reproduction-result.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if any(not manifest[batch]["byte_match"] for batch in batches):
        raise SystemExit("Generated CSV SHA-256 differs from the reference.")


if __name__ == "__main__":
    main()
