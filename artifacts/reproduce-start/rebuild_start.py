"""Rebuild the historical elastic20 warm start from fitted demand and response."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FOLDERS = {"development": "开发自测包", "official": "正式盲评包"}
EXPECTED = {
    "development": "ac32b1cf9ce7804ecf9a55f82171d344b3f90b474d24c573074e2263a65206b3",
    "official": "9acc719a410407429a2d4ddf4e02af85f82381ff17d7c514d42223bc1c4d83da",
}
STAGES = ("research_robust_combined.py", "verification_balanced_pair.py", "verification_elastic.py")


def run_python(workdir, *arguments):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    subprocess.run([sys.executable, "-X", "utf8", *map(str, arguments)], cwd=workdir, env=env, check=True)


def adapt_responses(roles, destination):
    with roles.open(encoding="utf-8-sig", newline="") as source:
        with destination.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("sku_id", "date", "discount", "demand_multiplier"))
            writer.writerows((row["sku_id"], row["date"], row["discount"], row["multiplier"])
                             for row in csv.DictReader(source))


def normalize_submission(path, expected):
    raw = path.read_bytes()
    win = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if hashlib.sha256(win).hexdigest() != expected:
        raise RuntimeError(f"折扣方案与基准指纹不符 {path} {hashlib.sha256(win).hexdigest()}")
    if win != raw:
        path.write_bytes(win)
    print(f"SHA-256 verified {path} {expected}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, choices=FOLDERS)
    parser.add_argument("--root", type=Path, default=ROOT, help="比赛目录，内含 artifacts 文件夹。")
    args = parser.parse_args()
    batch = args.batch
    artifacts = args.root.resolve() / "artifacts"
    workdir = artifacts / "progress-0425c64"
    output = workdir / "artifacts"
    output.mkdir(parents=True, exist_ok=True)
    data = workdir / "data" / "raw" / "O3_赢在黑五_资料包" / FOLDERS[batch]
    demand = artifacts / "demand" / f"{batch}.csv"
    review = artifacts / "review-pr1"
    fitted = review / "artifacts" / "elasticity"
    response = fitted / f"{batch}-tiers.csv"
    if not response.is_file():
        run_python(review, review / "scripts" / "run_elasticity.py", "--data-dir", data,
                   "--out", fitted / f"{batch}.json", "--tiers-out", response, "--base-demand", demand)
    adapted = output / f"{batch}-responses-diagnostic.csv"
    adapt_responses(response, adapted)
    run_python(workdir, workdir / "scripts" / "run_all.py", "--data-dir", data, "--demand", demand,
               "--responses", adapted, "--out", output / f"{batch}-progress-candidate.csv",
               "--artifacts-dir", output / f"{batch}-progress", "--official-check", "--no-record")
    for stage in STAGES:
        run_python(workdir, HERE / stage, batch, FOLDERS[batch])
    normalize_submission(output / f"{batch}-verification-elastic20.csv", EXPECTED[batch])


if __name__ == "__main__":
    main()
