"""Stable entry points that assemble models and write submissions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from getpass import getuser
from pathlib import Path
from typing import Any, Sequence
from uuid import uuid4

from .baseline import write_uniform_submission
from .data import Sku, ensure_safe_output, read_constraints, read_skus, validate_batch_dir
from .demand import DemandEstimate
from .elasticity import PriceResponse
from .optimize import build_problem, solve, write_submission
from .pricing import MIN_MARGIN, TIERS
from .validate import ValidationReport, validate_submission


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


# ---------------------------------------------------------------------------
# Evaluation & integration workstream: one-click reproducible runs,
# submission validation and experiment bookkeeping.
# ---------------------------------------------------------------------------

EXPERIMENT_COLUMNS = (
    "experiment_id",
    "run_at",
    "owner",
    "git_commit",
    "strategy",
    "seed",
    "traffic",
    "gmv",
    "subsidy",
    "score",
    "submission",
    "notes",
)


@dataclass(frozen=True)
class RunReport:
    """Everything one reproducible run produced, ready for recording."""

    submission: Path
    strategy: str
    seed: int
    gmv: float
    subsidy: float
    budget: float
    budget_note: str
    stockout_count: int
    violations: tuple[str, ...]
    validation: ValidationReport
    official_ok: bool | None
    official_score: str
    official_summary: str
    elapsed_seconds: float
    sha256: str
    git_commit: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "submission": str(self.submission),
            "strategy": self.strategy,
            "seed": self.seed,
            "gmv": self.gmv,
            "subsidy": self.subsidy,
            "budget": self.budget,
            "budget_note": self.budget_note,
            "stockout_count": self.stockout_count,
            "margin_violations": list(self.violations),
            "validation_ok": self.validation.ok,
            "validation_errors": list(self.validation.errors),
            "validation_warnings": list(self.validation.warnings),
            "official_ok": self.official_ok,
            "official_score": self.official_score,
            "official_summary": self.official_summary,
            "elapsed_seconds": self.elapsed_seconds,
            "sha256": self.sha256,
            "git_commit": self.git_commit,
            "notes": self.notes,
        }


def _neutral_artifacts(
    skus: Sequence[Sku], dates: Sequence[str]
) -> tuple[list[DemandEstimate], list[PriceResponse]]:
    """Placeholder artifacts: zero base demand and unit multipliers.

    Keeps the chain runnable before the modeling workstreams deliver: the
    solver then stays at full price and the submission is always legal.
    """
    estimates = [
        DemandEstimate(sku.sku_id, day, 0.0, 0.0, 0.0) for sku in skus for day in dates
    ]
    responses = [
        PriceResponse(sku.sku_id, day, tier, 1.0)
        for sku in skus
        for day in dates
        for tier in TIERS
    ]
    return estimates, responses


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    """Short commit of the repository root, or ``""`` when unavailable."""
    repo_root = Path(__file__).resolve().parents[2]
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return ""
    return completed.stdout.strip() if completed.returncode == 0 else ""


def _owner() -> str:
    try:
        return getuser()
    except Exception:  # noqa: BLE001 - container/userless environments
        return "unknown"


def _safe_print(text: str) -> None:
    """Print console-safe text, replacing characters the console cannot encode."""
    encoding = sys.stdout.encoding or "utf-8"
    print(text.encode(encoding, "replace").decode(encoding))


def run_pipeline(
    data_dir: str | Path,
    output: str | Path,
    *,
    demand: str | Path | None = None,
    responses: str | Path | None = None,
    strategy: str = "optimizer",
    seed: int = 20261124,
    budget: float | None = None,
    budget_reserve: float | None = None,
    min_margin: float = MIN_MARGIN,
    official_check: bool = False,
    notes: str = "",
) -> RunReport:
    """Assemble, solve, write, validate and fingerprint one submission.

    Loads the demand/elasticity artifacts, solves under the margin,
    shared-stock and subsidy-budget constraints, writes the official CSV,
    validates it locally (optionally with the official checker) and returns
    a full report. Without artifacts a neutral placeholder yields the
    all-full-price legal submission. Deterministic: identical inputs
    produce an identical submission.
    """
    started = time.perf_counter()
    batch_dir = validate_batch_dir(data_dir)
    output_path = ensure_safe_output(output, batch_dir)
    constraints = read_constraints(batch_dir)
    skus = read_skus(batch_dir)
    dates = tuple(sorted(constraints["promo_dates"]))

    config = _default_config()
    reserve_default = float(config.get("optimizer", {}).get("subsidy_reserve", 0.0))
    reserve = budget_reserve if budget_reserve is not None else reserve_default
    if budget is None:
        nominal = float(constraints.get("subsidy_budget", 0.0))
        if nominal <= 0:
            raise ValueError("constraints.json 未提供 subsidy_budget，请用 --budget 显式指定")
        budget = nominal - reserve
        budget_note = f"预算 {nominal:,.2f} - 安全余量 {reserve:,.2f}"
    else:
        budget_note = f"显式预算 {budget:,.2f}"
    if budget <= 0:
        raise ValueError(f"补贴预算必须为正数，当前为 {budget:.2f}")

    if demand is None or responses is None:
        estimates, response_rows = _neutral_artifacts(skus, dates)
        notes = (notes + "；" if notes else "") + "未提供需求/响应工件，使用中性占位（全原价）"
    else:
        estimates = load_estimates(demand)
        response_rows = load_responses(responses)

    problem = build_problem(
        skus=skus,
        dates=dates,
        estimates=estimates,
        responses=response_rows,
        subsidy_budget=budget,
        min_margin=min_margin,
    )
    result = solve(problem)
    write_submission(result, output_path)

    validation = validate_submission(output_path, batch_dir, min_margin=min_margin)

    official_ok: bool | None = None
    official_score = ""
    official_summary = ""
    if official_check and validation.ok:
        checker = batch_dir / "check_submission.py"
        if not checker.is_file():
            raise FileNotFoundError(f"找不到官方检查器：{checker}")
        completed = subprocess.run(
            [sys.executable, str(checker), str(output_path), "--dir", str(batch_dir)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        official_ok = completed.returncode == 0
        stdout = (completed.stdout or "").strip()
        official_summary = stdout[-500:]
        match = re.search(
            r"(?:score|得分)[\s:=：]*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)",
            stdout,
            flags=re.IGNORECASE,
        )
        official_score = match.group(1) if match else ""
    elif official_check and not validation.ok:
        notes = (notes + "；" if notes else "") + "本地校验未通过，跳过官方检查"

    return RunReport(
        submission=output_path,
        strategy=strategy,
        seed=seed,
        gmv=result.gmv,
        subsidy=result.subsidy,
        budget=budget,
        budget_note=budget_note,
        stockout_count=result.stockout_count,
        violations=result.violations,
        validation=validation,
        official_ok=official_ok,
        official_score=official_score,
        official_summary=official_summary,
        elapsed_seconds=time.perf_counter() - started,
        sha256=_sha256_of(output_path),
        git_commit=_git_commit(),
        notes=notes,
    )


def record_experiment(
    results_csv: str | Path,
    report: RunReport,
    *,
    owner: str | None = None,
    traffic: float = 1.0,
    notes: str = "",
) -> Path:
    """Append one row to ``experiments/results.csv`` (creating it if needed)."""
    path = Path(results_csv).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.is_file()
    now = datetime.now()
    row = {
        "experiment_id": f"exp-{now:%Y%m%d-%H%M%S}-{uuid4().hex[:6]}",
        "run_at": now.astimezone().isoformat(timespec="seconds"),
        "owner": owner or _owner(),
        "git_commit": report.git_commit,
        "strategy": report.strategy,
        "seed": report.seed,
        "traffic": f"{traffic:g}",
        "gmv": f"{report.gmv:.6f}",
        "subsidy": f"{report.subsidy:.6f}",
        "score": report.official_score,
        "submission": str(report.submission),
        "notes": "；".join(part for part in (report.notes, notes) if part),
    }
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(EXPERIMENT_COLUMNS), lineterminator="\n")
        if not existed:
            writer.writeheader()
        writer.writerow(row)
    return path


def write_report_json(
    artifacts_dir: str | Path,
    report: RunReport,
    *,
    owner: str | None = None,
    traffic: float = 1.0,
) -> Path:
    """Dump the full run report as JSON under the (ignored) artifacts dir."""
    target = Path(artifacts_dir).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    path = target / f"{now:%Y%m%d-%H%M%S}_{report.strategy}_seed{report.seed}.json"
    payload: dict[str, Any] = {
        "run_at": now.astimezone().isoformat(timespec="seconds"),
        "owner": owner or _owner(),
        "traffic": f"{traffic:g}",
    }
    payload.update(report.to_dict())
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def run_all_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="一键生成、本地校验（可选官方检查）并记录可复现的提交"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--data-dir", type=Path, help="批次目录（含 history.csv 等三个文件）")
    group.add_argument(
        "--data-root", type=Path, help="资料包根目录（内含 开发自测包/正式盲评包）"
    )
    parser.add_argument(
        "--batch", default="开发自测包", help="--data-root 下要用的批次子目录，默认 开发自测包"
    )
    parser.add_argument("--demand", type=Path, help="需求预测 CSV；缺省用中性占位")
    parser.add_argument("--responses", type=Path, help="价格响应 CSV；缺省用中性占位")
    parser.add_argument("--out", type=Path, help="输出提交 CSV；缺省 submissions/<批次>_<策略>.csv")
    parser.add_argument("--strategy", default="optimizer", help="实验记录里的策略名")
    parser.add_argument("--seed", type=int, default=None, help="随机种子；缺省读 configs/default.json")
    parser.add_argument("--budget", type=float, help="补贴硬上限；缺省预算减安全余量")
    parser.add_argument("--budget-reserve", type=float, help="自动预算的安全余量")
    parser.add_argument("--min-margin", type=float, default=0.05, help="最低毛利率，默认 0.05")
    parser.add_argument("--official-check", action="store_true", help="追加运行官方检查器")
    parser.add_argument(
        "--results-csv", type=Path, help="实验记录 CSV；缺省 experiments/results.csv"
    )
    parser.add_argument("--artifacts-dir", type=Path, help="实验明细目录；缺省 artifacts/")
    parser.add_argument("--traffic", type=float, default=1.0, help="流量倍率，仅写入实验记录")
    parser.add_argument("--owner", help="实验记录里的负责人；缺省当前系统用户")
    parser.add_argument("--no-record", action="store_true", help="不写入实验记录")
    return parser


def run_all_main(argv: list[str] | None = None) -> int:
    args = run_all_parser().parse_args(argv)
    data_dir = args.data_dir if args.data_dir else args.data_root / args.batch
    config = _default_config()
    seed = args.seed if args.seed is not None else int(config.get("random_seed", 20261124))
    batch_name = Path(data_dir).name
    output = args.out if args.out else Path("submissions") / f"{batch_name}_{args.strategy}.csv"

    report = run_pipeline(
        data_dir,
        output,
        demand=args.demand,
        responses=args.responses,
        strategy=args.strategy,
        seed=seed,
        budget=args.budget,
        budget_reserve=args.budget_reserve,
        min_margin=args.min_margin,
        official_check=args.official_check,
    )

    print(
        f"提交：{report.submission}\n"
        f"GMV={report.gmv:,.2f}；补贴={report.subsidy:,.2f}/{report.budget:,.2f}"
        f"（{report.budget_note}）\n"
        f"售罄 SKU={report.stockout_count}；毛利违规={len(report.violations)}；"
        f"耗时={report.elapsed_seconds:.2f}s\n"
        f"本地校验：{'通过' if report.validation.ok else '未通过'}；"
        f"SHA-256={report.sha256}"
    )
    if report.validation.warnings:
        for warning in report.validation.warnings:
            print(f"警告：{warning}")
    if report.official_ok is not None:
        status = "通过" if report.official_ok else "未通过"
        print(f"官方检查器：{status}" + (f"；得分={report.official_score}" if report.official_score else ""))
        if report.official_summary:
            print("官方检查器输出（尾部）：")
            _safe_print(report.official_summary)
    if not report.validation.ok:
        print(report.validation.format_text())
        return 1
    if report.official_ok is False:
        return 1

    if not args.no_record:
        results_csv = args.results_csv if args.results_csv else Path("experiments") / "results.csv"
        record_experiment(results_csv, report, owner=args.owner, traffic=args.traffic)
        detail = write_report_json(
            args.artifacts_dir if args.artifacts_dir else Path("artifacts"),
            report,
            owner=args.owner,
            traffic=args.traffic,
        )
        print(f"实验记录：{results_csv}")
        print(f"实验明细：{detail}")
    return 0
