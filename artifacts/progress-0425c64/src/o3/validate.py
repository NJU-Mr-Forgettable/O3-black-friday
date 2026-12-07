"""Local submission validation for the evaluation & integration workstream.

Checks the official ``sku_id,date,discount`` submission format against the
immutable data package without relying on the official checker:

- header, row/column layout, parseable discounts and date format;
- duplicate rows and exact SKU/date coverage (1,000 SKUs x 7 days);
- legal discount tiers only;
- gross-margin floor (warning by default, error with ``strict_margin``).

The official rule "any day's gross margin below 5% zeroes that SKU's
seven-day GMV" is reported as a warning so the checker never rejects a
structurally valid submission, matching ``optimize.solve`` behavior for
SKUs that violate the margin even at full price.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .data import read_constraints, read_skus
from .pricing import MIN_MARGIN, TIERS, margin_ok

_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIER_LABELS = tuple(f"{tier:.1f}" for tier in TIERS)

__all__ = [
    "ValidationReport",
    "is_legal_tier",
    "read_submission",
    "validate_main",
    "validate_submission",
]


def is_legal_tier(value: float) -> bool:
    """True when ``value`` is one of the five legal discount tiers."""
    return any(math.isclose(value, tier, rel_tol=0.0, abs_tol=1e-9) for tier in TIERS)


@dataclass(frozen=True)
class ValidationReport:
    submission: Path
    data_dir: Path | None
    row_count: int = 0
    sku_count: int = 0
    date_count: int = 0
    tier_counts: dict[str, int] = field(default_factory=dict)
    margin_violation_count: int = 0
    margin_violation_skus: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    min_margin: float = MIN_MARGIN
    strict_margin: bool = False

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "submission": str(self.submission),
            "data_dir": str(self.data_dir) if self.data_dir else None,
            "ok": self.ok,
            "row_count": self.row_count,
            "sku_count": self.sku_count,
            "date_count": self.date_count,
            "tier_counts": dict(self.tier_counts),
            "margin_violation_count": self.margin_violation_count,
            "margin_violation_skus": list(self.margin_violation_skus),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "min_margin": self.min_margin,
            "strict_margin": self.strict_margin,
        }

    def format_text(self) -> str:
        lines = [
            f"提交文件：{self.submission}",
            f"数据目录：{self.data_dir if self.data_dir else '（未指定，仅做结构检查）'}",
            f"数据行：{self.row_count}；唯一 SKU：{self.sku_count}；唯一日期：{self.date_count}",
            "折扣档分布："
            + "，".join(f"{tier}={self.tier_counts.get(tier, 0)}" for tier in _TIER_LABELS),
        ]
        if self.margin_violation_count:
            preview = "、".join(self.margin_violation_skus[:10])
            more = "…" if len(self.margin_violation_skus) > 10 else ""
            lines.append(
                f"毛利率低于 {self.min_margin:.0%} 的 SKU/日期组合：{self.margin_violation_count} 个"
                f"（{preview}{more}）"
            )
        for kind, items in (("警告", self.warnings), ("错误", self.errors)):
            for item in items:
                lines.append(f"{kind}：{item}")
        lines.append("结论：" + ("通过" if self.ok else "未通过"))
        return "\n".join(lines)


def read_submission(path: str | Path) -> list[tuple[str, str, float]]:
    """Parse a submission CSV into ``(sku_id, date, discount)`` rows.

    Raises ``ValueError`` with the file path and line number for layout,
    header or parse problems; blank lines are skipped.
    """
    artifact = Path(path).expanduser()
    rows: list[tuple[str, str, float]] = []
    with artifact.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        first = next(reader, None)
        if first is None:
            raise ValueError(f"{artifact} 是空文件")
        header = [cell.strip() for cell in first]
        if header != ["sku_id", "date", "discount"]:
            raise ValueError(f"{artifact} 表头应为 sku_id,date,discount，实际为 {header}")
        for line_number, row in enumerate(reader, start=2):
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) != 3:
                raise ValueError(
                    f"{artifact} 第 {line_number} 行应有 3 列，实际为 {len(row)} 列：{row}"
                )
            sku_id, date, raw = (cell.strip() for cell in row)
            try:
                discount = float(raw)
            except ValueError as exc:
                raise ValueError(
                    f"{artifact} 第 {line_number} 行折扣无法解析：{raw!r}"
                ) from exc
            rows.append((sku_id, date, discount))
    return rows


def validate_submission(
    submission: str | Path,
    data_dir: str | Path | None = None,
    *,
    min_margin: float = MIN_MARGIN,
    strict_margin: bool = False,
) -> ValidationReport:
    """Validate a submission CSV and return a detailed report.

    Without ``data_dir`` only structure is checked (header, layout, tiers,
    duplicates, date format). With ``data_dir`` the SKU/date sets are
    matched against the batch's ``promo_skus.csv`` and ``constraints.json``
    and each row's gross margin is evaluated; margin violations are
    warnings unless ``strict_margin`` is set.
    """
    path = Path(submission).expanduser().resolve()
    batch_dir = Path(data_dir).expanduser().resolve() if data_dir is not None else None

    try:
        rows = read_submission(path)
    except (OSError, ValueError) as exc:
        return ValidationReport(
            submission=path,
            data_dir=batch_dir,
            errors=(str(exc),),
            min_margin=min_margin,
            strict_margin=strict_margin,
        )

    errors: list[str] = []
    warnings: list[str] = []
    sku_set: set[str] = set()
    date_set: set[str] = set()
    seen: set[tuple[str, str]] = set()
    duplicate_count = 0
    tier_counts = {tier: 0 for tier in _TIER_LABELS}
    margin_rows: list[str] = []

    skus_by_id: dict[str, Any] = {}
    promo_dates: list[str] | None = None
    if batch_dir is not None:
        try:
            skus_by_id = {sku.sku_id: sku for sku in read_skus(batch_dir)}
            promo_dates = sorted(read_constraints(batch_dir)["promo_dates"])
        except (OSError, ValueError) as exc:
            errors.append(f"数据目录不可用：{exc}")

    if not rows:
        errors.append("提交没有数据行")

    for sku_id, date, discount in rows:
        if not sku_id or not date:
            errors.append(f"SKU 或日期为空：{(sku_id, date)}")
        sku_set.add(sku_id)
        date_set.add(date)
        if (sku_id, date) in seen:
            duplicate_count += 1
        seen.add((sku_id, date))
        legal = is_legal_tier(discount)
        if not legal:
            errors.append(f"{sku_id}/{date} 非法折扣档：{discount:g}（允许 {_TIER_LABELS}）")
        if not _DATE_PATTERN.match(date):
            errors.append(f"{sku_id}/{date} 日期格式不是 YYYY-MM-DD")
        if legal:
            tier_counts[f"{discount:.1f}"] += 1
        if skus_by_id:
            sku = skus_by_id.get(sku_id)
            if sku is None:
                errors.append(f"{sku_id}/{date} 出现在提交中，但不在 promo_skus.csv 里")
            elif legal and not margin_ok(sku, discount, min_margin):
                margin_rows.append(sku_id)

    if duplicate_count:
        errors.append(f"重复的 SKU/日期组合：{duplicate_count} 行")

    if skus_by_id and promo_dates is not None:
        expected_skus = set(skus_by_id)
        missing_skus = sorted(expected_skus - sku_set)
        extra_skus = sorted(sku_set - expected_skus)
        if missing_skus:
            preview = "、".join(missing_skus[:5]) + ("…" if len(missing_skus) > 5 else "")
            errors.append(f"缺少 {len(missing_skus)} 个 SKU：{preview}")
        if extra_skus:
            preview = "、".join(extra_skus[:5]) + ("…" if len(extra_skus) > 5 else "")
            errors.append(f"多出 {len(extra_skus)} 个未知 SKU：{preview}")
        expected_dates = set(promo_dates)
        missing_dates = sorted(expected_dates - date_set)
        extra_dates = sorted(date_set - expected_dates)
        if missing_dates:
            errors.append(f"缺少日期：{'、'.join(missing_dates)}")
        if extra_dates:
            errors.append(f"多余日期：{'、'.join(extra_dates)}")
        expected_rows = len(expected_skus) * len(expected_dates)
        if len(seen) != expected_rows:
            errors.append(f"唯一 SKU/日期组合应为 {expected_rows}，实际为 {len(seen)}")

    if margin_rows:
        unique_violations = tuple(dict.fromkeys(margin_rows))
        message = f"{len(margin_rows)} 个 SKU/日期组合毛利率低于 {min_margin:.0%}"
        if strict_margin:
            errors.append(message)
        else:
            warnings.append(message + "（官方规则将清零对应 SKU 的七天 GMV）")

    return ValidationReport(
        submission=path,
        data_dir=batch_dir,
        row_count=len(rows),
        sku_count=len(sku_set),
        date_count=len(date_set),
        tier_counts=tier_counts,
        margin_violation_count=len(margin_rows),
        margin_violation_skus=tuple(dict.fromkeys(margin_rows)),
        errors=tuple(errors),
        warnings=tuple(warnings),
        min_margin=min_margin,
        strict_margin=strict_margin,
    )


def validate_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="本地校验提交 CSV 的格式、覆盖和折扣合法性")
    parser.add_argument("submission", type=Path, help="待检查的提交 CSV")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="批次目录；提供后校验 SKU/日期覆盖和毛利率",
    )
    parser.add_argument("--min-margin", type=float, default=MIN_MARGIN, help="最低毛利率，默认 0.05")
    parser.add_argument("--strict-margin", action="store_true", help="毛利率不达标按错误处理")
    parser.add_argument(
        "--official",
        action="store_true",
        help="追加运行官方 check_submission.py（需要 --data-dir）",
    )
    parser.add_argument("--json", action="store_true", help="以 JSON 输出报告")
    return parser


def validate_main(argv: list[str] | None = None) -> int:
    args = validate_parser().parse_args(argv)
    if args.official and args.data_dir is None:
        validate_parser().error("--official 需要 --data-dir")
    report = validate_submission(
        args.submission,
        args.data_dir,
        min_margin=args.min_margin,
        strict_margin=args.strict_margin,
    )
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(report.format_text())
    official_code = 0
    if args.official and report.ok:
        checker = Path(args.data_dir).resolve() / "check_submission.py"
        if not checker.is_file():
            raise FileNotFoundError(f"找不到官方检查器：{checker}")
        print("运行官方检查器…")
        official_code = subprocess.run(
            [
                sys.executable,
                str(checker),
                str(Path(args.submission).resolve()),
                "--dir",
                str(Path(args.data_dir).resolve()),
            ],
            check=False,
        ).returncode
        print("官方检查器：" + ("通过" if official_code == 0 else f"退出码 {official_code}"))
    return 1 if not report.ok else official_code
