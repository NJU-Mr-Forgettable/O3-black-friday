from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from o3.data import read_constraints, read_skus
from o3.fixtures import (
    promo_dates,
    write_demand_artifact,
    write_response_artifact,
    write_synthetic_batch,
)
from o3.pipeline import (
    EXPERIMENT_COLUMNS,
    load_estimates,
    load_responses,
    record_experiment,
    run_pipeline,
)
from o3.validate import read_submission, validate_submission

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class FixtureTest(unittest.TestCase):
    def test_promo_dates_are_seven_consecutive_days(self) -> None:
        first = date(2025, 11, 22)
        expected = tuple((first + timedelta(days=index)).isoformat() for index in range(7))
        self.assertEqual(promo_dates("2025-11-22"), expected)

    def test_synthetic_batch_is_reproducible_and_readable(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPOSITORY_ROOT) as temporary:
            root = Path(temporary)
            write_synthetic_batch(root / "a", seed=20261124, history_days=7)
            write_synthetic_batch(root / "b", seed=20261124, history_days=7)
            for name in ("history.csv", "promo_skus.csv", "constraints.json"):
                self.assertEqual(
                    (root / "a" / name).read_bytes(), (root / "b" / name).read_bytes()
                )
            skus = read_skus(root / "a")
            self.assertEqual(len(skus), 1000)
            self.assertEqual(len({sku.sku_id for sku in skus}), 1000)
            self.assertEqual(len(read_constraints(root / "a")["promo_dates"]), 7)

    def test_different_seeds_change_the_fixture(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPOSITORY_ROOT) as temporary:
            root = Path(temporary)
            write_synthetic_batch(root / "a", seed=1, history_days=7)
            write_synthetic_batch(root / "b", seed=2, history_days=7)
            self.assertNotEqual(
                (root / "a" / "promo_skus.csv").read_bytes(),
                (root / "b" / "promo_skus.csv").read_bytes(),
            )


class ValidationTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(dir=REPOSITORY_ROOT)
        self.root = Path(self._temporary.name)
        write_synthetic_batch(self.root, seed=11, history_days=7)
        self.skus = read_skus(self.root)
        self.dates = read_constraints(self.root)["promo_dates"]

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def write_submission(self, path: Path, rows: list | None = None, discount: str = "0.0") -> Path:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["sku_id", "date", "discount"])
            if rows is None:
                for sku in self.skus:
                    for day in self.dates:
                        writer.writerow([sku.sku_id, day, discount])
            else:
                writer.writerows(rows)
        return path

    def all_rows(self) -> list[list]:
        return [[sku.sku_id, day, "0.0"] for sku in self.skus for day in self.dates]

    def test_full_valid_submission_passes(self) -> None:
        path = self.write_submission(self.root / "ok.csv")
        report = validate_submission(path, self.root)
        self.assertTrue(report.ok, report.format_text())
        self.assertEqual(report.row_count, 7000)
        self.assertEqual(report.sku_count, 1000)
        self.assertEqual(report.date_count, 7)
        self.assertEqual(report.tier_counts["0.0"], 7000)

    def test_illegal_tier_is_an_error(self) -> None:
        path = self.write_submission(self.root / "bad.csv")
        rows = self.all_rows()
        rows[0] = [rows[0][0], rows[0][1], "0.25"]
        self.write_submission(path, rows)
        report = validate_submission(path, self.root)
        self.assertFalse(report.ok)
        self.assertTrue(any("非法折扣档" in error for error in report.errors))

    def test_duplicate_row_is_an_error(self) -> None:
        path = self.write_submission(self.root / "dup.csv")
        rows = self.all_rows()
        rows[1] = list(rows[0])
        self.write_submission(path, rows)
        report = validate_submission(path, self.root)
        self.assertFalse(report.ok)
        self.assertTrue(any("重复" in error for error in report.errors))

    def test_missing_sku_is_an_error(self) -> None:
        path = self.write_submission(self.root / "missing.csv")
        missing = self.skus[0].sku_id
        rows = [row for row in self.all_rows() if row[0] != missing]
        self.write_submission(path, rows)
        report = validate_submission(path, self.root)
        self.assertFalse(report.ok)
        self.assertTrue(any("缺少 1 个 SKU" in error for error in report.errors))

    def test_wrong_header_is_rejected(self) -> None:
        path = self.root / "header.csv"
        path.write_text("sku_id,date\nN0000,2025-11-22\n", encoding="utf-8")
        report = validate_submission(path, self.root)
        self.assertFalse(report.ok)
        self.assertTrue(any("表头" in error for error in report.errors))

    def test_unparsable_discount_reports_the_line(self) -> None:
        path = self.root / "garbage.csv"
        path.write_text(
            "sku_id,date,discount\nN0000,2025-11-22,abc\n", encoding="utf-8"
        )
        with self.assertRaises(ValueError) as caught:
            read_submission(path)
        self.assertIn("第 2 行", str(caught.exception))
        report = validate_submission(path, self.root)
        self.assertFalse(report.ok)

    def test_margin_violation_warns_but_passes_unless_strict(self) -> None:
        with (self.root / "promo_skus.csv").open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle))
        header = rows[0]
        rows[1][header.index("cost")] = "999.99"  # cost above any synthetic price
        with (self.root / "promo_skus.csv").open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle, lineterminator="\n").writerows(rows)
        path = self.write_submission(self.root / "margin.csv")
        report = validate_submission(path, self.root)
        self.assertTrue(report.ok, report.format_text())
        self.assertEqual(report.margin_violation_count, 7)
        self.assertTrue(any("毛利率" in warning for warning in report.warnings))
        strict = validate_submission(path, self.root, strict_margin=True)
        self.assertFalse(strict.ok)

    def test_report_serializes_to_json_dict(self) -> None:
        path = self.write_submission(self.root / "ok.csv")
        payload = validate_submission(path, self.root).to_dict()
        self.assertIs(payload["ok"], True)
        self.assertIsInstance(payload["tier_counts"], dict)
        json.dumps(payload)  # must be JSON-serializable


class RunPipelineTest(unittest.TestCase):
    def test_neutral_fallback_is_valid_full_price_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPOSITORY_ROOT) as temporary:
            root = Path(temporary)
            write_synthetic_batch(root, seed=3, history_days=7)
            report = run_pipeline(root, root / "a.csv", seed=20261124)
            again = run_pipeline(root, root / "b.csv", seed=20261124)
            self.assertTrue(report.validation.ok, report.validation.format_text())
            self.assertEqual(report.sha256, again.sha256)
            self.assertEqual(report.gmv, again.gmv)
            rows = read_submission(root / "a.csv")
            self.assertEqual(len(rows), 7000)
            self.assertTrue(all(discount == 0.0 for _, _, discount in rows))
            self.assertIn("中性占位", report.notes)

    def test_artifact_run_uses_uplift_within_budget(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPOSITORY_ROOT) as temporary:
            root = Path(temporary)
            summary = write_synthetic_batch(root, seed=5, history_days=7)
            demand = write_demand_artifact(
                root / "demand.csv", summary["sku_ids"], summary["promo_dates"], seed=5
            )
            responses = write_response_artifact(
                root / "responses.csv", summary["sku_ids"], summary["promo_dates"], seed=5
            )
            report = run_pipeline(
                root,
                root / "sub.csv",
                demand=demand,
                responses=responses,
                seed=5,
                budget=10000.0,
            )
            self.assertTrue(report.validation.ok, report.validation.format_text())
            self.assertLessEqual(report.subsidy, report.budget + 1e-6)
            self.assertGreater(report.gmv, 0.0)
            rows = read_submission(root / "sub.csv")
            self.assertTrue(any(discount > 0.0 for _, _, discount in rows))

    def test_output_cannot_overwrite_protected_files(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPOSITORY_ROOT) as temporary:
            root = Path(temporary)
            write_synthetic_batch(root, seed=6, history_days=7)
            with self.assertRaises(ValueError):
                run_pipeline(root, root / "promo_skus.csv", seed=6)

    def test_record_experiment_appends_rows_with_expected_columns(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPOSITORY_ROOT) as temporary:
            root = Path(temporary)
            write_synthetic_batch(root, seed=7, history_days=7)
            report = run_pipeline(root, root / "sub.csv", seed=7)
            results_csv = root / "results.csv"
            record_experiment(results_csv, report, owner="测试员", traffic=1.0)
            record_experiment(results_csv, report, owner="测试员", traffic=1.0)
            with results_csv.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(list(reader.fieldnames), list(EXPERIMENT_COLUMNS))
                rows = list(reader)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["owner"], "测试员")
            self.assertEqual(rows[0]["seed"], "7")
            self.assertNotEqual(rows[0]["experiment_id"], rows[1]["experiment_id"])


class ArtifactLoaderTest(unittest.TestCase):
    def test_missing_required_column_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPOSITORY_ROOT) as temporary:
            demand = Path(temporary) / "demand.csv"
            demand.write_text("sku_id,date\nN0001,2025-11-22\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_estimates(demand)

    def test_empty_artifact_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPOSITORY_ROOT) as temporary:
            demand = Path(temporary) / "demand.csv"
            demand.write_text("sku_id,date,mean\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_estimates(demand)
            responses = Path(temporary) / "responses.csv"
            responses.write_text(
                "sku_id,date,discount,demand_multiplier\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                load_responses(responses)


if __name__ == "__main__":
    unittest.main()
