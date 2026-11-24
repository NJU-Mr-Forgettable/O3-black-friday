from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from o3.baseline import legal_tier_at_most, margin_ok, price_of, write_uniform_submission
from o3.data import Sku


class BaselineRulesTest(unittest.TestCase):
    def test_price_rounding_matches_official_example(self) -> None:
        self.assertEqual(price_of(29.99, 0.5), 15.00)

    def test_margin_falls_back_to_shallower_tier(self) -> None:
        sku = Sku("N0001", "cat", "sub", 1, 100.0, 77.0, 10)
        self.assertFalse(margin_ok(sku, 0.2))
        self.assertTrue(margin_ok(sku, 0.1))
        self.assertEqual(legal_tier_at_most(sku, 0.2), 0.1)

    def test_submission_has_one_row_per_sku_and_date(self) -> None:
        repository_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=repository_root) as temporary:
            root = Path(temporary)
            dates = [f"2025-11-{day:02d}" for day in range(22, 29)]
            (root / "history.csv").write_text("sku_id,date\n", encoding="utf-8")
            (root / "constraints.json").write_text(
                json.dumps({"promo_dates": dates}), encoding="utf-8"
            )
            with (root / "promo_skus.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    ["sku_id", "category", "sub_category", "price_band", "orig_price", "cost", "promo_stock"]
                )
                for index in range(1000):
                    writer.writerow([f"N{index:04d}", "cat", "sub", 1, 100.0, 50.0, 10])
            output = root / "submission.csv"
            count = write_uniform_submission(root, output, 0.2)
            self.assertEqual(count, 7000)
            with output.open(encoding="utf-8") as handle:
                self.assertEqual(sum(1 for _ in handle), 7001)


if __name__ == "__main__":
    unittest.main()

