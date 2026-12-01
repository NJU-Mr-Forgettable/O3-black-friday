from __future__ import annotations

import csv
import json
import math
import shutil
import sys
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from o3.baseline import price_of
from o3.elasticity import (
    KNOT,
    ElasticityConfig,
    PriceResponseModel,
    fit_elasticity,
    sat_transform,
)


@contextmanager
def workspace_temp():
    """Temporary directory inside the repo (the Windows sandbox denies tempfile)."""
    root = Path(__file__).resolve().parents[1] / "tests" / "_tmp"
    root.mkdir(exist_ok=True)
    path = root / uuid.uuid4().hex
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _model() -> PriceResponseModel:
    return PriceResponseModel(
        sku_id=("A", "B", "C", "D"),
        sub=np.array([0, 0, 0, 1]),
        cat=np.array([0, 0, 0, 1]),
        P0=np.array([100.0, 50.0, 20.0, 80.0]),
        cost=np.array([50.0, 25.0, 10.0, 40.0]),
        e=np.array([1.0, 0.5, 0.0, 2.0]),
        beta_sub=np.array([1.2, 1.2]),
        eta_sub=np.array([0.2, 0.2]),
        sat_cat=np.array([0.4, 0.4]),
        wn=np.array([0.5, 0.3, 0.2, 1.0]),
        m=np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.6, 2.0]),
        sub_names=("s0", "s1"),
        cat_names=("c0", "c1"),
    )


class SaturationTest(unittest.TestCase):
    def test_list_price_is_zero(self) -> None:
        self.assertAlmostEqual(float(sat_transform(np.array([0.0]), np.array([0.4]))[0]), 0.0)

    def test_kink_is_continuous(self) -> None:
        left = float(sat_transform(np.array([KNOT - 1e-6]), np.array([0.4]))[0])
        right = float(sat_transform(np.array([KNOT + 1e-6]), np.array([0.4]))[0])
        self.assertAlmostEqual(left, right, places=5)

    def test_deep_discount_is_compressed(self) -> None:
        ell = np.array([math.log(0.5)])
        compressed = float(sat_transform(ell, np.array([0.3]))[0])
        self.assertGreater(compressed, 0.0)
        self.assertLess(compressed, -float(ell[0]))


class ModelPropertiesTest(unittest.TestCase):
    def test_list_price_multiplier_is_one(self) -> None:
        model = _model()
        self.assertTrue(np.allclose(model.multiplier(np.zeros(4)), 1.0))

    def test_own_discount_raises_demand_and_steals_share(self) -> None:
        model = _model()
        q = np.zeros(4)
        q[0] = 0.2
        multiplier = model.multiplier(q)
        self.assertGreater(multiplier[0], 1.0)
        # peers in the same sub-category lose share, the other category is flat
        self.assertLess(multiplier[1], 1.0)
        self.assertLess(multiplier[2], 1.0)
        self.assertAlmostEqual(float(multiplier[3]), 1.0, places=12)

    def test_tier_table_is_monotone(self) -> None:
        table = _model().tier_table()
        self.assertEqual(table.shape, (4, 7, 5))
        self.assertTrue(np.all(np.diff(np.log(table), axis=2) > -1e-9))

    def test_matrix_shape(self) -> None:
        model = _model()
        matrix = model.multiplier_matrix(np.full((4, 7), 0.2))
        self.assertEqual(matrix.shape, (4, 7))
        self.assertTrue(np.all(np.isfinite(matrix)))

    def test_save_load_round_trip(self) -> None:
        model = _model()
        with workspace_temp() as temporary:
            path = temporary / "model.json"
            model.save(path)
            loaded = PriceResponseModel.load(path)
        self.assertEqual(loaded.sku_id, model.sku_id)
        self.assertTrue(np.allclose(loaded.multiplier(np.full(4, 0.3)), model.multiplier(np.full(4, 0.3))))


def _write_batch(root: Path) -> None:
    rng = np.random.default_rng(7)
    n, days = 1000, 21
    skus = []
    for i in range(n):
        category = f"c{i % 4}"
        sub = f"{category}_s{i % 12}"
        p0 = float(rng.integers(10, 100))
        skus.append((f"S{i:04d}", category, sub, 1, p0, round(p0 * 0.5, 2), 10000))

    (root / "constraints.json").write_text(
        json.dumps({"promo_dates": [f"2025-12-{day:02d}" for day in range(1, 8)]}),
        encoding="utf-8",
    )
    with (root / "promo_skus.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sku_id", "category", "sub_category", "price_band", "orig_price", "cost", "promo_stock"])
        writer.writerows(skus)

    dates = [f"2025-11-{day:02d}" for day in range(1, days + 1)]
    e = rng.uniform(0.1, 2.0, n)
    base = rng.uniform(5, 30, n)
    tiers = np.array([0.0, 0.1, 0.2, 0.3, 0.5])
    with (root / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "sku_id", "date", "category", "sub_category", "orig_price", "price", "price_test",
            "site_event", "impressions", "uv", "add_to_cart", "stock_available", "sales",
        ])
        for i, (sku_id, category, sub, _, p0, _, _) in enumerate(skus):
            for day in dates:
                discount = float(rng.choice(tiers))
                price = price_of(p0, discount)
                x = float(sat_transform(np.array([math.log(price / p0)]), np.array([0.4]))[0])
                rate = base[i] * math.exp((1.3 + e[i]) * x)
                sales = int(rng.poisson(rate))
                writer.writerow([
                    sku_id, day, category, sub, p0, price, 1, "regular",
                    1000, 100, 20, 100000, sales,
                ])


class FitSmokeTest(unittest.TestCase):
    def test_fit_on_synthetic_batch(self) -> None:
        with workspace_temp() as root:
            _write_batch(root)
            model = fit_elasticity(root, ElasticityConfig(use_test2=False, e_tau=1.0))
            self.assertEqual(model.n, 1000)
            self.assertTrue(np.all(np.isfinite(model.e)))
            self.assertTrue(np.all(model.e > 0))
            self.assertTrue(np.allclose(model.multiplier(np.zeros(1000)), 1.0))
            self.assertTrue(np.all(np.isfinite(model.multiplier_matrix(np.full((1000, 7), 0.3)))))


if __name__ == "__main__":
    unittest.main()
