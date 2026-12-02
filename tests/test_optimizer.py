from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from o3.baseline import margin_ok, price_of  # re-exported compatibility surface
from o3.data import Sku
from o3.demand import DemandEstimate
from o3.elasticity import PriceResponse
from o3.optimize import (
    PricingDecision,
    build_problem,
    evaluate,
    solve,
    write_submission,
)
from o3.pipeline import load_estimates, load_responses
from o3.pricing import legal_tiers

DATES = ("2025-11-22", "2025-11-23", "2025-11-24")
UPLIFT = {0.1: 1.4, 0.2: 1.8, 0.3: 1.9, 0.5: 1.0}
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def make_sku(sku_id: str = "N0001", orig: float = 100.0, cost: float = 50.0, stock: int = 1000) -> Sku:
    return Sku(sku_id, "cat", "sub", 1, orig, cost, stock)


def make_estimates(skus, dates=DATES, demand: float = 10.0) -> list[DemandEstimate]:
    return [
        DemandEstimate(sku.sku_id, date, demand, demand, demand)
        for sku in skus
        for date in dates
    ]


def make_responses(skus, dates=DATES, uplift: dict[float, float] | None = None) -> list[PriceResponse]:
    curve = UPLIFT if uplift is None else uplift
    return [
        PriceResponse(sku.sku_id, date, tier, multiplier)
        for sku in skus
        for date in dates
        for tier, multiplier in curve.items()
    ]


class PricingRulesTest(unittest.TestCase):
    def test_price_rounding_matches_official_example(self) -> None:
        self.assertEqual(price_of(29.99, 0.5), 15.00)

    def test_legal_tiers_stop_before_margin_floor(self) -> None:
        sku = make_sku(cost=60.0)
        self.assertEqual(legal_tiers(sku), (0.0, 0.1, 0.2, 0.3))
        self.assertTrue(margin_ok(sku, 0.3))
        self.assertFalse(margin_ok(sku, 0.5))


class BuildProblemTest(unittest.TestCase):
    def test_partial_price_test_is_interpolated_from_zero(self) -> None:
        sku = make_sku()
        responses = [PriceResponse(sku.sku_id, date, 0.2, 1.8) for date in DATES]
        problem = build_problem(
            [sku], DATES, make_estimates([sku]), responses, subsidy_budget=1000
        )
        self.assertTrue(np.allclose(problem.multipliers[0, 0], [1.0, 1.4, 1.8, 1.8, 1.8]))

    def test_missing_demand_row_is_rejected(self) -> None:
        sku = make_sku()
        with self.assertRaises(ValueError):
            build_problem(
                [sku],
                DATES,
                make_estimates([sku], dates=DATES[:2]),
                make_responses([sku]),
                subsidy_budget=1000,
            )


class SimulationTest(unittest.TestCase):
    def test_shared_stock_depletes_across_days(self) -> None:
        sku = make_sku(stock=10)
        problem = build_problem(
            [sku], DATES, make_estimates([sku], demand=6.0), [], subsidy_budget=1000
        )
        decisions = [PricingDecision(sku.sku_id, date, 0.0) for date in DATES]
        result = evaluate(problem, decisions)
        plan = result.plans[0]
        self.assertEqual(plan.sales, (6.0, 4.0, 0.0))
        self.assertAlmostEqual(result.gmv, 1000.0)
        self.assertTrue(plan.stockout)


class SolverTest(unittest.TestCase):
    def test_no_uplift_keeps_full_price(self) -> None:
        sku = make_sku()
        problem = build_problem(
            [sku], DATES, make_estimates([sku], demand=6.0), [], subsidy_budget=100_000
        )
        result = solve(problem)
        self.assertEqual(result.plans[0].discounts, (0.0, 0.0, 0.0))
        self.assertAlmostEqual(result.subsidy, 0.0)
        self.assertAlmostEqual(result.gmv, 1800.0)

    def test_profitable_uplift_picks_best_tier(self) -> None:
        sku = make_sku()
        problem = build_problem(
            [sku], DATES, make_estimates([sku]), make_responses([sku]), subsidy_budget=100_000
        )
        result = solve(problem)
        self.assertEqual(result.plans[0].discounts, (0.2, 0.2, 0.2))
        self.assertAlmostEqual(result.gmv, 4320.0)
        self.assertAlmostEqual(result.subsidy, 1080.0)

    def test_budget_caps_upgrades(self) -> None:
        dates = DATES[:2]
        sku = make_sku()
        problem = build_problem(
            [sku],
            dates,
            make_estimates([sku], dates=dates),
            make_responses([sku], dates=dates),
            subsidy_budget=140.0,
        )
        result = solve(problem)
        self.assertLessEqual(result.subsidy, 140.0 + 1e-9)
        self.assertEqual(sum(1 for discount in result.plans[0].discounts if discount > 0), 1)
        self.assertAlmostEqual(result.gmv, 2260.0)

    def test_shared_stock_beats_blind_discounting(self) -> None:
        sku = make_sku(stock=12)
        problem = build_problem(
            [sku], DATES, make_estimates([sku]), make_responses([sku]), subsidy_budget=100_000
        )
        result = solve(problem)
        self.assertEqual(result.plans[0].discounts, (0.0, 0.0, 0.0))
        self.assertAlmostEqual(result.gmv, 1200.0)

    def test_sku_without_legal_tier_is_flagged_instead_of_fatal(self) -> None:
        sku = make_sku(cost=99.0)
        problem = build_problem(
            [sku], DATES, make_estimates([sku]), make_responses([sku]), subsidy_budget=1000
        )
        result = solve(problem)
        self.assertEqual(result.plans[0].discounts, (0.0, 0.0, 0.0))
        self.assertEqual(result.violations, (sku.sku_id,))
        self.assertEqual(result.gmv, 0.0)
        self.assertEqual(result.subsidy, 0.0)


class EvaluationTest(unittest.TestCase):
    def test_margin_violation_zeroes_sku_gmv(self) -> None:
        sku = make_sku(cost=60.0)
        problem = build_problem(
            [sku], DATES[:1], make_estimates([sku], dates=DATES[:1]), [], subsidy_budget=1000
        )
        decisions = [PricingDecision(sku.sku_id, DATES[0], 0.5)]
        result = evaluate(problem, decisions)
        self.assertEqual(result.violations, (sku.sku_id,))
        self.assertEqual(result.gmv, 0.0)
        self.assertAlmostEqual(result.plans[0].revenue, 500.0)

    def test_incomplete_plan_is_rejected(self) -> None:
        sku = make_sku()
        problem = build_problem(
            [sku], DATES, make_estimates([sku]), make_responses([sku]), subsidy_budget=1000
        )
        with self.assertRaises(ValueError):
            evaluate(problem, [PricingDecision(sku.sku_id, DATES[0], 0.0)])

    def test_submission_csv_has_one_row_per_sku_day(self) -> None:
        sku = make_sku()
        problem = build_problem(
            [sku], DATES, make_estimates([sku]), make_responses([sku]), subsidy_budget=100_000
        )
        result = solve(problem)
        with tempfile.TemporaryDirectory(dir=REPOSITORY_ROOT) as temporary:
            path = write_submission(result, Path(temporary) / "submission.csv")
            with path.open(encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
        self.assertEqual(rows[0], ["sku_id", "date", "discount"])
        self.assertEqual(len(rows), 1 + len(DATES))
        self.assertEqual(rows[1], ["N0001", DATES[0], "0.2"])


class ArtifactLoaderTest(unittest.TestCase):
    def test_loaders_accept_minimal_columns(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPOSITORY_ROOT) as temporary:
            root = Path(temporary)
            demand_path = root / "demand.csv"
            demand_path.write_text(
                "sku_id,date,mean\nN0001,2025-11-22,10\n", encoding="utf-8"
            )
            estimates = load_estimates(demand_path)
            self.assertEqual(len(estimates), 1)
            self.assertEqual(estimates[0].lower, 10.0)
            self.assertEqual(estimates[0].upper, 10.0)

            response_path = root / "responses.csv"
            response_path.write_text(
                "sku_id,date,discount,demand_multiplier\nN0001,2025-11-22,0.2,1.8\n",
                encoding="utf-8",
            )
            responses = load_responses(response_path)
            self.assertEqual(len(responses), 1)
            self.assertAlmostEqual(responses[0].demand_multiplier, 1.8)


if __name__ == "__main__":
    unittest.main()
