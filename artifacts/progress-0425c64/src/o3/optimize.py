"""Discount optimization under margin, shared-stock and subsidy-budget constraints."""

from __future__ import annotations

import csv
import heapq
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .data import Sku
from .demand import DemandEstimate, validate_estimates
from .elasticity import PriceResponse, validate_responses
from .pricing import MIN_MARGIN, TIERS, legal_tiers, margin_ok, price_of

_TIER_INDEX = {tier: index for index, tier in enumerate(TIERS)}
_EPS = 1e-9


@dataclass(frozen=True)
class PricingDecision:
    sku_id: str
    date: str
    discount: float
    expected_sales: float | None = None


@dataclass(frozen=True)
class PricingPlan:
    sku_id: str
    discounts: tuple[float, ...]
    sales: tuple[float, ...]
    revenue: float
    subsidy: float
    stock_left: float
    stockout: bool
    margin_violation: bool = False


@dataclass(frozen=True)
class PricingResult:
    plans: tuple[PricingPlan, ...]
    dates: tuple[str, ...]
    gmv: float
    subsidy: float
    budget: float
    violations: tuple[str, ...]

    @property
    def stockout_count(self) -> int:
        return sum(1 for plan in self.plans if plan.stockout)

    @property
    def row_count(self) -> int:
        return len(self.plans) * len(self.dates)

    def decisions(self) -> list[PricingDecision]:
        return [
            PricingDecision(plan.sku_id, date, discount, sales)
            for plan in self.plans
            for date, discount, sales in zip(self.dates, plan.discounts, plan.sales)
        ]


@dataclass(frozen=True)
class PricingProblem:
    skus: tuple[Sku, ...]
    dates: tuple[str, ...]
    base_demand: np.ndarray
    multipliers: np.ndarray
    subsidy_budget: float
    min_margin: float = MIN_MARGIN


def validate_decisions(decisions: list[PricingDecision]) -> None:
    seen: set[tuple[str, str]] = set()
    for item in decisions:
        key = (item.sku_id, item.date)
        if key in seen:
            raise ValueError(f"重复 SKU/日期：{key}")
        seen.add(key)
        if item.discount not in TIERS:
            raise ValueError(f"非法折扣档：{item.discount}")
        if item.expected_sales is not None and item.expected_sales < 0:
            raise ValueError(f"预期销量不能为负：{item}")


def build_problem(
    skus: Sequence[Sku],
    dates: Sequence[str],
    estimates: Iterable[DemandEstimate],
    responses: Iterable[PriceResponse],
    subsidy_budget: float,
    min_margin: float = MIN_MARGIN,
) -> PricingProblem:
    """Build validated arrays; missing multiplier tiers are interpolated."""
    sku_rows = tuple(skus)
    date_rows = tuple(dates)
    if not sku_rows:
        raise ValueError("至少需要一个 SKU")
    if not date_rows:
        raise ValueError("至少需要一个促销日期")
    if len(set(date_rows)) != len(date_rows):
        raise ValueError("促销日期不能重复")
    if not math.isfinite(subsidy_budget) or subsidy_budget < 0:
        raise ValueError(f"补贴预算必须是非负有限数：{subsidy_budget}")
    if not math.isfinite(min_margin) or not 0 <= min_margin < 1:
        raise ValueError(f"最低毛利率必须在 [0, 1) 内：{min_margin}")

    sku_index: dict[str, int] = {}
    for index, sku in enumerate(sku_rows):
        if sku.sku_id in sku_index:
            raise ValueError(f"SKU 重复：{sku.sku_id}")
        sku_index[sku.sku_id] = index
    date_index = {date: index for index, date in enumerate(date_rows)}

    estimate_rows = list(estimates)
    response_rows = list(responses)
    validate_estimates(estimate_rows)
    validate_responses(response_rows)

    n_skus, n_dates = len(sku_rows), len(date_rows)
    base_demand = np.full((n_skus, n_dates), np.nan)
    for estimate in estimate_rows:
        if estimate.sku_id not in sku_index:
            raise ValueError(f"需求预测含未知 SKU：{estimate.sku_id}")
        if estimate.date not in date_index:
            raise ValueError(f"需求预测含未知日期：{estimate.date}")
        if not math.isfinite(estimate.mean) or estimate.mean < 0:
            raise ValueError(f"需求均值必须是非负有限数：{estimate}")
        row, column = sku_index[estimate.sku_id], date_index[estimate.date]
        if np.isfinite(base_demand[row, column]) and not math.isclose(
            base_demand[row, column], estimate.mean, rel_tol=1e-9, abs_tol=1e-9
        ):
            raise ValueError(f"需求预测重复且不一致：{estimate.sku_id}/{estimate.date}")
        base_demand[row, column] = estimate.mean
    missing = int(np.isnan(base_demand).sum())
    if missing:
        raise ValueError(f"需求预测缺少 {missing} 个 SKU/日期组合（应为 {n_skus * n_dates} 个）")

    multipliers = np.full((n_skus, n_dates, len(TIERS)), np.nan)
    for response in response_rows:
        if response.sku_id not in sku_index:
            raise ValueError(f"价格响应含未知 SKU：{response.sku_id}")
        if response.date not in date_index:
            raise ValueError(f"价格响应含未知日期：{response.date}")
        if not math.isfinite(response.demand_multiplier) or response.demand_multiplier < 0:
            raise ValueError(f"需求倍率必须是非负有限数：{response}")
        row, column = sku_index[response.sku_id], date_index[response.date]
        tier = _TIER_INDEX[response.discount]
        current = multipliers[row, column, tier]
        if np.isfinite(current) and not math.isclose(
            current, response.demand_multiplier, rel_tol=1e-9, abs_tol=1e-9
        ):
            raise ValueError(
                f"价格响应重复且不一致：{response.sku_id}/{response.date}/{response.discount}"
            )
        multipliers[row, column, tier] = response.demand_multiplier

    tiers = np.asarray(TIERS, dtype=float)
    for row in range(n_skus):
        for column in range(n_dates):
            values = multipliers[row, column]
            known = np.flatnonzero(np.isfinite(values))
            if known.size == 0:
                multipliers[row, column] = 1.0
                continue
            xp = tiers[known]
            fp = values[known]
            if known[0] != 0:
                xp = np.concatenate(([0.0], xp))
                fp = np.concatenate(([1.0], fp))
            multipliers[row, column] = np.interp(tiers, xp, fp)

    return PricingProblem(
        skus=sku_rows,
        dates=date_rows,
        base_demand=base_demand,
        multipliers=multipliers,
        subsidy_budget=float(subsidy_budget),
        min_margin=float(min_margin),
    )


def _simulate(problem: PricingProblem, index: int, discounts: Sequence[float]) -> PricingPlan:
    """Sequentially sell against the shared stock for one SKU."""
    sku = problem.skus[index]
    stock = float(sku.promo_stock)
    sales: list[float] = []
    revenue = 0.0
    subsidy = 0.0
    margin_violation = False

    for day, discount in enumerate(discounts):
        if discount not in _TIER_INDEX:
            raise ValueError(f"非法折扣档：{discount}")
        price = price_of(sku.orig_price, discount)
        if not margin_ok(sku, discount, problem.min_margin):
            margin_violation = True
        demand = (
            float(problem.base_demand[index, day])
            * float(problem.multipliers[index, day, _TIER_INDEX[discount]])
        )
        sold = min(demand, stock)
        stock -= sold
        sales.append(sold)
        revenue += price * sold
        subsidy += (sku.orig_price - price) * sold

    return PricingPlan(
        sku_id=sku.sku_id,
        discounts=tuple(discounts),
        sales=tuple(sales),
        revenue=revenue,
        subsidy=subsidy,
        stock_left=stock,
        stockout=stock <= _EPS,
        margin_violation=margin_violation,
    )


def _result(problem: PricingProblem, plans: Sequence[PricingPlan]) -> PricingResult:
    gmv = sum(plan.revenue for plan in plans if not plan.margin_violation)
    subsidy = sum(plan.subsidy for plan in plans)
    violations = tuple(plan.sku_id for plan in plans if plan.margin_violation)
    return PricingResult(
        plans=tuple(plans),
        dates=problem.dates,
        gmv=gmv,
        subsidy=subsidy,
        budget=problem.subsidy_budget,
        violations=violations,
    )


def solve(problem: PricingProblem) -> PricingResult:
    """Return a feasible plan maximizing simulated GMV."""
    n_skus = len(problem.skus)
    n_dates = len(problem.dates)

    legal: list[tuple[float, ...]] = []
    for sku in problem.skus:
        tiers = legal_tiers(sku, problem.min_margin)
        if not tiers:
            # Zeroed by the margin rule; 0% spends the least subsidy.
            tiers = ()
        legal.append(tiers)

    discounts = [
        [tiers[0] if tiers else 0.0 for _ in range(n_dates)] for tiers in legal
    ]
    plans = [_simulate(problem, index, tuple(discounts[index])) for index in range(n_skus)]
    total_subsidy = sum(plan.subsidy for plan in plans)
    if total_subsidy > problem.subsidy_budget + 1e-6:
        raise ValueError(
            f"补贴预算 {problem.subsidy_budget:.2f} 低于最小合法方案所需 {total_subsidy:.2f}"
        )
    remaining = problem.subsidy_budget - total_subsidy

    version = [0] * n_skus
    heap: list[tuple[float, int, int, float, int]] = []

    def push(index: int, day: int) -> None:
        tiers = legal[index]
        if not tiers:
            return
        current_index = tiers.index(discounts[index][day])
        for candidate in tiers[current_index + 1 :]:
            trial = list(discounts[index])
            trial[day] = candidate
            plan = _simulate(problem, index, trial)
            delta_gmv = plan.revenue - plans[index].revenue
            if delta_gmv <= _EPS:
                continue
            delta_subsidy = plan.subsidy - plans[index].subsidy
            ratio = math.inf if delta_subsidy <= _EPS else delta_gmv / delta_subsidy
            heapq.heappush(heap, (-ratio, index, day, candidate, version[index]))

    for index in range(n_skus):
        for day in range(n_dates):
            push(index, day)

    while heap:
        _, index, day, candidate, seen_version = heapq.heappop(heap)
        if seen_version != version[index] or discounts[index][day] >= candidate:
            continue
        trial = list(discounts[index])
        trial[day] = candidate
        plan = _simulate(problem, index, trial)
        delta_gmv = plan.revenue - plans[index].revenue
        delta_subsidy = plan.subsidy - plans[index].subsidy
        if delta_gmv <= _EPS or delta_subsidy > remaining + 1e-6:
            continue

        discounts[index][day] = candidate
        plans[index] = plan
        remaining -= delta_subsidy
        version[index] += 1
        for other_day in range(n_dates):
            push(index, other_day)

    return _result(problem, plans)


def evaluate(problem: PricingProblem, decisions: list[PricingDecision]) -> PricingResult:
    """Score an externally supplied plan, zeroing GMV of margin-violating SKUs."""
    validate_decisions(decisions)
    n_skus = len(problem.skus)
    n_dates = len(problem.dates)
    if len(decisions) != n_skus * n_dates:
        raise ValueError(f"决策数应为 {n_skus * n_dates}，实际为 {len(decisions)}")

    sku_index = {sku.sku_id: index for index, sku in enumerate(problem.skus)}
    date_index = {date: index for index, date in enumerate(problem.dates)}
    matrix: list[list[float | None]] = [[None] * n_dates for _ in range(n_skus)]
    for item in decisions:
        index = sku_index.get(item.sku_id)
        day = date_index.get(item.date)
        if index is None or day is None:
            raise ValueError(f"决策含未知 SKU/日期：{item.sku_id}/{item.date}")
        matrix[index][day] = item.discount
    if any(discount is None for row in matrix for discount in row):
        raise ValueError("决策未覆盖全部 SKU/日期组合")

    plans = [
        _simulate(problem, index, tuple(row))  # type: ignore[arg-type]
        for index, row in enumerate(matrix)
    ]
    return _result(problem, plans)


def write_submission(result: PricingResult, output: str | Path) -> Path:
    """Write the official ``sku_id,date,discount`` submission CSV."""
    path = Path(output).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["sku_id", "date", "discount"])
        for plan in result.plans:
            for date, discount in zip(result.dates, plan.discounts):
                writer.writerow([plan.sku_id, date, f"{discount:.1f}"])
    return path
