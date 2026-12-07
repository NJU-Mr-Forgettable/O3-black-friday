"""Fit-based subcategory frontier with expected inventory use in the objective."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

import search
from assemble import EXTRA, expected_gmv
from budget_grid import CORE_SCENARIOS, WIDE_SCENARIOS

sys.path.insert(0, str(search.ARTIFACTS / "perf-alt"))
from category_portfolios import improve

MID_TRAFFIC_PEAKS = (
    ("mid-traffic-late-1.10", 1.10, 1.70, 1.30),
    ("mid-traffic-late-1.20", 1.20, 1.70, 1.30),
    ("mid-traffic-late-1.25", 1.25, 1.70, 1.30),
    ("outer-mid-1.10", 1.10, 1.80, 1.35),
    ("outer-mid-1.20", 1.20, 1.80, 1.35),
)


def build_trials(group, initial, sources, arguments, objective, rng):
    prices = group.prices
    discounts = group.original.reshape(-1, 1) - prices
    stock = group.stock.reshape(-1).astype(float)
    weight = group.weights.reshape(-1, 1)
    denominator = weight * np.exp(group.beta * group.x)
    weighted_markdown = group.eta * weight * group.x
    volumes = group.base[:, 0]
    slope = group.slope[:, 0]
    reduced_slope = group.beta + arguments.shrink * (slope[:6] - group.beta)
    risk_demand = volumes[..., None] * np.exp(slope[..., None] * group.x[None, :, None, :])
    mean_demand = volumes[:6, ..., None] * np.exp(reduced_slope[..., None] * group.x[None, :, None, :])

    nodes, masses = np.polynomial.hermite.hermgauss(3)
    multiplier = np.exp(np.sqrt(2) * arguments.sigma * nodes - .5 * arguments.sigma**2)
    objective_demand = np.concatenate([means * mean_demand for means in multiplier])
    data = (np.ascontiguousarray(np.concatenate([risk_demand, objective_demand])),
            denominator, weighted_markdown, prices, discounts, stock)
    guarded = np.r_[np.array([4, 5, 6, 8, 9]), np.arange(10, len(risk_demand))] if arguments.grid else np.array([4, 5, 6, 8, 9])
    quality = np.r_[np.zeros(len(risk_demand)), np.concatenate([mass * objective for mass in masses / np.sqrt(np.pi)])]
    order = rng.permutation(len(group.ids))
    distinct = {entry.tobytes(): entry for entry in [initial, np.zeros_like(initial), *sources]}
    warm = initial
    for penalty in (0., .07, .14, .21, .32, .48, .72, 1.05):
        warm = improve(warm, data, quality, penalty, guarded, group.legal, order, 4)
        distinct[warm.tobytes()] = warm
    for penalty in (.06, .20, .40):
        for seed in sources[:2]:
            trial = improve(seed, data, quality, penalty, guarded, group.legal, order[::-1], 3)
            distinct[trial.tobytes()] = trial
    return np.stack(list(distinct.values()))


def grid_spend(group, trials, risk_scenarios, model):
    base = group.base[0, 0]
    total = base.sum(axis=1, keepdims=True)
    demand = []
    stock = group.stock
    for volume, timing, _ in risk_scenarios:
        weighted = base * np.array([1., 1., 1., 1., 1., timing, timing])
        shape = weighted.sum(axis=1, keepdims=True)
        demand.append(volume * weighted * np.divide(total, shape, out=np.ones_like(total), where=shape > 0.))
    slopes = (model.e[group.ids, None] * model.m)[None, ...]
    elasticities = risk_scenarios[:, 2, None, None]
    x = group.x[group.rows, trials]
    d = np.sum(group.weights * np.exp(group.beta * x), axis=1, keepdims=True)
    share = np.sum(group.weights * x, axis=1, keepdims=True)
    discounts = group.original - group.prices[group.rows, trials]
    costs = []
    for offset in range(0, len(demand), 24):
        chunk = slice(offset, offset + 24)
        base_slope = group.beta + elasticities[chunk] * slopes
        mean = np.asarray(demand[chunk])[:, None] * np.exp(base_slope[:, None] * x + group.eta * share) / d
        used = np.cumsum(mean, axis=-1) - mean
        sales = np.minimum(mean, np.maximum(stock - used, 0.))
        costs.append((sales * discounts).sum(axis=(2, 3)).T)
    return np.concatenate(costs, axis=1)


def solve_choices(values, costs, memberships, groups, caps, grid_caps):
    group_rows = np.eye(len(groups))[memberships].T
    active = []
    caps = np.asarray(caps)
    for iteration in range(35):
        all_caps = np.r_[caps, grid_caps[active]]
        expense = costs[:, :len(caps)] if not active else costs[:, np.r_[np.arange(len(caps)), len(caps) + np.asarray(active)]]
        matrix = np.vstack([group_rows, expense.T / 1e6])
        constraint = LinearConstraint(matrix, np.r_[np.ones(len(groups)), np.zeros(len(all_caps))],
                                      np.r_[np.ones(len(groups)), all_caps / 1e6])
        result = milp(-values / 1e6, integrality=np.ones(len(values)), bounds=Bounds(0., 1.),
                      constraints=constraint, options={"time_limit": 15., "mip_rel_gap": 0.00003})
        if result.x is None:
            raise RuntimeError(result.message)
        selected = np.flatnonzero(result.x > .5)
        np.testing.assert_array_equal(np.sort(memberships[selected]), np.arange(len(groups)))
        grid_totals = costs[selected, len(caps):].sum(axis=0)
        overflow = grid_totals - grid_caps
        failing = np.flatnonzero(overflow > 1e-4)
        if not failing.size:
            return result, selected, grid_totals, len(active)
        active.extend(failing[np.argsort(overflow[failing])[-8:]].tolist())
        print("grid", iteration + 1, "active constraints", len(active), "largest overflow", round(float(overflow.max())), flush=True)
    raise RuntimeError("Scenario constraint generation did not converge.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", choices=("development", "official"))
    parser.add_argument("label")
    parser.add_argument("candidates", nargs="+")
    parser.add_argument("--shrink", type=float, default=.85)
    parser.add_argument("--sigma", type=float, default=.25)
    parser.add_argument("--outer-reserve", type=float, default=3000.)
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--wide-grid", action="store_true")
    args = parser.parse_args()

    args.grid = args.grid or args.wide_grid
    search.SCENARIOS += EXTRA + (MID_TRAFFIC_PEAKS if args.grid else ())
    model, dates, start, groups, nominal = search.initialize(args.batch, "verification-elastic20")
    sources = []
    for filename in args.candidates:
        discounts = search.read_discounts(Path(filename), list(model.sku_id), dates)
        sources.append(np.abs(discounts[..., None] - search.TIERS_ARRAY).argmin(axis=2))
    anchor = search.score_plan(groups, start)[0]
    objective = np.asarray(search.OBJECTIVE["balanced"]) * anchor[0] / anchor[:6]
    rng = np.random.default_rng(20261205)
    allocations, memberships, values, costs = [], [], [], []
    risk_scenarios = WIDE_SCENARIOS if args.wide_grid else WIDE_SCENARIOS[CORE_SCENARIOS] if args.grid else WIDE_SCENARIOS[:0]
    for index, group in enumerate(groups):
        trials = build_trials(group, start[group.ids], [source[group.ids] for source in sources], args, objective, rng)
        _, spend = group.evaluate(trials)
        adjusted = expected_gmv(group, trials, args.sigma, args.shrink)[:, :6]
        allocations.extend(trials)
        memberships.extend([index] * len(trials))
        values.extend(adjusted @ objective)
        if risk_scenarios.size:
            spend = np.column_stack([spend, grid_spend(group, trials, risk_scenarios, model)])
        costs.extend(spend)
        if (index + 1) % 10 == 0:
            print(args.batch, args.label, index + 1, "subcategories explored", flush=True)

    memberships = np.asarray(memberships)
    budget_caps = np.full(len(search.SCENARIOS), nominal - args.outer_reserve)
    budget_caps[:6] = nominal - 4000.
    if args.grid and not args.wide_grid:
        budget_caps[-2:] = np.inf
    grid_caps = np.full(len(risk_scenarios), nominal - args.outer_reserve)
    result, selected, grid_totals, added = solve_choices(np.asarray(values), np.asarray(costs), memberships,
                                                        groups, budget_caps, grid_caps)
    plan = np.empty_like(start)
    for choice in selected:
        group = groups[memberships[choice]]
        plan[group.ids] = allocations[choice]
        assert group.legal[np.arange(len(group.ids))[:, None], allocations[choice]].all()
    revenue, costs = search.score_plan(groups, plan)
    assert (costs <= budget_caps + 1e-4).all()
    destination = search.HERE / f"{args.batch}-{args.label}"
    with destination.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("sku_id", "date", "discount"))
        writer.writerows((sku, day, f"{search.TIERS[plan[i, t]]:.1f}")
                         for i, sku in enumerate(model.sku_id) for t, day in enumerate(dates))
    grid = None
    if len(grid_totals):
        peak = grid_totals.argmax()
        grid = {"scenario_count": len(grid_totals), "active_constraints_added": added,
                "peak_subsidy": round(float(grid_totals[peak]), 2), "peak_scenario": risk_scenarios[peak].tolist()}
    summary = {"arguments": vars(args), "solver": result.message, "mip_gap": result.mip_gap, "grid": grid,
               "total_choices": len(values), "scenarios": {
                   scenario[0]: {"gmv": round(float(gmv), 2), "subsidy": round(float(spend), 2),
                                 "cap": cap if np.isfinite(cap) else None}
                   for scenario, gmv, spend, cap in zip(search.SCENARIOS, revenue, costs, budget_caps)}}
    destination.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
