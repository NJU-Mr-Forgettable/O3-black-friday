"""Sweep simultaneous formal-batch demand shifts with the historical fit."""

from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import numpy as np

import search

TRAFFIC = np.round(np.arange(.85, 1.40001, .05), 2)
LATE = np.round(np.arange(1., 1.80001, .10), 2)
ELASTICITY = np.round(np.arange(.9, 1.35001, .05), 2)
CORE_MAXIMA = np.array([1.35, 1.70, 1.30])
WIDE_SCENARIOS = np.array(list(product(TRAFFIC, LATE, ELASTICITY)))
CORE_SCENARIOS = np.all(WIDE_SCENARIOS <= CORE_MAXIMA, axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("candidates", nargs="+")
    parser.add_argument("--off-grid", action="store_true")
    args = parser.parse_args()
    model, dates, _, groups, nominal = search.initialize("official", "verification-elastic20")
    base = np.zeros((model.n, len(dates)))
    stock = np.zeros(model.n)
    prices = np.zeros((model.n, len(search.TIERS)))
    for group in groups:
        base[group.ids] = group.base[0, 0]
        stock[group.ids] = group.stock.reshape(-1)
        prices[group.ids] = group.prices

    judge = nominal + 2000.
    scenarios = WIDE_SCENARIOS
    is_core = CORE_SCENARIOS
    if args.off_grid:
        rng = np.random.default_rng(20261205)
        lower = np.array([.85, 1., .90])
        upper = np.array([1.40, 1.80, 1.35])
        interior = rng.uniform(lower, upper, size=(900, 3))
        core_edge = np.column_stack([np.arange(875, 1350, 25) / 1000,
                                     np.broadcast_to(CORE_MAXIMA[1:], (19, 2))])
        wide_edge = np.column_stack([np.arange(875, 1400, 25) / 1000,
                                     np.broadcast_to(upper[1:], (21, 2))])
        scenarios = np.vstack([interior, core_edge, wide_edge])
        is_core = np.all(scenarios <= CORE_MAXIMA, axis=1)
    report = {"nominal_budget": nominal, "judgment_limit": judge,
              "core_domain_maxima": CORE_MAXIMA.tolist(), "off_grid": args.off_grid, "candidates": {}}
    for candidate in args.candidates:
        label, filename = candidate.split("=", 1)
        q = search.read_discounts(Path(filename), list(model.sku_id), dates)
        tier = np.abs(q[..., None] - search.TIERS_ARRAY).argmin(axis=2)
        price = np.take_along_axis(prices, tier, axis=1)
        discount = model.P0[:, None] - price
        response = {e: replace(model, e=e * model.e).multiplier_matrix(q) for e in np.unique(scenarios[:, 2])}
        outcomes = []
        for volume, timing, e in scenarios:
            demand_today = search.shifted_demand(base, volume, timing) * response[e]
            used = np.cumsum(demand_today, axis=1) - demand_today
            sales = np.minimum(demand_today, np.maximum(stock[:, None] - used, 0.))
            outcomes.append((float((sales * discount).sum()), float((sales * price).sum())))
        grid = np.asarray(outcomes)
        details = {}
        for name, selection in (("core", np.flatnonzero(is_core)), ("wide", np.arange(len(grid)))):
            worst = selection[grid[selection, 0].argmax()]
            details[name] = {"tests": len(selection), "above_judgment": int((grid[selection, 0] > judge).sum()),
                             "peak_subsidy": round(grid[worst, 0], 2), "peak_scenario": scenarios[worst].tolist(),
                             "gmv_at_peak": round(grid[worst, 1], 2)}
        report["candidates"][label] = details
        print(label, json.dumps(details), flush=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
