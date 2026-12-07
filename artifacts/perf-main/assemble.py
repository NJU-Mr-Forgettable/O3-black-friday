"""Choose one complete weekly schedule per category from model-based candidates."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

import search

EXTRA = (
    ("higher-elasticity", 1.30, 1.50, 1.30),
    ("higher-traffic", 1.35, 1.50, 1.20),
    ("even-later", 1.30, 1.70, 1.20),
    ("beyond-all-three", 1.35, 1.70, 1.30),
)


def expected_gmv(group, trials, sigma, shrink):
    base = group.base
    slope = group.slope
    try:
        group.slope = group.beta + (slope - group.beta) * shrink
        if sigma == 0:
            return group.evaluate(trials)[0]
        nodes, w = np.polynomial.hermite.hermgauss(5)
        for index, (node, weight) in enumerate(zip(nodes, w / np.sqrt(np.pi))):
            group.base = base * np.exp(np.sqrt(2) * sigma * node - sigma**2 / 2)
            current = weight * group.evaluate(trials)[0]
            if index == 0:
                gmv = current
            else:
                gmv += current
    finally:
        group.base = base
        group.slope = slope
    return gmv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", choices=("development", "official"))
    parser.add_argument("label")
    parser.add_argument("candidates", nargs="+", help="name=path")
    parser.add_argument("--reserve", type=float, default=4000.0)
    parser.add_argument("--extra", action="store_true", help="Require extra shocks to stay within the nominal budget.")
    parser.add_argument("--hardest", action="store_true", help="Also guard two scenarios with stronger late concentration.")
    parser.add_argument("--sigma", type=float, default=0.0, help="Approximate within-SKU demand noise in the objective only.")
    parser.add_argument("--shrink", type=float, default=1.0, help="Scale elasticity in the objective only.")
    args = parser.parse_args()
    search.SCENARIOS += EXTRA
    model, dates, start, groups, nominal = search.initialize(args.batch, "verification-elastic20")
    trial_plans = {"reference": start, "list-price": np.zeros_like(start)}
    for item in args.candidates:
        label, path = item.split("=", maxsplit=1)
        q = search.read_discounts(Path(path), list(model.sku_id), dates)
        trial_plans[label] = np.abs(q[..., None] - search.TIERS_ARRAY).argmin(axis=2)

    anchor = search.score_plan(groups, start)[0]
    objective = np.r_[search.OBJECTIVE["balanced"], np.zeros(len(EXTRA))] * anchor[0] / anchor
    gmvs, spends, allocations, identities, members = [], [], [], [], []
    for index, group in enumerate(groups):
        plans = {}
        for label, plan in trial_plans.items():
            sliced = plan[group.ids]
            assert group.legal[np.arange(len(group.ids))[:, None], sliced].all()
            plans.setdefault(sliced.tobytes(), (label, sliced))
        names, schedules = zip(*plans.values())
        matrix = np.stack(schedules)
        subsidy = group.evaluate(matrix)[1]
        value = expected_gmv(group, matrix, args.sigma, args.shrink)
        gmvs.extend(value @ objective)
        spends.extend(subsidy)
        allocations.extend(schedules)
        identities.extend(names)
        members.extend([index] * len(plans))

    gmvs = np.asarray(gmvs)
    spends = np.asarray(spends)
    group_count = len(groups)
    group_row = np.eye(group_count)[members].T
    n_base = len(search.SCENARIOS) - len(EXTRA)
    n_guard = n_base + (len(EXTRA) if args.hardest else 2 if args.extra else 0)
    matrix = np.vstack([group_row, spends[:, :n_guard].T / 1e6])
    spend_caps = ([nominal - args.reserve] * n_base + [nominal] * len(EXTRA))[:n_guard]
    constraint = LinearConstraint(matrix, np.r_[np.ones(group_count), np.full(n_guard, -np.inf)],
                                  np.r_[np.ones(group_count), np.asarray(spend_caps) / 1e6])
    answer = milp(-gmvs / 1e6, integrality=np.ones(len(gmvs)), bounds=Bounds(0, 1),
                  constraints=constraint, options={"time_limit": 12.0})
    if answer.x is None:
        raise RuntimeError(str(answer.message))
    selected = np.flatnonzero(answer.x > 0.5)
    assert sorted(members[i] for i in selected) == list(range(group_count))
    plan = np.empty_like(start)
    selected_by = {}
    for i in selected:
        plan[groups[members[i]].ids] = allocations[i]
        selected_by[identities[i]] = selected_by.get(identities[i], 0) + 1
    revenue, subsidy = search.score_plan(groups, plan)
    assert (subsidy[:n_guard] <= np.asarray(spend_caps) + 1e-4).all()
    root = search.HERE / f"{args.batch}-{args.label}"
    with root.with_suffix(".csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("sku_id", "date", "discount"))
        writer.writerows((sid, day, f"{search.TIERS[plan[i,t]]:.1f}") for i, sid in enumerate(model.sku_id) for t, day in enumerate(dates))
    summary = {
        "solver": answer.message,
        "selected_from": selected_by,
        "options": vars(args),
        "scenarios": {
            scenario[0]: {"gmv": round(float(g), 2), "subsidy": round(float(s), 2)}
            for scenario, g, s in zip(search.SCENARIOS, revenue, subsidy)
        },
    }
    root.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
