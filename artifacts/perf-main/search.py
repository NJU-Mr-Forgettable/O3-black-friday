"""Isolated O3 experiments. Fit-based policy search; public truth is never read."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parent
REVIEW = ARTIFACTS / "review-pr1"
SNAPSHOT = ARTIFACTS / "progress-0425c64"
sys.path.insert(0, str(REVIEW / "scripts"))
from apply_elasticity import read_base, read_discounts
from o3.baseline import margin_ok, price_of
from o3.data import read_constraints, read_skus
from o3.elasticity import PriceResponseModel, TIERS

SCENARIOS = (
    # name, overall demand factor, last two days' relative weight, own elasticity factor
    ("normal", 1.0, 1.0, 1.0),
    ("low", 0.85, 1.0, 0.90),
    ("high", 1.3, 1.0, 1.0),
    ("late", 1.0, 1.25, 1.0),
    ("stacked", 1.3, 1.25, 1.20),
    ("later-stacked", 1.3, 1.5, 1.20),
)
OBJECTIVE = {
    "balanced": (0.40, 0.15, 0.20, 0.10, 0.10, 0.05),
    "normal-tilt": (0.63, 0.12, 0.12, 0.07, 0.04, 0.02),
    "stress-tilt": (0.25, 0.10, 0.25, 0.10, 0.15, 0.15),
}
TIERS_ARRAY = np.asarray(TIERS)


def shifted_demand(base, factor, late_weight):
    weights = np.array([1, 1, 1, 1, 1, late_weight, late_weight])
    weighted = base * weights
    total = base.sum(axis=1, keepdims=True)
    weighted_total = weighted.sum(axis=1, keepdims=True)
    return factor * weighted * np.divide(total, weighted_total, out=np.ones_like(total), where=weighted_total > 0)


class Category:
    def __init__(self, ids, model, x, prices, stock, legal, demand):
        self.ids = ids
        self.x = x[ids]
        self.prices = prices[ids]
        self.original = model.P0[ids][None, :, None]
        self.stock = stock[ids][None, None, :, None]
        self.legal = legal[ids]
        self.base = demand[:, None, ids, :]
        self.rows = np.arange(len(ids))[None, :, None]
        sub = model.sub[ids[0]]
        self.beta = model.beta_sub[sub]
        self.eta = model.eta_sub[sub]
        weights = model.wn[ids]
        self.weights = (weights / weights.sum())[None, :, None]
        self.slope = self.beta + (
            np.asarray([s[3] for s in SCENARIOS])[:, None, None, None]
            * (model.e[ids, None] * model.m)[None, None, ...]
        )

    def evaluate(self, q):
        x = self.x[self.rows, q]
        d = np.sum(self.weights * np.exp(self.beta * x), axis=1, keepdims=True)
        share = np.sum(self.weights * x, axis=1, keepdims=True)
        demand = self.base * np.exp(self.slope * x + self.eta * share) / d
        before = np.cumsum(demand, axis=3) - demand
        sales = np.minimum(demand, np.maximum(self.stock - before, 0))
        price = self.prices[self.rows, q]
        return (sales * price).sum(axis=(2, 3)).T, (sales * (self.original - price)).sum(axis=(2, 3)).T

    def singles(self, q):
        sku, day, tier = np.nonzero(
            np.broadcast_to(self.legal[:, None, :], (*q.shape, len(TIERS)))
            & (np.arange(len(TIERS)) != q[..., None])
        )
        g, s = [], []
        for start in range(0, len(sku), 64):
            sl = slice(start, start + 64)
            trials = np.broadcast_to(q, (len(sku[sl]), *q.shape)).copy()
            trials[np.arange(len(trials)), sku[sl], day[sl]] = tier[sl]
            gi, si = self.evaluate(trials)
            g.append(gi)
            s.append(si)
        if not g:
            return sku, day, tier, np.zeros((0, len(SCENARIOS))), np.zeros((0, len(SCENARIOS)))
        return sku, day, tier, np.vstack(g), np.vstack(s)


def weekly_patterns(current, legal):
    choices = np.flatnonzero(legal)
    maximum = choices[-1]
    proposals = [current.copy()]
    for tier in choices:
        proposals.append(np.full(7, tier))
        for day in range(7):
            change = current.copy()
            change[day] = tier
            proposals.append(change)
    for tier in choices[:-1]:
        for split in (2, 3, 4, 5, 6):
            shallow = np.full(7, tier)
            shallow[:split] += 1
            proposals.append(shallow)
            proposals.append(shallow[::-1])
    for move_time_from in np.flatnonzero(current > 0):
        for move_time_to in np.flatnonzero(current < maximum):
            if move_time_from == move_time_to:
                continue
            change = current.copy()
            change[move_time_from] -= 1
            change[move_time_to] += 1
            proposals.append(change)
    return np.unique(proposals, axis=0)


def initialize(batch, start_variant):
    split = "开发自测包" if batch == "development" else "正式盲评包"
    data_dir = SNAPSHOT / "data" / "raw" / "O3_赢在黑五_资料包" / split
    model = PriceResponseModel.load(REVIEW / "artifacts" / "elasticity" / f"{batch}.json")
    dates, base = read_base(ARTIFACTS / "demand" / f"{batch}.csv", list(model.sku_id))
    path = SNAPSHOT / "artifacts" / f"{batch}-{start_variant}.csv"
    start = np.abs(read_discounts(path, list(model.sku_id), dates)[..., None] - TIERS_ARRAY).argmin(axis=2)
    by_sku = {sku.sku_id: sku for sku in read_skus(data_dir)}
    skus = [by_sku[sid] for sid in model.sku_id]
    price = np.array([[price_of(sku.orig_price, d) for d in TIERS] for sku in skus])
    legal = np.array([[margin_ok(sku, d) for d in TIERS] for sku in skus])
    stock = np.array([sku.promo_stock for sku in skus])
    x = np.stack([model.x_of(np.full(model.n, d)) for d in TIERS], axis=1)
    demand = np.stack([shifted_demand(base, volume, late) for _, volume, late, _ in SCENARIOS])
    groups = [
        Category(np.flatnonzero(model.sub == group), model, x, price, stock, legal, demand)
        for group in np.unique(model.sub)
    ]
    return model, dates, start, groups, read_constraints(data_dir)["subsidy_budget"]


def choose_rows(group, q, available, objective, penalty, sweep):
    my_gmv, my_cost = [a[0] for a in group.evaluate(q[None, ...])]
    for sku in sweep:
        candidates = weekly_patterns(q[sku], group.legal[sku])
        trials = np.broadcast_to(q, (len(candidates), *q.shape)).copy()
        trials[:, sku, :] = candidates
        g, s = group.evaluate(trials)
        scores = g @ objective - penalty * s[:, -1]
        if available is not None:
            scores = np.where(np.all(s <= available + 1e-6, axis=1), scores, -np.inf)
        best = scores.argmax()
        if scores[best] > my_gmv @ objective - penalty * my_cost[-1] + 1e-6:
            q[sku] = candidates[best]
            my_gmv, my_cost = g[best], s[best]
    return my_gmv, my_cost


def score_plan(groups, plan):
    values = [group.evaluate(plan[group.ids][None, ...]) for group in groups]
    return np.sum([x[0][0] for x in values], axis=0), np.sum([x[1][0] for x in values], axis=0)


def repair(groups, plan, budget, objective):
    total = score_plan(groups, plan)[1]
    cache = {}
    moves = 0
    while (total > budget + 1e-6).any():
        over = np.maximum(total - budget, 0).sum()
        best = None
        for i, group in enumerate(groups):
            if i not in cache:
                current = plan[group.ids]
                g, s = group.evaluate(current[None, ...])
                a, d, t, trial_g, trial_s = group.singles(current)
                cache[i] = (a, d, t, (trial_g - g) @ objective, trial_s - s)
            a, d, t, gain, change = cache[i]
            reduction = over - np.maximum(total + change - budget, 0).sum(axis=1)
            candidates = np.flatnonzero(reduction > 1e-6)
            if not candidates.size:
                continue
            efficiency = -gain[candidates] / reduction[candidates]
            k = candidates[efficiency.argmin()]
            rank = (-gain[k] / reduction[k], -reduction[k])
            if best is None or rank < best[0]:
                best = (rank, i, a[k], d[k], t[k], change[k])
        if best is None:
            raise RuntimeError("No move could repair the modeled budget.")
        _, group, local, day, tier, delta = best
        plan[groups[group].ids[local], day] = tier
        total += delta
        cache.pop(group)
        moves += 1
    return moves


def solve(groups, start, budget, penalty, mixture):
    plan = start.copy()
    anchor = score_plan(groups, start)[0]
    objective = np.asarray(OBJECTIVE[mixture]) * anchor[0] / anchor
    # Search by category with a budget cost per dollar, then enforce every scenario cap.
    for reverse in (False, True):
        for group in groups[::(-1 if reverse else 1)]:
            q = plan[group.ids]
            sweep = range(len(q) - 1, -1, -1) if reverse else range(len(q))
            choose_rows(group, q, None, objective, penalty, sweep)
            plan[group.ids] = q
    unfixed = score_plan(groups, plan)
    edits = repair(groups, plan, budget, objective)
    total_cost = score_plan(groups, plan)[1]
    for reverse in (False, True):
        for group in groups[::(-1 if reverse else 1)]:
            q = plan[group.ids]
            old_cost = group.evaluate(q[None, ...])[1][0]
            available = budget - total_cost + old_cost
            sweep = range(len(q) - 1, -1, -1) if reverse else range(len(q))
            _, cost = choose_rows(group, q, available, objective, 0, sweep)
            total_cost += cost - old_cost
            plan[group.ids] = q
    g, s = score_plan(groups, plan)
    assert np.all(s <= budget + 1e-4) and np.all(g >= 0)
    return plan, g, s, unfixed, edits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", choices=("development", "official"))
    parser.add_argument("label")
    parser.add_argument("--penalty", type=float, default=0.5)
    parser.add_argument("--objective", choices=OBJECTIVE, default="balanced")
    parser.add_argument("--reserve", type=float, default=4000.0)
    parser.add_argument("--start", default="verification-elastic20")
    args = parser.parse_args()
    model, dates, start, groups, nominal = initialize(args.batch, args.start)
    cap = nominal - args.reserve
    plan, revenue, subsidy, unfixed, repairs = solve(groups, start, cap, args.penalty, args.objective)
    name = HERE / f"{args.batch}-{args.label}"
    with name.with_suffix(".csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("sku_id", "date", "discount"))
        writer.writerows((sid, day, f"{TIERS[plan[i,t]]:.1f}") for i, sid in enumerate(model.sku_id) for t, day in enumerate(dates))
    summary = {
        "cap": cap,
        "options": vars(args),
        "rows_changed": int((plan != start).sum()),
        "repair_moves": repairs,
        "pre_repair_maximum_subsidy": round(float(unfixed[1].max()), 2),
        "scenarios": {
            scenario[0]: {"gmv": round(float(g), 2), "subsidy": round(float(s), 2)}
            for scenario, g, s in zip(SCENARIOS, revenue, subsidy)
        },
    }
    name.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
