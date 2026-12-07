"""Isolated O3 budget repair and stronger-late stress probe."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ARTIFACTS = Path(__file__).resolve().parents[1]
RUN = ARTIFACTS / "progress-0425c64"
PR = ARTIFACTS / "review-pr1"
sys.path.insert(0, str(PR / "scripts"))

from apply_elasticity import read_base, read_discounts
from o3.baseline import margin_ok, price_of
from o3.data import read_constraints, read_skus
from o3.elasticity import PriceResponseModel, TIERS

OUT = Path(__file__).resolve().parent
SCENARIOS = {
    "nominal": (1.0, 1.0, 1.0),
    "high": (1.3, 1.0, 1.0),
    "late": (1.0, 1.25, 1.0),
    "high_late_20": (1.3, 1.25, 1.2),
    "high_extra_late_20": (1.3, 1.5, 1.2),
    "high_extra_late_30": (1.3, 1.5, 1.3),
    "outer_35_late70_elastic30": (1.35, 1.70, 1.30),
}
GROUP_NAMES = list(SCENARIOS)
OBJECTIVE_WEIGHTS = np.array([0.40, 0.25, 0.10, 0.15, 0.10, 0.0, 0.0])


def inputs(batch):
    subdir = {"development": "开发自测包", "official": "正式盲评包"}[batch]
    root = RUN / "data/raw/O3_赢在黑五_资料包" / subdir
    model = PriceResponseModel.load(PR / "artifacts/elasticity" / f"{batch}.json")
    dates, base = read_base(ARTIFACTS / "demand" / f"{batch}.csv", list(model.sku_id))
    assert dates == read_constraints(root)["promo_dates"]
    source = RUN / "artifacts" / f"{batch}-verification-elastic20.csv"
    discounts = read_discounts(source, list(model.sku_id), dates)
    skus = {sku.sku_id: sku for sku in read_skus(root)}
    return model, dates, base, discounts, [skus[k] for k in model.sku_id], root


def reweight(base, traffic, late):
    weights = np.array([1, 1, 1, 1, 1, late, late])
    tilted = base * weights
    factor = np.divide(base.sum(1), tilted.sum(1), out=np.ones(len(base)), where=tilted.sum(1) > 0)
    return traffic * tilted * factor[:, None]


class Guard:
    def __init__(self, model, base, skus):
        tiers = np.array(TIERS)
        self.groups = [np.flatnonzero(model.sub == g) for g in np.unique(model.sub)]
        self.legals = np.array([[margin_ok(sku, d) for d in tiers] for sku in skus])
        price = np.array([[price_of(sku.orig_price, d) for d in tiers] for sku in skus])
        self.params = []
        x = np.stack([model.x_of(np.full(model.n, d)) for d in tiers], 1)
        orig = np.array([sku.orig_price for sku in skus])
        stock = np.array([sku.promo_stock for sku in skus])
        weight = model.wn / np.bincount(model.sub, model.wn)[model.sub]
        bases = np.stack([reweight(base, t, l) for t, l, _ in SCENARIOS.values()])
        factors = np.array([e for _, _, e in SCENARIOS.values()])
        for ix in self.groups:
            sub = model.sub[ix[0]]
            own = model.e[ix, None] * model.m[None, :]
            self.params.append((
                np.arange(len(ix))[None, :, None],
                x[ix],
                price[ix],
                orig[ix],
                weight[ix][None, :, None],
                model.beta_sub[sub],
                model.eta_sub[sub],
                factors[:, None, None, None] * own[None, None, :, :],
                bases[:, None, ix, :],
                stock[ix][None, None, :, None],
            ))

    def evaluate(self, group, q):
        rows, x_levels, price_levels, orig, weight, beta, eta, own, base, stock = self.params[group]
        x = x_levels[rows, q]
        den = np.sum(weight * np.exp(beta * x), axis=1, keepdims=True)
        group_x = np.sum(weight * x, axis=1, keepdims=True)
        potential = base * np.exp((beta + own) * x + eta * group_x) / den
        prior = np.cumsum(potential, axis=-1) - potential
        sales = np.minimum(potential, np.maximum(stock - prior, 0))
        price = price_levels[rows, q]
        gmv = np.sum(sales * price, axis=(2, 3))
        subsidy = np.sum(sales * (orig[None, :, None] - price), axis=(2, 3))
        return gmv.T, subsidy.T

    def totals(self, plan):
        gmv, spend = np.zeros(len(SCENARIOS)), np.zeros(len(SCENARIOS))
        for group, indices in enumerate(self.groups):
            gm, su = self.evaluate(group, plan[indices][None, :, :])
            gmv += gm[0]
            spend += su[0]
        return gmv, spend

    def probes(self, plan, group, reward_weights):
        ix = self.groups[group]
        current = plan[ix]
        check = np.broadcast_to(self.legals[ix, None], (len(ix), 7, len(TIERS)))
        first, day, value = np.nonzero(check & (np.arange(len(TIERS)) != current[:, :, None]))
        if len(first) == 0:
            return np.empty((0, 4), int), np.empty(0), np.empty((0, len(SCENARIOS)))
        gmv, subsidies = self.evaluate(group, current[None, :, :])
        changes = np.column_stack([np.full(len(first), group), first, day, value])
        gains, spends = [], []
        for start in range(0, len(first), 128):
            end = min(start + 128, len(first))
            trials = np.repeat(current[None, :, :], end - start, axis=0)
            trials[np.arange(end - start), first[start:end], day[start:end]] = value[start:end]
            next_gmv, next_spend = self.evaluate(group, trials)
            gains.append((next_gmv - gmv) @ reward_weights)
            spends.append(next_spend - subsidies)
        return changes, np.concatenate(gains), np.concatenate(spends)

    def apply(self, plan, change):
        group, sku, day, tier = change
        plan[self.groups[group][sku], day] = tier

    def plan(self, original, ceiling, steps, warm_start=None, outer_guard=False):
        plan = (original if warm_start is None else warm_start).copy()
        base_gmv, _ = self.totals(original)
        _, subsidies = self.totals(plan)
        reward = OBJECTIVE_WEIGHTS * base_gmv[0] / np.maximum(base_gmv, 1)
        guard = np.arange(len(SCENARIOS) if outer_guard else 5)
        cache = [self.probes(plan, k, reward) for k in range(len(self.groups))]
        total_changes = 0
        while (subsidies[guard] > ceiling + 1e-5).any():
            best = None
            previous_over = np.maximum(subsidies[guard] - ceiling, 0).sum()
            for changes, gains, spend in cache:
                remaining = np.maximum(subsidies[guard] + spend[:, guard] - ceiling, 0).sum(1)
                saved = previous_over - remaining
                eligible = saved > 1e-5
                rank = np.divide(gains, saved, out=np.full(len(gains), -np.inf), where=eligible)
                if eligible.any():
                    j = rank.argmax()
                    choice = (float(rank[j]), changes[j], spend[j])
                    if best is None or choice[0] > best[0]:
                        best = choice
            if best is None:
                raise RuntimeError("Could not reduce model subsidy to the requested budget")
            _, change, effect = best
            self.apply(plan, change)
            subsidies += effect
            cache[change[0]] = self.probes(plan, change[0], reward)
            total_changes += 1
        repaired = total_changes
        for _ in range(steps):
            best = None
            for changes, gains, spend in cache:
                eligible = np.all(subsidies[guard] + spend[:, guard] <= ceiling + 1e-5, axis=1) & (gains > 1e-6)
                if eligible.any():
                    j = np.where(eligible, gains, -np.inf).argmax()
                    choice = (float(gains[j]), changes[j], spend[j])
                    if best is None or choice[0] > best[0]:
                        best = choice
            if best is None:
                break
            _, change, effect = best
            self.apply(plan, change)
            subsidies += effect
            cache[change[0]] = self.probes(plan, change[0], reward)
            total_changes += 1
        actual_gmv, actual_spend = self.totals(plan)
        np.testing.assert_allclose(subsidies, actual_spend, atol=1e-5)
        assert (actual_spend[guard] <= ceiling + 1e-5).all()
        assert self.legals[np.arange(len(plan))[:, None], plan].all()
        return plan, repaired, total_changes, actual_gmv, actual_spend


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", choices=("development", "official"))
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--outer-guard", action="store_true")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--warm", action="store_true")
    start.add_argument("--resume-deep", action="store_true")
    args = parser.parse_args()
    model, dates, base, discount, skus, root = inputs(args.batch)
    tiers = np.array(TIERS)
    original = np.argmin(np.abs(discount[:, :, None] - tiers), axis=-1)
    np.testing.assert_array_equal(tiers[original], discount)
    guard = Guard(model, base, skus)
    gmv, spend = guard.totals(original)
    ceiling = float(read_constraints(root)["subsidy_budget"]) - 4_000
    print(args.batch, "reference", np.round(gmv, 2), np.round(spend, 2), flush=True)
    output = {
        "scenario_names": GROUP_NAMES,
        "ceiling": ceiling,
        "baseline": {"gmv": gmv.tolist(), "subsidy": spend.tolist()},
    }
    if args.warm or args.resume_deep:
        suffix = "-deep" if args.resume_deep else ""
        warmed = read_discounts(OUT / f"{args.batch}{suffix}-candidate.csv", list(model.sku_id), dates)
        warm = np.argmin(np.abs(warmed[:, :, None] - tiers), axis=-1)
    else:
        warm = None
    result, repaired, modifications, gmv, spend = guard.plan(original, ceiling, args.steps, warm, args.outer_guard)
    print(args.batch, "repair", repaired, "moves", modifications, np.round(gmv, 2), np.round(spend, 2), flush=True)
    output["guard"] = {
        "gmv": gmv.tolist(),
        "subsidy": spend.tolist(),
        "repair_moves": repaired,
        "moves": modifications,
        "changed_cells": int(np.count_nonzero(original != result)),
    }
    suffix = "-outer" if args.outer_guard else "-deeper" if args.resume_deep else "-deep" if args.warm else ""
    name = args.batch + suffix
    json_path = OUT / f"{name}-report.json"
    json_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    with (OUT / f"{name}-candidate.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sku_id", "date", "discount"])
        writer.writerows(
            (sku, day, f"{tiers[result[i, j]]:.1f}")
            for i, sku in enumerate(model.sku_id)
            for j, day in enumerate(dates)
        )


if __name__ == "__main__":
    main()
