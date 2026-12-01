"""Causal price-response model fitted from the randomised price experiments.

The module is the task-2 counterpart of :mod:`o3.demand`:

* :func:`fit_elasticity` reads a competition batch and estimates the model;
* :class:`PriceResponseModel` is the numpy-only prediction object used by the
  task-3 optimiser (``.multiplier`` / ``.multiplier_matrix``);
* the fitted object can be saved to JSON and reloaded without the history.

Identification
--------------
``price_test == 1`` prices are randomised within SKU and day and are
independent of heat and stock.  With SKU and sub-category x day fixed effects
the own-price slope identifies ``beta_s + e_i * m_t``.
``price_test == 2`` discounts a whole sub-category for a week, so relative
prices inside the category do not move and the share term ``beta`` cancels;
the week-to-week contrast identifies ``e_i * m_t + eta_s``.
Combining both experiments identifies ``e_i`` up to the two public priors
``beta`` and ``eta`` (calibrated on the public development draw).
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from .data import Sku, read_constraints, read_skus


TIERS = (0.0, 0.1, 0.2, 0.3, 0.5)
SAT_FROM = 0.30
KNOT = math.log1p(-SAT_FROM)

# public development priors (see docs/elasticity_model.md)
BETA_PRIOR = 1.299
ETA_PRIOR = 0.233
SAT_PRIOR = 0.385
E_MEAN = 0.779
E_MIN, E_MAX = 0.02, 4.00
SAT_MIN, SAT_MAX = 0.10, 0.80
M_PROMO = (1.05, 1.10, 1.15, 1.25, 1.40, 1.65, 2.20)


@dataclass(frozen=True)
class PriceResponse:
    """One sku/date/discount multiplier (kept for the shared contract)."""

    sku_id: str
    date: str
    discount: float
    demand_multiplier: float


def validate_responses(responses: list[PriceResponse]) -> None:
    for item in responses:
        if item.discount not in TIERS:
            raise ValueError(f"非法折扣档：{item.discount}")
        if item.demand_multiplier < 0:
            raise ValueError(f"需求倍率不能为负：{item}")


@dataclass(frozen=True)
class ElasticityConfig:
    beta: float = BETA_PRIOR
    eta: float = ETA_PRIOR
    sat_prior: float = SAT_PRIOR
    sat_from: float = SAT_FROM
    e_mean: float = E_MEAN
    e_tau: float = 0.40
    use_test2: bool = True
    m: tuple[float, ...] = M_PROMO

    @classmethod
    def load(cls, path: str | Path) -> "ElasticityConfig":
        with Path(path).open(encoding="utf-8") as handle:
            raw = json.load(handle)
        config = cls(**raw)
        if not (0 < config.beta < 5 and 0 <= config.eta < 2):
            raise ValueError("beta 必须在 (0,5)，eta 必须在 [0,2)")
        if not (0 < config.sat_prior < 1 and 0 < config.sat_from < 0.8):
            raise ValueError("sat 参数不合法")
        if not (0 < config.e_mean < 5 and 0 < config.e_tau < 5):
            raise ValueError("e 先验不合法")
        if len(config.m) != 7 or any(value <= 0 for value in config.m):
            raise ValueError("m 必须是 7 个正数")
        return config


@dataclass(frozen=True)
class Batch:
    skus: tuple[Sku, ...]
    dates: tuple[date, ...]
    sales: np.ndarray
    stock: np.ndarray
    uv: np.ndarray
    impressions: np.ndarray
    cart: np.ndarray
    price: np.ndarray
    orig_price: np.ndarray
    price_test: np.ndarray
    event: np.ndarray
    sub: np.ndarray
    cat: np.ndarray
    sub_names: tuple[str, ...]
    cat_names: tuple[str, ...]
    log_discount: np.ndarray
    week: np.ndarray


def read_batch(data_dir: str | Path) -> Batch:
    """Read the immutable batch into dense ``sku x day`` arrays."""
    path = Path(data_dir).expanduser().resolve()
    skus = tuple(read_skus(path))
    read_constraints(path)
    sku_index = {sku.sku_id: i for i, sku in enumerate(skus)}

    with (path / "history.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    dates = tuple(sorted({date.fromisoformat(row["date"]) for row in rows}))
    if len(dates) < 14:
        raise ValueError("历史至少需要两周")
    day_index = {day: i for i, day in enumerate(dates)}
    shape = (len(skus), len(dates))
    sales = np.full(shape, -1, dtype=float)
    stock = np.empty(shape)
    uv = np.empty(shape)
    impressions = np.empty(shape)
    cart = np.empty(shape)
    price = np.empty(shape)
    orig_price = np.empty(shape)
    price_test = np.empty(shape, dtype=int)
    event = np.full(len(dates), "", dtype="<U7")

    for row in rows:
        i = sku_index[row["sku_id"]]
        t = day_index[date.fromisoformat(row["date"])]
        if sales[i, t] >= 0:
            raise ValueError(f"重复记录：{row['sku_id']} {row['date']}")
        if event[t] and event[t] != row["site_event"]:
            raise ValueError(f"同一天站点状态不一致：{row['date']}")
        event[t] = row["site_event"]
        sales[i, t] = float(row["sales"])
        stock[i, t] = float(row["stock_available"])
        uv[i, t] = float(row["uv"])
        impressions[i, t] = float(row["impressions"])
        cart[i, t] = float(row["add_to_cart"])
        price[i, t] = float(row["price"])
        orig_price[i, t] = float(row["orig_price"])
        price_test[i, t] = int(row["price_test"])
    if np.any(sales < 0):
        raise ValueError("历史不是完整的 SKU x 日期面板")

    sub_keys = sorted({(sku.category, sku.sub_category) for sku in skus})
    cat_names = tuple(sorted({sku.category for sku in skus}))
    sub_index = {key: i for i, key in enumerate(sub_keys)}
    cat_index = {name: i for i, name in enumerate(cat_names)}
    sub = np.array([sub_index[(sku.category, sku.sub_category)] for sku in skus], dtype=int)
    cat = np.array([cat_index[sku.category] for sku in skus], dtype=int)
    sub_names = tuple(key[1] for key in sub_keys)

    iso = [(day.isocalendar().year, day.isocalendar().week) for day in dates]
    week_lookup = {key: i for i, key in enumerate(sorted(set(iso)))}
    week = np.array([week_lookup[key] for key in iso], dtype=int)

    return Batch(
        skus=skus,
        dates=dates,
        sales=sales,
        stock=stock,
        uv=np.maximum(uv, 0),
        impressions=np.maximum(impressions, 0),
        cart=np.maximum(cart, 0),
        price=price,
        orig_price=orig_price,
        price_test=price_test,
        event=event,
        sub=sub,
        cat=cat,
        sub_names=sub_names,
        cat_names=cat_names,
        log_discount=np.log(price / orig_price),
        week=week,
    )


def sat_transform(ell: np.ndarray, sat: np.ndarray, sat_from: float = SAT_FROM) -> np.ndarray:
    """Map log(price/P0) to the saturated, non-negative response regressor."""
    knot = math.log1p(-sat_from)
    ell = np.asarray(ell, float)
    sat = np.asarray(sat, float)
    return -np.where(ell >= knot, ell, knot + sat * (ell - knot))


# ---------------------------------------------------------------------------
# Poisson fixed-effect machinery
# ---------------------------------------------------------------------------
def _init_fe(y: np.ndarray, g: np.ndarray, n: int) -> np.ndarray:
    return np.log(
        np.maximum(np.bincount(g, y, n), 1e-9) / np.maximum(np.bincount(g, None, n), 1e-9)
    )


def _ppml_slopes(
    y: np.ndarray,
    x: np.ndarray,
    si: np.ndarray,
    gi: np.ndarray,
    offset: np.ndarray,
    n_sku: int,
    n_group: int,
    mu_prior: np.ndarray,
    tau: float,
    maxit: int = 500,
) -> np.ndarray:
    alpha = _init_fe(y, si, n_sku)
    gamma = _init_fe(y, gi, n_group)
    e = np.asarray(mu_prior, float).copy()
    precision = 1.0 / max(tau, 1e-6) ** 2
    for _ in range(maxit):
        off = gamma[gi] + offset + e[si] * x
        alpha = np.log(
            np.maximum(np.bincount(si, y, n_sku), 1e-12)
            / np.maximum(np.bincount(si, np.exp(off), n_sku), 1e-12)
        )
        off = alpha[si] + offset + e[si] * x
        gamma = np.log(
            np.maximum(np.bincount(gi, y, n_group), 1e-12)
            / np.maximum(np.bincount(gi, np.exp(off), n_group), 1e-12)
        )
        off = alpha[si] + gamma[gi] + offset
        rate = np.exp(np.clip(off + e[si] * x, -30, 30))
        score = np.bincount(si, (y - rate) * x, n_sku) - precision * (e - mu_prior)
        info = np.bincount(si, rate * x * x, n_sku) + precision
        step = score / info
        e += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return np.clip(e, E_MIN, E_MAX)


def _ppml_common(
    y: np.ndarray, x: np.ndarray, si: np.ndarray, gi: np.ndarray, n_sku: int, n_group: int
) -> tuple[float, float]:
    alpha = _init_fe(y, si, n_sku)
    gamma = _init_fe(y, gi, n_group)
    beta = 0.0
    for _ in range(400):
        off = gamma[gi] + beta * x
        alpha = np.log(
            np.maximum(np.bincount(si, y, n_sku), 1e-12)
            / np.maximum(np.bincount(si, np.exp(off), n_sku), 1e-12)
        )
        off = alpha[si] + beta * x
        gamma = np.log(
            np.maximum(np.bincount(gi, y, n_group), 1e-12)
            / np.maximum(np.bincount(gi, np.exp(off), n_group), 1e-12)
        )
        rate = np.exp(np.clip(alpha[si] + gamma[gi] + beta * x, -30, 30))
        step = float(np.sum((y - rate) * x) / max(np.sum(rate * x * x), 1e-12))
        beta += step
        if abs(step) < 1e-11:
            break
    rate = np.exp(alpha[si] + gamma[gi] + beta * x)
    return float(beta), float(1.0 / math.sqrt(max(np.sum(rate * x * x), 1e-12)))


def _ppml_multi(
    y: np.ndarray, design: np.ndarray, si: np.ndarray, gi: np.ndarray, n_sku: int, n_group: int
) -> np.ndarray:
    alpha = _init_fe(y, si, n_sku)
    gamma = _init_fe(y, gi, n_group)
    beta = np.zeros(design.shape[1])
    for _ in range(400):
        off = gamma[gi] + design @ beta
        alpha = np.log(
            np.maximum(np.bincount(si, y, n_sku), 1e-12)
            / np.maximum(np.bincount(si, np.exp(off), n_sku), 1e-12)
        )
        off = alpha[si] + design @ beta
        gamma = np.log(
            np.maximum(np.bincount(gi, y, n_group), 1e-12)
            / np.maximum(np.bincount(gi, np.exp(off), n_group), 1e-12)
        )
        rate = np.exp(np.clip(alpha[si] + gamma[gi] + design @ beta, -30, 30))
        score = design.T @ (y - rate)
        hessian = (design * rate[:, None]).T @ design
        step = np.linalg.solve(hessian + 1e-8 * np.eye(len(beta)), score)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------
def _estimate_saturation(batch: Batch) -> tuple[float, np.ndarray]:
    mask = (batch.price_test == 1) & (batch.stock > batch.sales) & (batch.stock > 0)
    i, t = np.nonzero(mask)
    y = batch.sales[mask]
    ell = batch.log_discount[mask]
    hi = -np.maximum(ell, KNOT)
    lo = -(ell - np.maximum(ell, KNOT))
    gi = batch.sub[i] * len(batch.dates) + t
    n_group = int(gi.max()) + 1
    pooled = _ppml_multi(y, np.column_stack([hi, lo]), i, gi, len(batch.skus), n_group)
    sat_pooled = float(pooled[1] / pooled[0]) if pooled[0] > 1e-6 else SAT_PRIOR

    ci = batch.cat[i]
    n_cat = int(ci.max()) + 1
    design = np.zeros((len(y), 2 * n_cat))
    for c in range(n_cat):
        members = ci == c
        design[members, c] = hi[members]
        design[members, n_cat + c] = lo[members]
    per_cat = _ppml_multi(y, design, i, gi, len(batch.skus), n_group)
    sat_cat = np.where(
        per_cat[:n_cat] > 1e-6, per_cat[n_cat:] / np.maximum(per_cat[:n_cat], 1e-6), SAT_PRIOR
    )
    return sat_pooled, np.clip(sat_cat, SAT_MIN, SAT_MAX)


def _sku_features(batch: Batch) -> np.ndarray:
    regular = batch.event == "regular"
    mask = regular[None, :] & (batch.price_test == 0)
    units = (batch.sales * mask).sum(axis=1)
    visitors = (batch.uv * mask).sum(axis=1)
    conv = units / np.maximum(visitors, 1.0)
    imp = np.where(regular[None, :], batch.impressions, 0.0).sum(axis=1) / max(regular.sum(), 1)
    if np.median(imp) > 0:
        imp = np.where(imp > 0, imp, np.median(imp))

    skus = batch.skus
    margin = np.array([(sku.orig_price - sku.cost) / sku.orig_price for sku in skus])
    log_price = np.log(np.array([sku.orig_price for sku in skus]))
    numeric = []
    for values in (margin, log_price, conv, np.log1p(imp)):
        values = np.asarray(values, float)
        numeric.append((values - values.mean()) / (values.std() + 1e-9))
    n_cat = len(batch.cat_names)
    one_hot = np.eye(n_cat)[batch.cat][:, 1:] if n_cat > 1 else np.zeros((len(skus), 0))
    return np.column_stack([np.ones(len(skus)), one_hot] + [v[:, None] for v in numeric])


def _fit_prior_mean(design: np.ndarray, target: np.ndarray, ridge: float = 1.0) -> np.ndarray:
    normal = design.T @ design + ridge * np.eye(design.shape[1])
    normal[0, 0] -= ridge
    return design @ np.linalg.solve(normal, design.T @ target)


def _estimate_e(
    batch: Batch, x: np.ndarray, config: ElasticityConfig
) -> tuple[np.ndarray, dict[str, Any]]:
    n, T = len(batch.skus), len(batch.dates)
    regular = (
        (batch.price_test == 1)
        & (batch.stock > batch.sales)
        & (batch.stock > 0)
        & (batch.event == "regular")
    )
    test2 = (batch.price_test == 2) & (batch.stock > batch.sales) & (batch.stock > 0)
    i1, t1 = np.nonzero(regular)
    parts_y = [batch.sales[regular]]
    parts_x = [x[regular]]
    parts_i = [i1]
    parts_g = [batch.sub[i1] * T + t1]
    parts_off = [config.beta * x[regular]]
    n_group = int(batch.sub.max() + 1) * T
    if config.use_test2 and test2.any():
        i2, t2 = np.nonzero(test2)
        n_weeks = int(batch.week.max()) + 1
        parts_y.append(batch.sales[test2])
        parts_x.append(x[test2])
        parts_i.append(i2)
        parts_g.append(n_group + batch.sub[i2] * n_weeks + batch.week[t2])
        parts_off.append(config.eta * x[test2])
        n_group += int(batch.sub.max() + 1) * n_weeks

    y = np.concatenate(parts_y)
    xv = np.concatenate(parts_x)
    si = np.concatenate(parts_i)
    gi = np.concatenate(parts_g)
    offset = np.concatenate(parts_off)
    design = _sku_features(batch)

    first = _ppml_slopes(y, xv, si, gi, offset, n, n_group, np.full(n, config.e_mean), 1.2)
    mu = np.clip(_fit_prior_mean(design, first), E_MIN, E_MAX)
    e = _ppml_slopes(y, xv, si, gi, offset, n, n_group, mu, config.e_tau)

    y1, x1 = batch.sales[regular], x[regular]
    common, se = _ppml_common(y1, x1, i1, parts_g[0], n, int(parts_g[0].max()) + 1)
    weights = np.bincount(i1, y1 * x1 * x1, n)
    delta = 0.0
    if weights.sum() > 0 and math.isfinite(common):
        weighted = float(np.sum(weights * e) / weights.sum())
        delta = float(np.clip(common - config.beta - weighted, -0.35, 0.35))
        e = np.clip(e + delta, E_MIN, E_MAX)

    diagnostics = {
        "a_reg": float(common),
        "a_reg_se": float(se),
        "calibration_delta": delta,
        "e_mean": float(e.mean()),
        "e_sd": float(e.std()),
        "e_min": float(e.min()),
        "e_max": float(e.max()),
        "n_e_rows": int(len(y)),
    }
    return e, diagnostics


def _eta_from_test2(batch: Batch, e: np.ndarray) -> tuple[float, float]:
    mask = (batch.price_test == 2) & (batch.stock > batch.sales) & (batch.stock > 0)
    i, t = np.nonzero(mask)
    if len(i) < 200:
        return float("nan"), float("nan")
    n_weeks = int(batch.week.max()) + 1
    n_sub = int(batch.sub.max()) + 1
    key = batch.sub[i] * n_weeks + batch.week[t]
    size = n_sub * n_weeks
    count = np.bincount(key, minlength=size)
    mean_x = np.bincount(key, -batch.log_discount[mask], minlength=size) / np.maximum(count, 1)
    mean_sales = np.bincount(key, batch.sales[mask], minlength=size) / np.maximum(count, 1)
    log_sales = np.log(np.maximum(mean_sales, 1e-9))
    slopes, weights = [], []
    for sub in range(n_sub):
        cells = np.arange(sub * n_weeks, (sub + 1) * n_weeks)
        cells = cells[count[cells] > 0]
        treated = cells[mean_x[cells] > 0.15]
        control = cells[mean_x[cells] < 0.05]
        if len(treated) and len(control):
            dx = float(mean_x[treated].mean() - mean_x[control].mean())
            if dx > 0.05:
                slopes.append(float((log_sales[treated].mean() - log_sales[control].mean()) / dx))
                weights.append(float(count[treated].sum() + count[control].sum()))
    if not slopes:
        return float("nan"), float("nan")
    total = float(np.average(slopes, weights=weights))
    return total - float(np.mean(e)), float(np.std(slopes) / math.sqrt(len(slopes)))


def _category_weights(batch: Batch) -> np.ndarray:
    regular = batch.event == "regular"
    imp = np.where(regular[None, :], batch.impressions, 0.0).sum(axis=1) / max(regular.sum(), 1)
    positive = imp[imp > 0]
    if positive.size:
        imp = np.where(imp > 0, imp, np.median(positive))
    total = np.bincount(batch.sub, imp)
    return imp / np.maximum(total[batch.sub], 1e-9)


# ---------------------------------------------------------------------------
# Prediction object
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PriceResponseModel:
    sku_id: tuple[str, ...]
    sub: np.ndarray
    cat: np.ndarray
    P0: np.ndarray
    cost: np.ndarray
    e: np.ndarray
    beta_sub: np.ndarray
    eta_sub: np.ndarray
    sat_cat: np.ndarray
    wn: np.ndarray
    m: np.ndarray
    sub_names: tuple[str, ...] = ()
    cat_names: tuple[str, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.sku_id)

    def x_of(self, discounts: np.ndarray) -> np.ndarray:
        d = np.asarray(discounts, float)
        P0 = self.P0[:, None] if d.ndim == 2 else self.P0
        price = np.round(P0 * (1.0 - d) + 1e-9, 2)
        ell = np.log(np.maximum(price, 0.01) / P0)
        sat = self.sat_cat[self.cat]
        if d.ndim == 2:
            sat = sat[:, None]
        return -np.where(ell >= KNOT, ell, KNOT + sat * (ell - KNOT))

    def multiplier(self, discounts: np.ndarray, day: int = 0) -> np.ndarray:
        d = np.asarray(discounts, float)
        if d.shape != (self.n,):
            raise ValueError(f"需要 {self.n} 个折扣，实际为 {d.shape}")
        x = self.x_of(d)
        beta = self.beta_sub[self.sub]
        eta = self.eta_sub[self.sub]
        weight = self.wn / np.bincount(self.sub, self.wn)[self.sub]
        denominator = np.bincount(
            self.sub, weight * np.exp(beta * x), minlength=int(self.sub.max()) + 1
        )
        group_x = np.bincount(
            self.sub, weight * x, minlength=int(self.sub.max()) + 1
        )
        log_m = (
            (beta + self.e * float(self.m[day])) * x
            - np.log(denominator[self.sub])
            + eta * group_x[self.sub]
        )
        return np.exp(log_m)

    def multiplier_matrix(self, discounts: np.ndarray) -> np.ndarray:
        q = np.asarray(discounts, float)
        if q.shape != (self.n, 7):
            raise ValueError(f"需要 {(self.n, 7)} 的折扣矩阵，实际为 {q.shape}")
        return np.column_stack([self.multiplier(q[:, t], t) for t in range(7)])

    def tier_table(self) -> np.ndarray:
        """(n_sku, 7, 5) multiplier with every other SKU at list price."""
        weight = self.wn / np.bincount(self.sub, self.wn)[self.sub]
        beta = self.beta_sub[self.sub]
        eta = self.eta_sub[self.sub]
        out = np.empty((self.n, 7, len(TIERS)))
        for t in range(7):
            for k, discount in enumerate(TIERS):
                x = self.x_of(np.full(self.n, discount))
                denominator = 1.0 + weight * (np.exp(beta * x) - 1.0)
                log_m = (
                    (beta + self.e * float(self.m[t])) * x
                    - np.log(denominator)
                    + eta * weight * x
                )
                out[:, t, k] = np.exp(log_m)
        return out

    def exp_sales(self, base_demand: np.ndarray, discounts: np.ndarray) -> np.ndarray:
        base = np.asarray(base_demand, float)
        if base.shape != (self.n, 7):
            raise ValueError(f"base_demand 需要 {(self.n, 7)}，实际为 {base.shape}")
        return base * self.multiplier_matrix(discounts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "o3-elasticity-v1",
            "sku_id": list(self.sku_id),
            "sub": self.sub.tolist(),
            "cat": self.cat.tolist(),
            "P0": self.P0.tolist(),
            "cost": self.cost.tolist(),
            "e": self.e.tolist(),
            "beta_sub": self.beta_sub.tolist(),
            "eta_sub": self.eta_sub.tolist(),
            "sat_cat": self.sat_cat.tolist(),
            "wn": self.wn.tolist(),
            "m": self.m.tolist(),
            "sub_names": list(self.sub_names),
            "cat_names": list(self.cat_names),
            "diagnostics": self.diagnostics,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=1, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PriceResponseModel":
        return cls(
            sku_id=tuple(raw["sku_id"]),
            sub=np.asarray(raw["sub"], int),
            cat=np.asarray(raw["cat"], int),
            P0=np.asarray(raw["P0"], float),
            cost=np.asarray(raw["cost"], float),
            e=np.asarray(raw["e"], float),
            beta_sub=np.asarray(raw["beta_sub"], float),
            eta_sub=np.asarray(raw["eta_sub"], float),
            sat_cat=np.asarray(raw["sat_cat"], float),
            wn=np.asarray(raw["wn"], float),
            m=np.asarray(raw["m"], float),
            sub_names=tuple(raw.get("sub_names", ())),
            cat_names=tuple(raw.get("cat_names", ())),
            diagnostics=raw.get("diagnostics", {}),
        )

    @classmethod
    def load(cls, path: str | Path) -> "PriceResponseModel":
        with Path(path).open(encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


def fit_elasticity(
    data_dir: str | Path, config: ElasticityConfig | None = None, *, verbose: bool = False
) -> PriceResponseModel:
    """Fit the full model on one competition batch."""
    config = config or ElasticityConfig()
    batch = read_batch(data_dir)

    sat_pooled, sat_cat_raw = _estimate_saturation(batch)
    sat_cat = np.clip(
        0.75 * config.sat_prior + 0.25 * np.clip(sat_cat_raw / 0.84, SAT_MIN, SAT_MAX),
        SAT_MIN,
        SAT_MAX,
    )
    x = sat_transform(batch.log_discount, sat_cat[batch.cat][:, None], config.sat_from)

    e, diagnostics = _estimate_e(batch, x, config)
    eta_hat, eta_se = _eta_from_test2(batch, e) if config.use_test2 else (float("nan"), float("nan"))
    wn = _category_weights(batch)

    diagnostics.update(
        sat_pooled=sat_pooled,
        sat_cat_raw=[float(value) for value in sat_cat_raw],
        sat_cat_used=[float(value) for value in sat_cat],
        eta_hat=eta_hat if math.isfinite(eta_hat) else None,
        eta_se=eta_se if math.isfinite(eta_se) else None,
        beta_used=config.beta,
        eta_used=config.eta,
    )
    if verbose:
        print(
            f"e mean={e.mean():.3f} sd={e.std():.3f} | a_reg={diagnostics['a_reg']:.3f} "
            f"| eta_hat={eta_hat:.3f} | sat={sat_cat.mean():.3f}"
        )

    return PriceResponseModel(
        sku_id=tuple(sku.sku_id for sku in batch.skus),
        sub=batch.sub,
        cat=batch.cat,
        P0=np.array([sku.orig_price for sku in batch.skus], float),
        cost=np.array([sku.cost for sku in batch.skus], float),
        e=e,
        beta_sub=np.full(int(batch.sub.max()) + 1, config.beta),
        eta_sub=np.full(int(batch.sub.max()) + 1, config.eta),
        sat_cat=sat_cat,
        wn=wn,
        m=np.asarray(config.m, float),
        sub_names=batch.sub_names,
        cat_names=batch.cat_names,
        diagnostics=diagnostics,
    )
