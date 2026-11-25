"""Forecast unconstrained demand when every SKU is priced at list price."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, fields
from datetime import date
from pathlib import Path

import numpy as np

from .data import Sku, read_constraints, read_skus


DEMAND_VARIANTS = ("sales", "sales-pooled", "sales-heat", "sales-pooled-heat")


@dataclass(frozen=True)
class DemandEstimate:
    sku_id: str
    date: str
    mean: float
    lower: float
    upper: float


def validate_estimates(estimates: list[DemandEstimate]) -> None:
    """Validate the shared output contract."""
    for item in estimates:
        if not (0 <= item.lower <= item.mean <= item.upper and math.isfinite(item.upper)):
            raise ValueError(f"需求区间不合法：{item}")


@dataclass(frozen=True)
class DemandConfig:
    recent_days: int
    heat_half_life_days: float
    heat_shrinkage_units: float
    minimum_band_ratio: float
    promo_peak_scale: float
    variant: str = "sales"
    cart_heat_weight: float = 0.5
    category_price_weight: float = 0.0
    promo_curve_contrast: float = 1.0
    deep_discount_scale: float = 1.0

    @classmethod
    def load(cls, path: Path) -> DemandConfig:
        with path.open(encoding="utf-8") as handle:
            config = cls(**json.load(handle))
        weights = {"cart_heat_weight", "category_price_weight", "deep_discount_scale"}
        numeric = (getattr(config, field.name) for field in fields(config)
                   if field.name != "variant" and field.name not in weights)
        if not all(math.isfinite(value) and value > 0 for value in numeric):
            raise ValueError("需求配置参数必须为有限正数")
        if not isinstance(config.recent_days, int) or config.minimum_band_ratio >= 1:
            raise ValueError("recent_days 必须为正整数，minimum_band_ratio 必须小于 1")
        if not all(0 <= getattr(config, name) <= 1 for name in weights):
            raise ValueError("混合权重必须在 0 和 1 之间")
        if config.promo_curve_contrast > 1:
            raise ValueError("promo_curve_contrast 不能大于 1")
        if config.variant not in DEMAND_VARIANTS:
            raise ValueError("不支持的 variant")
        return config


@dataclass(frozen=True)
class History:
    skus: list[Sku]
    dates: tuple[date, ...]
    event: np.ndarray
    sales: np.ndarray
    stock: np.ndarray
    cart: np.ndarray
    impressions: np.ndarray
    uv: np.ndarray
    log_discount: np.ndarray
    price_test: np.ndarray

    def window(self, start: int, stop: int) -> History:
        span = slice(start, stop)
        return History(self.skus, self.dates[span], self.event[span],
                       self.sales[:, span], self.stock[:, span], self.cart[:, span],
                       self.impressions[:, span], self.uv[:, span], self.log_discount[:, span], self.price_test[:, span])


def read_history(data_dir: Path) -> History:
    skus = read_skus(data_dir)
    sku_index = {sku.sku_id: index for index, sku in enumerate(skus)}
    with (data_dir / "history.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    dates = tuple(sorted({date.fromisoformat(row["date"]) for row in rows}))
    day_index = {day.isoformat(): index for index, day in enumerate(dates)}
    shape = (len(skus), len(dates))
    sales = np.full(shape, -1.0)
    stock, cart, impressions, uv, discount = (np.empty(shape) for _ in range(5))
    tests = np.empty(shape, dtype=int)
    events = np.full(len(dates), "", dtype="<U7")
    for row in rows:
        i, t = sku_index[row["sku_id"]], day_index[row["date"]]
        event = row["site_event"]
        if sales[i, t] >= 0 or event not in {"regular", "warmup", "event"}:
            raise ValueError(f"重复记录或未知站点状态：{row['sku_id']} {row['date']}")
        if events[t] and events[t] != event:
            raise ValueError(f"同一天的站点状态不一致：{row['date']}")
        events[t] = event
        sales[i, t], stock[i, t] = int(row["sales"]), int(row["stock_available"])
        cart[i, t], impressions[i, t] = int(row["add_to_cart"]), int(row["impressions"])
        uv[i, t] = int(row["uv"])
        discount[i, t] = math.log(float(row["orig_price"]) / float(row["price"]))
        tests[i, t] = int(row["price_test"])
    if len(dates) < 14 or np.any(sales < 0) or np.any(sales > stock):
        raise ValueError("历史数据需要完整的 SKU × 日期面板、至少两周历史及合法销量")
    return History(skus, dates, events, sales, stock, cart, impressions, uv, discount, tests)


def price_features(
    log_discount: np.ndarray, groups: np.ndarray, weights: np.ndarray, deep_discount_scale: float = 1.0,
) -> np.ndarray:
    if deep_discount_scale != 1:
        # Change the slope past the 8-off tier while preserving continuity and list price.
        knot = -math.log1p(-0.2)
        log_discount = log_discount - (1 - deep_discount_scale) * np.maximum(log_discount - knot, 0)
    group_discount = np.empty_like(log_discount)
    for group in np.unique(groups):
        members = groups == group
        group_discount[members] = np.average(log_discount[members], axis=0, weights=weights[members])
    return np.stack((log_discount - group_discount, group_discount), axis=-1)


def two_way_rates(
    sales: np.ndarray, exposure: np.ndarray, mask: np.ndarray, iterations: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    exposure = exposure * mask
    totals = sales * mask
    by_sku, by_day = totals.sum(axis=1), totals.sum(axis=0)
    day = np.ones(sales.shape[1])
    for _ in range(iterations):
        sku = (by_sku + 0.5) / (np.einsum("ij,j->i", exposure, day) + 0.5)
        expected = np.einsum("ij,i->j", exposure, sku)
        day = (by_day + 0.5) / (expected + 0.5)
    return sku, day


def fit_price_offset(outcome: np.ndarray, features: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Pool randomized regular days to estimate a nuisance price adjustment."""
    coefficients = np.zeros(2)
    if not mask.any():
        return coefficients
    for _ in range(15):
        multiplier = np.exp(features @ coefficients)
        sku, day = two_way_rates(outcome, multiplier, mask)
        expected = sku[:, None] * day * multiplier * mask
        residual = outcome * mask - expected

        # Remove SKU and date components for a more stable Newton step.
        centered = features.copy()
        for _ in range(3):
            for axis in (1, 0):
                weights = expected[..., None]
                average = (weights * centered).sum(axis=axis, keepdims=True)
                centered -= average / np.maximum(weights.sum(axis=axis, keepdims=True), 1e-9)
        flat = centered.reshape(-1, 2)
        hessian = flat.T @ (flat * expected.reshape(-1, 1)) + np.eye(2)
        update = np.linalg.solve(hessian, flat.T @ residual.ravel())
        candidate = np.clip(coefficients + np.clip(update, -0.75, 0.75), 0.0, 5.0)
        if np.max(np.abs(candidate - coefficients)) < 1e-4:
            break
        coefficients = candidate
    return coefficients


def adjust_censoring(history: History) -> np.ndarray:
    """Use stock-available sales and approximate censored sales from the cart funnel."""
    observed = history.stock > history.sales
    censored = (history.stock > 0) & ~observed
    if not observed.any():
        raise ValueError("历史没有库存充足的销量记录")
    observed_sales = np.where(observed, history.sales, 0)
    observed_cart = np.where(observed, history.cart, 0)
    global_rate = observed_sales.sum() / max(observed_cart.sum(), 1)
    sku_rate = (observed_sales.sum(axis=1) + 100 * global_rate) / (observed_cart.sum(axis=1) + 100)
    phase_scale = np.ones(len(history.dates))
    for phase in np.unique(history.event):
        days = history.event == phase
        expected = (observed_cart[:, days] * sku_rate[:, None]).sum()
        if expected > 0:
            phase_scale[days] = observed_sales[:, days].sum() / expected
    demand = history.cart * np.clip(sku_rate[:, None] * phase_scale, 0, 1)
    return np.where(censored, np.maximum(history.stock, demand), history.sales)


def calendar_features(dates: tuple[date, ...], origin: date) -> np.ndarray:
    weekday = np.array([day.weekday() for day in dates])
    trend = np.array([(day - origin).days / 90 for day in dates])
    return np.column_stack((np.eye(7)[weekday], trend))


def event_ramp_power(events: np.ndarray, site_lift: np.ndarray, peak_day: int) -> float:
    """Infer how late demand accelerated within the event containing the peak."""
    opening = peak_day
    while opening > 0 and events[opening - 1] == "event":
        opening -= 1
    elapsed = peak_day - opening
    lift = site_lift[peak_day] - site_lift[opening]
    if elapsed < 2 or lift <= 0:
        return 1.0
    fraction = np.arange(1, elapsed) / elapsed
    observed = (site_lift[opening + 1:peak_day] - site_lift[opening]) / lift
    log_fraction = np.log(fraction)
    estimate = log_fraction @ np.log(np.clip(observed, 0.01, 0.99)) / (log_fraction @ log_fraction)
    return float(np.clip(estimate, 1, 4))


def cart_heat_estimate(
    history: History, config: DemandConfig, categories: np.ndarray, features: np.ndarray,
    recent: slice, time_weights: np.ndarray,
) -> np.ndarray:
    available = (history.stock > 0) & (history.uv > 0)
    # Fit conversion per visitor, adjusting for randomized price changes.
    relative_discount = features[..., 0] + features[..., 1]
    random = (history.price_test != 0) & (history.event == "regular") & available
    # A visitor is the exposure unit. Estimate the pooled cart price coefficient
    # with the observed visitor counts as the model offset.
    coefficient = 0.0
    for _ in range(8):
        exposure = history.uv * np.exp(relative_discount * coefficient)
        sku_rate, day_rate = two_way_rates(history.cart, exposure, random)
        expected = sku_rate[:, None] * day_rate * exposure
        residual = (history.cart - expected) * random
        price_centered = relative_discount - np.divide(
            (relative_discount * expected * random).sum(axis=1, keepdims=True),
            np.maximum((expected * random).sum(axis=1, keepdims=True), 1),
        )
        change = (price_centered * residual).sum() / max((price_centered**2 * expected * random).sum(), 1)
        coefficient = np.clip(coefficient + change, 0, 5)

    exposure = history.uv * np.exp(relative_discount * coefficient)
    sku_rate, _ = two_way_rates(history.cart, exposure, available)
    expected = sku_rate[:, None] * exposure
    for category in np.unique(categories):
        members = categories == category
        actual = (history.cart[members] * available[members]).sum(axis=0)
        totals = (expected[members] * available[members]).sum(axis=0)
        expected[members] *= (actual + 1) / (totals + 1)
    weights = time_weights * available[:, recent]
    prior = config.heat_shrinkage_units * 5
    source = (history.cart[:, recent] * weights).sum(axis=1)
    reference = (expected[:, recent] * weights).sum(axis=1)
    return np.clip(np.log((source + prior) / (reference + prior)), -0.7, 0.7)


@dataclass(frozen=True)
class DemandModel:
    history: History
    config: DemandConfig
    subcategories: np.ndarray
    weights: np.ndarray
    price_coefficients: np.ndarray
    categories: np.ndarray
    sku_rates: np.ndarray
    calendar_coefficients: np.ndarray
    phase_start: dict[str, np.ndarray]
    phase_peak: dict[str, np.ndarray]
    log_heat: np.ndarray
    band: float
    ramp_power: float
    local_price_coefficients: np.ndarray | None

    def history_price_multiplier(self, log_discount: np.ndarray) -> np.ndarray:
        features = price_features(log_discount, self.subcategories, self.weights, self.config.deep_discount_scale)
        return np.exp(price_linear_term(features, self.price_coefficients, self.local_price_coefficients))

    def forecast(self, dates: tuple[date, ...], phase: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        calendar = np.exp(calendar_features(dates, self.history.dates[0]) @ self.calendar_coefficients)
        horizon = np.array([(day - self.history.dates[-1]).days for day in dates])
        if np.any(horizon <= 0):
            raise ValueError("预测日期必须晚于训练历史")
        heat = np.exp(self.log_heat[:, None] * 2 ** (-horizon / self.config.heat_half_life_days))
        fraction = np.linspace(0, 1, len(dates))
        if phase in {"event", "promo"}:
            fraction **= self.ramp_power
        start = self.phase_start.get(phase, np.ones(calendar.shape[1]))
        peak = self.phase_peak.get(phase, start)
        if phase == "promo":
            peak = np.maximum(start, peak * self.config.promo_peak_scale)
        phase_multiplier = start + (peak - start) * fraction[:, None]
        if phase == "promo" and self.config.promo_curve_contrast < 1:
            # Short historical events can overstate day-to-day swings when stretched to a week.
            center = phase_multiplier.mean(axis=0)
            phase_multiplier = center + self.config.promo_curve_contrast * (phase_multiplier - center)
        mean = self.sku_rates[:, None] * (calendar * phase_multiplier)[:, self.categories].T * heat
        return mean, mean * (1 - self.band), mean * (1 + self.band)


def price_linear_term(
    features: np.ndarray, global_coefficients: np.ndarray, local_coefficients: np.ndarray | None,
) -> np.ndarray:
    if local_coefficients is None:
        return features @ global_coefficients
    return np.sum(features * local_coefficients[:, None, :], axis=-1)


def fit_demand(history: History, config: DemandConfig) -> DemandModel:
    cats = np.unique([sku.category for sku in history.skus], return_inverse=True)[1]
    subs = np.unique([(sku.category, sku.sub_category) for sku in history.skus],
                     axis=0, return_inverse=True)[1].ravel()
    regular = history.event == "regular"
    if regular.sum() < 14:
        raise ValueError("至少需要 14 天常规日历史才能拟合日历效应")
    weights = history.impressions[:, regular].mean(axis=1) + 1
    features = price_features(history.log_discount, subs, weights, config.deep_discount_scale)
    randomized = (history.price_test != 0) & regular
    price_samples = randomized & (history.stock > history.sales)
    coefficients = fit_price_offset(history.sales, features, price_samples)
    local_coefficients = None
    if config.category_price_weight:
        local_coefficients = np.empty((len(cats), 2))
        for cat in np.unique(cats):
            members = cats == cat
            fitted = fit_price_offset(history.sales[members], features[members], price_samples[members])
            weight = config.category_price_weight if price_samples[members].any() else 0.0
            local_coefficients[members] = coefficients + weight * (fitted - coefficients)
    price_multiplier = np.exp(price_linear_term(features, coefficients, local_coefficients))
    adjusted = adjust_censoring(history)
    available = history.stock > 0
    sku_rates, _ = two_way_rates(adjusted, price_multiplier, available)
    neutral = adjusted / price_multiplier
    exposure = sku_rates[:, None] * available

    group_level = np.array([
        ((neutral[cats == cat] * available[cats == cat]).sum(axis=0) + 1)
        / (exposure[cats == cat].sum(axis=0) + 1)
        for cat in np.unique(cats)
    ]).T
    calendar = calendar_features(history.dates, history.dates[0])
    calendar_coefficients, *_ = np.linalg.lstsq(
        calendar[regular], np.log(group_level[regular]), rcond=None,
    )
    regular_level = np.exp(calendar @ calendar_coefficients)
    normalized = group_level / regular_level
    starts, peaks = {}, {}
    ramp_power = 1.0
    for phase in ("event", "warmup"):
        days = np.flatnonzero(history.event == phase)
        if len(days):
            starts_of_runs = days[np.r_[True, np.diff(days) != 1]]
            starts[phase] = np.median(normalized[starts_of_runs], axis=0)
            if phase == "event":
                observed_site = (neutral * available).sum(axis=0)
                regular_site = (exposure * regular_level[:, cats].T).sum(axis=0)
                site_lift = (1 + observed_site) / (1 + regular_site)
                peak_day = days[np.argmax(site_lift[days])]
                peaks[phase] = normalized[peak_day]
                ramp_power = event_ramp_power(history.event, site_lift, peak_day)
            else:
                peaks[phase] = np.median(normalized[days[-3:]], axis=0)

    category_count = group_level.shape[1]
    starts["promo"] = np.maximum(1.0, starts.get("event", np.ones(category_count)))
    peaks["promo"] = np.maximum(starts["promo"], peaks.get("event", starts["promo"]))
    if "pooled" in config.variant:
        category_weights = np.bincount(cats, weights=sku_rates)
        for phase in ("event", "promo"):
            if phase in starts:
                for values in (starts[phase], peaks[phase]):
                    values[:] = 0.5 * values + 0.5 * np.average(values, weights=category_weights)

    recent = slice(-config.recent_days, None)
    age = np.array([(history.dates[-1] - day).days for day in history.dates[recent]])
    time_weights = 2.0 ** (-age / config.heat_half_life_days)
    expected = sku_rates[:, None] * group_level[:, cats].T
    observed_total = ((neutral[:, recent] * available[:, recent]) * time_weights).sum(axis=1)
    expected_total = ((expected[:, recent] * available[:, recent]) * time_weights).sum(axis=1)
    prior = config.heat_shrinkage_units
    heat = np.clip(np.log((observed_total + prior) / (expected_total + prior)), -0.7, 0.7)
    if "heat" in config.variant:
        cart_heat = cart_heat_estimate(history, config, cats, features, recent, time_weights)
        heat = (1 - config.cart_heat_weight) * heat + config.cart_heat_weight * cart_heat
    band = max(config.minimum_band_ratio, float(np.quantile(np.abs(normalized[regular] - 1), 0.9)))
    return DemandModel(history, config, subs, weights, coefficients, cats, sku_rates, calendar_coefficients,
                       starts, peaks, heat, min(band, 0.95), ramp_power, local_coefficients)


def forecast_batch(
    data_dir: Path, config: DemandConfig,
) -> tuple[DemandModel, tuple[date, ...], list[DemandEstimate]]:
    constraints = read_constraints(data_dir)
    promo_dates = tuple(date.fromisoformat(day) for day in constraints["promo_dates"])
    model = fit_demand(read_history(data_dir), config)
    mean, lower, upper = model.forecast(promo_dates, "promo")
    estimates = [
        DemandEstimate(sku.sku_id, day.isoformat(), float(mean[i, t]), float(lower[i, t]), float(upper[i, t]))
        for i, sku in enumerate(model.history.skus)
        for t, day in enumerate(promo_dates)
    ]
    validate_estimates(estimates)
    return model, promo_dates, estimates

