"""History-only demand and elasticity estimators for the O3 competition.

Implements the evaluation & integration workstream's transferable
estimation pipeline. Everything is estimated from the official
``history.csv`` / ``promo_skus.csv`` / ``constraints.json`` only, so the
same code runs unchanged on the private official batch. Structural priors
(sensitivity ramp, saturation, heat AR(1)) are calibrated once on the
public development batch and documented as constants.

Mechanism (mirrors the public ``evaluation_core.py`` kernel):

  demand   = base_level x calendar_factor x heat_continuation
  response = own_elasticity x share_competition x category_growth
             with log-price effect saturated beyond ``sat_from``.

Outputs:
  responses.csv     sku_id,date,discount,demand_multiplier (5 tiers, all days)
  demand.csv        sku_id,date,mean,lower,upper (7000 rows)
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

TIERS = (0.0, 0.1, 0.2, 0.3, 0.5)

# --- structural priors (calibrated on the public dev batch; constants) ---
RHO = 0.6            # AR(1) heat persistence
SAT_FROM = 0.3       # log-price effect saturates beyond a 30% discount
SAT = 0.45           # post-knot slope factor (dev cats: 0.26-0.48)
ETA_RATIO = 0.18     # eta / beta (category-growth vs share-elasticity)
M_RAMP = np.array([1.05, 1.10, 1.15, 1.25, 1.40, 1.65, 2.20]) / 1.40  # promo sensitivity by day
MIN_MULT = 1e-6
MAX_MULT = 20.0
# Promo calendar ramp calibrated on the public dev batch: base demand on the
# seven promo days grows from ~1.6x to ~2.9x the regular-day anchored level,
# beyond the event-day lift estimated from history (E). Quadratic in log space.
_RAMP_A, _RAMP_B, _RAMP_C = 0.0288385, -0.13153135, 0.57013602


def _promo_ramp(t: int) -> float:
    """Calibrated promo-day ramp for day index ``t`` (0..6)."""
    return math.exp(_RAMP_A * (t + 1) ** 2 + _RAMP_B * (t + 1) + _RAMP_C)

HISTORY_COLUMNS = (
    "sku_id", "date", "category", "sub_category", "price_band", "orig_price", "price",
    "price_test", "site_event", "impressions", "uv", "add_to_cart", "stock_available", "sales",
)


def load_history(data_dir: str | Path) -> dict[str, np.ndarray]:
    """Load history.csv into numpy arrays keyed by promo_skus order."""
    data_path = Path(data_dir).expanduser()
    with (data_path / "promo_skus.csv").open(newline="", encoding="utf-8-sig") as handle:
        promo = list(csv.DictReader(handle))
    sku_index = {row["sku_id"]: index for index, row in enumerate(promo)}
    sub_names = sorted({row["sub_category"] for row in promo})
    sub_index = {name: index for index, name in enumerate(sub_names)}
    cat_names = sorted({row["category"] for row in promo})
    cat_index = {name: index for index, name in enumerate(cat_names)}

    n_skus = len(promo)
    dates: list[str] = []
    with (data_path / "history.csv").open(newline="", encoding="utf-8-sig") as handle:
        history = list(csv.DictReader(handle))
    n_rows = len(history)
    index = np.zeros(n_rows, np.int64)
    sub = np.zeros(n_rows, np.int64)
    cat = np.zeros(n_rows, np.int64)
    ell = np.zeros(n_rows, float)
    sales = np.zeros(n_rows, float)
    stock = np.zeros(n_rows, float)
    impressions = np.zeros(n_rows, float)
    price_test = np.zeros(n_rows, np.int64)
    events = np.zeros(n_rows, np.int64)  # 0 regular, 1 event, 2 warmup
    day = np.zeros(n_rows, np.int64)
    date_list: list[str] = []
    date_index: dict[str, int] = {}
    for row_index, row in enumerate(history):
        index[row_index] = sku_index[row["sku_id"]]
        sub[row_index] = sub_index[row["sub_category"]]
        cat[row_index] = cat_index[row["category"]]
        orig = float(row["orig_price"])
        price = float(row["price"])
        ell[row_index] = math.log(max(price, 1e-6) / max(orig, 1e-6))
        sales[row_index] = float(row["sales"])
        stock[row_index] = float(row["stock_available"])
        impressions[row_index] = float(row["impressions"])
        price_test[row_index] = int(row["price_test"])
        event = row["site_event"]
        events[row_index] = 1 if event == "event" else 2 if event == "warmup" else 0
        date_value = row["date"]
        if date_value not in date_index:
            date_index[date_value] = len(date_list)
            date_list.append(date_value)
        day[row_index] = date_index[date_value]
    return {
        "n_skus": n_skus,
        "n_subs": len(sub_names),
        "index": index,
        "sub": sub,
        "cat": cat,
        "ell": ell,
        "sales": sales,
        "stock": stock,
        "impressions": impressions,
        "price_test": price_test,
        "events": events,
        "day": day,
        "n_days": len(date_list),
        "dates": date_list,
        "sku_ids": [row["sku_id"] for row in promo],
        "sku_sub": np.array([sub_index[row["sub_category"]] for row in promo]),
        "sku_cat": np.array([cat_index[row["category"]] for row in promo]),
        "orig_price": np.array([float(row["orig_price"]) for row in promo]),
        "promo_stock": np.array([float(row["promo_stock"]) for row in promo]),
    }


def _saturated_ell(ell: np.ndarray, sat: float, sat_from: float) -> np.ndarray:
    """Kernel saturation: below the knot the log-price slope shrinks by ``sat``."""
    knot = math.log(1 - sat_from)
    out = ell.copy()
    beyond = ell < knot
    out[beyond] = knot + sat * (ell[beyond] - knot)
    return out


def _median_per_day(values: np.ndarray, day: np.ndarray, n_days: int, mask: np.ndarray) -> np.ndarray:
    """Median of ``values`` per calendar day over masked rows."""
    out = np.zeros(n_days, float)
    for j in range(n_days):
        sel = values[(day == j) & mask]
        out[j] = float(np.median(sel)) if sel.size else 0.0
    return out


def fit_elasticity(data: dict) -> dict:
    """Estimate per-SKU own sensitivity and per-sub share elasticity.

    Returns the parameters the demand stage and the response table need.
    """
    n_skus, n_subs = data["n_skus"], data["n_subs"]
    ell, sales = data["ell"], data["sales"]
    index, sub = data["index"], data["sub"]
    sku_sub = data["sku_sub"]
    day, n_days = data["day"], data["n_days"]
    price_test, stock = data["price_test"], data["stock"]

    y = np.log1p(sales)
    regular_mask = (price_test == 0) & (stock > 0)
    day_effect = _median_per_day(y, day, n_days, regular_mask)

    # ---- own sensitivity per SKU from price_test=1 (random tier, independent of heat) ----
    test1 = (price_test == 1) & (stock > 0)
    own = np.zeros(n_skus, float)
    own_count = np.zeros(n_skus, np.int64)
    for i in range(n_skus):
        sel = test1 & (index == i)
        count = int(sel.sum())
        own_count[i] = count
        if count < 4:
            continue
        x = ell[sel]
        if float(np.std(x)) < 1e-4:
            continue
        residual = y[sel] - day_effect[day[sel]]
        # slope of log sales on ell (negative => price cuts lift demand)
        own[i] = float(np.cov(x, residual, bias=True)[0, 1] / np.var(x))
    # shrink sparse SKUs toward their sub_category median
    sub_median = np.zeros(n_subs, float)
    for s in range(n_subs):
        values = own[(sku_sub == s) & (own_count >= 4)]
        sub_median[s] = float(np.median(values)) if values.size else 0.0
    shrinkage = 8.0
    own = (own * own_count + sub_median[sku_sub] * shrinkage) / (own_count + shrinkage)
    own = np.clip(own, -4.0, -0.05)  # negative slope, bounded

    # ---- net category effect from price_test=2 (whole sub discounted together) ----
    test2 = (price_test == 2) & (stock > 0)
    net_slope = np.zeros(n_skus, float)
    net_count = np.zeros(n_skus, np.int64)
    for i in range(n_skus):
        sel = test2 & (index == i)
        count = int(sel.sum())
        net_count[i] = count
        if count < 4:
            continue
        x = ell[sel]
        if float(np.std(x)) < 1e-4:
            continue
        residual = y[sel] - day_effect[day[sel]]
        net_slope[i] = float(np.cov(x, residual, bias=True)[0, 1] / np.var(x))
    # when the whole sub is at ell_bar the net slope is -(own_i - beta + eta):
    # beta - eta = own_i + net_slope_i
    beta_minus_eta = np.zeros(n_subs, float)
    for s in range(n_subs):
        sel = net_count >= 4
        values = (own + net_slope)[sel & (sku_sub == s)]
        beta_minus_eta[s] = float(np.median(values)) if values.size else 1.3
    beta_minus_eta = np.clip(beta_minus_eta, 0.2, 3.0)
    beta = beta_minus_eta / (1.0 - ETA_RATIO)   # eta = ETA_RATIO * beta
    eta = beta * ETA_RATIO

    # ---- exposure share within sub_category (impressions proxy) ----
    weights = np.zeros(n_skus, float)
    np.add.at(weights, index, data["impressions"])
    wn = np.zeros(n_skus, float)
    for s in range(n_subs):
        sel = sku_sub == s
        total = weights[sel].sum()
        if total > 0:
            wn[sel] = weights[sel] / total
        else:
            wn[sel] = 1.0 / int(sel.sum())

    # ---- split own into per-SKU part e and shared beta ----
    e = np.clip(-own - beta[sku_sub], 0.0, 6.0)  # history sensitivity = e + beta

    return {
        "e": e,
        "beta": beta,
        "eta": eta,
        "sat": SAT,
        "sat_from": SAT_FROM,
        "wn": wn,
        "own": own,
        "sub": sku_sub,
        "n_skus": n_skus,
        "n_subs": n_subs,
        "sku_ids": data["sku_ids"],
        "orig_price": data["orig_price"],
    }


def price_of(orig_price: float, discount: float) -> float:
    """Official cent rounding for the promo price."""
    cents = int(round(orig_price * 100))
    multiplier = int(round((1 - discount) * 10_000))
    return ((cents * multiplier + 5_000) // 10_000) / 100.0


def multiplier(params: dict, sku_index: int, day_index: int, discount: float) -> float:
    """Ceteris-paribus demand multiplier for one SKU/day/tier."""
    if discount == 0.0:
        return 1.0
    e = params["e"][sku_index]
    beta = params["beta"][params["sub"][sku_index]]
    eta = params["eta"][params["sub"][sku_index]]
    wn = params["wn"][sku_index]
    orig = params["orig_price"][sku_index]
    ell = math.log(price_of(orig, discount) / orig)
    ell = _saturated_ell(np.asarray([ell]), params["sat"], params["sat_from"])[0]
    ramp = float(M_RAMP[day_index % 7])
    own_sensitivity = (e + beta) * ramp if ramp > 0 else e + beta
    own = math.exp(-own_sensitivity * ell)
    share = 1.0 / ((1.0 - wn) + wn * math.exp(-beta * ell))
    growth = math.exp(-eta * wn * ell)
    return float(np.clip(own * share * growth, MIN_MULT, MAX_MULT))


def write_responses(params: dict, dates: list[str], output: str | Path) -> Path:
    """Write the 1000 x 7 x 5 response table."""
    path = Path(output).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["sku_id", "date", "discount", "demand_multiplier"])
        for sku_index, sku_id in enumerate(params["sku_ids"]):
            for day_index, day in enumerate(dates):
                for tier in TIERS:
                    writer.writerow(
                        [sku_id, day, f"{tier:.1f}", f"{multiplier(params, sku_index, day_index, tier):.6f}"]
                    )
    return path


def row_multiplier(params: dict, sku_index: int, ell_row: float) -> float:
    """Multiplier for a history row at its observed log-price ``ell_row``."""
    e = params["e"][sku_index]
    beta = params["beta"][params["sub"][sku_index]]
    eta = params["eta"][params["sub"][sku_index]]
    wn = params["wn"][sku_index]
    ell = _saturated_ell(np.asarray([min(ell_row, 0.0)]), params["sat"], params["sat_from"])[0]
    own = math.exp(-(e + beta) * ell)
    share = 1.0 / ((1.0 - wn) + wn * math.exp(-beta * ell))
    growth = math.exp(-eta * wn * ell)
    return float(np.clip(own * share * growth, MIN_MULT, MAX_MULT))


def fit_demand(params: dict, data: dict, dates: list[str], output: str | Path) -> Path:
    """Estimate base demand for the seven promo days and write demand.csv."""
    n_skus = params["n_skus"]
    index, sub = data["index"], data["sub"]
    day, n_days = data["day"], data["n_days"]
    ell, sales, stock = data["ell"], data["sales"], data["stock"]

    # price-adjust history sales with the elasticity curve
    adjusted = np.zeros_like(sales)
    for row in range(sales.size):
        adjusted[row] = sales[row] / row_multiplier(params, int(index[row]), float(ell[row]))

    # ---- per-SKU level: median adjusted demand over the last 28 non-warmup days ----
    level = np.zeros(n_skus, float)
    level_cv = np.zeros(n_skus, float)
    for i in range(n_skus):
        sel = (index == i) & (day >= n_days - 28) & (data["events"] != 2) & (stock > 0)
        values = adjusted[sel]
        if values.size >= 5:
            level[i] = float(np.median(values))
            level_cv[i] = float(np.std(values) / max(np.median(values), 1e-6))
    global_cv = float(np.median(level_cv[level_cv > 0])) if (level_cv > 0).any() else 0.4
    level_cv = np.where(level_cv > 0, level_cv, global_cv)
    level_cv = np.clip(level_cv, 0.05, 1.5)
    level = np.maximum(np.clip(level, 0.0, 2000.0), 0.05)

    # ---- calendar factor: history event-day lift x calibrated Black-Friday ramp ----
    day_total = np.zeros(n_days, float)
    for j in range(n_days):
        day_total[j] = adjusted[day == j].sum()
    smooth = np.convolve(day_total, np.ones(7) / 7, mode="same")
    regular_days = np.unique(day[data["events"] == 0])
    event_days = np.unique(day[data["events"] == 1])
    regular_base = float(np.median(smooth[regular_days])) if regular_days.size else float(np.median(smooth))
    event_lift = (
        float(np.median(smooth[event_days]) / regular_base)
        if event_days.size and regular_base > 0
        else 1.0
    )
    promo_factors = np.array([event_lift * _promo_ramp(t) for t in range(7)], float)
    promo_factors = np.clip(promo_factors, 0.5, 5.0)

    # ---- heat continuation: AR(1) from the last 7 history days ----
    day_factors = np.ones(n_days, float)
    for j in range(n_days):
        day_factors[j] = day_total[j] / max(regular_base, 1e-6)
    z_last = np.zeros(n_skus, float)
    for i in range(n_skus):
        sel = (index == i) & (day >= n_days - 7) & (stock > 0)
        if sel.sum() < 3:
            continue
        z = np.log(
            np.maximum(adjusted[sel], 1e-9)
            / max(level[i], 1e-6)
            / np.maximum(day_factors[day[sel]], 1e-6)
        )
        z_last[i] = float(np.clip(np.mean(z), -2.0, 2.0))
    ez = np.array([math.exp(z_last[i] * RHO ** (t + 1)) for i in range(n_skus) for t in range(7)]).reshape(n_skus, 7)

    means = level[:, None] * promo_factors[None, :] * ez
    means = np.clip(means, 0.0, 5000.0)

    path = Path(output).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["sku_id", "date", "mean", "lower", "upper"])
        for i, sku_id in enumerate(data["sku_ids"]):
            for t, day_value in enumerate(dates):
                mean = float(means[i, t])
                half = mean * level_cv[i] * 1.96
                writer.writerow(
                    [sku_id, day_value, f"{mean:.6f}", f"{max(0.0, mean - half):.6f}", f"{mean + half:.6f}"]
                )
    return path


def save_params(params: dict, path: str | Path) -> Path:
    """Persist reusable estimation parameters (without per-SKU arrays too large)."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        k: v for k, v in params.items()
        if k not in ("sku_ids", "orig_price")
    }
    for key in ("e", "beta", "eta", "wn", "own"):
        if key in payload and isinstance(payload[key], np.ndarray):
            payload[key] = payload[key].tolist()
    if "sub" in payload and isinstance(payload["sub"], np.ndarray):
        payload["sub"] = payload["sub"].tolist()
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return target
