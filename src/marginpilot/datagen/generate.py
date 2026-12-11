"""Synthetic weekly tyre sales with planted scenarios that act as ground truth for tests and evaluation.

GT-1  EU-West Passenger, 2025-Q3 vs 2024-Q3: demand shifts to budget tier and material cost rises 8%.
GT-2  BRL loses 20% against EUR during 2025-Q2 while Brazil volume grows.
GT-3  15 pricing errors in 2026 (net price x10 or discount above 60%).
GT-4  Data-quality defects: duplicate loads, a missing UK week, NULL costs, stale FX rates.
GT-6  Known price elasticity per brand tier.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEED = 7
START = pd.Timestamp("2023-01-02")
N_WEEKS = 205  # last week starts 2026-11-30
FUTURE_WEEKS = 12  # promo calendar horizon beyond the sales history

REGIONS = pd.DataFrame(
    [
        # region_id, name, currency, size, price_level, growth, winter_market
        ("EU-W", "EU-West", "EUR", 1.00, 1.00, 0.00, True),
        ("EU-N", "EU-North", "SEK", 0.40, 1.05, 0.01, True),
        ("UK", "United Kingdom", "GBP", 0.50, 1.00, -0.01, True),
        ("NA", "North America", "USD", 1.20, 0.95, 0.02, True),
        ("IN", "India", "INR", 0.80, 0.60, 0.08, False),
        ("BR", "Brazil", "BRL", 0.50, 0.75, 0.03, False),
    ],
    columns=["region_id", "name", "currency", "size", "price_level", "growth", "winter_market"],
)
FX_START = {"EUR": 1.0, "SEK": 0.088, "GBP": 1.15, "USD": 0.92, "INR": 0.011, "BRL": 0.18}
TWO_WHEELER_REGIONS = {"EU-W", "IN", "BR"}

SEGMENTS = {
    "Passenger": {
        "n": 80,
        "price": 100.0,
        "units": 120,
        "rims": (15, 19),
        "seasons": {"summer": 0.5, "winter": 0.25, "all-season": 0.25},
    },
    "SUV/4x4": {
        "n": 40,
        "price": 140.0,
        "units": 60,
        "rims": (17, 21),
        "seasons": {"summer": 0.5, "winter": 0.25, "all-season": 0.25},
    },
    "Light Truck": {
        "n": 30,
        "price": 160.0,
        "units": 40,
        "rims": (15, 17),
        "seasons": {"summer": 0.6, "winter": 0.2, "all-season": 0.2},
    },
    "Truck & Bus": {"n": 25, "price": 450.0, "units": 15, "rims": (19, 22), "seasons": {"all-season": 1.0}},
    "Two-Wheeler": {"n": 25, "price": 50.0, "units": 150, "rims": (10, 18), "seasons": {"all-season": 1.0}},
}
TIERS = pd.DataFrame(
    [
        # brand_tier, share, price_mult, base_discount, cost_ratio, elasticity
        ("premium", 0.3, 1.4, 0.05, 0.55, -0.8),
        ("mid", 0.4, 1.0, 0.08, 0.62, -1.3),
        ("budget", 0.3, 0.7, 0.12, 0.72, -2.0),
    ],
    columns=["brand_tier", "share", "price_mult", "base_discount", "cost_ratio", "elasticity"],
)

PROMO_RATE = 0.08
PROMO_LIFT = 1.15
NOISE_SD = 0.12

# GT-1
GT1_FROM = pd.Timestamp("2025-07-01")
GT1_MIX = {"budget": 1.40, "premium": 0.75}
COST_STEP_FROM = pd.Timestamp("2025-04-01")
COST_STEP = 0.08
# GT-2
BRL_SHOCK = (pd.Timestamp("2025-04-01"), pd.Timestamp("2025-06-30"), -0.20)
BR_GROWTH_FROM, BR_GROWTH = pd.Timestamp("2025-01-01"), 1.12
# GT-3
N_PRICE_X10, N_DEEP_DISCOUNT = 8, 7
# GT-4
DUPLICATE_WEEK, N_DUPLICATES = pd.Timestamp("2026-06-01"), 120
MISSING_WEEK, MISSING_REGION = pd.Timestamp("2026-03-02"), "UK"
NULL_COST_WEEK, N_NULL_COST = pd.Timestamp("2026-08-03"), 50
STALE_FX_WEEKS = 2


@dataclass(frozen=True)
class Dataset:
    dim_region: pd.DataFrame
    dim_product: pd.DataFrame
    fx_rates: pd.DataFrame
    fact_sales: pd.DataFrame
    promo_calendar: pd.DataFrame
    ground_truth: dict


def generate(seed: int = SEED) -> Dataset:
    rng = np.random.default_rng(seed)
    weeks = pd.date_range(START, periods=N_WEEKS, freq="W-MON")
    all_weeks = pd.date_range(START, periods=N_WEEKS + FUTURE_WEEKS, freq="W-MON")

    products = _products(rng)
    combos = _assortment(products)
    fx = _fx_paths(rng, weeks)
    promo_discount = np.where(
        rng.random((len(combos), len(all_weeks))) < PROMO_RATE,
        rng.uniform(0.10, 0.20, (len(combos), len(all_weeks))),
        0.0,
    )

    fact = _sales(rng, combos, weeks, fx, promo_discount[:, : len(weeks)])
    fact, pricing_errors = _plant_pricing_errors(rng, fact)
    fact = _plant_quality_defects(rng, fact, exclude=pricing_errors.index)

    return Dataset(
        dim_region=REGIONS[["region_id", "name", "currency"]].copy(),
        dim_product=products[["sku_id", "segment", "season_type", "brand_tier", "rim_size"]].copy(),
        fx_rates=_fx_table(fx, weeks[: len(weeks) - STALE_FX_WEEKS]),
        fact_sales=fact,
        promo_calendar=_promo_table(combos, all_weeks, promo_discount),
        ground_truth=_ground_truth(seed, weeks, pricing_errors),
    )


def _products(rng: np.random.Generator) -> pd.DataFrame:
    frames = []
    for segment, cfg in SEGMENTS.items():
        n = cfg["n"]
        frames.append(
            pd.DataFrame(
                {
                    "segment": segment,
                    "season_type": rng.choice(list(cfg["seasons"]), n, p=list(cfg["seasons"].values())),
                    "brand_tier": rng.choice(TIERS.brand_tier, n, p=TIERS.share),
                    "rim_size": rng.integers(cfg["rims"][0], cfg["rims"][1] + 1, n),
                    "base_units": cfg["units"] * rng.lognormal(0, 0.4, n),
                    "list_eur": cfg["price"] * rng.lognormal(0, 0.1, n),
                }
            )
        )
    products = pd.concat(frames, ignore_index=True).merge(TIERS, on="brand_tier", how="left")
    products["list_eur"] *= products.price_mult
    products.insert(0, "sku_id", [f"SKU{i:04d}" for i in range(1, len(products) + 1)])
    return products


def _assortment(products: pd.DataFrame) -> pd.DataFrame:
    combos = products.merge(REGIONS, how="cross")
    sold = ((combos.season_type != "winter") | combos.winter_market) & (
        (combos.segment != "Two-Wheeler") | combos.region_id.isin(TWO_WHEELER_REGIONS)
    )
    return combos[sold].reset_index(drop=True)


def _ramp(weeks: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    """0 before start, linear to 1 at end, 1 after."""
    return np.clip(((weeks - start) / (end - start)).to_numpy(dtype=float), 0.0, 1.0)


def _random_walk(rng: np.random.Generator, n: int, sd: float) -> np.ndarray:
    return np.exp(np.concatenate([[0.0], rng.normal(0, sd, n - 1).cumsum()]))


def _fx_paths(rng: np.random.Generator, weeks: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    paths = {
        cur: rate * (1.0 if cur == "EUR" else _random_walk(rng, len(weeks), 0.006))
        for cur, rate in FX_START.items()
    }
    start, end, change = BRL_SHOCK
    paths["BRL"] = paths["BRL"] * np.exp(np.log1p(change) * _ramp(weeks, start, end))
    return {cur: np.broadcast_to(path, len(weeks)).copy() for cur, path in paths.items()}


def _seasonality(season_type: np.ndarray, winter_market: np.ndarray, woy: np.ndarray) -> np.ndarray:
    w = woy[None, :]
    shift = np.where(winter_market, 0, 26)[:, None]  # southern/tropical markets peak half a year later
    amplitude = np.where(season_type == "summer", 0.35, 0.15)[:, None]
    regular = 1 + amplitude * np.cos(2 * np.pi * (w - 14 - shift) / 52)
    winter = 0.3 + 2.5 * np.exp(-(((w - 44) / 4.0) ** 2))
    return np.where((season_type == "winter")[:, None], winter, regular)


def _annual_price_factor(
    rng: np.random.Generator, combos: pd.DataFrame, weeks: pd.DatetimeIndex
) -> np.ndarray:
    """List prices rise 2-5% each January, per region."""
    years = np.arange(START.year, weeks[-1].year + 1)
    increases = rng.uniform(0.02, 0.05, (len(REGIONS), len(years)))
    increases[:, 0] = 0.0
    cumulative = np.cumprod(1 + increases, axis=1)
    region_idx = combos.region_id.map({r: i for i, r in enumerate(REGIONS.region_id)}).to_numpy()
    return cumulative[region_idx][:, weeks.year.to_numpy() - START.year]


def _sales(
    rng: np.random.Generator,
    combos: pd.DataFrame,
    weeks: pd.DatetimeIndex,
    fx: dict[str, np.ndarray],
    promo_discount: np.ndarray,
) -> pd.DataFrame:
    n_combos, n_weeks = len(combos), len(weeks)
    fx0 = combos.currency.map({cur: path[0] for cur, path in fx.items()}).to_numpy()
    list0 = (combos.list_eur * combos.price_level).to_numpy() / fx0
    list_lc = list0[:, None] * _annual_price_factor(rng, combos, weeks)

    base_discount = combos.base_discount.to_numpy()[:, None]
    discount = np.clip(base_discount + rng.normal(0, 0.015, (n_combos, n_weeks)), 0, 0.4) + promo_discount
    net = list_lc * (1 - discount)
    ref_net = list0 * (1 - combos.base_discount.to_numpy())

    years_elapsed = ((weeks - START).days / 365.25).to_numpy()
    woy = np.minimum(weeks.isocalendar().week.to_numpy(dtype=int), 52)
    base = np.maximum(8.0, (combos.base_units * combos["size"]).to_numpy())
    demand = (
        base[:, None]
        * _seasonality(combos.season_type.to_numpy(), combos.winter_market.to_numpy(), woy)
        * (1 + combos.growth.to_numpy()[:, None]) ** years_elapsed[None, :]
        * (net / ref_net[:, None]) ** combos.elasticity.to_numpy()[:, None]
        * np.where(promo_discount > 0, PROMO_LIFT, 1.0)
        * _scenario_multiplier(combos, weeks)
    )
    units = np.rint(demand * rng.lognormal(0, NOISE_SD, demand.shape)).astype(int)

    material = _random_walk(rng, n_weeks, 0.002) * np.where(weeks >= COST_STEP_FROM, 1 + COST_STEP, 1.0)
    unit_cost = (combos.list_eur * combos.cost_ratio).to_numpy()[:, None] * material[None, :]

    list_lc, discount = list_lc.round(2), discount.round(4)
    fact = pd.DataFrame(
        {
            "week": np.tile(weeks, n_combos),
            "sku_id": np.repeat(combos.sku_id.to_numpy(), n_weeks),
            "region_id": np.repeat(combos.region_id.to_numpy(), n_weeks),
            "units": units.ravel(),
            "list_price_lc": list_lc.ravel(),
            "discount_pct": discount.ravel(),
            "net_price_lc": (list_lc * (1 - discount)).round(2).ravel(),
            "unit_cost_eur": unit_cost.round(2).ravel(),
            "promo_flag": (promo_discount > 0).ravel(),
        }
    )
    fact = fact[fact.units > 0].reset_index(drop=True)
    fact["loaded_at"] = (fact.week + pd.Timedelta(days=8, hours=6)).dt.tz_localize("UTC")
    return fact


def _scenario_multiplier(combos: pd.DataFrame, weeks: pd.DatetimeIndex) -> np.ndarray:
    mult = np.ones((len(combos), len(weeks)))
    gt1 = (combos.region_id == "EU-W") & (combos.segment == "Passenger")
    for tier, factor in GT1_MIX.items():
        rows = (gt1 & (combos.brand_tier == tier)).to_numpy()
        mult[np.ix_(rows, weeks >= GT1_FROM)] *= factor
    brazil = (combos.region_id == "BR").to_numpy()
    mult[np.ix_(brazil, weeks >= BR_GROWTH_FROM)] *= BR_GROWTH
    return mult


def _plant_pricing_errors(rng: np.random.Generator, fact: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    defect_weeks = [DUPLICATE_WEEK, MISSING_WEEK, NULL_COST_WEEK]
    candidates = fact.index[(fact.week >= "2026-01-01") & ~fact.week.isin(defect_weeks)]
    picked = rng.choice(candidates, N_PRICE_X10 + N_DEEP_DISCOUNT, replace=False)
    x10, deep = picked[:N_PRICE_X10], picked[N_PRICE_X10:]

    fact = fact.copy()
    fact.loc[x10, "net_price_lc"] = (fact.loc[x10, "net_price_lc"] * 10).round(2)
    fact.loc[deep, "discount_pct"] = rng.uniform(0.65, 0.75, len(deep)).round(4)
    fact.loc[deep, "net_price_lc"] = (
        fact.loc[deep, "list_price_lc"] * (1 - fact.loc[deep, "discount_pct"])
    ).round(2)

    errors = fact.loc[picked, ["week", "sku_id", "region_id"]].copy()
    errors["kind"] = ["price_x10"] * len(x10) + ["deep_discount"] * len(deep)
    return fact, errors


def _plant_quality_defects(rng: np.random.Generator, fact: pd.DataFrame, exclude: pd.Index) -> pd.DataFrame:
    fact = fact[~((fact.region_id == MISSING_REGION) & (fact.week == MISSING_WEEK))].copy()

    null_rows = rng.choice(
        fact.index[fact.week == NULL_COST_WEEK].difference(exclude), N_NULL_COST, replace=False
    )
    fact.loc[null_rows, "unit_cost_eur"] = np.nan

    dup_rows = rng.choice(
        fact.index[fact.week == DUPLICATE_WEEK].difference(exclude), N_DUPLICATES, replace=False
    )
    duplicates = fact.loc[dup_rows].assign(loaded_at=lambda d: d.loaded_at + pd.Timedelta(days=1))
    return pd.concat([fact, duplicates], ignore_index=True)


def _fx_table(fx: dict[str, np.ndarray], weeks: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.concat(
        [
            pd.DataFrame({"currency": cur, "week": weeks, "eur_per_lc": path[: len(weeks)].round(6)})
            for cur, path in fx.items()
        ],
        ignore_index=True,
    )


def _promo_table(combos: pd.DataFrame, weeks: pd.DatetimeIndex, promo_discount: np.ndarray) -> pd.DataFrame:
    c, w = np.nonzero(promo_discount)
    return pd.DataFrame(
        {
            "week": weeks[w],
            "sku_id": combos.sku_id.to_numpy()[c],
            "region_id": combos.region_id.to_numpy()[c],
            "planned_discount_pct": promo_discount[c, w].round(4),
        }
    )


def _ground_truth(seed: int, weeks: pd.DatetimeIndex, pricing_errors: pd.DataFrame) -> dict:
    day = "%Y-%m-%d"
    errors = pricing_errors.assign(week=pricing_errors.week.dt.strftime(day))
    return {
        "seed": seed,
        "first_week": weeks[0].strftime(day),
        "last_week": weeks[-1].strftime(day),
        "elasticity_by_tier": dict(zip(TIERS.brand_tier, TIERS.elasticity, strict=True)),
        "GT1_mix_and_cost": {
            "region_id": "EU-W",
            "segment": "Passenger",
            "base_quarter": "2024Q3",
            "current_quarter": "2025Q3",
            "mix_multiplier_from": GT1_FROM.strftime(day),
            "mix_multiplier": GT1_MIX,
            "cost_step_from": COST_STEP_FROM.strftime(day),
            "cost_step": COST_STEP,
        },
        "GT2_brl_fx_shock": {
            "region_id": "BR",
            "currency": "BRL",
            "base_quarter": "2024Q3",
            "current_quarter": "2025Q3",
            "shock_from": BRL_SHOCK[0].strftime(day),
            "shock_to": BRL_SHOCK[1].strftime(day),
            "fx_change": BRL_SHOCK[2],
            "volume_multiplier": BR_GROWTH,
        },
        "GT3_pricing_errors": errors.to_dict("records"),
        "GT4_data_quality": {
            "duplicate_week": DUPLICATE_WEEK.strftime(day),
            "duplicate_rows": N_DUPLICATES,
            "missing_week": MISSING_WEEK.strftime(day),
            "missing_region": MISSING_REGION,
            "null_cost_week": NULL_COST_WEEK.strftime(day),
            "null_cost_rows": N_NULL_COST,
            "fx_last_week": weeks[-1 - STALE_FX_WEEKS].strftime(day),
        },
    }
