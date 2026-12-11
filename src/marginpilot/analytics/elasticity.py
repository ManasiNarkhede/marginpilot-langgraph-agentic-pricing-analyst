"""Own-price elasticity from a log-log regression with two-way fixed effects, and a price what-if.

    log(units) = b * log(net_price) + g * promo + a[sku x region] + d[region x season_type x week] + e

a removes level differences between items; d removes seasonality, regional trends and shocks, so b is
identified from price differences between items in the same region and week. Fixed effects are absorbed by
alternating demeaning rather than dummy columns, which keeps memory small. Rows flagged as price anomalies
are excluded first: a single mis-keyed price has enough leverage to bias the slope.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from marginpilot.analytics.anomalies import KEY, price_anomalies


@dataclass(frozen=True)
class Elasticity:
    elasticity: float
    ci_low: float
    ci_high: float
    promo_lift: float  # extra multiplicative lift of a promotion beyond its price effect
    n_obs: int
    n_items: int
    n_excluded_anomalies: int
    r2_within: float


@dataclass(frozen=True)
class PriceScenario:
    price_change: float
    units_change: float
    revenue_base_eur: float
    revenue_new_eur: float
    margin_base_eur: float
    margin_new_eur: float

    @property
    def margin_change_eur(self) -> float:
        return self.margin_new_eur - self.margin_base_eur


def estimate_elasticity(rows: pd.DataFrame, min_obs: int = 200) -> Elasticity:
    """rows: v_sales_eur rows (keys, season_type, units, list/net price, discount, promo_flag)."""
    df = rows[(rows.units > 0) & (rows.net_price_lc > 0)]
    anomalous = df.set_index(KEY).index.isin(price_anomalies(df).set_index(KEY).index)
    df = df[~anomalous]
    if len(df) < min_obs:
        raise ValueError(f"Need at least {min_obs} observations, got {len(df)}.")

    item = df.groupby(["sku_id", "region_id"]).ngroup().to_numpy()
    period = df.groupby(["region_id", "season_type", "week"]).ngroup().to_numpy()
    data = np.column_stack([np.log(df.units), np.log(df.net_price_lc), df.promo_flag.astype(float)])
    y, log_price, promo = _demean(data, [item, period]).T

    fit = sm.OLS(y, np.column_stack([log_price, promo])).fit(cov_type="cluster", cov_kwds={"groups": item})
    (ci_low, ci_high), _ = fit.conf_int()
    return Elasticity(
        elasticity=float(fit.params[0]),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        promo_lift=float(np.expm1(fit.params[1])),
        n_obs=len(df),
        n_items=int(item.max() + 1),
        n_excluded_anomalies=int(anomalous.sum()),
        r2_within=float(fit.rsquared),
    )


def simulate_price_change(aggregates: pd.DataFrame, elasticity: float, price_change: float) -> PriceScenario:
    """Apply the same relative price change (0.05 = +5%) to every item; FX and unit cost stay the same.

    aggregates: output of margin_bridge.period_aggregates.
    """
    price_factor = 1 + price_change
    units_factor = price_factor**elasticity
    revenue = (aggregates.units * aggregates.net_price_lc * aggregates.eur_per_lc).sum()
    cost = (aggregates.units * aggregates.unit_cost_eur).sum()
    return PriceScenario(
        price_change=price_change,
        units_change=units_factor - 1,
        revenue_base_eur=float(revenue),
        revenue_new_eur=float(revenue * price_factor * units_factor),
        margin_base_eur=float(revenue - cost),
        margin_new_eur=float((revenue * price_factor - cost) * units_factor),
    )


def _demean(data: np.ndarray, groups: list[np.ndarray], tol: float = 1e-8, max_iter: int = 500) -> np.ndarray:
    """Remove several sets of group means by alternating projections."""
    out = data - data.mean(axis=0)
    counts = [np.bincount(g) for g in groups]
    for _ in range(max_iter):
        largest = 0.0
        for g, n in zip(groups, counts, strict=True):
            means = np.column_stack([np.bincount(g, weights=col) for col in out.T]) / n[:, None]
            out -= means[g]
            largest = max(largest, float(np.abs(means).max()))
        if largest < tol:
            return out
    raise RuntimeError("Fixed effects did not converge.")
