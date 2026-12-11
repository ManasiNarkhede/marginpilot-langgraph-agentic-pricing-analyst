"""Margin bridge: splits a margin change into volume, mix, price, FX, cost and assortment effects.

For items sold in both periods, with unit margin m = p*e - c and base average unit margin m0_bar:
    volume = (Q1 - Q0) * m0_bar
    mix    = sum((q1 - Q1 * q0 / Q0) * (m0 - m0_bar))
    price  = sum(q1 * (p1 - p0) * e0)
    fx     = sum(q1 * p1 * (e1 - e0))
    cost   = -sum(q1 * (c1 - c0))
Items sold in only one period are reported as new_items / discontinued. The effects sum exactly to M1 - M0.
"""

import math
from dataclasses import dataclass

import pandas as pd

KEYS = ("sku_id", "region_id")
COLUMNS = ["units", "net_price_lc", "eur_per_lc", "unit_cost_eur"]


@dataclass(frozen=True)
class MarginBridge:
    margin_base: float
    margin_current: float
    effects: dict[str, float]
    items: pd.DataFrame  # per-item mix, price, fx and cost effects for items sold in both periods

    @property
    def change(self) -> float:
        return self.margin_current - self.margin_base


def period_aggregates(rows: pd.DataFrame, keys: tuple[str, ...] = KEYS) -> pd.DataFrame:
    """Collapse weekly rows to one row per key.

    Price and cost are unit-weighted; FX is revenue-weighted, so EUR revenue and margin are preserved.
    """
    r = rows.assign(
        revenue_lc=rows.units * rows.net_price_lc,
        revenue_eur=rows.units * rows.net_price_lc * rows.eur_per_lc,
        cost_eur=rows.units * rows.unit_cost_eur,
    )
    g = r.groupby(list(keys), as_index=False)[["units", "revenue_lc", "revenue_eur", "cost_eur"]].sum()
    g["net_price_lc"] = g.revenue_lc / g.units
    g["eur_per_lc"] = g.revenue_eur / g.revenue_lc
    g["unit_cost_eur"] = g.cost_eur / g.units
    return g[[*keys, *COLUMNS]]


def margin_bridge(base: pd.DataFrame, current: pd.DataFrame, keys: tuple[str, ...] = KEYS) -> MarginBridge:
    """base/current: one row per key with COLUMNS (see period_aggregates)."""
    k = list(keys)
    df = base[k + COLUMNS].merge(current[k + COLUMNS], on=k, how="outer", suffixes=("0", "1"))
    df[["units0", "units1"]] = df[["units0", "units1"]].fillna(0.0)
    m0 = df.net_price_lc0 * df.eur_per_lc0 - df.unit_cost_eur0
    m1 = df.net_price_lc1 * df.eur_per_lc1 - df.unit_cost_eur1
    margin_base, margin_current = (df.units0 * m0).sum(), (df.units1 * m1).sum()

    both = (df.units0 > 0) & (df.units1 > 0)
    c, cm0 = df[both], m0[both]
    q0, q1 = c.units0, c.units1
    total0, total1 = q0.sum(), q1.sum()
    avg_m0 = (q0 * cm0).sum() / total0 if total0 else 0.0

    items = c[k].assign(
        mix=(q1 - total1 * q0 / total0) * (cm0 - avg_m0),
        price=q1 * (c.net_price_lc1 - c.net_price_lc0) * c.eur_per_lc0,
        fx=q1 * c.net_price_lc1 * (c.eur_per_lc1 - c.eur_per_lc0),
        cost=-q1 * (c.unit_cost_eur1 - c.unit_cost_eur0),
    )
    new = (df.units0 == 0) & (df.units1 > 0)
    gone = (df.units0 > 0) & (df.units1 == 0)
    effects = {
        "volume": (total1 - total0) * avg_m0,
        "mix": items.mix.sum(),
        "price": items.price.sum(),
        "fx": items.fx.sum(),
        "cost": items.cost.sum(),
        "new_items": (df.units1 * m1)[new].sum(),
        "discontinued": -(df.units0 * m0)[gone].sum(),
    }
    effects = {name: float(value) for name, value in effects.items()}

    if not math.isclose(sum(effects.values()), margin_current - margin_base, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError("Margin bridge does not reconcile to the total change.")
    return MarginBridge(float(margin_base), float(margin_current), effects, items.reset_index(drop=True))
