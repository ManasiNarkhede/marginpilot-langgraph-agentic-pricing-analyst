"""Price anomalies: robust z-score of the net/list price ratio plus hard business rules.

The ratio log(net / list) is compared with its median within the same SKU, region and promo status, so
annual list-price increases and normal promotions are not flagged. The spread has a floor so that, with the
default threshold, moves below about 15% are never flagged on the z-score alone.
"""

import numpy as np
import pandas as pd

KEY = ["week", "sku_id", "region_id"]
MAD_TO_SD = 1.4826
MIN_MAD = 0.02
Z_THRESHOLD = 5.0
MAX_DISCOUNT = 0.6


def price_anomalies(
    rows: pd.DataFrame, z_threshold: float = Z_THRESHOLD, max_discount: float = MAX_DISCOUNT
) -> pd.DataFrame:
    """rows: week, sku_id, region_id, list_price_lc, discount_pct, net_price_lc, promo_flag.

    Returns one row per anomaly, most extreme first, with the expected net price and the reasons.
    """
    df = rows.reset_index(drop=True)
    ratio = np.log(df.net_price_lc.clip(lower=1e-6) / df.list_price_lc)
    groups = [df.sku_id, df.region_id, df.promo_flag]
    center = ratio.groupby(groups).transform("median")
    mad = (ratio - center).abs().groupby(groups).transform("median").clip(lower=MIN_MAD)
    z = (ratio - center) / (MAD_TO_SD * mad)

    checks = pd.DataFrame(
        {
            f"price ratio far from usual (|z| > {z_threshold:g})": z.abs() > z_threshold,
            f"discount above {max_discount:.0%}": df.discount_pct > max_discount,
            "net price not positive": df.net_price_lc <= 0,
            "net price above list price": df.net_price_lc > df.list_price_lc,
        }
    )
    hit = checks.any(axis=1)
    labels = checks.columns.to_numpy()
    out = df.loc[hit, [*KEY, "list_price_lc", "discount_pct", "net_price_lc"]].assign(
        expected_net_price_lc=(df.list_price_lc * np.exp(center))[hit].round(2),
        robust_z=z[hit].round(1),
        reason=["; ".join(labels[flags]) for flags in checks[hit].to_numpy()],
    )
    return out.sort_values("robust_z", key=abs, ascending=False).reset_index(drop=True)
