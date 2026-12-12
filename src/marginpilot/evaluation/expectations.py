"""Expected answers for the evaluation cases, computed from the generated data with plain pandas.

These do not call the agent's tools, so grading is not circular. (Anomaly counts reuse the anomaly detector,
whose own tests check it against the planted errors.)
"""

import pandas as pd

from marginpilot.analytics.anomalies import price_anomalies
from marginpilot.datagen.generate import Dataset, generate

KEY = ["week", "sku_id", "region_id"]


def sales_eur_frame(ds: Dataset) -> pd.DataFrame:
    """Pandas mirror of v_sales_eur: latest load per key, no NULL cost, FX carried forward."""
    clean = (
        ds.fact_sales.dropna(subset=["unit_cost_eur"])
        .sort_values("loaded_at")
        .drop_duplicates(KEY, keep="last")
        .merge(ds.dim_product, on="sku_id")
        .merge(ds.dim_region, on="region_id")
        .sort_values("week")
    )
    df = pd.merge_asof(clean, ds.fx_rates.sort_values("week"), on="week", by="currency")
    df["revenue_eur"] = df.units * df.net_price_lc * df.eur_per_lc
    df["margin_eur"] = df.units * (df.net_price_lc * df.eur_per_lc - df.unit_cost_eur)
    df["quarter"] = df.week.dt.to_period("Q").astype(str)
    df["year"] = df.week.dt.year
    return df.reset_index(drop=True)


def expected_values(ds: Dataset | None = None) -> dict[str, float | str]:
    ds = ds or generate()
    s = sales_eur_frame(ds)
    gt = ds.ground_truth

    def total(column: str, **filters) -> float:
        rows = s
        for name, value in filters.items():
            rows = rows[rows[name] == value]
        return float(rows[column].sum())

    def change(column: str, period: str, base: str, current: str, **filters) -> float:
        return total(column, **{period: current}, **filters) - total(column, **{period: base}, **filters)

    revenue_2025 = s[s.year == 2025].groupby("region_id").revenue_eur.sum()
    anomalies_2026 = price_anomalies(s[s.year == 2026])
    return {
        # SQL lookups
        "units_2025": total("units", year=2025),
        "revenue_eu_w_2025": total("revenue_eur", year=2025, region_id="EU-W"),
        "top_region_revenue_2025": str(revenue_2025.idxmax()),
        "units_winter_eu_n_2025q4": total("units", quarter="2025Q4", region_id="EU-N", season_type="winter"),
        "passenger_skus": float((ds.dim_product.segment == "Passenger").sum()),
        "margin_pct_2025": total("margin_eur", year=2025) / total("revenue_eur", year=2025) * 100,
        "units_br_2025q3": total("units", quarter="2025Q3", region_id="BR"),
        "revenue_uk_2024": total("revenue_eur", year=2024, region_id="UK"),
        "revenue_uk_2025": total("revenue_eur", year=2025, region_id="UK"),
        "first_week": gt["first_week"],
        "last_week": gt["last_week"],
        # Margin changes
        "gt1_margin_change": change(
            "margin_eur", "quarter", "2024Q3", "2025Q3", region_id="EU-W", segment="Passenger"
        ),
        "br_margin_change_q3": change("margin_eur", "quarter", "2024Q3", "2025Q3", region_id="BR"),
        "margin_change_2025_vs_2024": change("margin_eur", "year", 2024, 2025),
        "uk_truck_margin_change_q2": change(
            "margin_eur", "quarter", "2024Q2", "2025Q2", region_id="UK", segment="Truck & Bus"
        ),
        # Elasticity (true values used by the generator)
        **{f"elasticity_{tier}": value for tier, value in gt["elasticity_by_tier"].items()},
        # Anomalies and data quality
        "anomalies_2026": float(len(anomalies_2026)),
        "anomalies_uk_2026": float((anomalies_2026.region_id == "UK").sum()),
        "duplicate_rows": float(gt["GT4_data_quality"]["duplicate_rows"]),
        "null_cost_rows": float(gt["GT4_data_quality"]["null_cost_rows"]),
        "missing_week_region": gt["GT4_data_quality"]["missing_region"],
        # Policies (knowledge/*.md)
        "budget_discount_limit_pct": 20.0,
        "regional_head_limit_pct": 30.0,
        "margin_floor_pct": 15.0,
        "promo_blackout_first_week": 40.0,
        "promo_blackout_last_week": 48.0,
    }
