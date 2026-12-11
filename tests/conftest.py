import pandas as pd
import pytest

from marginpilot.datagen.generate import Dataset, generate


@pytest.fixture(scope="session")
def dataset() -> Dataset:
    return generate()


@pytest.fixture(scope="session")
def sales_eur(dataset) -> pd.DataFrame:
    """Pandas mirror of v_sales_eur: latest load per key, no NULL cost, FX carried forward."""
    clean = (
        dataset.fact_sales.dropna(subset=["unit_cost_eur"])
        .sort_values("loaded_at")
        .drop_duplicates(["week", "sku_id", "region_id"], keep="last")
        .merge(dataset.dim_product, on="sku_id")
        .merge(dataset.dim_region, on="region_id")
        .sort_values("week")
    )
    df = pd.merge_asof(clean, dataset.fx_rates.sort_values("week"), on="week", by="currency")
    df["revenue_eur"] = df.units * df.net_price_lc * df.eur_per_lc
    df["margin_eur"] = df.units * (df.net_price_lc * df.eur_per_lc - df.unit_cost_eur)
    df["quarter"] = df.week.dt.to_period("Q").astype(str)
    return df.reset_index(drop=True)
