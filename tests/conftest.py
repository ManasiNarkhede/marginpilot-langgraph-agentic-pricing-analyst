import pandas as pd
import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict

from marginpilot import reports, warehouse
from marginpilot.config import Settings, get_settings
from marginpilot.datagen.generate import Dataset, generate
from marginpilot.datagen.load import load
from marginpilot.db import connect
from marginpilot.evaluation.expectations import sales_eur_frame

RAW_TABLES = ("fact_sales", "fx_rates", "dim_product", "dim_region")


@pytest.fixture(scope="session")
def dataset() -> Dataset:
    return generate()


@pytest.fixture(scope="session")
def db(dataset):
    """Postgres loaded with the dataset. Tests using it are skipped when Postgres is not running."""
    try:
        conn = connect(connect_timeout=3, autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("Postgres is not reachable")
    with conn:
        load(conn, dataset, conninfo_to_dict(get_settings().reader_database_url)["password"])
        yield conn


@pytest.fixture(scope="session")
def sales_eur(dataset) -> pd.DataFrame:
    """Pandas mirror of v_sales_eur."""
    return sales_eur_frame(dataset)


@pytest.fixture
def outbox(tmp_path, monkeypatch):
    """Published reports go to a temporary folder."""
    monkeypatch.setattr(
        reports, "get_settings", lambda: Settings(_env_file=None, report_outbox=str(tmp_path))
    )
    return tmp_path


@pytest.fixture
def memory_warehouse(monkeypatch, sales_eur, dataset):
    """Serve the warehouse from the in-memory dataset instead of Postgres."""

    def load_sales(regions=None, segments=None, tiers=None, start=None, end=None):
        df = sales_eur
        for column, values in (("region_id", regions), ("segment", segments), ("brand_tier", tiers)):
            if values:
                df = df[df[column].isin(values)]
        if start is not None:
            df = df[df.week >= start]
        if end is not None:
            df = df[df.week <= end]
        return df

    promos = dataset.promo_calendar
    monkeypatch.setattr(warehouse, "load_sales", load_sales)
    monkeypatch.setattr(
        warehouse, "load_promo_calendar", lambda regions: promos[promos.region_id.isin(regions)]
    )
    monkeypatch.setattr(warehouse, "load_products", lambda: dataset.dim_product)
    monkeypatch.setattr(warehouse, "load_raw_tables", lambda: {t: getattr(dataset, t) for t in RAW_TABLES})
    monkeypatch.setattr(warehouse, "run_readonly", lambda sql: pd.DataFrame({"executed": [sql]}))
