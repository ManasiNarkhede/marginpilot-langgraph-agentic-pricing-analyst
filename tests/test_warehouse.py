"""Warehouse queries against Postgres. Skipped when Postgres is not running."""

import pandas as pd
import pytest

from marginpilot import warehouse


def test_period_bounds():
    assert warehouse.period_bounds("2025-Q3") == (pd.Timestamp("2025-07-01"), pd.Timestamp("2025-09-30"))
    assert warehouse.period_bounds("2025-07") == (pd.Timestamp("2025-07-01"), pd.Timestamp("2025-07-31"))
    assert warehouse.period_bounds("2025")[1] == pd.Timestamp("2025-12-31")


def test_load_sales_filters_match_the_view(db, sales_eur):
    start, end = warehouse.period_bounds("2025Q3")
    rows = warehouse.load_sales(regions=["EU-W"], segments=["Passenger"], start=start, end=end)

    expected = sales_eur[
        (sales_eur.region_id == "EU-W")
        & (sales_eur.segment == "Passenger")
        & sales_eur.week.between(start, end)
    ]
    assert len(rows) == len(expected)
    assert rows.units.sum() == expected.units.sum()
    assert pd.api.types.is_datetime64_any_dtype(rows.week)


def test_raw_tables_and_schema(db, dataset):
    tables = warehouse.load_raw_tables()
    assert len(tables["fact_sales"]) == len(dataset.fact_sales)

    described = warehouse.describe_tables(["dim_region", "v_sales_eur", "v_sales_summary"]).set_index(
        "table_name"
    )
    assert "currency text" in described.column["dim_region"]
    assert "margin_eur double precision" in described.column["v_sales_eur"]  # materialized views are listed
    assert "net_revenue_eur double precision" in described.column["v_sales_summary"]
    assert warehouse.data_range()[1] == pd.Timestamp(dataset.ground_truth["last_week"])


def test_full_history_aggregates_fit_the_reader_time_limit(db):
    """LLM-written SQL runs with a 5 s limit; whole-history aggregates must stay well inside it."""
    by_region = warehouse.run_readonly(
        "SELECT region_id, SUM(margin_eur) AS margin FROM v_sales_eur GROUP BY 1"
    )
    assert len(by_region) == 6
    assert len(warehouse.run_readonly("SELECT * FROM v_sales_summary")) > 0


def test_numeric_results_are_floats(db):
    """SUM of a bigint and ROUND(numeric) return Postgres numeric (Decimal in Python); tools need real
    numbers for grounding, otherwise correct answers are rejected as untraced."""
    df = warehouse.run_readonly(
        "SELECT SUM(units) AS units, ROUND(AVG(net_revenue_eur)::numeric, 2) AS revenue, "
        "MIN(region_id) AS region FROM v_sales_summary"
    )
    assert pd.api.types.is_float_dtype(df.units) and pd.api.types.is_float_dtype(df.revenue)
    assert df.region.iloc[0] == "BR"


def test_run_readonly_cannot_write(db):
    with pytest.raises(Exception, match="read-only"):
        warehouse.run_readonly("DELETE FROM dim_region")
