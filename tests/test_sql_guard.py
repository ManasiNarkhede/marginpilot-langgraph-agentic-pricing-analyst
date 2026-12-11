import pytest

from marginpilot.guards.sql_guard import SQLRejected, validate_sql


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT region_id, SUM(margin_eur) FROM v_sales_eur GROUP BY region_id",
        "WITH q AS (SELECT * FROM v_sales_eur WHERE week >= '2025-07-01') SELECT count(*) FROM q",
        "SELECT 1 FROM dim_region UNION SELECT 2 FROM dim_product",
        "select p.segment, sum(s.units) from v_sales_eur s join dim_product p using (sku_id) group by 1",
    ],
)
def test_analyst_selects_are_allowed_and_limited(sql):
    safe = validate_sql(sql, role="analyst", max_rows=50)
    assert safe.startswith("SELECT * FROM (") and safe.endswith("LIMIT 50")


@pytest.mark.parametrize(
    ("sql", "reason"),
    [
        ("DROP TABLE fact_sales", "read-only"),
        ("DELETE FROM fact_sales", "read-only"),
        ("SELECT 1; DELETE FROM fact_sales", "exactly one"),
        ("WITH d AS (DELETE FROM fact_sales RETURNING *) SELECT * FROM d", "read-only"),
        ("SELECT * INTO copy_of_sales FROM fact_sales", "read-only"),
        ("SELECT pg_sleep(10)", "Function not allowed"),
        ("SELECT * FROM pg_catalog.pg_authid", "Not allowed"),
        ("SELEC region FROM", "parsed"),
    ],
)
def test_unsafe_sql_is_rejected(sql, reason):
    with pytest.raises(SQLRejected, match=reason):
        validate_sql(sql, role="analyst")


def test_viewer_cannot_read_cost_tables():
    with pytest.raises(SQLRejected, match="viewer"):
        validate_sql("SELECT unit_cost_eur FROM v_sales_eur", role="viewer")
    with pytest.raises(SQLRejected, match="viewer"):
        validate_sql("WITH x AS (SELECT * FROM fact_sales) SELECT * FROM x", role="viewer")


def test_cte_named_like_a_table_does_not_hide_the_real_source():
    sql = "WITH fact_sales AS (SELECT * FROM v_sales_summary) SELECT * FROM fact_sales"
    assert validate_sql(sql, role="viewer")
