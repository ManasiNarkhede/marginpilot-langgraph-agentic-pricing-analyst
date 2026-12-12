"""Read-only data access for the agent's tools. Every query runs as the mp_reader role."""

import re
import time
from collections.abc import Sequence
from typing import Literal, get_args

import pandas as pd
import psycopg

from marginpilot.config import get_settings
from marginpilot.db import connect, read_frame

Region = Literal["EU-W", "EU-N", "UK", "NA", "IN", "BR"]
Segment = Literal["Passenger", "SUV/4x4", "Light Truck", "Truck & Bus", "Two-Wheeler"]
REGIONS: tuple[str, ...] = get_args(Region)
SALES_COLUMNS = (
    "week, sku_id, region_id, segment, season_type, brand_tier, units, list_price_lc, discount_pct, "
    "net_price_lc, eur_per_lc, unit_cost_eur, promo_flag"
)
FIXED_QUERY_TIMEOUT_MS = 60_000  # deterministic tool queries; LLM-written SQL keeps the role's 5 s limit
CONNECT_ATTEMPTS = 3


def period_bounds(period: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """'2025Q3', '2025-Q3', '2025-07' or '2025' -> first and last day of the period."""
    p = pd.Period(re.sub(r"[-\s]?Q", "Q", period.strip().upper()))
    return p.start_time.normalize(), p.end_time.normalize()


def load_sales(
    regions: Sequence[str] | None = None,
    segments: Sequence[str] | None = None,
    tiers: Sequence[str] | None = None,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Rows of v_sales_eur, filtered. Column names are constants; values are bound parameters."""
    clauses, params = [], {}
    for column, values in (("region_id", regions), ("segment", segments), ("brand_tier", tiers)):
        if values:
            clauses.append(f"{column} = ANY(%({column})s)")
            params[column] = list(values)
    if start is not None:
        clauses.append("week >= %(start)s")
        params["start"] = start.date()
    if end is not None:
        clauses.append("week <= %(end)s")
        params["end"] = end.date()
    where = " AND ".join(clauses) or "TRUE"
    df = query(f"SELECT {SALES_COLUMNS} FROM v_sales_eur WHERE {where}", params)
    return df.assign(week=pd.to_datetime(df.week))


def load_raw_tables() -> dict[str, pd.DataFrame]:
    """Raw tables for data-quality checks."""
    tables = {
        "fact_sales": "SELECT * FROM fact_sales",
        "fx_rates": "SELECT * FROM fx_rates",
        "dim_product": "SELECT * FROM dim_product",
        "dim_region": "SELECT * FROM dim_region",
    }
    frames = {name: query(sql) for name, sql in tables.items()}
    for name in ("fact_sales", "fx_rates"):
        frames[name]["week"] = pd.to_datetime(frames[name].week)
    return frames


DESCRIBE_SQL = """
SELECT c.relname AS table_name, a.attname AS column_name, format_type(a.atttypid, a.atttypmod) AS data_type
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
JOIN pg_attribute a ON a.attrelid = c.oid
WHERE n.nspname = 'public' AND c.relname = ANY(%(tables)s) AND a.attnum > 0 AND NOT a.attisdropped
ORDER BY c.relname, a.attnum
"""


def describe_tables(tables: Sequence[str]) -> pd.DataFrame:
    """One row per table, view or materialized view with its columns and types.
    (information_schema.columns does not list materialized views, so pg_catalog is used.)"""
    columns = query(DESCRIBE_SQL, {"tables": list(tables)})
    described = columns.assign(column=columns.column_name + " " + columns.data_type)
    return described.groupby("table_name", as_index=False).column.agg(", ".join)


def data_range() -> tuple[pd.Timestamp, pd.Timestamp]:
    first, last = query("SELECT min(week) AS first, max(week) AS last FROM fact_sales").iloc[0]
    return pd.Timestamp(first), pd.Timestamp(last)


def load_promo_calendar(regions: Sequence[str]) -> pd.DataFrame:
    """Planned promotions, history and future, for the given regions."""
    return query(
        "SELECT week, sku_id, region_id FROM promo_calendar WHERE region_id = ANY(%(regions)s)",
        {"regions": list(regions)},
    )


def load_products() -> pd.DataFrame:
    return query("SELECT sku_id, segment, season_type, brand_tier FROM dim_product")


def run_readonly(sql: str) -> pd.DataFrame:
    """LLM-written SQL that already passed the guard. Uses the role's own 5 s timeout."""
    with _connect() as conn:
        return read_frame(conn, sql)


def query(sql: str, params: dict | None = None) -> pd.DataFrame:
    """Fixed, parameterised SQL written in this code base (never by the model), as the reader role."""
    with _connect(options=f"-c statement_timeout={FIXED_QUERY_TIMEOUT_MS}") as conn:
        return read_frame(conn, sql, params)


def _connect(**kwargs) -> psycopg.Connection:
    """Connect as the reader, retrying transient connection failures with backoff."""
    dsn = get_settings().reader_database_url
    for attempt in range(CONNECT_ATTEMPTS - 1):
        try:
            return connect(dsn, connect_timeout=5, **kwargs)
        except psycopg.OperationalError:
            time.sleep(0.5 * 2**attempt)
    return connect(dsn, connect_timeout=5, **kwargs)
