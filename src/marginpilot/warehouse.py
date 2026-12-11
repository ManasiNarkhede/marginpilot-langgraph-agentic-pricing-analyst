"""Read-only data access for the agent's tools. Every query runs as the mp_reader role."""

import re
from collections.abc import Sequence

import pandas as pd

from marginpilot.config import get_settings
from marginpilot.db import connect, read_frame

SALES_COLUMNS = (
    "week, sku_id, region_id, segment, season_type, brand_tier, units, list_price_lc, discount_pct, "
    "net_price_lc, eur_per_lc, unit_cost_eur, promo_flag"
)
FIXED_QUERY_TIMEOUT_MS = 60_000  # deterministic tool queries; LLM-written SQL keeps the role's 5 s limit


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
    df = _fixed_query(f"SELECT {SALES_COLUMNS} FROM v_sales_eur WHERE {where}", params)
    return df.assign(week=pd.to_datetime(df.week))


def load_raw_tables() -> dict[str, pd.DataFrame]:
    """Raw tables for data-quality checks."""
    tables = {
        "fact_sales": "SELECT * FROM fact_sales",
        "fx_rates": "SELECT * FROM fx_rates",
        "dim_product": "SELECT * FROM dim_product",
        "dim_region": "SELECT * FROM dim_region",
    }
    frames = {name: _fixed_query(query) for name, query in tables.items()}
    for name in ("fact_sales", "fx_rates"):
        frames[name]["week"] = pd.to_datetime(frames[name].week)
    return frames


def describe_tables(tables: Sequence[str]) -> pd.DataFrame:
    """One row per table with its columns and types."""
    columns = _fixed_query(
        "SELECT table_name, column_name, data_type FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name = ANY(%(tables)s) "
        "ORDER BY table_name, ordinal_position",
        {"tables": list(tables)},
    )
    described = columns.assign(column=columns.column_name + " " + columns.data_type)
    return described.groupby("table_name", as_index=False).column.agg(", ".join)


def data_range() -> tuple[pd.Timestamp, pd.Timestamp]:
    first, last = _fixed_query("SELECT min(week) AS first, max(week) AS last FROM fact_sales").iloc[0]
    return pd.Timestamp(first), pd.Timestamp(last)


def run_readonly(sql: str) -> pd.DataFrame:
    """LLM-written SQL that already passed the guard. Uses the role's own 5 s timeout."""
    with connect(get_settings().reader_database_url) as conn:
        return read_frame(conn, sql)


def _fixed_query(sql: str, params: dict | None = None) -> pd.DataFrame:
    options = f"-c statement_timeout={FIXED_QUERY_TIMEOUT_MS}"
    with connect(get_settings().reader_database_url, options=options) as conn:
        return read_frame(conn, sql, params)
