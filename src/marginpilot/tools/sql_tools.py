from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from marginpilot import warehouse
from marginpilot.guards.sql_guard import ROLE_TABLES, validate_sql
from marginpilot.tools.results import tool_result

TABLE_NOTES = {
    "v_sales_eur": "Weekly sales per SKU and region in EUR; net_revenue_eur and margin_eur are ready to sum. "
    "Use for revenue and margin questions.",
    "v_sales_summary": "Weekly units and net revenue (EUR) per region, segment and brand tier. "
    "No cost or margin.",
    "v_sales_clean": "Deduplicated weekly sales in local currency (no EUR conversion).",
    "fact_sales": "Raw loaded sales, including duplicate loads and rows without cost. Prefer the views.",
    "dim_product": "SKU attributes: segment, season_type (summer, winter, all-season), brand_tier "
    "(premium, mid, budget), rim_size.",
    "dim_region": "Regions EU-W, EU-N, UK, NA, IN, BR and their currency.",
    "fx_rates": "Weekly EUR per unit of local currency.",
    "promo_calendar": "Planned promotions per week, SKU and region, including future weeks.",
}


@tool(response_format="content_and_artifact")
def get_schema(state: Annotated[dict, InjectedState]) -> tuple[str, dict]:
    """List the tables and views you may query, with their columns, and the weeks the data covers.
    Call this before writing SQL."""
    allowed = sorted(ROLE_TABLES[state.get("role", "viewer")])
    tables = warehouse.describe_tables(allowed)
    tables["notes"] = tables.table_name.map(TABLE_NOTES)
    first, last = warehouse.data_range()
    note = (
        f"Data covers weeks starting {first:%Y-%m-%d} to {last:%Y-%m-%d}. `week` is the Monday of each week."
    )
    return tool_result("get_schema", {}, {"tables": tables}, note)


@tool(response_format="content_and_artifact")
def run_sql(sql: str, state: Annotated[dict, InjectedState]) -> tuple[str, dict]:
    """Run ONE read-only PostgreSQL SELECT and return the rows (at most 1000).
    Prefer v_sales_eur. Do not use this to explain margin changes; use margin_bridge."""
    df = warehouse.run_readonly(validate_sql(sql, role=state.get("role", "viewer")))
    return tool_result("run_sql", {"sql": sql}, {"rows": df})
