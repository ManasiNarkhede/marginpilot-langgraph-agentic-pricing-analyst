"""Validation for LLM-written SQL.

The read-only database role with a statement timeout is the primary control. This guard is the second layer:
it rejects anything but a single SELECT over tables the user's role may read, and gives the model a readable
reason so it can correct the query.
"""

import sqlglot
from sqlglot import exp

ANALYST_TABLES = frozenset(
    {
        "v_sales_eur",
        "v_sales_clean",
        "v_sales_summary",
        "fact_sales",
        "dim_product",
        "dim_region",
        "fx_rates",
        "promo_calendar",
    }
)
ROLE_TABLES = {
    "viewer": frozenset({"v_sales_summary", "dim_product", "dim_region"}),
    "analyst": ANALYST_TABLES,
    "approver": ANALYST_TABLES,
}
BLOCKED_FUNCTIONS = frozenset(
    {
        "pg_sleep",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "lo_import",
        "lo_export",
        "dblink",
        "set_config",
    }
)
WRITE_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Merge,
    exp.Command,
    exp.Into,
)


class SQLRejected(ValueError):
    pass


def validate_sql(sql: str, role: str, max_rows: int = 1000) -> str:
    """Return a safe, row-limited version of the query or raise SQLRejected."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise SQLRejected(f"SQL could not be parsed: {e}") from e
    if len(statements) != 1:
        raise SQLRejected("Send exactly one SELECT statement.")

    tree = statements[0]
    if not isinstance(tree, exp.Query) or tree.find(*WRITE_NODES):
        raise SQLRejected("Only read-only SELECT queries are allowed.")

    allowed = ROLE_TABLES[role]
    ctes = {cte.alias_or_name for cte in tree.find_all(exp.CTE)}
    tables = {t.name for t in tree.find_all(exp.Table)} - ctes
    if denied := tables - allowed:
        raise SQLRejected(f"Not allowed for role '{role}': {sorted(denied)}. Allowed: {sorted(allowed)}.")

    functions = {
        (f.name if isinstance(f, exp.Anonymous) else f.sql_name()).lower() for f in tree.find_all(exp.Func)
    }
    if blocked := functions & BLOCKED_FUNCTIONS:
        raise SQLRejected(f"Function not allowed: {sorted(blocked)}.")

    return f"SELECT * FROM ({tree.sql(dialect='postgres')}) AS q LIMIT {max_rows}"
