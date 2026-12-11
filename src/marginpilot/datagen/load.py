"""Create the schema, load synthetic data and write ground truth.

Usage: uv run --env-file .env python -m marginpilot.datagen.load
"""

import io
import json
from pathlib import Path

import pandas as pd
import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from marginpilot.config import get_settings
from marginpilot.datagen.generate import Dataset, generate
from marginpilot.db import connect, run_sql_file

TABLES = ("dim_region", "dim_product", "fx_rates", "fact_sales", "promo_calendar")
GROUND_TRUTH_PATH = Path("data/ground_truth.json")


def copy_frame(conn: psycopg.Connection, table: str, df: pd.DataFrame) -> None:
    buffer = io.StringIO()
    df.to_csv(buffer, index=False, header=False)
    columns = sql.SQL(", ").join(map(sql.Identifier, df.columns))
    query = sql.SQL("COPY {} ({}) FROM STDIN WITH (FORMAT csv)").format(sql.Identifier(table), columns)
    with conn.cursor().copy(query) as copy:
        copy.write(buffer.getvalue())


def load(conn: psycopg.Connection, ds: Dataset, reader_password: str) -> None:
    """Rebuild all tables and views in one transaction."""
    with conn.transaction():
        run_sql_file(conn, "schema.sql")
        for table in TABLES:
            copy_frame(conn, table, getattr(ds, table))
        run_sql_file(conn, "views.sql")
        run_sql_file(conn, "roles.sql")
        conn.execute(sql.SQL("ALTER ROLE mp_reader PASSWORD {}").format(sql.Literal(reader_password)))


def main() -> None:
    settings = get_settings()
    ds = generate()
    reader_password = conninfo_to_dict(settings.reader_database_url).get("password", "")
    with connect(autocommit=True) as conn:
        load(conn, ds, reader_password)

    GROUND_TRUTH_PATH.parent.mkdir(exist_ok=True)
    GROUND_TRUTH_PATH.write_text(json.dumps(ds.ground_truth, indent=2), encoding="utf-8")
    for table in TABLES:
        print(f"{table:<15} {len(getattr(ds, table)):>8,} rows")
    print(f"ground truth -> {GROUND_TRUTH_PATH}")


if __name__ == "__main__":
    main()
