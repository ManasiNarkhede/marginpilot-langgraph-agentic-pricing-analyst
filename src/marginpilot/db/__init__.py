from decimal import Decimal
from pathlib import Path

import pandas as pd
import psycopg

from marginpilot.config import get_settings

SQL_DIR = Path(__file__).parent


def connect(dsn: str | None = None, **kwargs) -> psycopg.Connection:
    return psycopg.connect(dsn or get_settings().database_url, **kwargs)


def run_sql_file(conn: psycopg.Connection, name: str) -> None:
    conn.execute((SQL_DIR / name).read_text(encoding="utf-8"))


def read_frame(conn: psycopg.Connection, query: str, params: dict | None = None) -> pd.DataFrame:
    """Query results as a DataFrame. Postgres numeric results (SUM, ROUND, AVG) arrive as Decimal objects;
    they are converted to floats so downstream code treats them as numbers."""
    with conn.cursor() as cur:
        cur.execute(query, params)
        df = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    for column in df.columns:
        values = df[column].dropna()
        if len(values) and all(isinstance(v, Decimal) for v in values):
            df[column] = df[column].astype(float)
    return df
