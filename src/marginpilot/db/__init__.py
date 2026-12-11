from pathlib import Path

import psycopg

from marginpilot.config import get_settings

SQL_DIR = Path(__file__).parent


def connect(dsn: str | None = None, **kwargs) -> psycopg.Connection:
    return psycopg.connect(dsn or get_settings().database_url, **kwargs)


def run_sql_file(conn: psycopg.Connection, name: str) -> None:
    conn.execute((SQL_DIR / name).read_text(encoding="utf-8"))
