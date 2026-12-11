"""Loads the dataset into Postgres and checks views and the read-only role. Skipped if Postgres is down."""

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict

from marginpilot.config import get_settings
from marginpilot.datagen.load import load
from marginpilot.db import connect


@pytest.fixture(scope="module")
def db(dataset):
    settings = get_settings()
    try:
        conn = connect(connect_timeout=3, autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("Postgres is not reachable")
    with conn:
        load(conn, dataset, conninfo_to_dict(settings.reader_database_url)["password"])
        yield conn


def count(conn, relation: str) -> int:
    return conn.execute(f"SELECT count(*) FROM {relation}").fetchone()[0]


def test_raw_table_has_every_row(db, dataset):
    assert count(db, "fact_sales") == len(dataset.fact_sales)


def test_clean_view_drops_duplicates_and_null_costs(db, dataset):
    gt = dataset.ground_truth["GT4_data_quality"]
    assert count(db, "v_sales_clean") == len(dataset.fact_sales) - gt["duplicate_rows"] - gt["null_cost_rows"]


def test_eur_view_carries_stale_fx_forward(db):
    assert count(db, "v_sales_eur") == count(db, "v_sales_clean")
    latest = db.execute("SELECT count(*) FROM v_sales_eur WHERE week = (SELECT max(week) FROM fact_sales)")
    assert latest.fetchone()[0] > 0


def test_reader_role_is_read_only(db):
    with psycopg.connect(get_settings().reader_database_url, autocommit=True) as reader:
        assert reader.execute("SELECT count(*) FROM v_sales_summary").fetchone()[0] > 0
        assert reader.execute("SHOW statement_timeout").fetchone()[0] == "5s"
        with pytest.raises((psycopg.errors.ReadOnlySqlTransaction, psycopg.errors.InsufficientPrivilege)):
            reader.execute("DELETE FROM fact_sales")
