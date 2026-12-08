"""Shared test fixtures.

`test_db` gives each test a brand-new empty database, and deletes it afterwards.
Tests that use it need Postgres running (`make up`); without it they are skipped.
"""

import uuid
from pathlib import Path

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from reddit_rag.config import Settings
from reddit_rag.db.migrate import migrate

MIGRATIONS_DIR = Path(__file__).parent.parent / "migrations"


@pytest.fixture
def test_db():
    base_url = Settings(_env_file=None).database_url
    admin_url = make_conninfo(base_url, dbname="postgres")  # server's default DB
    name = f"test_{uuid.uuid4().hex[:8]}"

    try:
        admin = psycopg.connect(admin_url, autocommit=True, connect_timeout=2)
    except psycopg.OperationalError:
        pytest.skip("Postgres not running (start it with `make up`)")

    with admin:
        admin.execute(f"CREATE DATABASE {name}")
        try:
            test_url = make_conninfo(base_url, dbname=name)
            with psycopg.connect(test_url) as conn:
                yield conn
        finally:
            admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture
def migrated_db(test_db):
    """A fresh database with all of the project's real migrations applied."""
    migrate(test_db, MIGRATIONS_DIR)
    return test_db
