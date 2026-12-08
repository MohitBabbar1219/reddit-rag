"""Postgres (ParadeDB) access."""

import psycopg

from reddit_rag.config import get_settings


def connect() -> psycopg.Connection:
    """Open a new connection. Use it in a `with` block so it gets closed.

    Simple on purpose. We can switch to a connection pool later if needed.
    """
    return psycopg.connect(get_settings().database_url, connect_timeout=3)


def ping() -> None:
    """Raise an error if Postgres can't be reached."""
    with connect() as conn:
        conn.execute("SELECT 1")
