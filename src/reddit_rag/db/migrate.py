"""A tiny migration runner: applies the .sql files in `migrations/` in order.

Rules:
- Files are named with a number first so they sort correctly: 001_xxx.sql, 002_yyy.sql
- Each file runs once. Applied files are recorded in the `schema_migrations` table.
- Each file runs in its own transaction: if it fails, none of it is applied.
- Never edit a file that has already been applied. Add a new file instead.

Run it:
    uv run python -m reddit_rag.db.migrate
"""

import sys
from pathlib import Path

import psycopg

from reddit_rag.db import postgres

DEFAULT_DIR = Path("migrations")

CREATE_TRACKING_TABLE = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    filename   TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""


def pending_files(conn: psycopg.Connection, migrations_dir: Path) -> list[Path]:
    """SQL files in the folder that haven't been applied yet, in name order."""
    applied = {row[0] for row in conn.execute("SELECT filename FROM schema_migrations")}
    all_files = sorted(migrations_dir.glob("*.sql"))
    return [f for f in all_files if f.name not in applied]


def migrate(conn: psycopg.Connection, migrations_dir: Path = DEFAULT_DIR) -> list[str]:
    """Apply all pending migrations. Returns the names of the files applied."""
    with conn.transaction():
        conn.execute(CREATE_TRACKING_TABLE)

    applied_now = []
    for path in pending_files(conn, migrations_dir):
        # One transaction per file: the SQL and the "applied" record
        # succeed together or fail together.
        with conn.transaction():
            conn.execute(path.read_text())
            conn.execute("INSERT INTO schema_migrations (filename) VALUES (%s)", (path.name,))
        applied_now.append(path.name)
    return applied_now


def main() -> None:
    migrations_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR
    with postgres.connect() as conn:
        applied = migrate(conn, migrations_dir)
    if applied:
        for name in applied:
            print(f"applied  {name}")
    else:
        print("nothing to apply, database is up to date")


if __name__ == "__main__":
    main()
