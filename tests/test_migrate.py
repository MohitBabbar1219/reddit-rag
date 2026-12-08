"""Tests for the migration runner, against a real (throwaway) Postgres database."""

import psycopg
import pytest

from reddit_rag.db.migrate import migrate


def write(folder, name, sql):
    (folder / name).write_text(sql)


def table_exists(conn, table):
    row = conn.execute("SELECT to_regclass(%s)", (table,)).fetchone()
    return row[0] is not None


def test_applies_files_in_name_order(test_db, tmp_path):
    # 002 uses the table from 001, so this only works if 001 runs first
    write(tmp_path, "002_add_row.sql", "INSERT INTO things (name) VALUES ('a');")
    write(tmp_path, "001_create.sql", "CREATE TABLE things (name TEXT);")

    applied = migrate(test_db, tmp_path)

    assert applied == ["001_create.sql", "002_add_row.sql"]
    assert test_db.execute("SELECT count(*) FROM things").fetchone()[0] == 1


def test_running_twice_applies_nothing_new(test_db, tmp_path):
    write(tmp_path, "001_create.sql", "CREATE TABLE things (name TEXT);")
    migrate(test_db, tmp_path)

    assert migrate(test_db, tmp_path) == []


def test_only_new_files_are_applied(test_db, tmp_path):
    write(tmp_path, "001_create.sql", "CREATE TABLE things (name TEXT);")
    migrate(test_db, tmp_path)

    write(tmp_path, "002_more.sql", "CREATE TABLE more_things (name TEXT);")

    assert migrate(test_db, tmp_path) == ["002_more.sql"]


def test_failed_file_is_fully_rolled_back(test_db, tmp_path):
    write(tmp_path, "001_ok.sql", "CREATE TABLE good (id INT);")
    # First statement is fine, second is broken: neither should stick
    write(tmp_path, "002_broken.sql", "CREATE TABLE half (id INT); SELEC broken;")

    with pytest.raises(psycopg.errors.SyntaxError):
        migrate(test_db, tmp_path)

    assert table_exists(test_db, "good")  # 001 stays applied
    assert not table_exists(test_db, "half")  # 002 rolled back completely
    recorded = [r[0] for r in test_db.execute("SELECT filename FROM schema_migrations")]
    assert recorded == ["001_ok.sql"]  # 002 is not marked as applied
