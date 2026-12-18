from __future__ import annotations

from contextlib import contextmanager
from datetime import date, timedelta

import psycopg
from psycopg import sql
from psycopg.rows import dict_row


class Database:
    def __init__(self, url: str):
        self.url = url

    @contextmanager
    def connect(self):
        with psycopg.connect(self.url, row_factory=dict_row, connect_timeout=5) as connection:
            connection.execute("SET LOCAL TIME ZONE 'UTC'")
            connection.execute("SET LOCAL statement_timeout = '10s'")
            yield connection


def event_partition(connection, day: date) -> None:
    name = f"inference_events_{day:%Y%m%d}"
    if connection.execute("SELECT to_regclass(%s) AS name", (name,)).fetchone()["name"] is not None:
        return
    connection.execute("SELECT pg_advisory_xact_lock(54041, %s)", (day.toordinal(),))
    connection.execute(
        sql.SQL("CREATE TABLE IF NOT EXISTS {} PARTITION OF inference_events FOR VALUES FROM ({}) TO ({})")
        .format(sql.Identifier(name), sql.Literal(day), sql.Literal(day + timedelta(days=1)))
    )


def advance_revision(connection) -> None:
    connection.execute("UPDATE portal_clock SET revision = revision + 1 WHERE singleton")
