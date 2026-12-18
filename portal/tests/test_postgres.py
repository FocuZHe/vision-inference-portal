import os
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from portal.cli import replay
from portal.config import ROOT, Settings
from portal.db import Database
from portal.events import Source, ingest_batch
from portal.jobs import JobConflict, claim, enqueue, finish, recover_expired
from portal.metrics import fetch_series


@pytest.fixture
def test_database(monkeypatch, tmp_path):
    url = os.environ.get("PORTAL_TEST_DATABASE_URL")
    if not url:
        pytest.skip("set PORTAL_TEST_DATABASE_URL to an isolated PostgreSQL database")
    args = conninfo_to_dict(url)
    schema = f"portal_test_{uuid4().hex}"
    admin = Database(url)
    with admin.connect() as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    try:
        # Alembic uses a URL and psycopg accepts PostgreSQL's options query parameter.
        from sqlalchemy.engine import make_url
        scoped_url = str(make_url(url).update_query_dict({"options": f"-csearch_path={schema}"}).render_as_string(hide_password=False))
        monkeypatch.setenv("PORTAL_DATABASE_URL", scoped_url)
        command.upgrade(Config(str(ROOT / "portal" / "alembic.ini")), "head")
        yield Database(make_conninfo(**args, options=f"-csearch_path={schema}")), Settings(scoped_url, tmp_path)
    finally:
        with admin.connect() as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def test_real_log_replay_and_sql_percentiles(test_database):
    from portal.cli import REPORT
    if not (REPORT / "soak.jsonl").exists():
        pytest.skip("historical acceptance files are not distributed")

    db, settings = test_database
    assert replay(db, settings, with_samples=False) == {"task4_linux_gpu_soak": 2880, "task4_gpu_resources": 2811}
    assert replay(db, settings, with_samples=False) == {"task4_linux_gpu_soak": 0, "task4_gpu_resources": 0}
    result = fetch_series(db, "acceptance", None, None, 480, 1800, None, None, None)
    assert result["summary"]["requests"] == 2880
    assert result["summary"]["end_to_end_ms"] == pytest.approx([71.38, 75.581, 83.6505])
    assert fetch_series(db, "production", None, None, 480, 1800, None, None, None)["summary"]["requests"] == 0
    from datetime import timedelta
    from portal.events import record_gateway_events
    from portal.maintenance import retain_database

    record_gateway_events(db, [{
        "schema_version": 1, "event_id": str(uuid4()), "event_time": (result["end"] - timedelta(seconds=1)).isoformat(),
        "request_id": "same-day-production", "http_status": 200,
    }])
    retain_database(db, result["end"] + timedelta(days=9))
    with db.connect() as connection:
        rows = connection.execute("SELECT workload, count(*) AS events FROM inference_events GROUP BY workload").fetchall()
    assert rows == [{"workload": "acceptance", "events": 2880}]
    assert fetch_series(db, "acceptance", None, None, 480, 1800, None, None, None)["summary"]["requests"] == 2880


def test_rotation_and_partial_line_and_lease_fencing(test_database, tmp_path: Path):
    db, _ = test_database
    path = tmp_path / "replay.jsonl"
    line = b'{"at":"2026-11-24T12:00:00+08:00","requestId":"one","status":200}'
    path.write_bytes(line)
    source = Source("rotation", path, "task4-soak", "rotation")
    assert ingest_batch(db, source).byte_offset == 0
    with path.open("ab") as stream:
        stream.write(b"\nmalformed\n")
    outcome = ingest_batch(db, source)
    assert (outcome.accepted, outcome.rejected) == (1, 1)
    path.write_bytes(line.replace(b"one", b"two") + b"\n")
    assert ingest_batch(db, source).accepted == 1

    with db.connect() as connection:
        item = enqueue(connection, "comparison", {"sample": "one"}, "stable")
        assert enqueue(connection, "comparison", {"sample": "one"}, "stable") == item
        with pytest.raises(JobConflict):
            enqueue(connection, "comparison", {"sample": "other"}, "stable")
    first = claim(db)
    with db.connect() as connection:
        connection.execute("UPDATE jobs SET lease_expires_at=now()-interval '1 second' WHERE id=%s", (first["id"],))
    assert recover_expired(db) == 1
    second = claim(db)
    assert second["id"] == first["id"] and second["lease_token"] != first["lease_token"]
    assert not finish(db, first["id"], first["lease_token"], {"stale": True})
    assert finish(db, second["id"], second["lease_token"], {"fresh": True})
