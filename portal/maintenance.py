from __future__ import annotations

import re
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from psycopg import sql

from portal.config import Settings
from portal.db import Database, advance_revision, event_partition
from portal.sampling import SAMPLE_POOL_LIMIT
from portal.storage import CACHE_LIMIT_BYTES, directory_bytes


def retain_database(db: Database, now: datetime) -> None:
    cutoff = (now - timedelta(days=7)).date()
    acceptance_cutoff = (now - timedelta(days=365)).date()
    with db.connect() as connection:
        connection.execute("SET LOCAL lock_timeout = '2s'")
        changed = 0
        children = connection.execute(
            """SELECT child.relname FROM pg_inherits i JOIN pg_class child ON child.oid=i.inhrelid
               WHERE i.inhparent='inference_events'::regclass""",
        ).fetchall()
        for item in children:
            name = item["relname"]
            match = re.fullmatch(r"inference_events_(\d{8})",name)
            if not match:
                continue
            day = datetime.strptime(match[1],"%Y%m%d").date()
            if day >= cutoff:
                continue
            table = sql.Identifier(name)
            keep_acceptance = day >= acceptance_cutoff and connection.execute(
                sql.SQL("SELECT 1 FROM {} WHERE workload='acceptance' LIMIT 1").format(table)
            ).fetchone()
            if keep_acceptance:
                changed += connection.execute(
                    sql.SQL("DELETE FROM {} WHERE workload='production'").format(table)
                ).rowcount
            else:
                connection.execute(sql.SQL("DROP TABLE {}").format(table))
                changed += 1
        for day in range(3):
            event_partition(connection,now.date()+timedelta(days=day))
        changed += connection.execute("DELETE FROM metric_minutes WHERE minute < %s", (now-timedelta(days=365),)).rowcount
        connection.execute("DELETE FROM resource_samples WHERE observed_at < %s", (now-timedelta(days=365),))
        connection.execute("DELETE FROM collector_rejections WHERE observed_at < %s", (now-timedelta(days=180),))
        connection.execute("DELETE FROM collector_checkpoints WHERE observed_at < %s", (now-timedelta(days=180),))
        connection.execute("DELETE FROM sampling_budget WHERE local_day < %s", ((now-timedelta(days=30)).date(),))
        if changed:
            advance_revision(connection)


def _unlink_owned(root: Path, relative: str, directory: str) -> None:
    if Path(relative).is_absolute():
        raise ValueError("owned object reference must be relative")
    target = (root / relative).resolve()
    if not target.is_relative_to((root/directory).resolve()) or target.parent != (root/directory).resolve():
        raise ValueError("owned object reference escaped its directory")
    target.unlink(missing_ok=True)


def retain_media(db: Database, root: Path, now: datetime) -> None:
    cached = directory_bytes(root / "uploads") + directory_bytes(root / "transcoded")
    pressure = cached >= CACHE_LIMIT_BYTES * 0.9
    expiration = now - timedelta(hours=1)
    with db.connect() as connection:
        pool_bytes = connection.execute("SELECT byte_size FROM sample_pool_usage WHERE singleton").fetchone()["byte_size"]
        pool_pressure = pool_bytes >= SAMPLE_POOL_LIMIT * 0.98
        rows = connection.execute(
            """SELECT s.id,s.source,s.object_ref FROM samples s WHERE s.retention_class='fifo'
                 AND ((s.source='upload' AND (s.created_at < %s OR %s)) OR (%s AND s.source='sampled')
                      OR (s.source='historical' AND s.captured_at < %s))
                 AND NOT EXISTS(SELECT 1 FROM dataset_members d WHERE d.sample_id=s.id)
                 AND NOT EXISTS(SELECT 1 FROM jobs j WHERE j.status IN ('queued','running') AND j.payload->>'sample_id'=s.id::text)
                 ORDER BY coalesce(s.captured_at,s.created_at) LIMIT 500 FOR UPDATE SKIP LOCKED""",
            (expiration,pressure,pool_pressure,now-timedelta(days=30)),
        ).fetchall()
        for row in rows:
            connection.execute("DELETE FROM samples WHERE id=%s",(row["id"],))
        if rows:
            advance_revision(connection)
        video_results = connection.execute(
            """SELECT id,result->>'media_ref' AS reference FROM jobs WHERE kind='comparison' AND status='succeeded'
               AND (completed_at < %s OR %s) AND result->>'media_ref' IS NOT NULL
               ORDER BY completed_at LIMIT 500 FOR UPDATE SKIP LOCKED""", (expiration,pressure),
        ).fetchall()
        for video in video_results:
            connection.execute("UPDATE jobs SET result=(result-'media_ref')||'{\"media_expired\":true}'::jsonb WHERE id=%s", (video["id"],))
        if video_results:
            advance_revision(connection)
    for video in video_results:
        _unlink_owned(root,video["reference"],"transcoded")
    for row in rows:
        if row["source"] in ("upload", "sampled"):
            _unlink_owned(root,row["object_ref"],"uploads" if row["source"]=="upload" else "sample_pool")
    for directory in ("uploads","sample_pool"):
        for pending in (root/directory).glob("*.part"):
            if pending.is_file() and not pending.is_symlink() and pending.stat().st_mtime < expiration.timestamp():
                pending.unlink(missing_ok=True)


def maintenance_loop(settings: Settings) -> None:
    db=Database(settings.database_url)
    while True:
        now=datetime.now(UTC)
        try:
            retain_database(db,now)
            retain_media(db,settings.data_dir,now)
        except Exception as error:
            print(f"maintenance deferred ({type(error).__name__})",flush=True)
        time.sleep(300)


if __name__ == "__main__":
    maintenance_loop(Settings.from_env())
