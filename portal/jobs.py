from __future__ import annotations

import hashlib
import json
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from portal.db import Database, advance_revision


MAX_ATTEMPTS = 3
LEASE_SECONDS = 60


class JobConflict(ValueError):
    pass


def enqueue(connection, kind: str, payload: dict, key: str | None) -> dict:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    identity = key or hashlib.sha256(canonical.encode()).hexdigest()
    tagged = f"{kind}:{identity}"
    created = connection.execute(
        """INSERT INTO jobs(id,kind,idempotency_key,payload) VALUES (%s,%s,%s,%s)
           ON CONFLICT (idempotency_key) DO NOTHING RETURNING id,status""",
        (uuid4(), kind, tagged, Jsonb(payload)),
    ).fetchone()
    if created:
        advance_revision(connection)
        return created
    prior = connection.execute(
        "SELECT id,status,payload FROM jobs WHERE idempotency_key=%s", (tagged,)
    ).fetchone()
    if prior["payload"] != payload:
        raise JobConflict("idempotency key already used with different input")
    return {"id": prior["id"], "status": prior["status"]}


def recover_expired(db: Database) -> int:
    with db.connect() as connection:
        count = connection.execute(
            """UPDATE jobs SET status=CASE WHEN attempts >= %s THEN 'failed' ELSE 'queued' END,
                completed_at=CASE WHEN attempts >= %s THEN now() END,
                error=CASE WHEN attempts >= %s THEN 'worker lease expired' END,
                locked_at=NULL,lease_token=NULL,lease_expires_at=NULL
               WHERE status='running' AND lease_expires_at <= now()""",
            (MAX_ATTEMPTS, MAX_ATTEMPTS, MAX_ATTEMPTS),
        ).rowcount
        if count:
            advance_revision(connection)
        return count


def claim(db: Database) -> dict | None:
    with db.connect() as connection:
        if connection.execute("SELECT paused FROM worker_switch WHERE singleton FOR SHARE").fetchone()["paused"]:
            return None
        claimed = connection.execute(
            """UPDATE jobs SET status='running', attempts=attempts+1,
                locked_at=now(), lease_expires_at=now()+make_interval(secs => %s),
                lease_token=%s, error=NULL
               WHERE id=(SELECT id FROM jobs WHERE status='queued' AND attempts < %s
                         ORDER BY created_at,id FOR UPDATE SKIP LOCKED LIMIT 1)
               RETURNING id,kind,payload,lease_token,attempts""",
            (LEASE_SECONDS, uuid4(), MAX_ATTEMPTS),
        ).fetchone()
        if claimed:
            advance_revision(connection)
        return claimed


def renew(db: Database, job_id: UUID, lease_token: UUID) -> bool:
    with db.connect() as connection:
        return connection.execute(
            """UPDATE jobs SET lease_expires_at=now()+make_interval(secs => %s)
               WHERE id=%s AND lease_token=%s AND status='running' AND lease_expires_at>now()""",
            (LEASE_SECONDS, job_id, lease_token),
        ).rowcount == 1


def finish(db: Database, job_id: UUID, lease_token: UUID, result: dict | None, error: str | None = None) -> bool:
    with db.connect() as connection:
        updated = connection.execute(
            """UPDATE jobs SET status=%s,result=%s,error=%s,completed_at=now(),
               locked_at=NULL,lease_token=NULL,lease_expires_at=NULL
               WHERE id=%s AND lease_token=%s AND status='running' AND lease_expires_at>now()""",
            ("failed" if error else "succeeded", Jsonb(result) if result is not None else None, error,
             job_id, lease_token),
        ).rowcount
        if updated:
            advance_revision(connection)
        return updated == 1


def get_job(db: Database, kind: str, job_id: UUID) -> dict | None:
    with db.connect() as connection:
        return connection.execute(
            """SELECT id,kind,status,attempts,created_at,completed_at,result,error,payload
               FROM jobs WHERE id=%s AND kind=%s""", (job_id, kind),
        ).fetchone()
