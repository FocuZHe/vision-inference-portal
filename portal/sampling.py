from __future__ import annotations

import hashlib
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

from portal.catalog import save_sample, sha256_file
from portal.config import Settings
from portal.db import Database
from portal.events import utc_stamp
from portal.storage import NoCapacity, check_writable, image_type


SAMPLE_POOL_LIMIT = 512 * 1024**2
DAILY_BYTE_LIMIT = 1_750_000_000
DIRECTED_REASONS = frozenset({"low_confidence", "error", "multi_target"})
logger = logging.getLogger(__name__)


def sample_from_log(db: Database, settings: Settings, media: dict, event: dict) -> UUID | None:
    try:
        relative = Path(media["relative_path"])
        root_index = media.get("root_index", 0)
        if relative.is_absolute() or ".." in relative.parts or not relative.name:
            raise ValueError("media reference must stay relative to an approved root")
        if type(root_index) is not int or not 0 <= root_index < len(settings.historical_roots):
            raise ValueError("media root is unavailable")
        key = media["frame_key"]
        if not isinstance(key, str):
            raise ValueError("media frame key must be a string")
        captured_at = utc_stamp(media["captured_at"])
        reasons = media.get("reasons", [])
        if not isinstance(reasons, list) or any(not isinstance(reason, str) or reason not in DIRECTED_REASONS for reason in reasons):
            raise ValueError("invalid media sampling reasons")
        path = settings.historical_roots[root_index] / relative
        if not path.resolve().is_relative_to(settings.historical_roots[root_index]):
            raise ValueError("media reference escaped its approved root")
        return admit(db, settings, path, event["source"], key, captured_at, set(reasons))["sample_id"]
    except (KeyError, TypeError, ValueError, OSError, NoCapacity) as error:
        logger.warning("sample unavailable for event %s (%s)", event["event_id"], type(error).__name__)
        return None


def decide(frame_key: str, captured_at: datetime, source: str, reasons: set[str]) -> tuple[bool, bool]:
    # The source and hour keep the stable 1% selection independent across capture strata.
    hour = captured_at.replace(minute=0,second=0,microsecond=0).isoformat()
    identity = hashlib.sha256(f"{source}/{hour}/{frame_key}".encode()).digest()
    return int.from_bytes(identity[:8], "big") < (1 << 64) // 100, bool(reasons & DIRECTED_REASONS)


def admit(db: Database, settings: Settings, path: Path, source: str, frame_key: str, captured_at: datetime, reasons: set[str]) -> dict:
    if not source or not frame_key or len(source) > 200 or len(frame_key) > 200 or captured_at.tzinfo is None:
        raise ValueError("source, stable frame key and timezone are required")
    captured_local = captured_at.astimezone(ZoneInfo("Asia/Hong_Kong"))
    day = captured_local.date()
    baseline, directed = decide(frame_key,captured_local,source,reasons)
    if not baseline and not directed:
        return {"decision": "not_selected", "sample_id": None}
    source_file = path.resolve(strict=True)
    if not any(source_file.is_relative_to(root) for root in settings.historical_roots):
        raise ValueError("sample file is outside the approved read-only roots")
    if image_type(source_file) != "image/jpeg":
        raise ValueError("sample pool accepts JPEG frames")
    size = source_file.stat().st_size
    if not 0 < size <= 4 * 1024**2:
        raise ValueError("sample exceeds the frame size budget")
    digest = sha256_file(source_file)
    identity = f"{source}/{frame_key}"
    sample_source = "sampled" if settings.archive_media else "historical"
    owned_path = None
    try:
        with db.connect() as connection:
            connection.execute("SELECT pg_advisory_xact_lock(54043)")
            connection.execute("INSERT INTO sampling_budget(local_day) VALUES(%s) ON CONFLICT DO NOTHING", (day,))
            previous = connection.execute("SELECT decision,sample_id FROM sampling_admissions WHERE local_day=%s AND frame_key=%s", (day,identity)).fetchone()
            if previous:
                return previous
            budget = connection.execute("SELECT * FROM sampling_budget WHERE local_day=%s FOR UPDATE", (day,)).fetchone()
            decision = "baseline" if baseline and budget["baseline_frames"] < 2000 else "directed" if directed and budget["directed_frames"] < 5000 else "quota"
            sample_id = None
            if decision != "quota" and (not settings.archive_media or budget["admitted_bytes"] + size <= DAILY_BYTE_LIMIT):
                existing = connection.execute(
                    "SELECT id FROM samples WHERE source=%s AND content_sha256=%s FOR UPDATE", (sample_source, digest),
                ).fetchone()
                if existing:
                    sample_id = existing["id"]
                    decision = "duplicate"
                else:
                    reference = str(source_file)
                    if settings.archive_media:
                        check_writable(settings.data_dir,size)
                        pool_bytes = connection.execute("SELECT byte_size FROM sample_pool_usage WHERE singleton").fetchone()["byte_size"]
                        if pool_bytes + size > SAMPLE_POOL_LIMIT:
                            return {"decision":"quota","sample_id":None}
                        owned_path = _copy_sample(settings.data_dir, source_file, digest)
                        reference = owned_path.relative_to(settings.data_dir).as_posix()
                    row = save_sample(connection,sample_source,"image",source_file.name,digest,reference,size)
                    sample_id = row["id"]
                    connection.execute("UPDATE samples SET captured_at=%s,sample_reasons=%s WHERE id=%s",
                                       (captured_at,sorted(reasons & DIRECTED_REASONS | ({"random_baseline"} if baseline else set())),sample_id))
                    connection.execute(
                        """UPDATE sampling_budget SET baseline_frames=baseline_frames+%s,
                           directed_frames=directed_frames+%s,admitted_bytes=admitted_bytes+%s WHERE local_day=%s""",
                        (int(decision=="baseline"),int(decision=="directed"),size if settings.archive_media else 0,day),
                    )
            else:
                decision = "quota"
            connection.execute("INSERT INTO sampling_admissions VALUES(%s,%s,%s,%s)", (day,identity,sample_id,decision))
        return {"decision":decision,"sample_id":sample_id}
    except Exception:
        if owned_path:
            owned_path.unlink(missing_ok=True)
        raise


def _copy_sample(root: Path, source: Path, digest: str) -> Path:
    directory = root / "sample_pool"
    directory.mkdir(exist_ok=True)
    target = directory / f"{uuid4()}.jpg"
    pending = target.with_suffix(".part")
    try:
        with source.open("rb") as original, pending.open("xb") as copy:
            shutil.copyfileobj(original, copy, 256 * 1024)
        if sha256_file(pending) != digest:
            raise ValueError("source frame changed while sampling")
        os.replace(pending, target)
        return target
    finally:
        pending.unlink(missing_ok=True)
