from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Callable
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from psycopg.types.json import Jsonb

from portal.db import Database, advance_revision, event_partition
from portal.storage import check_database_budget


MAX_LINE = 256 * 1024
ANCHOR_BYTES = 512


@dataclass(frozen=True)
class Source:
    name: str
    path: Path
    adapter: str
    run_id: str = ""


@dataclass(frozen=True)
class IngestResult:
    accepted: int
    rejected: int
    byte_offset: int


def utc_stamp(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError("timestamp missing")
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("timestamp missing timezone")
    return result.astimezone(UTC)


def _integer(value, minimum=0, maximum=2**31 - 1):
    if value is None:
        return None
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("integer outside allowed range")
    return value


def _timing(value):
    if value is None:
        return None
    if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 86_400_000:
        raise ValueError("invalid timing")
    return float(value)


def _label(value):
    if value is None:
        return None
    if not isinstance(value, str) or not value or len(value) > 200 or "\0" in value:
        raise ValueError("invalid event identifier")
    return value


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def prediction_metadata(value: dict | None) -> dict | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("invalid prediction summary")
    result = {name: _integer(value[name]) for name in ("box_count","frames_with_boxes","scored_frames") if name in value}
    if "confidence_buckets" in value:
        counts = value["confidence_buckets"]
        if not isinstance(counts,list) or len(counts)!=10:
            raise ValueError("confidence summary requires ten counts")
        result["confidence_buckets"] = [_integer(count) for count in counts]
        if None in result["confidence_buckets"]:
            raise ValueError("confidence bucket counts cannot be empty")
    if result.get("frames_with_boxes") is not None and result.get("scored_frames") is not None and result["frames_with_boxes"]>result["scored_frames"]:
        raise ValueError("detection coverage exceeds tracked frames")
    return result or None


def normalize_event(data: dict, source: Source) -> dict:
    if source.adapter == "task4-soak":
        request_id = _label(data.get("requestId"))
        if not request_id or not source.run_id:
            raise ValueError("acceptance event missing request/run ID")
        event_time = utc_stamp(data.get("at"))
        data = {
            "event_time": event_time.isoformat(),
            "event_id": str(uuid5(NAMESPACE_URL, f"task4/{source.name}/{source.run_id}/{request_id}")),
            "request_id": request_id,
            "input_kind": "frame",
            "frame_count": 1,
            "input_width": data.get("width"),
            "input_height": data.get("height"),
            "http_status": data.get("status"),
            "error_code": data.get("errorCode"),
            "unhandled": data.get("unhandled", False),
            "service_latency_ms": data.get("latencyMs"),
            "end_to_end_ms": data.get("clientLatencyMs"),
        }
    elif source.adapter != "production-jsonl" or data.get("schema_version") != 1:
        raise ValueError("unsupported schema version")

    at = utc_stamp(data.get("event_time"))
    request_id = _label(data.get("request_id"))
    if not request_id:
        raise ValueError("request_id missing")
    mode = data.get("routing_mode", "unknown")
    kind = data.get("input_kind", "unknown")
    if mode not in ("active", "pinned", "legacy_body", "legacy_direct", "unknown"):
        raise ValueError("invalid routing mode")
    if kind not in ("frame", "batch", "video", "unknown"):
        raise ValueError("invalid input kind")
    digest = data.get("artifact_sha256")
    if digest is not None and (not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
        raise ValueError("invalid artifact SHA-256")
    summary = prediction_metadata(data.get("prediction_summary"))
    unhandled = data.get("unhandled", False)
    if type(unhandled) is not bool:
        raise ValueError("invalid unhandled flag")
    return {
        "event_day": at.date(), "event_time": at, "event_id": UUID(str(data.get("event_id"))),
        "workload": "acceptance" if source.adapter == "task4-soak" else "production",
        "source": source.name, "request_id": request_id, "input_kind": kind,
        "frame_count": _integer(data.get("frame_count")),
        "input_width": _integer(data.get("input_width"), 1), "input_height": _integer(data.get("input_height"), 1),
        "http_status": _integer(data.get("http_status"), 100, 599), "error_code": _label(data.get("error_code")),
        "unhandled": unhandled, "service_latency_ms": _timing(data.get("service_latency_ms")),
        "end_to_end_ms": _timing(data.get("end_to_end_ms")), "queue_ms": _timing(data.get("queue_ms")),
        "inference_ms": _timing(data.get("inference_ms")), "requested_version": _label(data.get("requested_version")),
        "served_version": _label(data.get("served_version")), "routing_mode": mode,
        "route_revision": _integer(data.get("route_revision"), maximum=2**63 - 1), "artifact_sha256": digest,
        "sample_id": UUID(str(data["sample_id"])) if data.get("sample_id") else None,
        "prediction_summary": Jsonb(summary) if summary is not None else None,
    }


def normalize_resource(data: dict, source: Source) -> tuple:
    return (
        utc_stamp(data.get("at")), source.name, _integer(data.get("gpuUsedMiB")),
        _integer(data.get("gpuUtilPercent"), maximum=100),
        _integer(data.get("containerMemoryBytes"), maximum=2**63 - 1),
        _label(data.get("health")), _integer(data.get("restartCount")),
    )


_EVENT_FIELDS = (
    "event_day", "event_time", "event_id", "workload", "source", "request_id", "input_kind",
    "frame_count", "input_width", "input_height", "http_status", "error_code", "unhandled",
    "service_latency_ms", "end_to_end_ms", "queue_ms", "inference_ms", "requested_version", "served_version",
    "routing_mode", "route_revision", "artifact_sha256", "sample_id", "prediction_summary",
)
_EVENT_COLUMNS = ", ".join(_EVENT_FIELDS)
_EVENT_VALUES = ", ".join(f"%({name})s" for name in _EVENT_FIELDS)

SUCCESS = "(http_status BETWEEN 200 AND 299 AND error_code IS NULL AND NOT unhandled)"
FAILURE = "(http_status >= 400 OR error_code IS NOT NULL OR unhandled)"
METRIC_FIELDS = f"""
    count(*) AS requests,
    count(*) FILTER (WHERE {SUCCESS}) AS successful_requests,
    count(frame_count) FILTER (WHERE {SUCCESS}) AS known_frame_requests,
    count(*) FILTER (WHERE {FAILURE}) AS errors,
    count(*) FILTER (WHERE NOT coalesce({SUCCESS}, false) AND NOT coalesce({FAILURE}, false)) AS unknown_status,
    sum(frame_count) FILTER (WHERE {SUCCESS}) AS success_frames,
    count(service_latency_ms) FILTER (WHERE {SUCCESS}) AS measured_latency,
    percentile_cont(ARRAY[0.5,0.95,0.99]) WITHIN GROUP (ORDER BY end_to_end_ms) FILTER (WHERE {SUCCESS}) AS end_to_end_ms,
    count(end_to_end_ms) FILTER (WHERE {SUCCESS}) AS known_end_to_end,
    percentile_cont(ARRAY[0.5,0.95,0.99]) WITHIN GROUP (ORDER BY service_latency_ms) FILTER (WHERE {SUCCESS}) AS service_latency_ms
"""


def _refresh_minutes(connection, events: list[dict]) -> None:
    minutes = sorted({row["event_time"].replace(second=0, microsecond=0) for row in events})
    if not minutes:
        return
    start, end = minutes[0], minutes[-1] + timedelta(minutes=1)
    connection.execute(
        f"""INSERT INTO metric_minutes
            SELECT date_trunc('minute', event_time) AS minute, workload, source,
                   coalesce(served_version, ''), routing_mode, input_kind, {METRIC_FIELDS}
            FROM inference_events
            WHERE event_day BETWEEN %(first)s AND %(last)s AND event_time >= %(start)s AND event_time < %(end)s
              AND source = ANY(%(sources)s::text[])
              AND date_trunc('minute', event_time) = ANY(%(minutes)s::timestamptz[])
            GROUP BY 1,2,3,4,5,6
            ON CONFLICT (minute,workload,source,served_version,routing_mode,input_kind) DO UPDATE SET
                requests=excluded.requests, successful_requests=excluded.successful_requests, known_frame_requests=excluded.known_frame_requests,
                errors=excluded.errors, unknown_status=excluded.unknown_status, success_frames=excluded.success_frames,
                measured_latency=excluded.measured_latency, end_to_end_ms=excluded.end_to_end_ms,
                known_end_to_end=excluded.known_end_to_end, service_latency_ms=excluded.service_latency_ms
        """,
        {"first": start.date(), "last": end.date(), "start": start, "end": end, "minutes": minutes,
         "sources": sorted({row["source"] for row in events})},
    )


def _anchor(reader, offset: int) -> str:
    length = min(offset, ANCHOR_BYTES)
    reader.seek(offset - length)
    return hashlib.sha256(reader.read(length)).hexdigest()


def _insert_events(connection, events: list[dict]) -> int:
    if not events:
        return 0
    for day in sorted({row["event_day"] for row in events}):
        event_partition(connection, day)
    with connection.cursor() as cursor:
        cursor.executemany(
            f"INSERT INTO inference_events ({_EVENT_COLUMNS}) VALUES ({_EVENT_VALUES}) ON CONFLICT DO NOTHING", events,
        )
        inserted = cursor.rowcount
    if inserted:
        _refresh_minutes(connection, events)
    return inserted


def record_gateway_events(db: Database, payloads: list[dict]) -> None:
    source = Source("portal_gateway", Path(), "production-jsonl")
    rows = [normalize_event(payload, source) for payload in payloads]
    with db.connect() as connection:
        connection.execute("SELECT pg_advisory_xact_lock(hashtext('portal:collector:portal_gateway'))")
        check_database_budget(connection)
        if _insert_events(connection, rows):
            advance_revision(connection)


def ingest_batch(db: Database, source: Source, limit: int = 500,
                 sample_media: Callable[[dict, dict], UUID | None] | None = None) -> IngestResult:
    if not 1 <= limit <= 5_000:
        raise ValueError("ingest batch size must be 1–5000")
    if source.adapter not in ("task4-soak", "task4-resources", "production-jsonl"):
        raise ValueError("unknown source adapter")
    with source.path.open("rb") as reader, db.connect() as connection:
        stat = os.fstat(reader.fileno())
        identity = f"{stat.st_dev}:{stat.st_ino}"
        connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"portal:collector:{source.name}",))
        prior = connection.execute(
            """SELECT generation, byte_offset, anchor_sha256 FROM collector_checkpoints
            WHERE source=%s AND generation LIKE %s ORDER BY observed_at DESC LIMIT 1""",
            (source.name, f"{identity}:%"),
        ).fetchone()
        if prior and prior["byte_offset"] <= stat.st_size and _anchor(reader, prior["byte_offset"]) == prior["anchor_sha256"]:
            generation, offset = prior["generation"], prior["byte_offset"]
        else:
            generation, offset = f"{identity}:{uuid4()}", 0
        events, resources, rejects = [], [], []
        reader.seek(offset)
        for _ in range(limit):
            start = offset
            raw = reader.readline(MAX_LINE + 1)
            if not raw:
                break
            oversized = len(raw) > MAX_LINE
            while len(raw) == MAX_LINE + 1 and not raw.endswith(b"\n"):
                raw = reader.readline(MAX_LINE + 1)
                oversized = True
            if not raw.endswith(b"\n"):
                break  # A writer may still be completing this line.
            offset = reader.tell()
            try:
                if oversized:
                    raise ValueError("line exceeds 256 KiB")
                payload = json.loads(raw, parse_constant=_invalid_constant)
                if not isinstance(payload, dict):
                    raise ValueError("JSON line must be an object")
                if source.adapter == "task4-resources":
                    resources.append(normalize_resource(payload, source))
                else:
                    event = normalize_event(payload, source)
                    if source.adapter == "production-jsonl":
                        now = datetime.now(UTC)
                        if event["event_time"] < now-timedelta(days=7) or event["event_time"] > now+timedelta(minutes=5):
                            raise ValueError("production event outside the accepted time range")
                        if sample_media and event["sample_id"] is None and isinstance(payload.get("media"), dict):
                            event["sample_id"] = sample_media(payload["media"], event)
                    events.append(event)
            except (ValueError, UnicodeError, TypeError, OverflowError) as error:
                rejects.append((source.name, generation, start, str(error)[:120]))

        if events or resources or rejects:
            check_database_budget(connection)
        event_count = _insert_events(connection, events)
        with connection.cursor() as cursor:
            if resources:
                cursor.executemany("INSERT INTO resource_samples VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING", resources)
                resource_count = cursor.rowcount
            else:
                resource_count = 0
            if rejects:
                cursor.executemany("INSERT INTO collector_rejections (source,generation,byte_offset,reason) VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING", rejects)
        accepted = event_count + resource_count
        if offset != (prior["byte_offset"] if prior and generation == prior["generation"] else -1):
            connection.execute(
                """INSERT INTO collector_checkpoints (source,generation,byte_offset,anchor_sha256,accepted,rejected)
                VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (source,generation) DO UPDATE SET
                byte_offset=excluded.byte_offset, anchor_sha256=excluded.anchor_sha256, observed_at=now(),
                accepted=collector_checkpoints.accepted+excluded.accepted, rejected=collector_checkpoints.rejected+excluded.rejected""",
                (source.name, generation, offset, _anchor(reader, offset), accepted, len(rejects)),
            )
        if accepted or rejects:
            advance_revision(connection)
        return IngestResult(accepted, len(rejects), offset)
