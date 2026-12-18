from __future__ import annotations

from datetime import UTC, datetime, timedelta

from portal.db import Database
from portal.events import METRIC_FIELDS, SUCCESS


def _facts(row: dict, seconds: float) -> dict:
    covered = row["successful_requests"] == row["known_frame_requests"]
    return {
        **row,
        "fps": float(row["success_frames"] / seconds) if covered and row["success_frames"] is not None else None,
        "frame_count_complete": covered and row["requests"] > 0,
    }


def fetch_series(
    db: Database, workload: str, start: datetime | None, end: datetime | None,
    minutes: int, step: int, version: str | None, source: str | None, kind: str | None,
) -> dict:
    with db.connect() as connection:
        latest = connection.execute(
            "SELECT max(minute) AS latest FROM metric_minutes WHERE workload=%s", (workload,)
        ).fetchone()["latest"]
        if end is None and latest and workload == "acceptance":
            actual_last = connection.execute(
                """SELECT max(event_time) AS latest FROM inference_events
                   WHERE event_day=%s AND workload=%s AND event_time >= %s AND event_time < %s""",
                (latest.date(), workload, latest, latest + timedelta(minutes=1)),
            ).fetchone()["latest"]
            end = actual_last + timedelta(microseconds=1) if actual_last else latest + timedelta(minutes=1)
        end = end or datetime.now(UTC)
        start = start or end - timedelta(minutes=minutes)
        end, start = end.astimezone(UTC), start.astimezone(UTC)
        seconds = (end - start).total_seconds()
        if not 0 < seconds <= 86_400:
            raise ValueError("raw metric interval must be between zero and 24 hours")
        params = {
            "first": start.date(), "last": end.date(), "start": start, "end": end,
            "workload": workload, "version": version, "source": source, "kind": kind, "step": step,
        }
        where = """
            event_day BETWEEN %(first)s AND %(last)s AND event_time >= %(start)s AND event_time < %(end)s
            AND workload=%(workload)s AND (%(version)s::text IS NULL OR served_version=%(version)s)
            AND (%(source)s::text IS NULL OR source=%(source)s)
            AND (%(kind)s::text IS NULL OR input_kind=%(kind)s)
        """
        summary = connection.execute(f"SELECT {METRIC_FIELDS} FROM inference_events WHERE {where}", params).fetchone()
        series = connection.execute(
            f"""SELECT date_bin(make_interval(secs => %(step)s),event_time,%(start)s::timestamptz) AS bucket,
                        {METRIC_FIELDS}
                FROM inference_events WHERE {where} GROUP BY 1 ORDER BY 1""", params,
        ).fetchall()
        traffic = connection.execute(
            f"""SELECT routing_mode, requested_version, served_version,
                        count(*) AS requests, count(*) FILTER (WHERE {SUCCESS}) AS successful_requests,
                        sum(frame_count) FILTER (WHERE {SUCCESS}) AS success_frames
                FROM inference_events WHERE {where} GROUP BY 1,2,3 ORDER BY requests DESC,1,2,3""", params,
        ).fetchall()
        newest = connection.execute(
            f"SELECT max(event_time) AS observed_at, max(ingested_at) AS ingested_at FROM inference_events WHERE {where}", params
        ).fetchone()
        distribution = connection.execute(
            f"""SELECT sum((prediction_summary->>'scored_frames')::bigint) AS scored_frames,
                       sum((prediction_summary->>'frames_with_boxes')::bigint) AS frames_with_boxes,
                       sum((prediction_summary->>'box_count')::bigint) AS box_count,
                       ARRAY[{','.join(f"sum((prediction_summary->'confidence_buckets'->>{index})::bigint)" for index in range(10))}] AS confidence_buckets
                FROM inference_events WHERE {where} AND {SUCCESS} AND prediction_summary IS NOT NULL""", params,
        ).fetchone()
        sources = connection.execute(
            """SELECT source,sum(accepted) AS accepted,sum(rejected) AS rejected,max(observed_at) AS last_checkpoint
               FROM collector_checkpoints GROUP BY source ORDER BY source"""
        ).fetchall()
    return {
        "workload": workload, "start": start, "end": end, "step_seconds": step,
        "latest_available_minute": latest, "summary": _facts(summary, seconds),
        "series": [_facts(row, min(step, (end - row["bucket"]).total_seconds())) for row in series],
        "traffic": traffic, "freshness": newest, "collectors": sources, "predictions": distribution,
    }


def fetch_resources(db: Database, source: str, limit: int) -> list[dict]:
    with db.connect() as connection:
        return connection.execute(
            """SELECT * FROM (SELECT * FROM resource_samples WHERE source=%s
               ORDER BY observed_at DESC LIMIT %s) AS recent ORDER BY observed_at""", (source, limit)
        ).fetchall()


def fetch_minute_history(db: Database, workload: str, start: datetime, end: datetime, limit: int) -> list[dict]:
    with db.connect() as connection:
        return connection.execute(
            """SELECT * FROM metric_minutes WHERE workload=%s AND minute >= %s AND minute < %s
               ORDER BY minute DESC,source,served_version,input_kind,routing_mode LIMIT %s""",
            (workload, start, end, limit),
        ).fetchall()
