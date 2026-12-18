from __future__ import annotations

import json
import os
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode

import httpx
from fastapi import HTTPException

from portal.platform_archive import HONG_KONG


async def optical_reader(path: str, **params) -> dict:
    socket = os.environ.get("PORTAL_OPTICAL_LOG_SOCKET")
    if not socket:
        raise HTTPException(503, "平台光电日志读取器暂未配置。")
    try:
        async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(uds=socket), timeout=35, trust_env=False) as client:
            response = await client.get(f"http://logs/{path}?{urlencode({k:v for k,v in params.items() if v is not None})}")
            if response.status_code == 422:
                raise HTTPException(422, "日志筛选参数无效。")
            return response.raise_for_status().json()
    except (httpx.HTTPError, ValueError) as error:
        raise HTTPException(503, "平台光电日志读取器暂不可用。") from error


def _inference_files(stream: str, day: date | None, page: int, size: int) -> dict:
    root = os.environ.get("PORTAL_REQUEST_LOG_ROOT")
    if not root:
        raise HTTPException(503, "预览和验收日志来源暂未配置。")
    rows = []
    dates = set()
    names = re.compile(rf"{re.escape(stream)}\.jsonl\.\d{{4}}-\d{{2}}-\d{{2}}")
    for file in Path(root).glob(f"{stream}.jsonl.*"):
        if not names.fullmatch(file.name) or file.is_symlink():
            continue
        try:
            with file.open("rb") as source:
                for line in source:
                    try:
                        row = json.loads(line)
                        moment = datetime.fromisoformat(row["event_time"])
                        if moment.utcoffset() is None:
                            continue
                        local = moment.astimezone(HONG_KONG).date()
                        dates.add(local.isoformat())
                        if day and local != day:
                            continue
                        fields = ("event_id", "request_id", "requested_version", "served_version", "input_kind",
                                  "frame_count", "http_status", "error_code", "service_latency_ms")
                        rows.append({**{key: row.get(key) for key in fields},
                                     "event_time": moment.astimezone(UTC).isoformat(), "source": "task4-serving"})
                    except (ValueError, KeyError, TypeError, AttributeError):
                        continue
        except FileNotFoundError:
            continue
    rows.sort(key=lambda row: row["event_time"], reverse=True)
    return {"rows": rows[(page - 1) * size:page * size], "total": len(rows), "days": sorted(dates, reverse=True),
            "page": page, "page_size": size}


def inference_log(db, stream: str, day: date | None, page: int, size: int) -> dict:
    if stream in ("preview", "validation"):
        return _inference_files(stream, day, page, size)
    with db.connect() as connection:
        dates = [entry["day"] for entry in connection.execute("""
            SELECT DISTINCT (event_time AT TIME ZONE 'Asia/Hong_Kong')::date AS day
            FROM inference_events WHERE workload=%s ORDER BY day DESC
        """, (stream,))]
        params = [stream]
        where = "WHERE workload=%s"
        if day:
            start = datetime.combine(day, datetime.min.time(), HONG_KONG).astimezone(UTC)
            end = start + timedelta(days=1)
            where += " AND event_day BETWEEN %s AND %s AND event_time >= %s AND event_time < %s"
            params.extend((start.date(), end.date(), start, end))
        events = connection.execute(f"""
            SELECT event_id,event_time,source,request_id,input_kind,frame_count,http_status,error_code,
                   requested_version,served_version,service_latency_ms
            FROM inference_events {where} ORDER BY event_time DESC,event_id DESC LIMIT %s OFFSET %s
        """, (*params, size, (page - 1) * size)).fetchall()
        total = connection.execute(f"SELECT count(*) AS count FROM inference_events {where}", params).fetchone()["count"]
    return {"rows": events, "total": total, "days": dates, "page": page, "page_size": size}
