"""Follow the task4 container log and expose a bounded JSONL spool to the collector."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID


MARKER = b"TASK4_REQUEST_EVENT "
MAX_LINE = 2048
DAILY_LIMIT = 128 * 1024**2
SPOOL_FILE = re.compile(r"(?:inference|preview|validation)\.jsonl\.(\d{4}-\d{2}-\d{2})")
FIELDS = (
    "schema_version", "event_id", "event_time", "request_id", "input_kind", "routing_mode",
    "requested_version", "served_version", "http_status", "error_code", "frame_count", "service_latency_ms",
)
FILES = {"production": "inference", "preview": "preview", "validation": "validation"}


def parse_line(raw: bytes) -> tuple[str, str, date, bytes] | None:
    stamp, _, message = raw.partition(b" ")
    if not message.startswith(MARKER) or len(raw) > MAX_LINE:
        return None
    try:
        docker_stamp = stamp.decode("ascii")
        docker_time = datetime.fromisoformat(docker_stamp)
        event = json.loads(message[len(MARKER):])
        day = datetime.fromisoformat(event["event_time"]).astimezone(timezone.utc).date()
        if docker_time.tzinfo is None or event.get("schema_version") != 1:
            return None
        UUID(event["event_id"])
        if event["routing_mode"] != "legacy_direct":
            return None
        filename = FILES[event["stream"]]
        if event["input_kind"] not in ("frame", "batch", "video"):
            return None
        data = {key: event[key] for key in FIELDS if key in event}
        return docker_stamp, filename, day, (json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n").encode()
    except (ValueError, TypeError, KeyError, OverflowError):
        return None


def prune(root: Path, oldest: date) -> None:
    for item in root.iterdir():
        matched = SPOOL_FILE.fullmatch(item.name)
        if matched and matched[1] < oldest.isoformat():
            item.unlink(missing_ok=True)


def follow(container: str, root: Path) -> None:
    checkpoint = root / ".docker-since"
    pending_checkpoint = root / ".docker-since.new"
    since = checkpoint.read_text().strip() if checkpoint.exists() else (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    last_day = None
    warned = set()
    with subprocess.Popen(
        ["/usr/bin/docker", "logs", "--follow", "--timestamps", "--since", since, container],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    ) as logs:
        while raw := logs.stdout.readline(MAX_LINE + 1):
            if not raw.endswith(b"\n"):
                while tail := logs.stdout.readline(MAX_LINE + 1):
                    if tail.endswith(b"\n"):
                        break
                continue
            parsed = parse_line(raw)
            if parsed is None:
                continue
            stamp, stream, day, data = parsed
            today = datetime.now(timezone.utc).date()
            oldest = today - timedelta(days=1)
            if last_day != today:
                prune(root, oldest)
                warned.clear()
                last_day = today
            if oldest <= day <= today:
                file = root / f"{stream}.jsonl.{day}"
                limit = DAILY_LIMIT if stream == "inference" else 4 * 1024**2
                if not file.exists() or file.stat().st_size + len(data) <= limit:
                    with file.open("ab") as out:
                        out.write(data)
                        out.flush()
                        os.fsync(out.fileno())
                elif file not in warned:
                    print(f"daily telemetry limit reached for {stream}", file=sys.stderr, flush=True)
                    warned.add(file)
            pending_checkpoint.write_text(stamp)
            pending_checkpoint.replace(checkpoint)
        raise SystemExit(logs.wait())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("container")
    parser.add_argument("spool", type=Path)
    args = parser.parse_args()
    follow(args.container, args.spool)
