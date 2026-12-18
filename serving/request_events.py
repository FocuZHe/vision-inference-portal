"""Emit only bounded request metadata from legacy direct inference routes."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone
from queue import Full, Queue
from threading import Thread
from uuid import uuid4


MARKER = "TASK4_REQUEST_EVENT "
INFERENCE_PATHS = {f"/infer/{kind}": kind for kind in ("frame", "batch", "video")}
IDENTIFIER = re.compile(r"[A-Za-z0-9_.:-]{1,200}")


def _identifier(value):
    return value if isinstance(value, str) and IDENTIFIER.fullmatch(value) else None


class RequestEvents:
    def __init__(self):
        self.queue = Queue(maxsize=512)
        self.enabled = os.environ.get("TASK4_REQUEST_EVENTS") == "1"
        self.dropped = 0
        self.directory = os.environ.get("VISION_EVENT_DIRECTORY")

    @contextmanager
    def running(self):
        thread = None
        if self.enabled:
            thread = Thread(target=self._write, name="task4-request-events", daemon=True)
            thread.start()
        try:
            yield
        finally:
            if thread is not None:
                try:
                    self.queue.put(None, timeout=0.2)
                except Full:
                    pass
                thread.join(timeout=1)

    def _write(self):
        while (event := self.queue.get()) is not None:
            try:
                line = json.dumps(event, separators=(",", ":"))
                if not self.directory:
                    print(MARKER + line, file=sys.stderr, flush=True)
                    continue
                day = event["event_time"][:10]
                path = Path(self.directory) / f"{event['stream']}.jsonl.{day}"
                if path.exists() and path.stat().st_size >= 128 * 1024**2:
                    self.dropped += 1
                    continue
                with path.open("a", encoding="utf8") as stream:
                    stream.write(line + "\n")
            except (OSError, ValueError):
                self.dropped += 1

    def add(self, kind: str, status: int, request_id, model, error=None, response=None):
        if not self.enabled:
            return
        event_id = str(uuid4())
        request_id = _identifier(request_id) or f"generated-{event_id}"
        if request_id.startswith("portal-preview-"):
            stream = "preview"
        elif request_id.startswith(("portal-telemetry-check-", "handoff-smoke-")):
            stream = "validation"
        else:
            stream = "production"
        event = {
            "schema_version": 1, "event_id": event_id, "event_time": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id, "input_kind": kind, "routing_mode": "legacy_direct", "stream": stream,
            "requested_version": _identifier(model), "http_status": status, "error_code": error,
        }
        if response is not None:
            event["service_latency_ms"] = response.latencyMs
            if not error:
                event["served_version"] = _identifier(response.modelVersion)
                if kind == "frame":
                    event["frame_count"] = 1
                elif isinstance(response.result.get("frames"), list):
                    event["frame_count"] = len(response.result["frames"])
        try:
            self.queue.put_nowait(event)
        except Full:
            self.dropped += 1
