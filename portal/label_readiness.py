from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path


MAX_LOG_BYTES = 64 * 1024


def read_label_readiness(path: Path | None) -> dict | None:
    if path is None:
        return None
    try:
        if not path.is_file():
            return None
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            start = max(size - MAX_LOG_BYTES, 0)
            stream.seek(start)
            lines = stream.read(MAX_LOG_BYTES).splitlines()
    except OSError:
        return None
    for line in reversed(lines[1:] if start else lines):
        try:
            row = json.loads(line)
            summary = row["summary"]
            stamp = datetime.fromisoformat(row["at"])
            state = row["state"]
            boxes, labels = row["verifiedBoxes"], summary["truthLabels"]
            if (
                stamp.utcoffset() is not None
                and re.fullmatch(r"[a-z_]{1,48}", state)
                and type(boxes) is int and boxes >= 0
                and type(labels) is int and labels >= 0
            ):
                return {"observed_at": stamp.isoformat(), "state": state, "verified_boxes": boxes, "truth_labels": labels}
        except (KeyError, TypeError, ValueError, UnicodeError):
            continue
    return None
