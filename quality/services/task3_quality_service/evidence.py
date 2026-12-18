"""Select evidence on the decoded frame-index/FPS timeline, not live PTS."""
from __future__ import annotations

import math


def _number(value: object) -> float:
    if isinstance(value, bool):
        raise ValueError("boolean is not an evidence timestamp")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("numeric evidence timestamp required") from exc
    if not math.isfinite(number):
        raise ValueError("finite evidence timestamp required")
    return number


def select_evidence_time(start: float, end: float, rows: list[dict]) -> float:
    start, end = _number(start), _number(end)
    if not 0 <= start < end:
        raise ValueError("positive evidence interval required")
    samples = [_number(row.get("windowStartS")) for row in rows]
    candidates = [value for value in samples if start <= value < end]
    if not candidates:
        raise ValueError("no decoded sample inside the event interval")
    center = start + (end - start) / 2
    return min(candidates, key=lambda value: (abs(value - center), value))
