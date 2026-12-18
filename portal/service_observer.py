from __future__ import annotations

import json
import math
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx


INTERVAL_SECONDS = 30
MAX_RESPONSE_BYTES = 64 * 1024
COUNTERS = frozenset({"inference_latency_ms_count", "inference_latency_ms_sum", "process_rss_bytes", "gpu_memory_bytes"})


def measure(client: httpx.Client, url: str) -> dict:
    observed_at = datetime.now(UTC).isoformat()
    try:
        data = bytearray()
        with client.stream("GET", url, headers={"Accept-Encoding": "identity"}) as response:
            response.raise_for_status()
            for chunk in response.iter_raw(chunk_size=4096):
                data.extend(chunk)
                if len(data) > MAX_RESPONSE_BYTES:
                    raise ValueError("metrics response exceeds the sampling budget")

        values = {}
        for line in data.decode("utf-8").splitlines():
            fields = line.split()
            if len(fields) >= 2 and fields[0] in COUNTERS:
                value = float(fields[1])
                if math.isfinite(value) and value >= 0:
                    values[fields[0]] = value

        observed = values["inference_latency_ms_count"]
        latency_sum = values.get("inference_latency_ms_sum")
        if not observed.is_integer():
            raise ValueError("observation count must be an integer")
        mean_latency = latency_sum / observed if observed and latency_sum is not None else None
        return {"available": True, "observed_at": observed_at, "requests_observed": int(observed),
                "mean_latency_ms": round(mean_latency, 3) if mean_latency is not None and math.isfinite(mean_latency) else None,
                "process_rss_bytes": values.get("process_rss_bytes"), "visible_gpu_bytes": values.get("gpu_memory_bytes")}
    except (httpx.HTTPError, ValueError, KeyError):
        return {"available": False, "observed_at": observed_at}


def read_snapshot(path: Path | None) -> dict | None:
    if path is None:
        return None
    try:
        with path.open("rb") as stream:
            payload = json.loads(stream.read(4096))
        observed_at = datetime.fromisoformat(payload["observed_at"])
        if datetime.now(UTC) - observed_at <= timedelta(seconds=INTERVAL_SECONDS * 3):
            return payload
        return {"available": False, "observed_at": observed_at.isoformat()}
    except (OSError, KeyError, TypeError, ValueError):
        return {"available": False, "observed_at": None}


def main() -> None:
    url = os.environ["PORTAL_SERVICE_METRICS_URL"]
    path = Path(os.environ["PORTAL_SERVICE_SNAPSHOT"])
    pending = path.with_suffix(".tmp")
    with httpx.Client(timeout=3, trust_env=False, follow_redirects=False) as client:
        while True:
            pending.write_text(json.dumps(measure(client, url)), encoding="utf-8")
            pending.replace(path)
            time.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
