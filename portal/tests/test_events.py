import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from portal.events import Source, normalize_event
from portal.service_observer import measure, read_snapshot


def test_acceptance_event_has_stable_identity_and_distinct_latency_fields():
    source = Source("fixture", Path("unused"), "task4-soak", "run-1")
    raw = {"at": "2026-11-24T01:02:03+08:00", "requestId": "same", "status": 200,
           "latencyMs": 9, "clientLatencyMs": 15, "width": 1920, "height": 1080}
    row = normalize_event(raw, source)
    assert row["event_time"].isoformat() == "2026-11-23T17:02:03+00:00"
    assert row["workload"] == "acceptance" and row["served_version"] is None
    assert row["service_latency_ms"] == 9 and row["end_to_end_ms"] == 15 and row["frame_count"] == 1
    assert row["event_id"] == normalize_event(raw, source)["event_id"]
    assert row["event_id"] != normalize_event(raw, Source("fixture", Path("unused"), "task4-soak", "run-2"))["event_id"]


def test_missing_time_zone_is_rejected():
    with pytest.raises(ValueError, match="timezone"):
        normalize_event({"at": "2026-11-24T01:02:03", "requestId": "x"}, Source("fixture", Path("unused"), "task4-soak", "run"))


def test_label_readiness_uses_latest_complete_summary(tmp_path):
    from portal.label_readiness import MAX_LOG_BYTES, read_label_readiness

    source = tmp_path / "optical-learning.jsonl"
    source.write_bytes(
        b"x" * MAX_LOG_BYTES
        + b'\n{"at":"2026-11-25T19:41:52Z","state":"blocked_no_verified_labels",'
        + b'"verifiedBoxes":0,"summary":{"truthLabels":0},"rawRoot":"/internal/path"}'
        + b'\n{"at":"2026-11-25T19:45:00Z","state":"started"}\n{"state":'
    )
    assert read_label_readiness(source) == {
        "observed_at": "2026-11-25T19:41:52+00:00",
        "state": "blocked_no_verified_labels",
        "verified_boxes": 0,
        "truth_labels": 0,
    }
    assert read_label_readiness(tmp_path / "missing.jsonl") is None


def test_service_snapshot_preserves_zero_and_distinguishes_stale_data(tmp_path):
    metrics = b"inference_latency_ms_count 0.0\ninference_latency_ms_sum 0.0\nprocess_rss_bytes 100\ngpu_memory_bytes NaN\n"
    transport = httpx.MockTransport(lambda _: httpx.Response(200, stream=httpx.ByteStream(metrics)))
    with httpx.Client(transport=transport) as client:
        snapshot = measure(client, "http://test/metrics")
    assert snapshot["available"]
    assert snapshot["requests_observed"] == 0 and snapshot["mean_latency_ms"] is None
    assert snapshot["process_rss_bytes"] == 100 and snapshot["visible_gpu_bytes"] is None

    path = tmp_path / "service.json"
    path.write_text(json.dumps(snapshot), encoding="utf-8")
    assert read_snapshot(path) == snapshot
    snapshot["observed_at"] = (datetime.now(UTC) - timedelta(minutes=2)).isoformat()
    path.write_text(json.dumps(snapshot), encoding="utf-8")
    assert read_snapshot(path) == {"available": False, "observed_at": snapshot["observed_at"]}
