import json

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from portal.visual_source import _index_tail, _with_alerts, _with_truth, create_app, jpeg_size


def test_platform_associations_keep_incomplete_records_and_unverified_labels_out(tmp_path):
    digest = "a" * 64
    ref = f"sha256:{digest}"
    data = {"format": "ads.v2.raw-video/1", "encoding": "jpeg", "cameraId": "visible",
            "sha256": digest, "rawRef": ref, "receivedAtUs": 1795690303433190,
            "streamEpoch": 2, "sequence": 4, "width": 100, "height": 80}
    index = tmp_path / "visible.jsonl"
    index.write_text(json.dumps(data) + "\n" + json.dumps({**data, "sequence": 5}))
    rows = _index_tail(index)
    assert [row["sequence"] for row in rows] == [4]
    alert = {"rawRef": ref, "cameraId": "visible", "streamEpoch": 2, "frameSequence": 4,
             "classification": "drone", "confidence": 0.9,
             "bboxNormalized": {"x": 0.25, "y": 0.25, "width": 0.25, "height": 0.25}}
    _with_alerts(rows, [alert, {**alert, "frameSequence": 5}])
    assert rows[0]["platform_boxes"] == [{"label": "drone", "confidence": 0.9, "box": [0.25, 0.25, 0.5, 0.5]}]
    box = {"sourceRef": ref, "box": [10, 20, 30, 40], "label": "drone", "width": 100, "height": 80}
    _with_truth(rows, [{"verified": False, "boxes": [box]},
                       {"verified": True, "boxes": [box, {**box, "width": 200}]}])
    assert rows[0]["ground_truth"] == [{"label": "drone", "box": [10, 20, 30, 40]}]


def test_preview_jpeg_checks_dimensions_before_live_inference():
    header = bytes.fromhex("ffd8ffc00008080438078001")
    assert jpeg_size(header) == (1920, 1080)
    with pytest.raises(HTTPException) as failure:
        jpeg_size(bytes.fromhex("ffd8ffc0000808ffff078001"))
    assert failure.value.status_code == 422


def test_target_feed_associates_new_alert_with_retained_frame(tmp_path, monkeypatch):
    digest = "a" * 64
    source = "sha256:" + digest
    monkeypatch.setenv("PORTAL_PLATFORM_INDEXES", str(tmp_path))
    monkeypatch.setenv("PORTAL_PLATFORM_EVIDENCE", str(tmp_path))
    monkeypatch.setenv("PORTAL_PLATFORM_ORIGIN", "http://platform")
    monkeypatch.setenv("PORTAL_PREVIEW_URL", "http://inference")
    monkeypatch.setenv("PORTAL_PREVIEW_MODEL", "yolo11n-dut-new")
    index = {"format": "ads.v2.raw-video/1", "encoding": "jpeg", "cameraId": "visible", "sha256": digest,
             "rawRef": source, "receivedAtUs": 1795690303433190, "streamEpoch": 2, "sequence": 4,
             "width": 100, "height": 80}
    (tmp_path / "visible.jsonl").write_text(json.dumps(index) + "\n")
    (tmp_path / f"{digest}.bin").touch()
    alerts = []

    def respond(request):
        if request.url.path.endswith("optical-alerts"):
            return httpx.Response(200, json={"items": alerts})
        return httpx.Response(200, json={"labels": []})

    app = create_app()
    with TestClient(app) as client:
        app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        assert client.get("/platform/targets").json()["rows"] == []
        alert = {"rawRef": source, "cameraId": "visible", "streamEpoch": 2, "frameSequence": 4,
                 "classification": "drone", "confidence": 0.9,
                 "bboxNormalized": {"x": .25, "y": .25, "width": .25, "height": .25}}
        alerts.extend([{**alert, "frameSequence": 5}, {**alert, "classification": "bird"}])
        assert client.get("/platform/targets").json()["rows"] == []
        alerts.append(alert)
        row, = client.get("/platform/targets").json()["rows"]
        assert row["id"] == digest
        assert len(row["platform_boxes"]) == 1 and row["ground_truth"] == []
        assert client.get("/models").json()["versions"] == ["yolo11n-dut-new", "yolo11n-dut-old"]
        assert client.post("/preview?model_version=unlisted", content=bytes.fromhex("ffd8ffc00008080438078001"),
                           headers={"Content-Type": "image/jpeg"}).status_code == 422
