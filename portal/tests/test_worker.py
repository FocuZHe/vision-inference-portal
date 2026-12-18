import shutil
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from threading import Event
from uuid import uuid4

import pytest

from portal.cli import replay
from portal.jobs import claim, enqueue, get_job
from portal.preflight import inspect_storage
from portal.storage import NoCapacity, check_writable
from portal.tests.test_postgres import test_database


def test_coco_known_answers():
    pytest.importorskip("pycocotools")
    pytest.importorskip("cv2")
    from portal.coco import validate_coco
    from portal.worker import score_detections

    dataset = {"images": [{"id": 0, "width": 100, "height": 100}], "categories": [{"id": 0, "name": "drone"}],
               "annotations": [{"id": 0, "image_id": 0, "category_id": 0, "bbox": [5,5,10,10]}]}
    dataset = validate_coco(dataset, {0: uuid4()})
    perfect = score_detections(dataset, [{"image_id": 0, "category_id": 0, "bbox": [5,5,10,10], "score": 0.9}])
    assert perfect["map_50_95"] == pytest.approx(1)
    assert perfect["precision"] == perfect["recall"] == 1
    empty = score_detections(dataset, [])
    assert (empty["tp"], empty["fp"], empty["fn"], empty["recall"]) == (0, 0, 1, 0)


def test_storage_preflight_allows_separate_directories_on_a_busy_disk(monkeypatch, tmp_path):
    existing = tmp_path / "serving"
    portal = tmp_path / "portal"
    existing.mkdir()
    (portal / "work").mkdir(parents=True)
    (portal / "pg").mkdir()
    gib = 1024**3
    monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(100*gib, 92*gib, 8*gib))
    assert inspect_storage(portal, existing)["free_bytes"] == 8*gib
    with pytest.raises(RuntimeError, match="free-space reserve"):
        inspect_storage(portal, existing, 9*gib)
    with pytest.raises(RuntimeError, match="dedicated directory"):
        inspect_storage(tmp_path, existing)
    check_writable(portal)
    with pytest.raises(NoCapacity, match="not enough space"):
        check_writable(portal, 8*gib)


def test_logged_media_association_and_review_retention(test_database):
    import json

    from portal import maintenance, sampling
    from portal.coco import import_dataset
    from portal.events import Source, ingest_batch

    db, settings = test_database
    approved = settings.data_dir / "approved"
    approved.mkdir()
    frame = approved / "probe.jpg"
    frame.write_bytes(b"\xff\xd8\xff\xe0test sample")
    settings = replace(settings, historical_roots=(approved,))
    now = datetime.now(UTC)
    event_id, unrelated_id = uuid4(), uuid4()
    media = {"relative_path": "probe.jpg", "frame_key": "capture-01", "captured_at": now.isoformat(), "reasons": ["error"]}
    event = {"schema_version": 1, "event_id": str(event_id), "request_id": "probe", "event_time": now.isoformat(), "media": media}
    escaped = {**event, "event_id": str(unrelated_id), "media": {**media, "relative_path": "../other.jpg"}}
    log_path = settings.data_dir / "live.jsonl"
    log_path.write_text(json.dumps(event) + "\n" + json.dumps(escaped) + "\n", encoding="utf-8")
    source = Source("production", log_path, "production-jsonl")
    hook = partial(sampling.sample_from_log, db, settings)
    assert ingest_batch(db, source, sample_media=hook).accepted == 2
    assert ingest_batch(db, source, sample_media=hook).accepted == 0
    with db.connect() as connection:
        rows = connection.execute("SELECT sample_id,event_id FROM inference_events").fetchall()
        mapping = {row["event_id"]: row["sample_id"] for row in rows}
        selected = mapping[event_id]
        assert selected and mapping[unrelated_id] is None
        ground_truth = {"images":[{"id":0,"width":100,"height":100}], "categories":[{"id":0,"name":"drone"}],
                        "annotations":[{"id":0,"image_id":0,"category_id":0,"bbox":[5,5,10,10]}]}
        import_dataset(connection, "known fixture", ground_truth, {0: selected})
    maintenance.retain_media(db, settings.data_dir, now + timedelta(days=60))
    with db.connect() as connection:
        sample = connection.execute("SELECT source,retention_class,object_ref FROM samples WHERE id=%s", (selected,)).fetchone()
        assert connection.execute("SELECT byte_size FROM sample_pool_usage WHERE singleton").fetchone()["byte_size"] == 0
    assert sample["source"] == "historical"
    assert sample["retention_class"] == "pinned"
    assert sample["object_ref"] == str(frame)
    assert frame.is_file() and not (settings.data_dir / "sample_pool").exists()


def test_comparison_runs_real_models_on_the_same_image_and_video(test_database, monkeypatch):
    from portal.cli import REPORT
    if not (REPORT / "soak.jsonl").exists():
        pytest.skip("historical acceptance files are not distributed")

    pytest.importorskip("pycocotools")
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg is required for the real video test")
    from portal import media, worker

    db, settings = test_database
    replay(db, settings)
    monkeypatch.setattr(media, "check_cache", lambda path, reserve: None)  # Sizes are tested separately on the disposable volume.
    with db.connect() as connection:
        for kind in ("image", "video"):
            item = connection.execute("SELECT id FROM samples WHERE kind=%s LIMIT 1", (kind,)).fetchone()
            enqueue(connection, "comparison", {"sample_id": str(item["id"]), "left_model": "yolo11n-dut-old", "right_model": "yolo11n-dut-new"}, str(uuid4()))
    results = {}
    for _ in range(2):
        job = claim(db)
        worker.run_job(db, settings, job)
        finished = get_job(db, "comparison", job["id"])
        assert finished["status"] == "succeeded", finished["error"]
        results[finished["result"]["kind"]] = finished["result"]
    assert len(results["image"]["frames"]) == 1
    video = results["video"]
    assert video["media"]["fps"] == 25 and video["media"]["frame_count"] == 250
    assert [entry["index"] for entry in video["frames"]] == list(range(0, 250, 5))
    assert (settings.data_dir / video["media_ref"]).is_file()

    from portal.catalog import resolve_sample
    from portal.coco import import_dataset

    with db.connect() as connection:
        sample = connection.execute("SELECT * FROM samples WHERE kind='image' LIMIT 1").fetchone()
        height, width = worker._image(resolve_sample(settings, sample)).shape[:2]
        coco = {
            "images": [{"id": 1, "width": width, "height": height}],
            "categories": [{"id": 1, "name": "drone"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [5, 5, 10, 10]}],
        }
        dataset = import_dataset(connection, "metric schema fixture", coco, {1: sample["id"]})
        enqueue(connection, "evaluation", {"dataset_id": str(dataset["id"]), "model_id": "yolo11n-dut-new"}, str(uuid4()))
    job = claim(db)
    worker.run_job(db, settings, job)
    evaluation = get_job(db, "evaluation", job["id"])
    assert evaluation["status"] == "succeeded", evaluation["error"]
    result = evaluation["result"]
    assert result["model_precision"] == "FP32"
    assert result["precision"] is None or 0 <= result["precision"] <= 1
