from __future__ import annotations

import contextlib
import io
import os
import signal
import threading
import time
from pathlib import Path
from uuid import UUID

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(4096 * 4096))

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from portal.catalog import resolve_model, resolve_sample, sample_record, sha256_file
from portal.config import Settings
from portal.db import Database
from portal.jobs import claim, finish, recover_expired, renew
from portal.media import CFR, FRAME_STRIDE, MAX_FRAMES, normalize_video
from portal.storage import NoCapacity
from serving.detection_runtime import CONFIDENCE, CPU_PROVIDER, IMAGE_SIZE, _decode, _infer, _letterbox, _open_session


MIN_AP_SCORE = 0.001


def _session(connection, settings: Settings, model_id: str):
    row = connection.execute("SELECT * FROM model_versions WHERE model_id=%s AND family='detection'", (model_id,)).fetchone()
    if row is None:
        raise ValueError("detection model is unavailable")
    path = resolve_model(settings, row)
    return _open_session(path, CPU_PROVIDER, intra_op_threads=2, spinning=False), row["artifact_sha256"]


def _image(path: Path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("sample image could not be decoded")
    return image


def _input_size(session) -> int:
    shape = session.get_inputs()[0].shape
    if len(shape) != 4 or shape[2] != shape[3] or not isinstance(shape[2], int) or shape[2] <= 0:
        raise ValueError("this job needs a detector with a fixed square input")
    return shape[2]


def _predict(image, session, size: int, confidence: float = CONFIDENCE):
    if size == IMAGE_SIZE:
        return _infer(session, image, confidence_threshold=confidence)
    input_meta = session.get_inputs()[0]
    if input_meta.shape != [1, 3, size, size] or input_meta.type != "tensor(float)":
        raise ValueError("this job needs a single-frame FP32 detector")
    canvas, ratio, (pad_x, pad_y) = _letterbox(image, size)
    tensor = np.ascontiguousarray(canvas[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= np.float32(255)
    result = session.run(None, {input_meta.name: tensor})[0]
    return _decode(result, image.shape[1], image.shape[0], ratio,
                   (round(pad_x - .1), round(pad_y - .1)), confidence_threshold=confidence)


def _measure(image, session, size: int) -> tuple[list[dict], float]:
    started = time.perf_counter()
    boxes = [{"box": list(item.bboxXyxy), "label": item.label, "confidence": item.confidence}
             for item in _predict(image, session, size)]
    return boxes, (time.perf_counter() - started) * 1_000


def _check_lease(cancelled: threading.Event) -> None:
    if cancelled.is_set():
        raise RuntimeError("worker lease was lost")


def comparison(db: Database, settings: Settings, job: dict, cancelled: threading.Event) -> dict:
    payload = job["payload"]
    with db.connect() as connection:
        sample = sample_record(connection, UUID(payload["sample_id"]))
        if sample is None:
            raise ValueError("sample was removed")
        left, left_sha = _session(connection, settings, payload["left_model"])
        right, right_sha = _session(connection, settings, payload["right_model"])
    left_size, right_size = _input_size(left), _input_size(right)
    path = resolve_sample(settings, sample)
    if sha256_file(path) != sample["content_sha256"]:
        raise ValueError("sample bytes differ from its registered checksum")
    media_ref = None

    def detect(image, frame_index):
        _check_lease(cancelled)
        left_boxes, left_ms = _measure(image, left, left_size)
        right_boxes, right_ms = _measure(image, right, right_size)
        return {"index": frame_index, "pts_ms": frame_index * 1000 // CFR,
                "left": left_boxes, "right": right_boxes, "left_ms": left_ms, "right_ms": right_ms}

    if sample["kind"] == "image":
        image = _image(path)
        media = {"width": image.shape[1], "height": image.shape[0], "frame_count": 1, "fps": None}
        frames = [detect(image, 0)]
    else:
        media_ref = f"transcoded/{job['id']}-{job['lease_token']}.mp4"
        output = settings.data_dir / media_ref
        try:
            media = normalize_video(path, output, settings.data_dir)
            frames = []
            capture = cv2.VideoCapture(str(output))
            try:
                if not capture.isOpened():
                    raise ValueError("normalized video could not be opened")
                for frame_index in range(media["frame_count"]):
                    success, image = capture.read()
                    if not success:
                        raise ValueError("normalized video ended before all frames could be read")
                    if frame_index % FRAME_STRIDE == 0:
                        frames.append(detect(image, frame_index))
            finally:
                capture.release()
            if not 0 < len(frames) <= MAX_FRAMES:
                raise ValueError("comparison exceeds the inference frame budget")
        except Exception:
            output.unlink(missing_ok=True)
            raise
    return {
        "kind": sample["kind"], "backend": "CPUExecutionProvider", "precision": "FP32",
        "inference_stride": FRAME_STRIDE if media_ref else 1, "media_ref": media_ref, "media": media,
        "left_model": payload["left_model"], "right_model": payload["right_model"],
        "left_input": left_size, "right_input": right_size,
        "left_sha256": left_sha, "right_sha256": right_sha, "frames": frames,
    }


def _detections(gt: COCO, predictions: list[dict]) -> COCO:
    if predictions:
        return gt.loadRes(predictions)
    empty = COCO()
    empty.dataset = {**gt.dataset, "annotations": []}
    empty.createIndex()
    return empty


def score_detections(coco: dict, predictions: list[dict]) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = coco
        gt.createIndex()
        ap = COCOeval(gt, _detections(gt, predictions), "bbox")
        ap.evaluate()
        ap.accumulate()
        ap.summarize()
        fixed = COCOeval(gt, _detections(gt, [row for row in predictions if row["score"] >= CONFIDENCE]), "bbox")
        fixed.params.iouThrs = np.array([0.5])
        fixed.params.areaRng = [[0, 1e10]]
        fixed.params.areaRngLbl = ["all"]
        fixed.evaluate()
    tp = fp = positives = 0
    for image in fixed.evalImgs:
        if image is None:
            continue
        useful = ~image["dtIgnore"][0].astype(bool)
        matched = image["dtMatches"][0] > 0
        tp += int(np.count_nonzero(matched & useful))
        fp += int(np.count_nonzero(~matched & useful))
        positives += int(np.count_nonzero(~image["gtIgnore"].astype(bool)))
    return {
        "map_50_95": float(ap.stats[0]) if ap.stats[0] >= 0 else None,
        "ap50": float(ap.stats[1]) if ap.stats[1] >= 0 else None,
        "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / positives if positives else None,
        "tp": tp, "fp": fp, "fn": positives - tp,
        "decision_confidence": CONFIDENCE, "decision_iou": 0.5, "min_ap_score": MIN_AP_SCORE,
    }


def evaluation(db: Database, settings: Settings, job: dict, cancelled: threading.Event) -> dict:
    payload = job["payload"]
    dataset_id = UUID(payload["dataset_id"])
    with db.connect() as connection:
        dataset = connection.execute("SELECT * FROM datasets WHERE id=%s", (dataset_id,)).fetchone()
        model, digest = _session(connection, settings, payload["model_id"])
        rows = connection.execute(
            "SELECT m.image_id,s.* FROM dataset_members m JOIN samples s ON s.id=m.sample_id WHERE m.dataset_id=%s",
            (dataset_id,),
        ).fetchall()
    if dataset is None:
        raise ValueError("evaluation dataset missing")
    input_size = _input_size(model)
    coco = dataset["coco"]
    categories = [item["id"] for item in coco["categories"] if item["name"].casefold() in ("drone", "uav")]
    if len(categories) != 1 or len(coco["categories"]) != 1:
        raise ValueError("this detection model requires a single COCO category named drone or uav")
    metadata = {item["id"]: (item["width"], item["height"]) for item in coco["images"]}
    if set(metadata) != {item["image_id"] for item in rows}:
        raise ValueError("dataset is missing one or more registered samples")
    predictions = []
    for row in rows:
        _check_lease(cancelled)
        path = resolve_sample(settings, row)
        if sha256_file(path) != row["content_sha256"]:
            raise ValueError("dataset image failed integrity check")
        image = _image(path)
        if tuple(reversed(image.shape[:2])) != metadata[row["image_id"]]:
            raise ValueError("COCO dimensions differ from the registered image")
        for box in _predict(image, model, input_size, MIN_AP_SCORE):
            x1, y1, x2, y2 = box.bboxXyxy
            if x2 > x1 and y2 > y1:
                predictions.append({"image_id": row["image_id"], "category_id": categories[0],
                                    "bbox": [x1,y1,x2-x1,y2-y1], "score": box.confidence})
    return {
        **score_detections(coco, predictions), "dataset_id": str(dataset_id), "dataset_sha256": dataset["content_sha256"],
        "dataset_name": dataset["name"], "model_id": payload["model_id"], "model_sha256": digest,
        "image_count": len(rows), "annotation_count": len(coco["annotations"]), "image_coverage": 1.0,
        "backend": "CPUExecutionProvider", "model_precision": "FP32",
    }


def run_job(db: Database, settings: Settings, job: dict) -> None:
    cancelled = threading.Event()
    finished = threading.Event()

    def heartbeat() -> None:
        while not finished.wait(10):
            try:
                if renew(db, job["id"], job["lease_token"]):
                    continue
            except Exception as error:
                print(f"job {job['id']} lease renewal failed: {type(error).__name__}", flush=True)
            cancelled.set()
            return

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    outcome = None
    try:
        handler = comparison if job["kind"] == "comparison" else evaluation
        outcome = handler(db, settings, job, cancelled)
        published = finish(db, job["id"], job["lease_token"], outcome)
        if not published and outcome.get("media_ref"):
            (settings.data_dir / outcome["media_ref"]).unlink(missing_ok=True)
    except (ValueError, FileNotFoundError, NoCapacity) as error:
        finish(db, job["id"], job["lease_token"], None, str(error)[:200])
    except Exception as error:
        print(f"job {job['id']} failed: {type(error).__name__}", flush=True)
        finish(db, job["id"], job["lease_token"], None, "job execution failed")
    finally:
        finished.set()
        thread.join(timeout=1)


def main() -> None:
    settings = Settings.from_env()
    db = Database(settings.database_url)
    shutdown = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: shutdown.set())
    cv2.setNumThreads(1)
    next_recovery = 0.0
    while not shutdown.is_set():
        if time.monotonic() >= next_recovery:
            recover_expired(db)
            next_recovery = time.monotonic() + 15
        job = claim(db)
        if job:
            run_job(db, settings, job)
        else:
            shutdown.wait(1)


if __name__ == "__main__":
    main()
