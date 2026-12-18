"""Read-only bridge for platform camera evidence and rate-limited online previews."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
import subprocess
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

import httpx
from anyio import CancelScope
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import Response

from portal.platform_archive import DIGEST, PlatformArchive, frame_row, learning_page, public_row
from portal.platform_clip import CLIP_SOURCE_FPS, MAX_CLIP_INPUT, ClipRequest, encode_clip
from portal.quality_preview import preview_demo, read_mp4, verify_mp4
from portal.video_detection import VideoStream, routes as video_detection_routes

MAX_JPEG = 2 * 1024**2
PRIVATE = {"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}
DRONE_LABELS = {"drone", "uav", "uas", "quadcopter", "multirotor", "无人机"}


def _drone_label(value: object) -> bool:
    return isinstance(value, str) and value.strip().casefold() in DRONE_LABELS


def jpeg_size(data: bytes) -> tuple[int, int]:
    if not data.startswith(b"\xff\xd8\xff"):
        raise HTTPException(422, "预览输入必须是 JPEG。")
    offset = 2
    while offset + 8 < len(data) and data[offset] == 255:
        marker = data[offset + 1]
        if marker == 255:
            offset += 1
            continue
        size = int.from_bytes(data[offset + 2:offset + 4], "big")
        if size < 2 or offset + 2 + size > len(data) or marker in (0, 217, 218):
            break
        if marker in (192, 193, 194) and size >= 8:
            height = int.from_bytes(data[offset + 5:offset + 7], "big")
            width = int.from_bytes(data[offset + 7:offset + 9], "big")
            if 0 < width <= 2048 and 0 < height <= 2048 and width * height <= 1920 * 1080:
                return width, height
            break
        offset += 2 + size
    raise HTTPException(422, "JPEG 无法解析或尺寸超出预览限制。")


async def read_jpeg(request: Request) -> bytes:
    if request.headers.get("content-type", "").split(";", 1)[0] != "image/jpeg":
        raise HTTPException(415, "预览接口需要 image/jpeg。")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_JPEG:
            raise HTTPException(413, "JPEG 超出 2 MiB。")
        data.extend(chunk)
    return bytes(data)


def _index_tail(path: Path) -> list[dict]:
    """Ignore in-progress writes and read at most 128 KiB per camera."""
    with path.open("rb") as stream:
        offset = max(0, stream.seek(0, 2) - 128 * 1024)
        stream.seek(offset)
        data = stream.read(128 * 1024)
    lines = data.split(b"\n")[bool(offset):-1]
    records = deque(maxlen=100)
    for line in lines:
        row = frame_row(line, path.stem)
        if row:
            records.append(public_row(row))
    return list(reversed(records))


def _with_alerts(rows: list[dict], alerts: list[dict]) -> None:
    matches: dict[tuple, list] = {}
    for alert in alerts:
        try:
            box = alert["bboxNormalized"]
            x, y, width, height = (float(box[k]) for k in ("x", "y", "width", "height"))
            score = float(alert["confidence"])
            if not all(math.isfinite(v) for v in (x, y, width, height, score)):
                continue
            if min(x, y, score) < 0 or min(width, height) <= 0 or max(x + width, y + height, score) > 1.0001:
                continue
            key = (alert["rawRef"], alert["cameraId"], alert["streamEpoch"], alert["frameSequence"])
            matches.setdefault(key, []).append({
                "box": [x, y, min(1, x + width), min(1, y + height)], "confidence": score,
                "label": str(alert["classification"])[:80],
            })
        except (TypeError, ValueError, KeyError):
            continue
    for row in rows:
        row["platform_boxes"] = matches.get((f'sha256:{row["id"]}', row["camera"], row["epoch"], row["sequence"]), [])


def _with_truth(rows: list[dict], labels: list[dict]) -> None:
    matches: dict[str, list] = {}
    for label in labels:
        if label.get("verified") is not True:
            continue
        for item in label.get("boxes", []):
            reference = item.get("sourceRef", "").removeprefix("sha256:")
            if DIGEST.fullmatch(reference):
                matches.setdefault(reference, []).append(item)
    for row in rows:
        boxes = []
        for item in matches.get(row["id"], []):
            try:
                x1, y1, x2, y2 = item["box"]
                width, height = row["width"], row["height"]
                if (item.get("width", width) == width and item.get("height", height) == height
                        and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    boxes.append({"label": item["label"], "box": [x1, y1, x2, y2]})
            except (ValueError, TypeError, KeyError):
                continue
        row["ground_truth"] = boxes[:100]


def create_app() -> FastAPI:
    indexes = Path(os.environ["PORTAL_PLATFORM_INDEXES"])
    platform = os.environ["PORTAL_PLATFORM_ORIGIN"].rstrip("/")
    inference_url = os.environ["PORTAL_PREVIEW_URL"]
    if registry_path := os.environ.get("VISION_PREVIEW_REGISTRY"):
        path = Path(registry_path)
        records = json.loads(path.read_text(encoding="utf8"))["models"] if path.exists() else []
        detectors = [row for row in records if row["family"] == "detection"]
        model = next((row["modelId"] for row in detectors if row["role"] == "active"), "")
        configured = ",".join(row["modelId"] for row in detectors)
    else:
        model = os.environ["PORTAL_PREVIEW_MODEL"]
        task4_pair = ("yolo11n-dut-new", "yolo11n-dut-old")
        configured = os.environ.get("PORTAL_PREVIEW_MODELS", ",".join(task4_pair) if model in task4_pair else "")
    preview_models = list(dict.fromkeys([model, *(entry.strip() for entry in configured.split(",") if entry.strip())]))
    preview_models = [name for name in preview_models if name]
    preview_detector = None
    if artifact := os.environ.get("PORTAL_EXPOSURE_PREVIEW_ONNX"):
        from portal.preview_detector import D052_PREVIEW_VERSION, EXPOSURE_PREVIEW_VERSION, PreviewDetector

        existing = Path(artifact)
        artifacts = {EXPOSURE_PREVIEW_VERSION: existing}
        mixed = existing.with_name(f"{D052_PREVIEW_VERSION}.onnx")
        if mixed.is_file():
            artifacts[D052_PREVIEW_VERSION] = mixed
        preview_detector = PreviewDetector(artifacts)
        preview_models.extend(version for version in preview_detector.versions if version not in preview_models)
    quality_url = os.environ.get("PORTAL_QUALITY_URL")
    quality_demo = os.environ.get("PORTAL_QUALITY_DEMO")
    demo_video = None
    evidence_root = os.environ.get("PORTAL_PLATFORM_EVIDENCE")
    learning_log = os.environ.get("PORTAL_PLATFORM_LEARNING_LOG")
    archive = PlatformArchive(indexes, Path(evidence_root)) if evidence_root else None
    snapshot: dict = {}
    refreshed_at = float("-inf")
    snapshot_lock = asyncio.Lock()
    clip_lock = asyncio.Lock()
    quality_lock = asyncio.Lock()
    next_request = 0.0
    inflight = False

    @asynccontextmanager
    async def lifespan(instance):
        async with httpx.AsyncClient(trust_env=False, timeout=5, limits=httpx.Limits(max_connections=12)) as client:
            instance.state.client = client
            yield

    app = FastAPI(lifespan=lifespan, openapi_url=None, docs_url=None, redoc_url=None)
    app.include_router(video_detection_routes(
        Path(os.environ.get("PORTAL_VIDEO_WORK_DIR", "/tmp")),
        os.environ.get("PORTAL_VIDEO_INFERENCE_URL", "").rstrip("/"),
        os.environ.get("PORTAL_VIDEO_SOURCES") or "{}",
        preview_detector=preview_detector,
    ))

    async def platform_json(path: str) -> dict | None:
        try:
            response = await app.state.client.get(f"{platform}{path}", timeout=2)
            return response.raise_for_status().json()
        except (httpx.HTTPError, ValueError):
            return None

    async def collect() -> dict:
        nonlocal snapshot, refreshed_at
        rows = []
        unreadable = 0
        for path in sorted(indexes.glob("*.jsonl"))[:8]:
            try:
                rows.extend(_index_tail(path))
            except OSError:
                unreadable += 1
        rows.sort(key=lambda item: item["received_at"], reverse=True)
        health, alerts = await asyncio.gather(
            platform_json("/health"), platform_json("/api/v2/perception/optical-alerts?limit=100"),
        )
        _with_alerts(rows, (alerts or {}).get("items", []))
        truth_count = (health or {}).get("truth_labels", {}).get("count")
        truth = None
        if rows and truth_count:
            stamps = [row["capture_us"] for row in rows]
            truth = await platform_json(
                f"/api/v2/perception/truth-labels?limit=100&startAtUs={min(stamps)}&endAtUs={max(stamps)}",
            )
        _with_truth(rows, (truth or {}).get("labels", []))
        now = datetime.now(UTC)
        sources = [{"camera": item["camera_id"], "kind": item.get("channel"), "state": item.get("source_state")}
                   for item in (health or {}).get("video", []) if item.get("camera_id")]
        snapshot = {
            "observed_at": now.isoformat(), "platform_online": health is not None,
            "alerts_available": alerts is not None, "truth_labels": truth_count,
            "truth_available": truth_count == 0 or truth is not None,
            "archived_records": (health or {}).get("raw_video", {}).get("records"),
            "unreadable_indexes": unreadable, "frames": rows, "preview_model": model, "sources": sources,
        }
        refreshed_at = time.monotonic()
        return snapshot

    async def refresh() -> dict:
        async with snapshot_lock:
            if snapshot and time.monotonic() - refreshed_at < 1:
                return snapshot
            return await collect()

    async def evidence(digest: str) -> bytes:
        if not DIGEST.fullmatch(digest):
            raise HTTPException(404, "平台帧引用无效。")
        if archive:
            found = await asyncio.to_thread(archive.indexed, digest)
        else:
            found = any(row["id"] == digest for row in (await refresh())["frames"])
        if not found:
            raise HTTPException(404, "平台索引没有该帧记录。")
        try:
            async with app.state.client.stream("GET", f"{platform}/api/v2/perception/evidence/{digest}") as response:
                if response.status_code in (404, 410):
                    raise HTTPException(410, "平台原始帧已清理。")
                response.raise_for_status()
                data = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(data) + len(chunk) > MAX_JPEG:
                        raise HTTPException(413, "平台原始帧超出 2 MiB。")
                    data.extend(chunk)
        except httpx.HTTPError as error:
            raise HTTPException(502, "平台媒体接口暂不可用。") from error
        if hashlib.sha256(data).hexdigest() != digest or not data.startswith(b"\xff\xd8\xff"):
            raise HTTPException(502, "平台帧内容未通过媒体校验。")
        return bytes(data)

    async def infer(data: bytes, model_version: str | None = None) -> dict:
        nonlocal next_request, inflight
        version = model_version or model
        if not preview_models:
            raise HTTPException(503, "请先注册 ONNX 检测模型并重启服务。")
        if version not in preview_models:
            raise HTTPException(422, "该版本未启用展示识别。")
        width, height = jpeg_size(data)
        if inflight or time.monotonic() < next_request:
            raise HTTPException(429, "实时预览忙，请稍后重试。", headers={"Retry-After": "1"})
        inflight = True
        next_request = time.monotonic() + 0.5
        try:
            if preview_detector is not None and version in preview_detector.versions:
                frames, latency = await preview_detector.predict_frames(version, [data])
                result = {"modelVersion": version, "latencyMs": latency, "result": frames[0]}
            else:
                response = await app.state.client.post(inference_url, json={
                    "requestId": f"portal-preview-{uuid4()}", "modelVersion": version, "source": "eo",
                    "receivedAt": datetime.now(UTC).isoformat(), "imageBase64": base64.b64encode(data).decode("ascii"),
                })
                result = response.raise_for_status().json()
            if result.get("errorCode"):
                raise HTTPException(502, f"线上推理返回 {result['errorCode']}。")
            if result.get("modelVersion") != version:
                raise HTTPException(502, "推理服务返回的实际版本与选择不一致。")
            return {"width": width, "height": height, "model": result["modelVersion"], "latency_ms": result["latencyMs"],
                    "boxes": [{"box": item["bboxXyxy"], "label": item["label"], "confidence": item["confidence"]}
                              for item in result["result"]["boxes"]]}
        except (httpx.HTTPError, ValueError, KeyError) as error:
            raise HTTPException(502, "线上推理服务暂不可用。") from error
        finally:
            inflight = False

    @app.get("/platform")
    async def platform_frames(per_channel: int = Query(100, ge=1, le=100)):
        snapshot = await refresh()
        if per_channel == 100:
            return snapshot
        counts: dict[str, int] = {}
        rows = []
        for row in snapshot["frames"]:
            camera = row["camera"]
            counts[camera] = counts.get(camera, 0) + 1
            if counts[camera] <= per_channel:
                rows.append(row)
        return {**snapshot, "frames": rows}

    @app.get("/models")
    async def visual_models():
        return {"default": model, "versions": preview_models}

    @app.get("/platform/targets")
    async def platform_targets(limit: int = Query(12, ge=1, le=30)):
        if archive is None:
            raise HTTPException(503, "平台原图索引暂未配置。")
        alerts, truth = await asyncio.gather(
            platform_json("/api/v2/perception/optical-alerts?limit=100"),
            platform_json("/api/v2/perception/truth-labels?limit=100"),
        )
        detected = [item for item in (alerts or {}).get("items", []) if _drone_label(item.get("classification"))]
        verified = [
            {**item, "boxes": [box for box in item.get("boxes", []) if _drone_label(box.get("label"))]}
            for item in (truth or {}).get("labels", []) if item.get("verified") is True
        ]
        refs = [item.get("rawRef") for item in detected]
        refs.extend(box.get("sourceRef") for item in verified for box in item["boxes"])
        digests = list(dict.fromkeys(ref[7:] for ref in refs
                      if isinstance(ref, str) and ref.startswith("sha256:") and DIGEST.fullmatch(ref[7:])))[:500]
        rows = await asyncio.to_thread(archive.retained_frames, digests)
        _with_alerts(rows, detected)
        _with_truth(rows, verified)
        selected = {}
        for row in rows:
            if row["ground_truth"] or row["platform_boxes"]:
                selected.setdefault(row["id"], row)
            if len(selected) == limit:
                break
        return {"rows": list(selected.values()), "checked_at": datetime.now(UTC).isoformat(),
                "alerts_available": alerts is not None, "truth_available": truth is not None}

    @app.get("/platform/archive")
    async def platform_archive(
        camera: str | None = Query(None, pattern=r"^[A-Za-z0-9_.-]{1,128}$"),
        day: date | None = None, available: bool = True, page: int = Query(1, ge=1, le=500000),
        size: int = Query(24, ge=1, le=100), seek: datetime | None = None,
    ):
        if archive is None:
            raise HTTPException(503, "平台历史日志来源暂未配置。")
        if seek and seek.utcoffset() is None:
            raise HTTPException(422, "跳转时间必须包含时区。")
        try:
            result = await asyncio.to_thread(archive.page, camera, day, available, page, size, seek)
        except OSError as error:
            raise HTTPException(503, "平台原图索引暂不可读。") from error
        health, alerts = await asyncio.gather(
            refresh(), platform_json("/api/v2/perception/optical-alerts?limit=500"),
        )
        rows = result["rows"]
        _with_alerts(rows, (alerts or {}).get("items", []))
        truth = None
        if rows and health["truth_labels"]:
            stamps = [row["capture_us"] for row in rows]
            truth = await platform_json(
                f"/api/v2/perception/truth-labels?limit=500&startAtUs={min(stamps)}&endAtUs={max(stamps)}",
            )
        _with_truth(rows, (truth or {}).get("labels", []))
        result["alerts_available"] = alerts is not None
        result["recent_alerts"] = len(alerts["items"]) if alerts is not None else None
        result["truth_labels"] = health["truth_labels"]
        return result

    @app.get("/platform/learning")
    async def platform_learning(page: int = Query(1, ge=1, le=100000), size: int = Query(25, ge=1, le=100)):
        if learning_log:
            try:
                return await asyncio.to_thread(learning_page, Path(learning_log), page, size)
            except OSError as error:
                raise HTTPException(503, "平台光学学习日志暂不可读。") from error
        raise HTTPException(503, "平台光学学习日志暂未配置。")

    @app.get("/platform/observations")
    async def observations(kind: Literal["alerts", "truth"] = "alerts", page: int = Query(1, ge=1, le=500000),
                           size: int = Query(40, ge=1, le=100)):
        route, key = ("optical-alerts", "items") if kind == "alerts" else ("truth-labels", "labels")
        source = await platform_json(f"/api/v2/perception/{route}?limit=500")
        if source is None:
            raise HTTPException(502, "平台检测或真值记录暂不可读。")
        rows = source.get(key, [])
        start = (page - 1) * size
        result = []
        for row in rows[start:start + size]:
            try:
                observed = datetime.fromisoformat(row["createdAt"])
                moment = observed.isoformat() if observed.utcoffset() is not None else None
            except (KeyError, ValueError, TypeError):
                moment = None
            result.append({"id": row.get("id") if kind == "alerts" else row.get("labelId"), "at": moment,
                           "label": row.get("classification") if kind == "alerts" else row.get("label"),
                           "status": row.get("status") if kind == "alerts" else None,
                           "confidence": row.get("confidence"), "verified": row.get("verified"),
                           "boxes": len(row.get("boxes", [])) if kind == "truth" else int(bool(row.get("bboxNormalized")))})
        return {"rows": result, "total": len(rows), "page": page, "page_size": size, "limited": len(rows) == 500}

    @app.get("/platform/{digest}/media")
    async def platform_media(digest: str):
        return Response(await evidence(digest), media_type="image/jpeg", headers=PRIVATE)

    @app.post("/platform/clip")
    async def platform_clip(data: ClipRequest):
        if clip_lock.locked():
            raise HTTPException(429, "正在生成另一段视频，请稍后重试。", headers={"Retry-After": "1"})
        async with clip_lock:
            frames = []
            total = 0
            for digest in data.frames:
                image = await evidence(digest)
                jpeg_size(image)
                total += len(image)
                if total > MAX_CLIP_INPUT:
                    raise HTTPException(413, "片段原图总大小超出 32 MiB。")
                frames.append(image)
            try:
                content = await asyncio.to_thread(encode_clip, frames)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                raise HTTPException(502, "无法将选中的留存帧生成 MP4。") from error
        return Response(content, media_type="video/mp4", headers={**PRIVATE, "X-Source-Frame-Rate": str(CLIP_SOURCE_FPS)})

    @app.post("/preview")
    async def preview(request: Request, model_version: str | None = None):
        return await infer(await read_jpeg(request), model_version)

    @app.get("/quality/demo")
    async def quality_demo_video():
        nonlocal demo_video
        if not quality_demo:
            raise HTTPException(503, "视频分拣样片暂未配置。")
        if demo_video is None:
            async with quality_lock:
                if demo_video is None:
                    try:
                        async with clip_lock:
                            demo_video = await asyncio.to_thread(preview_demo, Path(quality_demo))
                    except (OSError, ValueError, subprocess.SubprocessError) as error:
                        raise HTTPException(502, "无法准备工程样片。") from error
        return Response(demo_video, media_type="video/mp4", headers=PRIVATE)

    @app.post("/quality")
    async def quality_preview(request: Request):
        if not quality_url:
            raise HTTPException(503, "画质与异常服务暂未配置。")
        if quality_lock.locked():
            raise HTTPException(429, "正在分析另一段视频，请稍后重试。", headers={"Retry-After": "1"})
        async with quality_lock:
            raw = await read_mp4(request)
            try:
                async with clip_lock:
                    video = await asyncio.to_thread(verify_mp4, raw)
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
            try:
                response = await app.state.client.post(quality_url, timeout=36, headers={"X-Model-Version": "active"}, json={
                    "requestId": f"portal-preview-quality-{uuid4()}", "source": "eo",
                    "receivedAt": datetime.now(UTC).isoformat(), "videoBase64": base64.b64encode(raw).decode("ascii"),
                })
                payload = response.json()
                if response.is_error or payload.get("errorCode"):
                    status = 422 if payload.get("errorCode") == "INVALID_INPUT" else 502
                    raise HTTPException(status, f"画质服务返回 {payload.get('errorCode') or response.status_code}。")
                result = payload["result"]
                if result["schemaVersion"] != "shared.video-quality/1.0":
                    raise ValueError("unexpected quality result")
                return {"model": payload["modelVersion"], "pipeline": result["provenance"]["modelVersion"],
                        "video": video, "score": result["qualityScore"], "status": result["scoreStatus"],
                        "intervals": result["anomalies"], "limitations": result["limitations"],
                        "processing_ms": result["processingTimeMs"]}
            except (httpx.HTTPError, KeyError, ValueError, TypeError) as error:
                raise HTTPException(502, "画质与异常服务暂不可用。") from error

    @app.post("/platform/{digest}/preview")
    async def platform_preview(digest: str, model_version: str | None = None):
        return await infer(await evidence(digest), model_version)

    return app


async def bridge_reply(path: str, method: str = "GET", data: bytes | None = None, *,
                       content_type: str = "image/jpeg", timeout: int = 12) -> Response:
    socket = os.environ.get("PORTAL_VISUAL_SOCKET")
    if not socket:
        raise HTTPException(503, "实时识别与平台帧来源暂未配置。")
    try:
        async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(uds=socket), trust_env=False, timeout=timeout) as client:
            headers = {"Content-Type": content_type} if data is not None else {}
            result = await client.request(method, f"http://visual{path}", content=data, headers=headers)
    except httpx.HTTPError as error:
        raise HTTPException(502, "平台预览进程暂不可用。") from error
    headers = dict(PRIVATE)
    for name in ("Retry-After", "X-Source-Frame-Rate"):
        if name in result.headers:
            headers[name] = result.headers[name]
    return Response(result.content, status_code=result.status_code, media_type=result.headers.get("content-type"), headers=headers)


async def bridge_stream(path: str, request: Request) -> Response:
    socket = os.environ.get("PORTAL_VISUAL_SOCKET")
    if not socket:
        raise HTTPException(503, "视频检测桥接尚未配置。")
    client = httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(uds=socket), trust_env=False,
                               timeout=httpx.Timeout(35, read=55))
    try:
        headers = {name: request.headers[name] for name in ("content-type", "content-length") if name in request.headers}
        upstream = client.build_request("POST", f"http://visual{path}", content=request.stream(), headers=headers)
        response = await client.send(upstream, stream=True)
    except BaseException as error:
        with CancelScope(shield=True):
            await client.aclose()
        if isinstance(error, httpx.HTTPError):
            raise HTTPException(502, "视频检测桥接暂不可用。") from error
        raise

    async def close():
        try:
            await response.aclose()
        finally:
            await client.aclose()

    return VideoStream(response.aiter_bytes(), close, status_code=response.status_code,
                       media_type=response.headers.get("content-type"),
                       headers={**PRIVATE, "X-Accel-Buffering": "no"})
