from __future__ import annotations

import asyncio
import base64
import json
import math
import re
import shutil
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from anyio import CancelScope
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from portal.media import VIDEO_DEMUXERS
from portal.storage import InvalidUpload, NoCapacity, store_upload

if TYPE_CHECKING:
    from portal.preview_detector import PreviewDetector


JPEG_LIMIT = 2 * 1024**2
BATCH_SIZE = 8
LIVE_BATCH_WAIT = 0.25
FRAME_TIMEOUT = 12
PTS = re.compile(rb"showinfo.*?\bn:\s*\d+\s+pts:\s*\S+\s+pts_time:(\S+)")


class VideoError(RuntimeError):
    pass


class VideoStream(StreamingResponse):
    def __init__(self, content, close: Callable[[], Awaitable[None]], **kwargs):
        super().__init__(content, **kwargs)
        self.close = close

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with CancelScope(shield=True):
                try:
                    await self.body_iterator.aclose()
                finally:
                    await self.close()


def _sources(raw: str) -> dict[str, dict[str, str]]:
    sources = json.loads(raw)
    if not isinstance(sources, dict):
        raise ValueError("PORTAL_VIDEO_SOURCES must be a JSON object")
    result = {}
    for key, source in sources.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", key) or not isinstance(source, dict):
            raise ValueError("invalid video source configuration")
        label, url = source.get("label"), source.get("url")
        if not isinstance(label, str) or not label.strip() or not isinstance(url, str):
            raise ValueError("a video source needs a label and a URL")
        parsed = urlsplit(url)
        if parsed.scheme not in {"rtsp", "http", "https"} or not parsed.hostname:
            raise ValueError("video sources must be configured RTSP or HLS URLs")
        result[key] = {"label": label, "url": url, "protocol": "RTSP" if parsed.scheme == "rtsp" else "HLS"}
    return result


async def _frame_times(stderr: asyncio.StreamReader, times: asyncio.Queue) -> None:
    while line := await stderr.readline():
        match = PTS.search(line)
        if match:
            try:
                pts = float(match[1])
            except ValueError:
                pts = math.nan
            await times.put(pts)
    await times.put(None)


async def decoded_frames(source: str, protocol: str | None) -> AsyncIterator[tuple[float, bytes]]:
    if protocol == "RTSP":
        options = ["-protocol_whitelist", "tcp,rtp,udp", "-rtsp_transport", "tcp", "-timeout", "8000000", "-f", "rtsp"]
    elif protocol == "HLS":
        options = ["-protocol_whitelist", "http,https,tcp,tls,crypto", "-rw_timeout", "8000000", "-f", "hls"]
    else:
        options = ["-protocol_whitelist", "file", "-format_whitelist", VIDEO_DEMUXERS]
    decoder = await asyncio.create_subprocess_exec(
        "ffmpeg", "-hide_banner", "-loglevel", "info", "-nostats", "-nostdin", "-xerror",
        "-max_alloc", str(64 * 1024**2), *options, "-max_pixels", str(4096 * 2160),
        "-fflags", "+genpts", "-threads", "2", "-i", source, "-map", "0:v:0", "-an", "-sn", "-dn",
        "-filter_threads", "1", "-vf",
        # Capture source timing before assigning unique timestamps to the JPEG pipe.
        "scale=min(iw\\,1920):min(ih\\,1080):force_original_aspect_ratio=decrease:force_divisible_by=2,showinfo,setpts=N",
        "-fps_mode", "passthrough", "-enc_time_base", "filter", "-c:v", "mjpeg", "-q:v", "4", "-threads", "1",
        "-f", "image2pipe", "pipe:1",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, limit=JPEG_LIMIT,
    )
    times: asyncio.Queue[float | None] = asyncio.Queue(32)
    metadata = asyncio.create_task(_frame_times(decoder.stderr, times))
    try:
        while True:
            try:
                jpeg = await asyncio.wait_for(decoder.stdout.readuntil(b"\xff\xd9"), FRAME_TIMEOUT)
            except asyncio.IncompleteReadError as error:
                if error.partial:
                    raise VideoError("视频解码在一帧中间中断。") from error
                break
            except asyncio.LimitOverrunError as error:
                raise VideoError("解码后的画面超过推理接口大小限制。") from error
            pts = await asyncio.wait_for(times.get(), FRAME_TIMEOUT)
            if pts is None or not jpeg.startswith(b"\xff\xd8") or len(jpeg) > JPEG_LIMIT:
                raise VideoError("无法匹配解码帧和视频时间戳。")
            yield pts, jpeg
        if await asyncio.wait_for(decoder.wait(), FRAME_TIMEOUT):
            raise VideoError("视频解码中断。请检查文件或直播源的状态。")
    finally:
        with CancelScope(shield=True):
            metadata.cancel()
            await asyncio.gather(metadata, return_exceptions=True)
            if decoder.returncode is None:
                try:
                    decoder.kill()
                except ProcessLookupError:
                    pass
            await asyncio.gather(decoder.stdout.read(), decoder.stderr.read(), decoder.wait())


async def _batches(frames, live: bool):
    pending = None
    try:
        while True:
            if pending is None:
                pending = asyncio.create_task(anext(frames, None))
            first = await pending
            pending = None
            if first is None:
                return
            batch = [first]
            deadline = time.monotonic() + LIVE_BATCH_WAIT
            while len(batch) < BATCH_SIZE:
                pending = asyncio.create_task(anext(frames, None))
                if live:
                    done, _ = await asyncio.wait((pending,), timeout=max(0, deadline - time.monotonic()))
                    if not done:
                        break
                frame = await pending
                pending = None
                if frame is None:
                    yield batch
                    return
                batch.append(frame)
            yield batch
    finally:
        if pending is not None:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        await frames.aclose()


async def _results(
    client: httpx.AsyncClient, origin: str, model: str, frames, live: bool, *,
    detector: PreviewDetector | None = None,
):
    processed = 0
    first_pts = None
    first_timed_frame = 0
    started = time.monotonic()
    batch_stream = _batches(frames, live)
    try:
        async for batch in batch_stream:
            images = [base64.b64encode(jpeg).decode("ascii") for _, jpeg in batch]
            if detector is not None:
                detections, batch_latency = await detector.predict_frames(model, [jpeg for _, jpeg in batch])
            else:
                response = await client.post(f"{origin}/infer/batch", json={
                    "requestId": f"portal-preview-video-{uuid4()}", "modelVersion": model, "source": "eo",
                    "receivedAt": datetime.now(UTC).isoformat(), "framesBase64": images,
                })
                body = response.raise_for_status().json()
                detections = (body.get("result") or {}).get("frames", [])
                if body.get("errorCode") or body.get("modelVersion") != model:
                    raise VideoError("推理服务未返回与本批视频帧对应的结果。")
                batch_latency = body["latencyMs"]
            if len(detections) != len(batch):
                raise VideoError("推理服务未返回与本批视频帧对应的结果。")
            elapsed = time.monotonic() - started
            for (pts, _), image, detection in zip(batch, images, detections, strict=True):
                processed += 1
                boxes = [{"box": box["bboxXyxy"], "label": box["label"], "confidence": box["confidence"]}
                         for box in detection["boxes"]]
                media_time = None
                if math.isfinite(pts):
                    if first_pts is None:
                        first_pts, first_timed_frame = pts, processed
                    media_time = max(0, pts - first_pts)
                yield {
                    "type": "frame", "frame": processed,
                    "pts_ms": round(media_time * 1000, 1) if media_time is not None else None, "image": image,
                    "boxes": boxes, "model": model, "batch_size": len(batch), "batch_ms": batch_latency,
                    "processing_fps": round(processed / max(elapsed, 0.001), 2),
                    "media_fps": round((processed - first_timed_frame) / media_time, 2) if media_time else None,
                }
    finally:
        with CancelScope(shield=True):
            await batch_stream.aclose()
    if not processed:
        raise VideoError("视频没有可用画面。")
    yield {"type": "end", "processed": processed, "reason": "stream_ended" if live else "file_completed"}


def routes(
    data_dir: Path, origin: str, configured_sources: str, *, preview_detector: PreviewDetector | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/visual/video-detection")
    available = bool(origin and shutil.which("ffmpeg"))
    sources = _sources(configured_sources) if available else {}
    active = asyncio.Lock()

    @router.get("")
    async def options():
        return {"enabled": available, "sources": [
            {"id": key, "label": entry["label"], "protocol": entry["protocol"]}
            for key, entry in sources.items()
        ]}

    @router.post("/run")
    async def run(
        request: Request, model_version: str = Query(pattern=r"^[A-Za-z0-9_.-]{1,80}$"),
        source: str | None = Query(None, pattern=r"^[A-Za-z0-9_-]{1,48}$"),
    ):
        if not available:
            raise HTTPException(503, "视频逐帧检测尚未启用。")
        if source is not None and source not in sources:
            raise HTTPException(404, "该直播源未登记。")
        if active.locked():
            raise HTTPException(429, "已有一个视频检测任务正在处理。")
        await active.acquire()
        temporary = None
        try:
            if source is not None:
                entry = sources[source]
                uri, protocol = entry["url"], entry["protocol"]
            else:
                temporary = TemporaryDirectory(prefix="video-detection-", dir=data_dir)
                root = Path(temporary.name)
                _, ref, _ = await store_upload(root, request.stream(), "video")
                uri, protocol = str(root / ref), None
        except BaseException as error:
            try:
                if temporary:
                    temporary.cleanup()
            finally:
                active.release()
            if isinstance(error, InvalidUpload):
                raise HTTPException(413, str(error)) from error
            if isinstance(error, NoCapacity):
                raise HTTPException(507, str(error)) from error
            raise

        async def stream():
            try:
                async with httpx.AsyncClient(timeout=15, trust_env=False) as client:
                    frames = decoded_frames(uri, protocol)
                    detector = preview_detector if preview_detector and model_version in preview_detector.versions else None
                    results = _results(client, origin, model_version, frames, live=protocol is not None, detector=detector)
                    try:
                        async for result in results:
                            yield json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n"
                    finally:
                        with CancelScope(shield=True):
                            await results.aclose()
            except VideoError as error:
                yield json.dumps({"type": "error", "message": str(error)}) + "\n"
            except TimeoutError:
                yield json.dumps({"type": "error", "message": "等待视频帧超时。"}) + "\n"
            except (httpx.HTTPError, KeyError, TypeError, ValueError, OSError):
                yield json.dumps({"type": "error", "message": "视频解码或推理服务异常。"}) + "\n"
        async def close():
            try:
                if temporary:
                    temporary.cleanup()
            finally:
                active.release()

        return VideoStream(stream(), close, media_type="application/x-ndjson", headers={
            "Cache-Control": "no-store", "X-Accel-Buffering": "no",
        })

    return router
