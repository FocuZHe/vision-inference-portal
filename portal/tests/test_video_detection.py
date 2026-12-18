import asyncio
import base64
import json
import shutil
import subprocess
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from portal import video_detection as video


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required")
def test_uploaded_video_processes_every_frame_through_the_final_partial_batch(tmp_path, monkeypatch):
    clip = tmp_path / "source.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=24",
         "-frames:v", "19", "-c:v", "libx264", str(clip)],
        check=True, timeout=15,
    )
    batch_sizes = []

    def inference(request):
        data = json.loads(request.content)
        assert request.url.path == "/infer/batch"
        images = data["framesBase64"]
        assert all(base64.b64decode(image).startswith(b"\xff\xd8") for image in images)
        batch_sizes.append(len(images))
        return httpx.Response(200, json={
            "modelVersion": "yolo11n-dut-new", "latencyMs": 10,
            "result": {"frames": [{"boxes": []} for _ in images]},
        })

    run_results = video._results

    async def results(_client, origin, model, frames, live, *, detector=None):
        async with httpx.AsyncClient(transport=httpx.MockTransport(inference)) as client:
            async for result in run_results(client, origin, model, frames, live, detector=detector):
                yield result

    monkeypatch.setattr(video, "_results", results)
    app = FastAPI()
    app.include_router(video.routes(tmp_path, "http://detector", "{}"))
    with TestClient(app) as client:
        response = client.post(
            "/visual/video-detection/run?model_version=yolo11n-dut-new", content=clip.read_bytes(),
        )
    assert response.status_code == 200
    events = [json.loads(line) for line in response.iter_lines()]
    assert events[-1] == {"type": "end", "processed": 19, "reason": "file_completed"}
    assert [event["frame"] for event in events[:-1]] == list(range(1, 20))
    assert events[-2]["pts_ms"] == pytest.approx(750, abs=0.2)
    assert batch_sizes == [8, 8, 3]
    assert list(tmp_path.iterdir()) == [clip]


def test_live_batches_preserve_a_frame_that_arrives_after_the_flush(monkeypatch):
    monkeypatch.setattr(video, "LIVE_BATCH_WAIT", 0.005)

    async def source():
        yield 0, b"first"
        await asyncio.sleep(0.03)
        yield 0.1, b"second"

    async def collect():
        return [batch async for batch in video._batches(source(), live=True)]

    assert asyncio.run(collect()) == [[(0, b"first")], [(0.1, b"second")]]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required")
def test_hls_input_yields_all_frames_in_source_order(tmp_path):
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=12",
         "-frames:v", "13", "-c:v", "libx264", "-g", "6", "-f", "hls", "-hls_time", "0.5",
         str(tmp_path / "live.m3u8")],
        check=True, timeout=15,
    )
    handler = partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        async def collect():
            source = f"http://127.0.0.1:{server.server_port}/live.m3u8"
            return [pts async for pts, _ in video.decoded_frames(source, "HLS")]

        try:
            timestamps = asyncio.run(collect())
        finally:
            server.shutdown()
            thread.join()
    assert len(timestamps) == 13
    assert timestamps == sorted(set(timestamps))
