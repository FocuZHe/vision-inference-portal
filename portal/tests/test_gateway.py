import asyncio
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import Response
from fastapi.testclient import TestClient

from portal.gateway import GatewaySettings, Route, create_gateway
from portal.tests.test_postgres import test_database


UPSTREAM = "http://inference:8001"


def test_gateway_selects_upstream_and_passes_original_bytes():
    upstream = FastAPI()
    observed = []
    data = b"opaque\x00media-body\xff" * 80_000

    @upstream.post("/managed/infer/batch")
    async def receive(request: Request):
        assert request.headers["x-task4-internal-token"] == "internal-test"
        assert request.headers["x-task4-resolved-version"] == "new"
        assert request.headers["x-task4-routing-mode"] == "active"
        assert request.query_params.get("modelVersion") is None
        digest = hashlib.sha256()
        async for chunk in request.stream():
            digest.update(chunk)
        return Response(digest.hexdigest(), headers={"X-Task4-Served-Version": "new", "X-Task4-Frame-Count": "8"})

    app = create_gateway(
        GatewaySettings("test", "internal-test", frozenset({UPSTREAM})),
        lambda: {"detection": Route(UPSTREAM, 3, "new", "f" * 64, False)}, observed.append,
        httpx.ASGITransport(app=upstream),
    )
    with TestClient(app) as client:
        result = client.post("/infer/batch?modelVersion=active", content=data, headers={
            "X-Model-Version": "active", "X-Task4-Internal-Token": "untrusted", "X-Task4-Resolved-Version": "old",
        })
        assert result.status_code == 200
        assert result.text == hashlib.sha256(data).hexdigest()
        assert observed[-1]["served_version"] == "new"
        assert observed[-1]["frame_count"] == 8
        assert observed[-1]["route_revision"] == 3
        assert client.post("/infer/batch?modelVersion=old", content=data).status_code == 409
        assert observed[-1]["served_version"] is None
        assert client.post("/infer/batch?modelVersion=active", headers={"X-Model-Version": "different"}).status_code == 409
        assert client.get("/internal/routing").status_code == 403
        assert client.get("/internal/routing", headers={"X-Task4-Internal-Token": "internal-test"}).json()["inflight"] == {}


def test_maintenance_replies_without_contacting_upstream():
    app = create_gateway(GatewaySettings("test", "token", frozenset({UPSTREAM})),
                         lambda: {"detection": Route(UPSTREAM, 5, "new", None, True)})
    with TestClient(app) as client:
        result = client.post("/infer/frame", content=b"unused")
        assert result.status_code == 503
        assert result.headers["Retry-After"] == "3"


def test_legacy_cancel_reaches_the_previous_instance_while_it_drains():
    new = "http://candidate:8002"
    upstream = FastAPI()
    started = Event()
    released = Event()
    cancelled_hosts = set()
    routes = {"detection": Route(UPSTREAM, 1, "old", None, False)}

    @upstream.post("/managed/infer/frame")
    async def frame(request: Request):
        await request.body()
        started.set()
        assert await asyncio.to_thread(released.wait, 5)
        return Response(status_code=200)

    @upstream.post("/infer/cancel/{request_id}")
    async def cancel(request_id: str, request: Request):
        cancelled_hosts.add(request.url.hostname)
        if request.url.hostname == "inference":
            released.set()
        return {"requestId": request_id, "cancelled": True}

    app = create_gateway(GatewaySettings("test", "token", frozenset({UPSTREAM, new})),
                         lambda: routes.copy(), transport=httpx.ASGITransport(app=upstream))
    with TestClient(app) as client, ThreadPoolExecutor() as pool:
        ongoing = pool.submit(client.post, "/infer/frame?modelVersion=active", content=b"opaque")
        assert started.wait(2)
        routes["detection"] = Route(new, 2, "new", None, False)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            state = client.get("/internal/routing", headers={"X-Task4-Internal-Token": "token"}).json()
            if state["routes"]["detection"]["revision"] == 2:
                break
            time.sleep(0.05)
        assert state["routes"]["detection"]["revision"] == 2
        assert state["inflight"] == {UPSTREAM: 1}
        assert client.post("/infer/cancel/req-01").json() == {"requestId": "req-01", "cancelled": True}
        assert ongoing.result(3).status_code == 200
        assert cancelled_hosts == {"inference", "candidate"}


def test_gateway_records_route_events_without_a_log_file(test_database):
    db, settings = test_database
    gateway = create_gateway(
        GatewaySettings("test", "token", frozenset({UPSTREAM}), db.url),
        lambda: {"detection": Route(UPSTREAM, 5, "new", None, True)},
    )
    with TestClient(gateway) as client:
        assert client.post("/infer/frame", headers={"X-Model-Version": "active"}).status_code == 503
    with db.connect() as connection:
        result = connection.execute("SELECT source,http_status,routing_mode FROM inference_events").fetchone()
    assert result == {"source": "portal_gateway", "http_status": 503, "routing_mode": "active"}
    assert not list(settings.data_dir.iterdir())
