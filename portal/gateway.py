from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import os
import queue
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Event, Thread
from typing import Callable, Literal
from urllib.parse import quote, urlencode, urlsplit
from uuid import uuid4

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from portal.db import Database
from portal.events import prediction_metadata, record_gateway_events


logger = logging.getLogger(__name__)
_VERSION = re.compile(r"[A-Za-z0-9_.-]{1,200}\Z")
_HOP_HEADERS = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
                "transfer-encoding", "upgrade", "host", "expect"}


@dataclass(frozen=True)
class Route:
    endpoint: str
    revision: int
    version: str
    artifact_sha256: str | None
    maintenance: bool


@dataclass(frozen=True)
class GatewaySettings:
    environment: str
    internal_token: str
    allowed_endpoints: frozenset[str]
    database_url: str = ""

    @classmethod
    def from_env(cls) -> GatewaySettings:
        token = os.environ.get("TASK4_GATEWAY_TOKEN", "")
        endpoints = frozenset(item.strip().rstrip("/") for item in os.environ.get("PORTAL_UPSTREAM_ENDPOINTS", "").split(",") if item.strip())
        if not token or not endpoints:
            raise RuntimeError("configure gateway token and allowed upstream endpoints")
        for endpoint in endpoints:
            parsed = urlsplit(endpoint)
            if parsed.scheme != "http" or not parsed.hostname or not parsed.port or parsed.username or parsed.path or parsed.query or parsed.fragment:
                raise RuntimeError("upstream endpoints must be explicit private HTTP host and port pairs")
        return cls(os.environ.get("PORTAL_ROUTE_ENV", "production"), token, endpoints,
                   os.environ["PORTAL_DATABASE_URL"])


def load_routes(db: Database, environment: str) -> dict[str, Route]:
    with db.connect() as connection:
        rows = connection.execute(
            """SELECT r.deployment_unit,r.active_endpoint,r.revision,r.maintenance,m.model_id,m.artifact_sha256
               FROM serving_routes r JOIN release_bundles b ON b.id=r.active_bundle_id AND b.sealed_at IS NOT NULL
               JOIN release_bundle_members mbr ON mbr.bundle_id=r.active_bundle_id
                 AND mbr.role=CASE WHEN r.deployment_unit='quality' THEN 'quality_score' ELSE 'detection' END
               JOIN model_versions m ON m.model_id=mbr.model_id WHERE r.environment=%s""", (environment,)
        ).fetchall()
    return {row["deployment_unit"]: Route(row["active_endpoint"], row["revision"], row["model_id"],
                                            row["artifact_sha256"], row["maintenance"]) for row in rows}


class EventSpool:
    def __init__(self, db: Database):
        self.db = db
        self.pending: queue.Queue[dict] = queue.Queue(maxsize=2048)
        self.stopped = Event()
        self.listener = Thread(target=self._consume, daemon=True)
        self.overflow = 0
        self.failed = 0

    @property
    def dropped(self) -> int:
        return self.overflow + self.failed

    def submit(self, event: dict) -> None:
        try:
            self.pending.put_nowait(event)
        except queue.Full:
            self.overflow += 1

    def _consume(self) -> None:
        while not self.stopped.is_set() or not self.pending.empty():
            try:
                batch = [self.pending.get(timeout=0.5)]
            except queue.Empty:
                continue
            for _ in range(127):
                try:
                    batch.append(self.pending.get_nowait())
                except queue.Empty:
                    break
            try:
                record_gateway_events(self.db, batch)
            except Exception as error:
                self.failed += len(batch)
                logger.warning("gateway event batch was dropped (%s)", type(error).__name__)

    def close(self) -> None:
        self.stopped.set()
        self.listener.join(timeout=15)


def _model_selection(request: Request) -> tuple[str, str | None]:
    selectors = request.headers.getlist("X-Model-Version") + request.query_params.getlist("modelVersion")
    if len(set(selectors)) > 1 or any(not _VERSION.fullmatch(item) for item in selectors):
        raise ValueError("model selectors must agree")
    if not selectors:
        return "legacy_body", None
    return ("active" if selectors[0] == "active" else "pinned"), selectors[0]


def _forward_headers(headers) -> list[tuple[str, str]]:
    named = {value.strip().lower() for entry in headers.get_list("connection") for value in entry.split(",")} if isinstance(headers, httpx.Headers) else {
        value.strip().lower() for entry in headers.getlist("connection") for value in entry.split(",")
    }
    pairs = headers.multi_items() if isinstance(headers, httpx.Headers) else headers.items()
    return [(key, value) for key, value in pairs
            if key.lower() not in (_HOP_HEADERS | named | {"authorization", "cookie", "x-model-version"})
            and not key.lower().startswith("x-task4-")]


def _safe_header(headers: httpx.Headers, name: str) -> str | None:
    value = headers.get(name)
    return value if value and _VERSION.fullmatch(value) else None


def _prediction_header(headers: httpx.Headers) -> dict | None:
    value = headers.get("X-Task4-Prediction-Summary", "")
    if not value or len(value) > 1024:
        return None
    try:
        return prediction_metadata(json.loads(value))
    except (ValueError,TypeError):
        return None


def _stream_response(response: httpx.Response, on_complete: Callable[[int], None] | None = None) -> StreamingResponse:
    finished = False

    async def complete(status: int) -> None:
        nonlocal finished
        if not finished:
            finished = True
            try:
                if on_complete:
                    on_complete(status)
            finally:
                await response.aclose()

    async def relay():
        status = 499
        try:
            async for chunk in response.aiter_raw():
                yield chunk
            status = response.status_code
        finally:
            await complete(status)

    output = StreamingResponse(relay(), status_code=response.status_code, background=BackgroundTask(complete, 499))
    for key, value in _forward_headers(response.headers):
        output.headers.append(key, value)
    return output


def create_gateway(
    settings: GatewaySettings | None = None,
    route_loader: Callable[[], dict[str, Route]] | None = None,
    emit: Callable[[dict], None] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    settings = settings or GatewaySettings.from_env()
    if route_loader is None:
        db = Database(settings.database_url)
        route_loader = lambda: load_routes(db, settings.environment)
    routes: dict[str, Route] = {}
    counts: dict[str, int] = {}
    spool = EventSpool(Database(settings.database_url)) if settings.database_url and emit is None else None
    sink = emit or (spool.submit if spool else None)

    async def refresh() -> None:
        nonlocal routes
        next_routes = await run_in_threadpool(route_loader)
        routes = {unit: route for unit, route in next_routes.items() if route.endpoint in settings.allowed_endpoints}

    async def watcher() -> None:
        while True:
            try:
                await refresh()
            except Exception as error:
                logger.warning("route refresh failed (%s)", type(error).__name__)
            await asyncio.sleep(1)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            await refresh()
        except Exception as error:
            logger.warning("initial route read failed (%s)", type(error).__name__)
        if spool:
            spool.listener.start()
        observer = asyncio.create_task(watcher())
        try:
            async with httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(35, connect=3), trust_env=False) as client:
                app.state.client = client
                yield
        finally:
            observer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await observer
            if spool:
                await asyncio.to_thread(spool.close)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready(task: Literal["detection", "quality"] = "detection"):
        route = routes.get(task)
        if route and not route.maintenance:
            try:
                response = await app.state.client.get(f"{route.endpoint}/managed/ready", timeout=3,
                                                      headers={"X-Task4-Internal-Token": settings.internal_token})
                response.raise_for_status()
                result = response.json()
                if isinstance(result, dict) and result.get(f"{task}_model") == route.version:
                    return {"status": "ok"}
            except (httpx.HTTPError, ValueError):
                pass
        return JSONResponse({"status": "unavailable", "errorCode": "UNAVAILABLE"}, status_code=503,
                            headers={"Retry-After": "3"})

    @app.get("/metrics")
    @app.get("/docs")
    @app.get("/docs/oauth2-redirect")
    @app.get("/redoc")
    @app.get("/openapi.json")
    async def legacy_metadata(request: Request):
        route = routes.get("detection")
        if not route or route.maintenance:
            return JSONResponse({"errorCode": "UNAVAILABLE"}, status_code=503, headers={"Retry-After": "3"})
        client: httpx.AsyncClient = app.state.client
        upstream = client.build_request("GET", f"{route.endpoint}{request.url.path}", headers={"Accept-Encoding": "identity"}, timeout=5)
        try:
            response = await client.send(upstream, stream=True)
        except httpx.HTTPError:
            return JSONResponse({"errorCode": "UNAVAILABLE"}, status_code=502)
        return _stream_response(response)

    @app.get("/internal/routing")
    def routing(request: Request):
        if not hmac.compare_digest(request.headers.get("X-Task4-Internal-Token", "").encode(), settings.internal_token.encode()):
            return JSONResponse({"errorCode": "FORBIDDEN"}, status_code=403)
        return {"routes": {unit: vars(route) for unit, route in routes.items()}, "inflight": dict(counts),
                "dropped_events": spool.dropped if spool else 0}

    @app.post("/infer/cancel/{request_id}")
    async def cancel(request_id: str):
        path = f"/infer/cancel/{quote(request_id, safe='')}"
        endpoints = {*counts, *(route.endpoint for route in routes.values())}

        async def notify(endpoint: str) -> bool:
            try:
                response = await app.state.client.post(f"{endpoint}{path}", timeout=3)
                return response.is_success
            except httpx.HTTPError:
                return False

        if any(await asyncio.gather(*(notify(endpoint) for endpoint in endpoints))):
            return {"requestId": request_id, "cancelled": True}
        return JSONResponse({"requestId": request_id, "errorCode": "UNAVAILABLE"}, status_code=503,
                            headers={"Retry-After": "3"})

    @app.post("/infer/{operation}")
    async def forward(operation: Literal["frame", "batch", "video"], request: Request, task: Literal["detection", "quality"] = "detection"):
        started = time.perf_counter()
        event_id = str(uuid4())
        route = routes.get(task)
        try:
            mode, requested = _model_selection(request)
        except ValueError:
            return JSONResponse({"errorCode": "MODEL_VERSION_CONFLICT"}, status_code=409)

        def observe(status: int, response: httpx.Headers | None = None, error_code: str | None = None) -> None:
            if sink is None:
                return
            response = response or httpx.Headers()
            actual = _safe_header(response, "X-Task4-Served-Version")
            reported_request = _safe_header(response, "X-Task4-Body-Version") if mode == "legacy_body" else requested
            count = response.get("X-Task4-Frame-Count", "")
            latency = response.get("X-Task4-Service-Latency-Ms", "")
            request_id = response.get("X-Task4-Request-ID", "")
            sink({
                "schema_version": 1, "event_id": event_id, "event_time": datetime.now(UTC).isoformat(),
                "request_id": request_id if re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}",request_id) else event_id,
                "input_kind": operation, "http_status": status,
                "routing_mode": mode, "requested_version": reported_request, "served_version": actual,
                "route_revision": route.revision if route else None,
                "artifact_sha256": route.artifact_sha256 if route and actual else None,
                "error_code": error_code or _safe_header(response, "X-Task4-Error-Code"),
                "frame_count": int(count) if count.isdecimal() and len(count) < 7 else None,
                "service_latency_ms": float(latency) if re.fullmatch(r"\d{1,8}(?:\.\d{1,8})?", latency) else None,
                "end_to_end_ms": round((time.perf_counter() - started) * 1000, 3),
                "prediction_summary": _prediction_header(response),
            })

        if route is None or route.maintenance:
            observe(503, error_code="UNAVAILABLE")
            return JSONResponse({"errorCode": "UNAVAILABLE"}, status_code=503, headers={"Retry-After": "3"})
        if mode == "pinned" and requested != route.version:
            observe(409, error_code="MODEL_VERSION_NOT_SERVING")
            return JSONResponse({"errorCode": "MODEL_VERSION_NOT_SERVING"}, status_code=409)

        query = urlencode([(key, value) for key, value in request.query_params.multi_items() if key != "modelVersion"])
        url = f"{route.endpoint}/managed/infer/{operation}" + (f"?{query}" if query else "")
        headers = _forward_headers(request.headers)
        if not request.headers.get("accept-encoding"):
            headers.append(("Accept-Encoding", "identity"))
        headers += [("X-Task4-Internal-Token", settings.internal_token), ("X-Task4-Routing-Mode", mode),
                    ("X-Task4-Resolved-Version", route.version)]
        client: httpx.AsyncClient = app.state.client
        upstream = client.build_request("POST", url, headers=headers, content=request.stream())
        counts[route.endpoint] = counts.get(route.endpoint, 0) + 1

        def release() -> None:
            counts[route.endpoint] -= 1
            if not counts[route.endpoint]:
                counts.pop(route.endpoint)

        try:
            response = await client.send(upstream, stream=True)
        except (httpx.HTTPError, TimeoutError) as error:
            release()
            status = 504 if isinstance(error, (httpx.TimeoutException, TimeoutError)) else 502
            code = "TIMEOUT" if status == 504 else "UNAVAILABLE"
            observe(status, error_code=code)
            return JSONResponse({"errorCode": code}, status_code=status)
        except BaseException:
            release()
            raise

        def completed(status: int) -> None:
            release()
            observe(status, response.headers, "CANCELLED" if status == 499 else None)

        return _stream_response(response, completed)

    return app
