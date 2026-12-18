from __future__ import annotations

import json
import logging
import os
import subprocess
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, Request

try:
    import orjson
except ImportError:  # pragma: no cover
    orjson = None

if orjson is not None:
    async def _read_json(self):
        if not hasattr(self, "_json"):
            self._json = orjson.loads(await self.body())
        return self._json

    Request.json = _read_json  # type: ignore[method-assign]
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from serving.contracts import InferenceRequest, InferenceResponse, http_status
from serving.detection_runtime import CPU_PROVIDER, CUDA_PROVIDER, DetectionRuntime
from serving.health import CircuitBreaker
from serving.inference import InferenceService
from serving.limits import Limits
from serving.managed import ManagedInferenceRequest, ManagedIngress, reported_request_id, reported_version, resolve_managed, summarize_detections
from serving.model_registry import ROOT, ModelRegistry, RegistryError
from serving.request_events import INFERENCE_PATHS, RequestEvents


def create_app(
    registry: ModelRegistry | None = None,
    runtimes: tuple | None = None,
    limits: Limits | None = None,
    *,
    detection=None,
    quality=None,
    clock=None,
    metrics_registry: CollectorRegistry | None = None,
) -> FastAPI:
    limits = limits or Limits()
    if limits.timeout_s == 2.0 and __import__("os").environ.get("TASK4_TIMEOUT_S"):
        limits = Limits(timeout_s=float(__import__("os").environ["TASK4_TIMEOUT_S"]))
    if runtimes is not None:
        detection = runtimes[0] if detection is None else detection
        if len(runtimes) > 1 and quality is None:
            quality = runtimes[1]
    managed = ManagedIngress.configured()
    custom_registry = os.environ.get("TASK4_MANAGED_REGISTRY") if managed else None
    if registry is None:
        directory = ROOT / "artifacts" / "registry"
        path = directory / "models.json"
        registry = ModelRegistry.load(custom_registry or (path if path.exists() else directory / "empty.json"))
    use_default_runtimes = detection is None
    if use_default_runtimes:
        detection = DetectionRuntime()
        if quality is None and managed and managed.quality:
            from serving.paired_quality import PairedQualityRuntime

            quality = PairedQualityRuntime(registry.records[managed.quality], registry.records[managed.event])
        elif quality is None and not managed and os.getenv("VISION_LOCAL_QUALITY") == "1":
            from serving.quality_runtime import QualityRuntime

            quality = QualityRuntime()
    provider = getattr(detection, "provider", CPU_PROVIDER)
    service = InferenceService(detection, quality, limits)
    breaker = CircuitBreaker(clock)
    request_events = RequestEvents()
    collectors = metrics_registry or CollectorRegistry()
    latency = Histogram("inference_latency_ms", "End-to-end inference latency in milliseconds", registry=collectors)
    queue_wait = Histogram("queue_wait_ms", "Queue wait before inference in milliseconds", registry=collectors)
    errors = Counter("inference_errors_total", "Inference responses with an error code", ["errorCode"], registry=collectors)
    rss = Gauge("process_rss_bytes", "Process resident memory in bytes", registry=collectors)
    dropped_events = Gauge("inference_request_events_dropped", "Request event records dropped by this process", registry=collectors)
    gpu = Gauge(
        "gpu_memory_bytes",
        "Total memory used on visible NVIDIA devices in bytes; zero for CPU and NaN if unavailable",
        registry=collectors,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if use_default_runtimes and provider == CUDA_PROVIDER and registry.records:
            model_id = managed.detection if managed else registry.active("detection").modelId
            if model_id:
                detection.warmup(model_id)
                logging.getLogger("uvicorn.error").info("Detection model %s warmed up with %s", model_id, provider)
        with request_events.running():
            yield

    app = FastAPI(title="Vision Inference API", lifespan=lifespan)
    app.state.service = service
    app.state.breaker = breaker
    app.state.registry = registry

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        payload = _error_payload(exc, "INVALID_INPUT")
        kind = INFERENCE_PATHS.get(request.url.path)
        if kind and request.method == "POST":
            request_events.add(kind, 400, payload["requestId"], payload["modelVersion"], "INVALID_INPUT")
        return JSONResponse(payload, status_code=400)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        try:
            registry.verify_active()
        except RegistryError as exc:
            code = "MODEL_MISSING" if "missing" in str(exc) else "UNAVAILABLE"
            return JSONResponse({"status": "unavailable", "errorCode": code}, status_code=503)
        if detection is None or not hasattr(registry, "verify_active"):
            return JSONResponse({"status": "unavailable", "errorCode": "UNAVAILABLE"}, status_code=503)
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics() -> Response:
        import psutil

        rss.set(psutil.Process().memory_info().rss)
        dropped_events.set(request_events.dropped)
        gpu.set(_gpu_memory_bytes() if provider == CUDA_PROVIDER else 0)
        return Response(generate_latest(collectors), media_type="text/plain; version=0.0.4")

    @app.post("/infer/cancel/{request_id}")
    def cancel(request_id: str) -> dict:
        service.cancel(request_id)
        return {"requestId": request_id, "cancelled": True}

    @app.post("/infer/frame")
    async def frame(request: InferenceRequest, task: str = "detection"):
        if request.imageBase64 is None:
            return _reject_direct(request, "frame")
        return await _infer(request, task, direct_kind="frame")

    @app.post("/infer/batch")
    async def batch(request: InferenceRequest, task: str = "detection"):
        if request.framesBase64 is None:
            return _reject_direct(request, "batch")
        return await _infer(request, task, direct_kind="batch")

    @app.post("/infer/video")
    async def video(request: InferenceRequest, task: str = "detection"):
        if request.videoBase64 is None and request.fixtureId is None:
            return _reject_direct(request, "video")
        return await _infer(request, task, direct_kind="video")

    def _reject_direct(request: InferenceRequest, kind: str):
        request_events.add(kind, 400, request.requestId, request.modelVersion, "INVALID_INPUT")
        return _rejected(request, "INVALID_INPUT")

    def _record_direct(request: InferenceRequest, kind: str | None, response: InferenceResponse, status: int):
        if kind is not None:
            request_events.add(kind, status, request.requestId, request.modelVersion, response.errorCode, response)

    async def _infer(request: InferenceRequest, task: str, include_gateway_metadata: bool = False, *, direct_kind: str | None = None):
        if task not in {"detection", "quality"}:
            return _rejected(request, "INVALID_INPUT")
        if use_default_runtimes:
            record = registry.records.get(request.modelVersion)
            if record is None or record.family != task or (task == "quality" and quality is None):
                _record_direct(request, direct_kind, _rejected_model(request, "MODEL_MISSING"), 503)
                return _rejected(request, "MODEL_MISSING")
        if not breaker.allow():
            response = _rejected_model(request, "UNAVAILABLE")
            _observe(response, latency, queue_wait, errors, service)
            result = _json(response)
            _record_direct(request, direct_kind, response, result.status_code)
            return result
        response = await service.serve(request, task)
        breaker.record(response.errorCode)
        _observe(response, latency, queue_wait, errors, service)
        result = _json(response)
        _record_direct(request, direct_kind, response, result.status_code)
        if include_gateway_metadata:
            result.headers["X-Task4-Service-Latency-Ms"] = str(response.latencyMs)
            if response.errorCode is not None:
                result.headers["X-Task4-Error-Code"] = response.errorCode.value
            else:
                result.headers["X-Task4-Served-Version"] = response.modelVersion
                value = response.model_dump().get("result") or {}
                summary = summarize_detections(value) if task == "detection" else None
                if summary:
                    result.headers["X-Task4-Prediction-Summary"] = json.dumps(summary,separators=(",",":"))
                if request.imageBase64 is not None:
                    frame_count = 1
                elif request.framesBase64 is not None:
                    frame_count = len(request.framesBase64)
                else:
                    frame_count = len(value["frames"]) if "frames" in value else None
                if frame_count is not None:
                    result.headers["X-Task4-Frame-Count"] = str(frame_count)
        return result

    if managed:
        @app.get("/managed/ready", include_in_schema=False)
        def managed_ready(http: Request):
            if not managed.authorized(http):
                return JSONResponse({"errorCode": "FORBIDDEN"}, status_code=403)
            return {"status": "ok", "release_id": managed.release_id, "detection_model": managed.detection,
                    "quality_model": managed.quality, "event_model": managed.event}

        @app.get("/managed/inflight", include_in_schema=False)
        def managed_inflight(http: Request):
            if not managed.authorized(http):
                return JSONResponse({"errorCode": "FORBIDDEN"}, status_code=403)
            return {"queued": service.queued, "executing": service.executing}

        @app.post("/managed/infer/{operation}", include_in_schema=False)
        async def managed_infer(operation: str, request: ManagedInferenceRequest, http: Request, task: str = "detection"):
            if not managed.authorized(http):
                return JSONResponse({"errorCode": "FORBIDDEN"}, status_code=403)
            deployed = managed.version(task)
            selected = http.headers.get("X-Task4-Resolved-Version", "")
            mode = http.headers.get("X-Task4-Routing-Mode", "")
            problem = resolve_managed(request, mode, selected, deployed)
            usable = {"frame": request.imageBase64, "batch": request.framesBase64, "video": request.videoBase64 or request.fixtureId}
            observed = reported_version(request.modelVersion)
            observed_id = reported_request_id(request.requestId)
            if problem or usable.get(operation) is None or (task == "quality" and operation != "video"):
                code = problem or "INVALID_INPUT"
                status = 409 if code in {"MODEL_VERSION_CONFLICT", "MODEL_VERSION_NOT_SERVING"} else 400
                return JSONResponse({"requestId": request.requestId, "errorCode": code}, status_code=status,
                                    headers={"X-Task4-Error-Code": code, "X-Task4-Body-Version": observed, "X-Task4-Request-ID": observed_id})
            resolved = request.model_copy(update={"modelVersion": selected})
            result = await _infer(resolved, task, include_gateway_metadata=True)
            if observed:
                result.headers["X-Task4-Body-Version"] = observed
            if observed_id:
                result.headers["X-Task4-Request-ID"] = observed_id
            return result

    return app


def _gpu_memory_bytes() -> float:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=2,
        )
        rows = result.stdout.split()
        return sum(int(row) for row in rows) * 1024**2 if rows else float("nan")
    except (OSError, subprocess.SubprocessError, ValueError):
        return float("nan")


def _json(response: InferenceResponse) -> JSONResponse:
    status = 200 if response.errorCode is None else http_status(response.errorCode)
    return JSONResponse(response.model_dump(mode="json"), status_code=status)


def _rejected(request: InferenceRequest, code: str) -> JSONResponse:
    body = InferenceResponse(
        requestId=request.requestId,
        modelVersion=request.modelVersion,
        source=request.source,
        receivedAt=request.receivedAt,
        result={},
        latencyMs=0,
        errorCode=code,
    )
    return _json(body)


def _rejected_model(request: InferenceRequest, code: str) -> InferenceResponse:
    return InferenceResponse(
        requestId=request.requestId,
        modelVersion=request.modelVersion,
        source=request.source,
        receivedAt=request.receivedAt,
        result={},
        latencyMs=0,
        errorCode=code,
    )


def _observe(response: InferenceResponse, latency: Histogram, queue_wait: Histogram, errors: Counter, service: InferenceService) -> None:
    latency.observe(response.latencyMs)
    queue_wait.observe(service.last_queue_wait_s * 1000)
    if response.errorCode is not None:
        errors.labels(errorCode=response.errorCode.value).inc()


def _error_payload(exc: RequestValidationError, code: str) -> dict:
    body = exc.body if isinstance(exc.body, dict) else {}
    return {
        "requestId": body.get("requestId", "unknown"),
        "modelVersion": body.get("modelVersion", "unknown"),
        "source": "eo",
        "receivedAt": datetime.now(timezone.utc).isoformat(),
        "result": {},
        "latencyMs": 0,
        "errorCode": code,
    }


app = create_app()
