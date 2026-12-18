from __future__ import annotations

import asyncio
import hmac
import json
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Literal
from uuid import UUID
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from portal.catalog import model_catalog, resolve_sample, sample_record, samples, save_sample
from portal.coco import import_dataset
from portal.config import Settings
from portal.db import Database, advance_revision
from portal.deployment import enqueue_operation
from portal.jobs import JobConflict, enqueue, get_job
from portal.label_readiness import read_label_readiness
from portal.log_views import inference_log, optical_reader
from portal.metrics import fetch_minute_history, fetch_resources, fetch_series
from portal.platform_clip import ClipRequest
from portal.quality_preview import read_mp4
from portal.releases import ReleaseConflict, append_benchmark, benchmark_summary, register_bundle
from portal.service_observer import read_snapshot
from portal.storage import InvalidUpload, MAX_UPLOAD_BYTES, NoCapacity, image_type, store_upload
from portal.visual_source import DIGEST, bridge_reply, bridge_stream, read_jpeg


Workload = Literal["acceptance", "production"]
ModelID = Annotated[str, Field(min_length=1, max_length=200)]
IdempotencyKey = Annotated[str | None, Header(max_length=160, pattern=r"^[A-Za-z0-9_.:-]+$")]


class Comparison(BaseModel):
    sample_id: UUID
    left_model: ModelID
    right_model: ModelID


class COCOImport(BaseModel):
    name: Annotated[str, Field(min_length=1, max_length=120)]
    coco: dict
    sample_ids: dict[int, UUID]


class Evaluation(BaseModel):
    dataset_id: UUID
    model_id: ModelID


class Mark(BaseModel):
    sample_id: UUID
    frame_index: Annotated[int, Field(ge=0)]
    model_id: ModelID
    mark: Literal["correct", "false_positive", "false_negative"]


class BenchmarkImport(BaseModel):
    report: dict
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class BundleDraft(BaseModel):
    name: Annotated[str, Field(min_length=1, max_length=120)]
    deployment_unit: Literal["detection", "quality"]
    members: dict[str, ModelID]
    benchmark_id: UUID | None = None


class DeploymentRequest(BaseModel):
    deployment_unit: Literal["detection", "quality"]
    expected_revision: Annotated[int, Field(ge=1)]
    reason: Annotated[str, Field(min_length=1, max_length=300)]
    target_bundle_id: UUID | None = None


def _timezone(value: datetime | None) -> datetime | None:
    if value is not None and value.tzinfo is None:
        raise HTTPException(422, "timestamp must include its timezone")
    return value


def _models(connection, model_ids: list[str]) -> None:
    rows = connection.execute(
        """SELECT model_id FROM model_versions WHERE model_id=ANY(%s::text[])
           AND artifact_ref IS NOT NULL AND family='detection'""", (model_ids,),
    ).fetchall()
    if len(rows) != len(set(model_ids)):
        raise HTTPException(422, "one or more detection models are unavailable")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    if not settings.username or not settings.password:
        raise RuntimeError("configure portal Basic authentication credentials")
    if settings.release_enabled and (not settings.operator_username or not settings.operator_password or settings.operator_username == settings.username):
        raise RuntimeError("configure a separate publication operator account")
    db = Database(settings.database_url)
    basic = HTTPBasic(realm="Vision Portal", auto_error=False)
    app = FastAPI(title="Vision observability and model management", version="1.0", docs_url=None, redoc_url=None, openapi_url=None)

    def authenticate(request: Request, credentials: HTTPBasicCredentials | None = Depends(basic)) -> str:
        def matches(username: str, password: str) -> bool:
            return credentials is not None and (
                hmac.compare_digest(credentials.username.encode(), username.encode())
                & hmac.compare_digest(credentials.password.encode(), password.encode())
            )

        if not (matches(settings.username,settings.password) or settings.release_enabled and matches(settings.operator_username,settings.operator_password)):
            raise HTTPException(401, "authentication required", headers={"WWW-Authenticate": 'Basic realm="Vision Portal"'})
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            expected = settings.public_origin or f"{request.url.scheme}://{request.url.netloc}"
            if request.headers.get("sec-fetch-site") == "cross-site" or (origin and origin != expected):
                raise HTTPException(403, "write request origin is unavailable")
        return credentials.username

    def publication_operator(actor: str = Depends(authenticate)) -> str:
        if not settings.release_enabled or actor != settings.operator_username:
            raise HTTPException(403, "publication permission required")
        return actor

    router = APIRouter(prefix="/api/v1", dependencies=[Depends(authenticate)])

    @app.get("/health", include_in_schema=False)
    def health() -> dict:
        with db.connect() as connection:
            connection.execute("SELECT 1 FROM portal_clock WHERE singleton")
        return {"status": "ok"}

    @router.get("/status")
    def status(actor: str = Depends(authenticate)) -> dict:
        return {"live_enabled": settings.live_enabled, "stream_interval_seconds": 5,
                "release_enabled": settings.release_enabled, "can_publish": settings.release_enabled and actor == settings.operator_username}

    @router.get("/metrics/label-readiness")
    def label_readiness() -> dict | None:
        return read_label_readiness(settings.label_readiness_log)

    @router.get("/metrics/service-snapshot")
    def service_snapshot() -> dict | None:
        return read_snapshot(settings.service_snapshot_path)

    @router.get("/visual/platform")
    async def visual_platform(per_channel: int = Query(100, ge=1, le=100)):
        return await bridge_reply(f"/platform?per_channel={per_channel}")

    @router.get("/visual/models")
    async def visual_models():
        return await bridge_reply("/models")

    @router.get("/visual/video-detection")
    async def video_detection_options():
        return await bridge_reply("/visual/video-detection")

    @router.post("/visual/video-detection/run")
    async def run_video_detection(
        request: Request, model_version: str = Query(pattern=r"^[A-Za-z0-9_.-]{1,80}$"),
        source: str | None = Query(None, pattern=r"^[A-Za-z0-9_-]{1,48}$"),
    ):
        params = {"model_version": model_version}
        if source:
            params["source"] = source
        return await bridge_stream("/visual/video-detection/run?" + urlencode(params), request)

    @router.get("/visual/platform/targets")
    async def visual_platform_targets(limit: int = Query(12, ge=1, le=30)):
        return await bridge_reply(f"/platform/targets?limit={limit}")

    @router.get("/visual/platform/archive")
    async def visual_platform_archive(
        camera: str | None = Query(None, pattern=r"^[A-Za-z0-9_.-]{1,128}$"),
        day: date | None = None, available: bool = True, page: int = Query(1, ge=1, le=500000),
        size: int = Query(24, ge=1, le=100), seek: datetime | None = None,
    ):
        filters = {"page": page, "size": size, "available": int(available)}
        if camera:
            filters["camera"] = camera
        if day:
            filters["day"] = day.isoformat()
        if seek:
            filters["seek"] = _timezone(seek).isoformat()
        return await bridge_reply(f"/platform/archive?{urlencode(filters)}")

    @router.get("/visual/platform/learning")
    async def visual_platform_learning(page: int = Query(1, ge=1, le=100000), size: int = Query(25, ge=1, le=100)):
        return await bridge_reply(f"/platform/learning?page={page}&size={size}")

    @router.get("/visual/platform/receive-log")
    async def visual_receive_log(day: date | None = None, code: str | None = Query(None, pattern=r"^[0-9A-Fa-f]{8}$"),
                                 page: int = Query(1, ge=1, le=500000), size: int = Query(40, ge=1, le=100)):
        return await optical_reader("receive", day=day, code=code, page=page, size=size)

    @router.get("/visual/platform/video-log")
    async def visual_video_log(day: date | None = None, page: int = Query(1, ge=1, le=500000), size: int = Query(40, ge=1, le=100)):
        return await optical_reader("video", day=day, page=page, size=size)

    @router.get("/visual/platform/inference-log")
    def visual_inference_log(stream: Literal["production", "preview", "validation", "acceptance"] = "production",
                             day: date | None = None, page: int = Query(1, ge=1, le=500000), size: int = Query(40, ge=1, le=100)):
        return inference_log(db, stream, day, page, size)

    @router.get("/visual/platform/observations")
    async def visual_observations(kind: Literal["alerts", "truth"] = "alerts",
                                  page: int = Query(1, ge=1, le=500000), size: int = Query(40, ge=1, le=100)):
        return await bridge_reply(f"/platform/observations?kind={kind}&page={page}&size={size}")

    @router.get("/visual/platform/{digest}/media")
    async def visual_media(digest: str):
        if not DIGEST.fullmatch(digest):
            raise HTTPException(404, "平台帧引用无效。")
        return await bridge_reply(f"/platform/{digest}/media")

    @router.post("/visual/platform/clip")
    async def visual_platform_clip(data: ClipRequest):
        return await bridge_reply("/platform/clip", "POST", data.model_dump_json().encode(),
                                  content_type="application/json", timeout=45)

    @router.post("/visual/platform/{digest}/preview")
    async def visual_platform_preview(digest: str, model_version: str | None = Query(None, min_length=1, max_length=80)):
        if not DIGEST.fullmatch(digest):
            raise HTTPException(404, "平台帧引用无效。")
        query = "?" + urlencode({"model_version": model_version}) if model_version else ""
        return await bridge_reply(f"/platform/{digest}/preview{query}", "POST")

    @router.post("/visual/preview")
    async def visual_preview(request: Request, model_version: str | None = Query(None, min_length=1, max_length=80)):
        query = "?" + urlencode({"model_version": model_version}) if model_version else ""
        return await bridge_reply("/preview" + query, "POST", await read_jpeg(request))

    @router.get("/visual/quality/demo")
    async def visual_quality_demo():
        return await bridge_reply("/quality/demo", timeout=25)

    @router.post("/visual/quality")
    async def visual_quality_preview(request: Request):
        return await bridge_reply("/quality", "POST", await read_mp4(request), content_type="video/mp4", timeout=50)

    @router.get("/metrics/series")
    def series(
        workload: Workload = "acceptance", start: datetime | None = None, end: datetime | None = None,
        minutes: int = Query(480, ge=1, le=1440), step: int = 1800,
        version: str | None = Query(None, max_length=200), source: str | None = Query(None, max_length=200),
        input_kind: Literal["frame", "batch", "video", "unknown"] | None = None,
    ) -> dict:
        if step not in {60, 300, 900, 1800, 3600}:
            raise HTTPException(422, "unsupported metric step")
        try:
            return fetch_series(db, workload, _timezone(start), _timezone(end), minutes, step, version, source, input_kind)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @router.get("/metrics/history")
    def history(workload: Workload, start: datetime, end: datetime, limit: int = Query(1440, ge=1, le=5000)) -> list[dict]:
        _timezone(start)
        _timezone(end)
        if not timedelta(0) < end - start <= timedelta(days=370):
            raise HTTPException(422, "time range must be positive and within 370 days")
        return fetch_minute_history(db, workload, start, end, limit)

    @router.get("/metrics/resources")
    def resources(source: str = Query("task4_gpu_resources", max_length=200), limit: int = Query(120, ge=1, le=1000)) -> list[dict]:
        return fetch_resources(db, source, limit)

    def revision() -> int:
        with db.connect() as connection:
            return connection.execute("SELECT revision FROM portal_clock WHERE singleton").fetchone()["revision"]

    @router.get("/events/stream")
    async def stream(request: Request) -> StreamingResponse:
        async def updates():
            previous = None
            while not await request.is_disconnected():
                current = await run_in_threadpool(revision)
                if current != previous:
                    yield f"event: snapshot\ndata: {json.dumps({'revision': current})}\n\n"
                    previous = current
                else:
                    yield ": heartbeat\n\n"
                await asyncio.sleep(5)

        return StreamingResponse(updates(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @router.get("/models")
    def models() -> list[dict]:
        return model_catalog(db)

    @router.get("/benchmarks")
    def benchmarks(model_id: str | None = Query(None, max_length=200)) -> list[dict]:
        with db.connect() as connection:
            rows = connection.execute(
                """SELECT id,model_id,report_sha256,passed,recorded_at,environment_fingerprint,
                          canonical_report->'metrics' AS metrics,canonical_report#>>'{environment,gpu_name}' AS gpu_name
                   FROM benchmark_reports
                   WHERE (%s::text IS NULL OR model_id=%s) ORDER BY recorded_at DESC LIMIT 100""", (model_id,model_id),
            ).fetchall()
        return [{**row, "metrics": benchmark_summary(row["metrics"])} for row in rows]

    @router.post("/benchmarks", status_code=201, dependencies=[Depends(publication_operator)])
    def add_benchmark(data: BenchmarkImport) -> dict:
        try:
            with db.connect() as connection:
                return append_benchmark(connection,data.report,data.sha256)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @router.get("/benchmarks/compare")
    def benchmark_comparison(left: str = Query(max_length=200), right: str = Query(max_length=200)) -> dict:
        with db.connect() as connection:
            rows = connection.execute(
                """SELECT l.id AS left_report_id,r.id AS right_report_id,l.environment_fingerprint,
                   l.canonical_report->'metrics' AS left_metrics,r.canonical_report->'metrics' AS right_metrics
                   FROM benchmark_reports l JOIN benchmark_reports r ON l.environment_fingerprint=r.environment_fingerprint
                     AND l.canonical_report->>'fixture_sha256'=r.canonical_report->>'fixture_sha256'
                     AND l.canonical_report->>'benchmark_sha256'=r.canonical_report->>'benchmark_sha256'
                   WHERE l.model_id=%s AND r.model_id=%s AND l.passed AND r.passed
                   ORDER BY least(l.recorded_at,r.recorded_at) DESC LIMIT 1""", (left,right),
            ).fetchone()
        if rows is None:
            raise HTTPException(404,"no comparable accepted GPU reports")
        for side in ("left_metrics", "right_metrics"):
            rows[side].update(benchmark_summary(rows[side]))
        return rows

    @router.get("/release-bundles")
    def bundles() -> list[dict]:
        with db.connect() as connection:
            return connection.execute(
                """SELECT b.*,jsonb_object_agg(m.role,m.model_id) AS members
                   FROM release_bundles b JOIN release_bundle_members m ON m.bundle_id=b.id
                   WHERE b.sealed_at IS NOT NULL GROUP BY b.id ORDER BY b.created_at DESC LIMIT 100""",
            ).fetchall()

    @router.post("/release-bundles", status_code=201, dependencies=[Depends(publication_operator)])
    def add_bundle(data: BundleDraft) -> dict:
        try:
            with db.connect() as connection:
                return register_bundle(connection,data.deployment_unit,data.name,data.members,data.benchmark_id)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @router.get("/deployments")
    def deployments() -> dict:
        with db.connect() as connection:
            routes = connection.execute(
                """SELECT deployment_unit,active_bundle_id,previous_bundle_id,revision,maintenance,changed_at
                   FROM serving_routes WHERE environment=%s ORDER BY deployment_unit""", (settings.route_environment,),
            ).fetchall()
            operations = connection.execute(
                """SELECT id,deployment_unit,action,state,operator,reason,source_bundle_id,target_bundle_id,
                          started_at,completed_at,
                          jsonb_strip_nulls(jsonb_build_object('failure',details->'failure','recovery',details->'recovery',
                              'outgoing_fixed_requests_24h',details->'outgoing_fixed_requests_24h')) AS details
                   FROM deployment_operations WHERE environment=%s ORDER BY started_at DESC LIMIT 50""", (settings.route_environment,),
            ).fetchall()
        return {"routes":routes,"operations":operations}

    @router.get("/deployments/{operation_id}")
    def deployment(operation_id: UUID) -> dict:
        with db.connect() as connection:
            operation = connection.execute("SELECT * FROM deployment_operations WHERE id=%s AND environment=%s",
                                           (operation_id,settings.route_environment)).fetchone()
            if operation is None:
                raise HTTPException(404,"deployment operation not found")
            journal = connection.execute("SELECT * FROM deployment_journal WHERE operation_id=%s ORDER BY sequence",(operation_id,)).fetchall()
        return {"operation":operation,"journal":journal}

    @router.post("/deployments", status_code=202)
    @router.post("/deployments/rollback", status_code=202)
    def submit_deployment(request: Request, data: DeploymentRequest, idempotency_key: IdempotencyKey = None,
                          actor: str = Depends(publication_operator)) -> dict:
        if not idempotency_key:
            raise HTTPException(422,"Idempotency-Key is required for deployment")
        action = "rollback" if request.url.path.endswith("/rollback") else "publish"
        if (action == "publish") != (data.target_bundle_id is not None):
            raise HTTPException(422,"publish needs a target and rollback uses the previous bundle")
        try:
            with db.connect() as connection:
                return enqueue_operation(connection,settings.route_environment,data.deployment_unit,action,data.target_bundle_id,
                                         data.expected_revision,idempotency_key,actor,data.reason)
        except ReleaseConflict as error:
            raise HTTPException(409,str(error)) from error

    @router.get("/samples")
    def list_samples(limit: int = Query(100, ge=1, le=500)) -> list[dict]:
        return samples(db, limit)

    @router.post("/samples", status_code=201)
    async def upload(request: Request, kind: Literal["image", "video"], name: str = Query(min_length=1, max_length=180)) -> dict:
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "upload exceeds 50 MiB")
        try:
            digest, reference, size = await store_upload(settings.data_dir, request.stream(), kind)
        except InvalidUpload as error:
            raise HTTPException(413 if "exceeds" in str(error) else 422, str(error)) from error
        except NoCapacity as error:
            raise HTTPException(507, str(error)) from error

        def persist():
            with db.connect() as connection:
                row = save_sample(connection, "upload", kind, name, digest, reference, size)
            if row.pop("object_ref") != reference:
                (settings.data_dir / reference).unlink(missing_ok=True)
            return row

        return await run_in_threadpool(persist)

    @router.get("/samples/{sample_id}/media")
    def sample_media(sample_id: UUID) -> FileResponse:
        with db.connect() as connection:
            row = sample_record(connection, sample_id)
        if row is None:
            raise HTTPException(404, "sample not found")
        try:
            path = resolve_sample(settings, row)
            mime = image_type(path) if row["kind"] == "image" else "application/octet-stream"
        except (OSError, InvalidUpload) as error:
            raise HTTPException(404, "sample media unavailable") from error
        return FileResponse(path, media_type=mime, headers={"X-Content-Type-Options": "nosniff"})

    @router.get("/samples/{sample_id}/ground-truth")
    def sample_ground_truth(sample_id: UUID) -> list[dict]:
        with db.connect() as connection:
            return connection.execute(
                """SELECT ds.id AS dataset_id, ds.name, dm.image_id AS image_id,
                          (img->>'width')::int AS width, (img->>'height')::int AS height,
                          coalesce((SELECT jsonb_agg(jsonb_build_object(
                              'box', a->'bbox', 'label', c->>'name'))
                              FROM jsonb_array_elements(ds.coco->'annotations') a
                              JOIN LATERAL jsonb_array_elements(ds.coco->'categories') c
                                ON c->'id'=a->'category_id'
                             WHERE a->>'image_id'=dm.image_id::text), '[]'::jsonb) AS boxes
                   FROM dataset_members dm JOIN datasets ds ON ds.id=dm.dataset_id
                   JOIN LATERAL jsonb_array_elements(ds.coco->'images') img
                     ON img->>'id'=dm.image_id::text
                   WHERE dm.sample_id=%s ORDER BY ds.created_at DESC, dm.image_id LIMIT 20""",
                (sample_id,),
            ).fetchall()

    def queued(connection, kind: str, data: BaseModel, idempotency_key: str | None) -> dict:
        try:
            return enqueue(connection, kind, data.model_dump(mode="json"), idempotency_key)
        except JobConflict as error:
            raise HTTPException(409, str(error)) from error

    @router.post("/comparisons", status_code=202)
    def compare(data: Comparison, idempotency_key: IdempotencyKey = None) -> dict:
        if data.left_model == data.right_model:
            raise HTTPException(422, "choose two distinct model versions")
        with db.connect() as connection:
            if not connection.execute("SELECT id FROM samples WHERE id=%s FOR SHARE", (data.sample_id,)).fetchone():
                raise HTTPException(404, "sample not found")
            _models(connection, [data.left_model, data.right_model])
            return queued(connection, "comparison", data, idempotency_key)

    def job(kind, job_id):
        result = get_job(db, kind, job_id)
        if result is None:
            raise HTTPException(404, "job not found")
        return result

    @router.get("/comparisons/{job_id}")
    def comparison(job_id: UUID) -> dict:
        return job("comparison", job_id)

    @router.get("/comparisons/{job_id}/media")
    def comparison_media(job_id: UUID) -> FileResponse:
        row = job("comparison", job_id)
        reference = (row["result"] or {}).get("media_ref")
        if row["status"] != "succeeded" or not reference:
            raise HTTPException(404, "comparison video is unavailable")
        path = (settings.data_dir / reference).resolve()
        if not path.is_relative_to(settings.data_dir / "transcoded") or not path.is_file():
            raise HTTPException(404, "comparison video expired")
        return FileResponse(path, media_type="video/mp4", headers={"X-Content-Type-Options": "nosniff"})

    @router.get("/datasets")
    def datasets() -> list[dict]:
        with db.connect() as connection:
            return connection.execute(
                """SELECT id,name,content_sha256,created_at,jsonb_array_length(coco->'images') AS images
                   FROM datasets ORDER BY created_at DESC LIMIT 250"""
            ).fetchall()

    @router.get("/datasets/{dataset_id}/samples")
    def dataset_samples(dataset_id: UUID) -> list[dict]:
        with db.connect() as connection:
            return connection.execute(
                """SELECT s.id, s.display_name, dm.image_id AS image_id
                   FROM dataset_members dm JOIN samples s ON s.id=dm.sample_id
                   WHERE dm.dataset_id=%s ORDER BY dm.image_id""", (dataset_id,),
            ).fetchall()

    @router.post("/datasets", status_code=201)
    def add_dataset(data: COCOImport) -> dict:
        try:
            with db.connect() as connection:
                return import_dataset(connection, data.name, data.coco, data.sample_ids)
        except NoCapacity as error:
            raise HTTPException(507, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @router.get("/evaluations")
    def evaluations() -> list[dict]:
        with db.connect() as connection:
            return connection.execute(
                """SELECT id,status,payload,result,error,created_at,completed_at FROM jobs
                   WHERE kind='evaluation' ORDER BY created_at DESC LIMIT 100"""
            ).fetchall()

    @router.post("/evaluations", status_code=202)
    def evaluate(data: Evaluation, idempotency_key: IdempotencyKey = None) -> dict:
        with db.connect() as connection:
            if not connection.execute("SELECT 1 FROM datasets WHERE id=%s", (data.dataset_id,)).fetchone():
                raise HTTPException(404, "dataset not found")
            _models(connection, [data.model_id])
            return queued(connection, "evaluation", data, idempotency_key)

    @router.get("/evaluations/{job_id}")
    def evaluation(job_id: UUID) -> dict:
        return job("evaluation", job_id)

    @router.get("/annotations")
    def review_marks(sample_id: UUID) -> list[dict]:
        with db.connect() as connection:
            return connection.execute(
                """SELECT frame_index,model_id,mark,updated_at FROM review_marks
                   WHERE sample_id=%s ORDER BY frame_index,model_id""", (sample_id,),
            ).fetchall()

    @router.post("/annotations")
    def mark(data: Mark, reviewer: str = Depends(authenticate)) -> dict:
        with db.connect() as connection:
            if sample_record(connection, data.sample_id) is None:
                raise HTTPException(404, "sample not found")
            _models(connection, [data.model_id])
            row = connection.execute(
                """INSERT INTO review_marks(sample_id,frame_index,model_id,reviewer,mark) VALUES (%s,%s,%s,%s,%s)
                   ON CONFLICT (sample_id,frame_index,model_id,reviewer) DO UPDATE SET mark=excluded.mark,updated_at=now()
                   RETURNING sample_id,frame_index,model_id,mark,updated_at""",
                (data.sample_id, data.frame_index, data.model_id, reviewer, data.mark),
            ).fetchone()
            connection.execute(
                """UPDATE samples SET retention_class='pinned',pinned_at=coalesce(pinned_at,now()),
                   annotation_status=CASE WHEN annotation_status='none' THEN 'reviewed' ELSE annotation_status END
                   WHERE id=%s""", (data.sample_id,),
            )
            advance_revision(connection)
        return row

    app.include_router(router)
    return app
