from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from portal.catalog import sha256_file
from portal.db import Database, advance_revision


_HEX = re.compile(r"[a-f0-9]{64}\Z")
ENV_FIELDS = {
    "gpu_name", "driver_version", "image_digest", "onnxruntime_version", "cuda_version", "cudnn_version",
    "provider", "precision", "production_cpuset", "production_cpus", "provider_options",
}
ROLE_SETS = {"detection": frozenset({"detection"}), "quality": frozenset({"quality_score", "event_detection"})}


class ReleaseConflict(ValueError):
    pass


def canonical_sha(value: Mapping) -> str:
    canonical = json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _digest(value):
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        raise ValueError("expected a lowercase SHA-256 digest")
    return value


def benchmark_summary(metrics: dict) -> dict:
    def ratio(numerator: float, denominator: float) -> float | None:
        if denominator <= 0:
            return None
        value = numerator / denominator
        return value if math.isfinite(value) else None

    keys = ("p95Ms", "p99Ms", "batchP95Ms", "batchP99Ms", "singleThroughput", "batch8Throughput", "requests", "batchSize")
    return {
        **{key: metrics[key] for key in keys},
        "batchThroughputRatio": ratio(metrics["batch8Throughput"], metrics["singleThroughput"]),
        "batchP95Speedup": ratio(metrics["batchSize"] * metrics["p95Ms"], metrics["batchP95Ms"]),
        "batchP99Speedup": ratio(metrics["batchSize"] * metrics["p99Ms"], metrics["batchP99Ms"]),
    }


def benchmark_limits(report: dict) -> bool:
    if not isinstance(report, dict) or report.get("schema_version") != 1:
        raise ValueError("unsupported benchmark schema")
    environment = report.get("environment")
    if not isinstance(environment, dict) or set(environment) != ENV_FIELDS:
        raise ValueError("benchmark environment fingerprint is incomplete")
    if environment["provider"] != "CUDAExecutionProvider" or environment["precision"] != "FP32":
        raise ValueError("GPU benchmark must use CUDA FP32")
    if not isinstance(environment["provider_options"], dict) or not environment["production_cpuset"]:
        raise ValueError("benchmark provider options and CPU affinity are required")
    for field in ("artifact_sha256", "batch_sha256", "fixture_sha256", "benchmark_sha256"):
        _digest(report.get(field))
    if report.get("exclusive_gpu") is not True:
        raise ValueError("benchmark requires an exclusive GPU window")
    metrics = report.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("benchmark metrics missing")
    required = ("p95Ms", "p99Ms", "batchP95Ms", "batchP99Ms", "singleThroughput",
                "batch8Throughput", "errorRate", "batchErrorRate", "peak_device_bytes")
    for key in required:
        value = metrics.get(key)
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid benchmark metric {key}")
    if metrics.get("requests") != 100 or metrics.get("batchSize") != 8 or (metrics.get("width"), metrics.get("height")) != (1920,1080):
        raise ValueError("benchmark requires 100 requests per mode at 1080p with an 8-frame batch")
    if not (metrics["singleThroughput"] > 0 and metrics["p95Ms"] > 0 and metrics["batchP95Ms"] > 0):
        raise ValueError("benchmark requires positive latency and throughput measurements")
    if metrics["p99Ms"] < metrics["p95Ms"] or metrics["batchP99Ms"] < metrics["batchP95Ms"]:
        raise ValueError("benchmark P99 cannot be below P95 for the same mode")
    return bool(
        metrics["p95Ms"] <= 300 and metrics["batch8Throughput"] / metrics["singleThroughput"] >= 2
        and metrics["errorRate"] == metrics["batchErrorRate"] == 0 and 0 < metrics["peak_device_bytes"] < 20_000_000_000
    )


def append_benchmark(connection, report: dict, declared_sha256: str) -> dict:
    if _digest(declared_sha256) != canonical_sha(report):
        raise ValueError("benchmark report SHA-256 does not match its canonical content")
    passed = benchmark_limits(report)
    model = connection.execute("SELECT * FROM model_versions WHERE model_id=%s AND family='detection'", (report.get("model_id"),)).fetchone()
    if not model or model["artifact_sha256"] != report["artifact_sha256"] or model["batch_sha256"] != report["batch_sha256"]:
        raise ValueError("benchmark artifacts do not match the registered model")
    columns = "id,model_id,report_sha256,environment_fingerprint,passed,recorded_at"
    new = connection.execute(
        f"""INSERT INTO benchmark_reports(id,model_id,report_sha256,environment_fingerprint,artifact_sha256,
            batch_sha256,canonical_report,passed) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (report_sha256) DO NOTHING RETURNING {columns}""",
        (uuid4(), model["model_id"], declared_sha256, canonical_sha(report["environment"]), report["artifact_sha256"],
         report["batch_sha256"], Jsonb(report), passed),
    ).fetchone()
    if new:
        advance_revision(connection)
        return new
    return connection.execute(f"SELECT {columns} FROM benchmark_reports WHERE report_sha256=%s", (declared_sha256,)).fetchone()


def bundle_members(connection, bundle_id: UUID) -> dict[str, dict]:
    models = connection.execute(
        """SELECT r.role,m.* FROM release_bundle_members r JOIN model_versions m ON m.model_id=r.model_id
           WHERE r.bundle_id=%s ORDER BY r.role""", (bundle_id,),
    ).fetchall()
    return {model["role"]: model for model in models}


def _manifest(unit: str, members: dict[str, dict], benchmark_sha: str | None) -> dict:
    return {"deployment_unit": unit, "benchmark_sha256": benchmark_sha,
            "members": {role: {key: model[key] for key in ("model_id","weight_sha256","artifact_sha256","batch_sha256")}
                        for role,model in members.items()}}


def register_bundle(connection, unit: str, name: str, member_ids: dict[str, str], benchmark_id: UUID | None) -> dict:
    if unit not in ROLE_SETS or member_ids.keys() != ROLE_SETS[unit] or len(set(member_ids.values())) != len(member_ids):
        raise ValueError("release bundle requires exactly its specified distinct roles")
    models = connection.execute(
        "SELECT * FROM model_versions WHERE model_id=ANY(%s::text[]) AND family=%s FOR SHARE",
        (list(member_ids.values()), unit),
    ).fetchall()
    indexed = {row["model_id"]: row for row in models}
    if set(indexed) != set(member_ids.values()):
        raise ValueError("release members do not belong to the requested model family")
    members = {role: indexed[model_id] for role,model_id in member_ids.items()}
    if unit == "detection":
        benchmark = connection.execute("SELECT * FROM benchmark_reports WHERE id=%s", (benchmark_id,)).fetchone()
        model = members["detection"]
        if not benchmark or not benchmark["passed"] or benchmark["model_id"] != model["model_id"]:
            raise ValueError("detection bundle needs a passing benchmark for its version")
        if benchmark["artifact_sha256"] != model["artifact_sha256"] or benchmark["batch_sha256"] != model["batch_sha256"]:
            raise ValueError("benchmark artifacts differ from the versions to be released")
    else:
        benchmark = None
        profiles = {member["source_metadata"].get("profile") for member in members.values()}
        if benchmark_id or len(profiles) != 1 or None in profiles or any(not model["weight_sha256"] for model in members.values()):
            raise ValueError("quality score and event detector must share a complete registered profile")
        if not member_ids["quality_score"].startswith("quality-") or not member_ids["event_detection"].startswith("event-"):
            raise ValueError("quality release roles must match their registered model types")
    manifest = canonical_sha(_manifest(unit, members, benchmark["report_sha256"] if benchmark else None))
    new = connection.execute(
        """INSERT INTO release_bundles(id,deployment_unit,name,manifest_sha256,benchmark_id) VALUES(%s,%s,%s,%s,%s)
           ON CONFLICT (manifest_sha256) DO NOTHING RETURNING id""", (uuid4(),unit,name,manifest,benchmark_id),
    ).fetchone()
    if new:
        with connection.cursor() as cursor:
            cursor.executemany("INSERT INTO release_bundle_members VALUES(%s,%s,%s)",
                               [(new["id"],role,model_id) for role,model_id in member_ids.items()])
        connection.execute("UPDATE release_bundles SET sealed_at=now() WHERE id=%s", (new["id"],))
        advance_revision(connection)
    return connection.execute("SELECT * FROM release_bundles WHERE manifest_sha256=%s", (manifest,)).fetchone()


def verify_bundle(db: Database, bundle_id: UUID, worktree: Path, model_dir: Path, fingerprint: str) -> dict:
    with db.connect() as connection:
        bundle = connection.execute("SELECT * FROM release_bundles WHERE id=%s AND sealed_at IS NOT NULL", (bundle_id,)).fetchone()
        if not bundle:
            raise ValueError("sealed release bundle is unavailable")
        members = bundle_members(connection, bundle_id)
        report = connection.execute("SELECT * FROM benchmark_reports WHERE id=%s", (bundle["benchmark_id"],)).fetchone() if bundle["benchmark_id"] else None
    if canonical_sha(_manifest(bundle["deployment_unit"], members, report["report_sha256"] if report else None)) != bundle["manifest_sha256"]:
        raise ValueError("release manifest no longer matches registered members")
    verify_member_artifacts(members,worktree,model_dir)
    if bundle["deployment_unit"] == "detection":
        if not report or not report["passed"] or report["environment_fingerprint"] != fingerprint:
            raise ValueError("passing benchmark does not match deployment environment")
        if canonical_sha(report["canonical_report"]) != report["report_sha256"] or not benchmark_limits(report["canonical_report"]):
            raise ValueError("stored benchmark failed integrity checks")
        fixture = worktree / "artifacts" / "fixtures" / "ten-second-1080p.mp4"
        if not fixture.resolve().is_relative_to(worktree.resolve()) or sha256_file(fixture) != report["canonical_report"]["fixture_sha256"]:
            raise ValueError("benchmark fixture differs from the approved deployment fixture")
    return {**bundle, "members": members, "benchmark": report["canonical_report"] if report else None}


def verify_member_artifacts(members: dict[str, dict], worktree: Path, model_dir: Path) -> None:
    for model in members.values():
        for root, reference, digest in ((worktree, "weight_ref", "weight_sha256"), (model_dir, "artifact_ref", "artifact_sha256"), (model_dir, "batch_ref", "batch_sha256")):
            if model[reference] is None:
                continue
            target = (root / model[reference]).resolve()
            if not target.is_relative_to(root.resolve()) or not target.is_file() or sha256_file(target) != model[digest]:
                raise ValueError(f"release member {model['model_id']} failed {reference} verification")
