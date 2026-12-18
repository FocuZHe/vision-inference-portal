from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from portal.config import ROOT, Settings
from portal.db import Database, advance_revision
from portal.storage import MAX_MODEL_FILE_BYTES, NoCapacity, check_database_budget


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seed_models(db: Database, settings: Settings, release_root: Path | None = None) -> int:
    models = json.loads(settings.registry_path.read_text(encoding="utf-8"))["models"]
    registered = 0
    with db.connect() as connection:
        connection.execute("SELECT pg_advisory_xact_lock(54042, 2)")
        check_database_budget(connection)
        for model in models:
            model_id = model["modelId"]
            if not re.fullmatch(r"[A-Za-z0-9_.-]{1,200}", model_id):
                raise ValueError("invalid model ID in registry")
            artifact = settings.model_dir / f"{model_id}-fp32.onnx"
            batch = settings.model_dir / f"{model_id}-batch-fp32.onnx"
            has_artifact, has_batch = artifact.is_file(), batch.is_file()
            artifact_sha = sha256_file(artifact) if has_artifact else None
            batch_sha = sha256_file(batch) if has_batch else None
            if release_root:
                weight = (release_root / model["path"]).resolve()
                binaries = [weight, *(candidate.resolve() for candidate in (artifact, batch) if candidate.is_file())]
                if any(not candidate.is_relative_to(release_root) or not candidate.is_file() for candidate in binaries):
                    raise ValueError(f"missing or invalid release artifact for {model_id}")
                if any(candidate.stat().st_size > MAX_MODEL_FILE_BYTES for candidate in binaries):
                    raise NoCapacity(f"a file for {model_id} exceeds the 1 GiB model file limit")
                if sha256_file(weight) != model["sha256"]:
                    raise ValueError(f"weight hash does not match registry for {model_id}")
            prior = connection.execute(
                "SELECT weight_sha256,artifact_sha256,batch_sha256 FROM model_versions WHERE model_id=%s", (model_id,),
            ).fetchone()
            if release_root and prior:
                if prior["weight_sha256"] != model["sha256"] or any(
                    prior[key] and prior[key] != digest for key, digest in (("artifact_sha256", artifact_sha), ("batch_sha256", batch_sha))
                ):
                    raise ValueError(f"existing model {model_id} has different content; use a new version ID")
                if (artifact_sha, batch_sha) != (prior["artifact_sha256"], prior["batch_sha256"]):
                    connection.execute(
                        """UPDATE model_versions SET artifact_ref=%s,artifact_sha256=%s,batch_ref=%s,batch_sha256=%s
                           WHERE model_id=%s""",
                        (artifact.name if has_artifact else None, artifact_sha, batch.name if has_batch else None, batch_sha, model_id),
                    )
                    registered += 1
            registered += connection.execute(
                """INSERT INTO model_versions(model_id,family,weight_ref,weight_sha256,
                       artifact_ref,artifact_sha256,batch_ref,batch_sha256,source_metadata,notes)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (model_id) DO NOTHING""",
                (model_id, model["family"], model["path"], model["sha256"],
                 artifact.name if has_artifact else None, artifact_sha, batch.name if has_batch else None, batch_sha,
                 Jsonb({key: model[key] for key in ("role", "profile", "trainingSource", "inputSize", "classes", "trainingMetrics", "uploadedAt") if key in model}),
                 model.get("notes", "")),
            ).rowcount
        if registered:
            advance_revision(connection)
    return registered


def model_catalog(db: Database) -> list[dict]:
    with db.connect() as connection:
        return connection.execute("SELECT * FROM model_versions ORDER BY family,model_id").fetchall()


def resolve_model(settings: Settings, row: dict) -> Path:
    reference = row["artifact_ref"]
    if not reference:
        raise ValueError("registered model has no FP32 inference artifact")
    candidate = (settings.model_dir / reference).resolve()
    if not candidate.is_relative_to(settings.model_dir) or sha256_file(candidate) != row["artifact_sha256"]:
        raise ValueError("model artifact failed integrity check")
    return candidate


def save_sample(connection, source: str, kind: str, name: str, digest: str, reference: str, size: int) -> dict:
    row = connection.execute(
        """INSERT INTO samples(id,source,kind,display_name,content_sha256,object_ref,byte_size)
           VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (source,content_sha256) DO NOTHING
           RETURNING id,source,kind,display_name,content_sha256,byte_size,created_at,retention_class,object_ref""",
        (uuid4(), source, kind, name, digest, reference, size),
    ).fetchone()
    if row:
        advance_revision(connection)
        return row
    return connection.execute(
        """SELECT id,source,kind,display_name,content_sha256,byte_size,created_at,retention_class,object_ref
           FROM samples WHERE source=%s AND content_sha256=%s""", (source, digest),
    ).fetchone()


def samples(db: Database, limit: int):
    with db.connect() as connection:
        return connection.execute(
            """SELECT id,source,kind,display_name,content_sha256,byte_size,created_at,retention_class
               FROM samples ORDER BY created_at DESC,id LIMIT %s""", (limit,),
        ).fetchall()


def sample_record(connection, sample_id: UUID) -> dict | None:
    return connection.execute("SELECT * FROM samples WHERE id=%s", (sample_id,)).fetchone()


def resolve_sample(settings: Settings, row: dict) -> Path:
    if row["source"] in ("upload", "sampled"):
        root = settings.data_dir
        file = (root / row["object_ref"]).resolve()
        permitted = file.is_relative_to(root)
    elif row["source"] == "fixture":
        root = ROOT.resolve()
        file = (root / row["object_ref"]).resolve()
        permitted = file.is_relative_to(root)
    else:
        file = Path(row["object_ref"]).resolve()
        permitted = any(file.is_relative_to(root) for root in settings.historical_roots)
    if not permitted or not file.is_file():
        raise FileNotFoundError("sample media is unavailable to this service")
    return file


def register_local_sample(db: Database, settings: Settings, path: Path, kind: str, fixture: bool = False) -> dict:
    source = "fixture" if fixture else "historical"
    file = path.resolve(strict=True)
    reference = file.relative_to(ROOT).as_posix() if fixture else str(file)
    resolve_sample(settings, {"source": source, "object_ref": reference})
    with db.connect() as connection:
        row = save_sample(connection, source, kind, file.name, sha256_file(file), reference, file.stat().st_size)
        row.pop("object_ref")
        return row
