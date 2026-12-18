from __future__ import annotations

import hashlib
import json
import math
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from portal.db import advance_revision
from portal.storage import EVALUATION_LIMIT_BYTES, NoCapacity, check_database_budget


def _indexed(rows, name: str) -> dict:
    if not isinstance(rows, list):
        raise ValueError(f"COCO {name} must be an array")
    index = {}
    for row in rows:
        if not isinstance(row, dict) or type(row.get("id")) is not int or row["id"] < 0 or row["id"] in index:
            raise ValueError(f"COCO {name} has an invalid or duplicate ID")
        index[row["id"]] = row
    return index


def validate_coco(data: dict, sample_ids: dict[int, UUID]) -> dict:
    images = _indexed(data.get("images"), "images")
    categories = _indexed(data.get("categories"), "categories")
    if not 1 <= len(images) <= 500 or set(images) != set(sample_ids):
        raise ValueError("map every COCO image to a sample, with a limit of 500 images")
    if not categories or any(not isinstance(item.get("name"), str) or not item["name"].strip() for item in categories.values()):
        raise ValueError("COCO categories must have names")
    names = [item["name"].strip().lower() for item in categories.values()]
    if len(names) != len(set(names)):
        raise ValueError("COCO category names must be unique")
    for image in images.values():
        if any(type(image.get(key)) is not int or image[key] <= 0 or image[key] > 8192 for key in ("width", "height")):
            raise ValueError("COCO image dimensions must be positive integers up to 8192")
    annotations = _indexed(data.get("annotations"), "annotations")
    if not annotations or len(annotations) > 50_000:
        raise ValueError("COCO requires 1–50,000 inspected bounding boxes")
    for annotation in annotations.values():
        image = images.get(annotation.get("image_id"))
        box = annotation.get("bbox")
        if image is None or annotation.get("category_id") not in categories or not isinstance(box, list) or len(box) != 4:
            raise ValueError("COCO annotation references invalid image, class or box")
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in box):
            raise ValueError("COCO bounding box must have finite coordinates")
        x, y, width, height = box
        if min(x, y) < 0 or min(width, height) <= 0 or x + width > image["width"] + 0.001 or y + height > image["height"] + 0.001:
            raise ValueError("COCO bounding box exceeds image dimensions")
        if annotation.get("iscrowd", 0) not in (0, 1):
            raise ValueError("COCO iscrowd must be 0 or 1")
    # pycocotools reserves zero as the unmatched annotation ID.
    zero_replacement = max(annotations) + 1
    return {
        "images": [{key: item[key] for key in ("id", "width", "height")} for item in images.values()],
        "categories": [{"id": item["id"], "name": item["name"].strip()} for item in categories.values()],
        "annotations": [
            {"id": item["id"] or zero_replacement, "image_id": item["image_id"], "category_id": item["category_id"],
             "bbox": item["bbox"], "area": item["bbox"][2] * item["bbox"][3], "iscrowd": item.get("iscrowd", 0)}
            for item in annotations.values()
        ],
    }


def import_dataset(connection, name: str, data: dict, sample_ids: dict[int, UUID]) -> dict:
    data = validate_coco(data, sample_ids)
    found = connection.execute(
        "SELECT id,kind,content_sha256 FROM samples WHERE id=ANY(%s::uuid[]) FOR UPDATE", (list(sample_ids.values()),),
    ).fetchall()
    if len(found) != len(set(sample_ids.values())) or any(row["kind"] != "image" for row in found):
        raise ValueError("COCO image references an unavailable image sample")
    hashes = {row["id"]: row["content_sha256"] for row in found}
    canonical = json.dumps(
        {"coco": data, "media": {key: hashes[val] for key, val in sample_ids.items()}},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    )
    canonical_bytes = canonical.encode()
    digest = hashlib.sha256(canonical_bytes).hexdigest()
    existing = connection.execute(
        "SELECT id,name,content_sha256,created_at FROM datasets WHERE content_sha256=%s", (digest,),
    ).fetchone()
    if existing:
        return existing
    connection.execute("SELECT pg_advisory_xact_lock(54042, 1)")
    check_database_budget(connection)
    retained_annotations = connection.execute("SELECT coalesce(sum(pg_column_size(coco)),0) AS bytes FROM datasets").fetchone()["bytes"]
    if retained_annotations + len(canonical_bytes) > EVALUATION_LIMIT_BYTES:
        raise NoCapacity("offline evaluation annotations are at their 256 MiB budget")
    row = connection.execute(
        """INSERT INTO datasets(id,name,content_sha256,coco) VALUES (%s,%s,%s,%s)
           ON CONFLICT (content_sha256) DO NOTHING RETURNING id,name,content_sha256,created_at""",
        (uuid4(), name, digest, Jsonb(data)),
    ).fetchone()
    if row is None:
        return connection.execute(
            "SELECT id,name,content_sha256,created_at FROM datasets WHERE content_sha256=%s", (digest,),
        ).fetchone()
    with connection.cursor() as cursor:
        cursor.executemany("INSERT INTO dataset_members VALUES (%s,%s,%s)", [(row["id"], key, value) for key, value in sample_ids.items()])
    connection.execute(
        """UPDATE samples SET retention_class='pinned', annotation_status='coco', pinned_at=coalesce(pinned_at,now())
           WHERE id=ANY(%s::uuid[])""", (list(sample_ids.values()),),
    )
    advance_revision(connection)
    return row
