from __future__ import annotations

import hmac
import os
import re
from dataclasses import dataclass

from fastapi import Request
from pydantic import Field

from serving.contracts import InferenceRequest


_MODEL_ID = re.compile(r"[A-Za-z0-9_.-]{1,200}\Z")
_REQUEST_ID = re.compile(r"[A-Za-z0-9_.:-]{1,200}\Z")


class ManagedInferenceRequest(InferenceRequest):
    modelVersion: str | None = Field(default=None, min_length=1, max_length=200)


@dataclass(frozen=True)
class ManagedIngress:
    token: str
    detection: str | None
    quality: str | None
    event: str | None
    release_id: str

    @classmethod
    def configured(cls) -> ManagedIngress | None:
        token = os.environ.get("TASK4_GATEWAY_TOKEN", "")
        if not token:
            return None
        detection = os.environ.get("TASK4_MANAGED_DETECTION_MODEL")
        quality = os.environ.get("TASK4_MANAGED_QUALITY_MODEL")
        event = os.environ.get("TASK4_MANAGED_EVENT_MODEL")
        versions = (detection, quality, event)
        if not any(versions) or bool(quality) != bool(event) or any(item and (not _MODEL_ID.fullmatch(item) or item == "active") for item in versions):
            raise RuntimeError("managed instances require a configured model version")
        return cls(token, detection, quality, event, os.environ.get("TASK4_MANAGED_RELEASE_ID", ""))

    def authorized(self, request: Request) -> bool:
        return hmac.compare_digest(request.headers.get("X-Task4-Internal-Token", "").encode(), self.token.encode())

    def version(self, task: str) -> str | None:
        return self.quality if task == "quality" else self.detection if task == "detection" else None


def resolve_managed(request: ManagedInferenceRequest, mode: str, selected: str, deployed: str | None) -> str | None:
    if deployed is None or selected != deployed:
        return "MODEL_VERSION_NOT_SERVING"
    if mode == "legacy_body":
        return None if request.modelVersion == deployed else "MODEL_VERSION_CONFLICT"
    if mode not in {"active", "pinned"}:
        return "INVALID_INPUT"
    valid = {None, deployed, "active"} if mode == "active" else {None, deployed}
    return None if request.modelVersion in valid else "MODEL_VERSION_CONFLICT"


def reported_version(value: str | None) -> str:
    return value if value and _MODEL_ID.fullmatch(value) else ""


def reported_request_id(value: str) -> str:
    return value if _REQUEST_ID.fullmatch(value) else ""


def summarize_detections(result: dict) -> dict | None:
    if "boxes" in result:
        rows = [result]
    elif "frames" in result:
        rows = result["frames"]
    else:
        return None
    if not isinstance(rows,list) or not all(isinstance(row,dict) and isinstance(row.get("boxes"),list) for row in rows):
        return None
    buckets = [0] * 10
    for row in rows:
        for box in row["boxes"]:
            score = box.get("confidence")
            if isinstance(score,(float,int)) and 0<=score<=1:
                buckets[min(9,int(score*10))] += 1
    return {"scored_frames":len(rows),"frames_with_boxes":sum(bool(row["boxes"]) for row in rows),
            "box_count":sum(buckets),"confidence_buckets":buckets}
