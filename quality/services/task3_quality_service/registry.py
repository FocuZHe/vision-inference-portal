from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUPPORTED_VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".webm"}
CHANNEL_TYPES = {"visible", "infrared", "unknown"}


@dataclass(frozen=True)
class RegisteredVideo:
    video_id: str
    path: Path
    channel_type: str
    is_synthetic: bool
    observed_at: str | None = None
    sha256: str | None = None


def _resolve_under_root(raw_path: Any, data_root: Path) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("registered video path must be a non-empty string")
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = data_root / candidate
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise ValueError("registered video does not exist") from exc
    if not resolved.is_relative_to(data_root):
        raise ValueError("registered video path is outside data root")
    if not resolved.is_file():
        raise ValueError("registered video must be a regular file")
    return resolved


def load_registry(registry_path: Path, data_root: Path) -> dict[str, RegisteredVideo]:
    root = data_root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("data root must be a directory")
    try:
        document = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("cannot read video registry") from exc
    rows = document.get("videos") if isinstance(document, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("video registry must contain at least one video")

    registry: dict[str, RegisteredVideo] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("video registry entries must be objects")
        video_id = row.get("videoId")
        channel_type = row.get("channelType", "visible")
        is_synthetic = row.get("isSynthetic", False)
        observed_at = row.get("observedAt")
        if not isinstance(video_id, str) or not video_id.strip() or len(video_id) > 200:
            raise ValueError("registered videoId must contain 1 to 200 characters")
        if video_id in registry:
            raise ValueError(f"duplicate registered videoId: {video_id}")
        if channel_type not in CHANNEL_TYPES:
            raise ValueError(f"unsupported channelType for {video_id}")
        if not isinstance(is_synthetic, bool):
            raise ValueError(f"isSynthetic must be boolean for {video_id}")
        sha256 = row.get("sha256")
        if not isinstance(sha256, str) or re.fullmatch(r"[0-9a-f]{64}", sha256) is None:
            raise ValueError(f"registered video SHA-256 is missing or invalid for {video_id}")
        if observed_at is not None and not isinstance(observed_at, str):
            raise ValueError(f"observedAt must be a string for {video_id}")
        registry[video_id] = RegisteredVideo(
            video_id=video_id,
            path=_resolve_under_root(row.get("path"), root),
            channel_type=channel_type,
            is_synthetic=is_synthetic,
            observed_at=observed_at,
            sha256=sha256,
        )
    return registry
