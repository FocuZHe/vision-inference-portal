from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from uuid import uuid4


MAX_UPLOAD_BYTES = 50 * 1024**2
CACHE_LIMIT_BYTES = 512 * 1024**2
DATABASE_LIMIT_BYTES = 4 * 1024**3
MAX_MODEL_FILE_BYTES = 1024**3
EVALUATION_LIMIT_BYTES = 256 * 1024**2


class NoCapacity(RuntimeError):
    pass


class InvalidUpload(ValueError):
    pass


def check_writable(root: Path, extra_bytes: int = 0) -> None:
    if not root.is_dir():
        raise NoCapacity("configured portal data directory is unavailable")
    if shutil.disk_usage(root).free <= extra_bytes:
        raise NoCapacity("not enough space for this write")


def image_type(path: Path) -> str:
    with path.open("rb") as stream:
        prefix = stream.read(16)
    if prefix.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if prefix.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if prefix.startswith(b"RIFF") and prefix[8:12] == b"WEBP":
        return "image/webp"
    raise InvalidUpload("image signature must be JPEG, PNG or WebP")


def directory_bytes(directory: Path) -> int:
    return sum(path.stat().st_size for path in directory.iterdir() if path.is_file() and not path.is_symlink()) if directory.is_dir() else 0


def check_cache(root: Path, extra_bytes: int) -> None:
    check_writable(root, extra_bytes)
    if directory_bytes(root / "uploads") + directory_bytes(root / "transcoded") + extra_bytes > CACHE_LIMIT_BYTES:
        raise NoCapacity("temporary upload and transcode cache is at its 512 MiB budget")


def check_database_budget(connection) -> None:
    row = connection.execute("SELECT pg_database_size(current_database()) AS bytes").fetchone()
    if row["bytes"] >= DATABASE_LIMIT_BYTES:
        raise NoCapacity("portal database is at its 4 GiB budget")


async def store_upload(root: Path, chunks, kind: str) -> tuple[str, str, int]:
    check_cache(root, MAX_UPLOAD_BYTES)
    directory = root / "uploads"
    directory.mkdir(exist_ok=True)
    working = directory / f"{uuid4()}.part"
    digest = hashlib.sha256()
    size = 0
    try:
        with working.open("xb") as stream:
            async for data in chunks:
                size += len(data)
                if size > MAX_UPLOAD_BYTES:
                    raise InvalidUpload("upload exceeds 50 MiB")
                if data:
                    check_writable(root, len(data))
                    digest.update(data)
                    stream.write(data)
        if not size:
            raise InvalidUpload("upload is empty")
        if kind == "image":
            image_type(working)
        name = digest.hexdigest()
        target = working.with_suffix("")
        os.replace(working, target)
        return name, target.relative_to(root).as_posix(), size
    finally:
        working.unlink(missing_ok=True)
