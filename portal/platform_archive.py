"""Read the platform's camera logs without copying frames or persisting an index."""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import time
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from threading import Lock


DIGEST = re.compile(r"[a-f0-9]{64}")
HONG_KONG = timezone(timedelta(hours=8))
MAX_LINE = 64 * 1024


def frame_row(line: bytes, camera: str) -> dict | None:
    try:
        row = json.loads(line)
        digest = row["sha256"]
        if (row["format"] != "ads.v2.raw-video/1" or row["encoding"] != "jpeg"
                or row["cameraId"] != camera or not DIGEST.fullmatch(digest) or row["rawRef"] != f"sha256:{digest}"):
            return None
        received_us = row["receivedAtUs"]
        capture_us = row.get("mediaCaptureUs") or received_us
        sequence, epoch = row["sequence"], row["streamEpoch"]
        width, height = row["width"], row["height"]
        if any(type(value) is not int or not 0 <= value < 2**63 for value in
               (received_us, capture_us, sequence, epoch, width, height)):
            return None
        isotime(received_us)
        isotime(capture_us)
        if not (0 < width <= 8192 and 0 < height <= 8192):
            return None
        pts = row.get("mediaPtsMs")
        if pts is not None and (type(pts) not in (int, float) or not math.isfinite(pts)):
            return None
        return {"id": digest, "camera": camera, "received_us": received_us, "capture_us": capture_us,
                "sequence": sequence, "epoch": epoch, "width": width, "height": height, "pts_ms": pts}
    except (ValueError, TypeError, KeyError, OverflowError, OSError):
        return None


def isotime(value: int) -> str:
    return datetime.fromtimestamp(value / 1_000_000, UTC).isoformat()


def public_row(row: dict) -> dict:
    row["received_at"] = isotime(row.pop("received_us"))
    row["captured_at"] = isotime(row["capture_us"])
    return row


class PlatformArchive:
    def __init__(self, indexes: Path, evidence: Path):
        self.indexes, self.evidence = indexes, evidence
        self.lock = Lock()
        self.refreshed_at = float("-inf")
        self.checkpoints: dict[str, tuple[int, int, int, int]] = {}
        self.unreadable = 0
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA max_page_count=24576;
            CREATE TABLE frames (
                camera TEXT, offset INTEGER, id TEXT, received_us INTEGER, capture_us INTEGER,
                sequence INTEGER, epoch INTEGER, width INTEGER, height INTEGER, pts_ms REAL,
                PRIMARY KEY(camera, offset)
            );
            CREATE INDEX by_time ON frames(camera, capture_us DESC, offset DESC);
            CREATE INDEX by_digest ON frames(id);
            CREATE TABLE media (id TEXT PRIMARY KEY);
        """)

    def _read(self, path: Path) -> None:
        camera = path.stem
        with path.open("rb") as source:
            info = os.fstat(source.fileno())
            previous = self.checkpoints.get(camera)
            same_file = previous and previous[:2] == (info.st_dev, info.st_ino) and previous[2] <= info.st_size
            if same_file and previous[3] == info.st_mtime_ns:
                return
            offset = previous[2] if same_file else 0
            with self.db:
                if not same_file:
                    self.db.execute("DELETE FROM frames WHERE camera=?", (camera,))
                source.seek(offset)
                while offset < info.st_size:
                    limit = min(MAX_LINE, info.st_size - offset)
                    raw = source.readline(limit)
                    if not raw.endswith(b"\n"):
                        if len(raw) < MAX_LINE:
                            break
                        while raw and not raw.endswith(b"\n"):
                            raw = source.readline(min(MAX_LINE, info.st_size - source.tell()))
                        if not raw:
                            break
                        offset = source.tell()
                        continue
                    row = frame_row(raw, camera)
                    if row:
                        self.db.execute("""
                            INSERT INTO frames VALUES (:camera,:offset,:id,:received_us,:capture_us,:sequence,
                                                       :epoch,:width,:height,:pts_ms)
                        """, dict(row, offset=offset))
                    offset = source.tell()
            self.checkpoints[camera] = (info.st_dev, info.st_ino, offset, info.st_mtime_ns)

    def _media(self):
        with os.scandir(self.evidence) as root:
            for item in root:
                if item.name.endswith(".bin") and DIGEST.fullmatch(item.name[:-4]) and item.is_file(follow_symlinks=False):
                    yield (item.name[:-4],)
                elif re.fullmatch(r"[a-f0-9]{2}", item.name) and item.is_dir(follow_symlinks=False):
                    with os.scandir(item.path) as nested:
                        for file in nested:
                            if (file.name.endswith(".bin") and file.name.startswith(item.name)
                                    and DIGEST.fullmatch(file.name[:-4]) and file.is_file(follow_symlinks=False)):
                                yield (file.name[:-4],)

    def _refresh(self) -> None:
        if time.monotonic() - self.refreshed_at < 5:
            return
        self.unreadable = 0
        paths = sorted(self.indexes.glob("*.jsonl"))
        removed = set(self.checkpoints) - {path.stem for path in paths}
        with self.db:
            self.db.executemany("DELETE FROM frames WHERE camera=?", [(name,) for name in removed])
        for name in removed:
            self.checkpoints.pop(name)
        for path in paths:
            try:
                self._read(path)
            except (OSError, sqlite3.DatabaseError):
                self.unreadable += 1
        with self.db:
            self.db.execute("DELETE FROM media")
            self.db.executemany("INSERT OR IGNORE INTO media VALUES (?)", self._media())
        self.refreshed_at = time.monotonic()

    def indexed(self, digest: str) -> bool:
        with self.lock:
            self._refresh()
            return self.db.execute("SELECT 1 FROM frames WHERE id=? LIMIT 1", (digest,)).fetchone() is not None

    def retained_frames(self, digests: list[str]) -> list[dict]:
        if not digests:
            return []
        placeholders = ",".join("?" for _ in digests)
        with self.lock:
            self._refresh()
            rows = self.db.execute(
                f"""SELECT frames.* FROM frames JOIN media USING(id)
                    WHERE frames.id IN ({placeholders}) ORDER BY capture_us DESC, offset DESC""",
                digests,
            ).fetchall()
        return [public_row(dict(row)) for row in rows]

    def page(self, camera: str | None, day: date | None, available: bool, page: int, size: int,
             seek: datetime | None = None) -> dict:
        with self.lock:
            self._refresh()
            channels = [dict(row) for row in self.db.execute("""
                SELECT camera, count(*) AS records, count(media.id) AS available
                FROM frames LEFT JOIN media USING(id) GROUP BY camera ORDER BY camera
            """)]
            camera = camera or next((row["camera"] for row in channels if "-vis-" in row["camera"]),
                                    channels[0]["camera"] if channels else "")
            days = [dict(row) for row in self.db.execute("""
                SELECT date(capture_us/1000000,'unixepoch','+8 hours') AS day,
                       count(*) AS records, count(media.id) AS available
                FROM frames LEFT JOIN media USING(id) WHERE camera=? GROUP BY day ORDER BY day DESC
            """, (camera,))]
            params: list = [camera]
            criteria = "camera=?"
            if day:
                start = int(datetime.combine(day, datetime.min.time(), HONG_KONG).timestamp() * 1_000_000)
                criteria += " AND capture_us >= ? AND capture_us < ?"
                params.extend((start, start + 86400_000_000))
            coverage = self.db.execute(f"""
                SELECT min(capture_us) AS log_from, max(capture_us) AS log_to,
                       min(capture_us) FILTER (WHERE media.id IS NOT NULL) AS media_from,
                       max(capture_us) FILTER (WHERE media.id IS NOT NULL) AS media_to
                FROM frames LEFT JOIN media USING(id) WHERE {criteria}
            """, params).fetchone()
            if available:
                criteria += " AND media.id IS NOT NULL"
            where = f"FROM frames LEFT JOIN media USING(id) WHERE {criteria}"
            total = self.db.execute(f"SELECT count(*) {where}", params).fetchone()[0]
            selected = None
            if seek and total:
                timestamp = round(seek.timestamp() * 1_000_000)
                newer = self.db.execute(f"SELECT count(*) {where} AND capture_us > ?", (*params, timestamp)).fetchone()[0]
                page, selected = divmod(min(newer, total - 1), size)
                page += 1
            rows = [public_row(dict(row)) for row in self.db.execute(f"""
                SELECT frames.*, (media.id IS NOT NULL) AS has_media {where}
                ORDER BY capture_us DESC, offset DESC LIMIT ? OFFSET ?
            """, (*params, size, (page - 1) * size))]
            return {"camera": camera, "channels": channels, "days": days, "total": total, "rows": rows,
                    "unreadable_indexes": self.unreadable, "page": page, "page_size": size,
                    "selected_offset": rows[selected]["offset"] if selected is not None else None,
                    "coverage": {key: isotime(value) if value is not None else None for key, value in dict(coverage).items()}}


def learning_page(path: Path, page: int, size: int) -> dict:
    rows = []
    with path.open("rb") as source:
        for line in source:
            try:
                data = json.loads(line)
                stamp = datetime.fromisoformat(data["at"])
                run, state = data["runId"], data["state"]
                if stamp.utcoffset() is None or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", run) or not re.fullmatch(r"[a-z_]{1,48}", state):
                    continue
                row = {"observed_at": stamp.isoformat(), "run": run, "state": state}
                for key in ("verifiedBoxes", "required"):
                    if type(data.get(key)) is int:
                        row[key] = data[key]
                for key in ("examples", "truthLabels"):
                    value = data.get("summary", {}).get(key)
                    if type(value) is int:
                        row[key] = value
                rows.append(row)
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
    rows.sort(key=lambda row: row["observed_at"], reverse=True)
    start = (page - 1) * size
    return {"total": len(rows), "rows": rows[start:start + size], "page": page, "page_size": size}
