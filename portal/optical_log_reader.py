"""Read optical receiver metadata and video diagnostics over a local Unix socket."""
from __future__ import annotations

import json
import os
import re
import socketserver
import sqlite3
import subprocess
import time
from datetime import UTC, date, datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


ROOT = Path("/var/lib/ads-v2-platform-223/raw-capture")
SOCKET = Path(os.environ.get("TASK4_OPTICAL_LOG_SOCKET", "/run/task4-optical-logs/reader.sock"))
INDEX_NAME = re.compile(r"index-\d{8}\.jsonl")
CODE = re.compile(r"[0-9A-Fa-f]{8}")
HK = timezone(timedelta(hours=8))
MAX_LINE = 16 * 1024


def iso(timestamp: int | None) -> str | None:
    return datetime.fromtimestamp(timestamp / 1_000_000, UTC).isoformat() if timestamp is not None else None


def receive_row(raw: bytes, filename: str, offset: int) -> tuple | None:
    try:
        row = json.loads(raw)
        if row.get("channel") != "optical" or row.get("format") != "ads.v2.raw-capture/1":
            return None
        code, at = row["messageId"], datetime.fromisoformat(row["capturedAt"])
        values = tuple(row[key] for key in ("sequence", "session", "length"))
        if not CODE.fullmatch(code) or at.utcoffset() is None or any(
            type(value) is not int or not 0 <= value < 2**63 for value in values
        ):
            return None
        return filename, offset, round(at.timestamp() * 1_000_000), at.astimezone(HK).date().isoformat(), code.upper(), *values
    except (ValueError, TypeError, KeyError, OverflowError, AttributeError):
        return None


class ReceiverIndex:
    def __init__(self, root: Path):
        self.root = root
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA max_page_count=32768;
            CREATE TABLE records (
                file TEXT, offset INTEGER, at INTEGER, day TEXT, code TEXT,
                sequence INTEGER, session INTEGER, bytes INTEGER, PRIMARY KEY(file, offset)
            );
            CREATE INDEX recent ON records(at DESC, file, offset DESC);
            CREATE INDEX per_day ON records(day, at DESC);
        """)
        self.files: dict[str, tuple] = {}
        self.refreshed_at = float("-inf")
        self.unreadable_files = 0

    def _scan(self, path: Path):
        with path.open("rb") as source:
            stat = os.fstat(source.fileno())
            identity = stat.st_dev, stat.st_ino
            prior = self.files.get(path.name)
            append = prior and prior[:2] == identity and prior[2] <= stat.st_size
            if append and prior[3] == stat.st_mtime_ns:
                return
            offset = prior[2] if append else 0
            with self.db:
                if not append:
                    self.db.execute("DELETE FROM records WHERE file=?", (path.name,))
                source.seek(offset)
                batch = []
                while offset < stat.st_size:
                    line = source.readline(min(stat.st_size - offset, MAX_LINE))
                    if not line.endswith(b"\n"):
                        if len(line) < MAX_LINE:
                            break
                        while line and not line.endswith(b"\n"):
                            line = source.readline(min(stat.st_size - source.tell(), MAX_LINE))
                        if not line:
                            break
                    else:
                        row = receive_row(line, path.name, offset)
                        if row:
                            batch.append(row)
                        if len(batch) >= 1000:
                            self.db.executemany("INSERT INTO records VALUES (?,?,?,?,?,?,?,?)", batch)
                            batch.clear()
                    offset = source.tell()
                self.db.executemany("INSERT INTO records VALUES (?,?,?,?,?,?,?,?)", batch)
            self.files[path.name] = *identity, offset, stat.st_mtime_ns

    def refresh(self):
        if time.monotonic() - self.refreshed_at < 4:
            return
        paths = [p for p in sorted(self.root.iterdir()) if INDEX_NAME.fullmatch(p.name) and not p.is_symlink()]
        lost = self.files.keys() - {p.name for p in paths}
        with self.db:
            self.db.executemany("DELETE FROM records WHERE file=?", [(name,) for name in lost])
        for name in lost:
            self.files.pop(name)
        self.unreadable_files = 0
        for path in paths:
            try:
                self._scan(path)
            except (OSError, sqlite3.DatabaseError):
                self.unreadable_files += 1
        self.refreshed_at = time.monotonic()

    def page(self, params: dict) -> dict:
        self.refresh()
        page, size = parameters(params)
        code = params.get("code")
        day = selected_day(params)
        where = "WHERE 1=1"
        values: list = []
        if day:
            where += " AND day=?"
            values.append(day.isoformat())
        if code:
            if not CODE.fullmatch(code):
                raise ValueError
            where += " AND code=?"
            values.append(code.upper())
        total = self.db.execute(f"SELECT count(*) FROM records {where}", values).fetchone()[0]
        rows = []
        for value in self.db.execute(f"""
            SELECT file,offset,at,code,sequence,session,bytes FROM records {where}
            ORDER BY at DESC, file, offset DESC LIMIT ? OFFSET ?
        """, (*values, size, size * (page - 1))):
            row = dict(value)
            rows.append({**row, "at": iso(row["at"]), "sequence": str(row["sequence"]), "session": str(row["session"])})
        span = self.db.execute("SELECT min(at),max(at),count(*) FROM records").fetchone()
        return {"rows": rows, "total": total, "page": page, "page_size": size,
                "all_records": span[2], "from": iso(span[0]), "to": iso(span[1]),
                "days": [value[0] for value in self.db.execute("SELECT DISTINCT day FROM records ORDER BY day DESC")],
                "codes": [value[0] for value in self.db.execute("SELECT DISTINCT code FROM records ORDER BY code")],
                "unreadable_files": self.unreadable_files}


def parameters(params: dict) -> tuple[int, int]:
    page, size = int(params.get("page", 1)), int(params.get("size", 40))
    if not (1 <= page <= 500000 and 1 <= size <= 100):
        raise ValueError
    return page, size


def selected_day(params: dict) -> date | None:
    return date.fromisoformat(params["day"]) if params.get("day") else None


class VideoJournal:
    def __init__(self):
        self.key = None
        self.rows: list[dict] = []
        self.refreshed_at = float("-inf")

    def page(self, params: dict) -> dict:
        page, size = parameters(params)
        current = datetime.now(HK)
        day = selected_day(params)
        if day and not current.date() - timedelta(days=30) <= day <= current.date():
            raise ValueError
        if day != self.key or time.monotonic() - self.refreshed_at >= 5:
            start = datetime.combine(day, datetime.min.time(), HK) if day else current - timedelta(days=7)
            end = start + timedelta(days=1) if day else current
            result = subprocess.run(
                ["/usr/bin/journalctl", "--no-pager", "-u", "mediamtx", "-u", "antidrone-perception-223",
                 "--since", f"@{int(start.timestamp())}", "--until", f"@{int(end.timestamp())}",
                 "--grep", "no stream is available on path 'eo01_(visible|infrared)'|Stream timeout triggered",
                 "-o", "json", "--output-fields=MESSAGE,_SYSTEMD_UNIT,__REALTIME_TIMESTAMP", "-n", "10000"],
                check=True, capture_output=True, timeout=15,
            )
            rows = []
            for line in result.stdout.splitlines():
                event = json.loads(line)
                message = event["MESSAGE"]
                camera = re.search(r"'eo01_(visible|infrared)'", message)
                rows.append({"at": iso(int(event["__REALTIME_TIMESTAMP"])), "source": event.get("_SYSTEMD_UNIT"),
                             "channel": camera[1] if camera else None, "kind": "no_input" if camera else "timeout"})
            self.rows = sorted(rows, key=lambda row: row["at"], reverse=True)
            self.key, self.refreshed_at = day, time.monotonic()
        return {"rows": self.rows[(page - 1) * size:page * size], "total": len(self.rows),
                "page": page, "page_size": size, "limited": len(self.rows) == 10000}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        try:
            params = {key: values[0] for key, values in parse_qs(url.query, max_num_fields=8).items()}
            if url.path == "/receive":
                payload = self.server.receivers.page(params)
            elif url.path == "/video":
                payload = self.server.video.page(params)
            else:
                return self.send_error(404)
        except ValueError:
            return self.send_error(422, "invalid log filters")
        except (OSError, sqlite3.DatabaseError, subprocess.SubprocessError):
            return self.send_error(503, "log source unavailable")
        raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


def serve():
    SOCKET.unlink(missing_ok=True)
    with socketserver.UnixStreamServer(str(SOCKET), Handler) as server:
        server.receivers, server.video = ReceiverIndex(ROOT), VideoJournal()
        os.chown(SOCKET, -1, 10001)
        SOCKET.chmod(0o660)
        server.serve_forever()


if __name__ == "__main__":
    serve()
