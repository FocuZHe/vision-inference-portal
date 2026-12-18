from __future__ import annotations

import argparse
import json
import re
import time
from functools import partial
from pathlib import Path

from portal.catalog import register_local_sample, seed_models
from portal.config import ROOT, Settings
from portal.db import Database
from portal.events import Source, ingest_batch, utc_stamp
from portal.storage import NoCapacity


REPORT = ROOT / "artifacts" / "reports" / "linux-gpu-acceptance-2026-11-23"


def replay(db: Database, settings: Settings, with_samples: bool = True) -> dict[str, int]:
    sources = [
        Source("task4_linux_gpu_soak", REPORT / "soak.jsonl", "task4-soak", "linux-gpu-2026-11-23"),
        Source("task4_gpu_resources", REPORT / "gpu-and-health.jsonl", "task4-resources"),
    ]
    totals = {}
    for source in sources:
        accepted = 0
        offset = -1
        while offset < source.path.stat().st_size:
            result = ingest_batch(db, source)
            if result.rejected:
                raise RuntimeError(f"fixture replay rejected {result.rejected} records from {source.name}")
            accepted += result.accepted
            if result.byte_offset == offset:
                break
            offset = result.byte_offset
        totals[source.name] = accepted
    seed_models(db, settings)
    if with_samples:
        register_local_sample(db, settings, ROOT / "artifacts" / "fixtures" / "ten-second-1080p.mp4", "video", fixture=True)
        for image in sorted((ROOT / "artifacts" / "fixtures" / "smoke").glob("*.jpg")):
            register_local_sample(db, settings, image, "image", fixture=True)
    return totals


def main() -> None:
    cli = argparse.ArgumentParser(prog="python -m portal.cli")
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("replay")
    register = sub.add_parser("register-models")
    register.add_argument("release_root", type=Path)
    collect = sub.add_parser("collect")
    collect.add_argument("source")
    collect.add_argument("path", type=Path)
    collect.add_argument("--follow", action="store_true")
    sample = sub.add_parser("register-sample")
    sample.add_argument("kind", choices=("image", "video"))
    sample.add_argument("path", type=Path)
    capture = sub.add_parser("sample-frame")
    capture.add_argument("path", type=Path)
    capture.add_argument("source")
    capture.add_argument("frame_key")
    capture.add_argument("captured_at")
    capture.add_argument("--reason", choices=("low_confidence","error","multi_target"), action="append", default=[])
    args = cli.parse_args()
    settings = Settings.from_env()
    db = Database(settings.database_url)
    if args.command == "replay":
        print(json.dumps(replay(db, settings), ensure_ascii=False))
    elif args.command == "register-models":
        release_root = args.release_root.resolve(strict=True)
        print(json.dumps({"models_registered": seed_models(db, settings, release_root)}))
    elif args.command == "register-sample":
        print(json.dumps(register_local_sample(db, settings, args.path, args.kind), ensure_ascii=False, default=str))
    elif args.command == "sample-frame":
        from portal.sampling import admit
        print(json.dumps(admit(db,settings,args.path,args.source,args.frame_key,utc_stamp(args.captured_at),set(args.reason)),
                         ensure_ascii=False,default=str))
    elif args.command == "collect":
        if not settings.live_enabled:
            cli.error("set PORTAL_LIVE_ENABLED=1 once the production source is approved")
        source = Source(args.source, args.path, "production-jsonl")
        from portal.sampling import sample_from_log
        sample_media = partial(sample_from_log, db, settings) if settings.historical_roots else None
        recover_at = 0.0
        checkpoints: dict[Path, tuple[int, int, int, int]] = {}
        while True:
            try:
                _collect_once(db, source, args.follow, checkpoints, sample_media)
            except NoCapacity as error:
                if not args.follow:
                    raise
                now = time.monotonic()
                if now >= recover_at:
                    print(f"collector paused: {error}", flush=True)
                    recover_at = now + 60
            if not args.follow:
                return
            time.sleep(2)


def _collect_once(db: Database, source: Source, follow: bool, checkpoints: dict, sample_media=None) -> None:
    rotated = []
    if follow:
        rotated = sorted(file for file in source.path.parent.glob(f"{source.path.name}.*")
                         if re.fullmatch(r"\d{4}-\d{2}-\d{2}", file.suffix.removeprefix(".")))
    files = (*rotated, source.path)
    for expired in checkpoints.keys() - set(files):
        del checkpoints[expired]
    for file in files:
        offset = -1
        while True:
            try:
                snapshot = file.stat()
                identity = (snapshot.st_dev, snapshot.st_ino, snapshot.st_size, snapshot.st_mtime_ns)
                if follow and checkpoints.get(file) == identity:
                    break
                stats = ingest_batch(db, Source(source.name, file, source.adapter), sample_media=sample_media)
            except FileNotFoundError:
                if not follow:
                    raise
                break
            if stats.accepted or stats.rejected or not follow:
                print(json.dumps(vars(stats)), flush=True)
            if stats.byte_offset >= snapshot.st_size or stats.byte_offset == offset:
                checkpoints[file] = identity
                break
            offset = stats.byte_offset


if __name__ == "__main__":
    main()
