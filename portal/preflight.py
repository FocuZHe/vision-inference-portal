from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


DEFAULT_MIN_FREE_GIB = 5


def _cpus(text: str) -> set[int]:
    result = set()
    for field in text.split(","):
        bounds = [int(value) for value in field.split("-")]
        if bounds[0] < 0 or len(bounds) > 2 or bounds[-1] < bounds[0]:
            raise ValueError("invalid CPU set")
        result.update(range(bounds[0],bounds[-1]+1))
    return result


def inspect_storage(root: Path, existing_service: Path, min_free_bytes: int = DEFAULT_MIN_FREE_GIB * 1024**3) -> dict:
    root = root.resolve(strict=True)
    existing_service = existing_service.resolve(strict=True)
    if root.is_relative_to(existing_service) or existing_service.is_relative_to(root):
        raise RuntimeError("portal data needs a dedicated directory outside the existing inference service")
    usage = shutil.disk_usage(root)
    if usage.free < min_free_bytes:
        raise RuntimeError("portal storage has less than the configured free-space reserve")
    for name in ("work", "pg"):
        path = root / name
        if not path.is_dir() or path.is_symlink():
            raise RuntimeError(f"portal data directory needs its own existing {name} subdirectory")
        if shutil.disk_usage(path).free < min_free_bytes:
            raise RuntimeError(f"portal {name} storage has less than the configured free-space reserve")
    return {"total_bytes": usage.total, "free_bytes": usage.free}


def inspect_affinity(production: set[int], background: set[int], database: set[int], control: set[int]) -> None:
    online = set(os.sched_getaffinity(0))
    reserved = set(production)
    for cpu in production:
        siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
        reserved.update(_cpus(siblings))
    configured = (background,database,control)
    if not production <= online or not all(group and group <= online for group in configured):
        raise RuntimeError("configured CPU set contains unavailable CPUs")
    for group in configured:
        if group & reserved:
            raise RuntimeError("portal CPU group overlaps another group or a production SMT sibling")
        reserved.update(group)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--existing-service", type=Path, default=Path("/opt/vision/inference"))
    parser.add_argument("--production-cpuset", required=True)
    parser.add_argument("--min-free-gib", type=int, default=DEFAULT_MIN_FREE_GIB)
    args = parser.parse_args()
    if args.min_free_gib < 1:
        parser.error("--min-free-gib must be at least 1")
    root = Path(os.environ["PORTAL_HOST_DATA_ROOT"])
    result = inspect_storage(root,args.existing_service,args.min_free_gib * 1024**3)
    inspect_affinity(_cpus(args.production_cpuset),*(_cpus(os.environ[f"PORTAL_{name}_CPUSET"]) for name in ("WORKER","DB","CONTROL")))
    print(f"Portal preflight passed with {result['free_bytes']} bytes available")


if __name__ == "__main__":
    main()
