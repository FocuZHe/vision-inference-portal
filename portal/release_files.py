from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from portal.config import ROOT
from portal.storage import MAX_MODEL_FILE_BYTES


REGISTRY = Path("artifacts/registry/models.json")
FIXTURE = Path("artifacts/fixtures/ten-second-1080p.mp4")
ONNX = Path("artifacts/onnx")
QUALITY_ROOT = Path("quality")
SMOKE_IMAGES = Path("artifacts/fixtures/smoke")
MANIFEST = "portal-release.json"


def _file(root: Path, relative: Path) -> Path:
    resolved = (root / relative).resolve(strict=True)
    if relative.is_absolute() or not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"release file must be inside the source tree: {relative}")
    return resolved


def _required_files(root: Path) -> tuple[set[Path], dict[Path, str]]:
    models = json.loads(_file(root, REGISTRY).read_text(encoding="utf-8"))["models"]
    paths = {REGISTRY, FIXTURE}
    expected_weights = {}
    for model in models:
        version = model["modelId"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,200}", version):
            raise ValueError("invalid version in registry")
        weight = Path(model["path"])
        expected_weights[weight] = model["sha256"]
        paths.add(weight)
        if model["family"] == "detection":
            paths.update((ONNX / f"{version}-fp32.onnx", ONNX / f"{version}-batch-fp32.onnx"))
    smoke = sorted(path.relative_to(root) for path in (root / SMOKE_IMAGES).glob("*.jpg") if path.is_file())
    if len(smoke) < 4:
        raise ValueError("release staging requires the fixed JPEG smoke samples")
    paths.update(smoke[:4])
    if not any(model["family"] == "quality" for model in models):
        return paths, expected_weights
    for package in ("services/task3_quality_service", "shared_contracts"):
        modules = sorted((root / QUALITY_ROOT / package).glob("*.py"))
        if not modules:
            raise ValueError(f"missing quality runtime package {package}")
        paths.update(path.relative_to(root) for path in modules)
    paths.update(QUALITY_ROOT / "scripts" / name for name in (
        "diagnose_events.py", "extract_anomaly_features.py", "extract_combined_features.py",
        "extract_features.py", "quality_experiment.py", "train_quality.py",
    ))
    return paths, expected_weights


def _metadata(root: Path) -> dict:
    paths, weights = _required_files(root)
    files = {}
    for relative in sorted(paths):
        path = _file(root, relative)
        size = path.stat().st_size
        if (relative in weights or relative.parent == ONNX) and size > MAX_MODEL_FILE_BYTES:
            raise ValueError(f"registered model file exceeds 1 GiB: {relative}")
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if relative in weights and checksum != weights[relative]:
            raise ValueError(f"registered weight has an unexpected SHA-256: {relative}")
        files[relative.as_posix()] = {"sha256": checksum, "bytes": size}
    return {"schema_version": 1, "files": files}


def stage(source: Path, destination: Path) -> dict:
    source = source.resolve(strict=True)
    manifest = _metadata(source)
    destination.mkdir(exist_ok=False)
    for name in manifest["files"]:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with _file(source, Path(name)).open("rb") as reader, target.open("xb") as output:
            shutil.copyfileobj(reader, output, 1024 * 1024)
    if _metadata(destination.resolve()) != manifest:
        raise ValueError("release source changed while staging")
    with (destination / MANIFEST).open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return manifest


def verify(directory: Path) -> dict:
    root = directory.resolve(strict=True)
    expected = json.loads(_file(root, Path(MANIFEST)).read_text(encoding="utf-8"))
    observed = _metadata(root)
    if observed != expected:
        raise ValueError("release files differ from the staged SHA-256 manifest")
    return observed


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage or verify the Task 4 release files")
    parser.add_argument("action", choices=("stage", "verify"))
    parser.add_argument("directory", type=Path)
    arguments = parser.parse_args()
    manifest = stage(ROOT, arguments.directory) if arguments.action == "stage" else verify(arguments.directory)
    print(json.dumps({"files": len(manifest["files"]), "bytes": sum(row["bytes"] for row in manifest["files"].values())}))


if __name__ == "__main__":
    main()
