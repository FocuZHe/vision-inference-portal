"""Build the model registry from local, self-contained YOLO ONNX artifacts."""
import argparse
import hashlib
import json
import re

import numpy as np
from pathlib import Path
from tempfile import NamedTemporaryFile

from serving.detection_runtime import CPU_PROVIDER, IMAGE_SIZE, _open_session
from serving.model_registry import ROOT


def validate(path: Path, batch: int) -> None:
    session = _open_session(path, CPU_PROVIDER, intra_op_threads=1)
    [input_meta] = session.get_inputs()
    expected = [batch, 3, IMAGE_SIZE, IMAGE_SIZE]
    if input_meta.type != "tensor(float)" or (batch == 1 and input_meta.shape != expected):
        raise ValueError(f"{path.name}: expected FP32 {expected}")
    # Batch exports may use symbolic dimensions. Verify a real eight-frame invocation.
    [prediction] = session.run(None, {input_meta.name: np.zeros(expected, dtype=np.float32)})
    shape = prediction.shape
    if len(shape) != 3 or shape[0] != batch or min(shape[1:]) != 5 or max(shape[1:]) <= 5:
        raise ValueError(f"{path.name}: expected single-class YOLO xywh + score without embedded NMS")


def register(active: str, root: Path = ROOT) -> None:
    directory = root / "artifacts/onnx"
    models = []
    for path in sorted(directory.glob("*-fp32.onnx")):
        name = path.name.removesuffix("-fp32.onnx")
        if name.endswith("-batch"):
            if not path.with_name(name.removesuffix("-batch") + "-fp32.onnx").is_file():
                raise ValueError(f"Missing single-frame model for {name}")
            continue
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name) or name == "active":
            raise ValueError(f"Invalid model name: {name}")
        validate(path, 1)
        batch = directory / f"{name}-batch-fp32.onnx"
        if batch.exists():
            validate(batch, 8)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        models.append({
            "modelId": name, "family": "detection", "role": "active" if name == active else "rollback",
            "path": path.relative_to(root).as_posix(), "sha256": digest, "format": "onnx",
            "trainingSource": "local", "inputSize": IMAGE_SIZE, "classes": {"0": ["drone"]},
            "profile": "fp32",
        })
    if not any(model["modelId"] == active for model in models):
        raise ValueError(f"Missing {directory / (active + '-fp32.onnx')}")
    target = root / "artifacts/registry/models.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=target.parent, delete=False, encoding="utf8") as stream:
        json.dump({"models": models}, stream, indent=2)
    temporary = Path(stream.name)
    temporary.chmod(0o644)
    temporary.replace(target)
    print(f"Registered {len(models)} model(s). Active: {active}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("active", help="model ID without -fp32.onnx")
    register(parser.parse_args().active)
