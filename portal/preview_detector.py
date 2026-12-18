"""CPU-only detector for models enabled in the website preview catalog."""

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from anyio import CapacityLimiter, to_thread

from serving.detection_runtime import CPU_PROVIDER, _decode, _letterbox, _open_session


EXPOSURE_PREVIEW_VERSION = "model-b-exposure-960-epoch20"
D052_PREVIEW_VERSION = "model-b-d052-mixed-960-epoch20"


class PreviewDetector:
    size = 960

    def __init__(self, artifacts: dict[str, Path]) -> None:
        self.versions = tuple(artifacts)
        self._artifacts = dict(artifacts)
        self._session = None
        self._active_version = None
        self._input_name = None
        self._limiter = CapacityLimiter(1)

    def _load_version(self, version: str) -> None:
        if self._active_version == version:
            return
        artifact = self._artifacts[version]
        # Keep a single ONNX arena within the preview container's memory limit.
        self._session = None
        self._active_version = None
        self._input_name = None
        session = _open_session(artifact, CPU_PROVIDER, intra_op_threads=1, spinning=False)
        [model_input] = session.get_inputs()
        if model_input.shape != [1, 3, self.size, self.size] or model_input.type != "tensor(float)":
            raise ValueError("Unexpected preview input shape or precision")
        self._session = session
        self._active_version = version
        self._input_name = model_input.name

    def _predict(self, jpeg: bytes) -> list[dict]:
        image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("JPEG could not be decoded")
        height, width = image.shape[:2]
        canvas, ratio, (pad_x, pad_y) = _letterbox(image, self.size)
        rgb_chw = canvas[..., ::-1].transpose(2, 0, 1)
        tensor = np.ascontiguousarray(rgb_chw[np.newaxis], dtype=np.float32)
        tensor /= np.float32(255)
        prediction = self._session.run(None, {self._input_name: tensor})[0]
        boxes = _decode(prediction, width, height, ratio, (round(pad_x - .1), round(pad_y - .1)))
        return [
            {"bboxXyxy": box.bboxXyxy, "label": box.label, "confidence": box.confidence}
            for box in boxes
            if box.bboxXyxy[0] < box.bboxXyxy[2] and box.bboxXyxy[1] < box.bboxXyxy[3]
        ]

    async def predict_frames(self, version: str, images: list[bytes]) -> tuple[list[dict], float]:
        def run() -> tuple[list[dict], float]:
            self._load_version(version)
            start = perf_counter()
            frames = [{"boxes": self._predict(jpeg)} for jpeg in images]
            return frames, (perf_counter() - start) * 1_000

        return await to_thread.run_sync(run, limiter=self._limiter)
