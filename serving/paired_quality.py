from __future__ import annotations

import base64
import tempfile
from pathlib import Path

from serving.contracts import InferenceRequest, Provenance, QualityResult
from serving.model_registry import ModelRecord


class PairedQualityRuntime:
    def __init__(self, score: ModelRecord, event: ModelRecord):
        from services.task3_quality_service.inference import load_models

        if score.family != "quality" or event.family != "quality" or score.profile != event.profile:
            raise ValueError("quality release requires one matching score and event profile")
        self.engine = load_models(score.absolute_path, event.absolute_path, allow_candidate=score.profile != "baseline",
                                  expected_quality_sha256=score.sha256, expected_event_sha256=event.sha256,
                                  require_hashes=True)

    def analyze_request(self, request: InferenceRequest, fixtures: dict[str, Path]) -> dict:
        from services.task3_quality_service.inference import ServiceAnalysisError
        from services.task3_quality_service.registry import RegisteredVideo

        def analyze(path: Path, video_id: str) -> dict:
            video = RegisteredVideo(video_id, path, "visible", request.fixtureId is not None)
            try:
                result = self.engine.analyze(video, request.requestId, request.receivedAt)
            except ServiceAnalysisError as error:
                raise ValueError("quality video could not be analyzed") from error
            payload = result.model_dump(mode="json", by_alias=True)
            payload["provenance"] = {
                key: value for key, value in payload["provenance"].items() if key in Provenance.model_fields
            }
            return QualityResult.model_validate(payload).model_dump(mode="json")

        if request.fixtureId:
            source = fixtures.get(request.fixtureId)
            if source is None or not source.is_file():
                raise ValueError("unknown quality test fixture")
            return analyze(source, request.fixtureId)
        if not request.videoBase64:
            raise ValueError("paired quality runtime requires a video")
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "video.mp4"
            source.write_bytes(base64.b64decode(request.videoBase64, validate=True))
            return analyze(source, request.requestId)
