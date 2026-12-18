from __future__ import annotations

import hashlib
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from scripts.diagnose_events import EVENT_CLASSES, EVENT_FEATURE_PROFILE_COLUMNS, predict_intervals
from scripts.diagnose_events import MODEL_VERSION as EVENT_MODEL_VERSION
from scripts.extract_anomaly_features import CLASS_NAMES, FEATURE_COLUMNS as EVENT_FEATURES
from scripts.extract_combined_features import extract_quality_and_event_features
from scripts.train_quality import FEATURE_COLUMNS as QUALITY_FEATURES
from scripts.train_quality import FRAME_STATISTICS_COLUMNS
from shared_contracts.common import DataQuality, EvidenceRef, Provenance, SourceModality, TimeQuality
from shared_contracts.quality import AnomalyInterval, VideoQualityResult

from .registry import RegisteredVideo, SUPPORTED_VIDEO_EXTENSIONS
from .model_registry import trusted_sha256_for_path
from .evidence import select_evidence_time

QUALITY_MODEL_VERSION = "ridge-v1"
QUALITY_FEATURE_PROFILE_COLUMNS = {
    "quality-features-v1": tuple(QUALITY_FEATURES),
    "quality-frame-statistics-v2": tuple(FRAME_STATISTICS_COLUMNS),
}


class ModelCompatibilityError(RuntimeError):
    """A persisted model does not match the service's supported feature contract."""


class ServiceAnalysisError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _validate_quality_artifact(artifact: Any, *, allow_candidate: bool = False) -> None:
    if not isinstance(artifact, dict) or artifact.get("model") is None:
        raise ModelCompatibilityError("quality model artifact is missing a model")
    profile = str(artifact.get("featureProfile") or "quality-features-v1")
    expected_features = QUALITY_FEATURE_PROFILE_COLUMNS.get(profile)
    if expected_features is None or tuple(artifact.get("features", ())) != expected_features:
        raise ModelCompatibilityError("quality model feature order is incompatible")
    version = artifact.get("modelVersion")
    if not isinstance(version, str) or not version.strip():
        raise ModelCompatibilityError("quality model version is missing")
    is_candidate = bool(artifact.get("candidateOnly")) and version.endswith("-candidate-v2")
    if version != QUALITY_MODEL_VERSION and not (allow_candidate and is_candidate):
        raise ModelCompatibilityError("quality model version is incompatible")
    if profile != "quality-features-v1" and not (allow_candidate and is_candidate):
        raise ModelCompatibilityError("non-baseline quality feature profiles require candidate opt-in")
    extraction = artifact.get("inputExtractionConfig")
    input_profile = artifact.get("inputFeatureProfile")
    if profile == "quality-frame-statistics-v2":
        if not isinstance(extraction, dict) or not isinstance(extraction.get("maxLongSide"), int) or isinstance(extraction.get("maxLongSide"), bool):
            raise ModelCompatibilityError("quality model extraction config is missing")
        if not isinstance(input_profile, str) or not input_profile.strip():
            raise ModelCompatibilityError("quality model input feature profile is missing")
    if extraction is not None:
        if not isinstance(extraction, dict) or not isinstance(extraction.get("maxLongSide"), int) or isinstance(extraction.get("maxLongSide"), bool) or extraction["maxLongSide"] < 0:
            raise ModelCompatibilityError("quality model extraction config is invalid")
        expected_input_profile = (
            "quality-features-v1"
            if extraction["maxLongSide"] == 640
            else "quality-features-v1-native-resolution"
            if extraction["maxLongSide"] == 0
            else f"quality-features-v1-max-long-side-{extraction['maxLongSide']}"
        )
        if input_profile != expected_input_profile:
            raise ModelCompatibilityError("quality model input feature profile is incompatible")
    if artifact.get("target") != "mos":
        raise ModelCompatibilityError("quality model target is incompatible")
    normalization = artifact.get("qualityScoreNormalization")
    if not isinstance(normalization, dict):
        raise ModelCompatibilityError("quality model normalization metadata is missing")
    if normalization.get("method") != "train_min_max_clipped":
        raise ModelCompatibilityError("quality model normalization method is incompatible")
    if normalization.get("direction") != "higher_is_better":
        raise ModelCompatibilityError("quality model normalization direction is incompatible")
    try:
        low = float(normalization["mosMin"])
        high = float(normalization["mosMax"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelCompatibilityError("quality model normalization range is invalid") from exc
    if not math.isfinite(low) or not math.isfinite(high) or high <= low:
        raise ModelCompatibilityError("quality model normalization range is invalid")
    if not callable(getattr(artifact["model"], "predict", None)):
        raise ModelCompatibilityError("quality model does not support prediction")


def _validate_event_artifact(artifact: Any, *, allow_candidate: bool = False) -> None:
    if not isinstance(artifact, dict) or artifact.get("model") is None:
        raise ModelCompatibilityError("event model artifact is missing a model")
    if artifact.get("frozen") is not True:
        raise ModelCompatibilityError("event model must be frozen")
    version = artifact.get("modelVersion")
    is_candidate = bool(artifact.get("candidateOnly")) and isinstance(version, str) and version.endswith("-candidate-v2")
    if version != EVENT_MODEL_VERSION and not (allow_candidate and is_candidate):
        raise ModelCompatibilityError("event model version is incompatible")
    if artifact.get("trainedOn") != "train" or artifact.get("selectedOn") != "val":
        raise ModelCompatibilityError("event model must be trained on train and selected on val")
    profile = str(artifact.get("featureProfile") or "event-features-v1")
    expected_features = EVENT_FEATURE_PROFILE_COLUMNS.get(profile)
    if expected_features is None:
        raise ModelCompatibilityError("event model feature profile is unsupported")
    if profile != "event-features-v1" and not (allow_candidate and is_candidate):
        raise ModelCompatibilityError("non-baseline event feature profiles require candidate opt-in")
    if tuple(artifact.get("featureColumns", ())) != tuple(expected_features):
        raise ModelCompatibilityError("event model feature order is incompatible")
    event_classes = tuple(CLASS_NAMES[1:])
    if tuple(artifact.get("eventClasses", ())) != event_classes:
        raise ModelCompatibilityError("event model class list is incompatible")
    thresholds = artifact.get("thresholds")
    if not isinstance(thresholds, dict) or set(thresholds) != set(event_classes):
        raise ModelCompatibilityError("event model thresholds do not match supported classes")
    for event_class, raw_value in thresholds.items():
        try:
            value = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ModelCompatibilityError(f"event model threshold is invalid for {event_class}") from exc
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ModelCompatibilityError(f"event model threshold is invalid for {event_class}")
    for key in ("mergeMaxGapS", "minimumEventDurationS"):
        try:
            value = float(artifact[key])
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelCompatibilityError(f"event model metadata is missing {key}") from exc
        if not math.isfinite(value) or value < 0:
            raise ModelCompatibilityError(f"event model metadata is invalid for {key}")
    if not callable(getattr(artifact["model"], "predict_proba", None)):
        raise ModelCompatibilityError("event model does not support probability prediction")
    model_classes = tuple(str(value) for value in getattr(artifact["model"], "classes_", ()))
    if len(model_classes) != len(CLASS_NAMES) or set(model_classes) != set(CLASS_NAMES):
        raise ModelCompatibilityError("event model estimator classes are incompatible")


def load_models(
    quality_model_path: Path,
    event_model_path: Path,
    *,
    allow_candidate: bool = False,
    expected_quality_sha256: str | None = None,
    expected_event_sha256: str | None = None,
    require_hashes: bool = False,
) -> "InferenceEngine":
    if not quality_model_path.is_file():
        raise ModelCompatibilityError("quality model file is missing")
    if not event_model_path.is_file():
        raise ModelCompatibilityError("event model file is missing")
    expected_quality_sha256 = expected_quality_sha256 or trusted_sha256_for_path(quality_model_path)
    expected_event_sha256 = expected_event_sha256 or trusted_sha256_for_path(event_model_path)
    if require_hashes and not expected_quality_sha256:
        raise ModelCompatibilityError("trusted SHA-256 for quality model is missing")
    if require_hashes and not expected_event_sha256:
        raise ModelCompatibilityError("trusted SHA-256 for event model is missing")
    for label, path, expected in (
        ("quality model", quality_model_path, expected_quality_sha256),
        ("event model", event_model_path, expected_event_sha256),
    ):
        if expected is None:
            continue
        if not isinstance(expected, str) or len(expected) != 64 or any(char not in "0123456789abcdefABCDEF" for char in expected):
            raise ModelCompatibilityError(f"{label} SHA-256 expectation is invalid")
        if _sha256(path).lower() != expected.lower():
            raise ModelCompatibilityError(f"{label} SHA-256 does not match trusted value")
    try:
        quality_artifact = joblib.load(quality_model_path)
        event_artifact = joblib.load(event_model_path)
    except Exception as exc:
        raise ModelCompatibilityError("model artifact could not be loaded") from exc
    _validate_quality_artifact(quality_artifact, allow_candidate=allow_candidate)
    _validate_event_artifact(event_artifact, allow_candidate=allow_candidate)
    return InferenceEngine(quality_artifact, event_artifact, allow_candidate=allow_candidate)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_video_error(exc: Exception) -> ServiceAnalysisError:
    message = str(exc).lower()
    if "timestamp" in message or "frame-rate" in message or "frame rate" in message:
        return ServiceAnalysisError("missing_timestamp", "The video is missing usable frame timing metadata.")
    if "unsupported" in message or "not supported" in message:
        return ServiceAnalysisError("unsupported", "The registered video format is not supported.")
    return ServiceAnalysisError("corrupt", "The registered video could not be decoded.")


class InferenceEngine:
    def __init__(
        self,
        quality_artifact: dict[str, Any],
        event_artifact: dict[str, Any],
        *,
        allow_candidate: bool = False,
    ) -> None:
        _validate_quality_artifact(quality_artifact, allow_candidate=allow_candidate)
        _validate_event_artifact(event_artifact, allow_candidate=allow_candidate)
        self.quality_artifact = quality_artifact
        self.event_artifact = event_artifact

    def _quality_max_long_side(self) -> int:
        extraction = self.quality_artifact.get("inputExtractionConfig")
        if extraction is None:
            return 640
        value = extraction.get("maxLongSide")
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ModelCompatibilityError("quality model extraction config is invalid")
        return value

    @property
    def model_version(self) -> str:
        return f"{self.event_artifact['modelVersion']}+{self.quality_artifact['modelVersion']}"

    def analyze(
        self,
        video: RegisteredVideo,
        job_id: str,
        received_at: datetime | None = None,
    ) -> VideoQualityResult:
        started = time.perf_counter()
        if video.path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
            raise ServiceAnalysisError("unsupported", "The registered video format is not supported.")
        try:
            if video.path.stat().st_size == 0:
                raise ServiceAnalysisError("empty", "The registered video file is empty.")
        except OSError:
            raise ServiceAnalysisError("corrupt", "The registered video is unavailable.") from None

        try:
            video_hash = _sha256(video.path)
        except OSError:
            raise ServiceAnalysisError("corrupt", "The registered video is unavailable.") from None
        if video.sha256 is not None and video_hash != video.sha256:
            raise ServiceAnalysisError("corrupt", "The registered video integrity check failed.")

        try:
            event_record = {
                "recordId": video.video_id,
                "videoId": video.video_id,
                "sourceVideoId": video.video_id,
                "sourceVideoSha256": video_hash,
                "split": "service",
                "isSynthetic": video.is_synthetic,
                "anomaly": None,
                "path": str(video.path),
                "videoSha256": video_hash,
            }
            quality_windows, event_rows = extract_quality_and_event_features(
                event_record,
                quality_max_long_side=self._quality_max_long_side(),
            )
            if _sha256(video.path) != video_hash:
                raise ServiceAnalysisError("corrupt", "The registered video changed during analysis.")
            if not quality_windows:
                raise ServiceAnalysisError("corrupt", "The video contains no usable frames.")
        except ServiceAnalysisError:
            raise
        except (OSError, ValueError, RuntimeError) as exc:
            raise _safe_video_error(exc) from None

        quality_columns = self.quality_artifact["features"]
        quality_values = {
            name: float(np.mean([float(row[name]) for row in quality_windows]))
            for name in quality_columns
        }
        quality_matrix = np.asarray([[quality_values[name] for name in quality_columns]], dtype=np.float64)
        raw_score = float(np.asarray(self.quality_artifact["model"].predict(quality_matrix)).reshape(-1)[0])
        normalization = self.quality_artifact["qualityScoreNormalization"]
        low, high = float(normalization["mosMin"]), float(normalization["mosMax"])
        quality_score = float(np.clip((raw_score - low) / (high - low), 0.0, 1.0))

        predictions = predict_intervals(event_rows, self.event_artifact)
        video_predictions = predictions.get(video.video_id, {})
        try:
            anomalies = [
                AnomalyInterval(
                    type=event_class,
                    startTimeS=interval["startTimeS"],
                    endTimeS=interval["endTimeS"],
                    status="suspected",
                    evidenceTimeS=select_evidence_time(
                        interval["startTimeS"], interval["endTimeS"], event_rows),
                )
                for event_class in EVENT_CLASSES
                for interval in video_predictions.get(event_class, [])
            ]
        except (KeyError, TypeError, ValueError):
            raise ServiceAnalysisError(
                "corrupt", "The analysis could not bind valid video evidence.") from None

        received = received_at or _now()
        if received.tzinfo is None or received.utcoffset() is None:
            raise ValueError("received_at must be timezone-aware")
        observed = datetime.fromisoformat(video.observed_at.replace("Z", "+00:00")) if video.observed_at else received
        if observed.tzinfo is None or observed.utcoffset() is None:
            raise ValueError("registered observedAt must include a timezone offset")
        limitations = [
            "当前模型在 KoNViD-1k 可见光视频及受控退化上验证，不能替代真实设备故障验收。",
            "源视频采集时间不可用时，observedAt 使用本地服务接收时间，timeQuality 为 unknown。",
        ]
        if video.channel_type == "infrared":
            limitations.append("当前质量模型为可见光训练模型，红外视频不返回可验收质量分数。")
        if video.channel_type == "unknown":
            limitations.append("视频通道类型未知，结果仅供本地实验参考。")
        elapsed_ms = max(0, round((time.perf_counter() - started) * 1000))
        data_quality = DataQuality.DEGRADED if anomalies else DataQuality.OK
        return VideoQualityResult(
            jobId=job_id,
            videoId=video.video_id,
            provenance=Provenance(
                source=SourceModality.EO,
                deviceId="local-video-registry",
                observedAt=observed,
                receivedAt=received,
                dataQuality=data_quality,
                timeQuality=TimeQuality.UNKNOWN if video.observed_at is None else TimeQuality.ESTIMATED,
                modelVersion=self.model_version,
                evidenceRefs=[EvidenceRef(uri=f"registry-video:{video.video_id}", sha256=video_hash)],
            ),
            channelType=video.channel_type,
            isSynthetic=video.is_synthetic,
            limitations=limitations,
            scoreStatus="rejected" if video.channel_type == "infrared" else "scored",
            qualityScore=None if video.channel_type == "infrared" else quality_score,
            anomalies=[] if video.channel_type == "infrared" else anomalies,
            processingTimeMs=elapsed_ms,
        )
