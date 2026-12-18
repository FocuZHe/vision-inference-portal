from __future__ import annotations

from pathlib import Path


# These are the only model files currently approved by the Task 3 evidence set.
# Deployment-specific copies must provide their expected hash explicitly.
TRUSTED_MODEL_SHA256: dict[Path, str] = {
    Path("data/raw/konvid-1k/models-official/quality_ridge.joblib"): "1cbb8558e01aecaa57d01a80cc578618fdf61ada2d0ac1164fe714aa4f87e535",
    Path("data/raw/konvid-1k/synthetic/full-frame-aligned-v3/models/event-rf.joblib"): "7ff590c07a66042ffd42233391a213aefdd37d8e01446258fe147412658a9e1e",
    Path("data/raw/konvid-1k/quality-experiments/frame-statistics-native-2026-11-11/quality_candidate.joblib"): "1185ba2c2d7cd7ef554a24916c9b9b6b53537a828fab4cf4fa6dd9310d9b5e7c",
    Path("data/raw/konvid-1k/synthetic/experiments/formal-candidate-v13-2026-11-12/candidate/event-v2-candidate.joblib"): "f5053c500443490b76c13c5ce1b23cce6867545fa11385c2888d5bc656995d22",
}


def trusted_sha256_for_path(path: Path) -> str | None:
    """Return a hash only for an exact artifact path in this repository."""
    resolved = path.resolve()
    repo_root = Path(__file__).resolve().parents[2]
    for relative, digest in TRUSTED_MODEL_SHA256.items():
        if (repo_root / relative).resolve() == resolved:
            return digest
    return None
