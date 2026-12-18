from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    database_url: str
    data_dir: Path
    username: str = ""
    password: str = ""
    public_origin: str = ""
    live_enabled: bool = False
    historical_roots: tuple[Path, ...] = ()
    model_dir: Path = ROOT / "artifacts" / "onnx"
    registry_path: Path = ROOT / "artifacts" / "registry" / "models.json"
    release_enabled: bool = False
    route_environment: str = "production"
    operator_username: str = ""
    operator_password: str = ""
    archive_media: bool = False
    label_readiness_log: Path | None = None
    service_snapshot_path: Path | None = None

    @classmethod
    def from_env(cls) -> Settings:
        database_url = os.environ.get("PORTAL_DATABASE_URL", "")
        data_dir = os.environ.get("PORTAL_DATA_DIR", "")
        if not database_url or not data_dir:
            raise RuntimeError("PORTAL_DATABASE_URL and PORTAL_DATA_DIR are required")
        roots = os.environ.get("PORTAL_HISTORICAL_ROOTS", "")
        readiness_log = os.environ.get("PORTAL_LABEL_READINESS_LOG", "")
        service_snapshot = os.environ.get("PORTAL_SERVICE_SNAPSHOT", "")
        default_registry = ROOT / "artifacts" / "registry" / "models.json"
        if not default_registry.exists():
            default_registry = default_registry.with_name("empty.json")
        return cls(
            database_url=database_url,
            data_dir=Path(data_dir).resolve(),
            username=os.environ.get("PORTAL_BASIC_USER", ""),
            password=os.environ.get("PORTAL_BASIC_PASSWORD", ""),
            public_origin=os.environ.get("PORTAL_PUBLIC_ORIGIN", "").rstrip("/"),
            live_enabled=os.environ.get("PORTAL_LIVE_ENABLED", "0") == "1",
            historical_roots=tuple(Path(root).resolve() for root in roots.split(os.pathsep) if root),
            model_dir=Path(os.environ.get("PORTAL_MODEL_DIR", ROOT / "artifacts" / "onnx")).resolve(),
            registry_path=Path(os.environ.get("PORTAL_REGISTRY", default_registry)).resolve(),
            release_enabled=os.environ.get("PORTAL_RELEASE_ENABLED", "0") == "1",
            route_environment=os.environ.get("PORTAL_ROUTE_ENV", "production"),
            operator_username=os.environ.get("PORTAL_OPERATOR_USER", ""),
            operator_password=os.environ.get("PORTAL_OPERATOR_PASSWORD", ""),
            archive_media=os.environ.get("PORTAL_ARCHIVE_MEDIA", "0") == "1",
            label_readiness_log=Path(readiness_log).resolve() if readiness_log else None,
            service_snapshot_path=Path(service_snapshot).resolve() if service_snapshot else None,
        )
