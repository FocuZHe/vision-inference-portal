from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Thread
from urllib.parse import urlsplit
from uuid import UUID

import httpx
import psycopg

from portal.catalog import sha256_file
from portal.config import Settings
from portal.db import Database, advance_revision
from portal.deployment import DeploymentCoordinator, GPU_LIMIT, GPU_WARNING, HOT_WARMUP_TIMEOUT_S, RETIRE_TIMEOUT_S, route_state
from portal.preflight import _cpus, inspect_storage
from portal.release_files import verify as verify_release_files
from portal.releases import canonical_sha, verify_bundle, verify_member_artifacts


QUALITY_REQUEST_TIMEOUT_S = 20
WORKER_CONTROL_TIMEOUT_S = 20


@dataclass(frozen=True)
class Slot:
    name: str
    unit: str
    port: int

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.port}"


class HostDriver:
    def __init__(self, db: Database, settings: Settings, configuration: dict):
        self.db = db
        self.settings = settings
        self.release = Path(configuration["release_root"]).resolve(strict=True)
        self.data = Path(configuration["data_root"]).resolve(strict=True)
        inspect_storage(self.data, Path(configuration.get("existing_service_root", "/opt/vision/inference")))
        if not self.release.is_relative_to(self.data):
            raise ValueError("release artifacts must be on the provisioned data volume")
        self.fingerprint_material = configuration["environment"]
        self.fingerprint = canonical_sha(self.fingerprint_material)
        self.gpu = configuration["gpu_uuid"]
        self.image = self.fingerprint_material["image_digest"]
        if not self.image.startswith("sha256:") or len(self.image) != 71 or "," in str(self.release):
            raise ValueError("configure an immutable local Docker image and a valid release path")
        self.production = configuration["production_affinity"]
        self.borrow = configuration["borrow_cpuset"]
        self.worker = configuration["worker_container"]
        self.worker_project = configuration.get("worker_project", "vision-portal")
        self.gateway = configuration["gateway_internal"]
        token = os.environ["TASK4_GATEWAY_TOKEN"]
        if not token:
            raise ValueError("internal gateway token missing")
        self.headers = {"X-Task4-Internal-Token": token}
        parsed = urlsplit(self.gateway)
        if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or not parsed.port or parsed.path:
            raise ValueError("gateway internal endpoint must use IPv4 loopback")
        slots = [Slot(**row) for row in configuration["slots"]]
        self.slots = {slot.endpoint:slot for slot in slots}
        if len(self.slots) != len(slots) or len({slot.name for slot in slots}) != len(slots) or any(
            not slot.name.startswith("task4-v2-") or not 1024 <= slot.port <= 65535 for slot in slots
        ):
            raise ValueError("deploy slots require distinct loopback ports and task4-v2- names")
        if any(len([slot for slot in slots if slot.unit == unit]) != 2 for unit in ("detection", "quality")):
            raise ValueError("each deployment unit needs two preassigned slots")
        if len(_cpus(self.borrow)) not in (3, 4):
            raise ValueError("candidate requires 3–4 worker-group CPUs")
        if self.production["detection"]["cpuset"] != self.fingerprint_material["production_cpuset"] or self.production["detection"]["cpus"] != self.fingerprint_material["production_cpus"]:
            raise ValueError("production CPU allocation differs from the benchmark configuration")
        for allocation in self.production.values():
            if _cpus(allocation["cpuset"]) & _cpus(self.borrow):
                raise ValueError("candidate CPUs overlap the serving group")
        if set(self.production) != {"detection", "quality"} or _cpus(self.production["detection"]["cpuset"]) & _cpus(self.production["quality"]["cpuset"]):
            raise ValueError("detection and quality need disjoint approved serving affinities")
        self.client = httpx.Client(trust_env=False)

    def _run(self, args: list[str], *, timeout: float = 10, check=True):
        return subprocess.run(args, text=True, capture_output=True, timeout=timeout, check=check,
                              env={**os.environ,"LC_ALL":"C"})

    def _inspect(self, name: str, *, timeout: float = 4) -> dict | None:
        result = self._run(["docker","inspect","--type","container",name],check=False,timeout=timeout)
        if result.returncode:
            if "No such" in result.stderr:
                return None
            raise RuntimeError("Docker container inspection failed")
        return json.loads(result.stdout)[0]

    def _slot_container(self, slot: Slot, *, timeout: float = 4) -> dict | None:
        row = self._inspect(slot.name, timeout=timeout)
        if row and row["Config"]["Labels"].get("task4.portal.slot") != slot.unit:
            raise RuntimeError("refusing to manage an unrelated container")
        return row

    def _worker(self) -> dict:
        row = self._inspect(self.worker)
        labels = row["Config"]["Labels"] if row else {}
        if labels.get("com.docker.compose.project") != self.worker_project or labels.get("com.docker.compose.service") != "worker":
            raise RuntimeError("configured worker is not the portal worker")
        if not _cpus(self.borrow) <= _cpus(row["HostConfig"]["CpusetCpus"]):
            raise RuntimeError("borrowed CPU allocation is outside the portal worker set")
        return row

    def _json(self, url: str, timeout: float = 1.5) -> dict:
        response = self.client.get(url, headers=self.headers, timeout=timeout)
        response.raise_for_status()
        return response.json()

    def _gpu_stats(self) -> tuple[int, int, str, str]:
        line = self._run(["nvidia-smi","-i",self.gpu,"--query-gpu=memory.total,memory.used,name,driver_version",
                          "--format=csv,noheader,nounits"],timeout=4).stdout.strip()
        total, used, name, driver = (value.strip() for value in line.split(","))
        return int(total)*1024**2,int(used)*1024**2,name,driver

    def _gpu_pids(self, *, timeout: float = 4) -> set[int]:
        output = self._run(["nvidia-smi","-i",self.gpu,"--query-compute-apps=pid","--format=csv,noheader,nounits"],timeout=timeout).stdout
        return {int(row.strip()) for row in output.splitlines() if row.strip().isdigit()}

    def pause_workers(self) -> None:
        self._worker()
        with self.db.connect() as connection:
            connection.execute("UPDATE worker_switch SET paused=true WHERE singleton")
        deadline = time.monotonic()+60
        while time.monotonic() < deadline:
            with self.db.connect() as connection:
                busy = connection.execute("SELECT 1 FROM jobs WHERE status='running' LIMIT 1").fetchone()
            if not busy:
                worker = self._worker()
                if worker["State"]["Running"] and not worker["State"]["Paused"]:
                    self._run(["docker", "pause", worker["Id"]], timeout=WORKER_CONTROL_TIMEOUT_S)
                return
            time.sleep(0.5)
        raise RuntimeError("worker still executing after the candidate CPU preflight window")

    def resume_workers(self) -> None:
        worker = self._worker()
        if worker["State"]["Paused"]:
            self._run(["docker", "unpause", worker["Id"]], timeout=WORKER_CONTROL_TIMEOUT_S)
        elif not worker["State"]["Running"]:
            self._run(["docker", "start", worker["Id"]], timeout=WORKER_CONTROL_TIMEOUT_S)
        with self.db.connect() as connection:
            connection.execute("UPDATE worker_switch SET paused=false WHERE singleton")

    def idle_endpoint(self, unit: str, current: str) -> str:
        candidates = [slot for slot in self.slots.values() if slot.unit == unit and slot.endpoint != current]
        if current not in self.slots or len(candidates) != 1 or self._slot_container(candidates[0]):
            raise RuntimeError("no empty configured candidate slot")
        return candidates[0].endpoint

    def assert_capacity(self, bundle: dict, overlapping: bool) -> None:
        if bundle["deployment_unit"] == "quality":
            return
        total, used, name, driver = self._gpu_stats()
        if (name,driver) != (self.fingerprint_material["gpu_name"],self.fingerprint_material["driver_version"]) or total < GPU_LIMIT:
            raise RuntimeError("GPU and driver do not match the approved benchmark environment")
        approved = bundle.get("benchmark")
        estimate = approved["metrics"]["peak_device_bytes"] if approved else GPU_WARNING
        if used >= GPU_WARNING or used + estimate >= GPU_WARNING:
            raise RuntimeError("candidate would exceed the 18 GB GPU admission threshold")

    def _registry(self, bundle: dict, slot: Slot) -> Path:
        directory = self.data / "work" / "release_control"
        directory.mkdir(exist_ok=True)
        entries = []
        for model in bundle["members"].values():
            metadata = model["source_metadata"]
            entries.append({"modelId":model["model_id"], "family":model["family"], "role":"active",
                            "profile":metadata["profile"], "path":f"/release/{model['weight_ref']}", "sha256":model["weight_sha256"],
                            "format":Path(model["weight_ref"]).suffix.lstrip("."), "trainingSource":metadata["trainingSource"],
                            "inputSize":metadata["inputSize"], "classes":metadata["classes"], "rollbackTo":None})
        path = directory / f"{slot.name}.json"
        staging = path.with_suffix(".tmp")
        staging.write_text(json.dumps({"models":entries},ensure_ascii=False),encoding="utf-8")
        staging.chmod(0o644)
        staging.replace(path)
        return path

    def _smoke(self, bundle: dict, endpoint: str, deadline: float, check: Callable[[], None]) -> None:
        unit = bundle["deployment_unit"]
        if unit == "quality":
            cases = [("video",{"fixtureId":"ten-second-1080p"})]
            version = bundle["members"]["quality_score"]["model_id"]
        else:
            directory = self.release / "artifacts" / "fixtures" / "smoke"
            frames = [base64.b64encode(file.read_bytes()).decode() for file in sorted(directory.glob("*.jpg"))[:4] if file.stat().st_size <= 2*1024**2]
            if not 3 <= len(frames) <= 5:
                raise RuntimeError("three to five verified smoke frames are needed")
            cases = [("frame",{"imageBase64":frame}) for frame in frames]
            cases.append(("batch",{"framesBase64":[frames[index % len(frames)] for index in range(8)]}))
            version = bundle["members"]["detection"]["model_id"]
        headers = {**self.headers,"X-Task4-Resolved-Version":version,"X-Task4-Routing-Mode":"active"}
        for index,(kind,payload) in enumerate(cases):
            check()
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise RuntimeError("candidate exceeded startup and smoke budget")
            request_timeout = QUALITY_REQUEST_TIMEOUT_S if kind == "video" else 5
            result = self.client.post(f"{endpoint}/managed/infer/{kind}",headers=headers,params={"task":unit},timeout=min(remaining,request_timeout),
                json={"requestId":f"release-{bundle['id']}-{index}","source":"eo","receivedAt":datetime.now(UTC).isoformat(),**payload})
            result.raise_for_status()
            body = result.json()
            data = body.get("result") or {}
            if body.get("errorCode") or body.get("modelVersion") != version:
                raise RuntimeError("candidate smoke returned incorrect model or status")
            if kind == "batch" and len(data.get("frames",[])) != 8 or kind == "frame" and not isinstance(data.get("boxes"),list):
                raise RuntimeError("candidate detection smoke failed the output shape")
            if kind == "video" and (data.get("qualityScore") is None or not isinstance(data.get("anomalies"),list)):
                raise RuntimeError("candidate quality smoke failed the paired output shape")

    def prepare(self, bundle: dict, endpoint: str, *, borrow_worker_cpu: bool) -> None:
        slot = self.slots[endpoint]
        if slot.unit != bundle["deployment_unit"] or self._slot_container(slot):
            raise RuntimeError("candidate slot unavailable or already occupied")
        registry = self._registry(bundle,slot)
        cpuset = self.borrow if borrow_worker_cpu else self.production[slot.unit]["cpuset"]
        cpus = len(_cpus(self.borrow)) if borrow_worker_cpu else self.production[slot.unit]["cpus"]
        args = ["docker","create","--name",slot.name,"--restart","unless-stopped","--label",f"task4.portal.slot={slot.unit}",
                "--label",f"task4.portal.bundle={bundle['id']}",
                "--cpuset-cpus",cpuset,"--cpus",str(cpus),"--memory","12g","--read-only","--tmpfs","/tmp:rw,nosuid,size=128m",
                "--publish",f"127.0.0.1:{slot.port}:8080","--log-opt","max-size=10m","--log-opt","max-file=2",
                "--mount",f"type=bind,source={self.release},target=/release,readonly",
                "--mount",f"type=bind,source={self.release / 'artifacts/onnx'},target=/app/artifacts/onnx,readonly",
                "--mount",f"type=bind,source={self.release / 'artifacts/fixtures'},target=/app/artifacts/fixtures,readonly",
                "--mount",f"type=bind,source={registry},target=/run/task4/registry.json,readonly",
                "--env","TASK4_GATEWAY_TOKEN","--env","TASK4_MANAGED_REGISTRY=/run/task4/registry.json",
                "--env",f"TASK4_MANAGED_RELEASE_ID={bundle['id']}"]
        if slot.unit == "detection":
            args += ["--env", f"VISION_IMAGE_SIZE={bundle['members']['detection']['source_metadata']['inputSize']}",
                     "--gpus",f"device={self.gpu}","--env","TASK4_ORT_PROVIDER=CUDAExecutionProvider",
                     "--env",f"TASK4_MANAGED_DETECTION_MODEL={bundle['members']['detection']['model_id']}"]
        else:
            args += ["--env","TASK4_ORT_PROVIDER=CPUExecutionProvider","--env","PYTHONPATH=/app:/release/quality",
                     "--env",f"TASK4_TIMEOUT_S={QUALITY_REQUEST_TIMEOUT_S}",
                     "--env",f"TASK4_MANAGED_QUALITY_MODEL={bundle['members']['quality_score']['model_id']}",
                     "--env",f"TASK4_MANAGED_EVENT_MODEL={bundle['members']['event_detection']['model_id']}"]
        self._run([*args,self.image],timeout=180)

    def _prepared_container(self, bundle: dict, endpoint: str, *, timeout: float = 4) -> dict | None:
        slot = self.slots[endpoint]
        container = self._slot_container(slot, timeout=timeout)
        if (container and container["State"]["Status"] in ("created", "exited") and container["Image"] == self.image
                and container["Config"]["Labels"].get("task4.portal.bundle") == str(bundle["id"])):
            return container
        return None

    def prepared(self, bundle: dict, endpoint: str) -> bool:
        return self._prepared_container(bundle, endpoint) is not None

    def start(self, bundle: dict, endpoint: str, *, timeout_s: float) -> int:
        deadline = time.monotonic()+timeout_s
        slot = self.slots[endpoint]
        container = self._prepared_container(bundle, endpoint, timeout=min(4, timeout_s))
        if not container:
            raise RuntimeError("candidate slot was not prepared for this release")
        stop_monitor = Event()
        peak = 0
        fault = None

        def inspect_gpu() -> None:
            nonlocal peak, fault
            while not stop_monitor.is_set():
                try:
                    used = self._gpu_stats()[1]
                    peak = max(peak, used)
                    if used >= GPU_WARNING:
                        raise RuntimeError("GPU crossed its candidate protection threshold")
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                    fault = error
                    return
                stop_monitor.wait(0.4)

        def check() -> None:
            if fault:
                raise RuntimeError("candidate GPU protection stopped startup") from fault

        monitor = Thread(target=inspect_gpu, daemon=True) if slot.unit == "detection" else None
        if monitor:
            monitor.start()
        try:
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise RuntimeError("candidate exceeded startup budget before Docker start")
            self._run(["docker","start",container["Id"]],timeout=remaining)
            while time.monotonic()<deadline:
                check()
                if self.ready(endpoint,bundle["id"]):
                    try:
                        self._smoke(bundle,endpoint,deadline,check)
                    except httpx.TimeoutException as error:
                        raise RuntimeError("candidate smoke timed out within the startup budget") from error
                    break
                time.sleep(0.2)
            else:
                raise RuntimeError("candidate startup and warmup timed out")
        finally:
            stop_monitor.set()
            if monitor:
                monitor.join(timeout=4.1)
        check()
        return peak

    def ready(self, endpoint: str, bundle: UUID) -> bool:
        try:
            return self._json(f"{endpoint}/managed/ready",timeout=0.6).get("release_id") == str(bundle)
        except (httpx.HTTPError,ValueError):
            return False

    def wait_gateway(self, unit: str, revision: int, timeout_s: float) -> None:
        deadline=time.monotonic()+timeout_s
        while time.monotonic()<deadline:
            try:
                if self._json(f"{self.gateway}/internal/routing",timeout=0.6)["routes"].get(unit,{}).get("revision")==revision:
                    return
            except (httpx.HTTPError,ValueError):
                pass
            time.sleep(0.15)
        raise RuntimeError("gateway did not acknowledge the route revision")

    def drain(self, endpoint: str, *, timeout_s: float) -> bool:
        if not self._slot_container(self.slots[endpoint]):
            return True
        deadline=time.monotonic()+timeout_s
        while time.monotonic()<deadline:
            try:
                inflight=self._json(f"{self.gateway}/internal/routing",timeout=0.4)["inflight"].get(endpoint,0)
                work=self._json(f"{endpoint}/managed/inflight",timeout=0.4)
                if inflight==work["queued"]==work["executing"]==0:
                    return True
            except (httpx.HTTPError,ValueError):
                pass
            time.sleep(0.1)
        return False

    def release_device(self, endpoint: str, *, timeout_s: float) -> None:
        slot = self.slots[endpoint]
        if slot.unit != "detection":
            raise RuntimeError("device release is only supported for detection slots")
        deadline = time.monotonic() + timeout_s

        def remaining() -> float:
            budget = deadline - time.monotonic()
            if budget <= 0:
                raise RuntimeError("old GPU process did not exit within the release budget")
            return budget

        row = self._slot_container(slot, timeout=min(4, remaining()))
        if not row or not row["State"]["Running"]:
            return
        pid = row["State"]["Pid"]
        # Keep the inspected container available for recovery. Removal can wait
        # until the gateway has acknowledged the replacement.
        self._run(["docker", "stop", "--time", "1", row["Id"]], timeout=remaining())
        while pid > 0:
            if pid not in self._gpu_pids(timeout=min(4, remaining())):
                break
            time.sleep(min(0.1, remaining()))

    def stop(self, endpoint: str, *, timeout_s: float) -> None:
        slot=self.slots[endpoint]
        row=self._slot_container(slot)
        if not row:
            return
        deadline=time.monotonic()+timeout_s
        pid=row["State"]["Pid"]
        # The coordinator has drained any slot that served traffic. Remove by inspected
        # ID so a name reused while this command runs cannot select another container.
        self._run(["docker","rm","--force",row["Id"]],timeout=timeout_s)
        if slot.unit=="detection" and pid>0:
            while time.monotonic()<deadline:
                if pid not in self._gpu_pids():
                    return
                time.sleep(0.1)
            raise RuntimeError("retired GPU process did not release its memory")

    def promote_cpu(self, endpoint: str) -> None:
        slot=self.slots[endpoint]
        assigned=self.production[slot.unit]
        if not self._slot_container(slot):
            raise RuntimeError("candidate slot disappeared")
        self._run(["docker","update","--cpuset-cpus",assigned["cpuset"],"--cpus",str(assigned["cpus"]),slot.name],timeout=4)


def set_maintenance(db: Database, driver: HostDriver, verify: Callable[[UUID], dict], enabled: bool) -> None:
    environment = driver.settings.route_environment
    unit = "detection"
    with psycopg.connect(db.url, autocommit=True, connect_timeout=5) as lease:
        if not lease.execute("SELECT pg_try_advisory_lock(54042)").fetchone()[0]:
            raise RuntimeError("another release or benchmark holds the GPU lock")
        entered = False
        with db.connect() as connection:
            route = route_state(connection, environment, unit, lock=True)
            if not route or route["active_endpoint"] not in driver.slots:
                raise RuntimeError("no configured active detection endpoint")
            if connection.execute(
                """SELECT 1 FROM deployment_operations WHERE environment=%s AND deployment_unit=%s
                   AND completed_at IS NULL LIMIT 1""", (environment, unit),
            ).fetchone():
                raise RuntimeError("finish the pending deployment before starting maintenance")
            if enabled and not route["maintenance"]:
                route["revision"] = connection.execute(
                    """UPDATE serving_routes SET maintenance=true,revision=revision+1,changed_at=now()
                       WHERE environment=%s AND deployment_unit=%s RETURNING revision""", (environment,unit)
                ).fetchone()["revision"]
                advance_revision(connection)
                entered = True
        endpoint = route["active_endpoint"]
        if enabled:
            try:
                driver.wait_gateway(unit, route["revision"], 3)
                if not driver.drain(endpoint, timeout_s=5):
                    raise RuntimeError("detection still has in-flight requests")
            except Exception:
                # The old container is still serving. Undo this attempt's maintenance
                # change before returning the failed drain to the operator.
                if entered:
                    with db.connect() as connection:
                        connection.execute(
                            """UPDATE serving_routes SET maintenance=false,revision=revision+1,changed_at=now()
                               WHERE environment=%s AND deployment_unit=%s AND revision=%s""",
                            (environment, unit, route["revision"]),
                        )
                        advance_revision(connection)
                raise
            driver.stop(endpoint, timeout_s=RETIRE_TIMEOUT_S)
            return
        if not route["maintenance"]:
            return
        if not driver.ready(endpoint, route["active_bundle_id"]):
            bundle = verify(route["active_bundle_id"])
            driver.stop(endpoint, timeout_s=RETIRE_TIMEOUT_S)
            driver.assert_capacity(bundle, overlapping=False)
            driver.prepare(bundle, endpoint, borrow_worker_cpu=False)
            driver.start(bundle, endpoint, timeout_s=15)
        with db.connect() as connection:
            revision = connection.execute(
                """UPDATE serving_routes SET maintenance=false,revision=revision+1,changed_at=now()
                   WHERE environment=%s AND deployment_unit=%s AND revision=%s RETURNING revision""",
                (environment,unit,route["revision"]),
            ).fetchone()
            advance_revision(connection)
        if revision is None:
            raise RuntimeError("route revision changed during maintenance")
        driver.wait_gateway(unit, revision["revision"], 3)


def check_host(db: Database, driver: HostDriver) -> dict:
    manifest = verify_release_files(driver.release)
    inspected_image = driver._run(["docker", "image", "inspect", "--format", "{{.Id}}", driver.image], timeout=8).stdout.strip()
    if inspected_image != driver.image:
        raise RuntimeError("staged inference image differs from the benchmark profile")
    total, used, name, version = driver._gpu_stats()
    if (name, version) != (driver.fingerprint_material["gpu_name"], driver.fingerprint_material["driver_version"]) or total < GPU_LIMIT:
        raise RuntimeError("GPU hardware or driver differs from the benchmark profile")
    worker = driver._worker()
    slots = {}
    for endpoint, slot in driver.slots.items():
        row = driver._slot_container(slot)
        slots[slot.name] = {"endpoint": endpoint, "state": row["State"]["Status"] if row else "empty"}

    with db.connect() as connection:
        models = connection.execute("SELECT * FROM model_versions WHERE family='detection' ORDER BY model_id").fetchall()
        reports = connection.execute("SELECT model_id FROM benchmark_reports WHERE passed AND environment_fingerprint=%s", (driver.fingerprint,)).fetchall()
        routes = connection.execute("SELECT deployment_unit,revision,maintenance FROM serving_routes WHERE environment=%s ORDER BY deployment_unit",
                                    (driver.settings.route_environment,)).fetchall()
    if not models or any(not row["artifact_sha256"] or not row["batch_sha256"] for row in models):
        raise RuntimeError("detection models need both registered FP32 artifacts")
    verify_member_artifacts({row["model_id"]: row for row in models}, driver.release, driver.release / "artifacts/onnx")
    try:
        driver._json(f"{driver.gateway}/internal/routing", timeout=1.5)
        gateway_reachable = True
    except (httpx.HTTPError, ValueError):
        gateway_reachable = False

    return {
        "observed_at": datetime.now(UTC).isoformat(), "release_files_verified": len(manifest["files"]),
        "image_digest": inspected_image, "environment_fingerprint": driver.fingerprint,
        "gpu_name": name, "driver_version": version, "gpu_total_bytes": total, "gpu_used_bytes": used,
        "gpu_compute_pids": sorted(driver._gpu_pids()), "worker_running": worker["State"]["Running"],
        "worker_cpuset": worker["HostConfig"]["CpusetCpus"], "gateway_reachable": gateway_reachable,
        "slots": slots, "detection_versions_verified": [row["model_id"] for row in models],
        "models_with_passing_report": sorted({row["model_id"] for row in reports}), "routes": routes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 4 host deployment agent")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run")
    commands.add_parser("check", help="Verify staged artifacts and observe host state without launching containers")
    bootstrap = commands.add_parser("bootstrap")
    bootstrap.add_argument("bundle", type=UUID)
    bootstrap_mode = bootstrap.add_mutually_exclusive_group(required=True)
    bootstrap_mode.add_argument("--approved-window", action="store_true")
    bootstrap_mode.add_argument("--isolated-cpu", action="store_true", help="Initialize only a CPU quality bundle")
    maintenance = commands.add_parser("maintenance")
    maintenance.add_argument("action", choices=("enter", "resume"))
    maintenance.add_argument("--approved-window", required=True, action="store_true")
    args = parser.parse_args()
    settings=Settings.from_env()
    db=Database(settings.database_url)
    profile=Path(os.environ["PORTAL_AGENT_CONFIG"])
    driver=HostDriver(db,settings,json.loads(profile.read_text(encoding="utf-8")))
    def verified(bundle: UUID) -> dict:
        return verify_bundle(db,bundle,driver.release,driver.release/"artifacts"/"onnx",driver.fingerprint)

    if args.command == "check":
        print(json.dumps(check_host(db, driver), ensure_ascii=False, indent=2))
        return
    if args.command == "maintenance":
        set_maintenance(db, driver, verified, args.action == "enter")
        return
    if args.command == "bootstrap":
        with psycopg.connect(db.url,autocommit=True,connect_timeout=5) as lock:
            if not lock.execute("SELECT pg_try_advisory_lock(54042)").fetchone()[0]:
                raise RuntimeError("another deployment or test holds the GPU lock")
            bundle = verified(args.bundle)
            unit = bundle["deployment_unit"]
            if args.isolated_cpu and unit != "quality":
                parser.error("detection initialization requires an approved GPU window")
            with db.connect() as connection:
                if route_state(connection,settings.route_environment,unit):
                    raise RuntimeError("deployment route has already been initialized")
            if unit == "detection" and driver._gpu_pids():
                raise RuntimeError("clear the assigned GPU in the approved maintenance window before initialization")
            slot = next(slot for slot in driver.slots.values() if slot.unit == unit)
            if driver._slot_container(slot):
                raise RuntimeError("bootstrap slot is occupied")
            try:
                driver.prepare(bundle,slot.endpoint,borrow_worker_cpu=False)
                if unit == "detection" and driver._gpu_pids():
                    raise RuntimeError("allocated GPU changed during bootstrap preparation")
                driver.assert_capacity(bundle,overlapping=False)
                driver.start(bundle,slot.endpoint,timeout_s=HOT_WARMUP_TIMEOUT_S)
                with db.connect() as connection:
                    connection.execute(
                        """INSERT INTO serving_routes(environment,deployment_unit,active_bundle_id,active_endpoint)
                           VALUES (%s,%s,%s,%s)""", (settings.route_environment,unit,args.bundle,slot.endpoint),
                    )
                    advance_revision(connection)
            except Exception:
                # If the route transaction committed, the new endpoint remains authoritative.
                with db.connect() as connection:
                    realized=route_state(connection,settings.route_environment,unit)
                if not realized or realized["active_endpoint"]!=slot.endpoint:
                    driver.stop(slot.endpoint,timeout_s=RETIRE_TIMEOUT_S)
                raise
        return
    deployment=DeploymentCoordinator(db,settings.route_environment,driver,verified)
    while True:
        if not deployment.run_next():
            time.sleep(1)


if __name__ == "__main__":
    main()
