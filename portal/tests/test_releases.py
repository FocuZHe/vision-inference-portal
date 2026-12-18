import json
from base64 import b64encode
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import psycopg
import pytest
from fastapi.testclient import TestClient

from portal.api import create_app
from portal.catalog import seed_models
import hashlib
from portal.deployment import DeploymentCoordinator, enqueue_operation
from portal.gpu_benchmark import _verify_runtime
from portal.host_agent import HostDriver, Slot, set_maintenance
from portal.releases import ENV_FIELDS, append_benchmark, canonical_sha, register_bundle, verify_bundle
from portal.tests.test_postgres import test_database as pg_database


@pytest.fixture
def test_database(pg_database):
    # Release coordinator tests exercise identities and hashes without executing a model.
    db, settings = pg_database
    root = settings.data_dir
    model_dir = root / "mock-artifacts"
    model_dir.mkdir()
    rows = []
    for name in ("yolo11n-dut-old", "yolo11n-dut-new", "quality-ridge-v1", "event-rf-v1", "event-candidate-v2"):
        detector = name.startswith("yolo")
        weight = model_dir / (name + ".fixture")
        weight.write_bytes(name.encode())
        if detector:
            for suffix in ("-fp32.onnx", "-batch-fp32.onnx"):
                (model_dir / (name + suffix)).write_bytes((name + suffix).encode())
        rows.append({"modelId": name, "family": "detection" if detector else "quality",
                     "profile": "candidate" if name.endswith("v2") else "baseline",
                     "path": weight.relative_to(root).as_posix(),
                     "sha256": hashlib.sha256(weight.read_bytes()).hexdigest()})
    registry = root / "mock-models.json"
    registry.write_text(json.dumps({"models": rows}), encoding="utf8")
    return db, replace(settings, registry_path=registry, model_dir=model_dir)



def report_for(model: dict, salt: str) -> dict:
    env = {key: "fixture" for key in ENV_FIELDS}
    env.update(provider="CUDAExecutionProvider", precision="FP32", provider_options={"gpu_mem_limit": 3 * 1024**3}, production_cpus=6)
    return {
        "schema_version": 1, "model_id": model["model_id"], "artifact_sha256": model["artifact_sha256"],
        "batch_sha256": model["batch_sha256"], "fixture_sha256": "0" * 64, "benchmark_sha256": salt * 64,
        "environment": env, "exclusive_gpu": True,
        "metrics": {"p95Ms": 64.3,"p99Ms": 67.1,"batchP95Ms": 237.0,"batchP99Ms": 245.3,
                    "singleThroughput":16.31,"batch8Throughput":36.87,"errorRate":0,"batchErrorRate":0,
                    "peak_device_bytes":1_000_000_000,"requests":100,"batchSize":8,"width":1920,"height":1080},
    }


def seed_routing(db, settings):
    seed_models(db,settings)
    with db.connect() as connection:
        rows = connection.execute("SELECT * FROM model_versions WHERE model_id='yolo11n-dut-new'").fetchall()
        bundles = []
        for salt in ('1','2'):
            report = report_for(rows[0], salt)
            saved = append_benchmark(connection,report,canonical_sha(report))
            bundles.append(register_bundle(connection,"detection",f"release {salt}",{"detection":rows[0]["model_id"]},saved["id"]))
        connection.execute("INSERT INTO serving_routes(environment,deployment_unit,active_bundle_id,active_endpoint) VALUES('test','detection',%s,'old')", (bundles[0]["id"],))
    return bundles


def test_benchmark_views_recompute_throughput_and_tail_ratios(test_database):
    db, settings = test_database
    seed_models(db, settings)
    with db.connect() as connection:
        models = connection.execute("SELECT * FROM model_versions WHERE family='detection'").fetchall()
        assert len(models) == 2
        for model in models:
            report = report_for(model, '1')
            # Deliberately inconsistent derived input must not become a displayed fact.
            report["metrics"]["batchP99Speedup"] = 99
            append_benchmark(connection, report, canonical_sha(report))

    basic = {"Authorization": f"Basic {b64encode(b'reader:test').decode()}"}
    with TestClient(create_app(replace(settings, username="reader", password="test")), headers=basic) as client:
        reports = client.get("/api/v1/benchmarks").json()
        paired = client.get("/api/v1/benchmarks/compare", params={"left": models[0]["model_id"], "right": models[1]["model_id"]}).json()

    for metrics in [*(row["metrics"] for row in reports), paired["left_metrics"], paired["right_metrics"]]:
        assert metrics["batchThroughputRatio"] == pytest.approx(36.87 / 16.31)
        assert metrics["batchP95Speedup"] == pytest.approx(8 * 64.3 / 237)
        assert metrics["batchP99Speedup"] == pytest.approx(8 * 67.1 / 245.3)


@dataclass
class EmulatedDriver:
    running: dict
    fail_start: bool = False
    calls: list = field(default_factory=list)
    busy_endpoint: str | None = None
    fail_prepare: bool = False
    fail_retire: bool = False
    stopped: dict = field(default_factory=dict)
    release_timeouts: int = 0

    def pause_workers(self): self.calls.append("pause")
    def resume_workers(self): self.calls.append("resume")
    def idle_endpoint(self, unit, current): return "new" if current == "old" else "old"
    def prepare(self, bundle, endpoint, *, borrow_worker_cpu):
        self.calls.append(("prepare",endpoint,borrow_worker_cpu))
        if self.fail_prepare:
            raise RuntimeError("emulated slow container preparation")
    def prepared(self, bundle, endpoint):
        return self.stopped.get(endpoint) == bundle["id"]
    def assert_capacity(self, bundle, overlapping): self.calls.append(("capacity",overlapping))
    def start(self, bundle, endpoint, *, timeout_s):
        self.calls.append(("start",endpoint))
        if self.fail_start and endpoint == "new": raise RuntimeError("emulated GPU allocation failure")
        self.stopped.pop(endpoint, None)
        self.running[endpoint] = bundle["id"]
    def ready(self, endpoint, bundle): return self.running.get(endpoint) == bundle
    def wait_gateway(self, unit, revision, timeout_s): self.calls.append(("route",revision))
    def drain(self, endpoint, *, timeout_s):
        self.calls.append(("drain",endpoint))
        return endpoint != self.busy_endpoint
    def release_device(self, endpoint, *, timeout_s):
        self.calls.append(("release_device", endpoint))
        if self.release_timeouts:
            self.release_timeouts -= 1
            raise TimeoutError("Docker stop is still pending")
        if endpoint in self.running:
            self.stopped[endpoint] = self.running.pop(endpoint)
    def stop(self, endpoint, *, timeout_s):
        self.calls.append(("stop",endpoint))
        if self.fail_retire and endpoint == "old":
            raise RuntimeError("runtime cleanup still in progress")
        self.running.pop(endpoint,None)
        self.stopped.pop(endpoint, None)
    def promote_cpu(self, endpoint): self.calls.append(("promote",endpoint))


def test_hot_release_and_cold_rollback(test_database):
    db, settings = test_database
    old,new = seed_routing(db,settings)
    fake = EmulatedDriver({"old":old["id"]})
    orchestration = DeploymentCoordinator(db,"test",fake,{row["id"]:row for row in (old,new)}.__getitem__)
    with db.connect() as connection:
        operation = enqueue_operation(connection,"test","detection","publish",new["id"],1,"publish-key","operator","planned change")
    assert orchestration.run_next()
    assert fake.running == {"new":new["id"]}
    assert fake.calls.index(("prepare","new",True)) < fake.calls.index("pause") < fake.calls.index(("start","new"))
    assert fake.calls.index(("start","new")) < fake.calls.index(("stop","old")) < fake.calls.index("resume")
    with db.connect() as connection:
        completed = connection.execute("SELECT * FROM deployment_operations WHERE id=%s", (operation["id"],)).fetchone()
        assert completed["state"] == "succeeded"
        route = connection.execute("SELECT * FROM serving_routes").fetchone()
        assert route["previous_bundle_id"] == old["id"]
        enqueue_operation(connection,"test","detection","rollback",None,route["revision"],"rollback-key","operator","undo change")
    fake.calls.clear()
    assert orchestration.run_next()
    assert fake.running == {"old":old["id"]}
    assert fake.calls.index(("prepare","old",False)) < fake.calls.index(("route",route["revision"]+1))
    assert fake.calls.index(("release_device", "new")) < fake.calls.index(("start", "old"))
    assert fake.calls.index(("start", "old")) < fake.calls.index(("route", route["revision"] + 2)) < fake.calls.index(("stop", "new"))
    assert "pause" not in fake.calls and "resume" not in fake.calls


def test_cold_rollback_keeps_serving_when_stopped_container_cleanup_fails(test_database):
    db, settings = test_database
    old, new = seed_routing(db, settings)
    fake = EmulatedDriver({"old": old["id"]}, fail_retire=True)
    coordinator = DeploymentCoordinator(db, "test", fake, {row["id"]: row for row in (old, new)}.__getitem__)
    with db.connect() as connection:
        connection.execute("UPDATE serving_routes SET previous_bundle_id=%s WHERE environment='test'", (new["id"],))
        operation = enqueue_operation(connection, "test", "detection", "rollback", None, 1, "cleanup", "operator", "rollback")
    assert coordinator.run_next()
    assert fake.running == {"new": new["id"]} and fake.stopped == {"old": old["id"]}
    with db.connect() as connection:
        result = connection.execute("SELECT active_bundle_id,maintenance FROM serving_routes").fetchone()
        assert result == {"active_bundle_id": new["id"], "maintenance": False}
        result = connection.execute("SELECT state,details FROM deployment_operations WHERE id=%s", (operation["id"],)).fetchone()
        assert result["state"] == "needs_attention" and result["details"]["retirement_started"]


def test_failed_cold_rollback_restarts_the_previous_container_without_recreating_it(test_database):
    db, settings = test_database
    old, new = seed_routing(db, settings)
    fake = EmulatedDriver({"old": old["id"]}, fail_start=True)
    coordinator = DeploymentCoordinator(db, "test", fake, {row["id"]: row for row in (old, new)}.__getitem__)
    with db.connect() as connection:
        connection.execute("UPDATE serving_routes SET previous_bundle_id=%s WHERE environment='test'", (new["id"],))
        enqueue_operation(connection, "test", "detection", "rollback", None, 1, "recover", "operator", "rollback")
    assert coordinator.run_next()
    assert fake.running == {"old": old["id"]}
    assert ("prepare", "old", False) not in fake.calls and ("stop", "old") not in fake.calls
    assert fake.calls.index(("start", "old")) < fake.calls.index(("stop", "new"))
    with db.connect() as connection:
        assert connection.execute("SELECT state FROM deployment_operations").fetchone()["state"] == "failed"
        assert not connection.execute("SELECT maintenance FROM serving_routes").fetchone()["maintenance"]


def test_cold_rollback_does_not_route_to_a_container_with_a_pending_stop(test_database):
    db, settings = test_database
    old, new = seed_routing(db, settings)
    fake = EmulatedDriver({"old": old["id"]}, release_timeouts=1)
    coordinator = DeploymentCoordinator(db, "test", fake, {row["id"]: row for row in (old, new)}.__getitem__)
    with db.connect() as connection:
        connection.execute("UPDATE serving_routes SET previous_bundle_id=%s WHERE environment='test'", (new["id"],))
        enqueue_operation(connection, "test", "detection", "rollback", None, 1, "pending", "operator", "rollback")
    assert coordinator.run_next()
    assert fake.calls.count(("release_device", "old")) == 2
    assert fake.calls.index(("start", "old")) < fake.calls.index(("route", 3))
    assert fake.running == {"old": old["id"]}
    with db.connect() as connection:
        assert connection.execute("SELECT state FROM deployment_operations").fetchone()["state"] == "failed"
        assert not connection.execute("SELECT maintenance FROM serving_routes").fetchone()["maintenance"]


def test_candidate_failure_preserves_old_and_report_is_append_only(test_database):
    db, settings = test_database
    old,new = seed_routing(db,settings)
    fake = EmulatedDriver({"old":old["id"]},fail_start=True)
    orchestration = DeploymentCoordinator(db,"test",fake,{row["id"]:row for row in (old,new)}.__getitem__)
    with db.connect() as connection:
        operation = enqueue_operation(connection,"test","detection","publish",new["id"],1,"publish-key","operator","planned change")
    assert orchestration.run_next()
    assert fake.running == {"old":old["id"]} and "resume" in fake.calls
    with db.connect() as connection:
        assert connection.execute("SELECT state FROM deployment_operations WHERE id=%s", (operation["id"],)).fetchone()["state"] == "failed"
        assert connection.execute("SELECT active_bundle_id FROM serving_routes").fetchone()["active_bundle_id"] == old["id"]
    with pytest.raises(psycopg.Error,match="append-only"):
        with db.connect() as connection:
            connection.execute("DELETE FROM benchmark_reports")


def test_drain_timeout_returns_to_old_route_without_killing_busy_instance(test_database):
    db, settings = test_database
    old, new = seed_routing(db, settings)
    fake = EmulatedDriver({"old": old["id"]}, busy_endpoint="old")
    coordinator = DeploymentCoordinator(db,"test",fake,{row["id"]:row for row in (old,new)}.__getitem__)
    with db.connect() as connection:
        op = enqueue_operation(connection,"test","detection","publish",new["id"],1,"drain-key","operator","planned change")
    assert coordinator.run_next()
    assert ("stop", "old") not in fake.calls
    assert fake.running == {"old": old["id"]}
    with db.connect() as connection:
        result = connection.execute("SELECT state,details FROM deployment_operations WHERE id=%s", (op["id"],)).fetchone()
        assert result["state"] == "failed"
        assert "did not drain" in result["details"]["failure"]


def test_retirement_retry_keeps_the_healthy_committed_route(test_database):
    db, settings = test_database
    old, new = seed_routing(db, settings)
    driver = EmulatedDriver({"old": old["id"]}, fail_retire=True)
    coordinator = DeploymentCoordinator(db, "test", driver, {row["id"]: row for row in (old, new)}.__getitem__)
    with db.connect() as connection:
        operation = enqueue_operation(connection, "test", "detection", "publish", new["id"], 1, "retire", "operator", "planned rollout")
    assert coordinator.run_next()
    assert ("stop", "new") not in driver.calls
    with db.connect() as connection:
        assert connection.execute("SELECT active_bundle_id,maintenance FROM serving_routes").fetchone() == {
            "active_bundle_id": new["id"], "maintenance": False,
        }
        details = connection.execute("SELECT state,details FROM deployment_operations WHERE id=%s", (operation["id"],)).fetchone()
        assert details["state"] == "needs_attention" and details["details"]["retirement_started"]
        # Re-enter the pre-cleanup stage to model a restart before the cooldown was set.
        connection.execute("UPDATE deployment_operations SET state='draining_previous' WHERE id=%s", (operation["id"],))
    driver.fail_retire = False
    assert coordinator.run_next()
    assert driver.running == {"new": new["id"]} and "resume" in driver.calls
    with db.connect() as connection:
        result = connection.execute("SELECT state FROM deployment_operations WHERE id=%s", (operation["id"],)).fetchone()
    assert result["state"] == "succeeded"


def test_failed_maintenance_drain_restores_the_live_route(test_database):
    db, settings = test_database
    old, _ = seed_routing(db, settings)
    driver = EmulatedDriver({"old": old["id"]}, busy_endpoint="old")
    driver.settings = SimpleNamespace(route_environment="test")
    driver.slots = {"old": None}

    with pytest.raises(RuntimeError, match="in-flight requests"):
        set_maintenance(db, driver, {old["id"]: old}.__getitem__, True)

    assert driver.running == {"old": old["id"]}
    assert ("stop", "old") not in driver.calls
    with db.connect() as connection:
        row = connection.execute("SELECT active_bundle_id,maintenance,revision FROM serving_routes").fetchone()
    assert row == {"active_bundle_id": old["id"], "maintenance": False, "revision": 3}


def test_release_freezes_and_resumes_the_same_worker(test_database):
    db, _ = test_database
    driver = HostDriver.__new__(HostDriver)
    driver.db = db
    state = {"Running": True, "Paused": False}
    calls = []
    driver._worker = lambda: {"Id": "isolated-worker", "State": state}

    def docker(args, *, timeout):
        assert args[2] == "isolated-worker" and timeout > 0
        calls.append(args[1])
        state["Paused"] = args[1] == "pause"

    driver._run = docker
    driver.pause_workers()
    with db.connect() as connection:
        assert connection.execute("SELECT paused FROM worker_switch").fetchone()["paused"]
    driver.resume_workers()
    with db.connect() as connection:
        assert not connection.execute("SELECT paused FROM worker_switch").fetchone()["paused"]
    assert calls == ["pause", "unpause"]
    assert state == {"Running": True, "Paused": False}


def test_rollback_preparation_failure_does_not_interrupt_the_active_route(test_database):
    db, settings = test_database
    old, new = seed_routing(db, settings)
    fake = EmulatedDriver({"old": old["id"]}, fail_prepare=True)
    coordinator = DeploymentCoordinator(db, "test", fake, {row["id"]: row for row in (old, new)}.__getitem__)
    with db.connect() as connection:
        connection.execute("UPDATE serving_routes SET previous_bundle_id=%s WHERE environment='test'", (new["id"],))
        operation = enqueue_operation(connection, "test", "detection", "rollback", None, 1, "prepare-key", "operator", "planned rollback")
    assert coordinator.run_next()
    assert fake.running == {"old": old["id"]}
    assert ("stop", "old") not in fake.calls
    with db.connect() as connection:
        route = connection.execute("SELECT maintenance,revision FROM serving_routes").fetchone()
        state = connection.execute("SELECT state FROM deployment_operations WHERE id=%s", (operation["id"],)).fetchone()
    assert route == {"maintenance": False, "revision": 1}
    assert state["state"] == "failed"


def test_device_release_stops_container_without_deleting_it():
    slot = Slot("task4-v2-detection-a", "detection", 18801)
    driver = HostDriver.__new__(HostDriver)
    driver.slots = {slot.endpoint: slot}
    row = {"Id": "inspected-container", "State": {"Running": True, "Pid": 123}}
    driver._slot_container = lambda slot, timeout: row
    driver._gpu_pids = lambda timeout: {456}
    commands = []

    def run(args, *, timeout):
        assert 0 < timeout <= 8
        commands.append(args)

    driver._run = run
    driver.release_device(slot.endpoint, timeout_s=8)

    assert commands == [["docker", "stop", "--time", "1", "inspected-container"]]


def test_quality_release_checks_and_seals_both_members(test_database):
    db, settings = test_database
    seed_models(db, settings)
    with db.connect() as connection:
        with pytest.raises(ValueError):
            register_bundle(connection, "quality", "mixed pair", {
                "quality_score": "quality-ridge-v1", "event_detection": "event-candidate-v2",
            }, None)
        bundle = register_bundle(connection, "quality", "baseline pair", {
            "quality_score": "quality-ridge-v1", "event_detection": "event-rf-v1",
        }, None)
    verified = verify_bundle(db, bundle["id"], settings.data_dir, settings.model_dir, "unused-for-quality")
    assert {role: model["model_id"] for role, model in verified["members"].items()} == {
        "quality_score": "quality-ridge-v1", "event_detection": "event-rf-v1",
    }
    with pytest.raises(psycopg.Error, match="sealed"):
        with db.connect() as connection:
            connection.execute("DELETE FROM release_bundle_members WHERE bundle_id=%s", (bundle["id"],))


def test_benchmark_fingerprint_is_checked_against_the_running_container():
    runtime = {
        "onnxruntime_version": "1.26.0", "cuda_version": "12.8", "cudnn_version": "9.10.2.21",
        "provider": "CUDAExecutionProvider", "provider_options": {"gpu_mem_limit": 3 * 1024**3},
    }
    digest = "sha256:" + "a" * 64
    environment = {**runtime, "image_digest": digest, "production_cpuset": "0-3", "production_cpus": 4}
    container = {"Image": digest, "State": {"Running": True}, "HostConfig": {
        "CpusetCpus": "0,1,2,3", "NanoCpus": 4_000_000_000,
    }}
    driver = SimpleNamespace(
        fingerprint_material=environment,
        _slot_container=lambda slot: container,
        _run=lambda args, timeout: SimpleNamespace(stdout=json.dumps(runtime)),
    )
    slot = Slot("task4-v2-detection-a", "detection", 18801)
    _verify_runtime(driver, slot)

    environment["cudnn_version"] = "9.9.0"
    with pytest.raises(RuntimeError, match="cudnn_version"):
        _verify_runtime(driver, slot)
    container["HostConfig"]["NanoCpus"] = 2_000_000_000
    with pytest.raises(RuntimeError, match="CPU allocation"):
        _verify_runtime(driver, slot)
