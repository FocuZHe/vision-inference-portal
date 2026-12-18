from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from uuid import uuid4

import psycopg

from portal.catalog import sha256_file
from portal.config import Settings
from portal.db import Database
from portal.host_agent import HostDriver, Slot
from portal.preflight import _cpus
from portal.releases import append_benchmark, canonical_sha, verify_member_artifacts


_RUNTIME_PROBE = """
import json
from importlib.metadata import version
import onnxruntime as ort
from serving.detection_runtime import CUDA_PROVIDER, CUDA_PROVIDER_OPTIONS
if CUDA_PROVIDER not in ort.get_available_providers():
    raise RuntimeError("CUDA provider is unavailable")
print(json.dumps({
    "onnxruntime_version": ort.__version__,
    "cuda_version": ".".join(version("nvidia-cuda-runtime-cu12").split(".")[:2]),
    "cudnn_version": version("nvidia-cudnn-cu12"),
    "provider": CUDA_PROVIDER,
    "provider_options": CUDA_PROVIDER_OPTIONS,
}))
"""


def _verify_runtime(driver: HostDriver, slot: Slot) -> None:
    container = driver._slot_container(slot)
    if not container or not container["State"]["Running"]:
        raise RuntimeError("isolated benchmark container is unavailable")
    configured = driver.fingerprint_material
    limits = container["HostConfig"]
    if (container["Image"] != configured["image_digest"]
        or _cpus(limits["CpusetCpus"]) != _cpus(configured["production_cpuset"])
        or limits["NanoCpus"] != round(configured["production_cpus"] * 1_000_000_000)):
        raise RuntimeError("benchmark image or CPU allocation differs from the fingerprint")
    actual = json.loads(driver._run(
        ["docker", "exec", slot.name, "python", "-c", _RUNTIME_PROBE], timeout=6,
    ).stdout)
    differences = sorted(key for key in (
        "onnxruntime_version", "cuda_version", "cudnn_version", "provider", "provider_options",
    ) if actual.get(key) != configured.get(key))
    if differences:
        raise RuntimeError(f"benchmark runtime differs from the fingerprint: {', '.join(differences)}")


def _observe_idle(driver: HostDriver) -> None:
    deadline = time.monotonic()+10
    while True:
        result = driver._run(["nvidia-smi","-i",driver.gpu,"--query-gpu=utilization.gpu","--format=csv,noheader,nounits"],timeout=4)
        if int(result.stdout.strip()) >= 15 or driver._gpu_pids():
            raise RuntimeError("GPU test window requires no compute processes and utilization continuously below 15%")
        if time.monotonic() >= deadline:
            return
        time.sleep(2)


def _run_measured(driver: HostDriver, slot: Slot, model_id: str) -> tuple[dict,int]:
    args = ["docker","exec",slot.name,"python","-m","benchmark.latency","--existing-server","--port","8080",
            "--model-version",model_id,"--requests","100","--fixture-frames","40","--batch","8","--output","/tmp/portal-benchmark.json"]
    peak=0
    deadline=time.monotonic()+180
    with tempfile.TemporaryFile() as diagnostic:
        process = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=diagnostic)
        try:
            while True:
                root=driver._slot_container(slot)
                main_pid=root["State"]["Pid"] if root else 0
                pids=driver._gpu_pids()
                _,used,_,_=driver._gpu_stats()
                peak=max(peak,used)
                if not main_pid or pids-{main_pid} or used>=18_000_000_000:
                    raise RuntimeError("benchmark stopped because the GPU is no longer exclusive or below its safety threshold")
                if process.poll() is not None:
                    break
                if time.monotonic()>=deadline:
                    raise RuntimeError("GPU benchmark exceeded its isolated window")
                time.sleep(0.5)
            result = driver._run(["docker", "exec", slot.name, "cat", "/tmp/portal-benchmark.json"], timeout=5, check=False)
            if result.returncode:
                diagnostic.seek(0)
                detail = diagnostic.read(4096).decode(errors="replace").strip()
                raise RuntimeError(f"benchmark exited without a report ({process.returncode}): {detail}")
            metrics = json.loads(result.stdout)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    process.kill()
    return metrics,peak


def run(db: Database, driver: HostDriver, model_id: str) -> dict:
    with psycopg.connect(db.url,autocommit=True,connect_timeout=5) as lease:
        if not lease.execute("SELECT pg_try_advisory_lock(54042)").fetchone()[0]:
            raise RuntimeError("a rollout or GPU test already owns the device")
        with db.connect() as connection:
            route=connection.execute("SELECT maintenance FROM serving_routes WHERE environment=%s AND deployment_unit='detection'",
                                     (driver.settings.route_environment,)).fetchone()
            if route and not route["maintenance"]:
                raise RuntimeError("the production detection route must already be in an approved maintenance window")
            model=connection.execute("SELECT * FROM model_versions WHERE model_id=%s AND family='detection'",(model_id,)).fetchone()
        if not model or not model["batch_sha256"] or not model["artifact_sha256"]:
            raise ValueError("model must have both registered FP32 artifacts")
        members={"detection":model}
        verify_member_artifacts(members,driver.release,driver.release/"artifacts"/"onnx")
        slots=[slot for slot in driver.slots.values() if slot.unit=="detection" and not driver._slot_container(slot)]
        if not slots:
            raise RuntimeError("no free test slot")
        slot=slots[0]
        candidate={"id":uuid4(),"deployment_unit":"detection","members":members}
        paused = False
        try:
            driver.prepare(candidate,slot.endpoint,borrow_worker_cpu=False)
            _observe_idle(driver)
            paused = True
            driver.pause_workers()
            total,used,name,version=driver._gpu_stats()
            if driver._gpu_pids() or used>=2_000_000_000 or total<20_000_000_000 or (name,version)!=(driver.fingerprint_material["gpu_name"],driver.fingerprint_material["driver_version"]):
                raise RuntimeError("GPU state or software fingerprint changed before test startup")
            startup_peak=driver.start(candidate,slot.endpoint,timeout_s=30)
            _verify_runtime(driver,slot)
            metrics,peak=_run_measured(driver,slot,model_id)
            script_digest=driver._run(["docker","exec",slot.name,"sha256sum","/app/benchmark/latency.py"],timeout=4).stdout.split()[0]
            report={"schema_version":1,"model_id":model_id,"artifact_sha256":model["artifact_sha256"],
                    "batch_sha256":model["batch_sha256"],"environment":driver.fingerprint_material,"exclusive_gpu":True,
                    "fixture_sha256":sha256_file(driver.release/"artifacts"/"fixtures"/"ten-second-1080p.mp4"),
                    "benchmark_sha256":script_digest,
                    "metrics":{**metrics,"peak_device_bytes":max(peak,startup_peak)}}
            with db.connect() as connection:
                saved=append_benchmark(connection,report,canonical_sha(report))
            return {"record":saved,"report":report,"sha256":canonical_sha(report)}
        finally:
            try:
                driver.stop(slot.endpoint,timeout_s=75)
            finally:
                if paused:
                    driver.resume_workers()


def main() -> None:
    parser=argparse.ArgumentParser(description="Run a CUDA acceptance benchmark in an already cleared maintenance window")
    parser.add_argument("model_id")
    parser.add_argument("--approved-window",action="store_true",required=True)
    args=parser.parse_args()
    settings=Settings.from_env()
    db=Database(settings.database_url)
    config=json.loads(Path(os.environ["PORTAL_AGENT_CONFIG"]).read_text(encoding="utf-8"))
    result=run(db,HostDriver(db,settings,config),args.model_id)
    print(json.dumps(result,ensure_ascii=False,default=str))


if __name__=="__main__":
    main()
