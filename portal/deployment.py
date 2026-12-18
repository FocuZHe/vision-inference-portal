from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID, uuid4

import psycopg
from psycopg.types.json import Jsonb

from portal.db import Database, advance_revision
from portal.releases import ReleaseConflict


GPU_LIMIT = 20_000_000_000
GPU_WARNING = 18_000_000_000
RETIRE_TIMEOUT_S = 12
GPU_RELEASE_TIMEOUT_S = 8
WARMUP_TIMEOUT_S = 15
HOT_WARMUP_TIMEOUT_S = 30
QUALITY_RETIRE_TIMEOUT_S = 25
ROLLBACK_WINDOW_S = 30
GATEWAY_UPDATE_TIMEOUT_S = 3


class DeploymentDriver(Protocol):
    def pause_workers(self) -> None: ...
    def resume_workers(self) -> None: ...
    def idle_endpoint(self, unit: str, current: str) -> str: ...
    def prepare(self, bundle: dict, endpoint: str, *, borrow_worker_cpu: bool) -> None: ...
    def prepared(self, bundle: dict, endpoint: str) -> bool: ...
    def assert_capacity(self, bundle: dict, overlapping: bool) -> None: ...
    def start(self, bundle: dict, endpoint: str, *, timeout_s: float) -> int | None: ...
    def ready(self, endpoint: str, bundle: UUID) -> bool: ...
    def wait_gateway(self, unit: str, revision: int, timeout_s: float) -> None: ...
    def drain(self, endpoint: str, *, timeout_s: float) -> bool: ...
    def release_device(self, endpoint: str, *, timeout_s: float) -> None: ...
    def stop(self, endpoint: str, *, timeout_s: float) -> None: ...
    def promote_cpu(self, endpoint: str) -> None: ...


def route_state(connection, environment: str, unit: str, lock: bool = False) -> dict | None:
    return connection.execute(
        "SELECT * FROM serving_routes WHERE environment=%s AND deployment_unit=%s" + (" FOR UPDATE" if lock else ""),
        (environment, unit),
    ).fetchone()


def _journal(connection, operation_id, state: str, details: dict) -> None:
    connection.execute("INSERT INTO deployment_journal(operation_id,state,details) VALUES(%s,%s,%s)",
                       (operation_id,state,Jsonb(details)))


def enqueue_operation(connection, environment: str, unit: str, action: str, target: UUID | None,
                      expected_revision: int, idempotency_key: str, operator: str, reason: str) -> dict:
    route = route_state(connection, environment, unit, lock=True)
    if route is None:
        raise ReleaseConflict("serving route must be initialized before release")
    prior = connection.execute("SELECT * FROM deployment_operations WHERE idempotency_key=%s", (idempotency_key,)).fetchone()
    if prior:
        if (prior["environment"],prior["deployment_unit"],prior["action"],prior["expected_revision"],prior["operator"],prior["reason"]) != (
            environment,unit,action,expected_revision,operator,reason
        ) or (target is not None and target != prior["target_bundle_id"]):
            raise ReleaseConflict("deployment key already used with different input")
        return prior
    if expected_revision != route["revision"] or route["maintenance"]:
        raise ReleaseConflict("active route changed or is in maintenance")
    if connection.execute(
        "SELECT 1 FROM deployment_operations WHERE environment=%s AND deployment_unit=%s AND completed_at IS NULL", (environment,unit),
    ).fetchone():
        raise ReleaseConflict("a deployment is already in progress for this route")
    if action == "rollback":
        target = route["previous_bundle_id"]
    if target is None or target == route["active_bundle_id"]:
        raise ReleaseConflict("select a different eligible bundle")
    if not connection.execute(
        "SELECT 1 FROM release_bundles WHERE id=%s AND deployment_unit=%s AND sealed_at IS NOT NULL", (target,unit),
    ).fetchone():
        raise ReleaseConflict("target release is not sealed for the model family")
    fresh = connection.execute(
        """INSERT INTO deployment_operations(id,environment,deployment_unit,action,state,idempotency_key,operator,
                   reason,source_bundle_id,target_bundle_id,expected_revision) VALUES(%s,%s,%s,%s,'queued',%s,%s,%s,%s,%s,%s)
           RETURNING *""",
        (uuid4(),environment,unit,action,idempotency_key,operator,reason,route["active_bundle_id"],target,expected_revision),
    ).fetchone()
    _journal(connection, fresh["id"], "queued", {"action": action})
    advance_revision(connection)
    return fresh


@dataclass
class DeploymentCoordinator:
    db: Database
    environment: str
    driver: DeploymentDriver
    verified_bundle: Callable[[UUID], dict]

    def _record(self, op: dict, state: str, details: dict | None = None, complete: bool = False) -> None:
        details = details or {}
        with self.db.connect() as connection:
            connection.execute(
                """UPDATE deployment_operations SET state=%s, details=details||%s,
                       completed_at=CASE WHEN %s THEN now() ELSE NULL END WHERE id=%s""",
                (state,Jsonb(details),complete,op["id"]),
            )
            _journal(connection, op["id"], state, details)
            advance_revision(connection)

    def _route(self, op: dict) -> dict:
        with self.db.connect() as connection:
            return route_state(connection, op["environment"], op["deployment_unit"])

    def _fixed_client_requests(self, bundle: dict) -> int:
        role = "detection" if bundle["deployment_unit"] == "detection" else "quality_score"
        version = bundle.get("members", {}).get(role, {}).get("model_id")
        if not version:
            return 0
        with self.db.connect() as connection:
            pinned = connection.execute(
                """SELECT count(*) AS matches FROM inference_events
                   WHERE event_day >= ((now()-interval '24 hours') AT TIME ZONE 'UTC')::date
                     AND event_time >= now()-interval '24 hours' AND workload='production'
                     AND routing_mode IN ('pinned','legacy_body','legacy_direct')
                     AND (requested_version=%s OR served_version=%s)""", (version,version),
            ).fetchone()["matches"]
        return pinned

    def _change(self, op: dict, observed: dict, *, active: UUID, previous: UUID | None,
                endpoint: str, maintenance: bool, retire_source: bool = False) -> int:
        with self.db.connect() as connection:
            updated = connection.execute(
                """UPDATE serving_routes SET active_bundle_id=%s,previous_bundle_id=%s,active_endpoint=%s,
                       maintenance=%s,revision=revision+1,changed_at=now()
                   WHERE environment=%s AND deployment_unit=%s AND revision=%s RETURNING revision""",
                (active,previous,endpoint,maintenance,op["environment"],op["deployment_unit"],observed["revision"]),
            ).fetchone()
            if not updated:
                raise ReleaseConflict("unexpected route revision")
            if retire_source:
                connection.execute(
                    "UPDATE deployment_operations SET details=details||%s WHERE id=%s",
                    (Jsonb({"retirement_started": True, "source_drained": True}), op["id"]),
                )
            _journal(connection, op["id"], "route_committed", {"revision": updated["revision"], "maintenance": maintenance})
            advance_revision(connection)
            return updated["revision"]

    def _restore(self, op: dict, original: dict, source_bundle: dict, target_endpoint: str, *,
                 source_stop_pending: bool = False) -> None:
        current = self._route(op)
        unit = op["deployment_unit"]
        retire_timeout = QUALITY_RETIRE_TIMEOUT_S if unit == "quality" else RETIRE_TIMEOUT_S
        old_endpoint = original["active_endpoint"]
        candidate_served_traffic = current["active_endpoint"] == target_endpoint
        candidate_stopped = False
        cold_rollback = unit == "detection" and op["action"] == "rollback"
        if source_stop_pending:
            # Docker can still complete a stop after its CLI times out. Confirm
            # shutdown before trusting the source's readiness or restarting it.
            self.driver.release_device(old_endpoint, timeout_s=GPU_RELEASE_TIMEOUT_S)
            self._record(op, "rollback_maintenance", {"source_stop_pending": False})
        if not self.driver.ready(old_endpoint, original["active_bundle_id"]):
            if not current["maintenance"]:
                revision = self._change(op,current,active=current["active_bundle_id"],previous=current["previous_bundle_id"],
                                        endpoint=current["active_endpoint"],maintenance=True)
                self.driver.wait_gateway(unit,revision,3)
            if target_endpoint != old_endpoint:
                if candidate_served_traffic and not self.driver.drain(target_endpoint,timeout_s=5):
                    raise ReleaseConflict("candidate still has requests during recovery")
                if cold_rollback:
                    self.driver.release_device(target_endpoint,timeout_s=GPU_RELEASE_TIMEOUT_S)
                else:
                    self.driver.stop(target_endpoint,timeout_s=retire_timeout)
                    candidate_stopped = True
            reuse_previous = cold_rollback and self.driver.prepared(source_bundle, old_endpoint)
            if not reuse_previous:
                self.driver.stop(old_endpoint,timeout_s=retire_timeout)
            self.driver.assert_capacity(source_bundle, overlapping=False)
            if not reuse_previous:
                self.driver.prepare(source_bundle,old_endpoint,borrow_worker_cpu=False)
            self.driver.start(source_bundle,old_endpoint,timeout_s=WARMUP_TIMEOUT_S)
        current = self._route(op)
        if current["maintenance"] or current["active_bundle_id"] != original["active_bundle_id"]:
            revision = self._change(op,current,active=original["active_bundle_id"],previous=original["previous_bundle_id"],
                                    endpoint=old_endpoint,maintenance=False)
            self.driver.wait_gateway(unit,revision,3)
        if target_endpoint != old_endpoint and not candidate_stopped:
            if candidate_served_traffic and not self.driver.drain(target_endpoint,timeout_s=5):
                raise ReleaseConflict("candidate still has requests during recovery")
            self.driver.stop(target_endpoint,timeout_s=retire_timeout)

    def _finish_retirement(self, op: dict, source: str, target: str, revision: int) -> None:
        timeout = QUALITY_RETIRE_TIMEOUT_S if op["deployment_unit"] == "quality" else RETIRE_TIMEOUT_S
        self.driver.stop(source, timeout_s=timeout)
        if op["action"] == "publish" or op["deployment_unit"] == "quality":
            self.driver.promote_cpu(target)
            self.driver.resume_workers()
        self._record(op, "succeeded", {"revision": revision, "source_drained": True,
                                       "failure": None, "recovery": None}, complete=True)

    def _execute(self, op: dict, original: dict) -> None:
        unit = op["deployment_unit"]
        source = original["active_endpoint"]
        target_endpoint = None
        paused = False
        retirement_started = False
        source_stop_pending = False
        source_bundle = None
        rollback_deadline = None

        def remaining(limit: float, reserve: float = 0) -> float:
            if rollback_deadline is None:
                return limit
            available = rollback_deadline - time.monotonic() - reserve
            if available <= 0:
                raise ReleaseConflict("rollback maintenance window elapsed")
            return min(available, limit)

        try:
            if original["revision"] != op["expected_revision"] or original["active_bundle_id"] != op["source_bundle_id"]:
                raise ReleaseConflict("route changed since deployment was queued")
            self._record(op,"preflight")
            target_bundle = self.verified_bundle(op["target_bundle_id"])
            source_bundle = self.verified_bundle(original["active_bundle_id"])
            fixed_clients = self._fixed_client_requests(source_bundle)
            target_endpoint = self.driver.idle_endpoint(unit,source)
            if target_endpoint == source:
                target_endpoint = None
                raise ReleaseConflict("candidate slot is not isolated from the active endpoint")
            self._record(op,"target_selected",{
                "source_endpoint": source, "target_endpoint": target_endpoint,
                "previous_bundle_id": str(original["previous_bundle_id"]) if original["previous_bundle_id"] else None,
                "outgoing_fixed_requests_24h": fixed_clients,
            })
            # A cold CPU quality target can warm from disk on the borrowed CPUs
            # while the incumbent serves. GPU rollback still needs the device cleared.
            borrow_worker_cpu = op["action"] == "publish" or unit == "quality"
            self.driver.prepare(target_bundle, target_endpoint, borrow_worker_cpu=borrow_worker_cpu)
            if borrow_worker_cpu:
                paused = True
                self.driver.pause_workers()
                self.driver.assert_capacity(target_bundle, overlapping=True)
                self._record(op,"warming_candidate")
                self.driver.start(target_bundle,target_endpoint,timeout_s=HOT_WARMUP_TIMEOUT_S)
            else:
                current = self._route(op)
                rollback_deadline = time.monotonic() + ROLLBACK_WINDOW_S
                revision = self._change(op,current,active=original["active_bundle_id"],previous=original["previous_bundle_id"],endpoint=source,maintenance=True)
                self.driver.wait_gateway(unit,revision,GATEWAY_UPDATE_TIMEOUT_S)
                self._record(op,"rollback_maintenance")
                if not self.driver.drain(source,timeout_s=remaining(5)):
                    raise ReleaseConflict("old instance did not drain within the rollback window")
                self._record(op,"rollback_maintenance",{"source_stop_pending": True})
                source_stop_pending = True
                self.driver.release_device(source,timeout_s=remaining(GPU_RELEASE_TIMEOUT_S, GATEWAY_UPDATE_TIMEOUT_S))
                self._record(op,"cold_start",{"source_drained": True, "source_stop_pending": False})
                source_stop_pending = False
                self.driver.assert_capacity(target_bundle, overlapping=False)
                self.driver.start(target_bundle,target_endpoint,timeout_s=remaining(WARMUP_TIMEOUT_S, GATEWAY_UPDATE_TIMEOUT_S))
            if not self.driver.ready(target_endpoint,op["target_bundle_id"]):
                raise ReleaseConflict("candidate readiness was not confirmed")
            remaining(GATEWAY_UPDATE_TIMEOUT_S)
            current = self._route(op)
            revision = self._change(op,current,active=op["target_bundle_id"],previous=op["source_bundle_id"],
                                    endpoint=target_endpoint,maintenance=False,retire_source=not borrow_worker_cpu)
            retirement_started = not borrow_worker_cpu
            self.driver.wait_gateway(unit,revision,remaining(GATEWAY_UPDATE_TIMEOUT_S))
            if borrow_worker_cpu:
                self._record(op,"draining_previous")
                if not self.driver.drain(source,timeout_s=5):
                    raise ReleaseConflict("old instance did not drain within the release window")
                self._record(op, "draining_previous", {"retirement_started": True, "source_drained": True})
                retirement_started = True
            self._finish_retirement(op, source, target_endpoint, revision)
        except Exception as error:
            if retirement_started:
                self._record(op, "needs_attention", {"recovery": str(error)[:200]})
                return
            try:
                if target_endpoint and source_bundle:
                    self._restore(op,original,source_bundle,target_endpoint,source_stop_pending=source_stop_pending)
                if paused:
                    self.driver.resume_workers()
                self._record(op,"failed",{"failure":str(error)[:200]},complete=True)
            except Exception as recovery:
                self._record(op,"needs_attention",{"failure":str(error)[:200],"recovery":str(recovery)[:200]})

    def run_next(self) -> bool:
        # A session lock spans GPU operations while ordinary data changes use short transactions.
        with psycopg.connect(self.db.url, autocommit=True, connect_timeout=5) as lock:
            if not lock.execute("SELECT pg_try_advisory_lock(54042)").fetchone()[0]:
                return False
            with self.db.connect() as connection:
                op = connection.execute(
                    """SELECT * FROM deployment_operations WHERE environment=%s AND completed_at IS NULL
                       ORDER BY (state='queued'),started_at LIMIT 1""", (self.environment,),
                ).fetchone()
                if op and op["state"] == "needs_attention":
                    cooling_down = connection.execute(
                        """SELECT 1 FROM deployment_journal WHERE operation_id=%s AND state='needs_attention'
                           AND recorded_at>now()-interval '10 seconds' LIMIT 1""", (op["id"],),
                    ).fetchone()
                    if cooling_down:
                        return False
            if not op:
                return False
            original = self._route(op)
            if op["state"] != "queued":
                detail = op["details"]
                if detail.get("source_endpoint") and detail.get("target_endpoint"):
                    if (detail.get("retirement_started") and not original["maintenance"]
                            and original["active_endpoint"] == detail["target_endpoint"]
                            and original["active_bundle_id"] == op["target_bundle_id"]
                            and self.driver.ready(original["active_endpoint"], op["target_bundle_id"])):
                        try:
                            self.driver.wait_gateway(op["deployment_unit"], original["revision"], GATEWAY_UPDATE_TIMEOUT_S)
                            self._finish_retirement(op, detail["source_endpoint"], detail["target_endpoint"], original["revision"])
                        except Exception as error:
                            self._record(op, "needs_attention", {"recovery": str(error)[:200]})
                        return True
                    original = {**original,"active_bundle_id":op["source_bundle_id"],"active_endpoint":detail["source_endpoint"],
                                "previous_bundle_id":UUID(detail["previous_bundle_id"]) if detail.get("previous_bundle_id") else None}
                    try:
                        self._restore(op,original,self.verified_bundle(op["source_bundle_id"]),detail["target_endpoint"],
                                      source_stop_pending=detail.get("source_stop_pending", False))
                        if op["action"] == "publish" or op["deployment_unit"] == "quality":
                            self.driver.resume_workers()
                    except Exception as error:
                        self._record(op,"needs_attention",{"recovery":str(error)[:200]})
                        return True
                self._record(op,"failed",{"failure":"interrupted deployment was reconciled"},complete=True)
                return True
            self._execute(op,original)
            return True
