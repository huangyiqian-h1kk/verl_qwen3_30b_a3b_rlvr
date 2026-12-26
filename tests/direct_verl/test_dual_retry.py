"""Two-node Reserved decisions with in-memory PBS observations."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from d3_mopd import pbs
from d3_mopd.pbs import read, sha, write
from direct_verl import dual_retry as dr
from test_ab_socket_exit import ERROR, TRACE


@pytest.fixture(params=["a", "b"])
def attempt(tmp_path, request):
    arm = request.param
    step = {"a": 95, "b": 80}[arm]
    root = tmp_path.resolve() / arm
    write(root / "plan.json", dict(arm=arm, identity=arm))
    f = root / "attempts" / ("f" * 32)
    script = f / "stage.pbs"
    write(script, "#PBS -l select=2\n")
    slot = dict(name=f"0390_di_{arm}2r", arm=arm, folder=str(f), queue="reserved", revision="e" * 40,
                dual_training=True, script_sha=sha(script))
    job = dict(slot, id="1.pbs1")
    write(f / "intent.json", dict(job=slot))
    write(f / "submitted.json", dict(id=job["id"]))
    row = dict(job_state="F", Exit_status=271, comment="terminated by root@login3",
               Job_Owner=pbs.ACCOUNT + "@login5", Job_Name=job["name"], queue=pbs.QUEUES["reserved"],
               Submit_arguments=str(script), Resource_List={"nodect": 2})
    req = dict(root=str(root), identity=arm, folder=str(f), start=step, limit=200, stage="train",
               arm=arm, job_name=job["name"], revision=job["revision"], queue="reserved",
               nodes=2, dual_training=True, fast_validation=True, plan_sha=sha(root / "plan.json"))
    client = Mock()
    client.command.return_value = TRACE

    def run():
        return dr.terminal(arm, job, row, client=client)

    def train():
        row["stime"] = "Tue Dec 22 23:00:00 2026"
        write(f / "request.json", req)
        owner = dict(id=job["id"], request_sha=sha(f / "request.json"))
        write(f / "grant.json", dict(owner, start=step))
        write(f / "owner.json", owner)
        write(f / "result.json", dict(status="RUNNING", identity=arm))

    def phase(*events):
        write(f / "phase_events.jsonl", "".join(json.dumps(e)+"\n" for e in events))

    def outcome(rc=1, signals=(15,)):
        write(f / "outcome.json", dict(id=job["id"], result_sha=sha(f / "result.json"),
                                      utc="2026-12-22T14:39:53+00:00", rc=rc, signals=list(signals)))
    return SimpleNamespace(**locals())


def test_interruption_before_and_after_grant(attempt):
    r = attempt
    assert r.run() == "EXTERNAL_ROOT"
    r.row["Exit_status"] = 265
    assert r.run() == "EXTERNAL_ROOT"
    r.train()
    assert r.run() == "EXTERNAL_ROOT"
    r.row.update(Exit_status=-29, comment="Job run at Wed and exceeded resource walltime")
    assert r.run() == "EXTERNAL_WALLTIME"
    r.client.command.assert_not_called()


def test_queued_deletion_needs_root_attribution(attempt):
    r = attempt
    del r.row["Exit_status"]
    r.row["comment"] = "Not Running: queue full"
    assert r.run() == "EXTERNAL_ROOT"
    r.client.command.assert_called_once_with(["tracejob", "-n", "2", r.job["id"]])
    for trace in ["", TRACE.replace("root@", "user@"), TRACE.replace("1.pbs1", "2.pbs1"), 2 * TRACE]:
        r.client.command.return_value = trace
        assert r.run().startswith("BLOCKED:")
    r.client.command.return_value = TRACE
    r.row.update(comment="terminated by user@login3")
    assert r.run().startswith("BLOCKED:")


@pytest.mark.parametrize("wall", [True, False])
def test_driver_ray_bridge(attempt, wall):
    r = attempt
    r.train()
    if wall:
        r.row.update(Exit_status=-29, comment="exceeded resource walltime")
    vh = dr.hand.vh
    details = dict(schema=vh.EXIT_SCHEMA, type="SystemExit", code=1, ray_terminate_msg=vh.RAY_DRIVER_SIGTERM)
    trace = ("Traceback (most recent call last):\nCoreWorker.get_objects\n"
             "check_status raise_sys_exit_with_custom_error_message\nSystemExit: 1")
    write(r.f / "result.json", dict(identity=r.arm, status="FAIL", exit_details=details, traceback=trace, error="1"))
    r.phase(dict(event="ERROR", error_type="SystemExit", error="1"))
    r.outcome()
    assert r.run() == ("EXTERNAL_WALLTIME" if wall else "EXTERNAL_ROOT")
    write(r.f / "result.json", dict(read(r.f / "result.json"), traceback="SystemExit: 1"))
    r.outcome()
    assert r.run().startswith("BLOCKED:")


@pytest.mark.parametrize("case", ["foreign", "code", "queue", "name", "owner", "script", "nodes", "state",
                                  "worker", "gpu", "outcome", "error", "identity", "signal", "exit", "phase", "step"])
def test_unsafe_or_conflicting_failure(attempt, case):
    r = attempt
    if case == "step":
        r.req["start"] = 11
    r.train()
    if case == "foreign":
        r.row.update(comment="terminated by user@login4")
    if case == "code":
        r.row.update(Exit_status=1)
    if case == "queue":
        r.row.update(queue="rt_HF")
    if case == "name":
        r.row.update(Job_Name="0390_di_b3")
    if case == "owner":
        r.row.update(Job_Owner="other@login1")
    if case == "script":
        write(r.script, "foreign")
    if case == "nodes":
        r.row.update(Resource_List=dict(nodect=3))
    if case == "state":
        r.row.update(job_state="R")
    if case == "worker":
        write(r.f / "worker_error.json", {})
    if case == "gpu":
        write(r.f / "cuda_runtime_1.json", dict(status="FAIL"))
    if case == "outcome":
        r.outcome(rc=1, signals=[])
    if case == "error":
        write(r.f / "result.json", dict(identity=r.arm, status="FAIL", error="CUDA out of memory"))
    if case == "identity":
        write(r.f / "result.json", dict(status="RUNNING", identity="foreign"))
    if case == "signal":
        r.outcome(signals=[2])
    if case == "exit":
        r.phase(dict(event="ERROR", error_type="SystemExit", error="1"))
    if case == "phase":
        r.phase(dict(event="ERROR", error_type="RuntimeError", error="bad gradient"))
    assert r.run().startswith("BLOCKED:")


@pytest.mark.parametrize("stage", ["validation_generation", "student_generation"])
def test_post_admin_ray_rpc_needs_ordering_and_no_other_errors(attempt, stage):
    r = attempt
    r.train()
    r.outcome()
    sync = dict(event="FINISH", stage="student_weight_sync", step=r.step)
    start = dict(event="START", stage=stage, utc="2026-12-22T14:35:20+00:00")
    error = dict(event="ERROR", stage=stage, utc="2026-12-22T14:39:52+00:00",
                 error_type="RayTaskError(ActorUnavailableError)", error=ERROR)
    r.phase(sync, start, error)
    write(r.f / "pbs.log", "")
    assert r.run() == "EXTERNAL_ROOT"
    r.phase(sync, start, dict(error, utc="2026-12-22T14:39:48+00:00"))
    assert r.run().startswith("BLOCKED:")
    r.phase(sync, start, error)
    write(r.f / "pbs.log", "CUDA error: device-side assert")
    assert r.run().startswith("BLOCKED:")


def test_accept_only_complete_receipts(attempt, monkeypatch):
    r = attempt
    r.train()
    r.row.update(Exit_status=0, comment="Job run at Tue")
    write(r.f / "result.json", dict(identity=r.arm, status="PASS", step=200))
    r.outcome(rc=0, signals=[])
    assert r.run().startswith("BLOCKED:")
    proof = Mock()
    monkeypatch.setattr(dr.receipts, "verify_pass", proof)
    assert r.run() == "PASS"
    proof.assert_called_once_with(r.req)


@pytest.mark.parametrize("change", [
    "ok", "foreign", "too_early", "late", "delayed", "reserved", "deletion",
    "status", "comment", "accounting", "signal", "phase", "worker", "cuda",
])
def test_spot_rpc_at_walltime_requires_clean_attributed_exit(tmp_path, change):
    jid = "3306513.pbs1"
    job = dict(id=jid, queue="spot", optimized_dual=True)
    row = dict(stime="Sat Dec 26 02:03:15 2026", job_state="F", Exit_status=-29, queue="rt_HF",
               Resource_List={"walltime": "24:00:00"}, resources_used={"walltime": "24:01:49"},
               comment="Job run and exceeded resource walltime")
    client = Mock()
    client.command.return_value = ("Job: " + jid + "\n12/27/2026 02:05:30 S Exit_status=-29 "
                                   "resources_used.walltime=24:01:49\n")
    err = dict(stage="student_generation", event="ERROR", utc="2026-12-26T17:04:36+00:00",
               error=ERROR, error_type="RayTaskError(ActorUnavailableError)")
    events = [dict(stage="student_weight_sync", event="FINISH", step=145),
              dict(stage="student_generation", event="START", utc="2026-12-26T16:56:19+00:00"), err]
    outcome = dict(rc=1, id=jid, signals=[15], utc="2026-12-26T17:04:38+00:00")
    write(tmp_path / "pbs.log", "CUDA error" if change == "cuda" else "")
    if change == "foreign":
        client.command.return_value = client.command.return_value.replace(jid, "other.pbs1")
    if change == "too_early":
        outcome["utc"] = err["utc"] = "2026-12-26T17:03:10+00:00"
    if change == "late":
        outcome["utc"] = err["utc"] = "2026-12-26T17:09:10+00:00"
    if change == "delayed":
        outcome["utc"] = "2026-12-26T17:05:10+00:00"
    if change == "reserved":
        job.update(optimized_dual=False, queue="reserved")
    if change == "deletion":
        client.command.return_value += TRACE
    if change == "status":
        row.update(Exit_status=271)
    if change == "comment":
        row.update(comment="unconfirmed")
    if change == "accounting":
        row["resources_used"]["walltime"] = "23:59:59"
    if change == "signal":
        outcome["signals"] = []
    if change == "phase":
        err["stage"] = "student_update"
    if change == "worker":
        err["error"] += "\nTraceback"
    def verify():
        dr._rpc_after_kill(job, row, tmp_path, {"start": 145}, events,
                           outcome, {"status": "RUNNING"}, client)
    if change == "ok":
        verify()
    else:
        with pytest.raises(pbs.Unknown if change in {"reserved","status"} else ValueError):
            verify()


@pytest.mark.parametrize("case", ["recovered", "missing", "late", "fatal", "unverified", "sync"])
def test_optimized_spot_allocation_warning_needs_all_rank_proof(tmp_path, case):
    warning = ("(RewardWorker pid=602578, ip=10.0.80.21) [rank5]:[W1226 17:53:19.680525483 "
               "CUDACachingAllocator.cpp:3933] memory allocation failed with OOM on device 0 "
               "while trying to allocate 1855979520 bytes (free: 218300416, total: 150101688320). "
               "[repeated 2x across cluster]\n")
    if case == "fatal":
        warning += "torch.OutOfMemoryError: CUDA out of memory\n"
    if case == "late":
        warning = warning.replace("17:53", "17:58")
    write(tmp_path / "pbs.log", warning)
    write(tmp_path / "sync_124.json", dict(at_utc="2026-12-26T08:40:00+00:00"))
    shared = dict(identity="b", step=125)
    write(tmp_path / "sync_125.json", dict(**shared, status="FAIL" if case == "sync" else "PASS",
                                          replicas=4, at_utc="2026-12-26T08:56:00+00:00"))
    metrics = dict(scale_transport_verified=int(case != "unverified"), scale_weight_step=124,
                   scale_reward_world=8, scale_reward_bytes=8000)
    write(tmp_path / "update_125.json", dict(**shared, direct=dict(status="PASS", metrics=metrics),
            verifier=dict(status="PASS"), optimizer_updates_per_rollout_batch=1, at_utc="2026-12-26T08:55:00+00:00"))
    workers = [dict(rank=i, step=125, reward_bytes=1000, optimizer_steps=0,
                    scheduler_steps=0, timings=[{}]*4) for i in range(8)]
    if case == "missing":
        workers.pop(5)
    write(tmp_path / "shared_reward_125.json", dict(**shared, workers=workers))
    if case == "recovered":
        dr._check_spot_log(tmp_path, dict(start=124, identity="b"), 125)
    else:
        with pytest.raises(ValueError):
            dr._check_spot_log(tmp_path, dict(start=124, identity="b"), 125)
