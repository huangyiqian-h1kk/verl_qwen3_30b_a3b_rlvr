"""Early return from Reserved never qualifies a stage or grants concurrent writers."""
import json
import os
from pathlib import Path
import signal
import subprocess
from unittest.mock import Mock

import pytest

from d3_mopd import pbs
from d3_mopd.pbs import read, write
from d4_mopd.job_exit import RAY_DRIVER_SIGTERM
from d4_mopd.job_exit_v2 import EXIT_SCHEMA
from direct_verl import control_worker as worker, receipts
from test_three_binding import imported  # noqa: F401
from test_three_legacy import prior  # noqa: F401
from test_three_race import SPOT, RESERVED, boot, finish, policy, race, start_reserved, tick  # noqa: F401


def setup(race, monkeypatch, train=False):
    g = race.g
    policy(g, handover="adaptive")
    job = start_reserved(race)
    if train:
        for step in (4, 8):
            finish(g, step)
            tick(g)
            job = boot(g, RESERVED)
            tick(g)
    target = boot(g, SPOT)
    req = g.request(tick(g))
    job = g.load()["job"]
    folder = Path(job["folder"])
    monkeypatch.setenv("PBS_JOBID", job["id"])
    write(folder/"owner.json", dict(id=job["id"], request_sha=job["request_sha"], pid=os.getpid()))
    return g, job, Path(target["folder"]), req, folder


def rollout(req, completed, phase="student_generation"):
    root, folder = Path(req["root"]), Path(req["folder"])
    write(folder/"result.json", dict(status="RUNNING", identity=req["identity"]))
    write(root/f"validation/step_{completed//10*10}.json", dict(status="PASS", identity=req["identity"],
          arm="direct_"+req["arm"], step=completed//10*10, split="validation"))
    events = []
    for i in range(req["start"], completed+1):
        events.append(dict(stage="student_weight_sync", step=i, event="FINISH"))
        write(folder/f"sync_{i}.json", dict(step=i, identity=req["identity"], replicas=6, status="PASS"))
    events.append(dict(stage=phase, event="START"))
    write(folder/"phase_events.jsonl", "".join(json.dumps(e)+"\n" for e in events))


def test_yield_before_mpi_keeps_zero_and_waits_for_lease(race, monkeypatch):
    g, job, target, req, folder = setup(race, monkeypatch)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected MPI"))
    with pbs.lock(g.directory/"writer.lock") as lease:
        assert worker.run_mpi(folder, req, lease, g.client) == 0
        assert not (folder/"result.json").exists()
        assert tick(g)["job"]["id"] == job["id"]
        g.client.rows[job["id"]].update(job_state="F", Exit_status=0)
        assert "error" in g.tick()
        assert not (target/"request.json").exists()
    s = tick(g)
    assert s["last_terminal"]["reason"] == "HANDOFF" and not s["passed"]
    resumed = g.request(s)
    assert (resumed["stage"], resumed["start"], resumed["queue"]) == ("qualify4", 0, "spot")


@pytest.mark.parametrize("issue", ["missing", "withdrawn", "old", "changed", "stale", "queued",
                                    "validation", "sync", "save", "incomplete", "near", "one", "policy"])
def test_no_signal_without_live_spot_and_safe_progress(race, monkeypatch, issue):
    g, _, target, req, folder = setup(race, monkeypatch)
    phase = dict(validation="validation_generation", sync="student_weight_sync", save="checkpoint_save")
    rollout(req, dict(near=2, one=3).get(issue, 1), phase.get(issue, "student_generation"))
    if issue == "missing":
        (g.root/"validation/step_0.json").unlink()
    if issue == "withdrawn":
        write(target/"revoked.json", {})
    if issue == "old":
        write(folder/"early_handoff.json", dict(identity="wrong"))
    if issue == "changed":
        write(target/"slot.json", {})
    if issue == "stale":
        write(target/"standby.json", dict(read(target/"standby.json"), utc="2001-01-01T00:00:00+00:00"))
    if issue == "queued":
        s = g.load()
        s["slots"][SPOT]["pbs"] = "Q"
        g.save(s)
    if issue == "incomplete":
        (g.root/"checkpoints/global_step_4").mkdir(parents=True)
    if issue == "policy":
        policy(g, handover="boundary")
    monkeypatch.setattr(os, "kill", lambda *a: pytest.fail("unexpected signal"))
    assert not worker._early_yield(folder, req, Mock(pid=1234, poll=lambda: None))
    assert not (folder/"yield_intent.json").exists()


@pytest.mark.parametrize("status", ["signal", "ray", "failure", "drift", "unknown", "phase_failure"])
def test_bound_mpi_signal_and_same_stage_restart(race, monkeypatch, status):
    g, job, target, req, folder = setup(race, monkeypatch, train=True)
    # Train from 8. At step 10 the save and its validation are already durable.
    monkeypatch.setattr(receipts, "latest", lambda *a: 10)
    g.runtime.latest.return_value = 10
    rollout(req, 10)
    child = Mock(pid=1245, returncode=None)
    child.poll.side_effect = lambda: child.returncode
    child.wait.side_effect = [subprocess.TimeoutExpired("mpirun", 30), 143]
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: child)
    def terminate(pid, sig):
        assert (pid, sig) == (1245, signal.SIGTERM)
        assert read(folder/"yield_intent.json")["checkpoint"] == 10
        child.returncode = 143
        if status == "phase_failure":
            with (folder/"phase_events.jsonl").open("a") as f:
                f.write(json.dumps(dict(event="ERROR", stage="student_generation", error_type="OutOfMemoryError"))+"\n")
        if status in ("ray", "failure", "unknown"):
            result = dict(identity=req["identity"], status="FAIL", error="1",
                    exit_details=dict(schema=EXIT_SCHEMA, code=1, type="SystemExit",
                                      ray_terminate_msg=RAY_DRIVER_SIGTERM),
                    traceback="Traceback (most recent call last):\nCoreWorker.get_objects\n"
                    "check_status raise_sys_exit_with_custom_error_message\nSystemExit: 1")
            if status == "failure":
                result["error"] = "OOM"
            if status == "unknown":
                result["exit_details"]["ray_terminate_msg"] = None
            write(folder/"result.json", result)
    monkeypatch.setattr(os, "kill", terminate)
    with pbs.lock(g.directory/"writer.lock") as lease:
        assert worker.run_mpi(folder, req, lease, g.client) == 143
    if status == "drift":
        write(folder/"yield_intent.json", {})
    g.client.rows[job["id"]].update(job_state="F", Exit_status=143)
    s = tick(g)
    if status in ("ray", "signal"):
        assert s["last_terminal"]["reason"] == "HANDOFF"
        resumed = g.request(s)
        assert (resumed["stage"], resumed["start"], resumed["queue"]) == ("train", 10, "spot")
        assert "train" not in s["passed"]
    else:
        assert s["status"] == "BLOCKED"
        assert not (target/"request.json").exists()


@pytest.mark.parametrize("step,allow", [(8, False), (9, False), (10, True), (11, True),
                                         (12, True), (13, False), (14, False)])
def test_5n_distance_and_completed_validation(tmp_path, monkeypatch, step, allow):
    folder = tmp_path/"attempts/own"
    req = dict(root=str(tmp_path), folder=str(folder), start=8, limit=200, identity="i", arm="a", stage="train")
    monkeypatch.setattr(receipts, "latest", lambda *a: max(8, step//5*5))
    rollout(req, step)
    assert bool(worker._adaptive_progress(folder, req, False)) is allow
    (tmp_path/f"validation/step_{step//10*10}.json").unlink()
    assert not worker._adaptive_progress(folder, req, False)
