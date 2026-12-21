from contextlib import ExitStack
from datetime import timedelta
import json
from types import SimpleNamespace

import pytest

from d3_mopd import pbs
from d3_mopd.pbs import read, sha, write
from d4_mopd.job_exit import RAY_DRIVER_SIGTERM
from d4_mopd.job_exit_v2 import EXIT_SCHEMA
from direct_verl import val_handoff as vh


@pytest.fixture
def run(tmp_path, monkeypatch):
    root = tmp_path.resolve() / (vh.THREE_PREFIX + vh.SOURCE) / "b"
    state = tmp_path / "operator"
    write(root.parent / "STOP", "handoff")
    write(root / "plan.json", dict(identity="b"))
    jobs = []
    for i in (1, 2):
        folder = root / "attempts" / str(i)
        jobs.append(dict(id=f"{i}.pbs1", folder=str(folder), name="0390_di_b3", queue="spot"))
        write(folder / "submitted.json", dict(id=jobs[-1]["id"]))
        write(folder / "stage.pbs", "script")
    old, new = jobs
    f, target = root / "attempts/1", root / "attempts/2"
    req = dict(root=str(root), folder=str(f), nodes=3, queue="spot", arm="b", start=8, limit=200,
               identity="b", job_name=old["name"], stage="train", revision=vh.SOURCE,
               plan_sha=sha(root / "plan.json"))
    write(f / "request.json", req)
    write(root / "guardian/state.json", dict(status="OPEN", stage="train", identity="b", checkpoint=8,
          plan_sha=req["plan_sha"], job=dict(old, script_sha=sha(f / "stage.pbs"), request_sha=sha(f / "request.json"))))
    write(f / "owner.json", dict(id=old["id"], request_sha=sha(f / "request.json"), pid=5, host="h"))
    write(f / "worker_heartbeat.json", dict(pid=5, host="h", **pbs.stamp()))
    write(f / "result.json", dict(status="RUNNING", identity="b"))
    write(target / "standby.json", dict(id=new["id"], **pbs.stamp()))
    calls = []
    rows = {j["id"]: dict(job_state="R") for j in jobs}
    client = SimpleNamespace(observe=lambda j: rows[j["id"]], command=calls.append)
    locks = ExitStack()
    for name in ("guardian/writer.lock", "writer.lock"):
        locks.enter_context(pbs.lock(root / name))
    def progress(step, phase="student_generation"):
        events = [dict(stage="student_weight_sync", event="FINISH", step=i) for i in range(8, step+1)]
        events.append(dict(stage=phase, event="START", **pbs.stamp()))
        write(f / "phase_events.jsonl", "".join(json.dumps(e) + "\n" for e in events))
        write(f / f"sync_{step}.json", dict(status="PASS", step=step, identity="b", replicas=6))
        val = step // 10 * 10
        write(root / "validation" / f"step_{val}.json",
              dict(step=val, identity="b", arm="direct_b", status="PASS", split="validation"))
        monkeypatch.setattr(vh.receipts, "latest", lambda root, req: step//5*5)
    progress(21)
    def advance():
        return vh.advance(root, client, old, new, state)
    def end(user=pbs.ACCOUNT):
        rows[old["id"]].update(job_state="F", Exit_status=271,
                               comment=f"Job run at Mon on (h001) and terminated by {user}@login5")
    with locks:
        yield SimpleNamespace(**locals())


def test_wait_for_two_steps_then_save_and_once_only(run):
    for step in (23, 24):
        run.progress(step)
        assert run.advance()["reason"] == "near_checkpoint"
    run.progress(25)
    assert run.advance()["reason"] == "retirement_requested"
    assert run.advance()["decision"] == "WAIT"
    assert run.calls == [["qdel", "1.pbs1"]]
    run.end()
    assert run.advance()["decision"] == "WAIT"
    run.locks.close()
    result = run.advance()
    assert result["decision"] == "READY" and result["checkpoint"] == 25


@pytest.mark.parametrize("phase", ["checkpoint_save", "student_update", "validation_generation",
                                   "student_weight_sync", "teacher_scoring"])
def test_protected_phases(run, phase):
    run.progress(20, phase)
    assert run.advance()["decision"] == "WAIT" and not run.calls


@pytest.mark.parametrize("failure", ["stale", "queue", "id", "withdrawn", "changed",
                                     "bad_source", "no_stop", "guard", "partial"])
def test_no_retirement_if_unsafe(run, failure):
    if failure == "stale":
        write(run.target / "standby.json", dict(id=run.new["id"], utc=(pbs.now()-timedelta(minutes=10)).isoformat()))
    if failure == "queue":
        run.rows[run.new["id"]]["job_state"] = "Q"
    if failure == "id":
        write(run.target / "standby.json", dict(id=run.old["id"], **pbs.stamp()))
    if failure == "withdrawn":
        write(run.target / "revoked.json", {})
    if failure == "changed":
        def changed(job):
            if job == run.new:
                run.progress(22, "student_update")
            return run.rows[job["id"]]
        run.client.observe = changed
    if failure == "bad_source":
        write(run.f / "stage.pbs", "changed")
    if failure == "no_stop":
        (run.root.parent / "STOP").unlink()
    if failure == "guard":
        run.locks.enter_context(pbs.lock(run.root / "guardian/run.lock"))
    if failure == "partial":
        write(run.root / "checkpoints/global_step_25/data.pt", "partial")
    assert run.advance()["decision"] != "READY" and not run.calls


@pytest.mark.parametrize("failure", ["oom", "other_user", "phase_error", "gpu", "missing_intent",
                                      "ray_sigterm", "external", "walltime"])
def test_terminals(run, failure):
    if failure not in ("external", "missing_intent", "walltime"):
        assert run.advance()["reason"] == "retirement_requested"
    run.end(dict(external="root", other_user="other").get(failure, pbs.ACCOUNT))
    run.locks.close()
    if failure == "walltime":
        run.rows[run.old["id"]].update(Exit_status=-29, comment="exceeded resource walltime")
    if failure == "gpu":
        write(run.f / "gpu_node_2.json", dict(status="FAIL", error="oom"))
    if failure == "phase_error":
        with (run.f / "phase_events.jsonl").open("a") as output:
            output.write(json.dumps(dict(stage="student_generation", event="ERROR", error="oom"))+"\n")
    if failure in ("oom", "ray_sigterm"):
        write(run.f / "result.json", dict(status="FAIL", identity="b", error="1" if failure == "ray_sigterm" else "OOM",
              exit_details=dict(schema=EXIT_SCHEMA, type="SystemExit", code=1, ray_terminate_msg=RAY_DRIVER_SIGTERM),
              traceback="Traceback (most recent call last):\nCoreWorker.get_objects\n"
                        "check_status raise_sys_exit_with_custom_error_message\nSystemExit: 1"))
    assert run.advance()["decision"] == ("READY" if failure in ("ray_sigterm", "external", "walltime") else "BLOCKED")


@pytest.mark.parametrize("block", [None, "last_batch", "dump", "selection", "attempt", "sync", "checkpoint"])
def test_unfinished_validation_handoff(run, block, monkeypatch):
    run.progress(30, "validation_generation")
    (run.root / "validation/step_30.json").unlink()
    phases = run.f / "phase_events.jsonl"
    if block == "last_batch":
        write(phases, phases.read_text() + (phases.read_text().splitlines()[-1]+"\n")*127)
    if block == "dump":
        write(run.f / "validation_generations/30.jsonl", "result")
    if block == "selection":
        write(run.root / "best_validation.json", dict(step=30))
    if block == "attempt":
        write(run.f / "validation_30.json", dict(step=30))
    if block == "sync":
        (run.f / "sync_30.json").unlink()
    if block == "checkpoint":
        monkeypatch.setattr(vh.receipts, "latest", lambda root, req: 25)
    reply = run.advance()
    if block:
        assert reply["decision"] != "READY" and not run.calls
    else:
        assert reply["pending_validation"] == 30 and reply["batch"] == 1
        assert run.calls == [["qdel", "1.pbs1"]]


@pytest.mark.parametrize("verified", [True, False])
def test_systemexit_1_only_with_bound_ray_sigterm(run, verified):
    run.progress(30, "validation_generation")
    (run.root / "validation/step_30.json").unlink()
    run.advance()
    with (run.f / "phase_events.jsonl").open("a") as out:
        out.write(json.dumps(dict(stage="validation_generation", event="ERROR", error_type="SystemExit", error="1"))+"\n")
    if verified:
        write(run.f / "result.json", dict(status="FAIL", identity="b", error="1",
              exit_details=dict(schema=EXIT_SCHEMA, type="SystemExit", code=1, ray_terminate_msg=RAY_DRIVER_SIGTERM),
              traceback="Traceback (most recent call last):\nCoreWorker.get_objects\n"
                        "check_status raise_sys_exit_with_custom_error_message\nSystemExit: 1"))
    run.end()
    run.locks.close()
    assert run.advance()["decision"] == ("READY" if verified else "BLOCKED")


def test_unknown_qdel_is_not_reissued(run):
    def timeout(command):
        run.calls.append(command)
        raise pbs.Unknown("timeout")
    run.client.command = timeout
    assert run.advance()["decision"] == "WAIT"
    assert run.advance()["decision"] == "WAIT"
    assert run.calls == [["qdel", "1.pbs1"]]
    run.end()
    run.locks.close()
    assert run.advance()["decision"] == "READY"


def test_validation_nearly_finished_reuses_work(run):
    run.progress(30, "validation_generation")
    (run.root / "validation/step_30.json").unlink()
    with (run.f / "phase_events.jsonl").open("a") as out:
        for _ in range(121):
            out.write(json.dumps(dict(stage="validation_generation", event="START", **pbs.stamp())) + "\n")
    reply = vh.advance(run.root, run.client, run.old, run.new, run.state,
                       timing={"old_seconds": 6400, "new_seconds": 800})
    assert reply["reason"] == "near_validation_completion"
    assert not run.calls
