"""Reserved -> SPOT retirement must preserve the queued SPOT ticket and training boundary."""
from contextlib import ExitStack
from datetime import timedelta
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from d3_mopd import pbs
from d3_mopd.pbs import read, sha, stamp, write
from direct_verl import priority_handoff as ph, val_handoff as vh


@pytest.fixture
def run(tmp_path, monkeypatch, request):
    arm = getattr(request, "param", "a")
    root = tmp_path.resolve() / (vh.THREE_PREFIX + vh.SOURCE) / arm
    state = tmp_path.resolve() / "fast_validation_base" / arm
    write(state.parent / "admission.json", {})
    write(
        root.parent / "STOP",
        dict(replacement=str(state.parent), approval_sha=sha(state.parent / "admission.json")),
    )
    write(root / "plan.json", dict(identity=arm, arm=arm))
    jobs = []
    for i, queue in enumerate(("reserved", "spot"), 1):
        folder = root / "attempts" / (str(i) * 32)
        write(folder / "stage.pbs", queue)
        info = dict(
            folder=str(folder),
            name=f"0390_di_{arm}3" + ("r" if i == 1 else ""),
            queue=queue,
            revision="f" * 40,
            script_sha=sha(folder / "stage.pbs"),
        )
        write(folder / "intent.json", dict(job=info, **stamp()))
        jobs.append(dict(info, id=f"{i}.pbs1"))
        write(folder / "submitted.json", dict(id=jobs[-1]["id"]))
        write(folder / "boot.json", dict(id=jobs[-1]["id"], host="h", pid=i, **stamp()))
        write(folder / "standby.json", read(folder / "boot.json"))
    old, new = jobs
    f, target = (Path(j["folder"]) for j in jobs)
    req = dict(
        root=str(root),
        folder=str(f),
        nodes=3,
        arm=arm,
        queue="reserved",
        identity=arm,
        stage="train",
        revision=old["revision"],
        start=20,
        limit=200,
        fast_validation=True,
        plan_sha=sha(root / "plan.json"),
        job_name=old["name"],
    )
    calls, locks = [], ExitStack()
    rows = {j["id"]: dict(job_state="R") for j in jobs}
    client = SimpleNamespace(observe=lambda j: dict(rows[j["id"]]), command=calls.append)
    monkeypatch.setattr(ph.receipts, "latest", lambda root, req: 20)

    def grant():
        write(f / "request.json", req)
        write(f / "grant.json", dict(id=old["id"], start=20, request_sha=sha(f / "request.json")))

    def progress(step=21, phase="student_generation"):
        events = [dict(stage="student_weight_sync", event="FINISH", step=i) for i in range(20, step + 1)]
        events.append(dict(stage=phase, event="START", **stamp()))
        write(f / "phase_events.jsonl", "".join(json.dumps(e) + "\n" for e in events))
        write(f / f"sync_{step}.json", dict(status="PASS", step=step, identity=arm, replicas=6))
        val = step // 10 * 10
        write(
            root / "validation" / f"step_{val}.json",
            dict(step=val, identity=arm, arm="direct_" + arm, status="PASS", split="validation"),
        )
        monkeypatch.setattr(ph.receipts, "latest", lambda root, req: step // 5 * 5)

    def train():
        grant()
        for name in ("guardian/writer.lock", "writer.lock"):
            locks.enter_context(pbs.lock(root / name))
        write(f / "owner.json", dict(id=old["id"], request_sha=sha(f / "request.json"), pid=1, host="h"))
        write(f / "worker_heartbeat.json", dict(pid=1, host="h", **stamp()))
        write(f / "result.json", dict(status="RUNNING", identity=arm))
        progress()

    def end(user=pbs.ACCOUNT):
        rows[old["id"]].update(
            job_state="F",
            Exit_status=271,
            comment=f"Job run at Mon on (h001) and terminated by {user}@login5",
        )

    def advance(successor=new):
        return ph.advance(root, client, old, successor, state)

    path = ph.retirement_path(state, old)
    with locks:
        yield SimpleNamespace(**locals())


@pytest.mark.parametrize("run", ["a", "b"], indirect=True)
def test_save_then_retire_once_and_reconcile_even_if_spot_ended(run):
    run.train()
    for step in (23, 24):
        run.progress(step)
        assert run.advance()["reason"] == "near_checkpoint"
        assert not run.calls and not run.path.exists()
    run.progress(25)
    assert run.advance()["reason"] == "retirement_requested"
    assert read(run.path)["checkpoint"] == 25
    assert not (run.f / "revoked.json").exists()
    assert run.advance()["decision"] == "WAIT"
    run.end()
    assert run.advance(None)["reason"] == "source_writer_releasing"
    run.locks.close()
    result = run.advance(None)
    assert (result["decision"], result["checkpoint"], result["reason"]) == ("READY", 25, "retired_for_spot")
    assert run.calls == [["qdel", run.old["id"]]]


@pytest.mark.parametrize("state", ["Q", "H", "R"])
def test_ungranted_standby(run, state):
    run.rows[run.old["id"]]["job_state"] = state
    assert run.advance()["reason"] == "retirement_requested"
    assert read(run.f / "revoked.json")["id"] == run.old["id"]
    assert not (run.target / "revoked.json").exists()
    assert run.advance()["decision"] == "WAIT"
    run.rows[run.old["id"]] = dict(job_state="F")
    assert run.advance(None)["reason"] == "reserved_standby_withdrawn"
    assert run.calls == [["qdel", run.old["id"]]]


@pytest.mark.parametrize(
    "phase",
    [
        "checkpoint_save",
        "student_update",
        "validation_generation",
        "validation_scoring",
        "student_weight_sync",
        "teacher_scoring",
    ],
)
def test_protected_phases(run, phase):
    run.train()
    run.progress(20, phase)
    assert run.advance()["decision"] == "WAIT" and not run.calls


def test_granted_initialization_and_admin_kill(run):
    run.grant()
    assert run.advance()["decision"] == "WAIT" and not run.calls
    run.end("root")
    assert run.advance(None)["reason"] == "EXTERNAL_ROOT"


@pytest.mark.parametrize("busy", [False, True])
@pytest.mark.parametrize(
    "unsafe",
    [
        "stale",
        "queued",
        "wrong_pid",
        "changed_script",
        "no_boot",
        "revoked",
        "wrong_id",
        "granted",
        "stop",
        "source_error",
        "changed",
    ],
)
def test_no_retirement_if_unsafe(run, unsafe, busy):
    if busy:
        run.train()
    beat = read(run.target / "standby.json")
    if unsafe == "stale":
        write(run.target / "standby.json", dict(beat, utc=(pbs.now() - timedelta(minutes=10)).isoformat()))
    if unsafe == "queued":
        run.rows[run.new["id"]]["job_state"] = "Q"
    if unsafe == "wrong_pid":
        write(run.target / "standby.json", dict(beat, pid=4))
    if unsafe == "changed_script":
        write(run.f / "stage.pbs", "unrelated")
    if unsafe == "no_boot":
        (run.target / "boot.json").unlink()
    if unsafe == "revoked":
        write(run.target / "revoked.json", {})
    if unsafe == "wrong_id":
        write(run.target / "submitted.json", dict(id=run.old["id"]))
    if unsafe == "granted":
        write(run.target / "grant.json", {})
    if unsafe == "stop":
        write(run.state / "STOP", "halt")
    if unsafe == "source_error":
        write(run.f / "worker_error.json", {})
    if unsafe == "changed":

        def changed(job):
            if job == run.new:
                if busy:
                    run.progress(21, "student_update")
                else:
                    run.grant()
            return run.rows[job["id"]]

        run.client.observe = changed
    assert run.advance()["decision"] != "READY" and not run.calls and not run.path.exists()


@pytest.mark.parametrize("user", [pbs.ACCOUNT, "root"])
def test_terminal_attribution_without_intent(run, user):
    run.train()
    run.locks.close()
    run.end(user)
    result = run.advance()
    assert result["decision"] == ("READY" if user == "root" else "BLOCKED")
    if user == "root":
        assert result["reason"] == "EXTERNAL_ROOT"


def test_qdel_timeout_is_not_repeated(run):
    run.train()

    def ambiguous(argv):
        assert run.path.exists()
        run.calls.append(argv)
        raise pbs.Unknown("timeout")

    run.client.command = ambiguous
    assert run.advance()["decision"] == "WAIT"
    assert run.advance()["reason"] == "retirement_pending_terminal"
    run.end("root")
    run.locks.close()
    assert run.advance(None)["reason"] == "EXTERNAL_ROOT"
    assert run.calls == [["qdel", run.old["id"]]]


@pytest.mark.parametrize(
    "failure", ["bridge", "direct", "unverified_exit", "oom", "other_user", "gpu", "conflict"]
)
def test_explicit_retirement_reconciles_only_matching_signals(run, failure):
    run.train()
    assert run.advance()["reason"] == "retirement_requested"
    run.end("other" if failure == "other_user" else pbs.ACCOUNT)
    run.locks.close()
    if failure == "gpu":
        write(run.f / "gpu_node_2.json", dict(status="FAIL", error="oom"))
    if failure in ("direct", "bridge", "unverified_exit"):
        code = 15 if failure == "direct" else 1
        details = dict(
            schema=vh.EXIT_SCHEMA,
            type="SystemExit",
            code=code,
            ray_terminate_msg=None if code == 15 else vh.RAY_DRIVER_SIGTERM,
        )
        trace = (
            "in sigterm_handler\nsys.exit(signum)"
            if code == 15
            else "CoreWorker.get_objects\ncheck_status raise_sys_exit_with_custom_error_message"
        )
        if failure != "unverified_exit":
            write(
                run.f / "result.json",
                dict(
                    status="FAIL",
                    identity=run.arm,
                    error=str(code),
                    exit_details=details,
                    traceback=f"Traceback (most recent call last):\n{trace}\nSystemExit: {code}",
                ),
            )
        with (run.f / "phase_events.jsonl").open("a") as out:
            out.write(
                json.dumps(
                    dict(
                        stage="student_generation", event="ERROR", error_type="SystemExit", error=str(code)
                    )
                )
                + "\n"
            )
    if failure == "oom":
        with (run.f / "phase_events.jsonl").open("a") as out:
            out.write(json.dumps(dict(stage="student_generation", event="ERROR", error="OOM")) + "\n")
    if failure == "conflict":
        write(run.path, dict(read(run.path), checkpoint=25))
    assert run.advance()["decision"] == ("READY" if failure in ("direct", "bridge") else "BLOCKED")
