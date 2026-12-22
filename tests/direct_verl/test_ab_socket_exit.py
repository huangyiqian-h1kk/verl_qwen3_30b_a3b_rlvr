"""B3275684 pattern with synthetic files and an in-process PBS double."""
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from d3_mopd.pbs import read, write, sha, Unknown, lock
from direct_verl import priority_handoff as hand
from test_priority_handoff import run  # noqa: F401

_api = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/ab_socket_exit.py"))
reconcile = _api["reconcile"]

TRACE = """Job: 1.pbs1
12/22/2026 23:39:49  S    delete job request received
12/22/2026 23:39:49  S    Job sent signal TermJob on delete
12/22/2026 23:39:49  S    Job to be deleted at request of root@login3
"""
ERROR = """\x1b[36mray::PhasedAgentLoopWorker.generate_sequences()\x1b[39m (pid=44890, ip=10.0.0.1)
  File "/opt/verl/workers/rollout/llm_server.py", line 150, in generate
    output: TokenOutput = await server.generate.remote(
ray.exceptions.ActorUnavailableError: The actor 968d29677f168cb79900f75801000000 is unavailable: The actor is temporarily unavailable: RpcError: RPC error: Socket closed rpc_code: 14. The task may or may not have been executed on the actor."""


@pytest.fixture
def blocked(run, monkeypatch):
    r, f, ex = run, run.f, run.state
    r.req["manifest_id"]="base"
    r.train()
    r.locks.close()
    r.rows[r.old["id"]] = dict(job_state="F", Exit_status=271, comment="terminated by root@login3")
    r.rows[r.new["id"]] = dict(job_state="Q")
    for job in r.jobs:
        job["arm"] = r.arm
        write(Path(job["folder"]) / "intent.json", dict(job={k:v for k,v in job.items() if k != "id"}))
    for name in ("boot.json", "standby.json"):
        (r.target / name).unlink()
    write(f / "boot.json", dict(id=r.old["id"], pid=1, host="h", utc="2026-12-22T14:04:41+00:00"))
    write(f / "grant.json", dict(read(f / "grant.json"), approval_sha="approved", revision=r.old["revision"]))
    write(f / "result.json", dict(identity=r.arm, status="RUNNING", at_utc="2026-12-22T14:07:56+00:00"))
    write(f / "outcome.json", dict(id=r.old["id"], rc=1, signals=[15], result_sha=sha(f / "result.json"),
                                   utc="2026-12-22T14:39:53+00:00"))
    write(f / "resume.json", dict(identity=r.arm, step=20, model_optimizer_scheduler_rng_and_loader=True,
                                  checkpoint=str(r.root / "checkpoints/global_step_20")))
    write(f / "curriculum_resume.json", dict(identity=r.arm, step=20, sampler="s"))
    write(f / "sync_20.json", dict(identity=r.arm, step=20, at_utc="2026-12-22T14:35:19+00:00",
                                   status="PASS", replicas=6))
    for i in range(3):
        for kind in ("gpu_node", "cuda_runtime"):
            write(f / f"{kind}_{i}.json", dict(identity="base" if kind=="gpu_node" else r.arm, status="PASS"))
    write(f / "pbs.log", "WARNING:flash_attn.cute (FlashAttention-4) Cause: AttributeError: module "
                         "'cutlass.cute.core' has no attribute 'ThrMma'\n")
    write(f/"pbs.log", (f/"pbs.log").read_text()+'/ray/_private/worker.py:2051: FutureWarning: Tip: In future versions of Ray, Ray will no longer override accelerator visible devices env var if num_gpus=0 or num_gpus=None (default). To enable this behavior and turn off this error message, set RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0\n')
    r.start = dict(stage="validation_generation", event="START", utc="2026-12-22T14:35:20+00:00")
    r.error = dict(stage="validation_generation", event="ERROR", utc="2026-12-22T14:39:52.36+00:00",
                   error_type="RayTaskError(ActorUnavailableError)", error=ERROR)
    r.events = lambda *items: write(f / "phase_events.jsonl", "".join(json.dumps(x)+"\n" for x in items))
    r.events(r.start, r.error)
    conflict = dict(decision="BLOCKED", reason="Conflicting Reserved phase failure", checkpoint=20)
    r.rs = dict(status="BLOCKED", job=r.old, pbs="F", folder=str(f), start=20, handoff=conflict, consecutive=3)
    r.st = dict(status="BLOCKED", job=r.new, pbs="Q", reason=str(conflict), retired=dict(checkpoint=20),
                consecutive=2)
    write(ex / "state.json", r.st)
    write(ex / "reserved.json", r.rs)
    pw = Mock()
    pw.authorized.return_value = pw.original.return_value.allowed.return_value = True
    pw.bound.side_effect = lambda a, job: Path(job["folder"])
    r.pc = SimpleNamespace(BASE=ex.parent, ROOT=r.root.parent, REV=r.old["revision"], APPROVAL="approved",
                           pw=pw, hand=hand, stopped=lambda: False, latest=lambda a: 20, receipts=hand.receipts)
    monkeypatch.setattr(hand.receipts, "boundary", lambda *args: dict(sampler=dict(sha256="s")))
    r.client.command = Mock(return_value=TRACE)
    r.go = lambda: reconcile(r.pc, r.arm, r.client)
    return r


@pytest.mark.parametrize("run", ["a", "b"], indirect=True)
@pytest.mark.parametrize("count", [0, 3, 4])
def test_reconcile_once_and_preserve_spot(blocked, count):
    r = blocked
    write(r.state / "reserved.json", dict(r.rs, consecutive=count))
    assert r.go() is True
    term = read(r.f / "terminal.json")
    assert term["id"] == r.old["id"] and term["reason"] == "EXTERNAL_ROOT"
    assert term["checkpoint"] == term["start"] == 20 and term["exit_status"] == 271
    assert read(r.state / "reserved.json") == dict(status="PAUSED", last=term, consecutive=count+1)
    st = dict(r.st, status="STANDBY")
    st.pop("reason")
    assert read(r.state / "state.json") == st
    assert read(r.state / "socket_reconcile_1.pbs1.json")["error"] == r.error
    assert not (r.target / "grant.json").exists()
    assert not r.go()
    r.client.command.assert_called_once_with(["tracejob", "-n", "1", r.old["id"]])


@pytest.mark.parametrize("case", [
    "code", "owner", "pbs_live", "spot_live", "spot_grant", "wrong_boot", "trace_user", "trace_job",
    "duplicate", "missing_signal", "misordered", "simultaneous", "late", "before_start", "after_exit",
    "app_error", "other_rpc", "wrong_phase", "multiple", "chained", "more_events", "no_signal", "bad_result",
    "retiring", "update", "stale", "worker", "log_error", "rank_failure", "changed", "stopped", "bad_sampler",
    "request", "writer", "guardian", "invalid_slot", "wrong_fence", "other_reason", "terminal",
])
def test_inconclusive_preserves_both_ledgers(blocked, case):
    r, f, client = blocked, blocked.f, blocked.client
    row = r.rows[r.old["id"]]
    def patch(name, **changes):
        write(f / name, dict(read(f / name), **changes))
    if case == "code": row["Exit_status"] = 265
    if case == "owner": row["comment"] = "terminated by other@login3"
    if case == "pbs_live": row["job_state"] = "R"
    if case == "spot_live": r.rows[r.new["id"]]["job_state"] = "R"
    if case == "spot_grant": write(r.target / "grant.json", {})
    if case == "wrong_boot": patch("boot.json", id="77.pbs1")
    if case == "trace_user": client.command.return_value = TRACE.replace("login3", "login7")
    if case == "trace_job": client.command.return_value = TRACE.replace("1.pbs1", "2.pbs1")
    if case == "duplicate": client.command.return_value = TRACE * 2
    if case == "missing_signal": client.command.return_value = TRACE.replace("TermJob", "Unknown")
    if case in ("misordered", "simultaneous", "late", "before_start", "after_exit"):
        at = {"misordered":"14:39:48", "simultaneous":"14:39:49.9", "late":"14:40:10",
              "before_start":"14:39:52", "after_exit":"14:39:54"}[case]
        r.events(r.start, dict(r.error, utc="2026-12-22T"+at+"+00:00"))
        if case == "late": patch("outcome.json", utc="2026-12-22T14:40:12+00:00")
        if case == "before_start":
            r.events(dict(r.start, utc="2026-12-22T14:39:50+00:00"), r.error)
    if case == "app_error": r.events(r.start, dict(r.error, error_type="RuntimeError"))
    if case == "other_rpc": r.events(r.start, dict(r.error, error=ERROR.replace("Socket closed", "Timeout")))
    if case == "wrong_phase": r.events(r.start, dict(r.error, stage="student_generation"))
    if case == "multiple": r.events(r.error, r.start, r.error)
    if case == "chained": r.events(r.start, dict(r.error, error=ERROR.replace("  File", "  ValueError: oops\n  File")))
    if case == "more_events": r.events(r.start, r.error, r.start)
    if case == "no_signal": patch("outcome.json", signals=[])
    if case == "bad_result": patch("result.json", error="OOM")
    if case == "retiring": write(r.path, {})
    if case == "update": write(f / "update_21.json", {})
    if case == "stale": r.pc.latest = lambda a: 25
    if case == "worker": write(f / "worker_error.json", {})
    if case == "log_error": write(f / "pbs.log", "NCCL WARN\n")
    if case == "rank_failure": patch("gpu_node_2.json", status="FAIL")
    if case == "changed":
        client.command.side_effect = lambda args: (patch("result.json", error="OOM"), TRACE)[1]
    if case == "stopped": r.pc.stopped = lambda: True
    if case == "bad_sampler": patch("curriculum_resume.json", sampler="wrong")
    if case == "request": patch("request.json", start=25)
    if case == "writer": r.locks.enter_context(lock(r.root / "writer.lock"))
    if case == "guardian": r.locks.enter_context(lock(r.root / "guardian/writer.lock"))
    if case == "invalid_slot": write(f / "submitted.json", dict(id="5.pbs1"))
    if case == "wrong_fence": (r.root.parent / "STOP").unlink()
    if case == "other_reason":
        r.st["reason"] = "Conflicting Reserved phase failure and independent error"
        write(r.state / "state.json", r.st)
    if case == "terminal": write(f / "terminal.json", {"prior":True})
    with pytest.raises((Unknown, ValueError, BlockingIOError)):
        r.go()
    assert read(r.state / "state.json") == r.st and read(r.state / "reserved.json") == r.rs
    assert not (r.state / "socket_reconcile_1.pbs1.json").exists()
    assert read(f / "terminal.json") == ({"prior":True} if case=="terminal" else None)


def test_confirmed_root_shutdown_with_rpc_cancellation(blocked):
    r = blocked
    text = r.error['error'].replace('Socket closed', 'Cancelling all calls')
    r.events(r.start, dict(r.error, error=text))
    assert r.go() is True
    assert read(r.state / 'reserved.json')['status'] == 'PAUSED'
