"""Planned qdel during student generation with a still-live SPOT successor."""
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from d3_mopd import pbs
from d3_mopd.pbs import read, write, sha, lock
from direct_verl import priority_handoff as hand
from test_ab_socket_exit import blocked, run, TRACE  # noqa: F401

api = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/ab_planned_ray_exit.py"))
reconcile = api["reconcile_handoff"]


@pytest.fixture
def planned(blocked):
    r = blocked
    f, spot, base = r.f, r.target, r.state
    now = pbs.stamp()
    beat = dict(id=r.new["id"], host="node", pid=12, **now)
    for name in ("standby", "boot", "standby_ack"):
        write(spot / (name+".json"), beat)
    write(base / "state.json", dict(r.st, status="STANDBY", pbs="R"))
    write(base / "reserved.json", dict(r.rs, status="YIELDING", pbs="R", handoff={"decision":"WAIT"}))
    r.rows[r.new["id"]]["job_state"] = "R"
    r.rows[r.old["id"]]["comment"] = "terminated by "+pbs.ACCOUNT+"@login3"
    r.client.command.return_value = TRACE.replace("root@login3", pbs.ACCOUNT+"@login3")
    r.start.update(stage="student_generation")
    r.error.update(stage="student_generation")
    r.sync = dict(stage="student_weight_sync", event="FINISH",step=20)
    r.events(r.sync, r.start, r.error)
    write(r.path, dict(mode="writer", phase="student_generation", generation_utc=r.start["utc"],
                       id=r.old["id"], folder=str(f), script_sha=r.old["script_sha"],
                       successor=r.new["id"], request_sha=sha(f / "request.json"), completed=20, next_save=25,
                       checkpoint=20, utc="2026-12-22T14:39:48.900+00:00"))
    log = dict(call="example", argv=["qdel",r.old["id"]])
    r.log = [dict(log, event="START", utc="2026-12-22T14:39:48.96+00:00"),
             dict(log, event="FINISH", utc="2026-12-22T14:39:49.07+00:00", rc=0, error="")]
    r.save = lambda: write(base.parent / "commands.jsonl", "".join(json.dumps(x)+"\n" for x in r.log))
    r.save()
    r.go = lambda: reconcile(r.pc, r.arm, read(base / "reserved.json"), r.client, r.new)
    return r


@pytest.mark.parametrize("run", ["a", "b"], indirect=True)
@pytest.mark.parametrize("progress", [False,True])
def test_ready(planned,progress):
    r = planned
    if progress:
        write(r.f/"update_21.json", dict(step=21,identity=r.arm,verifier=dict(status="PASS"),
                                        direct=dict(status="PASS"),optimizer_updates_per_rollout_batch=1))
        write(r.f/"sync_21.json", dict(read(r.f/"sync_20.json"),step=21))
        write(r.path, dict(read(r.path),completed=21))
        r.events(r.sync,dict(r.sync,step=21),r.start,r.error)
    assert r.go() == dict(decision="READY",reason="retired_for_spot",checkpoint=20,exit_status=271)
    assert read(r.state/"state.json")["status"] == "STANDBY"
    assert not (r.target/"grant.json").exists()
    assert not (r.f/"terminal.json").exists()
    r.client.command.assert_called_once_with(["tracejob","-n","1",r.old["id"]])


@pytest.mark.parametrize("case", ["missing","foreign","trace","root","duplicate","qdel_error","time",
                                  "wrong_end","no_signal","worker","extra","conflict","checkpoint",
                                  "late","spot_exit","spot_terminal","grant","gpu","writer","timeout",
                                  "bad_result","stage","uid","unrelated","stale","updates","drift","missing_actor"])
def test_no_false_success(planned,case):
    r,f = planned,planned.f
    def patch(path,**changes):
        write(path,dict(read(path),**changes))
    if case=="missing": r.path.unlink()
    if case=="foreign": patch(r.path,successor="31.pbs1")
    if case=="trace": r.client.command.return_value = ""
    if case=="root": r.client.command.return_value = TRACE
    if case=="duplicate": r.log *= 2
    if case=="qdel_error": r.log[1]["rc"]=1
    if case=="time": r.log[0]["utc"]="2026-12-22T14:39:43+00:00"
    if case=="wrong_end": r.log[1]["call"]="incorrect"
    if case=="no_signal": patch(f/"outcome.json",signals=[])
    if case=="worker": write(f/"worker_error.json",{})
    if case=="extra": r.events(r.sync,r.error,r.start,r.error)
    if case=="conflict": write(f/"pbs.log","Fatal: out of memory\n")
    if case=="checkpoint": r.pc.latest = lambda a:25
    if case=="late": r.events(r.sync,r.start,dict(r.error,utc="2026-12-22T14:39:49.500+00:00"))
    if case=="spot_exit": write(r.target/"standby_exit.json",{})
    if case=="spot_terminal": r.rows[r.new["id"]]["job_state"]="F"
    if case=="grant": write(r.target/"grant.json",{})
    if case=="gpu": patch(f/"gpu_node_2.json",status="FAIL")
    if case=="writer": r.locks.enter_context(lock(r.root/"writer.lock"))
    if case=="timeout": r.client.command.side_effect = pbs.Unknown("timeout")
    if case=="bad_result": patch(f/"result.json",status="FAIL")
    if case=="stage": patch(r.path,phase="validation_generation")
    if case=="uid": r.rows[r.old["id"]]["comment"]="terminated by root@login3"
    if case=="unrelated": r.events(r.sync,r.start,dict(r.error,error="ValueError"))
    if case=="stale": patch(r.target/"standby.json",utc="2020-01-01T00:00:00+00:00")
    if case=="updates": write(f/"update_21.json",{})
    if case=="drift":
        r.client.command.side_effect=lambda argv: (patch(f/"result.json",error="OOM"),r.client.command.return_value)[1]
    if case=="missing_actor": patch(f/"owner.json",id="999.pbs1")
    r.save()
    assert r.go()["decision"] == ("WAIT" if case in ("writer","timeout") else "BLOCKED")
    assert read(r.state/"state.json")["status"] == "STANDBY"
    assert read(r.state/"reserved.json")["status"] == "YIELDING"


def test_dual_binding(planned, monkeypatch):
    from direct_verl import dual_gate
    r, f = planned, planned.f
    monkeypatch.setattr(dual_gate, "require", lambda: "certificate")
    r.old.update(dual_training=True, qualification_sha="certificate", name="0390_di_a2r")
    write(f/"intent.json", dict(job={k:v for k,v in r.old.items() if k != "id"}))
    write(r.state/"reserved.json", dict(read(r.state/"reserved.json"), job=r.old))
    write(f/"request.json", dict(r.req, nodes=2, dual_training=True, job_name=r.old["name"]))
    for path in (f/"grant.json", f/"owner.json", r.path):
        write(path, dict(read(path), request_sha=sha(f/"request.json")))
    for kind in ("gpu_node","cuda_runtime"):
        (f/f"{kind}_2.json").unlink()
    write(f/"sync_20.json", dict(read(f/"sync_20.json"), replicas=4))
    assert r.go()["decision"] == "READY"
    monkeypatch.setattr(dual_gate, "require", lambda: "changed")
    assert r.go()["decision"] == "BLOCKED"


@pytest.mark.parametrize("message,ok", [
    ("Cancelling all calls rpc_code: 14", True),
    ("Cancelling all calls rpc_code: 1", False),
    ("connection refused rpc_code: 14", False),
    ("Cancelling all calls rpc_code: 14 due to CUDA error", False),
])
def test_shutdown_rpc_variant(planned, message, ok):
    r = planned
    text = r.error['error'].replace('Socket closed rpc_code: 14', message)
    r.events(r.sync, r.start, dict(r.error, error=text))
    assert r.go()['decision'] == ('READY' if ok else 'BLOCKED')


def test_rpc_cancellation_requires_successful_deletion(planned):
    r = planned
    text = r.error['error'].replace('Socket closed', 'Cancelling all calls')
    r.events(r.sync, r.start, dict(r.error, error=text))
    r.log[1]['rc'] = 1
    r.save()
    assert r.go()['decision'] == 'BLOCKED'


def _guarded(r, original, verify):
    overlay = Path(__file__).resolve().parents[2] / "scripts/direct_handoff_overlay.py"
    advance = runpy.run_path(str(overlay))["guarded"](r.pc, original, verify)
    return advance(r.root, r.client, r.old, r.new, r.state)


@pytest.mark.parametrize("run", ["a", "b"], indirect=True)
@pytest.mark.parametrize("cancelled,reason", [
    (True, "Unexpected exit during Reserved retirement: UNCLASSIFIED"),
    (False, "Conflicting Reserved phase failure"),
])
def test_guarded_live_handoff_after_two_unsaved_updates(planned, cancelled, reason):
    r = planned
    for step in (21, 22):
        write(r.f / f"update_{step}.json", dict(step=step, identity=r.arm, verifier=dict(status="PASS"),
                                               direct=dict(status="PASS"), optimizer_updates_per_rollout_batch=1))
        write(r.f / f"sync_{step}.json", dict(read(r.f / "sync_20.json"), step=step))
    write(r.path, dict(read(r.path), completed=22))
    err = dict(r.error, error_type="CancelledError", error="") if cancelled else r.error
    r.events(r.sync, dict(r.sync, step=21), dict(r.sync, step=22), r.start, err)
    original = Mock(wraps=hand.advance)
    assert hand.advance(r.root, r.client, r.old, r.new, r.state)["reason"] == reason
    assert _guarded(r, original, reconcile) == dict(decision="READY", reason="retired_for_spot",
                                                  checkpoint=20, exit_status=271)
    original.assert_called_once()
    r.client.command.assert_called_once_with(["tracejob", "-n", "1", r.old["id"]])
    assert not (r.target / "grant.json").exists()


@pytest.mark.parametrize("reason", ["Unexpected exit during Reserved retirement: FAILED",
                                     "Unconfirmed Reserved termination attribution",
                                     "Conflicting Reserved phase failure (another condition)"])
def test_other_blocks_remain_intact(planned, reason):
    result = dict(decision="BLOCKED", reason=reason, checkpoint=20)
    verify = Mock()
    assert _guarded(planned, Mock(return_value=result), verify) == result
    verify.assert_not_called()


@pytest.mark.parametrize("case", ["message", "prior", "early", "late", "qdel", "other"])
def test_cancelled_generation_still_needs_clean_deletion(planned, case):
    r = planned
    err = dict(r.error, error_type="CancelledError", error="")
    if case == "message":
        err["error"] = "CUDA error"
    if case == "early":
        err["utc"] = "2026-12-22T14:39:48.500+00:00"
    if case == "late":
        err["utc"] = "2026-12-22T14:40:12+00:00"
    if case == "qdel":
        r.log[1]["rc"] = 1
        r.save()
    if case == "other":
        write(r.f / "pbs.log", "RuntimeError: independent worker error\n")
    if case == "prior":
        r.events(r.sync, r.error, r.start, err)
    else:
        r.events(r.sync, r.start, err)
    assert r.go()["decision"] == "BLOCKED"
    assert not (r.target / "grant.json").exists()


@pytest.mark.parametrize("case", ["completed", "wrong_worker", "no_recovery", "late", "bad_update", "fatal", "no_sync"])
def test_recovered_reward_allocator_warning(planned,case):
    r = planned
    warning = ("(RewardWorker pid=480662, ip=10.0.86.21) [rank0]:[W1222 23:36:24.810027374 "
               "CUDACachingAllocator.cpp:3933] memory allocation failed with OOM on device 0 "
               "while trying to allocate 1524629504 bytes (free: 294518784, total: 150101688320).")
    success = "(RewardWorker pid=480662, ip=10.0.86.21) [direct] reward_macro 22.97s allocated peak 62.54 GiB"
    if case == "late": warning = warning.replace("23:36:24", "23:38:24")
    if case == "fatal": warning = warning.replace("[W1222","[E1222")
    if case == "wrong_worker": success = success.replace("480662","480663")
    if case == "no_recovery": success = ""
    write(r.f/"pbs.log", warning+"\n"+success+"\n")
    write(r.f/"update_21.json", dict(step=21, identity=r.arm, at_utc="2026-12-22T14:37:10+00:00",
                                     verifier=dict(status="PASS"),direct=dict(status="FAIL" if case=="bad_update" else "PASS"),
                                     optimizer_updates_per_rollout_batch=1))
    if case != "no_sync":
        write(r.f/"sync_21.json",dict(read(r.f/"sync_20.json"), step=21,at_utc="2026-12-22T14:37:19+00:00"))
    write(r.path,dict(read(r.path),completed=21))
    start=dict(r.start,utc="2026-12-22T14:37:20+00:00")
    write(r.path,dict(read(r.path),generation_utc=start["utc"]))
    r.events(r.sync,dict(r.sync,step=21),start,dict(r.error,error_type="CancelledError",error=""))
    assert r.go()["decision"] == ("READY" if case=="completed" else "BLOCKED")
