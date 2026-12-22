"""Exercise admission and queue ownership using only temporary files and fake PBS."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import sys

import pytest

from d3_mopd.pbs import Unknown, read, write, sha, lock
from direct_verl import dual_gate as gate, priority_worker as pw, priority_control as pc


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path / ("direct_three_spot_" + pw.ve.SOURCE)
    for module in (pw, pc):
        for key, value in dict(ROOT=root, BASE=tmp_path / "control", EXEC=tmp_path / "exec").items():
            monkeypatch.setattr(module, key, value)
    monkeypatch.setattr(pw, "FOLDER", tmp_path)
    monkeypatch.setattr(pw.cw, "RELEASE", tmp_path / "releases/current")
    write(tmp_path / "releases" / gate.TEST_REV / "direct_verl/__init__.py", "")
    f = gate.test_dir()
    req = dict(identity="di", sampler_identity="s", tau=.02, arm="a", dual_recovery=True,
               start=55, limit=56, nodes=2, queue="spot", folder=str(f), root=str(f.parents[1]))
    write(f / "request.json", req)
    write(f.parents[1] / "dual_snapshot.json", {"step": 55})
    write(f / "stage.pbs", "test")
    monkeypatch.setattr(gate, "REQUEST", sha(f / "request.json"))
    monkeypatch.setattr(gate, "SNAPSHOT", sha(f.parents[1] / "dual_snapshot.json"))
    job = dict(revision=gate.TEST_REV, queue="spot", name="0390_di_a2test", folder=str(f),
               request_sha=gate.REQUEST, script_sha=sha(f / "stage.pbs"), identity="di")
    write(tmp_path / "diagnostics/direct_a55_recovery.json", dict(job=job))
    write(f / "intent.json", dict(job=job))
    write(f / "submitted.json", dict(id=gate.TEST_JOB))
    write(f / "curriculum_resume.json", dict(sampler=gate.SAMPLER))
    write(f / "update_56.json", dict(curriculum=dict(ordered_ids=gate.ORDER, counts=dict(
        math=348, **{"if": 618}, conversational_pivot=511, logic_algorithmic=571))))
    write(f / "result.json", dict(status="PASS"))
    write(f / "accepted.json", dict(id=gate.TEST_JOB, status="PASS", step=56, sampler_match=True,
                                    revision=gate.TEST_REV, result_sha=sha(f / "result.json")))
    config = dict(nodes=3, student_replicas=6, train_batch_size=2048, context=65536,
                  rollouts=1, val_batch_size=1024, config_digest="a" * 64)
    meta = dict(identity="di", sampler_identity="s", tau=.02, config=config,
                dual_config=dict(config, nodes=2, student_replicas=4, config_digest="b" * 64))
    write(pw.EXEC / "a/execution.json", meta)
    monkeypatch.setattr(pw, "authorized", lambda arm: meta)
    verifier = Mock()
    package = "_a55_qualified_recovery"
    monkeypatch.setitem(sys.modules, package, None)
    monkeypatch.setitem(sys.modules, package + ".dual_recovery",
                        NS(inputs=lambda: (job, req), receipts=NS(verify_pass=verifier)))
    client = Mock()
    client.observe.return_value = dict(job_state="F", Exit_status=0, Resource_List={"nodect": 2})
    return NS(f=f, client=client, verifier=verifier, req=req, meta=meta)


@pytest.mark.parametrize("change", [dict(job_state="R"), dict(Exit_status=271),
                                    dict(Exit_status=None), dict(Resource_List={"nodect": 3})])
def test_no_admission_without_clean_pbs_finish(trial, change):
    trial.client.observe.return_value.update(change)
    with pytest.raises(Unknown):
        gate.qualify(trial.client)
    assert not gate.certificate().exists()


@pytest.mark.parametrize("name", ["accepted", "worker_error", "result", "curriculum_resume",
                                    "update_56", "snapshot", "verification", "config", "tau"])
def test_fail_closed_on_incomplete_restore(trial, name):
    if name == "verification":
        trial.verifier.side_effect = RuntimeError("bad GPU evidence")
    elif name == "snapshot":
        write(trial.f.parents[1] / "dual_snapshot.json", {})
    elif name == "config":
        trial.meta["dual_config"]["rollouts"] = 4
    elif name == "tau":
        trial.meta["tau"] = 0
    elif name == "update_56":
        obs = read(trial.f / "update_56.json")
        obs["curriculum"]["ordered_ids"] = "changed"
        write(trial.f / "update_56.json", obs)
    else:
        write(trial.f / (name + ".json"), dict(sampler="invalid"))
    with pytest.raises(RuntimeError):
        gate.qualify(trial.client)
    assert not gate.certificate().exists()


def test_execution_and_slot_pin_gpu_proof(trial):
    f = pw.ROOT / "a/attempts" / ("a" * 32)
    with pytest.raises(Unknown):
        pw.info("a", f, dual=True)
    digest = gate.qualify(trial.client)
    trial.verifier.assert_called_once_with(trial.req)
    assert digest == gate.qualify(trial.client) == gate.require()
    with pytest.raises(Unknown):
        pw.info("b", pw.ROOT / "b/attempts" / ("a" * 32), dual=True)
    slot = pw.info("a", f, dual=True)
    script = pw.render(slot)
    assert slot["qualification_sha"] == digest and slot["name"] == "0390_di_a2r"
    assert "#PBS -l select=2" in script and "#PBS -l select=3" not in script
    write(f / "stage.pbs", script)
    intent = dict(slot, script_sha=sha(f / "stage.pbs"))
    job = dict(intent, id="45.pbs1")
    write(f / "intent.json", dict(job=intent))
    write(f / "submitted.json", dict(id=job["id"]))
    assert pw.bound("a", job) == pc.hand._slot(pw.ROOT / "a", job, "reserved") == f
    write(trial.f / "result.json", dict(status="FAIL"))
    with pytest.raises(Unknown):
        pw.bound("a", job)
    with pytest.raises(Unknown):
        pc.hand._slot(pw.ROOT / "a", job, "reserved")


@pytest.fixture
def paused(trial, monkeypatch):
    gate.qualify(trial.client)
    sf = pw.ROOT / "a/attempts/standby"
    s = dict(id="3270788.pbs1", queue="spot", folder=str(sf), arm="a")
    write(pw.BASE / "a/state.json", dict(status="STANDBY", retired=dict(checkpoint=55), job=s))
    prev = dict(status="PAUSED", consecutive=4,
                last=dict(id="3275638.pbs1", reason="EXTERNAL_ROOT", checkpoint=55))
    path = pw.BASE / "a/reserved.json"
    write(path, prev)
    write(pw.BASE / "b/reserved.json", dict(status="TRAINING"))
    monkeypatch.setattr(pw, "bound", lambda a, j: Path(j["folder"]))
    monkeypatch.setattr(pc, "latest", lambda arm: 55)
    trial.client.observe.return_value = dict(job_state="Q")
    return NS(c=trial.client, sf=sf, s=s, prev=prev, path=path)


@pytest.mark.parametrize("conflict", ["spot", "grant", "training_binding", "writer", "guardian"])
def test_no_dual_rearm_during_spot_or_writer(paused, conflict):
    t = paused
    if conflict in ("writer", "guardian"):
        path = "writer.lock" if conflict == "writer" else "guardian/writer.lock"
        with lock(pw.ROOT / "a" / path), pytest.raises(BlockingIOError):
            gate.rearm(t.c)
    else:
        if conflict == "spot":
            t.c.observe.return_value = dict(job_state="R")
        else:
            write(t.sf / (conflict + ".json"), {})
        gate.rearm(t.c)
    assert read(t.path) == t.prev


def test_rearm_only_original_pause_and_keep_spot(paused):
    t = paused
    gate.rearm(t.c)
    gate.rearm(t.c)
    assert read(pw.EXEC / "a/paused_three_node.json") == t.prev
    assert read(t.path) == dict(status="PENDING", consecutive=0, last=t.prev["last"],
                                qualification_sha=gate.require())
    assert read(pw.BASE / "a/state.json")["job"] == t.s
    assert read(pw.BASE / "b/reserved.json") == dict(status="TRAINING")
    later = dict(t.prev, last=dict(t.prev["last"], id="999999.pbs1"))
    write(t.path, later)
    gate.rearm(t.c)
    assert read(t.path) == later
    t.c.submit.assert_not_called()


def test_live_spot_uses_previous_launcher_after_dual_drains(paused, monkeypatch):
    t = paused
    gate.rearm(t.c)
    job = dict(id="46.pbs1", queue="reserved", arm="a", dual_training=True,
               folder=str(pw.ROOT / "a/attempts/dual"))
    write(t.path, dict(status="TRAINING", job=job))
    t.c.observe.return_value = dict(job_state="R")
    old, vc = Mock(), Mock()
    old.run_spot.return_value = dict(status="GRANTED", start=60, job=t.s)
    monkeypatch.setattr(pc, "previous", lambda: old)
    monkeypatch.setattr(pw, "original", lambda: vc)
    monkeypatch.setattr(pc.hand, "advance", Mock(side_effect=[
        dict(decision="WAIT", reason="near_checkpoint", checkpoint=55),
        dict(decision="READY", reason="retired_for_spot", checkpoint=60)]))
    assert pc.tick("a", t.c, qualified=True)["priority"]["handoff"]["reason"] == "near_checkpoint"
    old.run_spot.assert_not_called()
    assert pc.tick("a", t.c, qualified=True)["start"] == 60
    assert old.run_spot.call_args.args[1]["job"] == t.s
    assert read(t.path)["last"]["checkpoint"] == 60
    assert not read(t.path).get("job")


def test_pause_allows_missing_spot_to_renew(paused):
    write(pw.BASE / "a/state.json", dict(status="PENDING"))
    gate.rearm(paused.c)
    assert read(paused.path) == paused.prev
