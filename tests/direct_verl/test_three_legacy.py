"""Only a still-queued, untouched prior SPOT attempt may be retired."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from d3_mopd import pbs
from d3_mopd.pbs import read, sha, write
from direct_verl import control_worker as worker, three_legacy as legacy
from test_control_direct import PBS
from test_three_binding import imported  # noqa: F401


@pytest.fixture
def prior(imported, monkeypatch):
    destination, probe_folder = imported
    root = Path(destination["root"])
    arm = root.name
    old = probe_folder.parents[2] / arm
    plan = read(old / "plan.json")
    pin = legacy.PIN[arm]
    path = old / "attempts" / pin["attempt"]
    request = dict(plan, folder=str(path), queue="spot", nodes=3, hours=24, stage="qualify4",
                   job_name=pin["name"], start=0, limit=4, plan_sha=sha(old / "plan.json"))
    write(path / "request.json", request)
    write(path / "stage.pbs", worker.render(request))
    job = dict(folder=str(path), name=pin["name"], queue="spot",
               request_sha=sha(path / "request.json"), script_sha=sha(path / "stage.pbs"))
    for key in ("request_sha", "script_sha"):
        monkeypatch.setitem(pin, key, job[key])
    write(path / "intent.json", dict(job=job, **pbs.stamp()))
    job["id"] = pin["id"]
    write(path / "submitted.json", dict(id=job["id"], **pbs.stamp()))
    job["observation"] = dict(job_state="Q")
    state = dict(plan_sha=request["plan_sha"], identity=plan["identity"], stage="qualify4",
                 status="OPEN", checkpoint=0, passed={}, job=job)
    write(old / "guardian/state.json", state)
    client = PBS(root)
    row = client.jobs[pin["id"]] = dict(Job_Owner=pbs.ACCOUNT + "@login1", queue=pbs.QUEUES["spot"],
                                      Job_Name=pin["name"], Submit_arguments=str(path / "stage.pbs"),
                                      job_state="Q", Resource_List={"nodect": 3, "walltime": "24:00:00"})

    def cancel(argv, **kw):
        assert (old / "STOP").is_file() and not (path / "owner.json").exists()
        assert argv == ["qdel", pin["id"]]
        client.calls.append(argv)

    client.command = cancel
    g = SimpleNamespace(root=root, plan=destination, client=client, log=root / "guardian/commands.jsonl",
                        save=lambda s: write(root / "guardian/state.json", s))
    return SimpleNamespace(g=g, s={}, path=path, old=old, state=state, row=row, jid=pin["id"])


def tick(p, replace=False):
    return legacy.transition(p.g, p.s, replace=replace)


def test_verified_old_queue_only_retired_after_terminal(prior):
    p = prior
    assert tick(p) == "queued"
    assert not (p.old / "STOP").exists() and not p.g.client.calls
    assert tick(p, True) == "transition"
    assert p.g.client.calls == [["qdel", p.jid]]
    with pytest.raises(pbs.Unknown):
        legacy.assert_retired(p.g)
    p.s = read(p.g.root / "guardian/state.json")
    assert tick(p) == "transition" and len(p.g.client.calls) == 1
    p.row.update(job_state="F", Exit_status=271)
    assert tick(p) == "retired" and legacy.assert_retired(p.g)
    assert read(p.old / "guardian/state.json") == p.state
    p.g.client.jobs.clear()
    assert tick(p, True) == "retired" and len(p.g.client.calls) == 1
    assert read(p.g.root / "guardian/state.json")["legacy_transition"]["status"] == "retired"


@pytest.mark.parametrize("field", ["boot", "owner", "update_1", "result", "checkpoint", "other", "R", "stime"])
def test_started_stays_with_prior_campaign(prior, field):
    p = prior
    if field == "checkpoint":
        (p.old / "checkpoints/global_step_4").mkdir(parents=True)
    elif field == "other":
        (p.old / "attempts/later").mkdir()
    elif field == "R":
        p.row["job_state"] = "R"
    elif field == "stime":
        p.row["stime"] = "previously ran"
    else:
        write(p.path / (field + ".json"), {"id": p.jid})
    assert tick(p, True) == "legacy"
    p.row.pop("stime", None)
    p.row["job_state"] = "Q"
    assert tick(p, True) == "legacy" and not (p.old / "STOP").exists() and not p.g.client.calls


@pytest.mark.parametrize("target", ["owner", "job", "plan", "receipt", "script", "request", "intent",
                                     "halt", "predecessor_halt", "missing"])
def test_refuse_foreign_or_unresolved_prior(prior, target):
    p = prior
    if target == "owner":
        p.row["Job_Owner"] = "other@server"
    elif target == "job":
        p.state["job"]["id"] = "123.pbs1"
        write(p.old / "guardian/state.json", p.state)
    elif target == "plan":
        write(p.old / "plan.json", {"arm": "a"})
    elif target == "missing":
        p.g.client.jobs.clear()
    elif target == "halt":
        write(p.g.root / "STOP", {})
    elif target == "predecessor_halt":
        write(p.old / "STOP", {"operator": True})
    else:
        file = dict(receipt="submitted.json", script="stage.pbs", request="request.json", intent="intent.json")
        write(p.path / file[target], {"job": {}, "id": "999.pbs1"})
    with pytest.raises(pbs.Unknown):
        tick(p, True)
    assert not p.g.client.calls and not (p.old / "legacy_fence.json").exists()


@pytest.mark.parametrize("lease", ["guardian/writer.lock", "writer.lock"])
def test_writer_exclusion(prior, lease):
    p = prior
    with pbs.lock(p.old / lease), pytest.raises(BlockingIOError):
        tick(p, True)
    assert not p.g.client.calls and not (p.old / "STOP").exists()
    assert tick(p, True) == "transition"
    p.row["job_state"] = "F"
    with pbs.lock(p.old / lease), pytest.raises(pbs.Unknown):
        tick(p)
    assert tick(p) == "retired"
    with pbs.lock(p.old / lease), pytest.raises(pbs.Unknown):
        legacy.assert_retired(p.g)


def test_starts_during_last_pre_fence_observation(prior, monkeypatch):
    p = prior
    observe = p.g.client.observe

    def raced(job):
        row = observe(job)
        write(p.path / "boot.json", dict(id=p.jid))
        return row

    monkeypatch.setattr(p.g.client, "observe", raced)
    assert tick(p, True) == "legacy"
    assert not p.g.client.calls and not (p.old / "STOP").exists()


def test_starts_after_fence_no_qdel_no_grant_until_terminal(prior, monkeypatch):
    p = prior
    observe = p.g.client.observe

    def raced(job):
        if (p.old / "STOP").exists() and p.row["job_state"] == "Q":
            p.row["job_state"] = "R"
            write(p.path / "boot.json", dict(id=p.jid))
        return observe(job)

    monkeypatch.setattr(p.g.client, "observe", raced)
    assert tick(p, True) == tick(p) == "transition"
    assert not p.g.client.calls
    p.row.update(job_state="F", Exit_status=1)
    assert tick(p) == "retired" and not p.g.client.calls


def test_lost_qdel_response_reconciled_from_pbs(prior, monkeypatch):
    p = prior

    def cancel(args, **kw):
        p.g.client.calls.append(args)
        p.row["job_state"] = "F"
        raise pbs.Unknown("qdel timeout")

    monkeypatch.setattr(p.g.client, "command", cancel)
    with pytest.raises(pbs.Unknown, match="qdel timeout"):
        tick(p, True)
    assert tick(p) == "retired" and len(p.g.client.calls) == 1


@pytest.mark.parametrize("field", ["owner", "stop", "proof", "submission", "job", "update_1"])
def test_retirement_verification_is_durable(prior, field):
    p = prior
    assert tick(p, True) == "transition"
    p.row["job_state"] = "F"
    assert tick(p) == "retired"
    if field == "stop":
        (p.old / "STOP").unlink()
    elif field == "proof":
        path = p.g.root / "guardian/legacy_retired.json"
        proof = read(path)
        proof["pbs"]["job_state"] = "R"
        write(path, proof)
    elif field == "submission":
        write(p.path / "submitted.json", dict(id=p.jid))
    elif field == "job":
        p.state["job"]["id"] = "123.pbs1"
        write(p.old / "guardian/state.json", p.state)
    else:
        write(p.path / (field + ".json"), {"id": p.jid})
    with pytest.raises(pbs.Unknown):
        legacy.assert_retired(p.g)
    with pytest.raises(pbs.Unknown):
        tick(p, True)
    assert len(p.g.client.calls) == 1


def test_retired_predecessor_cannot_be_restarted(prior):
    from direct_verl import campaign
    from direct_verl.control_supervisor import Supervisor
    from direct_verl.control import _stopped
    p = prior
    old = SimpleNamespace(root=p.old, directory=p.old / "guardian", stopped=lambda: _stopped(p.old))
    assert tick(p, True) == "transition"
    assert old.stopped() and not campaign.permitted(p.old.parent, p.old) and Supervisor(old).stopped()
    p.row["job_state"] = "F"
    assert tick(p) == "retired"
    assert old.stopped() and not campaign.permitted(p.old.parent, p.old) and Supervisor(old).stopped()


@pytest.fixture
def parallel(prior, monkeypatch):
    """Actual Guardian request validation and two independently leased simulated workers."""
    from unittest.mock import Mock
    from d3_verl import control as protocol
    from direct_verl import control, flex, plan
    p = prior
    for module in (control, protocol, worker):
        monkeypatch.setattr(module, "RELEASE", plan.RELEASE)
    runtime = Mock()
    runtime.latest.return_value = 0
    g = p.g = control.Guardian(p.g.root, p.g.client, runtime)
    p.s = g.load()
    assert tick(p) == "queued"
    f = p.new = g.root / "attempts/new"
    slot = flex.slot(g, f, "reserved", 3)
    write(f / "slot.json", slot)
    write(f / "stage.pbs", worker.render(slot))
    job = dict(nodes=3, queue="reserved", folder=str(f), name=slot["job_name"], three_race=True,
               slot_sha=sha(f / "slot.json"), script_sha=sha(f / "stage.pbs"), id="3255666.pbs1")
    write(f / "submitted.json", dict(id=job["id"]))
    p.newrow = g.client.jobs[job["id"]] = dict(p.row, job_state="R", queue=pbs.QUEUES["reserved"],
         Job_Name=job["name"], Submit_arguments=str(f / "stage.pbs"))
    p.req = flex.request(g, p.s, job)
    assert legacy.assert_parallel(g, p.req)
    write(f / "request.json", p.req)
    job["request_sha"] = sha(f / "request.json")
    p.s.update(status="OPEN", job=job)
    g.save(p.s)
    assert legacy.assert_parallel(g, g.request(g.load()))
    return p


def test_overlap_queued_when_reserved_granted_and_near_save_fence(parallel):
    p = parallel
    assert tick(p) == "queued"
    assert not (p.old / "STOP").exists() and not p.g.client.calls
    assert tick(p, True) == "transition"
    assert p.g.client.calls == [["qdel", p.jid]]
    with pytest.raises(pbs.Unknown):
        legacy.assert_parallel(p.g, p.req)
    p.row.update(job_state="F")
    assert tick(p, True) == "retired"


@pytest.mark.parametrize("issue", ["queue", "stage", "start", "limit", "nodes", "checkpoint",
                                   "old_stop", "new_stop", "started", "missing_q"])
def test_overlap_requires_fresh_initial_reserved(parallel, issue):
    p = parallel
    if issue == "checkpoint":
        (p.g.root / "checkpoints/global_step_4").mkdir(parents=True)
    elif issue in ("old_stop", "new_stop"):
        write((p.old if issue == "old_stop" else p.g.root) / "STOP", {})
    elif issue == "started":
        write(p.path / "boot.json", dict(id=p.jid))
    elif issue == "missing_q":
        p.state["job"].pop("observation")
        write(p.old / "guardian/state.json", p.state)
    else:
        p.req[issue] = dict(queue="spot", stage="train", start=4, limit=8, nodes=2)[issue]
    with pytest.raises(pbs.Unknown):
        legacy.assert_parallel(p.g, p.req)
    assert not p.g.client.calls


@pytest.fixture
def running(parallel):
    p = parallel
    p.row.update(job_state="R")
    assert tick(p, True) == "legacy"
    assert not legacy.old_won(p.g, p.s)  # a PBS R observation alone is insufficient
    for pid, job in enumerate((p.s["job"], p.state["job"]), start=200):
        folder = Path(job["folder"])
        proc = dict(pid=pid, host=f"n{pid}", **pbs.stamp())
        write(folder / "boot.json", dict(id=job["id"], **proc))
        write(folder / "owner.json", dict(id=job["id"], request_sha=job["request_sha"], **proc))
        write(folder / "worker_heartbeat.json", dict(mpi_pid=pid+300, **proc))
    with pbs.lock(p.old / "guardian/writer.lock"), pbs.lock(p.g.directory / "writer.lock"):
        yield p
    assert not p.g.client.calls and not (p.old / "STOP").exists()


def test_live_original_asks_only_its_initial_reserved_peer_to_withdraw(running):
    p = running
    marker = p.new / "old_spot_won.json"
    assert legacy.old_won(p.g, p.s)
    proof = read(marker)
    assert proof == dict(id=p.s["job"]["id"], request_sha=sha(p.new / "request.json"),
                         identity=p.req["identity"], successor=p.jid, utc=proof["utc"], jst=proof["jst"])
    assert legacy.old_won(p.g, p.s) and read(marker) == proof
    stale = dict(proof, utc="2020-01-01T00:00:00+00:00")
    write(marker, stale)
    assert legacy.old_won(p.g, p.s) and read(marker) != stale
    write(marker, stale)
    write(p.new / "yield_intent.json", dict(original=stale))
    assert legacy.old_won(p.g, p.s) and read(marker) == stale


@pytest.mark.parametrize("issue", ["new_owner", "old_boot", "freshness", "old_error", "new_error",
                                   "new_checkpoint", "pbs", "old_exit", "new_exit", "failed_gpu",
                                   "halt", "old_queue", "signal", "result", "new_lease"])
def test_no_reserved_withdrawal_without_both_live_workers(running, issue, monkeypatch):
    p = running
    if issue == "new_owner":
        write(p.new / "owner.json", dict(id="wrong"))
    elif issue == "old_boot":
        (p.path / "boot.json").unlink()
    elif issue == "freshness":
        beat = p.path / "worker_heartbeat.json"
        write(beat, dict(read(beat), utc="2020-01-01T00:00:00+00:00"))
    elif issue in ("old_error", "new_error"):
        write((p.path if issue == "old_error" else p.new) / "worker_error.json", {})
    elif issue == "new_checkpoint":
        (p.g.root / "checkpoints/global_step_4").mkdir(parents=True)
    elif issue == "pbs":
        p.newrow.update(Job_Owner="wrong")
    elif issue in ("old_exit", "new_exit"):
        (p.row if issue == "old_exit" else p.newrow).update(job_state="F")
    elif issue == "failed_gpu":
        write(p.path / "gpu_node_2.json", dict(status="FAIL"))
    elif issue == "halt":
        write(p.g.root / "STOP", {})
    elif issue == "old_queue":
        p.row.update(job_state="Q")
    elif issue == "signal":
        write(p.path / "outcome.json", dict(signals=[15]))
    elif issue == "result":
        write(p.new / "result.json", dict(identity=p.req["identity"], status="FAIL"))
    elif issue == "new_lease":
        monkeypatch.setattr(pbs, "active", lambda path: path == p.old / "guardian/writer.lock")
    if issue in ("new_owner", "new_checkpoint", "pbs", "halt"):
        with pytest.raises(pbs.Unknown):
            legacy.old_won(p.g, p.s)
    else:
        assert not legacy.old_won(p.g, p.s)
    assert not (p.new / "old_spot_won.json").exists()
