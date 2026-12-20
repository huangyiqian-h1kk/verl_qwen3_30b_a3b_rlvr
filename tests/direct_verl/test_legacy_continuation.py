"""Check mixed original/race admissions and the controller lease handover."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from d3_mopd import pbs
from d3_mopd.pbs import read, sha, write
from direct_verl import control, control_worker as worker, legacy_continuation as cont, three_legacy as legacy
from test_control_direct import PBS
from test_three_binding import imported  # noqa: F401
from test_three_legacy import prior, tick  # noqa: F401


@pytest.fixture
def mixed(prior, monkeypatch):
    p = prior
    assert tick(p, True) == "transition"
    p.row["job_state"] = "F"
    assert tick(p) == "retired"
    write(p.g.root / "guardian/state.json", dict(p.s, plan_sha=sha(p.g.root / "plan.json"),
          identity=p.g.plan["identity"], status="READY", slots={}))
    other = "a" if p.old.name == "b" else "b"
    old = p.old.parent / other
    root = p.g.root.parent / other
    for base in (old, root):
        plan = dict(read((base.parent / p.old.name) / "plan.json"), arm=other,
                    identity="id-" + base.parent.name, root=str(base), sampler_identity="sampler_" + other)
        write(base / "plan.json", plan)
    meta = read(old / "plan.json")
    pin = legacy.PIN[other]
    folder = old / "attempts" / pin["attempt"]
    request = dict(meta, start=0, limit=4, queue="spot", stage="qualify4", nodes=3, hours=24,
                   job_name=pin["name"], folder=str(folder), plan_sha=sha(old / "plan.json"))
    write(folder / "request.json", request)
    write(folder / "stage.pbs", worker.render(request))
    monkeypatch.setitem(legacy.binding.SOURCE_PLANS, other, request["plan_sha"])
    job = dict(name=pin["name"], folder=str(folder), queue="spot", script_sha=sha(folder / "stage.pbs"),
               request_sha=sha(folder / "request.json"))
    for key in ("script_sha", "request_sha"):
        monkeypatch.setitem(pin, key, job[key])
    write(folder / "intent.json", dict(job=job))
    write(folder / "submitted.json", dict(id=pin["id"]))
    write(folder / "owner.json", dict(id=pin["id"]))
    state = dict(identity=meta["identity"], plan_sha=request["plan_sha"], checkpoint=4, stage="qualify8",
                 status="READY", passed={"qualify4": {"reason": "PASS"}})
    write(old / "guardian/state.json", state)
    peer = old.parents[1] / "admission"
    write(peer / "controller.lock", "")
    g = SimpleNamespace(root=root, plan=plan, plan_sha=sha(root / "plan.json"), peer=peer, arm=other,
                        stopped=lambda: False, verify=lambda: None, log=root / "guardian/commands.jsonl")
    s = dict(legacy_won=True, status="READY", slots={}, checkpoint=0, plan_sha=g.plan_sha)
    write(root / "guardian/state.json", s)
    calls = []
    live = {}

    class Original:
        def __init__(self, path):
            assert path == old
            self.root = path
            assert pbs.active(old / "guardian/run.lock") and pbs.active(old / "guardian/supervisor.lock")

        def load(self):
            return read(old / "guardian/state.json")

        def writing(self):
            return pbs.active(old / "guardian/writer.lock") or pbs.active(old / "writer.lock")

        def tick(self):
            assert not (old / "STOP").exists() and (old / "SUPERVISOR_STOP").exists()
            reserve, reason = self.sibling(live)
            write(old / "guardian/heartbeat.json", dict(reserve=reserve, reason=reason))

    def run(argv, cwd, **kwargs):
        assert argv[:3] == [meta["python"], "-B", "-I"] and cwd == Path(meta["release"])
        assert Path(argv[3]).resolve() == Path(cont.__file__).resolve()
        assert kwargs["timeout"] and kwargs["capture_output"]
        calls.append(argv)
        cont._tick(Path(argv[4]), argv[5])
        return SimpleNamespace(returncode=0, stderr="")

    previous = control.Guardian
    monkeypatch.setattr(control, "Guardian", Original)
    monkeypatch.setattr(cont.subprocess, "run", run)
    return SimpleNamespace(g=g, s=s, prior=p, old=old, state=state, live=live, calls=calls, controller=previous)


def test_wait_for_both_original_leases_and_keep_history(mixed):
    m = mixed
    before = sha(m.old / "guardian/state.json")
    with pbs.lock(m.old / "guardian/run.lock"):
        assert cont.advance(m.g, m.s)["reason"] == "waiting_for_original_guardian_exit"
        assert (m.old / "STOP").exists() and (m.old / "SUPERVISOR_STOP").exists()
    with pbs.lock(m.old / "guardian/supervisor.lock"):
        assert cont.advance(m.g, m.s)["reason"] == "waiting_for_original_guardian_exit"
    assert not m.calls
    result = cont.advance(m.g, m.s)
    assert result["reason"] == "original_spot_continuation"
    assert result["tick"] == dict(reserve=m.prior.g.plan["reserve_bytes"], reason=None)
    assert not (m.old / "STOP").exists() and (m.old / "SUPERVISOR_STOP").exists()
    assert sha(m.old / "guardian/state.json") == before
    write(m.old / "guardian/state.json", dict(m.state, status="OPEN", job=dict(id="100.pbs1")))
    assert cont.advance(m.g, m.s)["original_job_id"] == "100.pbs1"
    assert len(m.calls) == 2
    write(m.old / "guardian/state.json", dict(m.state, status="DONE"))
    assert cont.advance(m.g, m.s)["original_status"] == "DONE" and len(m.calls) == 2


@pytest.mark.parametrize("lease", ["guardian/writer.lock", "writer.lock"])
def test_never_interrupt_original_allocation(mixed, lease):
    m = mixed
    with pbs.lock(m.old / lease):
        assert cont.advance(m.g, m.s)["reason"] == "original_spot_running"
    with pbs.lock(m.g.peer / "controller.lock"), pytest.raises(BlockingIOError):
        cont.advance(m.g, m.s)
    write(m.old / "guardian/state.json", dict(m.state, status="OPEN", job=dict(id="1.pbs1")))
    assert cont.advance(m.g, m.s)["reason"] == "original_spot_running"
    assert not m.calls and not (m.old / "STOP").exists() and not (m.old / "SUPERVISOR_STOP").exists()


def test_no_takeover_without_retired_sibling(mixed):
    m = mixed
    (m.prior.g.root / "guardian/legacy_retired.json").unlink()
    assert cont.advance(m.g, m.s)["reason"] == "original_spot_running"
    assert not m.calls and not (m.old / "STOP").exists()


def test_never_remove_operator_stop(mixed):
    m = mixed
    stop = m.old / "STOP"
    write(stop, "manual pause")
    with pytest.raises(pbs.Unknown):
        cont.advance(m.g, m.s)
    assert stop.read_text() == "manual pause" and not m.calls
    stop.unlink()
    cont.advance(m.g, m.s)
    write(stop, "second manual pause")
    with pytest.raises(pbs.Unknown):
        cont.advance(m.g, m.s)
    assert stop.read_text() == "second manual pause"


def test_unresolved_replacement_or_returning_predecessor_blocks_admission(mixed):
    m = mixed
    path = m.prior.g.root / "guardian/state.json"
    write(path, dict(read(path), slots={"3:spot": {"id": "123.pbs1"}}))
    assert cont.advance(m.g, m.s)["tick"]["reason"] == "sibling_submission_unresolved"
    m.live[m.prior.jid] = dict(job_state="R")
    with pytest.raises(pbs.Unknown, match="still active"):
        cont.advance(m.g, m.s)
    m.live.clear()
    (m.prior.old / "STOP").unlink()
    with pytest.raises(pbs.Unknown):
        cont.advance(m.g, m.s)


def test_original_tick_submits_and_reconciles_only_original_spot(mixed, monkeypatch):
    """Real Guardian admission/journal with an in-memory PBS and a fake release."""
    m = mixed
    client = PBS(m.old)
    client.enabled = ("spot",)

    class PriorGuardian(m.controller):
        def __init__(self, root):
            self.root = root
            self.client = client
            self.arm = root.name
            self.directory = root / "guardian"
            self.log = self.directory / "commands.jsonl"
            self.state = self.directory / "state.json"
            self.path = root / "plan.json"
            self.plan = read(self.path)
            self.plan_sha = sha(self.path)
            self.nodes = 3
            self.hours = 24
            self.routes = ("spot",)
            self.names = worker.THREE_NAMES[self.arm]
            self.three = True
            self.flexible = self.shadow = self.dual_queue = False
            self.peer = m.g.peer

        def verify(self):
            assert self.plan_sha == sha(self.path)

        def latest(self):
            return 0

    monkeypatch.setattr(control, "Guardian", PriorGuardian)
    path = m.old / "guardian/state.json"
    write(path, dict(m.state, checkpoint=0, stage="qualify4", passed={}))
    first = cont.advance(m.g, m.s)
    assert first["tick"]["admission"]["reason"] == "submitted"
    assert read(path)["status"] == "OPEN"
    job = read(path)["job"]
    assert job["queue"] == "spot" and Path(job["folder"]).parents[1] == m.old
    assert read(Path(job["folder"]) / "request.json")["identity"] == m.state["identity"]
    assert not (m.g.root / "attempts").exists()
    client.jobs[job["id"]]["job_state"] = "R"
    second = cont.advance(m.g, m.s)
    assert second["original_job_id"] == job["id"] and len(client.calls) == 1
    assert read(path)["job"]["observation"]["job_state"] == "R"


def test_launchers_stay_fenced_but_new_old_worker_can_train(mixed):
    from direct_verl import campaign
    from direct_verl.control_supervisor import Supervisor
    from direct_verl.control import _stopped
    m = mixed
    old = SimpleNamespace(root=m.old, directory=m.old / "guardian", stopped=lambda: _stopped(m.old))
    assert campaign.permitted(m.old.parent, m.old)
    cont.advance(m.g, m.s)
    assert not campaign.permitted(m.old.parent, m.old) and Supervisor(old).stopped()
    assert not old.stopped()
    # The campaign and supervisor cannot restart the old guardian. Even a
    # previously launched, slow guardian must see STOP at an idle boundary.
    with pbs.lock(m.old / "guardian/run.lock"):
        assert cont.advance(m.g, m.s)["reason"] == "waiting_for_original_guardian_exit"
        assert old.stopped()
    cont.advance(m.g, m.s)
    assert not old.stopped() and Supervisor(old).stopped()


def test_no_refence_during_active_original_job(mixed):
    m = mixed
    cont.advance(m.g, m.s)
    write(m.old / "guardian/state.json", dict(m.state, status="OPEN", job=dict(id="1.pbs1")))
    with pbs.lock(m.old / "guardian/run.lock"):
        assert cont.advance(m.g, m.s)["reason"] == "original_spot_running"
    assert not (m.old / "STOP").exists() and len(m.calls) == 1


def test_removing_permanent_supervisor_halt_blocks_control(mixed):
    m = mixed
    cont.advance(m.g, m.s)
    (m.old / "SUPERVISOR_STOP").unlink()
    with pytest.raises(pbs.Unknown, match="supervisor fence"):
        cont.advance(m.g, m.s)
    assert len(m.calls) == 1
