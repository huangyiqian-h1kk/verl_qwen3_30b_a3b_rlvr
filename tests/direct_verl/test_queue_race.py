"""Exercise the diagnostic arbiter against local identities and simulated PBS rows."""
from datetime import timedelta
from types import SimpleNamespace

import pytest

from d3_mopd import pbs
from d3_mopd.pbs import read, sha, stamp, write
from direct_verl import queue_race as race
from direct_verl.control_worker import hours_for_arm


@pytest.mark.parametrize("reserved,spot,ready,half,policy,expected", [
    ("Q", "Q", False, False, {}, "wait"),
    ("H", "R", False, False, {}, "wait"),
    ("Q", "R", True, False, {}, "retire_reserved"),
    ("R", "R", True, False, {}, "await_decision"),
    ("R", "R", True, False, {"overlap": "spot"}, "retire_reserved"),
    ("R", "R", True, False, {"overlap": "first"}, "retire_spot"),
    ("R", "Q", False, False, {"halfway": "keep_spot"}, "wait"),
    ("R", "Q", False, True, {}, "await_decision"),
    ("R", "H", False, True, {"halfway": "keep_reserved"}, "retire_spot"),
    ("R", "Q", False, True, {"halfway": "keep_spot"}, "retire_reserved"),
    ("RETIRED", "R", False, False, {}, "await_spot"),
    ("RETIRED", "R", True, False, {}, "grant"),
    ("F", "R", True, False, {}, "reconcile"),
    ("E", "R", True, False, {}, "reconcile"),
    ("PASS", "Q", False, True, {}, "retire_spot"),
    ("ERROR", "R", True, True, {}, "retire_spot"),
    ("R", "PASS", False, False, {}, "complete"),
    ("Q", "F", False, False, {}, "inspect"),
])
def test_action(reserved, spot, ready, half, policy, expected):
    assert race.choose_action(reserved, spot, ready=ready, halfway=half, policy=policy) == expected


def test_halfway_requires_matching_update_and_sync(tmp_path):
    plan = dict(identity="this-run")
    update = dict(plan, step=1, optimizer_updates_per_rollout_batch=1)
    sync = dict(plan, step=1, status="PASS")
    assert not race.halfway(tmp_path, plan)
    write(tmp_path / "update_1.json", update)
    assert not race.halfway(tmp_path, plan)
    for change in (dict(identity="previous"), dict(status="FAIL"), dict(step=2)):
        write(tmp_path / "sync_1.json", dict(sync, **change))
        assert not race.halfway(tmp_path, plan)
    write(tmp_path / "sync_1.json", sync)
    assert race.halfway(tmp_path, plan)
    for change in (dict(identity="previous"), dict(step=2), dict(optimizer_updates_per_rollout_batch=2)):
        write(tmp_path / "update_1.json", dict(update, **change))
        assert not race.halfway(tmp_path, plan)


class Scheduler(pbs.PBS):
    """Preserve the real PBS identity checks, gate and authorization callback."""
    def __init__(self, base):
        super().__init__(base / "calls")
        self.rows = {}
        self.cancelled = []

    def live(self, history=False, jid=None):
        return self.rows

    def command(self, args, timeout=40):
        op, jid = args
        assert op == "qdel"
        self.cancelled.append(jid)
        return ""


@pytest.fixture
def pair(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    client = Scheduler(base)
    recipe = race.calibration.recipe
    monkeypatch.setattr(recipe, "sources", lambda: "shadow-code")

    def setup(arm="single_probe", *, repair=False, **spot_changes):
        root_base = base / "repair_v1" if repair else base
        def setup_job(shadow):
            root = (root_base / "spot" if shadow else root_base) / arm
            f = root / "attempts" / "candidate"
            jid = "123.pbs1" if shadow else "122.pbs1"
            queue = "spot" if shadow else "reserved"
            name = race.SPOT_NAMES[arm] if shadow else race.NAMES[arm]["probe"]
            revision, code = next(iter(race.calibration.PROBE_RELEASES.items()))
            plan = {k: k for k in (*race.calibration.COMMON, "sampler_identity")}
            plan.update(root=str(root), arm=arm, python="/python", identity=queue, revision=revision,
                        release=str(recipe.RELEASE), sources=code)
            if shadow or repair:
                plan.update(revision=recipe.RELEASE.name, sources=recipe.sources())
            if shadow:
                plan.update(spot_changes)
            write(root / "plan.json", plan)
            req = dict(plan, plan_sha=sha(root / "plan.json"), queue=queue, stage="probe", job_name=name,
                       start=0, limit=2, folder=str(f), nodes=race.calibration.LAYOUTS[arm], hours=hours_for_arm(arm))
            write(f / "request.json", req)
            write(f / "stage.pbs", race.render(req))
            job = dict(id=jid, queue=queue, name=name, folder=str(f), request_sha=sha(f / "request.json"),
                       script_sha=sha(f / "stage.pbs"))
            write(f / "submitted.json", dict(id=jid))
            state = root / "guardian" / "state.json"
            write(state, dict(status="OPEN", job=job, stage="probe", checkpoint=0,
                              identity=plan["identity"], plan_sha=req["plan_sha"]))
            client.rows[jid] = row = dict(job_state="Q", Job_Owner=pbs.ACCOUNT + "@login1", Job_Name=name,
                                           queue=pbs.QUEUES[queue], Submit_arguments=str(f / "stage.pbs"))
            return SimpleNamespace(root=root, job=job, f=f, state=state, plan=plan, row=row, jid=jid,
                                   binding=dict(id=jid, request_sha=job["request_sha"]))

        r, s = setup_job(False), setup_job(True)
        def step(**policy):
            return race.step(root_base, arm, client, policy)

        return r, s, client, step
    return setup


def ready(spot):
    spot.row["job_state"] = "R"
    write(spot.f / "spot_ready.json", dict(spot.binding, **stamp()))


def test_repaired_race_is_single_only_with_parent_stop(pair):
    from direct_verl.control import _stopped
    r,s,client,step = pair(repair=True)
    root = r.root.parent
    assert race.race_arms(root) == ("single_probe",)
    assert race.bound(r.root, "single_probe", False)[1]["id"] == r.jid
    assert step(overlap="progress") == "wait"
    with pytest.raises((pbs.Unknown, RuntimeError)):
        race.step(root, "probe", client, {})
    write(root.parent/"STOP", {"operator":True})
    ready(s)
    assert step(overlap="progress") == "operator_stop"
    assert _stopped(r.root) and _stopped(s.root) and not client.cancelled


def test_repaired_race_rejects_another_release(pair,monkeypatch):
    r,s,client,step = pair(repair=True)
    monkeypatch.setattr(race.calibration.recipe, "sources", lambda: "changed")
    with pytest.raises((pbs.Unknown, RuntimeError), match="wrong single repair release"):
        step(overlap="progress")
    assert not client.cancelled


def test_repaired_reserved_can_proceed_without_waiting_for_dual(pair):
    r,s,client,step = pair(repair=True)
    r.row["job_state"] = "R"
    ready(s)
    assert step(overlap="progress") == "retire_spot"
    assert client.cancelled == [] and not (r.root/"STOP").exists()
    assert race.stopped_by_us(s.root, s.job)


@pytest.mark.parametrize("arm", ["single_probe", "probe"])
def test_spot_wins_only_after_terminal_and_free_leases(pair, arm):
    r, s, client, step = pair(arm)
    gate = s.f.parent / "gate.lock"
    ready(s)
    assert step() == "retire_reserved"
    assert client.cancelled == [r.jid]
    assert race.stopped_by_us(r.root, r.job)
    assert not race.stopped_by_us(r.root, dict(r.job, request_sha="wrong"))
    assert not (s.root / "STOP").exists()
    assert step() == "retire_reserved"
    assert client.cancelled == [r.jid]
    r.row["job_state"] = "F"
    for path in (r.root / "writer.lock", r.root / "guardian/writer.lock"):
        with pbs.lock(path):
            assert step() != "grant"
            assert not (s.f / "spot_grant.json").exists()
    assert not pbs.active(gate)
    assert step() == "grant"
    grant = read(s.f / "spot_grant.json")
    assert grant["retired"] == r.jid
    assert all(grant[k] == v for k, v in s.binding.items())
    assert step() == "spot_granted"
    assert read(s.f / "spot_grant.json") == grant and not pbs.active(gate)


@pytest.mark.parametrize("change", ["id", "request_sha", "stale", "future", "revoked", "spot_exit"])
def test_unhealthy_challenger_cannot_displace_reserved(pair, change):
    r, s, client, step = pair()
    ready(s)
    path = s.f / "spot_ready.json"
    if change in ("id", "request_sha"):
        write(path, dict(read(path), **{change: "foreign"}))
    elif change in ("stale", "future"):
        utc = pbs.now() + timedelta(seconds=-100 if change == "stale" else 40)
        write(path, dict(read(path), utc=utc.isoformat()))
    else:
        write(s.f / (change + ".json"), s.binding)
    assert not race.fresh(s.f, s.job)
    assert step() == "wait"
    assert not client.cancelled and not (r.root / "STOP").exists()


def test_retire_queued_spot_then_confirm_exit(pair):
    r, s, client, step = pair()
    r.row["job_state"] = "R"
    s.row["job_state"] = "H"
    write(r.f / "update_1.json", dict(identity=r.plan["identity"], step=1,
                                      optimizer_updates_per_rollout_batch=1))
    assert step(halfway="keep_reserved") == "wait"
    write(r.f / "sync_1.json", dict(identity=r.plan["identity"], step=1, status="PASS"))
    assert step() == "await_decision"
    assert step(halfway="keep_reserved") == "retire_spot"
    assert race.stopped_by_us(s.root, s.job) and read(s.f / "revoked.json")["id"] == s.jid
    assert client.cancelled == [s.jid] and not (r.root / "STOP").exists()
    s.row["job_state"] = "F"
    assert step() == "retire_spot"
    assert step() == "spot_retired"
    assert client.cancelled == [s.jid]


def test_overlap_requires_explicit_policy_and_running_spot_exits_without_qdel(pair):
    r, s, client, step = pair()
    r.row["job_state"] = "R"
    ready(s)
    assert step() == "await_decision"
    assert step(overlap="first") == "retire_spot"
    assert not client.cancelled
    assert (s.f / "revoked.json").is_file() and not (r.root / "STOP").exists()


def test_withdrawal_cannot_cancel_spot_owner(pair):
    r, s, client, step = pair()
    r.row["job_state"] = "R"
    ready(s)
    write(s.f / "owner.json", s.binding)
    with pytest.raises(pbs.Unknown):
        step(overlap="first")
    assert not client.cancelled and not (s.root / "STOP").exists()


@pytest.mark.parametrize("path", ["update_2.json", "result.json"])
def test_near_finished_reserved_is_preserved(pair, path):
    r, s, client, step = pair()
    r.row["job_state"] = "R"
    ready(s)
    write(r.f / path, dict(status="PASS"))
    assert step(overlap="spot") == "finish_in_progress"
    assert not client.cancelled and not (r.root / "STOP").exists()


def test_revalidate_running_state_under_gate_before_retirement(pair, monkeypatch):
    r, s, client, step = pair()
    ready(s)
    observe = client.observe

    def race_to_running(job):
        if job == r.job and pbs.active(s.f.parent / "gate.lock"):
            r.row["job_state"] = "R"
        return observe(job)

    monkeypatch.setattr(client, "observe", race_to_running)
    with pytest.raises(pbs.Unknown):
        step()
    assert not client.cancelled and not (r.root / "STOP").exists()


def test_revalidate_challenger_under_gate_before_grant(pair, monkeypatch):
    r, s, client, step = pair()
    ready(s)
    assert step() == "retire_reserved"
    r.row["job_state"] = "F"
    observe = client.observe

    def race_to_exit(job):
        if job == s.job and pbs.active(s.f.parent / "gate.lock"):
            write(s.f / "spot_exit.json", s.binding)
        return observe(job)

    monkeypatch.setattr(client, "observe", race_to_exit)
    with pytest.raises(pbs.Unknown):
        step()
    assert not (s.f / "spot_grant.json").exists()


def test_operator_stop_is_never_overwritten(pair):
    r, s, client, step = pair()
    ready(s)
    write(r.root / "STOP", "operator halt")
    assert step() == "operator_stop"
    assert not client.cancelled and (r.root / "STOP").read_text() == "operator halt"


@pytest.mark.parametrize("key", ["sampler_identity", "manifest_sha", "sources"])
def test_mismatched_plan_fails_closed(pair, key):
    r, s, client, step = pair(**{key: "other"})
    ready(s)
    with pytest.raises(pbs.Unknown):
        step()
    assert not client.cancelled and not (r.root / "STOP").exists()


@pytest.mark.parametrize("file", ["submitted.json", "request.json", "stage.pbs", "owner.json"])
def test_mutated_attempt_cannot_trigger_retirement(pair, file):
    r, s, client, step = pair()
    ready(s)
    write(s.f / file, dict(id="foreign"))
    with pytest.raises(pbs.Unknown):
        step()
    assert not client.cancelled and not (r.root / "STOP").exists()


@pytest.mark.parametrize("half,history,result", [(False,False,"retire_spot"),(False,True,"retire_reserved"),
                                                   (True,True,"retire_spot")])
def test_progress_policy(half,history,result):
    policy=dict(overlap="progress",repeated_admin=history)
    assert race.choose_action("R","R",ready=True,halfway=half,policy=policy)==result


def test_granted_done_ends_supervision(pair):
    r,s,client,step=pair()
    ready(s)
    assert step()=="retire_reserved"
    r.row["job_state"]="F"
    assert step()=="grant"
    write(s.state,dict(read(s.state),status="DONE"))
    assert step()=="complete"


def test_protect_active_reserved_after_pbs_transition(pair):
    r,s,client,step=pair()
    ready(s)
    write(r.f/"boot.json",r.binding)
    assert step(overlap="progress")=="reconcile"
    assert not client.cancelled


def test_arbiter_bootstrap_and_heartbeat(tmp_path, monkeypatch):
    import json
    base=tmp_path.resolve()
    write(base/"preflight_race.json",dict(enabled=True,overlap="progress",halfway="keep_reserved"))
    monkeypatch.setattr(race.time,"sleep",lambda _:write(base/"STOP",dict(reason="test")))
    race.run(base)
    record=json.loads((base/"queue_race.jsonl").read_text())
    assert record["event"]=="START_DIAGNOSTIC_RACE"
    assert record["worker"]["pid"]==read(base/"queue_race.json")["pid"]
    assert read(base/"queue_race.json")["layouts"]==dict(probe="preparing",single_probe="preparing")
    assert not pbs.active(base/"queue_race.lock")


def retired_challenger(pair, arm="single_probe", *, restart=True):
    r, s, client, _ = pair(arm)
    base = r.root.parent
    race.mark(s.root, s.job, r.job, "retire_spot", base / "queue_race.jsonl")
    for name in ("revoked.json", "retired.json"):
        write(s.f / name, dict(id=s.jid, **stamp()))
    s.row.update(job_state="F", Exit_status=271)
    write(s.state, dict(read(s.state), passed={}))
    if restart:
        r.row.update(job_state="F", Exit_status=271, comment="Job terminated by root@login2")
        report = dict(job=r.job, plan_sha=sha(r.root / "plan.json"), stage="probe", checkpoint=0,
                      reason="EXTERNAL_ROOT", pbs=dict(r.row), **stamp())
        write(r.f / "terminal.json", report)
        new = r.f.parent / "replacement"
        req = dict(read(r.f / "request.json"), folder=str(new))
        write(new / "request.json", req)
        write(new / "stage.pbs", race.render(req))
        replacement = dict(r.job, id="124.pbs1", folder=str(new), request_sha=sha(new / "request.json"),
                           script_sha=sha(new / "stage.pbs"))
        write(new / "submitted.json", dict(id=replacement["id"]))
        client.rows[replacement["id"]] = dict(r.row, job_state="Q", Exit_status=None, comment="",
                                               Submit_arguments=str(new / "stage.pbs"))
        write(r.state, dict(read(r.state), job=replacement, last_terminal=report, passed={}))
    return r, s, client


def attempt_evidence(*folders):
    return {p: p.read_bytes() for folder in folders for p in folder.rglob("*") if p.is_file()}


@pytest.mark.parametrize("arm", ["single_probe", "probe"])
def test_rearm_after_external_interruption(pair, arm):
    r, s, client = retired_challenger(pair, arm)
    prior = attempt_evidence(r.f, s.f)
    original = read(r.state)
    assert (s.root / "STOP").samefile(s.root / "queue_retirement.json")
    assert race.rearm(r.root.parent, arm, client) is True
    state = read(s.state)
    assert state["status"] == "READY" and not state.get("job")
    assert state["stage"] == "probe" and state["checkpoint"] == 0
    assert not (s.root / "STOP").exists()
    assert read(r.state) == original and not client.cancelled
    assert all(path.read_bytes() == evidence for path, evidence in prior.items())


@pytest.mark.parametrize("case", ["same_primary", "operator_stop", "owner", "mismatched_report"])
def test_rearm_fails_closed_without_new_confirmed_external_interruption(pair, case):
    r, s, client = retired_challenger(pair, restart=case != "same_primary")
    if case == "operator_stop":
        write(s.root / "STOP", dict(reason="operator halt"))
    elif case == "owner":
        write(s.f / "owner.json", s.binding)
    elif case == "mismatched_report":
        write(r.f / "terminal.json", dict(read(r.f / "terminal.json"), reason="FAIL"))
    before = attempt_evidence(r.f, s.f)
    for path in (r.state, s.state, s.root / "STOP", s.root / "queue_retirement.json"):
        before[path] = path.read_bytes()
    try:
        assert race.rearm(r.root.parent, "single_probe", client) is False
    except pbs.Unknown:
        pass
    assert all(path.read_bytes() == evidence for path, evidence in before.items())
    assert not client.cancelled
