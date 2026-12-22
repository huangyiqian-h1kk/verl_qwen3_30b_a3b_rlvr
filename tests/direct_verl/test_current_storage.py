"""Exercise the operator with local locks, fast-validation fixtures and fake PBS."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from d3_mopd import pbs
from direct_verl import val_continue as vc
from direct_verl.priority_control import policy as op
from test_val_continue import campaign  # noqa: F401


@pytest.fixture
def bound(campaign, monkeypatch):
    c = campaign
    release = c.home / "releases" / op.RELEASE
    pbs.write(release / "RELEASE_SHA", op.RELEASE)
    monkeypatch.chdir(release)
    c.base.rename(release.parents[1] / "campaigns" / ("fast_validation_" + op.RELEASE))
    monkeypatch.setattr(vc.cw, "RELEASE", release)
    c.base = vc.paths()[0]
    # The existing fixture captures the old execution path in its tick closure.
    def tick(a="a"):
        result = vc.tick(c.base / a, c.client)
        pbs.write(c.base / a / "state.json", result)
        return result
    c.tick = tick
    for a in vc.OLD:
        plan = c.old / a / "plan.json"
        pbs.write(plan, dict(pbs.read(plan), reserve_bytes=op.FLOOR, python=sys.executable))
        state = c.old / a / "guardian/state.json"
        src = pbs.read(state)
        folder = Path(src["job"]["folder"])
        req, owner = folder / "request.json", folder / "owner.json"
        pbs.write(req, dict(pbs.read(req), plan_sha=pbs.sha(plan)))
        pbs.write(owner, dict(pbs.read(owner), request_sha=pbs.sha(req)))
        src["job"]["request_sha"] = pbs.sha(req)
        pbs.write(state, dict(src, plan_sha=pbs.sha(plan)))
    vc.approve(c.digest, c.client)
    assert vc.fence(pbs.read(c.base / "admission.json"))
    c.approval = pbs.sha(c.base / "admission.json")
    c.operator = pbs.sha(op.__file__)
    c.script = c.base / ("current_storage_" + c.operator + ".py")
    c.script.write_bytes(Path(op.__file__).read_bytes())
    c.args = (c.script, c.operator, c.approval)
    monkeypatch.setattr(vc, "incremental_storage", lambda root: 10**12)
    monkeypatch.setattr(vc, "peer_usage", lambda *args: (7_500_000_000_000, []))
    c.client.headroom = 6_753_000_000_000
    return c


def test_check_is_read_only_and_bound(bound, monkeypatch):
    c = bound
    before = {p: pbs.sha(p) for p in c.home.rglob("*") if p.is_file()}
    assert op.verify(*c.args) == (c.base, c.old)
    assert before == {p: pbs.sha(p) for p in c.home.rglob("*") if p.is_file()}
    with pytest.raises(pbs.Unknown, match="Admission"):
        op.verify(c.script, c.operator, "changed")
    with pytest.raises(pbs.Unknown, match="operator"):
        op.verify(c.script, "other", c.approval)
    monkeypatch.chdir(c.home)
    with pytest.raises(pbs.Unknown, match="campaign"):
        op.verify(*c.args)


def test_rejects_changed_source_fence(bound):
    c = bound
    pbs.write(c.old / "STOP", {"replacement": "other"})
    with pytest.raises(pbs.Unknown, match="fence"):
        op.verify(*c.args)


def test_existing_queued_job_gets_original_grant_without_requeue(bound):
    c = bound
    c.client.headroom = 11 * 10**12
    state = c.tick("b")
    job = state["job"]
    folder = Path(job["folder"])
    c.client.headroom = 6_753_000_000_000
    c.ready(state)
    c.client.jobs[vc.OLD["b"]].update(job_state="F", Exit_status=-29, comment="exceeded resource walltime")
    assert c.tick("b")["waiting"] == "fresh rolling storage check"
    assert not (folder / "grant.json").exists()
    with op.admission_policy(c.base, c.old, c.operator, c.approval):
        assert c.tick("b")["waiting"]["reason"] == "source_writer_releasing"
        assert not (folder / "grant.json").exists()
        c.locks["b"].close()
        granted = c.tick("b")
        assert granted["status"] == "GRANTED" and granted["job"] == job
        request = pbs.read(folder / "request.json")
        assert request["reserve_bytes"] == op.FLOOR and request["start"] == 25
        assert request["revision"] == op.RELEASE and request["fast_validation"]
        assert pbs.read(folder / "grant.json")["id"] == job["id"]
        storage = pbs.read(folder / "standby_storage.json")
        assert storage["storage_policy"] == "current" and storage["needed"] == op.FLOOR
        assert storage["projected_needed"] == 9_500_000_000_000
        assert storage["peer"] == 7_500_000_000_000
    assert len(c.client.calls) == 1


def test_submission_and_live_disable_restore_original_threshold(bound):
    c = bound
    original = vc.storage_budget, vc.tick
    with op.admission_policy(c.base, c.old, c.operator, c.approval):
        state = c.tick()
        assert state["status"] == "STANDBY"
        marker = pbs.read(c.base / "current_storage_watch.json")
        assert marker["operator_sha"] == c.operator and marker["storage_policy"] == "current"
        c.ready(state)
        pbs.write(c.base / op.DISABLE, "")
        assert c.tick()["waiting"] == "fresh rolling storage check"
        assert c.tick("b")["waiting"] == "points or storage"
        assert not (Path(state["folder"]) / "grant.json").exists()
        disk = pbs.read(Path(state["folder"]) / "standby_storage.json")
        assert disk["storage_policy"] == "projected"
        assert disk["needed"] == disk["projected_needed"] == 9_500_000_000_000
        assert len(c.client.calls) == 1
    assert (vc.storage_budget, vc.tick) == original


def test_preserves_points_worker_floor_and_scope(bound):
    c = bound
    with op.admission_policy(c.base, c.old, c.operator, c.approval):
        c.client.headroom = op.FLOOR - 1
        assert c.tick()["waiting"] == "points or storage"
        c.client.headroom = op.FLOOR
        c.client.spent = pbs.POINT_LIMIT - 3 * 24 * pbs.RATE + 1
        assert c.tick()["waiting"] == "points or storage"
        assert not c.client.calls
        c.client.spent -= 1
        state = c.tick()
        assert state["status"] == "STANDBY"
        assert c.tick("b")["waiting"] == "points or storage"
        c.ready(state)
        c.client.headroom -= 1
        assert c.tick()["status"] == "BLOCKED"
        assert not (Path(state["folder"]) / "grant.json").exists()
        with pytest.raises(pbs.Unknown, match="Unbound"):
            vc.storage_budget(c.old / "probe", c.client, 0)
        pbs.write(c.base / "admission.json", {})
        with pytest.raises(pbs.Unknown, match="Unbound"):
            vc.storage_budget(c.old / "a", c.client, 0)


def test_supervisor_restarts_only_bound_watcher_with_existing_locks(bound, monkeypatch):
    c = bound
    def launch(argv, **kw):
        assert pbs.active(c.base / "supervisor.lock")
        assert kw["cwd"] == vc.cw.RELEASE
        assert argv == [sys.executable, "-B", "-E", "-s", "-u", str(c.script),
                        "watch", c.operator, c.approval]
        rc = 2 if popen.call_count == 1 else 0
        return SimpleNamespace(pid=100 + popen.call_count, poll=Mock(side_effect=[None, rc]), returncode=rc)
    popen = Mock(side_effect=launch)
    monkeypatch.setattr(op, "subprocess", SimpleNamespace(Popen=popen))
    monkeypatch.setattr(op, "time", SimpleNamespace(sleep=lambda _: None))
    with pbs.lock(c.base / "supervisor.lock"), pytest.raises(BlockingIOError):
        op.supervise(c.base, *c.args)
    assert not popen.called
    op.supervise(c.base, *c.args)
    assert popen.call_count == 2
    row = pbs.read(c.base / "supervisor.json")
    assert row["child"] == 102 and row["operator_sha"] == c.operator
    events = [json.loads(line) for line in (c.base / "actions.jsonl").read_text().splitlines()][-4:]
    assert [e["event"] for e in events] == ["START_WATCH", "WATCH_EXIT"] * 2
    assert all(e["utc"] and e["jst"] and e["operator_sha"] == c.operator for e in events)
    assert all(e["argv"][5] == str(c.script) for e in events[::2])


def test_existing_watcher_and_stop_prevent_launch(bound, monkeypatch):
    c = bound
    monkeypatch.setattr(op, "subprocess", SimpleNamespace(Popen=lambda *a, **kw: pytest.fail("spawned")))
    monkeypatch.setattr(op, "time", SimpleNamespace(sleep=lambda _: pbs.write(c.base / "STOP", "")))
    with pbs.lock(c.base / "watch.lock"):
        op.supervise(c.base, *c.args)
    assert not pbs.active(c.base / "supervisor.lock")
