import os
from types import SimpleNamespace

import pytest

from d3_mopd import pbs
from scripts import direct_capacity_wait as w


def test_window():
    ok = {"allowed": True}
    assert w.window(None, None, 0, ok) == (0, 0)
    assert w.window(0, 270, 300, ok) == (0, 300)
    assert w.window(0, 390, 420, ok) == (0, w.WINDOW)
    assert w.window(0, 310, 420, ok) == (420, 0)
    for failure in (None, {"allowed": False}):
        assert w.window(0, 390, 420, failure) == (None, 0)


@pytest.fixture
def case(tmp_path, monkeypatch):
    base = tmp_path / "fast"
    release = tmp_path / "frozen"
    release.mkdir()
    monkeypatch.chdir(release)
    pbs.write(release / "RELEASE_SHA", "frozen")
    monkeypatch.setattr(w.vc.cw, "RELEASE", release)
    monkeypatch.setattr(w.vc, "paths", lambda: (base, tmp_path / "old", None, None))
    monkeypatch.setattr(w.vc, "approved", lambda a: {"original": {a: a}})
    monkeypatch.setattr(w.vc, "arm_job", lambda a: a)
    pbs.write(base / "admission.json", {})
    after = {}
    for arm, jid in w.EXITS.items():
        after[arm] = dict(status="PENDING", standby_exit=dict(id=jid, granted=False), consecutive=2)
        pbs.write(base / arm / "state.json", after[arm])
    record = base / "recovery_3267390_3267391.json"
    pbs.write(record, dict(after=after, revision="frozen", admission_sha=pbs.sha(base / "admission.json")))
    return base, pbs.sha(record)


def test_reject_drift_or_other_guardian(case):
    base, digest = case
    w.bound(base, digest)
    with pbs.lock(base / "watch.lock"), pytest.raises(pbs.Unknown):
        w.bound(base, digest)
    with pytest.raises(pbs.Unknown):
        w.bound(base, "changed")
    pbs.write(base / "a/state.json", {"status": "STANDBY"})
    with pytest.raises(pbs.Unknown):
        w.bound(base, digest)


def test_transient_capacity_cannot_start_supervisor(case, monkeypatch):
    base, digest = case
    clock = [0]
    def sample(*args):
        if 330 <= clock[0] <= 334:
            raise BlockingIOError()
        return {"allowed": clock[0] != 300}
    def launch(exe, args):
        assert args[-2:] == ["direct_verl.val_continue", "supervise"]
        assert clock[0] == 784
        assert not pbs.active(base / "watch.lock") and not pbs.active(base / "supervisor.lock")
        raise SystemExit(0)
    monkeypatch.setattr(w, "sample", sample)
    monkeypatch.setattr(w, "time", SimpleNamespace(monotonic=lambda: clock[0],
                                                 sleep=lambda t: clock.__setitem__(0, clock[0] + t)))
    monkeypatch.setattr(os, "execv", launch)
    with pytest.raises(SystemExit):
        w.run(digest)
    assert pbs.read(base / "capacity_wait.json")["status"] == "EXEC"


def test_stop(case, monkeypatch):
    base, digest = case
    pbs.write(base / "STOP", "")
    monkeypatch.setattr(os, "execv", lambda *a: pytest.fail("Unexpected launch"))
    w.run(digest)
    assert pbs.read(base / "capacity_wait.json")["status"] == "STOP"


def test_account_for_reservations_and_reject_incomplete(case, monkeypatch):
    _, old, *_ = w.vc.paths()
    peer = old.parent / "peer"
    for arm in w.EXITS:
        pbs.write(old / arm / "plan.json", dict(peer_root=str(peer)))
    gate = peer / "guardian/controller.lock"
    pbs.write(gate, "")
    client = SimpleNamespace(live=lambda: {})
    def require_lock(root, obj, rows, reserve):
        assert pbs.active(gate) and root == old / "a" and obj is client
        assert reserve == 7500000000000
        return {"allowed": False}
    monkeypatch.setattr(w.vc, "budget", require_lock)
    monkeypatch.setattr(w.vc, "peer_usage", lambda p, live: (7500000000000, []))
    assert not w.sample(client, old)["allowed"]
    assert not pbs.active(gate)
    monkeypatch.setattr(w.vc, "peer_usage", lambda p, live: (0, ["pending"]))
    with pytest.raises(pbs.Unknown):
        w.sample(client, old)
    assert not pbs.active(gate)
