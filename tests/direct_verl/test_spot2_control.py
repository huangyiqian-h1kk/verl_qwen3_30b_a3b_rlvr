"""Exercise late binding when progress advances after qsub and the two queues race."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import pytest
from d3_mopd import pbs
from direct_verl import spot_control as sc, spot_route, receipts
from test_priority_worker import campaign
from test_spot2_request import spot


@pytest.fixture
def ticket(spot, monkeypatch):
    import direct_verl

    a, root, f, info, job, req = spot
    monkeypatch.setattr(spot_route, "require", direct_verl.spot_route.require)
    monkeypatch.setattr(direct_verl, "spot_route", spot_route)
    for k in ("ROOT", "BASE", "EXEC", "REV"):
        monkeypatch.setattr(sc, k, getattr(sc.pw, k))
    monkeypatch.setattr(sc, "JOURNAL", sc.EXEC / "journal")
    monkeypatch.setattr(sc, "allowed", lambda a: True)
    monkeypatch.setattr(sc.pc, "peer", lambda a: sc.BASE / a / "peer.lock")
    monkeypatch.setattr(sc.pc, "disk_ok", lambda *args: True)
    monkeypatch.setattr(sc.pc, "latest", lambda a: req["start"] + 5)
    monkeypatch.setattr(sc.route, "verify_history", lambda a, step: dict(sampler=str(step), history={}))
    pbs.write(sc.EXEC / a / "preserved_validation.json", {})
    for name in ("boot", "standby"):
        pbs.write(f / (name + ".json"), dict(id=job["id"], pid=1, host="node", **pbs.stamp()))
    row = dict(Job_Name=info["name"], job_state="R", Resource_List=dict(nodect=2))
    client = Mock()
    client.observe.return_value = row
    client.live.return_value = {job["id"]: row}
    state = dict(job=job, status="STANDBY")
    pbs.write(sc.path(a), state)
    return a, f, state, req, client


def test_grant_latest_not_at_submission(ticket):
    a, f, s, req, client = ticket
    answer = sc.tick(a, client)
    assert answer["status"] == "GRANTED"
    assert pbs.read(f / "grant.json")["start"] == req["start"] + 5
    new = pbs.read(f / "request.json")
    sc.pw.verify_grant(new)
    assert receipts._dual_training(new)
    assert sc.tick(a, client)["status"] == "GRANTED"


@pytest.mark.parametrize("fault", ["rollback", "reserved", "other", "lease", "history", "standby"])
def test_guard_grant(ticket, fault):
    a, f, s, req, client = ticket
    if fault == "rollback":
        s["last"] = {"checkpoint": req["start"] + 10}
        pbs.write(sc.path(a), s)
    if fault == "reserved":
        pbs.write(sc.rs_path(a), dict(status="STANDBY", job={}))
    if fault == "other":
        client.live.return_value["999"] = client.observe.return_value
    if fault == "history":
        pbs.write(sc.EXEC / a / "preserved_validation.json", {"0": "bad"})
    if fault == "standby":
        (f / "standby.json").unlink()
    with pbs.lock(f.parents[1] / ("writer.lock" if fault == "lease" else "different.lock")):
        with pytest.raises((pbs.Unknown, BlockingIOError)):
            sc.grant(a, s, client)
    assert not (f / "grant.json").exists()


def test_no_retirement_in_queue(ticket, monkeypatch):
    a, f, s, req, client = ticket
    pbs.write(sc.rs_path(a), dict(status="STANDBY", job={"id": "42.pbs1"}))
    client.observe.return_value["job_state"] = "Q"
    keep = Mock()
    monkeypatch.setattr(sc, "keep_reserved", keep)
    assert sc.tick(a, client)["pbs"] == "Q"
    keep.assert_called_once()
    client.command.assert_not_called()
    assert not (f / "grant.json").exists()


def test_retire_queued_only_on_boot(ticket, monkeypatch):
    a, f, s, req, client = ticket
    rf = f.with_name("8" * 32)
    j = dict(
        id="42.pbs1",
        arm=a,
        dual_training=True,
        revision=spot_route.PRIOR,
        folder=str(rf),
        queue="reserved",
        script_sha="p",
    )
    pbs.write(sc.rs_path(a), dict(status="STANDBY", job=j))
    old = NS(pw=NS(bound=lambda a, job: rf))
    monkeypatch.setattr(sc.route, "legacy", lambda: old)
    monkeypatch.setattr(sc.hand, "_fenced", lambda *x: True)
    monkeypatch.setattr(sc.hand.receipts, "latest", lambda *x: req["start"])
    client.observe.side_effect = (
        lambda job: client.observe.return_value if job == s["job"] else {"job_state": "Q"}
    )
    sc.tick(a, client)
    client.command.assert_called_once_with(["qdel", "42.pbs1"])
    assert pbs.read(rf / "revoked.json")["id"] == j["id"] and not (f / "grant.json").exists()
    sc.tick(a, client)
    assert client.command.call_count == 1
    client.observe.side_effect = (
        lambda job: client.observe.return_value if job == s["job"] else {"job_state": "F"}
    )
    assert sc.tick(a, client)["status"] == "GRANTED"
    assert pbs.read(sc.rs_path(a))["status"] == "RETIRED"


def test_double_check_admin_reason(ticket, monkeypatch):
    a, f, s, req, client = ticket
    pbs.write(sc.rs_path(a), dict(status="TRAINING"))
    old = NS(
        allowed=lambda a: True, handle=Mock(side_effect=[dict(status="BLOCKED"), dict(status="PAUSED")])
    )
    monkeypatch.setattr(sc.route, "legacy", lambda: old)
    assert sc.keep_reserved(a, client)["status"] == "PAUSED"
    assert old.handle.call_count == 2


@pytest.mark.parametrize(
    "key,value",
    [
        ("queue", "reserved"),
        ("dual_training", False),
        ("optimized_dual", 1),
        ("limit", 201),
        ("dual_recovery", True),
        ("nodes", 3),
    ],
)
def test_production_guard(ticket, key, value):
    a, f, s, req, client = ticket
    with pytest.raises(RuntimeError):
        receipts._dual_training(dict(req, **{key: value}))
