from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest

from direct_verl import priority_control as pc
from d3_mopd.pbs import read, write, Unknown


@pytest.fixture(params=["a", "b"])
def cluster(tmp_path, monkeypatch, request):
    a = request.param
    base = tmp_path / "fast"
    root = tmp_path / "old"
    monkeypatch.setattr(pc, "BASE", base)
    monkeypatch.setattr(pc, "ROOT", root)
    ex = base / a
    write(root / a / "plan.json", dict(peer_root=str(tmp_path / "peer"), identity=a))
    write(tmp_path / "peer" / "guardian" / "controller.lock", "")
    s = dict(id="31.pbs1", name="s", folder=str(root / a / "attempts" / "1"), queue="spot", arm=a)
    r = dict(id="32.pbs1", name="r", folder=str(root / a / "attempts" / "2"), queue="reserved", arm=a)
    write(
        ex / "state.json",
        dict(job=s, retired=dict(checkpoint=50), last=dict(checkpoint=50), status="STANDBY"),
    )
    write(ex / "reserved.json", dict(job=r, folder=r["folder"], status="STANDBY"))
    q = {"spot": "Q", "reserved": "Q"}
    vc = Mock()
    vc.allowed.return_value = True
    vc.val_handoff._standby.side_effect = lambda job: q[job["queue"]] == "R"
    vc.issue.side_effect = lambda ex, st, b, c: dict(st, status="GRANTED", start=b["checkpoint"])
    monkeypatch.setattr(pc.pw, "original", lambda: vc)
    monkeypatch.setattr(pc.pw, "bound", lambda a, j: Path(j["folder"]))
    monkeypatch.setattr(pc.pw, "authorized", lambda a: True)
    monkeypatch.setattr(pc.pw, "arm_launcher", Mock())
    monkeypatch.setattr(pc, "disk_ok", lambda *a: True)
    monkeypatch.setattr(pc, "latest", lambda a: 60)
    monkeypatch.setattr(
        pc.hand,
        "advance",
        Mock(return_value=dict(decision="READY", reason="retired_for_spot", checkpoint=60)),
    )
    monkeypatch.setattr(
        pc.ve, "request", lambda ex, f, step, queue: dict(start=step, queue=queue, identity=a, job_name="r")
    )
    monkeypatch.setattr(pc.ve, "verify_request", lambda req: True)
    monkeypatch.setattr(pc.cw, "allocation", lambda req: (3, 24))
    c = Mock()
    c.observe.side_effect = lambda j: dict(job_state=q[j["queue"]])
    return SimpleNamespace(
        a=a,
        s=s,
        r=r,
        q=q,
        vc=vc,
        c=c,
        ex=ex,
        sf=Path(s["folder"]),
        rf=Path(r["folder"]),
        tick=lambda: pc.tick(a, c),
    )


def test_race_and_newer_save(cluster):
    t = cluster
    assert t.tick()["job"] == t.s
    t.q["reserved"] = "R"
    assert t.tick()["job"] == t.s
    assert read(t.rf / "grant.json")["start"] == 60
    assert not (t.sf / "grant.json").exists()
    t.q["spot"] = "R"
    pc.hand.advance.return_value = dict(decision="WAIT", reason="near_checkpoint", checkpoint=60)
    assert t.tick()["priority"]["handoff"]["reason"] == "near_checkpoint"
    assert read(t.sf / "standby_ack.json")["id"] == t.s["id"]
    pc.pw.arm_launcher.assert_not_called()
    pc.hand.advance.return_value = dict(decision="READY", reason="retired_for_spot", checkpoint=60)
    assert t.tick()["start"] == 60
    pc.pw.arm_launcher.assert_called_once_with(t.s, 60)
    assert not read(t.ex / "reserved.json").get("job")
    t.vc.issue.assert_called_once()


def test_simultaneous_start_never_grants_reserved(cluster):
    t = cluster
    t.q.update(spot="R", reserved="R")
    pc.hand.advance.return_value = dict(decision="WAIT", reason="retirement_requested", checkpoint=60)
    t.tick()
    assert not (t.rf / "grant.json").exists()
    pc.pw.arm_launcher.assert_not_called()
    t.vc.issue.assert_not_called()


def test_retirement_intent_blocks_reserved_even_if_spot_disappears(cluster):
    t = cluster
    t.q["reserved"] = "R"
    write(pc.hand.retirement_path(t.ex, t.r), dict(id=t.r["id"]))
    pc.hand.advance.return_value = dict(
        decision="WAIT", reason="retirement_pending_terminal", checkpoint=60
    )
    t.tick()
    assert pc.hand.advance.call_args.args[3] is None
    assert not (t.rf / "grant.json").exists()


def test_rollback_forbidden(cluster):
    t = cluster
    t.q["spot"] = "R"
    pc.hand.advance.return_value = dict(decision="READY", reason="retired_for_spot", checkpoint=65)
    with pytest.raises(Unknown, match="rolled back"):
        t.tick()
    pc.pw.arm_launcher.assert_not_called()


def test_reserved_exit_rearms_without_replacing_spot(cluster):
    t = cluster
    t.q["reserved"] = "F"
    pc.hand.advance.return_value = dict(decision="READY", reason="EXTERNAL_ROOT", checkpoint=60)
    assert t.tick()["job"] == t.s
    assert read(t.ex / "reserved.json")["status"] == "RETIRED"
    assert read(t.rf / "terminal.json")["reason"] == "EXTERNAL_ROOT"
    t.c.submit.assert_not_called()


def test_unresolved_intent_must_reconcile_first(cluster, monkeypatch):
    t = cluster
    t.q["spot"] = "R"
    write(t.rf / "intent.json", dict(job=t.r))
    write(t.ex / "reserved.json", dict(folder=t.r["folder"], status="PENDING"))
    monkeypatch.setattr(pc, "submit_reserved", Mock(side_effect=Unknown("ambiguous")))
    with pytest.raises(Unknown, match="ambiguous"):
        t.tick()
    pc.pw.arm_launcher.assert_not_called()
    t.vc.issue.assert_not_called()
