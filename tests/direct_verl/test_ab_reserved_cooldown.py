"""Exercise cooldown with the actual Direct priority tick and a fake PBS."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import runpy
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from direct_verl import priority_control as pc
from d3_mopd.pbs import read, write, lock, Unknown
from test_priority_control import cluster  # noqa: F401

tick = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/ab_reserved_cooldown.py"))["arm_tick"]


@pytest.fixture
def cooldown(cluster, monkeypatch):
    t = cluster
    t.now = datetime(2026, 12, 22, 15, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(pc.pbs, "now", lambda: t.now)
    monkeypatch.setattr(pc, "PRIOR", None)
    t.path = t.ex / "reserved.json"
    t.term = dict(id=t.r["id"], decision="READY", checkpoint=55, reason="EXTERNAL_ROOT",
                  utc=t.now.isoformat(), start=55, exit_status=271)
    t.pause = dict(status="PAUSED", consecutive=4, last=t.term)
    write(t.path, t.pause)
    t.retry = Mock(return_value=dict(status="STANDBY", job=t.r, folder=t.r["folder"]))
    monkeypatch.setattr(pc, "submit_reserved", t.retry)
    t.tick = lambda: tick(pc, t.a, t.c)
    t.advance = lambda seconds: setattr(t, "now", t.now + timedelta(seconds=seconds))
    return t


@pytest.mark.parametrize("status,consecutive", [("PAUSED", 4), ("RETIRED", 0), ("RETIRED", 2), ("PENDING", 0)])
def test_existing_exit(cooldown, status, consecutive):
    t = cooldown
    write(t.path, dict(t.pause, status=status, consecutive=consecutive))
    t.advance(1199)
    assert t.tick()["priority"]["reserved_status"] == "PAUSED"
    t.retry.assert_not_called()
    t.advance(1)
    assert t.tick()["job"] == t.s
    t.tick()
    t.retry.assert_called_once()
    assert read(t.path)["job"] == t.r


def test_fresh_exit_with_progress_is_immediately_paused(cooldown):
    t = cooldown
    write(t.path, dict(job=t.r, status="TRAINING", consecutive=3))
    write(t.rf / "grant.json", dict(start=55))
    t.q["reserved"] = "F"
    pc.hand.advance.return_value = dict(decision="READY", checkpoint=60, reason="EXTERNAL_ROOT",
                                        exit_status=271)
    assert t.tick()["priority"]["reserved_status"] == "PAUSED"
    rs = read(t.path)
    assert rs["consecutive"] == 0 and rs["last"]["checkpoint"] == 60
    t.advance(1199)
    t.tick()
    t.retry.assert_not_called()
    t.advance(1)
    t.q["reserved"] = "Q"
    t.tick()
    t.retry.assert_called_once()


@pytest.mark.parametrize("delay", [1, 1200])
def test_spot_runs_immediately(cooldown, delay):
    t = cooldown
    t.q["spot"] = "R"
    t.advance(delay)
    assert t.tick()["status"] == "GRANTED"
    t.retry.assert_not_called()
    assert read(t.path) == t.pause


@pytest.mark.parametrize("what", ["H", "W", "guardian", "writer", "stale", "training_binding",
                                  "manual", "walltime", "utc", "unauthorized", "grant"])
def test_do_not_rearm(cooldown, monkeypatch, what):
    t = cooldown
    t.advance(3600)
    if what in ("H", "W"):
        t.q["spot"] = what
    if what == "stale":
        monkeypatch.setattr(pc, "latest", lambda a: 50)
    if what == "training_binding":
        write(t.sf / "training_binding.json", {})
    if what == "manual":
        write(t.path, dict(t.pause, reason="operator"))
    if what == "walltime":
        write(t.path, dict(t.pause, last=dict(t.term, reason="EXTERNAL_WALLTIME")))
    if what == "utc":
        write(t.path, dict(t.pause, last=dict(t.term, utc="wrong")))
    if what == "unauthorized":
        t.vc.allowed.return_value = False
    if what == "grant":
        write(t.sf / "grant.json", {})
        write(t.sf / "training_binding.json", {})
        t.vc.tick.return_value = dict(job=t.s, status="GRANTED")
    if what in ("guardian", "writer"):
        name = "guardian/writer.lock" if what == "guardian" else "writer.lock"
        with lock(pc.ROOT / t.a / name):
            t.tick()
    else:
        t.tick()
    t.retry.assert_not_called()
    assert read(t.path)["status"] == "PAUSED"


def test_unconfirmed_intent_reconciles(cooldown):
    t = cooldown
    write(t.rf / "intent.json", dict(job=t.r))
    write(t.path, dict(t.pause, status="PENDING", folder=t.r["folder"]))
    t.tick()
    t.retry.assert_called_once()
    t.c.submit.assert_not_called()


@pytest.mark.parametrize("changed", [True, False])
def test_final_qsub_guard(cooldown, changed):
    t = cooldown
    t.advance(1201)
    def attempt(a, rs, client, spot):
        write(t.path, dict(rs, folder=t.r["folder"]))
        if changed:
            t.q["spot"] = "R"
        client.submit(t.r, continuation=lambda j: True)
        return dict(job=t.r, status="STANDBY")
    t.retry.side_effect = attempt
    if changed:
        with pytest.raises(Unknown, match="changed before qsub"):
            t.tick()
        t.c.submit.assert_not_called()
        assert t.tick()["status"] == "GRANTED"
    else:
        t.tick()
        t.c.submit.assert_called_once()


def test_qualified_routing(cooldown, monkeypatch):
    t = cooldown
    dual = NS(pbs=pc.pbs, PRIOR="50b", previous=lambda: pc, BASE=pc.BASE, ROOT=pc.ROOT, read=read,
              tick=Mock(return_value={}))
    if t.a == "a":
        tick(dual, t.a, t.c)
        dual.tick.assert_called_once_with("a", t.c, qualified=True)
    else:
        assert tick(dual, t.a, t.c)["job"] == t.s
        dual.tick.assert_not_called()
