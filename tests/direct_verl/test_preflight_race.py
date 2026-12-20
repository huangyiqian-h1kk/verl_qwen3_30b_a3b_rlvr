"""Exercise qualification candidates with the same simulated PBS as regular Direct."""
from decimal import Decimal
from pathlib import Path

import pytest

from d3_mopd import pbs
from d3_mopd.pbs import read, write, sha
from direct_verl import control, flex, standby
import test_flex_control
import test_standby


@pytest.fixture
def race():
    t = test_flex_control.FlexTest()
    t.setUp()
    try:
        t.flag = t.root.parent / "preflight_race.json"
        write(t.flag, dict(enabled=True))
        t.p.ready = lambda q: True
        t.p.points = lambda: (Decimal("0"), Decimal("8000"))
        yield t
    finally:
        t.doCleanups()


def as_b(t):
    base = t.root.parent
    t.root = base / "b"
    write(t.root / "plan.json", dict(t.g.plan, root=str(t.root), arm="b"))
    t.g = control.Guardian(t.root, t.p, t.runtime)
    t.g.sibling = lambda live: (0, None)


@pytest.mark.parametrize("arm", ["a", "b"])
def test_both_queues_for_each_approved_layout_and_unique_job(race, arm):
    if arm == "b":
        as_b(race)
    state = race.tick()
    assert set(state["slots"]) == {"1:spot", "2:spot", "1:reserved", "2:reserved"}
    assert len({j["id"] for j in state["slots"].values()}) == 4
    for key, j in state["slots"].items():
        data = flex.verify_slot(race.g, j)
        assert data["preflight_race"] and flex.slot_key(data) == key
        assert "start" not in data and "limit" not in data
        with pytest.raises(pbs.Unknown):
            flex.verify_slot(race.g, dict(j, queue="spot" if j["queue"] == "reserved" else "reserved"))
        with pytest.raises(pbs.Unknown, match="qualification-only"):
            flex.request(race.g, dict(state, stage="train"), j)
    race.tick()
    assert len(race.p.submitted) == 4


def test_tied_starts_grant_only_two_node_spot(race):
    slots = race.tick()["slots"]
    for key in slots:
        race.boot(key)
    s = race.tick()
    req = race.g.request(s)
    assert req["preflight_race"] and (req["nodes"], req["queue"]) == (2, "spot")
    assert req["stage"] == "qualify4" and (req["start"], req["limit"]) == (0, 4)
    assert not race.p.cancelled
    for key, j in slots.items():
        f = Path(j["folder"])
        assert (f / "request.json").exists() == (key == "2:spot")
        assert (f / "revoked.json").exists() == (key != "2:spot")


def test_spot_tie_before_reserved_even_if_reserved_has_more_nodes(race):
    race.tick()
    one = race.boot("1:spot")
    two = race.boot("2:reserved")
    s = race.tick()
    assert s["job"]["id"] == one["id"]
    assert not (Path(two["folder"]) / "request.json").exists()
    race.finish(4)
    req = race.g.request(race.tick())
    assert (req["start"], req["limit"], req["queue"], req["nodes"]) == (4, 8, "reserved", 2)


def test_two_node_spot_leaves_no_unused_queued_reserved_jobs(race):
    slots = race.tick()["slots"]
    spot = race.boot("2:spot")
    state = race.tick()
    assert state["job"]["id"] == spot["id"]
    assert set(race.p.cancelled) == {j["id"] for k,j in slots.items() if k != "2:spot"}
    assert not race.tick()["slots"]


def test_reserved_work_remains_until_verified_boundary(race):
    race.tick()
    reserved = race.boot("1:reserved")
    s = race.tick()
    assert s["job"]["id"] == reserved["id"]
    assert not race.p.cancelled
    spot = race.boot("2:spot")
    assert race.tick()["job"]["id"] == reserved["id"]
    successor = Path(spot["folder"])
    assert not (successor/"request.json").exists()
    assert (successor/"revoked.json").exists() and spot["id"] not in race.p.cancelled
    assert not (Path(reserved["folder"])/"handoff.json").exists()
    race.p.rows[spot["id"]].update(job_state="F", Exit_status=0)
    for _ in range(3):
        assert "2:spot" not in race.tick()["slots"]
    assert len(race.p.submitted) == 4
    race.finish(4)
    with pbs.lock(race.root/"writer.lock"):
        assert "error" in race.g.tick()
        assert not (successor/"request.json").exists()
    s = race.tick()
    assert "2:spot" in s["slots"] and s["slots"]["2:spot"]["id"] != spot["id"]
    next_spot = race.boot("2:spot")
    s = race.tick()
    assert s["job"]["id"] == next_spot["id"]
    assert s["passed"]["qualify4"]["job"]["id"] == reserved["id"]
    assert race.g.request(s)["start"] == 4
    assert reserved["id"] not in race.p.cancelled


def test_reserved_halfway_requires_both_receipts_and_resets_at_step_four(race):
    race.layouts = {1}
    state = race.tick()
    for step in (2, 6):
        queued = state["slots"]["1:spot"]
        job = race.boot("1:reserved")
        race.tick()
        folder = Path(job["folder"])
        proof = dict(step=step, identity="test", optimizer_updates_per_rollout_batch=1, direct=dict(status="PASS"))
        write(folder / f"update_{step}.json", proof)
        assert "1:spot" in race.tick()["slots"] and queued["id"] not in race.p.cancelled
        sync = folder / f"sync_{step}.json"
        write(sync, dict(step=step, identity="foreign", status="PASS"))
        race.tick()
        assert queued["id"] not in race.p.cancelled
        write(sync, dict(step=step, identity="test", status="PASS"))
        assert race.tick()["reserved_halfway"] == f"qualify{step+2}"
        assert queued["id"] in race.p.cancelled and job["id"] not in race.p.cancelled
        for _ in range(3):
            assert "1:spot" not in race.tick()["slots"]
        race.finish(step+2)
        state = race.tick()
    assert state["stage"] == "train" and state["status"] == "READY"


def test_two_node_reserved_cancels_both_queued_spot_slots_at_step_two(race):
    slots = race.tick()["slots"]
    active = race.boot("2:reserved")
    race.tick()
    queued = {slots[k]["id"] for k in ("1:spot", "2:spot")}
    assert not queued.intersection(race.p.cancelled)
    folder = Path(active["folder"])
    write(folder / "update_2.json", dict(step=2, identity="test", optimizer_updates_per_rollout_batch=1,
                                        direct=dict(status="PASS")))
    write(folder / "sync_2.json", dict(step=2, identity="test", status="PASS"))
    assert race.tick()["job"]["id"] == active["id"]
    assert queued.issubset(race.p.cancelled) and active["id"] not in race.p.cancelled
    assert race.tick()["slots"] == {}


def test_no_b_spot_promotion_even_when_job_boots_at_step_eight(race):
    as_b(race)
    race.layouts = {1}
    race.tick()
    race.boot("1:reserved")
    race.tick()
    race.finish(4)
    race.tick()
    race.boot("1:reserved")
    s = race.tick()
    assert s["stage"] == "qualify8"
    candidate = race.boot("1:spot")
    race.finish(8)
    s = race.tick()
    assert s["stage"] == "train" and not s.get("job")
    folder = Path(candidate["folder"])
    assert (folder/"revoked.json").is_file() and not (folder/"request.json").exists()
    race.p.rows[candidate["id"]].update(job_state="F", Exit_status=0)
    s = race.tick()
    assert set(s["slots"]) == {"1"} and s["slots"]["1"]["queue"] == "reserved"
    race.boot(1)
    req = race.g.request(race.tick())
    assert "preflight_race" not in req and (req["start"], req["limit"]) == (8, 200)


def test_empty_budget_does_not_block_reserved(race):
    race.p.points = lambda: (Decimal("8000"), Decimal("0"))
    assert set(race.tick()["slots"]) == {"1:reserved", "2:reserved"}


def test_point_ceiling_includes_the_first_spot_submission(race):
    # Enough points for either candidate alone, but not both.
    race.p.points = lambda: (Decimal("7200"), Decimal("8000"))
    assert set(race.tick()["slots"]) == {"1:reserved", "1:spot", "2:reserved"}


def test_new_spot_exposure_waits_for_qstat(race):
    original = race.p.live
    race.p.live = lambda history=False, jid=None: original(history, jid) if history else {}
    assert set(race.tick()["slots"]) == {"1:reserved", "1:spot", "2:reserved"}
    race.p.live = original
    assert "2:spot" in race.tick()["slots"]


def test_shadow_probe_reserves_disk_before_training(race):
    from direct_verl.plan import RESERVE
    race.p.storage = lambda: dict(headroom=RESERVE["a"] + RESERVE["probe"] - 1)
    race.p.rows["100.pbs1"] = dict(job_state="R", Job_Name=flex.SPOT_NAMES["probe"],
                                  queue=pbs.QUEUES["spot"], Resource_List=dict(nodect=2, walltime="24:00:00"))
    assert not race.tick()["slots"]


def test_lost_response_recovers_original_id(race):
    race.p.lost = True
    assert "error" in race.g.tick()
    assert len(race.p.submitted) == 1
    assert len(race.tick()["slots"]) == len(race.p.submitted) == 4


@pytest.mark.parametrize("flag", [False, "true", 1])
def test_opt_in_is_explicit(race, flag):
    write(race.flag, dict(enabled=flag))
    state = race.tick()
    assert set(state["slots"]) == {"1", "2"}
    assert all("preflight_race" not in j for j in state["slots"].values())


def test_standby_binds_to_matching_queue_and_exits_before_train():
    t = test_standby.StandbyTest()
    t.setUp()
    try:
        data = dict(t.slot, preflight_race=True)
        write(t.folder / "slot.json", data)
        write(t.folder / "stage.pbs", flex.render(data))
        pending = dict(id=t.jid, folder=str(t.folder), slot_sha=sha(t.folder / "slot.json"),
                       nodes=1, queue="reserved", preflight_race=True)
        state = dict(status="READY", stage="qualify8", slots={"1:reserved": pending})
        t.c.load.return_value = state
        def finish(_):
            assert read(t.folder / "standby.json")["id"] == t.jid
            state["stage"] = "train"
        t.sleep.side_effect = finish
        assert standby.standby(t.c, t.folder) == 0
        assert read(t.folder / "standby_exit.json")["reason"] == "qualification_finished"
        t.worker.assert_not_called()
    finally:
        t.doCleanups()
