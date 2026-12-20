"""Run the real three-node controller through a simulated PBS queue migration."""
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import pytest

from d3_mopd import pbs
from d3_mopd.pbs import read, sha, stamp, write
from d3_verl import control as protocol
from direct_verl import control, control_worker, plan, three_legacy
from direct_verl.three_race import RESERVED, SPOT
from test_flex_control import Scheduler
from test_three_binding import imported  # noqa: F401
from test_three_legacy import prior  # noqa: F401


class BothQueues(Scheduler):
    room = Decimal(8000)

    def ready(self, q):
        return q in ("reserved", "spot")

    def points(self):
        return Decimal(0), self.room


@pytest.fixture
def race(prior, monkeypatch):
    p = prior
    for module in (control, protocol, control_worker):
        monkeypatch.setattr(module, "RELEASE", plan.RELEASE)
    client = BothQueues(p.g.root)
    client.rows[p.jid] = p.row
    runtime = Mock()
    runtime.latest.return_value = 0
    g = control.Guardian(p.g.root, client, runtime)
    g.peer = g.root.parents[1] / "peer/guardian"
    g.peer.mkdir(parents=True)
    (g.peer / "controller.lock").touch()
    write(g.root.parent / "queue_policy.json", dict(
        revision=g.plan["revision"], plans={g.arm: g.plan_sha},
        migration="when_reserved_ready", handover="boundary"))
    p.g = g
    return p


def tick(g):
    output = g.tick()
    assert "error" not in output, output
    return g.load()


def boot(g, key):
    j = g.load()["slots"][key]
    g.client.rows[j["id"]]["job_state"] = "R"
    write(Path(j["folder"]) / "standby.json", dict(id=j["id"], slot_sha=j["slot_sha"], **stamp()))
    return j


def finish(g, step, *, handoff=False):
    j = g.load()["job"]
    folder = Path(j["folder"])
    g.client.rows[j["id"]].update(job_state="F", Exit_status=0)
    write(folder / "owner.json", dict(id=j["id"], request_sha=j["request_sha"]))
    result = dict(status="PASS", identity=g.plan["identity"], step=step)
    if handoff:
        result.update(handoff_to_nodes=3, handoff_to_queue="spot")
    write(folder / "result.json", result)
    write(folder / "outcome.json", dict(rc=0, signals=[], id=j["id"], result_sha=sha(folder / "result.json")))
    g.runtime.latest.return_value = step


def start_reserved(p):
    g = p.g
    state = tick(g)
    assert set(state["slots"]) == {RESERVED} and not g.client.cancelled
    assert state["legacy_transition"]["status"] == "queued"
    old = boot(g, RESERVED)
    state = tick(g)
    assert g.client.cancelled == [p.jid] and "job" not in state
    assert not (Path(old["folder"]) / "request.json").exists()
    state = tick(g)
    assert three_legacy.assert_retired(g)
    assert state["job"]["id"] == old["id"] and g.request(state)["start"] == 0
    return old


def test_handover_at_four_and_continue_on_spot(race):
    g = race.g
    old = start_reserved(race)
    target = boot(g, SPOT)
    assert tick(g)["job"]["id"] == old["id"]
    assert not (Path(target["folder"]) / "request.json").exists()
    assert not (Path(old["folder"]) / "handoff.json").exists()
    finish(g, 4)
    with pbs.lock(g.root / "writer.lock"):
        assert "error" in g.tick()
        assert not (Path(target["folder"]) / "request.json").exists()
    state = tick(g)
    req = g.request(state)
    assert (req["queue"], req["start"], req["limit"]) == ("spot", 4, 8)
    assert state["job"]["id"] == target["id"] and state["spot_started"]
    finish(g, 8)
    assert set(tick(g)["slots"]) == {SPOT}
    boot(g, SPOT)
    req = g.request(tick(g))
    assert (req["queue"], req["start"], req["limit"]) == ("spot", 8, 200)
    finish(g, 200)
    assert tick(g)["status"] == "DONE"
    assert g.client.cancelled == [race.jid]


def test_same_spot_ticket_across_qualifications_and_training_checkpoint(race):
    g = race.g
    start_reserved(race)
    queued = g.load()["slots"][SPOT]
    for step in (4, 8):
        finish(g, step)
        state = tick(g)
        assert state["slots"][SPOT]["id"] == queued["id"]
        writer = boot(g, RESERVED)
        assert g.request(tick(g))["start"] == step
    target = boot(g, SPOT)
    state = tick(g)
    assert state["job"]["id"] == writer["id"] and queued["id"] == target["id"]
    assert read(Path(writer["folder"]) / "handoff.json")["to_queue"] == "spot"
    assert not (Path(target["folder"]) / "request.json").exists()
    finish(g, 10, handoff=True)
    state = tick(g)
    req = g.request(state)
    assert state["last_terminal"]["reason"] == "HANDOFF" and "train" not in state["passed"]
    assert (req["queue"], req["start"], req["limit"]) == ("spot", 10, 200)
    assert state["job"]["id"] == queued["id"] and g.client.cancelled == [race.jid]


def test_original_wins_and_reserved_never_writes(race):
    g = race.g
    tick(g)
    slot = boot(g, RESERVED)
    race.row["job_state"] = "R"
    assert tick(g)["legacy_won"]
    assert not (race.old / "STOP").exists()
    assert (Path(slot["folder"]) / "revoked.json").exists()
    assert not (Path(slot["folder"]) / "request.json").exists()
    assert not g.client.cancelled and len(g.client.submitted) == 1


def test_lost_spot_submission_reconciles_without_duplicate(race):
    g = race.g
    tick(g)
    boot(g, RESERVED)
    tick(g)
    g.client.lost = True
    assert not tick(g)["slots"][SPOT].get("id")
    assert tick(g)["slots"][SPOT]["id"]
    assert len(g.client.submitted) == 2


def test_spot_budget_does_not_block_reserved(race):
    g = race.g
    g.client.room = Decimal(1)
    start_reserved(race)
    assert not tick(g)["slots"]
    assert len(g.client.submitted) == 1
    g.client.room = Decimal(8000)
    assert set(tick(g)["slots"]) == {SPOT}


def policy(g, **changes):
    path = g.root.parent / "queue_policy.json"
    write(path, dict(read(path), **changes))


def test_adaptive_waits_for_confirmed_spot_boot(race):
    g = race.g
    policy(g, handover="adaptive")
    old = start_reserved(race)
    folder = Path(old["folder"])
    target = g.load()["slots"][SPOT]
    g.client.rows[target["id"]]["job_state"] = "R"
    assert tick(g)["job"]["id"] == old["id"]
    assert not (folder / "early_handoff.json").exists()
    boot(g, SPOT)
    assert tick(g)["job"]["id"] == old["id"]
    assert read(folder / "early_handoff.json")["to_queue"] == "spot"
    assert not (Path(target["folder"]) / "request.json").exists()


def test_simultaneous_boot_spot_only(race):
    g = race.g
    policy(g, migration="replace_queued")
    assert not tick(g)["slots"]
    assert set(tick(g)["slots"]) == {SPOT, RESERVED}
    reserved = boot(g, RESERVED)
    spot = boot(g, SPOT)
    state = tick(g)
    assert state["job"]["id"] == spot["id"]
    assert (Path(reserved["folder"]) / "revoked.json").exists()
    assert not (Path(reserved["folder"]) / "request.json").exists()
    assert g.client.cancelled == [race.jid]


def test_wait_policy_does_not_cancel_or_displace_original(race):
    g = race.g
    policy(g, migration="wait")
    tick(g)
    unused = boot(g, RESERVED)
    state = tick(g)
    assert "job" not in state and not g.client.cancelled and not (race.old / "STOP").exists()
    assert (Path(unused["folder"]) / "revoked.json").exists()
    g.client.rows[unused["id"]].update(job_state="F", Exit_status=0)
    assert not tick(g)["slots"] and len(g.client.submitted) == 1


def test_unconfirmed_sibling_spot_blocks_new_spot_only(race):
    g = race.g
    sibling = g.root.parent / ("a" if g.arm == "b" else "b")
    write(sibling / "guardian/state.json", dict(slots={SPOT: dict(queue="spot")}))
    start_reserved(race)
    assert not tick(g)["slots"]
    assert len(g.client.submitted) == 1


def test_hard_failure_never_grants_waiting_spot(race):
    g = race.g
    reserved = start_reserved(race)
    spot = boot(g, SPOT)
    g.client.rows[reserved["id"]].update(job_state="F", Exit_status=1)
    assert tick(g)["status"] == "BLOCKED"
    assert (Path(spot["folder"]) / "revoked.json").exists()
    assert not (Path(spot["folder"]) / "request.json").exists()


def queue_near_checkpoint(p):
    g = p.g
    policy(g, migration="near_checkpoint", handover="adaptive")
    state = tick(g)
    assert set(state["slots"]) == {SPOT, RESERVED} and not state.get("job")
    assert all(j["nodes"] == 3 for j in state["slots"].values())
    assert len(g.client.submitted) == 2 and not g.client.cancelled
    assert p.row["job_state"] == "Q" and not (p.old / "STOP").exists()
    return state["slots"]


def near_reserved_writer(p):
    g = p.g
    slots = queue_near_checkpoint(p)
    writer = boot(g, RESERVED)
    state = tick(g)
    req = g.request(state)
    assert state["job"]["id"] == writer["id"]
    assert (req["stage"], req["queue"], req["start"], req["limit"]) == ("qualify4", "reserved", 0, 4)
    assert state["slots"][SPOT]["id"] == slots[SPOT]["id"]
    assert p.row["job_state"] == "Q" and not (p.old / "STOP").exists()
    assert not g.client.cancelled
    return writer, slots[SPOT]


def test_near_checkpoint_waits_for_reserved_second_update(race):
    g = race.g
    writer, target = near_reserved_writer(race)
    folder = Path(writer["folder"])
    for step in (1, 2):
        write(folder / f"update_{step}.json", dict(identity=g.plan["identity"], step=step,
              direct={"status": "PASS"}, optimizer_updates_per_rollout_batch=1))
        state = tick(g)
        assert state["job"]["id"] == writer["id"] and state["slots"][SPOT]["id"] == target["id"]
        assert g.client.cancelled == ([] if step == 1 else [race.jid])
    state = tick(g)
    assert three_legacy.assert_retired(g) and state["job"]["id"] == writer["id"]
    assert g.client.rows[target["id"]]["job_state"] == "Q" and len(g.client.submitted) == 2
    assert not (folder / "early_handoff.json").exists()
    finish(g, 4)
    tick(g)
    assert boot(g, SPOT)["id"] == target["id"]
    req = g.request(tick(g))
    assert (req["queue"], req["start"], req["limit"]) == ("spot", 4, 8)


def test_near_checkpoint_live_spot_takes_over_before_first_update(race, monkeypatch):
    import os
    g = race.g
    writer, target = near_reserved_writer(race)
    folder = Path(writer["folder"])
    g.client.rows[target["id"]]["job_state"] = "R"
    assert tick(g)["job"]["id"] == writer["id"] and not g.client.cancelled
    boot(g, SPOT)
    assert tick(g)["job"]["id"] == writer["id"] and g.client.cancelled == [race.jid]
    state = tick(g)
    assert three_legacy.assert_retired(g) and state["job"]["id"] == writer["id"]
    assert read(folder / "early_handoff.json")["to_queue"] == "spot"
    assert not (Path(target["folder"]) / "request.json").exists()
    # Exercise the actual pre-MPI yield and controller's terminal proof.
    monkeypatch.setenv("PBS_JOBID", writer["id"])
    write(folder / "owner.json", dict(id=writer["id"], request_sha=state["job"]["request_sha"], pid=os.getpid()))
    proof = control_worker._early_yield(folder, g.request(state))
    assert proof == sha(folder / "yield_intent.json")
    write(folder / "outcome.json", dict(rc=None, signals=[], id=writer["id"], yield_sha=proof, result_sha=None))
    g.client.rows[writer["id"]].update(job_state="F", Exit_status=0)
    state = tick(g)
    assert state["job"]["id"] == target["id"] and state["last_terminal"]["reason"] == "HANDOFF"
    assert not state["passed"] and g.request(state)["start"] == 0


def test_near_checkpoint_original_spot_wins_before_any_grant(race):
    g = race.g
    slots = queue_near_checkpoint(race)
    race.row["job_state"] = "R"
    state = tick(g)
    assert state["legacy_won"] and not state.get("job")
    assert set(g.client.cancelled) == {j["id"] for j in slots.values()}
    assert not (race.old / "STOP").exists()
    assert not tick(g)["slots"] and len(g.client.submitted) == 2


def test_near_checkpoint_simultaneous_boot_chooses_spot(race):
    g = race.g
    queue_near_checkpoint(race)
    unused = boot(g, RESERVED)
    winner = boot(g, SPOT)
    state = tick(g)
    assert g.client.cancelled == [race.jid] and not state.get("job")
    state = tick(g)
    assert three_legacy.assert_retired(g) and state["job"]["id"] == winner["id"]
    assert state["spot_started"] and g.request(state)["start"] == 0
    assert (Path(unused["folder"]) / "revoked.json").exists()
    assert not (Path(unused["folder"]) / "request.json").exists()
    assert g.client.cancelled == [race.jid]


def test_near_checkpoint_counts_original_spot_against_budget(race):
    g = race.g
    policy(g, migration="near_checkpoint", handover="adaptive")
    g.client.room = 2 * pbs.RATE * 3 * 24 - 1
    state = tick(g)
    assert set(state["slots"]) == {RESERVED} and not g.client.cancelled
    g.client.room += 1
    assert set(tick(g)["slots"]) == {RESERVED, SPOT}
    assert len(g.client.submitted) == 2 and not g.client.cancelled


def test_near_checkpoint_unverified_update_never_retires_ticket_or_saves(race):
    from direct_verl import overlap
    g = race.g
    writer, _ = near_reserved_writer(race)
    folder = Path(writer["folder"])
    write(folder / "update_2.json", dict(identity="foreign", step=2, direct={"status": "PASS"},
                                       optimizer_updates_per_rollout_batch=1))
    assert "error" in g.tick()
    assert not g.client.cancelled and not (race.old / "STOP").exists()
    with pytest.raises(RuntimeError):
        overlap.confirm_before_save(folder)
