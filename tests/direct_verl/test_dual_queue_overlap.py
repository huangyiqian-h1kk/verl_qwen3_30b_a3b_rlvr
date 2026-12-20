import os
from pathlib import Path
from unittest.mock import Mock
import pytest
from d3_mopd.pbs import read, write, sha, lock, stamp, Unknown
from direct_verl import overlap, three_race, control_worker
from test_three_binding import imported
from test_three_legacy import prior
from test_three_race import race, policy, tick, boot, RESERVED, SPOT


def active_pair(race):
    g=race.g
    policy(g,migration="near_checkpoint",handover="adaptive")
    tick(g)
    j=boot(g,RESERVED)
    tick(g)
    race.row.update(job_state="R")
    meta=dict(host="host",pid=os.getpid(),**stamp())
    for path,jid in ((race.path,race.jid),(Path(j["folder"]),j["id"])):
        write(path/"boot.json",dict(id=jid,**meta))
        write(path/"owner.json",dict(id=jid,request_sha=sha(path/"request.json"),**meta))
        write(path/"worker_heartbeat.json",dict(mpi_pid=5000,**meta))
    return g, Path(j["folder"]), j["id"]


def test_roll_back_first_segment_only_for_confirmed_original(race,monkeypatch):
    g,folder,jid=active_pair(race)
    monkeypatch.setenv("PBS_JOBID",jid)
    with lock(g.directory/"writer.lock"), lock(race.old/"guardian/writer.lock"):
        state=tick(g)
        assert read(folder/"old_spot_won.json")["successor"]==race.jid
        with pytest.raises(Unknown):
            overlap.confirm_before_save(folder)
        proc=Mock(pid=5000)
        proc.poll.return_value=None
        kill=Mock()
        monkeypatch.setattr(overlap.os,"kill",kill)
        receipt=control_worker._early_yield(folder,g.request(state),proc)
        kill.assert_called_once_with(5000,15)
        assert receipt==sha(folder/"yield_intent.json")
        assert tick(g)["job"]["id"]==jid
    write(folder/"outcome.json",dict(id=jid,yield_sha=receipt))
    g.client.rows[jid].update(job_state="F",Exit_status=143)
    state=tick(g)
    assert state["legacy_won"] and not state.get("job") and not state["passed"]
    assert read(folder/"withdrawal.json")["reason"]=="WITHDRAWN_FOR_ORIGINAL"
    assert not (race.old/"STOP").exists()


def test_original_boot_between_grant_and_acceptance(race):
    g=race.g
    policy(g,migration="near_checkpoint",handover="adaptive")
    tick(g)
    j=boot(g,RESERVED)
    req=g.request(tick(g))
    race.row["job_state"]="R"
    write(race.path/"boot.json",dict(id=race.jid,**stamp()))
    assert overlap.check_grant(g,req,assigned=True) is False
    write(Path(j["folder"])/"standby_exit.json",dict(id=j["id"],reason="original_started"))
    g.client.rows[j["id"]].update(job_state="F",Exit_status=0)
    assert tick(g)["legacy_won"] and not g.load().get("job")


def test_no_save_until_retired(race):
    g=race.g
    policy(g,migration="near_checkpoint",handover="adaptive")
    tick(g)
    j=boot(g,RESERVED)
    tick(g)
    folder=Path(j["folder"])
    with pytest.raises(Unknown):
        overlap.confirm_before_save(folder)
    write(folder/"update_2.json",dict(identity=g.plan["identity"],step=2,
          optimizer_updates_per_rollout_batch=1,direct=dict(status="PASS")))
    tick(g)
    tick(g)
    overlap.confirm_before_save(folder)
    assert g.client.cancelled==[race.jid]
