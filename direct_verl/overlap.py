"""Arbitrate only the first 0->4 segment while the original ticket is usable."""
from datetime import datetime
from pathlib import Path
import os
import signal
from types import SimpleNamespace

from d3_mopd import pbs
from d3_mopd.pbs import check, event, lock, now, read, sha, stamp, write
from . import three_legacy


def near_save(g,s):
    job=s.get("job")
    if not job:
        return False
    req=g.request(s)
    check(req["stage"]=="qualify4" and req["queue"]=="reserved" and req["start"]==0
          and req["limit"]==4, "Unexpected writer with original SPOT queued")
    item=read(Path(job["folder"])/"update_2.json")
    if item is None:
        return False
    check(item["identity"]==req["identity"] and item["step"]==2
          and item["optimizer_updates_per_rollout_batch"]==1 and item["direct"]["status"]=="PASS",
          "Unverified approach to first save")
    return True


def check_grant(g,req,*,assigned=False):
    if (g.directory/"legacy_retired.json").exists():
        return three_legacy.assert_retired(g)
    from .three_race import policy
    check(policy(g)["migration"]=="near_checkpoint", "Missing retirement receipt")
    if assigned:
        old,folder,token=three_legacy._bound(g)
        three_legacy._initial_reserved(g,req)
        boot=read(folder/"boot.json")
        if boot and boot["id"]==token["job"]["id"] and not (old/"STOP").exists():
            return False
        if (old/"STOP").exists():
            # A transfer can fence the original just after our grant.
            three_legacy._no_writer(old,folder,token)
            return True
        try:
            return three_legacy.assert_parallel(g,req)
        except pbs.Unknown:
            if (not (old/"STOP").exists() and not three_legacy._pristine(old,folder,token)
                    and not g.stopped()):
                return False
            raise
    return three_legacy.assert_parallel(g,req)


def confirm_before_save(folder):
    """An original that can still launch and a new checkpoint must never coexist."""
    req=read(folder/"request.json")
    if req.get("three_race") is not True:
        return
    root=folder.parents[1]
    check(req["root"]==str(root) and req["folder"]==str(folder)
          and not (folder/"old_spot_won.json").exists(),"Superseded first save")
    three_legacy.assert_retired(SimpleNamespace(root=root,plan=read(root/"plan.json")))


def yield_to_original(folder,req,proc):
    """An original 0->4 SPOT worker won before the Reserved save. Stop our own child only."""
    from .three_binding import is_race
    if not (is_race(req) and req.get("three_race") is True and req["queue"]=="reserved"
            and req["stage"]=="qualify4" and req["start"]==0 and req["limit"]==4):
        return
    root=Path(req["root"])
    try:
        with lock(folder.parent/"gate.lock"):
            state=read(root/"guardian/state.json")
            marker=read(folder/"old_spot_won.json")
            job=state["job"]
            owner=read(folder/"owner.json")
            result=read(folder/"result.json") or {}
            jid=os.environ["PBS_JOBID"]
            if not (folder==Path(req["folder"]) and folder.parent==root/"attempts"
                    and read(folder/"request.json")==req and job["folder"]==str(folder)
                    and state["status"]=="OPEN" and state["legacy_transition"]["status"]=="legacy"
                    and job["id"]==owner["id"]==marker["id"]==jid and owner["pid"]==os.getpid()
                    and job["request_sha"]==marker["request_sha"]==owner["request_sha"]==sha(folder/"request.json")
                    and state["identity"]==marker["identity"]==req["identity"]
                    and marker["successor"]==three_legacy.PIN[req["arm"]]["id"]
                    and -10 <= (now()-datetime.fromisoformat(marker["utc"])).total_seconds() <= 180
                    and not any((root/"checkpoints").glob("global_step_*"))
                    and not any(p.exists() for p in (root/"guardian/legacy_retired.json",root/"STOP",
                        root.parent/"STOP", folder/"worker_error.json", folder/"driver_done.json",
                        folder/"yield_intent.json")) and result.get("status") in (None,"RUNNING")
                    and (proc is None or proc.poll() is None)):
                return
            intent=folder/"yield_intent.json"
            write(intent,dict(original=marker,id=jid,request_sha=job["request_sha"],
                              checkpoint=0,mpi_pid=proc.pid if proc else None,**stamp()))
            if proc is not None:
                if proc.poll() is not None:
                    return
                os.kill(proc.pid,signal.SIGTERM)
            return sha(intent)
    except (KeyError,TypeError,ValueError,OSError,RuntimeError):
        return


def retiring(g,s):
    job=s["job"]
    folder=Path(job["folder"])
    if not (folder/"old_spot_won.json").exists():
        exit=read(folder/"standby_exit.json") or {}
        if exit.get("reason")!="original_started":
            return False
        check(job["id"]==exit["id"] and not (folder/"owner.json").exists(),"Unexpected ownership")
        three_legacy._initial_reserved(g,g.request(s))
        if g.client.observe(job)["job_state"] not in pbs.TERMINAL or g.writing():
            return True
        check(three_legacy.transition(g,s)=="legacy","Old launch not confirmed")
        s.pop("job")
        s.update(status="READY",legacy_won=True,withdrawal=str(folder/"standby_exit.json"))
        g.save(s)
        return True
    req=g.request(s)
    marker=read(folder/"old_spot_won.json")
    check(s["legacy_transition"]["status"]=="legacy" and s["checkpoint"]==0
          and req["stage"]=="qualify4" and req["queue"]=="reserved" and req["start"]==0
          and marker["id"]==job["id"] and marker["request_sha"]==job["request_sha"]
          and marker["identity"]==req["identity"] and marker["successor"]==three_legacy.PIN[g.arm]["id"],
          "Invalid withdrawal record")
    row=g.client.observe(job)
    if row["job_state"] not in pbs.TERMINAL:
        three_legacy.old_won(g,s)
        return True
    if g.writing():
        return True
    check(g.latest()==0 and not any((g.root/"checkpoints").glob("global_step_*")),
          "Unexpected progress in superseded attempt")
    outcome=read(folder/"outcome.json") or {}
    intent=read(folder/"yield_intent.json")
    verified=bool(intent and intent.get("original")==marker and outcome.get("id")==job["id"]
                  and outcome.get("yield_sha")==sha(folder/"yield_intent.json"))
    # This isolated attempt is never a training proof. Record failures separately
    # even if the original has already taken ownership of its independent root.
    report=dict(job=job,reason="WITHDRAWN_FOR_ORIGINAL" if verified else "SUPERSEDED_UNCONFIRMED",
                marker=marker,outcome=outcome,result=read(folder/"result.json"),checkpoint=0,
                worker_error=read(folder/"worker_error.json"),
                pbs={k:row.get(k) for k in ("job_state","Exit_status","comment")},**stamp())
    write(folder/"withdrawal.json",report)
    event(g.log,"SUPERSEDED_RESERVED",job_id=job["id"],reason=report["reason"],successor=marker["successor"])
    s.update(status="READY",legacy_won=True,withdrawal=str(folder/"withdrawal.json"))
    s.pop("job")
    g.save(s)
    return True
