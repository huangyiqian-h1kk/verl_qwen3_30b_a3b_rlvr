"""Oversee two queue candidates per Direct diagnostic, independently per layout.

Original Reserved attempts keep their scripts and live state. A SPOT allocation
cannot start MPI until its exact rival is terminal and both writer locks are free.
"""
import argparse
from contextlib import nullcontext
from datetime import datetime
import os
from pathlib import Path
import time

from d3_mopd import pbs
from d3_mopd.pbs import active, check, event, lock, now, read, sha, stamp, write
from direct_verl import calibration, SCALE
from direct_verl.campaign import spawn
from direct_verl.control import Guardian
from direct_verl.control_worker import NAMES, SPOT_NAMES, process, render

RUNNING = ("R","S","B")
QUEUED = ("Q","H")


def race_arms(base):
    # The repaired pair owns an independent arbiter. It must never arbitrate
    # the original two-node jobs or reuse the failed single-node attempts.
    if base.name == "speed_check":
        return tuple(SCALE)
    return ("single_probe",) if base.name == "repair_v1" else ("probe", "single_probe")


def halted(base):
    return ((base/"STOP").exists() or (base/"spot"/"STOP").exists()
            or (base.name == "repair_v1" and (base.parent/"STOP").exists()))


def choose_action(primary, secondary, *, ready, halfway, policy):
    """Decide only between two allocations of the very same diagnostic."""
    if primary == "PASS":
        return "retire_spot"
    if secondary == "PASS":
        return "complete"
    if primary == "ERROR":
        return "retire_spot"
    if secondary in pbs.TERMINAL or secondary in ("ERROR",None):
        return "inspect"
    if primary == "RETIRED":
        return "grant" if ready else "await_spot"
    if primary in pbs.TERMINAL or primary not in (*QUEUED,*RUNNING):
        return "reconcile"
    if primary in RUNNING and halfway and secondary in QUEUED:
        return {"keep_reserved":"retire_spot", "keep_spot":"retire_reserved"}.get(
            policy.get("halfway"),"await_decision")
    if not ready or secondary != "R":
        return "wait"
    if primary in QUEUED:
        return "retire_reserved"
    if policy.get("overlap")=="progress":
        return ("retire_reserved" if not halfway and policy.get("repeated_admin") is True
                else "retire_spot")
    return {"spot":"retire_reserved", "first":"retire_spot"}.get(policy.get("overlap"),"await_decision")


def fresh(f,j):
    beat=read(f/"spot_ready.json")
    return bool(beat and beat.get("id")==j["id"] and beat.get("request_sha")==j["request_sha"]
                and -30 <= (now()-datetime.fromisoformat(beat["utc"])).total_seconds() < 90
                and not any((f/name).exists() for name in ("spot_exit.json","revoked.json")))


def bound(root,arm,shadow):
    plan=read(root/"plan.json")
    state=read(root/"guardian"/"state.json") or {}
    if not plan or not state:
        return None
    check(root.resolve()==root and root.name==arm and arm in (calibration.LAYOUTS | SCALE) and
          state["identity"]==plan["identity"] and plan["arm"]==arm and plan["root"]==str(root)
          and state["plan_sha"]==sha(root/"plan.json") and state["stage"]=="probe"
          and state["checkpoint"]==0,"unbound diagnostic state")
    base = root.parent.parent if shadow else root.parent
    if arm in SCALE or base.name == "speed_check":
        check(base.name == "speed_check" and arm in SCALE and (root.parent.name == "spot") == shadow
              and plan["revision"] == calibration.recipe.RELEASE.name
              and plan["release"] == str(calibration.recipe.RELEASE)
              and plan["sources"] == calibration.recipe.sources(), "foreign scale diagnostic")
    elif base.name == "repair_v1":
        check(arm == "single_probe" and (root.parent.name == "spot") == shadow
              and plan["release"] == str(calibration.recipe.RELEASE)
              and plan["revision"] == calibration.recipe.RELEASE.name
              and plan["sources"] == calibration.recipe.sources(), "wrong single repair release")
    elif shadow:
        check(plan["release"]==str(calibration.recipe.RELEASE) and
              plan["sources"]==calibration.recipe.sources(),"wrong challenger release")
    else:
        check(calibration.PROBE_RELEASES.get(plan["revision"])==plan["sources"],
              "wrong original release")
    j=state.get("job") or (state.get("last_terminal") or {}).get("job")
    if state["status"]=="READY" or not j or not j.get("id"):
        return None
    f=Path(j["folder"])
    check(f.resolve(strict=True)==f and f.parent==root/"attempts" and
          j["queue"]==("spot" if shadow else "reserved") and
          j["name"]==(SPOT_NAMES[arm] if shadow else NAMES[arm]["probe"])
          and read(f/"submitted.json")["id"]==j["id"]
          and sha(f/"stage.pbs")==j["script_sha"] and sha(f/"request.json")==j["request_sha"],
          "unbound diagnostic attempt")
    req=read(f/"request.json")
    check(all(req[k]==v for k,v in plan.items()) and req["folder"]==str(f) and
          req["plan_sha"]==state["plan_sha"] and req["stage"]=="probe" and
          req["queue"]==j["queue"] and req["job_name"]==j["name"] and
          (req["start"],req["limit"],req["nodes"])==(0,2,(calibration.LAYOUTS | SCALE)[arm])
          and render(req)==(f/"stage.pbs").read_text(),"wrong diagnostic inputs")
    owner=read(f/"owner.json")
    if owner:
        check(owner["id"]==j["id"] and owner["request_sha"]==j["request_sha"],"wrong owner")
    return state,j,f


def halfway(f,plan):
    record=read(f/"update_1.json") or {}
    sync=read(f/"sync_1.json") or {}
    return (record.get("identity")==plan["identity"] and record.get("step")==1 and
            record.get("optimizer_updates_per_rollout_batch")==1 and
            sync.get("identity")==plan["identity"] and sync.get("status")=="PASS" and sync.get("step")==1)


def stopped_by_us(root,j):
    marker=read(root/"queue_retirement.json") or {}
    path=root/"STOP"
    return (marker.get("id")==j["id"] and marker.get("request_sha")==j["request_sha"] and
            path.exists() and read(path)==marker)


def writers(root):
    return any(x.exists() and active(x) for x in (root/"guardian"/"writer.lock",root/"writer.lock"))


def mark(root,j,other,reason,log):
    if stopped_by_us(root,j):
        return
    check(not (root/"STOP").exists(),"operator halt")
    record=dict(id=j["id"],request_sha=j["request_sha"],other=other["id"],reason=reason,**stamp())
    write(root/"queue_retirement.json",record)
    os.link(root/"queue_retirement.json",root/"STOP")
    event(log,"FENCED_DIAGNOSTIC",record=record)


def repeated_admin(root):
    """Only count verified administrator terminations of this diagnostic in the past day."""
    ids=set()
    for path in (root/"attempts").glob("*/terminal.json"):
        t=read(path)
        job=t.get("job",{})
        row=t.get("pbs",{})
        if (job.get("queue")=="reserved" and job.get("folder")==str(path.parent)
            and t.get("stage")=="probe" and t.get("plan_sha")==sha(root/"plan.json")
            and t.get("reason","").startswith("EXTERNAL_")
            and "terminated by root@" in str(row.get("comment","")).lower()
            and 0<=(now()-datetime.fromisoformat(t["utc"])).total_seconds()<=86400
            and not (path.parent/"withdrawal_sent.json").exists()):
            ids.add(job["id"])
    return len(ids)>=2


def step(base,arm,client,policy):
    check(arm in race_arms(base), "wrong layout for arbiter")
    if halted(base):
        return "operator_stop"
    root=base/arm
    spot=base/"spot"/arm
    log=base/"queue_race.jsonl"
    left=bound(root,arm,False)
    right=bound(spot,arm,True)
    if not left or not right:
        return "waiting_for_registration"
    rs,r,rf=left
    ss,s,sf=right
    one,two=read(root/"plan.json"),read(spot/"plan.json")
    check(all(one[k]==two[k] for k in (*calibration.COMMON,"sampler_identity")),
          "different diagnostic inputs")
    for path,j in ((root,r),(spot,s)):
        if (path/"STOP").exists() and not stopped_by_us(path,j):
            return "operator_stop"
    policy=dict(policy,repeated_admin=repeated_admin(root))
    if (sf/"spot_grant.json").exists():
        grant=read(sf/"spot_grant.json")
        check(grant["id"]==s["id"] and grant["request_sha"]==s["request_sha"] and
              grant["retired"]==r["id"] and stopped_by_us(root,r),"unbound grant")
        return {"DONE":"complete","BLOCKED":"spot_failed"}.get(ss["status"],"spot_granted")
    if stopped_by_us(spot,s) and (sf/"retired.json").is_file():
        return "spot_retired"
    if rs["status"]=="DONE" and ss["status"]=="DONE":
        return "complete"
    fenced=stopped_by_us(root,r)
    finished=read(rf/"retired.json")
    if finished:
        check(fenced and finished["id"]==r["id"] and finished["request_sha"]==r["request_sha"]
              and finished["state"] in pbs.TERMINAL, "wrong retired writer")
    first=finished["state"] if finished else client.observe(r)["job_state"]
    second=client.observe(s)["job_state"]
    if rs["status"]=="DONE":
        first="PASS"
    elif first in pbs.TERMINAL and fenced and not writers(root):
        if not finished:
            write(rf/"retired.json",dict(id=r["id"],request_sha=r["request_sha"],state=first,**stamp()))
        first="RETIRED"
    elif rs["status"]=="BLOCKED":
        first="ERROR"
    if ss["status"]=="DONE":
        second="PASS"
    if fenced and first in RUNNING+QUEUED and (rf/"withdrawal_sent.json").exists():
        return "retire_reserved"
    if fenced and first in RUNNING+QUEUED and (second!="R" or not fresh(sf,s)):
        return "await_spot"
    if stopped_by_us(spot,s):
        action="retire_spot"
    else:
        action=choose_action(first,second,ready=fresh(sf,s),halfway=halfway(rf,one),policy=policy)
    if fenced and action=="retire_spot":
        return "reconcile"
    if action=="grant":
        with lock(sf.parent/"gate.lock",wait=True):
            check(not halted(base) and stopped_by_us(root,r) and fresh(sf,s) and not writers(root)
                  and not (spot/"STOP").exists() and not (base/"STOP").exists()
                  and (rf/"retired.json").is_file() and client.observe(s)["job_state"]=="R" and not writers(root)
                  and fresh(sf,s) and bound(spot,arm,True)[1]["id"]==s["id"],"stale handoff")
            grant=dict(id=s["id"],request_sha=s["request_sha"],retired=r["id"],**stamp())
            write(sf/"spot_grant.json",grant)
            event(log,"SPOT_GRANTED",arm=arm,grant=grant)
    if action=="retire_spot":
        with lock(sf.parent/"gate.lock",wait=True):
            check(not (sf/"spot_grant.json").exists() and not (sf/"owner.json").exists()
                  and bound(spot,arm,True)[1]["id"]==s["id"],"cannot withdraw owner")
            mark(spot,s,r,action,log)
            if not (sf/"revoked.json").exists():
                write(sf/"revoked.json",dict(id=s["id"],**stamp()))
        if second in QUEUED:
            client.cancel_queued(s,authorize=lambda:stopped_by_us(spot,s),held_sibling=True)
        if second in pbs.TERMINAL:
            write(sf/"retired.json",dict(id=s["id"],**stamp()))
    if action=="retire_reserved":
        with lock(sf.parent/"gate.lock",wait=True):
            check(not (sf/"owner.json").exists() and not (spot/"STOP").exists() and
                  not (sf/"spot_grant.json").exists(),"unbound successor")
            r2=client.observe(r)["job_state"]
            s2=client.observe(s)["job_state"]
            check(choose_action(r2,s2,ready=fresh(sf,s),halfway=halfway(rf,one),policy=policy)==action
                  and bound(root,arm,False)[1]["id"]==r["id"] and bound(spot,arm,True)[1]["id"]==s["id"]
                  and not (base/"STOP").exists(),"withdrawal no longer authorized")
            if (rf/"update_2.json").exists() or (read(rf/"result.json") or {}).get("status") in ("PASS","FAIL"):
                return "finish_in_progress"
            if r2 in RUNNING and policy.get("overlap")!="spot" and not (
                    policy.get("overlap")=="progress" and policy["repeated_admin"] and not (rf/"update_1.json").exists()) and not (
                    s2 in QUEUED and policy.get("halfway")=="keep_spot" and halfway(rf,one)):
                return "writer_protected"
            with lock(root/"guardian"/"writer.lock") if r2 in QUEUED else nullcontext():
                if r2 in QUEUED and ((rf/"owner.json").exists() or (rf/"boot.json").exists()):
                    return "reconcile"
                confirmed=client.observe(r)["job_state"]
                if confirmed not in QUEUED or r2 not in QUEUED:
                    if confirmed not in RUNNING or r2 not in RUNNING:
                        return "reconcile"
                if (rf/"update_1.json").exists() and policy.get("overlap")=="progress":
                    return "writer_protected"
                if not fresh(sf,s):
                    return "reconcile"
                mark(root,r,s,action,log)
                if confirmed in QUEUED or (confirmed in RUNNING and r2 in RUNNING):
                    check(stopped_by_us(root,r) and bound(root,arm,False)[1]["id"]==r["id"],"owner changed")
                    event(log,"RETIRE_RESERVED",arm=arm,id=r["id"],other=s["id"],state=confirmed)
                    client.command(["qdel",r["id"]])
                    write(rf/"withdrawal_sent.json",dict(id=r["id"],**stamp()))
    return action


def rearm(base,arm,client):
    """Race an externally retried diagnostic once. Never reopen an operator STOP."""
    if arm not in race_arms(base) or halted(base):
        return False
    root=base/arm
    spot=base/"spot"/arm
    directory=spot/"guardian"
    path=directory/"state.json"
    stop=spot/"STOP"
    marker=spot/"queue_retirement.json"
    if (not stop.is_file() or stop.is_symlink() or marker.is_symlink()
            or not marker.is_file() or not stop.samefile(marker)):
        return False
    receipt=read(marker)
    if receipt.get("reason")!="retire_spot":
        return False
    left=bound(root,arm,False)
    if not left:
        return False
    rs,r,rf=left
    if (rs["status"]!="OPEN" or r["id"]==receipt.get("other") or (rf/"update_1.json").exists()
            or any((p/name).exists() for p in (base,root,root/"guardian",spot.parent,spot,directory)
                   for name in ("STOP","SUPERVISOR_STOP") if p/name!=stop)):
        return False
    previous=rs.get("last_terminal") or {}
    old=previous.get("job") or {}
    oldfolder=Path(old.get("folder","."))
    if not (old.get("queue")=="reserved" and old.get("id")==receipt.get("other")
            and oldfolder.resolve()==oldfolder and oldfolder.parent==root/"attempts"
            and previous.get("stage")=="probe" and previous.get("plan_sha")==rs["plan_sha"]
            and previous.get("reason","").startswith("EXTERNAL_")
            and (previous.get("pbs") or {}).get("job_state") in pbs.TERMINAL
            and read(oldfolder/"terminal.json")==previous
            and read(oldfolder/"submitted.json")["id"]==old["id"]
            and not (oldfolder/"withdrawal_sent.json").exists()):
        return False
    right=bound(spot,arm,True)
    if not right:
        return False
    ss,j,f=right
    if not (ss["status"]=="OPEN" and stopped_by_us(spot,j)
            and (read(f/"retired.json") or {}).get("id")==j["id"]
            and (read(f/"revoked.json") or {}).get("id")==j["id"]
            and not any((f/n).exists() for n in ("spot_grant.json","owner.json","result.json"))):
        return False
    if client.observe(j)["job_state"] not in pbs.TERMINAL or client.observe(r)["job_state"] not in QUEUED+RUNNING:
        return False
    with lock(directory/"supervisor.lock"),lock(directory/"run.lock"),lock(f.parent/"gate.lock",wait=True):
        check(not writers(spot) and stop.samefile(marker) and read(stop)==receipt and read(path)==ss
              and not (base/"STOP").exists() and not (root/"STOP").exists() and not (spot.parent/"STOP").exists()
              and (read(root/"guardian"/"state.json").get("job") or {}).get("id")==r["id"]
              and not (rf/"update_1.json").exists() and not (f/"owner.json").exists()
              and not (f/"spot_grant.json").exists(),"changed diagnostic before rearm")
        event(base/"queue_race.jsonl","REARM_SPOT",arm=arm,retired=j["id"],old_reserved=old["id"],
              successor=r["id"],reason=previous["reason"],checkpoint=0)
        write(f/"retired_state.json",ss)
        # The STOP remains linked into the attempt's own history. Moving it
        # under both controller locks leaves any crash before publication inert.
        write(path,dict(status="READY",identity=ss["identity"],plan_sha=ss["plan_sha"],
                        stage="probe",passed={},checkpoint=0,rearmed_for=r["id"]))
        stop.rename(f/"retirement_proof.json")
    return True


def run(base):
    base=base.resolve(strict=True)
    arms=race_arms(base)
    log=base/"queue_race.jsonl"
    client=pbs.PBS(log)
    with lock(base/"queue_race.lock"):
        event(log,"START_DIAGNOSTIC_RACE",worker=process(),monitor_sha=sha(Path(__file__)))
        while not halted(base):
            summary={}
            policy=read(base/"preflight_race.json") or {}
            if policy.get("enabled") is not True:
                break
            write(base/"queue_race.json",dict(status="checking",**process()))
            for arm in arms:
                try:
                    spot=base/"spot"/arm
                    if not (spot/"plan.json").is_file():
                        summary[arm]="preparing"
                        continue
                    if (spot/"STOP").exists():
                        rearm(base,arm,client)
                    if not (spot/"STOP").exists():
                        g=Guardian(spot)
                        state=g.load()
                        original=read(base/arm/"guardian"/"state.json") or {}
                        if not state.get("job") and state["status"]=="READY" and original.get("status") in ("DONE","BLOCKED"):
                            summary[arm]="complete"
                            continue
                        if state["status"] not in ("DONE","BLOCKED") and not active(g.directory/"supervisor.lock"):
                            spawn(g,log)
                    summary[arm]=step(base,arm,client,policy)
                    if summary[arm]=="spot_retired":
                        original=read(base/arm/"guardian"/"state.json") or {}
                        if original.get("status") not in ("DONE","BLOCKED"):
                            summary[arm]="watching_reserved"
                except Exception as exc:
                    summary[arm]=dict(error=repr(exc))
                    event(log,"RACE_ERROR",arm=arm,error=repr(exc))
            done=all(summary.get(arm) in ("complete","spot_retired","spot_failed") for arm in arms)
            write(base/"queue_race.json",dict(status="finished" if done else "running",layouts=summary,**process()))
            if done:
                return
            time.sleep(15)


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",type=Path,required=True)
    run(parser.parse_args().base)
