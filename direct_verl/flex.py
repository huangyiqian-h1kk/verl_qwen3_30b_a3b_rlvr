"""Race allocations, never training writers. Only the guardian can issue a grant.

A queued slot is bound to a layout and an arm. The start, limit and checkpoint
are fixed only when the slot actually boots and its predecessor is terminal.
"""
import argparse
from datetime import datetime, timedelta
import os
from pathlib import Path
import uuid

from d3_mopd import pbs
from d3_mopd.pbs import check, event, lock, now, read, sha, stamp, write
from d3_verl.control import peer_usage
from . import calibration
from .control import Guardian, END, STAGES, spot_projection
from .control_worker import NAMES, ROUTES, job_name, process, render


def slot(g, folder, queue, n):
    return dict(g.plan, queue=queue, nodes=n, hours=24, stage="train", folder=str(folder),
                flex=True, job_name=job_name(g.arm, "train", n), plan_sha=g.plan_sha)


def verify_slot(g, j):
    f = Path(j["folder"])
    check(f.resolve(strict=True).parent == g.root/"attempts" and f.resolve() == f, "foreign slot")
    data = slot(g, f, j["queue"], j["nodes"])
    check(data["job_name"] == j["name"] and sha(f/"slot.json") == j["slot_sha"]
          and data == read(f/"slot.json") and render(data) == (f/"stage.pbs").read_text()
          and sha(f/"stage.pbs") == j["script_sha"], "slot drift")
    if j.get("id"):
        check(read(f/"submitted.json")["id"] == j["id"], "slot id drift")
    return data


def request(g, state, j):
    data = verify_slot(g, j)
    return dict(data, stage=state["stage"], start=state["checkpoint"], limit=STAGES[state["stage"]][1])


def booted(j):
    f = Path(j["folder"])
    ready = read(f/"standby.json")
    return (ready and ready["id"] == j["id"] and ready["slot_sha"] == j["slot_sha"]
            and -30 <= (now()-datetime.fromisoformat(ready["utc"])).total_seconds() <= 100
            and not (f/"revoked.json").exists() and not (f/"standby_exit.json").exists())


def remove(g, s, key, reason):
    job = s["slots"].pop(key)
    event(g.log, "RELEASE_SLOT", reason=reason, job=job)
    g.save(s)


def observe(g, s):
    """An unknown qsub outcome keeps its original slot until PBS confirms it."""
    ready = set()
    for key, j in list(s.setdefault("slots", {}).items()):
        check(str(j["nodes"]) == key and j["nodes"] in (1,2), "slot layout mismatch")
        verify_slot(g,j)
        f = Path(j["folder"])
        check(not (f/"owner.json").exists(), "standby is already a writer")
        if not j.get("id"):
            intent, rejected = read(f/"intent.json"), read(f/"rejected.json")
            if rejected or not intent:
                check(not (f/"submitted.json").exists() and not (f/"boot.json").exists()
                      and (not rejected or rejected["job"] == intent["job"] == j), "inconsistent refusal")
                if rejected:
                    s.setdefault("refusals", {})[key] = j["queue"]
                    s.setdefault("defer", {})[key] = (now()+timedelta(seconds=60)).isoformat()
                remove(g,s,key,"not submitted")
                continue
            check(intent["job"] == j, "unknown intent")
            try:
                j["id"] = g.client.reconcile(j)
            except (pbs.Unknown, RuntimeError) as exc:
                event(g.log,"UNRESOLVED_INTENT",slot=key,folder=str(f),error=repr(exc))
                continue
            g.save(s)
        try:
            row = g.client.observe(j)
        except pbs.Unknown as exc:
            event(g.log,"UNRESOLVED_STANDBY",slot=key,folder=str(f),error=repr(exc))
            j.pop("pbs",None)
            continue
        j["pbs"] = row["job_state"]
        if j["pbs"] in pbs.TERMINAL:
            write(f/"slot_terminal.json",dict(id=j["id"],pbs={k:row.get(k) for k in ("job_state","Exit_status","comment","resources_used")},**stamp()))
            unused = (f/"revoked.json").exists() or (f/"standby_exit.json").exists()
            external = str(row.get("Exit_status")) in ("-29","271","265") and any(
                x in str(row.get("comment","")).lower() for x in ("terminated by root@", "exceeded resource walltime"))
            if not unused and not external:
                s.setdefault("failed_layouts",{})[key] = dict(id=j["id"],folder=str(f),reason="standby failed")
            remove(g,s,key,"terminal without grant")
        elif (f/"revoked.json").exists():
            if j["pbs"] in ("Q","H"):
                revoke(g,s,key)
        elif j["pbs"] == "R" and booted(j):
            ready.add(key)
    g.save(s)
    return ready


def revoke(g,s,key):
    """Fence a waiting slot before qdel. Never send qdel to a writer."""
    j = s["slots"][key]
    if not j.get("id") or not j.get("pbs"):
        return
    f = Path(j["folder"])
    verify_slot(g,j)
    def allowed():
        state = g.load()
        return (state["slots"].get(key) == j and (state.get("job") or {}).get("id") != j["id"]
                and not (f/"owner.json").exists())
    with lock(f.parent/"gate.lock",wait=True):
        check(allowed(), "refuse cancellation after grant")
        if not (f/"revoked.json").exists():
            write(f/"revoked.json",dict(id=j["id"],**stamp()))
            event(g.log, "REVOKED_UNUSED_SLOT", job=j)
    # PBS validates account, queue, name and exact script again. If Q -> R
    # raced this decision, the worker sees revoked.json and exits instead.
    if j["pbs"] in ("Q","H"):
        g.client.cancel_queued(j, authorize=allowed, held_sibling=True)


def grant(g,s,key):
    j = s["slots"][key]
    f = Path(j["folder"])
    g.verify()
    check(j["nodes"] in calibration.eligible(g.root.parent), "unproven layout")
    check(not g.stopped() and s["status"] == "READY" and not s.get("job") and not g.writing()
          and g.latest() == s["checkpoint"], "outstanding writer or stale checkpoint")
    check(g.client.observe(j)["job_state"] == "R", "slot no longer running")
    with lock(f.parent/"gate.lock", wait=True):
        check(booted(j) and not (f/"owner.json").exists() and not g.stopped(), "stale standby")
        req = request(g,s,j)
        if (f/"request.json").exists():
            check(read(f/"request.json") == req,"conflicting grant")
        else:
            write(f/"request.json",req)
        j["request_sha"] = sha(f/"request.json")
        s["job"] = s["slots"].pop(key)
        s["status"] = "OPEN"
        g.save(s)
        event(g.log,"GRANT", job=j, stage=req["stage"], start=req["start"], limit=req["limit"])


def enqueue(g,s,n):
    key = str(n)
    if key in s["slots"] or key in s.get("failed_layouts",{}):
        return
    if key in s.get("defer",{}) and now() < datetime.fromisoformat(s["defer"][key]):
        return
    g.verify()
    check(n in calibration.eligible(g.root.parent), "no GPU receipt")
    preferred = ("reserved","spot") if n == 2 and g.arm == "a" else ROUTES[g.arm]
    queues = sorted(preferred,key=lambda q:q==s.get("refusals",{}).get(key))
    storage = g.client.storage()
    check((g.peer/"controller.lock").is_file(), "missing admission lock")
    with lock(g.peer/"controller.lock"):
        live = g.client.live()
        reserve, missing = peer_usage(g.peer,live)
        sibling, reason = g.sibling(live)
        if missing or reason:
            return dict(reason=reason or "peer_submission_unresolved")
        jobs = {jid:r for jid,r in live.items() if r["job_state"] not in pbs.TERMINAL}
        name = job_name(g.arm,"train",n)
        if any(r["Job_Name"] in set(NAMES[g.arm].values()) | {job_name(g.arm,"train",1)} and
               jid != (s.get("job") or {}).get("id") and
               jid not in {j.get("id") for j in s["slots"].values()} for jid,r in jobs.items()):
            return dict(reason="other_direct_job")
        from .plan import RESERVE
        for arm in ("probe","single_probe"):
            if any(r["Job_Name"] in NAMES[arm].values() for r in jobs.values()):
                reserve += RESERVE[arm]
        if storage["headroom"] < reserve + sibling + g.plan["reserve_bytes"]:
            return dict(reason="storage",**storage)
        for queue in queues:
            try:
                if not g.client.ready(queue):
                    continue
                if queue=="spot":
                    projection = spot_projection(g.client,live,g.arm,n)
                    event(g.log,"SPOT_BUDGET",**projection)
                    if not projection["allowed"]:
                        continue
            except (pbs.Unknown,RuntimeError,ValueError,OSError) as e:
                event(g.log,"QUEUE_UNKNOWN",queue=queue,error=repr(e))
                continue
            if g.stopped():
                return dict(reason="stopped")
            f = g.root/"attempts"/uuid.uuid4().hex
            f.mkdir(parents=True,exist_ok=False)
            data = slot(g,f,queue,n)
            write(f/"slot.json",data)
            write(f/"stage.pbs",render(data))
            j = dict(nodes=n,queue=queue,folder=str(f),name=name,
                     slot_sha=sha(f/"slot.json"),script_sha=sha(f/"stage.pbs"))
            s["slots"][key] = j
            g.save(s)
            def authorized(candidate):
                verify_slot(g,candidate)
                current = g.load()
                return (not g.stopped() and current["status"] not in END and
                        current["slots"].get(key)==candidate and
                        (current.get("job") or {}).get("nodes",0) < n)
            event(g.log,"SUBMIT_SLOT",job=j,checkpoint=s["checkpoint"],stage=s["stage"])
            j["id"] = g.client.submit(j,continuation=authorized)
            g.save(s)
            event(g.log,"SLOT_SUBMITTED",job=j)
            return dict(reason="submitted",id=j["id"],queue=queue)
        return dict(reason="no_eligible_queue")


def advance(g,s):
    # Complete or reconcile the sole writer before considering any standby.
    if s["status"] == "OPEN":
        g.reconcile(s)
    ready = observe(g,s)
    if s["status"] in END:
        for key in list(s["slots"]):
            revoke(g,s,key)
        return
    if s.get("retry_after") and now()<datetime.fromisoformat(s["retry_after"]):
        return dict(reason="external_retry_backoff")
    if s["status"] == "READY" and ready:
        grant(g,s,"2" if "2" in ready else "1")
    current = s.get("job",{}).get("nodes",0)
    if current == 2:
        if "1" in s["slots"]:
            revoke(g,s,"1")
        return
    if current == 1 and "2" in ready:
        # Finish the qualification segment, or yield after an ordinary complete
        # training checkpoint, then restore the latest verified native state.
        if s["stage"]=="train":
            f = Path(s["job"]["folder"])
            path = f/"handoff.json"
            j = s["slots"]["2"]
            if g.client.observe(j)["job_state"]=="R":
                with lock(f.parent/"gate.lock",wait=True):
                    if booted(j) and not g.stopped():
                        previous = read(f/"successor.json") or {}
                        write(f/"successor.json",dict(id=j["id"],folder=j["folder"],
                                                       slot_sha=j["slot_sha"],utc=now().isoformat()))
                        if not path.exists():
                            write(path,dict(identity=g.plan["identity"],attempt=f.name,from_nodes=1,to_nodes=2))
                        if previous.get("id") != j["id"]:
                            event(g.log,"HANDOFF_REQUESTED",writer=s["job"]["id"],successor=j["id"])
        return
    if any(not j.get("id") or not j.get("pbs") for j in s["slots"].values()):
        return dict(reason="reconcile_standby")
    layouts = calibration.eligible(g.root.parent)
    available = sorted(n for n in layouts if str(n) not in s.get("failed_layouts",{}))
    if not available and not current and not s["slots"]:
        s.update(status="BLOCKED",error="no eligible layout after standby error")
        g.save(s)
        return
    return {str(n):enqueue(g,s,n) for n in available if n>current and str(n) not in s["slots"]}


def tick(g):
    summary = dict(plan_sha=g.plan_sha,stopped=g.stopped())
    try:
        s = g.load()
        if not g.state.exists() and not summary["stopped"]:
            g.save(s)
        if not summary["stopped"]:
            summary["admission"] = advance(g,s)
        summary.update(status=s["status"],stage=s["stage"],checkpoint=s["checkpoint"],
                       job_id=(s.get("job") or {}).get("id"),slots=s.get("slots",{}),
                       failed_layouts=s.get("failed_layouts",{}))
        if s["status"] in END and s.get("slots"):
            summary["status"]="DRAINING"
    except BlockingIOError:
        summary["admission"]=dict(reason="lock busy")
    except Exception as exc:
        summary["error"]=repr(exc)
        event(g.log,"RECONCILE_REQUIRED",error=repr(exc))
    summary.update(process())
    write(g.directory/"heartbeat.json",summary)
    return summary


if __name__ == "__main__":
    from .standby import standby
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("standby",))
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--attempt",type=Path,required=True)
    args=parser.parse_args()
    raise SystemExit(standby(Guardian(args.root),args.attempt))
