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
from .control_worker import NAMES, ROUTES, SPOT_NAMES, job_name, process, render

QUALIFICATION = ("qualify4", "qualify8")
RACE_QUEUES = ("spot", "reserved")


def race_enabled(g, s):
    if g.arm not in ("a", "b") or s["stage"] not in QUALIFICATION:
        return False
    flag = read(g.root.parent / "preflight_race.json")
    return isinstance(flag, dict) and flag.get("enabled") is True


def slot_key(job):
    n, queue = job["nodes"], job["queue"]
    if "three_race" in job:
        check(job["three_race"] is True and type(n) is int and n == 3 and queue in RACE_QUEUES
              and "preflight_race" not in job, "invalid three-node queue slot")
        return f"3:{queue}"
    check(type(n) is int and n in (1, 2) and queue in RACE_QUEUES, "invalid Direct slot")
    if "preflight_race" in job:
        check(job["preflight_race"] is True, "invalid qualification marker")
        return f"{n}:{queue}"
    return str(n)


def slot(g, folder, queue, n, *, preflight_race=False):
    if getattr(g, "dual_queue", False) is True:
        from .control_worker import queue_name
        check(not preflight_race and n == 3, "wrong three-node candidate")
        return dict(g.plan, queue=queue, nodes=3, hours=24, stage="train", folder=str(folder),
                    flex=True, three_race=True, job_name=queue_name(g.arm, queue), plan_sha=g.plan_sha)
    data = dict(g.plan, queue=queue, nodes=n, hours=24, stage="train", folder=str(folder),
                flex=True, job_name=job_name(g.arm, "train", n), plan_sha=g.plan_sha)
    if preflight_race:
        check(preflight_race is True and g.arm in ("a", "b"), "invalid qualification slot")
        data["preflight_race"] = True
    return data


def verify_slot(g, j):
    f = Path(j["folder"])
    check(f.resolve(strict=True).parent == g.root/"attempts" and f.resolve() == f, "foreign slot")
    slot_key(j)
    data = slot(g, f, j["queue"], j["nodes"], preflight_race=j.get("preflight_race", False))
    check(data["job_name"] == j["name"] and sha(f/"slot.json") == j["slot_sha"]
          and data == read(f/"slot.json") and render(data) == (f/"stage.pbs").read_text()
          and sha(f/"stage.pbs") == j["script_sha"], "slot drift")
    if j.get("id"):
        check(read(f/"submitted.json")["id"] == j["id"], "slot id drift")
    return data


def request(g, state, j):
    data = verify_slot(g, j)
    check(not data.get("preflight_race") or state["stage"] in QUALIFICATION,
          "qualification-only allocation cannot run formal training")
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
        check(slot_key(j) == key, "slot layout mismatch")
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
    check(slot_key(j) == key and (not j.get("preflight_race") or race_enabled(g, s)),
          "unapproved Direct grant")
    f = Path(j["folder"])
    g.verify()
    if getattr(g, "dual_queue", False) is True:
        from .overlap import check_grant
        check_grant(g, request(g,s,j))
        check(j["nodes"] == 3 and j.get("three_race") is True and
              (not s.get("spot_started") or j["queue"] == "spot"), "invalid new writer")
    else:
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
        if j.get("three_race") and j["queue"] == "spot":
            s["spot_started"] = True
        s["status"] = "OPEN"
        g.save(s)
        event(g.log,"GRANT", job=j, stage=req["stage"], start=req["start"], limit=req["limit"])


def enqueue(g,s,n,*,preflight_queue=None):
    race = preflight_queue is not None
    if race:
        check(race_enabled(g, s) and preflight_queue in RACE_QUEUES and
              can_queue(s, n, preflight_queue), "unapproved qualification race")
    key = f"{n}:{preflight_queue}" if race else str(n)
    if key in s["slots"] or key in s.get("failed_layouts",{}):
        return
    if key in s.get("defer",{}) and now() < datetime.fromisoformat(s["defer"][key]):
        return
    g.verify()
    check(n in calibration.eligible(g.root.parent), "no GPU receipt")
    preferred = ((preflight_queue,) if race else
                 ("reserved","spot") if n == 2 and g.arm == "a" else ROUTES[g.arm])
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
            for probe_name in (NAMES[arm]["probe"], SPOT_NAMES[arm]):
                if any(r["Job_Name"] == probe_name for r in jobs.values()):
                    reserve += RESERVE[arm]
        if storage["headroom"] < reserve + sibling + g.plan["reserve_bytes"]:
            return dict(reason="storage",**storage)
        for queue in queues:
            try:
                if not g.client.ready(queue):
                    continue
                if queue=="spot":
                    # A just-accepted sibling slot may not yet appear in a
                    # fresh qstat. Resolve its point exposure before adding more.
                    if race and any(j.get("id") not in live for j in
                                    [*s["slots"].values(), s.get("job") or {}] if j.get("queue") == "spot"):
                        return dict(reason="unobserved_spot_slot")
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
            data = slot(g,f,queue,n,preflight_race=race)
            write(f/"slot.json",data)
            write(f/"stage.pbs",render(data))
            j = dict(nodes=n,queue=queue,folder=str(f),name=name,
                     slot_sha=sha(f/"slot.json"),script_sha=sha(f/"stage.pbs"))
            if race:
                j["preflight_race"] = True
            s["slots"][key] = j
            g.save(s)
            def authorized(candidate):
                verify_slot(g,candidate)
                current = g.load()
                return (not g.stopped() and current["status"] not in END and
                        (not race or (race_enabled(g, current) and can_queue(current,n,queue))) and
                        current["slots"].get(key)==candidate and
                        (race or (current.get("job") or {}).get("nodes",0) < n))
            event(g.log,"SUBMIT_SLOT",job=j,checkpoint=s["checkpoint"],stage=s["stage"])
            j["id"] = g.client.submit(j,continuation=authorized)
            g.save(s)
            event(g.log,"SLOT_SUBMITTED",job=j)
            return dict(reason="submitted",id=j["id"],queue=queue)
        return dict(reason="no_eligible_queue")


def _reserved_progress(g, s):
    """Persist the first verified midpoint so a retry cannot re-open SPOT."""
    job = s["job"]
    stage = s["stage"]
    if (stage not in QUALIFICATION or job["queue"] != "reserved" or not job.get("preflight_race")
            or s.get("reserved_halfway") == stage):
        return
    step = sum(STAGES[stage]) // 2
    folder = Path(job["folder"])
    update = read(folder / f"update_{step}.json") or {}
    sync = read(folder / f"sync_{step}.json") or {}
    if (update.get("identity") == sync.get("identity") == g.plan["identity"]
            and update.get("step") == sync.get("step") == step and sync.get("status") == "PASS"
            and update.get("optimizer_updates_per_rollout_batch") == 1
            and (update.get("direct") or {}).get("status") == "PASS"):
        g.request(s)
        s["reserved_halfway"] = stage
        g.save(s)
        event(g.log, "RESERVED_HALF_COMPLETE", stage=stage, step=step, writer=job["id"],
              update_sha=sha(folder / f"update_{step}.json"), sync_sha=sha(folder / f"sync_{step}.json"))


def can_queue(s, n, queue):
    """A second allocation can only start after the active segment finishes."""
    if queue == "spot" and (s.get("reserved_halfway") == s["stage"]
                            or s.get("released_spot", {}).get(str(n)) == s["stage"]):
        return False
    writer = s.get("job")
    if not writer:
        return s["status"] == "READY"
    return (s["status"] == "OPEN" and writer.get("preflight_race") and
            ((s["stage"] == "qualify4" and n > writer["nodes"])
             or (queue == "spot" and writer["queue"] == "reserved")))


def _qualification_race(g, s, ready):
    def priority(key):
        j = s["slots"][key]
        return (RACE_QUEUES.index(j["queue"]), -j["nodes"])

    # The update+sync evidence may have arrived on the same tick as an
    # external interruption. Do not grant a slot fenced at that boundary.
    for key, j in s["slots"].items():
        if s["status"] == "READY" and j["queue"] == "spot" and not can_queue(s, j["nodes"], "spot"):
            ready.discard(key)
            revoke(g, s, key)
    if s["status"] == "READY" and ready:
        key = min(ready, key=priority)
        grant(g, s, key)
        ready.remove(key)
    if s["status"] == "OPEN":
        # No allocation in slots has a writer lease. Keep at most one running
        # successor for the 4 -> 8 restart. Never interrupt a running update.
        standby = None
        for key in sorted(s["slots"], key=priority):
            j = s["slots"][key]
            if (Path(j["folder"]) / "revoked.json").exists():
                continue
            if j["queue"] == "spot" and j.get("pbs") == "R":
                # A running standby has no writer lease. Let it exit through
                # its gate, never qdel a running job or wait idle until step 4.
                released = s.setdefault("released_spot", {})
                if released.get(str(j["nodes"])) != s["stage"]:
                    released[str(j["nodes"])] = s["stage"]
                    g.save(s)
                    event(g.log, "RELEASE_IDLE_SPOT", stage=s["stage"], writer=s["job"]["id"],
                          id=j["id"], nodes=j["nodes"])
                revoke(g, s, key)
                continue
            if (s["job"]["queue"] == "reserved" and j["queue"] == "spot"
                    and can_queue(s, j["nodes"], "spot") and j.get("pbs") in ("Q","H")):
                continue
            if can_queue(s, j["nodes"], j["queue"]) and standby is None:
                if key in ready:
                    standby = key
                continue
            revoke(g, s, key)
        if standby or s.get("reserved_halfway") == s["stage"]:
            return
    if any(not j.get("id") or not j.get("pbs") for j in s["slots"].values()):
        return dict(reason="reconcile_standby")
    layouts = sorted(calibration.eligible(g.root.parent))
    options = [(n, q) for n in layouts for q in RACE_QUEUES if can_queue(s,n,q)
               and f"{n}:{q}" not in s.get("failed_layouts", {})]
    if not options and not s.get("job") and not s["slots"]:
        s.update(status="BLOCKED", error="no eligible qualification slot after standby error")
        g.save(s)
        return
    return {f"{n}:{q}": enqueue(g,s,n,preflight_queue=q) for n,q in options
            if f"{n}:{q}" not in s["slots"]}


def advance(g,s):
    # Complete or reconcile the sole writer before considering any standby.
    if s["status"] == "OPEN":
        _reserved_progress(g, s)
        g.reconcile(s)
    ready = observe(g,s)
    if s["status"] in END:
        for key in list(s["slots"]):
            revoke(g,s,key)
        return
    race = race_enabled(g, s)
    race_keys = [k for k,j in s["slots"].items() if j.get("preflight_race")]
    if not race and (race_keys or (s.get("job") or {}).get("preflight_race")):
        # Drain all temporary slots before normal queue selection. In
        # particular a preflight B SPOT slot can never run a training step.
        for key in race_keys:
            revoke(g,s,key)
        return dict(reason="draining_qualification_slots")
    if s.get("retry_after") and now()<datetime.fromisoformat(s["retry_after"]):
        return dict(reason="external_retry_backoff")
    if race and (not s.get("job") or s["job"].get("preflight_race")) and len(race_keys) == len(s["slots"]):
        return _qualification_race(g,s,ready)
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
            if getattr(g, "dual_queue", False) is True:
                from .three_race import advance as advance_three
                summary["admission"] = advance_three(g, s)
            else:
                summary["admission"] = advance(g,s)
        summary.update(status=s["status"],stage=s["stage"],checkpoint=s["checkpoint"],
                       job_id=(s.get("job") or {}).get("id"),slots=s.get("slots",{}),
                       failed_layouts=s.get("failed_layouts",{}))
        if s.get("legacy_won") and getattr(g, "dual_queue", False) is True:
            from .three_race import original_terminal
            result=original_terminal(g,s)
            if result:
                summary.update(status=result,original_spot=True)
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
