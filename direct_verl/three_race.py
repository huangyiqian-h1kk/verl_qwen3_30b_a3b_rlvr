"""Queue three nodes on both PBS routes, with one active writer per Direct arm."""
import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path
import uuid

from d3_mopd import pbs
from d3_mopd.pbs import check, event, lock, now, read, sha, write
from d3_verl.control import peer_usage
from . import flex, three_legacy
from .control import END, spot_projection
from .control_worker import THREE_NAMES, queue_name, render
from .plan import RESERVE

RESERVED = "3:reserved"
SPOT = "3:spot"


def policy(g):
    data = read(g.root.parent / "queue_policy.json")
    check(g.dual_queue and data and data["revision"] == g.plan["revision"]
          and data["plans"][g.arm] == g.plan_sha
          and data["migration"] in ("when_reserved_ready", "replace_queued", "wait", "near_checkpoint")
          and data["handover"] in ("boundary", "adaptive"), "missing queue authorization")
    return data


def enqueue(g, state, queue):
    key = "3:" + queue
    if key in state["slots"] or key in state.get("failed_layouts", {}):
        return
    delay = state.get("defer", {}).get(key)
    if delay and now() < datetime.fromisoformat(delay):
        return dict(reason="deferred")
    overlap = (policy(g)["migration"] == "near_checkpoint" and
               (state.get("legacy_transition") or {}).get("status") == "queued" and
               state["stage"]=="qualify4" and state["checkpoint"]==0)
    if queue == "spot" and not overlap:
        three_legacy.assert_retired(g)
    check(not state.get("job") or (state["job"]["queue"], queue) == ("reserved", "spot"),
          "cannot launch duplicate or lower-priority job")
    check(not state.get("spot_started") or queue == "spot", "SPOT already owns continuation")
    g.verify()
    if not g.client.ready(queue):
        return dict(reason="queue_not_started")
    disk = g.client.storage()
    check((g.peer/"controller.lock").is_file(), "missing submission lock")
    with lock(g.peer/"controller.lock"):
        live = {i:r for i,r in g.client.live().items() if r["job_state"] not in pbs.TERMINAL}
        peer, missing = peer_usage(g.peer,live)
        if missing:
            return dict(reason="peer_submission_unresolved")
        # All candidates share the same two native histories. Allow for the
        # separate two-node diagnostic while it is queued or running.
        required = peer + RESERVE["a"] + RESERVE["b"]
        if any(row["Job_Name"] == "0390_di_pack2" for row in live.values()):
            required += RESERVE["probe"]
        if disk["headroom"] < required:
            return dict(reason="storage_reserve",required=required,**disk)
        name = queue_name(g.arm, queue)
        names = {queue_name(g.arm, q) for q in pbs.QUEUES}
        known = {j.get("id") for j in [*state["slots"].values(),state.get("job") or {}]}
        legacy = (state.get("legacy_transition") or {}).get("id")
        for jid, row in live.items():
            if row["Job_Name"] in names and (jid not in known or row["Job_Name"] == name):
                return dict(reason="other_candidate",id=jid)
            if row["Job_Name"] in THREE_NAMES[g.arm].values():
                if (queue != "reserved" and not overlap) or jid != legacy or row["job_state"] != "Q":
                    return dict(reason="legacy_active",id=jid)
        if queue == "spot":
            # Don't omit an unconfirmed sibling SPOT from the point ceiling.
            other = g.root.parent / ("b" if g.arm=="a" else "a")
            peer_state = read(other / "guardian/state.json") or {}
            for j in [*peer_state.get("slots",{}).values(),peer_state.get("job") or {}]:
                if j.get("queue") == "spot" and j.get("id") not in live:
                    return dict(reason="unconfirmed_sibling_spot")
            budget = spot_projection(g.client, live, g.arm, 3, hours=24)
            event(g.log, "SPOT_BUDGET", **budget)
            if not budget["allowed"]:
                return dict(reason="points",**budget)
        if g.stopped():
            return dict(reason="stopped")
        f = g.root/"attempts"/uuid.uuid4().hex
        f.mkdir(parents=True, exist_ok=False)
        slot = flex.slot(g,f,queue,3)
        write(f/"slot.json",slot)
        write(f/"stage.pbs",render(slot))
        job = dict(nodes=3,queue=queue,folder=str(f),name=name,three_race=True,
                   slot_sha=sha(f/"slot.json"),script_sha=sha(f/"stage.pbs"))
        state["slots"][key] = job
        g.save(state)
        def allowed(candidate):
            flex.verify_slot(g,candidate)
            current=g.load()
            return (not g.stopped() and current["status"] not in END and
                    current["slots"].get(key)==candidate and not current.get("legacy_won")
                    and (not current.get("spot_started") or queue=="spot"))
        event(g.log,"SUBMIT_SLOT",job=job,checkpoint=state["checkpoint"],stage=state["stage"],
              revision=g.plan["revision"],headroom=disk["headroom"],required=required)
        job["id"]=g.client.submit(job, continuation=allowed)
        g.save(state)
        event(g.log,"SLOT_SUBMITTED",job=job)
        return dict(reason="submitted",id=job["id"],queue=queue)


def successor(g,s):
    opts=policy(g)
    job=s["job"]
    target=s["slots"][SPOT]
    check(job["queue"]=="reserved" and target["queue"]=="spot" and
          target["id"]!=job["id"],"handover queues changed")
    g.request(s)
    flex.verify_slot(g,target)
    check(g.client.observe(target)["job_state"]=="R","waiting for live SPOT")
    folder=Path(job["folder"])
    with lock(folder.parent/"gate.lock",wait=True):
        check(not g.stopped() and flex.booted(target) and not (Path(target["folder"])/"owner.json").exists(),
              "successor stopped or stale")
        previous=read(folder/"successor.json") or {}
        write(folder/"successor.json",dict(id=target["id"],folder=target["folder"],
                                          slot_sha=target["slot_sha"],utc=now().isoformat()))
        signal=dict(identity=g.plan["identity"],attempt=folder.name,from_nodes=3,
                    to_nodes=3,from_queue="reserved",to_queue="spot")
        markers = ["handoff.json"] if s["stage"] == "train" else []
        if opts["handover"] == "adaptive":
            markers.append("early_handoff.json")
        for name in markers:
            if not (folder/name).exists():
                write(folder/name,signal)
            else:
                check(read(folder/name)==signal,"conflicting handoff")
        if previous.get("id")!=target["id"]:
            event(g.log,"HANDOVER_REQUESTED",writer=job["id"],successor=target["id"],stage=s["stage"],
                  last_start=s["checkpoint"],policy=opts["handover"])


def drain(g,s):
    for key in list(s["slots"]):
        flex.revoke(g,s,key)


def advance(g,s):
    opts=policy(g)
    if s["status"]=="OPEN":
        from .overlap import retiring
        if retiring(g,s):
            flex.observe(g,s)
            drain(g,s)
            return dict(reason="retiring_reserved_for_original")
        g.reconcile(s)
    ready=flex.observe(g,s)
    if s["status"] in END:
        drain(g,s)
        return dict(reason="terminal")
    if s.get("legacy_won"):
        from .legacy_continuation import advance as continue_original
        drain(g,s)
        return continue_original(g,s)
    # Before step 2 only the isolated first Reserved segment may run
    # alongside a queued original. Its first save requires old retirement.
    overlap=opts["migration"]=="near_checkpoint"
    previous=(s.get("legacy_transition") or {}).get("status")
    migrate=opts["migration"]=="replace_queued" or (
        opts["migration"]=="when_reserved_ready" and (RESERVED in ready or
        (s.get("legacy_transition") or {}).get("status") == "transition"))
    if overlap and previous not in ("retired","legacy"):
        from .overlap import near_save
        migrate=(previous=="transition" or SPOT in ready or near_save(g,s))
    transition=three_legacy.transition(g,s,replace=migrate)
    if transition=="legacy":
        if overlap and s.get("job"):
            drain(g,s)
            three_legacy.old_won(g,s)
            return dict(reason="original_spot_starting")
        check(not s.get("job") and s["checkpoint"]==0,"two generations of training")
        s["legacy_won"]=True
        g.save(s)
        drain(g,s)
        return dict(reason="original_spot_running")
    if transition=="transition":
        return dict(reason="settling_original_spot")
    if transition=="queued" and not overlap:
        check(not s.get("job") and s["checkpoint"]==0 and SPOT not in s["slots"],
              "original SPOT still present")
        if opts["migration"]=="wait":
            if RESERVED in ready:
                s["wait_expired"] = True
                g.save(s)
                flex.revoke(g,s,RESERVED)
            if s.get("wait_expired"):
                return dict(reason="waiting_for_policy")
        return enqueue(g,s,"reserved") or dict(reason="original_spot_and_reserved_queued")
    check(transition=="retired" or (transition=="queued" and overlap and SPOT not in ready),
          "unknown predecessor state")
    if s["status"]=="READY" and ready and not g.writing():
        key=SPOT if SPOT in ready else RESERVED
        if key==SPOT or not s.get("spot_started"):
            flex.grant(g,s,key)
            ready.remove(key)
    if s.get("spot_started") and RESERVED in s["slots"]:
        flex.revoke(g,s,RESERVED)
    if s.get("job",{}).get("queue")=="spot":
        return dict(reason="spot_active")
    if s.get("job") and SPOT in ready:
        successor(g,s)
        return dict(reason="waiting_for_reserved_checkpoint")
    if s.get("retry_after") and now()<datetime.fromisoformat(s["retry_after"]):
        return dict(reason="external_retry_backoff")
    if any(not j.get("id") or not j.get("pbs") for j in s["slots"].values()):
        return dict(reason="reconcile_standby")
    result={}
    for queue in (("reserved","spot") if transition=="queued" else ("spot","reserved")):
        if queue=="reserved" and (s.get("spot_started") or s.get("job")):
            continue
        key="3:"+queue
        if key not in s["slots"]:
            try:
                result[queue]=enqueue(g,s,queue)
            except BlockingIOError:
                result[queue]=dict(reason="shared_lock_busy")
            except pbs.Unknown as exc:
                result[queue]=dict(reason="unresolved",error=repr(exc))
                event(g.log,"SUBMISSION_UNRESOLVED",queue=queue,error=repr(exc))
    if s.get("failed_layouts"):
        result["failed"]=s["failed_layouts"]
        if not s.get("job") and not s["slots"] and (s.get("spot_started") or
                all(key in s["failed_layouts"] for key in (RESERVED, SPOT))):
            s.update(status="BLOCKED",error="no usable queue after standby error")
            g.save(s)
    return result


def original_terminal(g,state):
    """The winning SPOT's original result stays solely in the original run."""
    if not state.get("legacy_won") or state.get("slots"):
        return None
    check(not state.get("job") and state["checkpoint"] == 0, "unexpected new trajectory")
    old, _, token = three_legacy._bound(g)
    status = three_legacy._state(old,token)["status"]
    return status if status in END else None


def run(base):
    from .campaign import permitted, spawn
    from .control import Guardian
    from .control_worker import RELEASE, process
    from .three_binding import PREFIX
    base=Path(base).resolve(strict=True)
    check(base == RELEASE.parents[1] / "campaigns" / (PREFIX+RELEASE.name), "wrong race path")
    log=base/"events.jsonl"
    with lock(base/"campaign.lock"):
        controllers=[Guardian(base/arm) for arm in ("a","b")]
        # Verify both plans and predecessor bindings before starting either arm.
        for g in controllers:
            policy(g)
            g.load()
            three_legacy._bound(g)
        event(log,"RACE_START",argv=sys.argv,revision=RELEASE.name,policy=policy(controllers[0]),pid=os.getpid())
        while not (base/"STOP").exists():
            summary={}
            for g in controllers:
                try:
                    if not permitted(base,g.root):
                        summary[g.arm]="STOPPED"
                        continue
                    policy(g)
                    state=g.load()
                    status=original_terminal(g,state) or state["status"]
                    if status in END and state.get("slots"):
                        status="DRAINING"
                    if status not in END:
                        spawn(g,log)
                    if state.get("legacy_won") and status not in END:
                        status="ORIGINAL_SPOT"
                    summary[g.arm]=status
                except Exception as exc:
                    summary[g.arm]="ERROR"
                    event(log,"ARM_ERROR",arm=g.arm,error=repr(exc))
            status="RUNNING"
            if all(v in END or v=="STOPPED" for v in summary.values()):
                status="DONE" if set(summary.values())=={"DONE"} else "HALTED"
            write(base/"campaign.json",dict(status=status,stages=summary,revision=RELEASE.name,**process()))
            if status!="RUNNING":
                return
            time.sleep(40)
        write(base/"campaign.json",dict(status="STOPPED",revision=RELEASE.name,**process()))


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",type=Path,required=True)
    run(parser.parse_args().base)
