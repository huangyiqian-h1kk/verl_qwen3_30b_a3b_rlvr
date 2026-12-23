"""One way transfer of the two active SPOT owners to two-node Reserved training."""
from datetime import datetime
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

from d3_mopd import pbs
from d3_mopd.pbs import active, check, event, lock, read, sha, stamp, write
from . import priority_control as pc, dual_route as route, dual_retry, receipts
from .priority_control import pw, hand, BASE, EXEC, ROOT, REV

JOURNAL = EXEC / "direct_reserved.jsonl"
LEASES = ("guardian/writer.lock", "writer.lock")
MODE = route.MODE
DELAY = 1200
STOP = route.OLD / "STOP"
POLICY = dict(replacement=str(EXEC), mode=MODE, targets=route.TARGET, source=route.SOURCE)
ARGS = [sys.executable, "-B", "-s", "-E", "-u", "-m", "direct_verl.dual_reserved"]


def metadata():
    return dict(
        pc.metadata(),
        mode=MODE,
        reserved_root_retry_seconds=DELAY,
        targets=route.TARGET,
        handoff_revision=REV,
    )


def allowed(a):
    return (
        read(STOP) == POLICY
        and not pc.stopped()
        and hand._fenced(ROOT / a, BASE / a)
        and route.require(a)
        and pw.original().allowed(a)
    )


def source(a, state):
    job = state["job"]
    check(
        job["id"] == route.SOURCE[a]
        and job["queue"] == "spot"
        and job["arm"] == a
        and job["name"] == pw.cw.THREE_NAMES[a]["train"],
        "Wrong SPOT source",
    )
    old = pc.previous().pw
    f = old.bound(a, job)
    req = read(f / "training_request.json")
    grant, owner = read(f / "grant.json"), read(f / "owner.json")
    check(
        f.name == route.ATTEMPT[a]
        and req["root"] == str(ROOT / a)
        and req["arm"] == a
        and req["folder"] == str(f)
        and req["revision"] == pc.PRIOR
        and req["nodes"] == 3
        and req["identity"] == read(ROOT / a / "plan.json")["identity"]
        and req["start"] == grant["start"]
        and req["queue"] == "spot"
        and read(f / "training_binding.json") == old.binding(job, req)
        and grant["id"] == owner["id"] == job["id"]
        and owner["request_sha"] == grant["request_sha"] == sha(f / "request.json"),
        "Unverified SPOT owner",
    )
    return f, req


def precheck(client):
    check(not STOP.exists() and not pc.stopped(), "Already switched or stopped")
    for k in ("supervisor", "heartbeat"):
        h = read(BASE / (k + ".json"))
        check(
            h["revision"] == route.PREVIOUS
            and h["handoff_revision"] == route.OPERATOR
            and hand.vh._fresh(h, 300),
            "Previous controller changed",
        )
    live = client.live()
    for a in "ba":
        state, rs = read(BASE / a / "state.json"), read(BASE / a / "reserved.json")
        f, req = source(a, state)
        row = pbs.validate(state["job"], live[route.SOURCE[a]])
        check(
            row["job_state"] == "R"
            and pbs.nodes_for(row) == 3
            and state["status"] == "TRAINING"
            and not rs.get("job")
            and rs["status"] == "RETIRED"
            and hand._fenced(ROOT / a, BASE / a)
            and all(active(ROOT / a / k) for k in LEASES)
            and all(
                j["Job_Name"] not in (pw.cw.DUAL_TRAIN_NAMES[a], req["job_name"] + "r")
                for j in live.values()
                if j["job_state"] not in pbs.TERMINAL
            ),
            "Unexpected active allocation",
        )
        proof = route.admission(a)
        slot = ROOT / a / "attempts" / ("0" * 32)
        target = route.TARGET[a]
        restored = pw.ve.request(EXEC / a, slot, target, queue="reserved", dual_training=True)
        pw.ve.verify_request(restored)
        allowed_diff = {
            "execution",
            "execution_sha",
            "folder",
            "sources",
            "release",
            "revision",
            "start",
            "job_name",
            "dual_training",
            "nodes",
            "queue",
        }
        recipe = lambda d: {k: v for k, v in d.items() if k not in allowed_diff}
        check(
            recipe(req) == recipe(restored) and pw.cw.allocation(restored) == (2, 24),
            "Training recipe changed",
        )
        path = route.route(a)
        if not path.exists():
            write(path, proof)
        print(
            a,
            "route",
            route.require(a),
            "current",
            pc.latest(a),
            "target",
            target,
            "SPOT",
            route.SOURCE[a],
            "phase",
            hand.vh._phases(f)[-1],
            "Reserved",
            restored["job_name"],
            flush=True,
        )


def safe(a, f, req):
    root = ROOT / a
    if (
        not all(active(root / k) for k in LEASES)
        or (f / "worker_error.json").exists()
        or (read(f / "result.json") or {}).get("status") != "RUNNING"
    ):
        return None
    step = pc.latest(a)
    if step < route.TARGET[a]:
        return None
    progress = hand._generation(root, req, step)
    if not progress or progress["completed"] != step:
        return None
    proof = receipts.boundary(root, req, step)
    check(
        proof["source_attempt"] == f.name
        and proof["loaded_step"] == req["start"]
        and not any(e["event"] == "ERROR" for e in hand.vh._phases(f))
        and read(f / f"update_{step}.json")["optimizer_updates_per_rollout_batch"] == 1,
        "Incomplete boundary",
    )
    return dict(
        progress,
        checkpoint=step,
        sampler=proof["sampler"]["sha256"],
        marker=sha(root / "checkpoints" / f"global_step_{step}" / "mopd_complete.json"),
        validation=sha(root / "validation" / f"step_{step//10*10}.json"),
    )


def drain(a, state, client, row):
    """Only qdel our pinned, still-running SPOT after publication. Never repeat an intent."""
    job = state["job"]
    f, req = source(a, state)
    root, base = ROOT / a, BASE / a
    path = EXEC / a / "spot_retirement.json"
    intent = read(path)
    check(allowed(a) and pbs.nodes_for(row) == 3, "Source no longer eligible")
    if row["job_state"] not in pbs.TERMINAL:
        if intent or row["job_state"] != "R":
            return False
        ready = safe(a, f, req)
        if not ready:
            return False
        check(client.observe(job)["job_state"] == "R", "SPOT changed state")
        with lock(base / "retirement.lock"), lock(f.parent / "gate.lock"):
            check(
                allowed(a)
                and state == read(base / "state.json")
                and source(a, state) == (f, req)
                and not path.exists()
                and safe(a, f, req) == ready,
                "Checkpoint no longer idle",
            )
            write(
                path,
                dict(
                    **ready,
                    id=job["id"],
                    arm=a,
                    folder=str(f),
                    request_sha=sha(f / "request.json"),
                    revision=REV,
                    **stamp(),
                ),
            )
        client.command(["qdel", job["id"]])
        write(EXEC / a / "qdel_ok.json", dict(id=job["id"], intent_sha=sha(path), **stamp()))
        return False
    if any(active(root / k) for k in LEASES):
        return False
    step = pc.latest(a)
    check(step >= route.TARGET[a], "SPOT exit before requested checkpoint")
    boundary = receipts.boundary(root, req, step)
    check(
        boundary["source_attempt"] == f.name and boundary["loaded_step"] == req["start"],
        "Foreign SPOT checkpoint",
    )
    if intent:
        check(
            intent["id"] == job["id"]
            and intent["folder"] == str(f)
            and intent["revision"] == REV
            and intent["request_sha"] == sha(f / "request.json")
            and intent["checkpoint"] == step
            and intent["sampler"] == boundary["sampler"]["sha256"]
            and intent["marker"] == sha(root / "checkpoints" / f"global_step_{step}" / "mopd_complete.json")
            and intent["validation"] == sha(root / "validation" / f"step_{step//10*10}.json")
            and str(row.get("Exit_status")) == "271"
            and re.search(
                r"terminated by (?:" + re.escape(pbs.ACCOUNT) + r"|root)@[\w.-]+$",
                " ".join(row.get("comment", "").split()),
            ),
            "Unconfirmed planned SPOT exit",
        )
        reason = "SPOT_CHECKPOINT_HANDOFF"
    else:
        reason = hand.vh.classify(dict(job, request_sha=sha(f / "request.json")), row, req)
        check(reason.startswith("EXTERNAL_"), "Unexpected SPOT termination")
    with lock(root / LEASES[0]), lock(root / LEASES[1]):
        check(allowed(a) and state == read(base / "state.json") and step == pc.latest(a), "Source advanced")
        receipt = dict(
            id=job["id"],
            checkpoint=step,
            reason=reason,
            revision=REV,
            sampler=boundary["sampler"]["sha256"],
            exit_status=row.get("Exit_status"),
            **stamp(),
        )
        write(
            EXEC / a / "source_archive.json", dict(state=state, receipt=receipt, comment=row.get("comment"))
        )
        event(JOURNAL, "DRAINED", arm=a, receipt=receipt)
        write(base / "state.json", dict(status="PENDING", mode=MODE, last=receipt))
    return True


def due(rs):
    last = rs.get("last") or {}
    if rs["status"] == "PAUSED" and last.get("reason") == "EXTERNAL_ROOT":
        return (pbs.now() - datetime.fromisoformat(last["utc"])).total_seconds() >= DELAY
    if rs.get("retry_after"):
        return pbs.now().timestamp() >= rs["retry_after"]
    return True


def submit(a, rs, client, parent):
    path = BASE / a / "reserved.json"
    if not rs.get("folder"):
        f = ROOT / a / "attempts" / uuid.uuid4().hex
        if parent:
            check(parent["id"] == route.SOURCE[a], "Wrong dependency")
            write(f / "wait_for.json", dict(arm=a, id=parent["id"], revision=REV))
        rs = dict(rs, status="PENDING", folder=str(f))
        write(path, rs)
    f = Path(rs["folder"])
    info = pw.info(a, f, dual=True)
    if not (f / "stage.pbs").exists():
        write(f / "stage.pbs", pw.render(info))
    check((f / "stage.pbs").read_text() == pw.render(info), "Script drift")
    job = dict(info, script_sha=sha(f / "stage.pbs"))
    with lock(pc.peer(a)):
        if (f / "intent.json").exists():
            check(read(f / "intent.json")["job"] == job, "Unknown submission intent")
            if (f / "rejected.json").exists():
                return dict(
                    status="PENDING",
                    last=rs.get("last"),
                    retry_after=pbs.now().timestamp() + 90,
                    waiting=read(f / "rejected.json")["reason"],
                )
            jid = client.reconcile(job)
        else:
            live = client.live()
            check(
                not any(
                    r["Job_Name"] in (job["name"], pw.cw.THREE_NAMES[a]["train"] + "r")
                    and r["job_state"] not in pbs.TERMINAL
                    for r in live.values()
                ),
                "Duplicate Reserved",
            )
            if parent:
                check(
                    pbs.validate(parent, live[parent["id"]])["job_state"] == "R"
                    and job.get("after") == parent["id"],
                    "Source has changed",
                )
            elif job.get("after"):
                return dict(status="PENDING", last=rs.get("last"))

            def valid(j):
                return (
                    j == job
                    and allowed(a)
                    and read(path) == rs
                    and job["queue"] == "reserved"
                    and read(BASE / a / "state.json").get("job") == parent
                    and not (f / "revoked.json").exists()
                )

            try:
                jid = client.submit(job, continuation=valid)
            except pbs.Rejected as e:
                return dict(
                    status="PENDING",
                    last=rs.get("last"),
                    retry_after=pbs.now().timestamp() + 90,
                    waiting=str(e),
                )
    event(JOURNAL, "RESERVED_SUBMITTED", arm=a, id=jid, parent=job.get("after"), revision=REV)
    return dict(status="STANDBY", job=dict(job, id=jid), folder=str(f), last=rs.get("last"))


def grant(a, rs, client):
    root, base, job = ROOT / a, BASE / a, rs["job"]
    f = pw.bound(a, job)
    with lock(pc.peer(a)):
        if not pc.disk_ok(a, client, client.live(), f):
            return dict(rs, waiting="storage")
    with lock(root / LEASES[0]), lock(root / LEASES[1]):
        state = read(base / "state.json")
        step = pc.latest(a)
        floor = max(
            route.TARGET[a], state["last"]["checkpoint"], (rs.get("last") or {}).get("checkpoint", 0)
        )
        check(
            not state.get("job") and state.get("mode") == MODE and floor <= step <= 200,
            "Unreleased SPOT or checkpoint rollback",
        )
        req = pw.ve.request(EXEC / a, f, step, queue="reserved", dual_training=True)
        pw.ve.verify_request(req)
        check(req["job_name"] == job["name"] and pw.cw.allocation(req) == (2, 24), "Wrong grant")
        path = f / "request.json"
        if not path.exists():
            write(path, req)
        check(read(path) == req, "Request drift")
        row = client.observe(job)
        check(
            row["job_state"] == "R"
            and pbs.nodes_for(row) == 2
            and pc.ack(job)
            and allowed(a)
            and pc.latest(a) == step
            and state == read(base / "state.json")
            and read(base / "reserved.json")["job"] == job
            and not any(
                (f / k).exists() for k in ("owner.json", "revoked.json", "worker_error.json", "grant.json")
            ),
            "Reserved grant changed",
        )
        write(
            f / "grant.json",
            dict(
                id=job["id"],
                start=step,
                request_sha=sha(path),
                approval_sha=pw.APPROVAL,
                revision=REV,
                **stamp(),
            ),
        )
        event(JOURNAL, "GRANT", arm=a, id=job["id"], step=step, revision=REV)
    return dict(rs, status="GRANTED", start=step, waiting=None)


def handle(a, rs, client, parent):
    job = rs.get("job")
    if rs["status"] in ("BLOCKED", "DONE"):
        return rs
    if not job:
        return submit(a, rs, client, parent) if due(rs) else rs
    f = pw.bound(a, job)
    row = client.observe(job)
    q = row["job_state"]
    check(allowed(a) and pbs.nodes_for(row) == 2 and job["dual_training"], "Unexpected Reserved allocation")
    rs = dict(rs, pbs=q)
    if q in pbs.TERMINAL:
        if not parent and any(active(ROOT / a / k) for k in LEASES):
            return dict(rs, waiting="writer draining")
        check(not parent or not (f / "grant.json").exists(), "Concurrent grant")
        reason = dual_retry.terminal(a, job, row, client=client)
        if reason.startswith("BLOCKED"):
            return dict(rs, status="BLOCKED", reason=reason)
        step = pc.latest(a)
        if not parent:
            check(
                step >= max(route.TARGET[a], (read(f / "grant.json") or {}).get("start", 0)),
                "Lost checkpoint",
            )
        last = dict(
            reason=reason, id=job["id"], checkpoint=step, exit_status=row.get("Exit_status"), **stamp()
        )
        write(f / "terminal.json", last)
        event(JOURNAL, "EXIT", arm=a, terminal=last)
        return dict(
            status={"PASS": "DONE", "EXTERNAL_ROOT": "PAUSED", "EXTERNAL_WALLTIME": "PENDING"}[reason],
            last=last,
        )
    if (f / "grant.json").exists():
        check(not parent, "SPOT has not released")
        return dict(
            rs,
            status="TRAINING" if (f / "resume.json").exists() else "GRANTED",
            start=read(f / "grant.json")["start"],
            update=max((int(p.stem.split("_")[-1]) for p in f.glob("update_*.json")), default=None),
        )
    if q == "R" and pc.ack(job) and not parent:
        return grant(a, rs, client)
    return dict(rs, waiting="SPOT save and release" if parent else "Reserved allocation")


def tick(a, client):
    base = BASE / a
    check(allowed(a), "Stopped campaign")
    state = read(base / "state.json")
    parent = state.get("job")
    if parent:
        source(a, state)
        row = client.observe(parent)
        if drain(a, state, client, row):
            state = read(base / "state.json")
            parent = None
    path = base / "reserved.json"
    rs = handle(a, read(path), client, parent)
    write(path, rs)
    if not parent:
        check(state.get("mode") == MODE and not state.get("job"), "Foreign owner")
        write(base / "state.json", dict(state, status=rs["status"], reason=rs.get("reason")))
    status = "TRAINING" if parent else rs["status"]
    write(
        base / "priority.json",
        dict(
            decision=status,
            reason=rs.get("reason") or rs.get("waiting") or MODE,
            spot=parent and parent["id"],
            reserved=(rs.get("job") or {}).get("id"),
            **metadata(),
        ),
    )
    return dict(status=status, reserved=rs.get("status"), target=route.TARGET[a])


def watch():
    client = pbs.PBS(BASE / "commands.jsonl")
    pc.policy.vc = pw.original()
    with lock(BASE / "watch.lock"), pc.policy.admission_policy(BASE, ROOT, pc.OP, pw.APPROVAL):
        states = {}
        while not pc.stopped():
            for a in "ba":
                try:
                    states[a] = tick(a, client)
                except Exception as exc:
                    states[a] = dict(status="OBSERVATION_ERROR", error=repr(exc))
                    event(JOURNAL, "OBSERVATION_ERROR", arm=a, error=repr(exc))
                write(BASE / "heartbeat.json", dict(arms=states, **metadata()))
            if all(states[a]["status"] == "DONE" for a in "ab"):
                return
            time.sleep(18)


def spawn(role):
    args = ARGS + [role]
    event(JOURNAL, "START", argv=args, revision=REV)
    with (EXEC / (role + ".log")).open("ab") as output:
        child = subprocess.Popen(
            args,
            cwd=pc.cw.RELEASE,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=output,
            start_new_session=True,
        )
    event(JOURNAL, "LAUNCHED", argv=args, pid=child.pid)
    return child


def supervise():
    with lock(BASE / "supervisor.lock"):
        while not pc.stopped() and read(STOP) == POLICY:
            if not active(BASE / "watch.lock"):
                child = spawn("watch")
                while child.poll() is None:
                    write(BASE / "supervisor.json", dict(child=child.pid, **metadata()))
                    time.sleep(12)
                event(JOURNAL, "WATCH_EXIT", pid=child.pid, returncode=child.returncode)
                if child.returncode == 0:
                    return
            time.sleep(15)


def switch():
    with lock(BASE / "dual_switch.lock"):
        if not STOP.exists():
            precheck(pbs.PBS(BASE / "observation.jsonl"))
            for a in "ab":
                source(a, read(BASE / a / "state.json"))
                write(EXEC / a / "prior_reserved.json", read(BASE / a / "reserved.json"))
            write(STOP, POLICY)
            event(JOURNAL, "OLD_OPERATOR_STOP", revision=route.PREVIOUS, policy=POLICY)
        check(read(STOP) == POLICY, "Unexpected stop marker")
        end = time.monotonic() + 170
        while any(active(BASE / k) for k in ("supervisor.lock", "watch.lock")):
            if (read(BASE / "supervisor.json") or {}).get("revision") == REV:
                raise RuntimeError("Dual supervisor already launched")
            check(time.monotonic() < end, "Previous watcher still releasing")
            time.sleep(3)
        for a in "ba":
            check(allowed(a), "New route is not ready")
        child = spawn("supervise")
        print("NEW_SUPERVISOR", child.pid, REV, stamp(), flush=True)


if __name__ == "__main__":
    check(
        Path.cwd() == pc.cw.RELEASE
        and not pc.stopped()
        and len(sys.argv) == 2
        and read(BASE / "admission.json")
        and (pc.cw.RELEASE / "RELEASE_SHA").read_text().strip() == REV,
        "Unbound launch",
    )
    if sys.argv[1] == "check":
        precheck(pbs.PBS(BASE / "observation.jsonl"))
    elif sys.argv[1] == "switch":
        switch()
    elif sys.argv[1] == "supervise":
        supervise()
    elif sys.argv[1] == "watch":
        watch()
    else:
        raise ValueError("Unknown command")
