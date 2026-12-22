"""One writer per Direct arm, SPOT preferred over a restartable Reserved sibling."""
from pathlib import Path
import json
import os
import re
import subprocess
import sys
import time
import uuid
from functools import lru_cache

from d3_mopd import pbs
from d3_mopd.pbs import active, check, event, lock, read, sha, stamp, write
import importlib.util
from . import priority_worker as pw, priority_handoff as hand, receipts
from .priority_worker import BASE, ROOT, EXEC, REV, APPROVAL, cw, ve

# The ABCI native environment also provides a top-level scripts package.
_policy_path = cw.RELEASE / "scripts/direct_current_storage.py"
check(sha(_policy_path) == "c76d90a6e06b5daef0f1e2595c1c8823332cafdd65792ecd37d68a76829d9308",
      "Changed storage operator")
_spec = importlib.util.spec_from_file_location("_direct_admission", _policy_path)
policy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(policy)

OP = sha(Path(__file__))
LOG = BASE / "actions.jsonl"


PRIOR = "50b238dbcf56033def2f60dce27c4d0c5b88bedd"


@lru_cache(None)
def previous():
    # B and both 3-node launchers remain on their original verified release.
    path = cw.RELEASE.parent / PRIOR
    check(path.resolve(strict=True) == path and (path / "RELEASE_SHA").read_text().strip() == PRIOR,
          "Previous controller path changed")
    name = "_direct_priority_50b238d"
    spec = importlib.util.spec_from_file_location(name, path / "direct_verl/__init__.py")
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[name] = pkg
    spec.loader.exec_module(pkg)
    old = importlib.import_module(name + ".priority_control")
    check(old.BASE == BASE and old.ROOT == ROOT and old.REV == PRIOR and old.APPROVAL == APPROVAL,
          "Mismatched previous campaign")
    # Both arms share the same 4bfed76 client and current storage policy.
    old.pw.original = pw.original
    old.pw.authorized("b")
    old.pw.authorized("a")
    return old


def metadata():
    return dict(
        operator_sha=OP,
        revision=REV,
        three_node_revision=PRIOR,
        admission_sha=APPROVAL,
        storage_policy=policy.policy(BASE),
        **cw.process()
    )


def latest(a):
    return receipts.latest(ROOT / a, read(ROOT / a / "plan.json"))


def original_exit(a, state, client):
    if state.get("retired"):
        return state["retired"]
    vc = pw.original()
    old = vc.approved(a)["original"][a]
    row = client.observe(old)
    check(row["job_state"] in pbs.TERMINAL, "Legacy worker not terminal")
    # Bind and classify the original terminal PBS record. No live source to retire.
    req = vc.val_handoff._bound(ROOT / a, old, state["job"])
    f = Path(old["folder"])
    step = latest(a)
    reason = vc.val_handoff._terminal(
        old,
        row,
        req,
        read(BASE / a / ("retire_" + old["id"] + ".json")),
        step,
        read(f / "result.json") or {},
    )
    check(
        not (f / "worker_error.json").exists() and step >= req["start"] and reason.startswith("EXTERNAL_"),
        "Original worker needs review",
    )
    return dict(decision="READY", checkpoint=step, reason=reason, id=old["id"])


def check_release(client):
    vc = pw.original()
    previous()
    for a in ("a",):
        rec = pw.authorized(a)
        state = read(BASE / a / "state.json")
        job = state["job"]
        f = pw.bound(a, job)
        step = latest(a)
        original_exit(a, state, client)
        old = vc.val_execution.request(BASE / a, f, step)
        new = ve.request(EXEC / a, f, step)
        pw.same_training(old, new)
        res = ve.request(EXEC / a, f, step, queue="reserved", dual_training=True)
        ve.verify_request(res)
        check(
            res["job_name"] == cw.DUAL_TRAIN_NAME and cw.allocation(res) == (2,24)
            and os.access(pw.LAUNCHER, os.X_OK)
            and {k: v for k, v in res.items() if k not in ("queue", "job_name", "nodes", "dual_training")}
            == {k: v for k, v in new.items() if k not in ("queue", "job_name", "nodes", "dual_training")},
            "Reserved drift",
        )
        print(
            json.dumps(
                dict(
                    status="PASS",
                    arm=a,
                    spot=job["id"],
                    checkpoint=step,
                    revision=REV,
                    config=rec["config"],
                    reserved=res["job_name"],
                    operator_sha=OP,
                )
            ),
            flush=True,
        )


def peer(a):
    path = Path(read(ROOT / a / "plan.json")["peer_root"]) / "guardian/controller.lock"
    check(path.is_file(), "Admission lock missing")
    return path


def disk_ok(a, client, live, folder):
    vc = pw.original()
    reserve, missing = vc.peer_usage(peer(a).parent, live)
    disk = vc.storage_budget(ROOT / a, client, reserve)
    write(folder / "standby_storage.json", dict(disk, missing=missing, **stamp()))
    return (not missing or disk["storage_policy"] == "current") and disk["headroom"] >= disk["needed"]


def submit_reserved(a, rs, client, spot):
    path = BASE / a / "reserved.json"
    if not rs.get("folder"):
        rs = dict(rs, folder=str(ROOT / a / "attempts" / uuid.uuid4().hex), status="PENDING")
        write(path, rs)
    f = Path(rs["folder"])
    check(a == "a", "Only A may submit through the dual controller")
    info = pw.info(a, f, dual=True)
    with lock(peer(a)):
        if not (f / "intent.json").exists():
            write(f / "stage.pbs", pw.render(info))
        check((f / "stage.pbs").read_text() == pw.render(info), "Reserved stage drift")
        job = dict(info, script_sha=sha(f / "stage.pbs"))
        if (f / "intent.json").exists():
            check(read(f / "intent.json")["job"] == job, "Reserved intent mismatch")
            if (f / "rejected.json").exists():
                return dict(rs, status="REJECTED", reason=read(f / "rejected.json")["reason"])
            jid = client.reconcile(job)
        else:
            live = client.live()
            if pbs.validate(spot, live[spot["id"]])["job_state"] not in ("Q", "H", "W"):
                return dict(rs, waiting="SPOT advancing")
            check(
                not any(
                    r["Job_Name"] == job["name"] and r["job_state"] not in pbs.TERMINAL
                    for r in live.values()
                ),
                "Existing Reserved sibling",
            )
            if not disk_ok(a, client, live, f):
                return dict(rs, waiting="storage")
            queue = client.command(["qstat", "-Qf", pbs.QUEUES["reserved"]])
            check(re.search(r"^Queue:\s*" + pbs.QUEUES["reserved"] + r"\s*$", queue, re.M), "Wrong queue")
            if not re.search(r"^\s*enabled\s*=\s*True\s*$", queue, re.M | re.I):
                return dict(rs, waiting="Reserved queue disabled")

            def valid(j):
                return (
                    j == job
                    and pw.authorized(a)
                    and read(BASE / a / "state.json")["job"] == spot
                    and not (pw.bound(a, spot) / "grant.json").exists()
                    and not (f / "revoked.json").exists()
                )

            try:
                jid = client.submit(job, continuation=valid)
            except pbs.Rejected as e:
                return dict(rs, status="REJECTED", reason=str(e))
    return dict(
        status="STANDBY",
        job=dict(job, id=jid),
        folder=str(f),
        consecutive=rs.get("consecutive", 0),
        last=rs.get("last"),
    )


def grant_reserved(a, rs, spot, client):
    vc = pw.original()
    job = rs["job"]
    f = pw.bound(a, job)
    root = ROOT / a
    with lock(root / "guardian/writer.lock"), lock(root / "writer.lock"):
        step = latest(a)
        extra = {"dual_training": True} if job.get("dual_training") else {}
        req = ve.request(EXEC / a, f, step, queue="reserved", **extra)
        ve.verify_request(req)
        check(
            req["job_name"] == job["name"]
            and req["identity"] == read(root / "plan.json")["identity"]
            and cw.allocation(req) == ((2 if extra else 3), 24)
            and 8 <= step <= 200,
            "Reserved request",
        )
        if (f / "request.json").exists():
            check(read(f / "request.json") == req, "Reserved request changed")
        else:
            write(f / "request.json", req)
        if (
            client.observe(job)["job_state"] != "R"
            or client.observe(spot)["job_state"] not in ("Q", "H", "W")
            or not vc.val_handoff._standby(job)
        ):
            return dict(rs, waiting="PBS state changed")
        pw.authorized(a)
        check(
            read(BASE / a / "reserved.json")["job"] == job
            and read(BASE / a / "state.json")["job"] == spot
            and not (pw.bound(a, spot) / "grant.json").exists()
            and not hand.retirement_path(BASE / a, job).exists()
            and not any(
                (f / p).exists() for p in ("revoked.json", "grant.json", "owner.json", "worker_error.json")
            ),
            "Reserved no longer eligible",
        )
        write(
            f / "grant.json",
            dict(
                id=job["id"],
                request_sha=sha(f / "request.json"),
                approval_sha=APPROVAL,
                revision=REV,
                start=step,
                **stamp()
            ),
        )
    return dict(rs, status="GRANTED", start=step, pbs="R")


def ack(job):
    if not job:
        return False
    f = Path(job["folder"])
    if (f / "grant.json").exists() or not pw.original().val_handoff._standby(job):
        return False
    write(f / "standby_ack.json", dict(id=job["id"], **stamp()))
    return True


def retire(a, rs, client, successor):
    job = rs["job"]
    f = pw.bound(a, job)
    if successor:
        pw.bound(a, successor)
        check(read(BASE / a / "state.json")["job"] == successor and ack(successor), "SPOT changed")
    check(read(BASE / a / "reserved.json")["job"] == job, "Reserved changed")
    result = hand.advance(ROOT / a, client, job, successor, BASE / a)
    if result["decision"] != "READY":
        return dict(rs, handoff=result, status="BLOCKED" if result["decision"] == "BLOCKED" else "YIELDING")
    grant = read(f / "grant.json") or {}
    terminal = dict(result, id=job["id"], start=grant.get("start"), revision=REV, **stamp())
    write(f / "terminal.json", terminal)
    count = rs.get("consecutive", 0) + 1 if result["reason"].startswith("EXTERNAL_") else 0
    if grant and result["checkpoint"] > grant["start"]:
        count = 0
    status = "DONE" if result["reason"] == "PASS" else ("PAUSED" if count >= 4 else "RETIRED")
    return dict(status=status, last=terminal, consecutive=count)


def run_spot(a, state, client):
    vc = pw.original()
    job = state["job"]
    f = pw.bound(a, job)
    check(not read(BASE / a / "reserved.json", {}).get("job"), "Reserved ticket still present")
    if not ack(job):
        return dict(state, waiting="SPOT boot")
    with lock(peer(a)):
        if not disk_ok(a, client, client.live(), f):
            return dict(state, waiting="storage")
    pw.authorized(a)
    check(
        vc.fence(vc.approved(a))
        and not any(active(ROOT / a / key) for key in ("guardian/writer.lock", "writer.lock")),
        "Previous writer not drained",
    )
    step = latest(a)
    last = read(BASE / a / "reserved.json", {}).get("last") or {}
    check(
        step
        >= max(
            state["retired"]["checkpoint"],
            (state.get("last") or {}).get("checkpoint", 0),
            last.get("checkpoint", 0),
        ),
        "Checkpoint rolled back",
    )
    if client.observe(job)["job_state"] != "R" or not ack(job):
        return dict(state, waiting="recheck SPOT")
    pw.arm_launcher(job, step)
    boundary = dict(
        decision="READY",
        checkpoint=step,
        reason="verified latest",
        source=last.get("id"),
        training_revision=REV,
    )
    return vc.issue(BASE / a, state, boundary, client)


def tick(a, client, *, qualified=False):
    vc = pw.original()
    ex = BASE / a
    path = ex / "reserved.json"
    state = read(ex / "state.json")
    rs = read(path, {})

    def result(s, reason):
        write(ex / "state.json", s)
        row = dict(
            decision=s["status"],
            reason=reason,
            spot=(s.get("job") or {}).get("id"),
            reserved=(rs.get("job") or {}).get("id"),
            reserved_status=rs.get("status"),
            handoff=rs.get("handoff"),
            **metadata()
        )
        write(ex / "priority.json", row)
        return dict(s, priority=row)

    if state["status"] in ("BLOCKED", "DONE") or not vc.allowed(a):
        return state
    pw.authorized(a)
    spot = state.get("job")
    if not spot:
        return result(vc.submit(ex, state, client), "renew SPOT")
    sf = pw.bound(a, spot)
    row = client.observe(spot)
    q = row["job_state"]
    state = dict(state, pbs=q)
    if (sf / "grant.json").exists():
        check(not rs.get("job") and (sf / "training_binding.json").exists(), "Unknown granted SPOT")
        return result(vc.tick(ex, client), "SPOT granted")
    ready = q == "R" and ack(spot)
    if not state.get("retired"):
        boundary = original_exit(a, state, client)
        state = dict(state, retired=boundary, last=boundary)
        write(ex / "state.json", state)
    # Reconcile a possibly accepted qsub before admitting any other writer.
    unconfirmed = rs.get("folder") and (Path(rs["folder"]) / "intent.json").exists()
    if (
        not rs.get("job")
        and rs.get("status") not in ("PAUSED", "REJECTED", "BLOCKED", "DONE")
        and (unconfirmed or (q in ("Q", "H", "W") and not (sf / "training_binding.json").exists()))
    ):
        rs = submit_reserved(a, rs, client, spot)
        write(path, rs)
    r = rs.get("job")
    if r and rs["status"] != "BLOCKED":
        rf = pw.bound(a, r)
        rq = client.observe(r)["job_state"]
        rs = dict(rs, pbs=rq)
        rready = rq == "R" and ack(r)
        if ready or rq in pbs.TERMINAL or hand.retirement_path(ex, r).exists():
            rs = retire(a, rs, client, spot if ready else None)
        elif (rf / "grant.json").exists():
            updates = [int(x.stem.split("_")[-1]) for x in rf.glob("update_*.json")]
            rs = dict(
                rs,
                status="TRAINING" if (rf / "resume.json").exists() else "GRANTED",
                start=read(rf / "grant.json")["start"],
                update=max(updates, default=None),
            )
        elif rready and q in ("Q", "H", "W"):
            with lock(peer(a)):
                if disk_ok(a, client, client.live(), rf):
                    rs = grant_reserved(a, rs, spot, client)
        write(path, rs)
    if rs.get("status") == "BLOCKED":
        return result(dict(state, status="BLOCKED", reason=str(rs.get("handoff"))), "Reserved needs review")
    if rs.get("status") == "DONE":
        if q not in pbs.TERMINAL:
            client.cancel_queued(
                spot,
                authorize=lambda: read(path) == rs and not (sf / "grant.json").exists(),
                held_sibling=True,
            )
        return result(dict(state, status="DONE", last=rs["last"]), "complete on Reserved")
    if q in pbs.TERMINAL:
        if rs.get("job") and (Path(rs["job"]["folder"]) / "grant.json").exists():
            reason = vc.classify(spot, row, read(ROOT / a / "plan.json"))
            if reason.startswith("EXTERNAL_") and state.get("consecutive", 0) < 3:
                write(sf / "terminal.json", dict(id=spot["id"], granted=False, reason=reason, **stamp()))
                return result(
                    dict(
                        status="PENDING",
                        consecutive=state.get("consecutive", 0) + 1,
                        retired=state["retired"],
                        last=state["last"],
                    ),
                    "renew lost standby",
                )
        return result(vc.complete(ex, state, client, row), "SPOT terminal")
    if rs.get("job"):
        return result(state, "Reserved " + rs["status"])
    if ready:
        return result((previous().run_spot if qualified else run_spot)(a, state, client), "SPOT preferred")
    return result(state, "waiting for resources")


def stopped():
    return (BASE / "STOP").exists() or (EXEC / "STOP").exists()


def watch():
    client = pbs.PBS(BASE / "commands.jsonl")
    from . import dual_gate
    dual_gate.require()
    old = previous()
    policy.vc = pw.original()
    with lock(BASE / "watch.lock"), policy.admission_policy(BASE, ROOT, OP, APPROVAL):
        while not stopped():
            states = {}
            write(BASE / "current_storage_watch.json", metadata())
            for a in "ab":
                try:
                    if a == "a":
                        dual_gate.rearm(client)
                        states[a] = tick(a, client, qualified=True)
                    else:
                        states[a] = old.tick(a, client)
                except Exception as exc:
                    event(LOG, "OBSERVATION_ERROR", arm=a, error=repr(exc), revision=REV)
                    states[a] = dict(status="OBSERVATION_ERROR", error=repr(exc))
                write(BASE / "heartbeat.json", dict(arms=states, **metadata()))
            if all(s["status"] in ("DONE", "BLOCKED") for s in states.values()):
                return
            time.sleep(18)


def supervise():
    from . import dual_gate
    dual_gate.require()
    previous()
    args = [sys.executable, "-B", "-E", "-s", "-u", "-m", "direct_verl.priority_control", "watch"]
    with lock(BASE / "supervisor.lock"):
        while not stopped():
            if not active(BASE / "watch.lock"):
                event(LOG, "START_WATCH", argv=args, revision=REV)
                with (BASE / "watch.log").open("ab") as output:
                    child = subprocess.Popen(args, cwd=cw.RELEASE, stdout=output, stderr=output)
                    while child.poll() is None:
                        write(BASE / "supervisor.json", dict(child=child.pid, **metadata()))
                        time.sleep(16)
                event(LOG, "WATCH_EXIT", pid=child.pid, returncode=child.returncode, revision=REV)
                if child.returncode == 0:
                    return
            time.sleep(20)


if __name__ == "__main__":
    check(
        len(sys.argv) == 2
        and Path.cwd() == cw.RELEASE
        and not stopped()
        and (cw.RELEASE / "RELEASE_SHA").read_text().strip() == REV,
        "Wrong release or stopped",
    )
    if sys.argv[1] == "check":
        check_release(pbs.PBS(BASE / "observation.jsonl"))
    elif sys.argv[1] == "qualify":
        from .dual_gate import qualify
        print("Verified terminal A55 qualification", qualify(pbs.PBS(BASE / "observation.jsonl")))
    elif sys.argv[1] == "supervise":
        supervise()
    elif sys.argv[1] == "watch":
        watch()
    else:
        raise SystemExit("Unknown mode")
