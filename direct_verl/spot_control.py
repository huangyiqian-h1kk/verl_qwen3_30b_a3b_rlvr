"""Direct A/B dual SPOT admission, live Reserved handoff and checkpoint renewal."""
from pathlib import Path
import subprocess
import sys
import time
import uuid
from d3_mopd import pbs
from d3_mopd.pbs import active, check, event, lock, read, sha, stamp, write
from . import priority_control as pc, dual_retry, spot_route as route, receipts
from .priority_control import BASE, EXEC, ROOT, REV, pw, hand

MODE = "optimized_dual_spot"
JOURNAL = EXEC / "dual_spot.jsonl"
OP = sha(Path(__file__))
DRAIN = route.OP_DIR / "DRAIN"
TOKEN = dict(replacement=REV, mode=MODE, prior=route.OPERATOR, operator=OP)
LEASES = ("guardian/writer.lock", "writer.lock")


def path(a):
    return EXEC / a / "spot.json"


def rs_path(a):
    return BASE / a / "reserved.json"


def metadata():
    return dict(
        pc.metadata(),
        operator_sha=OP,
        mode=MODE,
        handoff_revision=REV,
        reserved_revision=route.PRIOR,
        reserved_operator=route.OPERATOR,
    )


def enabled():
    return not pc.stopped() and read(DRAIN) == TOKEN and read(EXEC / "active.json") == TOKEN


def allowed(a):
    return (
        enabled()
        and pw.original().allowed(a)
        and hand._fenced(ROOT / a, BASE / a)
        and route.require(a)
        and not read(BASE / a / "state.json").get("job")
    )


def live_spots(a, live):
    names = {pw.cw.DUAL_SPOT_NAMES[a], pw.cw.THREE_NAMES[a]["train"]}
    return {k for k, r in live.items() if r["Job_Name"] in names and r["job_state"] not in pbs.TERMINAL}


def check_previous(client):
    old = route.legacy()
    check(
        not pc.stopped() and not DRAIN.exists() and not (EXEC / "active.json").exists(),
        "Existing activation or STOP",
    )
    for h, k in (("supervisor", "supervisor"), ("heartbeat", "watch")):
        r = read(BASE / (h + ".json"))
        check(
            active(BASE / (k + ".lock"))
            and r["revision"] == route.PRIOR
            and r["handoff_revision"] == route.OPERATOR
            and r["signal_operator_sha"] == route.OP_SHA
            and r["reserved_root_retry_seconds"] == 1200
            and hand.vh._fresh(r, 180),
            "Wrong source watcher",
        )
    for a in "ab":
        check(
            old.allowed(a) and not path(a).exists() and not read(BASE / a / "state.json").get("job"),
            "Arm already switched or stopped",
        )
        step = pc.latest(a)
        hist = route.prepare(a, step)
        info = pw.info(a, ROOT / a / "attempts" / ("0" * 32), dual=True, optimized_dual=True)
        body = pw.render(info)
        check(
            "#PBS -q rt_HF\n" in body and "#PBS -l select=2\n" in body and "RTYPE" not in body,
            "Wrong PBS request",
        )
        live = client.live()
        rs = read(rs_path(a))
        r = rs.get("job")
        check(
            not live_spots(a, live)
            and rs["status"] not in ("BLOCKED", "DONE")
            and (r or not rs.get("folder")),
            "Unresolved source or active SPOT",
        )
        if r:
            route.handoff_slot(ROOT / a, r, "reserved")
            row = client.observe(r)
            check(
                pbs.nodes_for(row) == 2 and row["job_state"] not in pbs.TERMINAL,
                "Reserved worker transitioning",
            )
        print(
            "PREPARED",
            a,
            stamp()["jst"],
            info["name"],
            step,
            hist["sampler"],
            len(hist["history"]),
            r and r["id"],
            rs["status"],
            flush=True,
        )
    print("Current usage", client.points(), client.storage(), flush=True)


def admission(client, live, a, f):
    from d3_mopd.guardian import wall_hours

    used, group = client.points()
    pending = sum(
        wall_hours(v) * pbs.nodes_for(v) * pbs.RATE
        for v in live.values()
        if v["queue"] == pbs.QUEUES["spot"] and v["job_state"] not in ("R", "E", "S", "F", "C")
    )
    cost = 2 * 24 * pbs.RATE
    write(
        f / "budget.json",
        dict(used=str(used), group=str(group), pending=str(pending), ceiling=str(cost), **stamp()),
    )
    if min(pbs.POINT_LIMIT - used, group) < pending + cost:
        return "points"
    if not pc.disk_ok(a, client, live, f):
        return "storage"
    if not client.ready("spot"):
        return "queue unavailable"
    return None


def submit(a, state, client):
    if not state.get("folder"):
        state = dict(state, folder=str(ROOT / a / "attempts" / uuid.uuid4().hex), status="PENDING")
        write(path(a), state)
    f = Path(state["folder"])
    info = pw.info(a, f, dual=True, optimized_dual=True)
    if not (f / "stage.pbs").exists():
        write(f / "stage.pbs", pw.render(info))
    check((f / "stage.pbs").read_text() == pw.render(info), "Stage drift")
    job = dict(info, script_sha=sha(f / "stage.pbs"))
    with lock(pc.peer(a)):
        if (f / "intent.json").exists():
            check(read(f / "intent.json")["job"] == job, "Unknown SPOT intent")
            if (f / "rejected.json").exists():
                return dict(state, status="BLOCKED", reason=read(f / "rejected.json")["reason"])
            jid = client.reconcile(job)
        else:
            live = client.live()
            check(not live_spots(a, live), "Duplicate SPOT")
            wait = admission(client, live, a, f)
            if wait:
                return dict(state, waiting=wait)

            def valid(j):
                return (
                    j == job
                    and allowed(a)
                    and read(path(a)) == state
                    and not (f / "revoked.json").exists()
                    and not state.get("job")
                    and read(rs_path(a))["status"] not in ("BLOCKED", "DONE")
                )

            jid = client.submit(job, continuation=valid)
    event(JOURNAL, "SPOT_SUBMITTED", arm=a, id=jid, revision=REV, folder=str(f), checkpoint=pc.latest(a))
    return dict(state, job=dict(job, id=jid), status="STANDBY", waiting="SPOT allocation")


def release(a, rs, state, client):
    """Fence only this arm. Once retired, future renewals are SPOT only."""
    job = rs.get("job")
    spot = state["job"]
    if rs["status"] == "RETIRED":
        check(not job and not rs.get("folder"), "Outstanding Reserved ticket")
        return rs
    if rs["status"] in ("BLOCKED", "DONE"):
        return rs
    if not job:
        if rs.get("folder") and (Path(rs["folder"]) / "intent.json").exists():
            return route.legacy().handle(a, rs, client, None)
        terminal = rs.get("last") or {}
    else:
        f = route.handoff_slot(ROOT / a, job, "reserved")
        outcome = hand.advance(ROOT / a, client, job, spot, BASE / a)
        if outcome["decision"] != "READY":
            return dict(
                rs,
                status="BLOCKED" if outcome["decision"] == "BLOCKED" else "YIELDING",
                handoff=outcome,
                waiting=outcome["reason"],
            )
        terminal = dict(outcome, id=job["id"], revision=route.PRIOR, **stamp())
        write(f / "terminal.json", terminal)
        if outcome["reason"] == "PASS":
            return dict(status="DONE", last=terminal)
    check(not any(active(ROOT / a / k) for k in LEASES), "Writer has not drained")
    event(JOURNAL, "RESERVED_RELEASED", arm=a, source=terminal, successor=spot["id"])
    return dict(status="RETIRED", last=terminal)


def grant(a, state, client):
    root, job = ROOT / a, state["job"]
    f = pw.bound(a, job)
    with lock(pc.peer(a)):
        live = client.live()
        check(
            live_spots(a, live) == {job["id"]}
            and not any(
                v["Job_Name"] in (pw.cw.DUAL_TRAIN_NAMES[a], pw.cw.THREE_NAMES[a]["train"] + "r")
                and v["job_state"] not in pbs.TERMINAL
                for v in live.values()
            ),
            "Competing PBS ticket",
        )
        if not pc.disk_ok(a, client, live, f):
            return dict(state, waiting="storage")
    with lock(root / LEASES[0]), lock(root / LEASES[1]):
        rs = read(rs_path(a))
        step = pc.latest(a)
        check(
            rs["status"] == "RETIRED"
            and not rs.get("job")
            and not rs.get("folder")
            and step
            >= max(
                route.FLOOR[a],
                (rs.get("last") or {}).get("checkpoint", 0),
                (state.get("last") or {}).get("checkpoint", 0),
            ),
            "Source still live or rollback",
        )
        history = route.verify_history(a, step)
        check(history["history"] == read(EXEC / a / "preserved_validation.json"), "Validation changed")
        req = pw.ve.request(EXEC / a, f, step, queue="spot", dual_training=True, optimized_dual=True)
        pw.ve.verify_request(req)
        check(pw.cw.allocation(req) == (2, 24) and req["job_name"] == job["name"], "Wrong allocation")
        if not (f / "request.json").exists():
            write(f / "request.json", req)
        check(read(f / "request.json") == req, "Changed SPOT request")
        row = client.observe(job)
        check(
            row["job_state"] == "R"
            and pbs.nodes_for(row) == 2
            and pc.ack(job)
            and allowed(a)
            and read(path(a)) == state
            and read(rs_path(a)) == rs
            and pc.latest(a) == step
            and hand._standby(root, job)
            and not any(
                (f / n).exists() for n in ("grant.json", "owner.json", "revoked.json", "worker_error.json")
            ),
            "SPOT changed before grant",
        )
        write(f / "source_boundary.json", history)
        write(
            f / "grant.json",
            dict(
                id=job["id"],
                start=step,
                approval_sha=pw.APPROVAL,
                revision=REV,
                request_sha=sha(f / "request.json"),
                **stamp(),
            ),
        )
        event(JOURNAL, "SPOT_GRANT", arm=a, id=job["id"], step=step, sampler=history["sampler"])
    return dict(state, status="GRANTED", start=step, waiting=None)


def terminal(a, state, client, row):
    job = state["job"]
    f = pw.bound(a, job)
    if (f / "grant.json").exists() and any(active(ROOT / a / k) for k in LEASES):
        return dict(state, waiting="writer draining")
    reason = dual_retry.terminal(a, job, row, client=client)
    if reason.startswith("BLOCKED"):
        return dict(state, status="BLOCKED", reason=reason)
    step = pc.latest(a)
    check(step >= max(route.FLOOR[a], state.get("start", 0)), "Lost previously granted state")
    record = dict(
        id=job["id"],
        reason=reason,
        checkpoint=step,
        revision=REV,
        exit_status=row.get("Exit_status"),
        **stamp(),
    )
    write(f / "terminal.json", record)
    event(JOURNAL, "SPOT_EXIT", arm=a, terminal=record)
    if reason == "PASS":
        check(
            step == 200 and (ROOT / a / "validation/step_200.json").exists(), "Incomplete final validation"
        )
        return dict(status="DONE", last=record)
    check(reason in ("EXTERNAL_ROOT", "EXTERNAL_NODE", "EXTERNAL_WALLTIME"), "Unexpected exit")
    return dict(status="PENDING", last=record)


def keep_reserved(a, client):
    """Use the prior operator and the original retry deadline while SPOT waits."""
    old = route.legacy()
    rs = read(rs_path(a))
    check(
        old.allowed(a)
        and rs["status"] != "RETIRED"
        and not (rs.get("job") and hand.retirement_path(BASE / a, rs["job"]).exists()),
        "Reserved retirement pending",
    )
    if rs["status"] != "BLOCKED":
        rs = old.handle(a, rs, client, None)
        write(rs_path(a), rs)
    # The signal operator needs the terminal decision on disk to recheck it.
    if rs["status"] == "BLOCKED":
        rs = old.handle(a, rs, client, None)
        write(rs_path(a), rs)
    return rs


def tick(a, client):
    check(allowed(a), "Campaign stopped")
    state = read(path(a), {"status": "PENDING"})
    rs = read(rs_path(a))
    if state["status"] in ("DONE", "BLOCKED"):
        return state
    if rs["status"] == "BLOCKED" and not rs.get("handoff"):
        rs = keep_reserved(a, client)
    if rs["status"] == "BLOCKED":
        return dict(state, status="BLOCKED", reason=rs.get("reason") or rs.get("handoff"))
    if rs["status"] == "DONE":
        return finish_reserved(a, rs, state, client)
    if not state.get("job"):
        state = submit(a, state, client)
        write(path(a), state)
        if not state.get("job"):
            if rs["status"] != "RETIRED":
                keep_reserved(a, client)
            return state
    job = state["job"]
    f = pw.bound(a, job)
    row = client.observe(job)
    q = row["job_state"]
    check(pbs.nodes_for(row) == 2 and job["optimized_dual"], "Wrong SPOT resource")
    intent = rs.get("job") and hand.retirement_path(BASE / a, rs["job"]).exists()
    if q in pbs.TERMINAL:
        if intent:
            result = hand.advance(ROOT / a, client, rs["job"], None, BASE / a)
            if result["decision"] != "READY":
                return dict(state, waiting=result["reason"])
            write(rs_path(a), dict(status="RETIRED", last=dict(result, id=rs["job"]["id"])))
        return terminal(a, state, client, row)
    if (f / "grant.json").exists():
        check(rs["status"] == "RETIRED" and not rs.get("job"), "Conflicting grants")
        return dict(
            state,
            status="TRAINING" if (f / "resume.json").exists() else "GRANTED",
            start=read(f / "grant.json")["start"],
            pbs=q,
            waiting=None,
            update=max((int(x.stem.split("_")[-1]) for x in f.glob("update_*.json")), default=None),
        )
    ready = q == "R" and pc.ack(job)
    if ready:
        if rs.get("job") and not intent:
            r = client.observe(rs["job"])
            if r["job_state"] in pbs.TERMINAL:
                keep_reserved(a, client)
                return dict(state, pbs=q, waiting="confirm Reserved exit")
        rs = release(a, rs, state, client)
        write(rs_path(a), rs)
        if rs["status"] == "RETIRED":
            return grant(a, state, client)
    elif not intent and rs["status"] != "RETIRED":
        keep_reserved(a, client)
        rs = read(rs_path(a))
    return dict(
        state, pbs=q, waiting=rs.get("waiting") if ready else "SPOT allocation", reserved=rs["status"]
    )


def finish_reserved(a, rs, state, client):
    check(rs["last"]["reason"] == "PASS" and pc.latest(a) == 200, "Unconfirmed completion")
    if state.get("job"):
        job = state["job"]
        f = pw.bound(a, job)
        check(not (f / "grant.json").exists(), "SPOT already granted")
        row = client.observe(job)
        if row["job_state"] not in pbs.TERMINAL:
            if not (f / "revoked.json").exists():
                if row["job_state"] in ("Q", "H"):
                    client.cancel_queued(job, authorize=lambda: read(path(a)) == state, held_sibling=True)
                else:
                    write(f / "revoked.json", dict(id=job["id"], **stamp()))
            return dict(state, waiting="completed on Reserved")
    return dict(status="DONE", last=rs["last"])


def spawn(role):
    args = [sys.executable, "-B", "-E", "-s", "-u", "-m", "direct_verl.spot_control", role]
    event(JOURNAL, "START", argv=args, revision=REV)
    with (EXEC / (role + ".log")).open("ab") as output:
        child = subprocess.Popen(
            args,
            cwd=pw.cw.RELEASE,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=output,
            start_new_session=True,
        )
    event(JOURNAL, "LAUNCHED", role=role, pid=child.pid)
    return child


def run_watch():
    client = pbs.PBS(BASE / "commands.jsonl")
    pc.policy.vc = pw.original()
    with lock(BASE / "watch.lock"), pc.policy.admission_policy(BASE, ROOT, OP, pw.APPROVAL):
        states = {}
        while enabled():
            for a in "ab":
                try:
                    state = tick(a, client)
                    write(path(a), state)
                    states[a] = dict(
                        status=state["status"],
                        id=(state.get("job") or {}).get("id"),
                        reason=state.get("reason") or state.get("waiting"),
                        reserved=read(rs_path(a))["status"],
                    )
                except Exception as exc:
                    states[a] = dict(status="OBSERVATION_ERROR", error=repr(exc))
                    event(JOURNAL, "OBSERVATION_ERROR", arm=a, error=repr(exc))
                write(BASE / "heartbeat.json", dict(arms=states, **metadata()))
            if all(states[a]["status"] == "DONE" for a in "ab"):
                return
            time.sleep(18)


def supervise():
    with lock(BASE / "supervisor.lock"):
        while enabled():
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
    client = pbs.PBS(EXEC / "precheck.jsonl")
    with lock(BASE / "dual_switch.lock"):
        check_previous(client)
        for a in "ab":
            write(EXEC / a / "reserved_before.json", read(rs_path(a)))
        event(JOURNAL, "DRAIN_PRIOR", **TOKEN)
        with DRAIN.open("x") as out:
            import json

            json.dump(TOKEN, out)
        end = time.monotonic() + 220
        while any(active(BASE / k) for k in ("supervisor.lock", "watch.lock")):
            check(time.monotonic() < end, "Prior control not released")
            time.sleep(2)
        check(
            read(DRAIN) == TOKEN and not pc.stopped() and not (EXEC / "active.json").exists(),
            "Controller fence changed",
        )
        write(EXEC / "active.json", TOKEN)
        child = spawn("supervise")
        print("SWITCHED", stamp(), REV, child.pid, flush=True)


def observe():
    client = pbs.PBS(EXEC / "observations.jsonl")
    live = client.live()
    print(
        "ABCI",
        stamp()["jst"],
        "active",
        enabled(),
        "revision",
        REV,
        "points",
        client.points(),
        "headroom",
        client.storage()["headroom"],
        flush=True,
    )
    for name, key in (("supervisor", "supervisor"), ("heartbeat", "watch")):
        h = read(BASE / (name + ".json"))
        print(
            name,
            active(BASE / (key + ".lock")),
            h["jst"],
            h["host"],
            h["pid"],
            h["revision"],
            h.get("arms"),
        )
    for a in "ab":
        root = ROOT / a
        step = pc.latest(a)
        hist = route.verify_history(a, step)
        validations = sorted(int(x.stem[5:]) for x in (root / "validation").glob("step_*.json"))
        print(
            a,
            step,
            "cursor",
            hist["cursor"],
            "validations",
            validations,
            "writers",
            [active(root / k) for k in LEASES],
            "live_spots",
            live_spots(a, live),
            "history_intact",
            hist["history"] == read(EXEC / a / "preserved_validation.json"),
        )
        grants = []
        for queue, current in (("reserved", read(rs_path(a))), ("spot", read(path(a), {}))):
            j = current.get("job")
            print(
                a,
                queue,
                current.get("status"),
                current.get("waiting"),
                current.get("reason"),
                (current.get("last") or {}).get("id"),
                flush=True,
            )
            if not j:
                continue
            f = route.handoff_slot(root, j, queue)
            row = client.observe(j)
            print(
                a,
                j["id"],
                j["name"],
                row["queue"],
                row["job_state"],
                pbs.nodes_for(row),
                row.get("qtime"),
                row.get("stime"),
                row.get("comment", "")[:130],
                j["revision"],
                flush=True,
            )
            g = read(f / "grant.json")
            if not g:
                continue
            grants.append(j["id"])
            req = hand._request(root, j, f)
            first = g["start"]
            res, curr = read(f / "resume.json"), read(f / "curriculum_resume.json")
            phases = hand.vh._phases(f)
            print(
                a,
                "granted",
                first,
                "owner",
                (read(f / "owner.json") or {}).get("id"),
                "last phase",
                str(phases[-1:])[:360],
                flush=True,
            )
            if not res or not curr:
                continue
            check(
                res["step"] == curr["step"] == first
                and res["identity"] == curr["identity"] == req["identity"]
                and res["model_optimizer_scheduler_rng_and_loader"] is True
                and res["checkpoint"] == str(root / "checkpoints" / f"global_step_{first}"),
                "Invalid resume",
            )
            if queue == "spot":
                check(curr["sampler"] == read(f / "source_boundary.json")["sampler"], "Changed sampler")
            if (root / "checkpoints" / f"global_step_{first}" / "direct.json").exists():
                import json

                s = receipts.boundary(root, req, first)["sampler"]
                check(
                    curr["sampler"] == s["sha256"]
                    and curr["ratios"] == json.loads(s["state_json"])["ratios"],
                    "Curriculum restore mismatch",
                )
            steps = sorted(int(p.stem[7:]) for p in f.glob("update_*.json"))
            print(a, "full restore PASS", first, curr["sampler"], "updates", steps, flush=True)
            for i in sorted({first, *steps[:1], *steps[-1:]}):
                sync = read(f / f"sync_{i}.json")
                if i != first:
                    last = (
                        curr["ratios"]
                        if i == first + 1
                        else read(f / f"update_{i-1}.json")["curriculum"]["next_ratios"]
                    )
                    receipts.check_update(f, req, i, last)
                    print(a, "verified update", i)
                if sync:
                    check(
                        sync["status"] == "PASS"
                        and sync["step"] == i
                        and sync["identity"] == req["identity"]
                        and sync["replicas"] == 4,
                        "Invalid sync",
                    )
                    print(a, "4 replica sync PASS", i)
        check(len(grants) <= 1, "Concurrent grants")
    if JOURNAL.exists():
        for line in JOURNAL.read_text().splitlines()[-4:]:
            print(line[:200])


if __name__ == "__main__":
    check(
        Path.cwd() == pw.cw.RELEASE and (pw.cw.RELEASE / "RELEASE_SHA").read_text().strip() == REV,
        "Wrong release",
    )
    role = sys.argv[1]
    if role == "check":
        check_previous(pbs.PBS(EXEC / "precheck.jsonl"))
    elif role == "observe":
        observe()
    elif role == "switch":
        switch()
    elif role == "launch":
        with lock(EXEC / "launch.lock"):
            check(not DRAIN.exists() and not (EXEC / "switch.log").exists(), "Switch already requested")
            print("DETACHED_SWITCH", spawn("switch").pid, stamp())
    elif role in ("supervise", "watch"):
        check(enabled(), "Inactive")
        (supervise if role == "supervise" else run_watch)()
    else:
        raise ValueError(role)
