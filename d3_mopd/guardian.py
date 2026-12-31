"""One 0390 controller for independent tasks, with a fresh GPU attempt per PBS ID.

Register a frozen, executable-by-bash payload with its required disk reserve. A
payload must write result.json to D3_ATTEMPT before exiting zero: status PASS, or
RESUME_REQUIRED for the next formal allocation. A valid halfway.json status PASS
permits revocation of queued SPOT. All scheduler subprocesses have audit records.
"""
import argparse
import datetime as dt
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import uuid

from . import pbs
from .pbs import (ID, DEADLINE, PROJECT, QUEUES, TERMINAL, POINT_LIMIT, RATE,
                  active, check, event, lock, now, read, sha, stamp, write)

TESTS = {"env":1, "11":1, "31":2, "41":2, "14":1, "34":2, "44":2}
FORMAL = ("r1", "r4")
RELEASE = Path(__file__).resolve().parent.parent
END = {"BLOCKED", "DONE"}


def identity():
    return dict(pid=os.getpid(), host=socket.gethostname(), **stamp())


def task_file(root, name):
    return root / "guardian" / "tasks" / (name + ".json")


def writer(root, name):
    lane = {"11":"r1", "14":"r4"}.get(name, name)
    return root / "guardian" / (lane + ".writer.lock")


def record(root, name, challenge=False):
    if challenge:
        return root / "guardian" / "challengers" / (name + ".json")
    return task_file(root, name)


def lane_for(root, state):
    return writer(root, state["spec"]["task"] + ("_trial" if state.get("challenge") else ""))


def reserve_for(task):
    return (500 if task == "env" else 1600) * 10**9


def register(root, task, payload, nodes, hours, reserve_bytes=None, replace=False,
             reserved_only=False):
    check(task in TESTS or task in FORMAL, "unrecognized task")
    check(nodes in (1, 2) and nodes == TESTS.get(task, nodes), "invalid node count")
    check(1 <= hours <= 24, "expected whole hours, 1 to 24")
    size = reserve_bytes if reserve_bytes is not None else reserve_for(task)
    check(0 < size < pbs.USER_BYTES - pbs.MARGIN, "invalid write reserve")
    if task == "env":
        size = max(reserve_for("env"), size)
    payload = Path(payload).resolve(strict=True)
    check(payload.is_file(), "payload file required")
    spec = dict(root=str(root), task=task, payload=str(payload), payload_sha=sha(payload),
                python=sys.executable, release=str(RELEASE), nodes=nodes, hours=hours,
                guardian_sha=sha(RELEASE / "d3_mopd/guardian.py"),
                pbs_sha=sha(RELEASE / "d3_mopd/pbs.py"),
                reserve_bytes=size, queues=["reserved"] if task == "r4" or reserved_only
                else ["reserved","spot"])
    with lock(root / "guardian/controller.lock", wait=True):
        path = task_file(root, task)
        old = read(path)
        if old:
            if old["spec"] == spec and not replace:
                return old
            check(replace and old["status"] == "BLOCKED" and not old["jobs"]
                  and not active(writer(root, task)), "not an inactive failed task")
            write(root / "guardian/history" / (task + "." + old["registration"] + ".json"), old)
        check(now() < DEADLINE, "delegation expired")
        state = dict(spec=spec, status="READY", jobs={}, registration=uuid.uuid4().hex,
                     created=stamp(), external_count=0, consecutive=0, segment=0)
        write(path, state)
        return state


def skipped(folder, reason):
    write(folder / "skipped.json", dict(reason=reason, **stamp()))
    print("D3 job skipped:", reason, flush=True)
    return 0


def run_payload(root, folder, spec, token, lease):
    audit = folder / "commands.jsonl"
    client = pbs.PBS(audit)
    usage = client.storage()
    write(folder / "storage_start.json", dict(usage, **stamp()))
    if usage["headroom"] < spec["reserve_bytes"]:
        write(folder / "result.json", dict(status="FAIL", error="insufficient storage", **stamp()))
        return 66
    check(sha(spec["payload"]) == spec["payload_sha"], "payload changed")
    argv = ["/bin/bash", spec["payload"]]
    if read(folder / "request.json", {}).get("job", {}).get("challenge"):
        argv = [sys.executable, "-B", "-E", "-s", "-m", "d3_mopd.t4_worker"]
    env = dict(os.environ, D3_ATTEMPT=str(folder), D3_ROOT=str(root), D3_TASK=spec["task"],
               D3_QUEUE=token["queue"], D3_GENERATION=token["generation"],
               D3_RESERVE_BYTES=str(spec["reserve_bytes"]))
    signals = []
    event(audit, "PAYLOAD_START", argv=argv, token=token, sha=spec["payload_sha"])
    proc = subprocess.Popen(argv, env=env, start_new_session=True, pass_fds=(lease.fileno(),))

    def relay(sig, _frame):
        signals.append(sig)
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass

    signal.signal(signal.SIGTERM, relay)
    signal.signal(signal.SIGINT, relay)
    try:
        failures = 0
        while proc.poll() is None:
            write(folder / "heartbeat.json", dict(pid=proc.pid, id=token["id"],
                  generation=token["generation"], **stamp()))
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                if signals:
                    break
                try:
                    sample = client.storage()
                    write(folder / "storage.json", dict(sample, **stamp()))
                    failures = 0
                    if sample["headroom"] >= 0:
                        continue
                except Exception as e:
                    event(audit, "QUOTA_UNKNOWN", error=str(e))
                    failures += 1
                    if failures < 3:
                        continue
                write(folder / "result.json", dict(status="FAIL", error="storage guard", **stamp()))
                break
    finally:
        if proc.poll() is None:
            relay(signal.SIGTERM, None)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                relay(signal.SIGKILL, None)
                proc.wait(timeout=15)
        event(audit, "PAYLOAD_END", argv=argv, rc=proc.returncode, signals=signals)
    result = read(folder / "result.json", {})
    outcome = dict(token=token, rc=proc.returncode, signals=signals, status=result.get("status"),
                   result_sha=sha(folder / "result.json") if (folder / "result.json").exists() else None,
                   **stamp())
    write(folder / "outcome.json", outcome)
    if signals:
        return 128 + int(signals[0])
    if proc.returncode != 0:
        return proc.returncode if proc.returncode > 0 else 128 - proc.returncode
    if result.get("status") == "PASS" or (
            spec["task"] in FORMAL and result.get("status") == "RESUME_REQUIRED"):
        return 0
    print("Missing explicit PASS or continuation receipt", flush=True)
    return 65


def worker(root, folder):
    check(root / "pairs" in folder.parents, "invalid attempt path")
    request = read(folder / "request.json")
    spec, job = request["spec"], request["job"]
    name, q = spec["task"], job["queue"]
    jid = os.environ["PBS_JOBID"]
    check(spec["root"] == str(root) and spec["release"] == str(RELEASE)
          and job["folder"] == str(folder) and ID.fullmatch(jid), "worker identity")
    check(pbs.queue_allowed(spec, q), "queue not allowed")
    if spec.get("formal_spot"):
        check(q == "spot" and job.get("spot_spec") == spec, "unbound SPOT worker")
        pbs.check_spot_policy(root, spec, request["registration"])
    if "PBS_QUEUE" in os.environ:
        check(os.environ["PBS_QUEUE"] == QUEUES[q], "actual PBS queue mismatch")
    check(job["name"] == os.environ["PBS_JOBNAME"], "wrong job name")
    check(sha(RELEASE / "d3_mopd/guardian.py") == spec["guardian_sha"] and
          sha(RELEASE / "d3_mopd/pbs.py") == spec["pbs_sha"], "guardian release changed")
    write(folder / "boot.json", dict(id=jid, **identity()))
    for _ in range(120):
        submit = read(folder / "submitted.json")
        if submit:
            break
        time.sleep(1)
    check(submit and submit["id"] == jid, "unconfirmed qsub identity")
    hosts = list(dict.fromkeys(Path(os.environ["PBS_NODEFILE"]).read_text().split()))
    check(len(hosts) == spec["nodes"], "wrong number of physical nodes")
    write(folder / "hosts", "".join(h + "\n" for h in hosts))
    pair = folder.parent
    with lock(pair / "gate.lock", wait=True):
        state = read(record(root, name, job.get("challenge")))
        current = state.get("jobs", {}).get(q, {})
        if (pbs.effective_spec(state, current) != spec or state["registration"] != request["registration"]
                or state["status"] != "OPEN" or
                current.get("folder") != str(folder) or (folder / "revoked.json").exists()
                or (root / "STOP").exists()):
            return skipped(folder, "inactive, revoked or stopped")
        check(sha(folder / "stage.pbs") == current["script_sha"], "PBS script modified")
        if (pair / "owner.json").exists():
            return skipped(folder, "paired owner already admitted")
        token = dict(id=jid, generation=uuid.uuid4().hex, registration=state["registration"],
                     folder=str(folder), queue=q,
                     task=name, **identity())
        acquiring = lock(lane_for(root, state))
        try:
            lease = acquiring.__enter__()
        except BlockingIOError:
            return skipped(folder, "existing training writer")
        try:
            write(folder / "owner.json", token)
            write(pair / "owner.json", token)
        except BaseException:
            acquiring.__exit__(None, None, None)
            raise
    try:
        return run_payload(root, folder, spec, token, lease)
    finally:
        acquiring.__exit__(None, None, None)


def completed_payload(folder, owner, result, outcome):
    status = result.get("status")
    return (owner and outcome.get("rc") == 0 and not outcome.get("signals")
            and outcome.get("token") == owner and status in ("PASS", "RESUME_REQUIRED")
            and status == outcome.get("status") and outcome.get("result_sha") == sha(folder / "result.json"))


def classify(job, row):
    """Only observed terminal jobs reach this point. External signs never cover a real FAIL."""
    folder = Path(job["folder"])
    if (folder / "revoked.json").exists() or (folder / "skipped.json").exists():
        return "SKIPPED"
    code = str(row.get("Exit_status", ""))
    text = " ".join(str(row.get("comment", "")).split()).lower()
    result = read(folder / "result.json", {})
    outcome = read(folder / "outcome.json", {})
    owner = read(folder / "owner.json")
    if owner and owner["id"] != job["id"]:
        return "IDENTITY_ERROR"
    if result.get("status") == "FAIL":
        return "PAYLOAD_FAILURE"
    if code == "0" and completed_payload(folder, owner, result, outcome):
        return result["status"]
    if outcome and outcome.get("rc") not in (0, -15, -9, 137, 143) and not outcome.get("signals"):
        return "PAYLOAD_FAILURE"
    if code in ("271","265") and re.fullmatch(
            r"(?:job run at .+ and )?terminated by root@[a-z0-9_.-]+", text):
        return "EXTERNAL_ROOT"
    if code == "-29" and "exceed" in text and "walltime" in text:
        return "EXTERNAL_WALLTIME"
    if re.fullmatch(r"(?:job run at .+ and )?(?:execution host down|node failure|system maintenance)", text):
        return "EXTERNAL_NODE"
    return "UNCLASSIFIED"


def capacity_interruption(job, row, owner, spec):
    """Recognize only a quota refusal by this allocation, before a save.

    Reserved workers use a pinned older release. Cross-check their final
    traceback against the independently recorded host quota and outcome.
    Stale samples, a generic failed application or an actual I/O failure
    are not enough to schedule another allocation.
    """
    f = Path(job["folder"])
    if (not owner or owner.get("id") != job["id"] or owner.get("folder") != str(f)
            or owner.get("task") != spec["task"] or row.get("job_state") not in TERMINAL):
        return False
    code = str(row.get("Exit_status"))
    if code == "66":
        rec = read(f / "storage_start.json", {})
        result = read(f / "result.json", {})
        return (result.get("status") == "FAIL" and result.get("error") == "insufficient storage"
                and not (f / "outcome.json").exists()
                and type(rec.get("headroom")) is int and rec["headroom"] < spec["reserve_bytes"])
    out = read(f / "outcome.json", {})
    sample = read(f / "storage.json", {})
    if (code != "1" or out.get("token") != owner or out.get("rc") != 1
            or out.get("signals") != [] or out.get("status") is not None
            or (f / "result.json").exists() or type(sample.get("headroom")) is not int
            or sample["headroom"] >= 2_400_000_000_000):
        return False
    try:
        age = dt.datetime.fromisoformat(out["utc"]) - dt.datetime.fromisoformat(sample["utc"])
        if not 0 <= age.total_seconds() <= 120:
            return False
        log = f / "container_0.log"
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 2**20))
            tail = stream.read().decode(errors="replace")
    except (OSError, KeyError, TypeError, ValueError):
        return False
    _, trace, last = tail.rpartition("Traceback (most recent call last):")
    return bool(trace and 'training.py"' in last and "in guard_save" in last
                and "d3_mopd.pbs.Unknown: save blocked by capacity or stale quota" in last.splitlines())


def wall_hours(row):
    raw = row.get("Resource_List", {}).get("walltime", "")
    check(re.fullmatch(r"\d+:\d\d:\d\d", raw), "missing walltime on another SPOT request")
    h, m, s = map(int, raw.split(":"))
    return Decimal(h * 3600 + m * 60 + s) / 3600


def account(rows, states):
    counts = {k:0 for k in QUEUES}
    reserved_points = Decimal(0)
    bytes_needed = 0
    seen = set()
    for state in states:
        spec = state["spec"]
        if state["jobs"]:
            bytes_needed += spec["reserve_bytes"]
        for q, job in state["jobs"].items():
            counts[q] += spec["nodes"]
            if job.get("id"):
                seen.add(job["id"])
            if q == "spot":
                reserved_points += RATE * pbs.effective_spec(state, job)["hours"] * spec["nodes"]
    for jid,row in rows.items():
        if jid in seen or row["job_state"] in TERMINAL:
            continue
        for q,queue in QUEUES.items():
            if row["queue"] != queue:
                continue
            count = pbs.nodes_for(row)
            counts[q] += count
            if q == "spot":
                reserved_points += RATE * count * wall_hours(row)
    return counts, reserved_points, bytes_needed


def check_final(root, state, job):
    """A saved rollout 200 may still need a fresh allocation for validation."""
    from .checkpoint import recover
    from .curriculum import digest
    spec = pbs.effective_spec(state, job)
    name = spec["task"]
    run = root / "runs" / name
    recipe = read(run / "recipe.json")
    r = int(name[1])
    identity_hash = digest(recipe)
    result = read(Path(job["folder"]) / "result.json")
    validation = read(run / "validation" / "step_200.json")
    check(recipe["rollouts"] == 200 and recipe["responses"] == r and recipe["arm"] == name
          and result["status"] == "PASS" and result["task"] == name and result["job"] == job["id"]
          and result["release"] == Path(spec["release"]).name and result["synchronized"] is True
          and result["responses"] == r and result["completed_rollouts"] == 200
          and result["optimizer_updates"] == 200*r and result["identity"] == identity_hash,
          "invalid final training receipt")
    proof = recover(run, identity=identity_hash, responses=r)
    check(proof and proof["status"] == "PASS" and proof["next_rollout_id"] == 200
          and proof["optimizer_updates"] == 200*r
          and validation and validation["arm"] == name and validation["step"] == 200
          and validation["identity"] == identity_hash and validation["status"] == "PASS"
          and validation["samples"] == 1024 and validation["split"] == "validation"
          and validation["checkpoint_identity"] == result["checkpoint_identity"]
          == proof["checkpoint_identity"], "incomplete final checkpoint or validation")


class Guardian:
    def __init__(self, root, client=None, *, until_complete=None):
        self.root = root.resolve()
        self.control = self.root / "guardian"
        self.log = self.control / "actions.jsonl"
        self.pbs = client or pbs.PBS(self.log)
        self.registrations = {}
        if until_complete is not None:
            check(len(until_complete) == len(set(until_complete)) == len(FORMAL)
                  and all(re.fullmatch(r"[0-9a-f]{32}", key) for key in until_complete),
                  "expected the existing r1 and r4 registrations, in that order")
            self.registrations = dict(zip(FORMAL, until_complete))

    def formal_state(self, name):
        state = read(task_file(self.root, name))
        check(name in self.registrations and state and state["registration"] == self.registrations[name],
              "missing or replaced registration for " + name)
        spec = state["spec"]
        queues = spec["queues"]
        valid = (spec["nodes"] == 1 and (queues == ["reserved"] or
                 (name == "r1" and queues == ["reserved", "spot"])))
        if spec["nodes"] == 2:
            from . import handoff
            valid = handoff.accepted(self, state)
        check(spec["root"] == str(self.root) and spec["task"] == name and valid,
              "unexpected formal specification for " + name)
        return state

    def states(self):
        if self.registrations:
            return [self.formal_state(name) for name in FORMAL]
        return [read(path) for path in sorted((self.control / "tasks").glob("*.json"))]

    def save(self, st):
        st["updated"] = stamp()
        write(record(self.root, st["spec"]["task"], st.get("challenge")), st)

    def stopped(self):
        if (self.root / "STOP").is_file():
            return True
        if not self.registrations:
            return now() >= DEADLINE
        # A blocked arm is not a successful completion. Missing or changed
        # registrations fail closed in states() before reconciliation.
        try:
            return all(st["status"] == "DONE" and not st["jobs"]
                       and (st.get("pass_receipt") or {}).get("result") == "PASS"
                       and st["pass_receipt"].get("final_verified") is True for st in self.states())
        except (OSError, KeyError, TypeError, ValueError, pbs.Unknown):
            return False

    def routes(self, st):
        # A granted T4 pair is never a source of new direct submissions.
        # After its owner exits, handoff.tick creates a new challenger.
        if st.get("handoff"):
            return ()
        if self.registrations and (self.control / "prefer_t4.json").exists():
            from . import handoff
            cfg = handoff.options(self)
            if cfg.get("formal_spot"):
                return ("reserved", "spot")
            if cfg.get("r1_reserved_only"):
                return ("reserved",)
        return st["spec"]["queues"]

    def route_allowed(self, st, queue):
        return queue in self.routes(st)

    def submission_spec(self, st, q):
        if q == "spot" and "spot" not in st["spec"]["queues"]:
            from . import handoff
            return handoff.spot_spec(self, st)
        return st["spec"]

    def continuation_allowed(self, job):
        folder = Path(job["folder"])
        request = read(folder / "request.json")
        spec = request["spec"]
        state = self.formal_state(spec["task"])
        if job.get("challenge"):
            from . import handoff
            state = handoff.bound_candidate(self, state)
        return (state["registration"] == request["registration"]
                and pbs.effective_spec(state, job) == spec == self.submission_spec(state, job["queue"])
                and state["status"] == "OPEN" and state["jobs"].get(job["queue"]) == job
                and self.route_allowed(state, job["queue"]) and request["job"] == job
                and folder.parent == Path(state["pair"])
                and folder.parent.parent == self.root / "pairs" / spec["task"]
                and not (self.root / "STOP").exists())

    def complete(self, st):
        if st["jobs"]:
            return
        if st["status"] in ("FINISHING", "BLOCKING"):
            st["status"] = "DONE" if st["status"] == "FINISHING" else "BLOCKED"
        elif st["status"] in ("NEXT", "OPEN"):
            if st["status"] == "NEXT":
                st["segment"] += 1
            st["status"] = "READY"
        self.save(st)

    def end_job(self, st, q, job, row):
        spec = pbs.effective_spec(st, job)
        folder = Path(job["folder"])
        pair = folder.parent
        with lock(pair / "gate.lock", wait=True):
            owner = read(pair / "owner.json", {})
            if owner.get("folder") == str(folder):
                check(not active(lane_for(self.root, st)), "ended writer still holds lock")
            reason = classify(job, row)
            if (reason == "PAYLOAD_FAILURE" and self.registrations and spec["task"] == "r4"
                    and st["registration"] == self.registrations["r4"]
                    and owner.get("registration") == st["registration"]
                    and capacity_interruption(job, row, owner, spec)):
                from . import handoff
                proof = handoff.latest(self, "r4")
                if handoff.validated(self, "r4", proof):
                    reason = "EXTERNAL_CAPACITY"
                    event(self.log, "CAPACITY_RETRY", job_id=job["id"],
                          checkpoint=proof["checkpoint_identity"], step=proof["next_rollout_id"])
            if (reason == "UNCLASSIFIED" and q == "spot" and spec["task"] == "r1"
                    and self.registrations and (folder/"reserved_retire.json").exists()):
                from . import handoff
                if handoff.reserved_retirement(self, st, job, row, owner):
                    reason = "RESERVED_RETIRE"
            retirement = read(folder/"t4_retire.json",{})
            if (spec["nodes"] == 1 and retirement.get("job") == job["id"]
                    and retirement.get("candidate") and retirement.get("trial") and retirement.get("fallback")
                    and reason == "UNCLASSIFIED" and str(row.get("Exit_status")) in ("265","271","143","-15")):
                reason = "T4_RETIRE"
            report = dict(job=job, result=reason, pbs=job["observation"], **stamp())
            if reason == "PASS" and self.registrations:
                check(not st.get("challenge"), "unadopted candidate cannot finish the campaign")
                check_final(self.root, st, job)
                report["final_verified"] = True
            if q == "spot":
                event(self.log, "SPOT_TERMINAL", job_id=job["id"], task=spec["task"],
                      nodes=spec["nodes"], walltime=(row.get("resources_used") or {}).get("walltime"),
                      requested_ceiling=str(RATE * spec["nodes"] * spec["hours"]))
            write(folder / "terminal.json", report)
            event(self.log, "TERMINAL", report=report)
            if self.registrations and job.get("challenge"):
                from . import trial_gc
                trial_gc.enqueue(self, report)
            st["last_terminal"] = report
            del st["jobs"][q]
            if reason == "PASS":
                st.update(status="FINISHING", pass_receipt=report)
            elif reason == "RESUME_REQUIRED" and spec["task"] in FORMAL:
                st.update(status="NEXT", continuation_receipt=report, consecutive=0)
            elif reason.startswith("EXTERNAL"):
                st["external_count"] += 1
                st["consecutive"] += 1
                delay = min(1800, 30 * 2**min(6, st["consecutive"] - 1))
                st["next_after"] = (now() + dt.timedelta(seconds=delay)).isoformat()
            elif reason not in ("SKIPPED","T4_RETIRE","RESERVED_RETIRE") and st["status"] in ("OPEN","RETIRING"):
                st.update(status="BLOCKING", error=report)
            self.save(st)
            if owner.get("folder") == str(folder):
                # Old writer is dead and committed result recorded. Surviving Q
                # may take over iff state remains OPEN. Completed/failed pairs
                # are fenced by state before any lock is released.
                os.replace(pair / "owner.json", folder / "retired_owner.json")

    def rejected(self, st, q, job):
        folder = Path(job["folder"])
        proof = read(folder / "rejected.json")
        check(proof["job"] == job == read(folder / "intent.json")["job"]
              and not (folder / "submitted.json").exists() and not (folder / "boot.json").exists(),
              "conflicting submission evidence")
        count = st.setdefault("refusals", {}).get(q, {}).get("count", 0) + 1
        delay = min(1800, 60 * 2**min(5, count-1))
        st["refusals"][q] = dict(count=count, proof=proof,
                                  retry_after=(now()+dt.timedelta(seconds=delay)).isoformat())
        del st["jobs"][q]
        self.save(st)
        event(self.log, "QSUB_REJECTED", task=st["spec"]["task"], **st["refusals"][q])

    def can_revoke(self, st, job, owner):
        """Recheck the candidate and winner under this pair's admission gate."""
        folder = Path(job["folder"])
        request = read(folder / "request.json")
        check(folder.parent == Path(st["pair"]) and request["registration"] == st["registration"]
              and request["spec"] == pbs.effective_spec(st, job) and request["job"]["script_sha"] == job["script_sha"]
              and read(folder / "submitted.json")["id"] == job["id"], "stale backup")
        if (self.root / "STOP").exists() or st["status"] != "OPEN":
            return True
        # After T4 adoption the challenger record is closed. Its non-winning
        # sibling cannot train and must not delay reset if the owner dies.
        if st.get("handoff") and job.get("challenge") and job["id"] != st["handoff"]["id"]:
            return True
        if not owner or read(folder.parent / "owner.json") != owner:
            return False
        winner = Path(owner["folder"])
        current = st["jobs"][owner["queue"]]
        check(winner.parent == folder.parent and winner != folder and current["folder"] == str(winner)
              and owner["registration"] == st["registration"] and current.get("id") == owner["id"]
              and read(winner / "owner.json") == owner, "owner identity conflict")
        if current["observation"]["job_state"] != "R":
            return False
        half = read(winner / "halfway.json", {})
        if owner["queue"] != "spot" and half.get("status") != "PASS":
            return False
        # The payload may have committed and relinquished the lease while PBS
        # still reports R. Only a sealed, successful outcome then suffices.
        result = read(winner / "result.json", {})
        outcome = read(winner / "outcome.json", {})
        if completed_payload(winner, owner, result, outcome):
            return True
        heart = read(winner / "heartbeat.json", {})
        return (not outcome and result.get("status") != "FAIL" and heart.get("id") == owner["id"]
                and heart.get("generation") == owner["generation"]
                and (owner["queue"] == "spot" or half.get("generation") == owner["generation"])
                and 0 <= (now()-dt.datetime.fromisoformat(heart["utc"])).total_seconds() <= 120
                and active(lane_for(self.root, st)))

    def reconcile(self, st):
        if not st["jobs"]:
            self.complete(st)
            return
        pair = Path(st["pair"])
        for q, job in list(st["jobs"].items()):
            folder = Path(job["folder"])
            if not job.get("id"):
                if (folder / "rejected.json").exists():
                    self.rejected(st, q, job)
                    continue
                if not (folder / "intent.json").exists():
                    # Controller stopped after saving the intent path but before
                    # PBS.submit wrote its durable invocation marker.
                    del st["jobs"][q]
                    self.save(st)
                    continue
                job["id"] = self.pbs.reconcile(job)
                self.save(st)
            row = self.pbs.observe(job)
            job["observation"] = {k:row.get(k) for k in (
                "job_state","Exit_status","comment","stime","obittime","resources_used")}
            if row["job_state"] in TERMINAL:
                self.end_job(st, q, job, row)
        owner = read(pair / "owner.json", {})
        if owner and not any(j["folder"] == owner["folder"] for j in st["jobs"].values()):
            # Recover a controller crash between recording a terminal event and
            # retiring the corresponding owner. Never assume it released its lease.
            with lock(pair / "gate.lock", wait=True):
                old = Path(owner["folder"])
                check(old.parent == pair and read(old / "terminal.json")["job"]["id"] == owner["id"]
                      and not active(lane_for(self.root, st)), "stale owner unresolved")
                os.replace(pair / "owner.json", old / "retired_owner.json")
                owner = {}
        for q,job in list(st["jobs"].items()):
            if job["observation"]["job_state"] not in ("Q","H") or job["folder"] == owner.get("folder"):
                continue
            cancel = ((self.root / "STOP").exists() or st["status"] != "OPEN"
                      or bool(st.get("handoff") and job.get("challenge")
                              and job["id"] != st["handoff"]["id"]))
            if owner:
                current = st["jobs"][owner["queue"]]
                check(current.get("id") == owner["id"], "owner identity conflict")
                halfway = read(Path(owner["folder"]) / "halfway.json", {})
                if current["observation"]["job_state"] == "R":
                    cancel |= owner["queue"] == "spot" or halfway.get("status") == "PASS"
            if cancel:
                self.pbs.cancel_queued(job, lambda: self.can_revoke(st, job, owner),
                                       held_sibling=bool(owner or st.get("handoff")) or st["status"] in ("FINISHING", "NEXT", "RETIRING", "BLOCKING"))
        self.complete(st)
        self.save(st)

    def propose(self, st, q):
        if self.stopped():
            return
        spec = self.submission_spec(st, q)
        task = spec["task"]
        check(self.route_allowed(st, q) and pbs.queue_allowed(spec, q), "forbidden route")
        check(st["status"] in ("READY","OPEN") and q not in st["jobs"], "duplicate task route")
        check(sha(spec["payload"]) == spec["payload_sha"], "payload drift")
        if st["status"] == "READY":
            pair = self.root / "pairs" / task / uuid.uuid4().hex
            pair.mkdir(parents=True)
            st.update(pair=str(pair), status="OPEN")
        pair = Path(st["pair"])
        folder = pair / q
        if folder.exists():
            folder = pair / (q + "-" + uuid.uuid4().hex)
        folder.mkdir()
        job = dict(folder=str(folder), queue=q, name="0390_d3_" + task + "_" + q[0])
        if spec.get("formal_spot"):
            job["spot_spec"] = spec
        if st.get("challenge"):
            job.update(challenge=True, qualified=bool(st.get("qualified")))
        write(folder / "stage.pbs", pbs.render(spec,job))
        job["script_sha"] = sha(folder / "stage.pbs")
        write(folder / "request.json", dict(spec=spec, job=job, registration=st["registration"]))
        st["jobs"][q] = job
        self.save(st)
        try:
            if self.registrations:
                job["id"] = self.pbs.submit(job, continuation=self.continuation_allowed)
            else:
                job["id"] = self.pbs.submit(job)
        except pbs.Rejected:
            self.rejected(st, q, job)
            return False
        st.get("refusals", {}).pop(q, None)
        self.save(st)
        event(self.log, "SUBMITTED", job=job, registration=st["registration"], segment=st["segment"])
        return True

    def admit(self, states):
        waiting = [s for s in states if s["status"] in ("OPEN", "READY")
                   and any(q not in s["jobs"] for q in self.routes(s))
                   and (not s.get("next_after") or now() >= dt.datetime.fromisoformat(s["next_after"]))
                   and (not s["jobs"] or not (Path(s["pair"])/"owner.json").exists())]
        if not waiting or self.stopped():
            return
        used = self.pbs.storage()
        # Only the two explicitly registered formal runs can opt in. Their
        # candidates already carry their own PBS IDs and resource reservations.
        # Retain the original queue policy for qualification and older runs.
        formal_only = False
        per_job_storage = False
        if self.registrations and (self.control / "prefer_t4.json").exists():
            from . import handoff
            policy = handoff.options(self)
            formal_only = policy.get("admission_mode") == "d3_formal_only"
            per_job_storage = formal_only and policy.get("storage_admission") == "per_job"
        counts, points, reserved = account({} if formal_only else self.pbs.live(), states)
        point_room = None
        ready = {}
        busy_lanes = {lane_for(self.root,s) for s in states if s["jobs"]}
        for st in waiting:
            spec = st["spec"]
            lane = lane_for(self.root, st)
            if not st["jobs"] and (lane in busy_lanes or active(lane)):
                continue
            for q in self.routes(st):
                if (not formal_only and q == "reserved" and st.get("challenge") and spec["task"] == "r1"
                        and self.formal_state("r4")["status"] != "DONE"):
                    # Do not take R4's only two slots during a retry backoff.
                    continue
                if q in st["jobs"] or (not formal_only and counts[q]+spec["nodes"] > 3):
                    continue
                refusal = st.get("refusals", {}).get(q)
                if refusal and now() < dt.datetime.fromisoformat(refusal["retry_after"]):
                    continue
                need_bytes = 0 if st["jobs"] else spec["reserve_bytes"]
                # A queued alternative has not allocated its checkpoint space.
                # Always require enough real space for this worker to start.
                charged = 0 if per_job_storage else reserved
                required = spec["reserve_bytes"] if per_job_storage else need_bytes
                if used["headroom"] < charged + required:
                    st["admission"] = dict(reason="storage", reserved=charged, required=required, **used)
                    self.save(st)
                    continue
                if q not in ready:
                    try:
                        ready[q] = self.pbs.ready(q)
                    except Exception as e:
                        event(self.log, "QUEUE_UNKNOWN", queue=q, error=str(e))
                        ready[q] = False
                if not ready[q]:
                    continue
                cost = RATE * spec["nodes"] * self.submission_spec(st, q)["hours"] if q == "spot" else Decimal(0)
                if q == "spot":
                    if point_room is None:
                        user, group = self.pbs.points()
                        point_room = min(POINT_LIMIT-user, group)
                    event(self.log, "SPOT_BUDGET", task=spec["task"], user_used=str(user),
                          user_available=str(POINT_LIMIT-user), group_available=str(group),
                          pending_ceiling=str(points), candidate_ceiling=str(cost), rate=str(RATE),
                          allowed=point_room >= points + cost)
                    if point_room < points + cost:
                        st["admission"] = dict(reason="points", remaining=str(point_room),
                                               projected=str(points+cost))
                        self.save(st)
                        continue
                if self.stopped():
                    return
                st.pop("admission", None)
                if not self.propose(st, q):
                    continue
                reserved += need_bytes
                counts[q] += spec["nodes"]
                points += cost
                busy_lanes.add(lane)

    def once(self):
        with lock(self.control / "controller.lock"):
            states = self.states()
            failures = {}
            for state in states:
                if state["status"] in END:
                    continue
                try:
                    self.reconcile(state)
                except Exception as e:
                    failures[state["spec"]["task"]] = repr(e)
            extra = []
            if self.registrations and (self.control/"prefer_t4.json").exists() and not failures:
                try:
                    from . import handoff
                    extra = handoff.tick(self, states)
                    from . import trial_gc
                    trial_gc.drain(self)
                except Exception as e:
                    failures["handoff"] = repr(e)
            if not failures:
                try:
                    self.admit(extra + states)
                except Exception as e:
                    failures["admission"] = repr(e)
            if failures:
                event(self.log, "UNKNOWN", errors=failures)
            summary = dict(**identity(), deadline=None if self.registrations else DEADLINE.isoformat(),
                           until_complete=self.registrations, release=RELEASE.name, stopped=self.stopped(),
                           errors=failures, statuses={s["spec"]["task"]:s["status"] for s in states})
            if extra:
                summary["challengers"] = {s["spec"]["task"]:s["status"] for s in extra}
            write(self.control / "heartbeat.json", summary)
            return summary

    def run(self, interval):
        check(15 <= interval <= 300, "poll interval must be between 15 and 300 seconds")
        with lock(self.control / "run.lock"):
            while True:
                try:
                    print(json.dumps(self.once()), flush=True)
                except Exception as e:
                    event(self.log, "TICK_FAILED", error=repr(e))
                if self.stopped():
                    return
                time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("register","worker","run","once","status"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, required=True)
        if name == "register":
            p.add_argument("--task", choices=sorted(TESTS)+list(FORMAL), required=True)
            p.add_argument("--payload", type=Path, required=True)
            p.add_argument("--nodes", type=int, required=True)
            p.add_argument("--hours", type=int, required=True)
            p.add_argument("--reserve-bytes", type=int)
            p.add_argument("--replace", action="store_true")
            p.add_argument("--reserved-only", action="store_true")
        if name == "worker":
            p.add_argument("--attempt", type=Path, required=True)
        if name == "run":
            p.add_argument("--interval", type=int, default=40)
            p.add_argument("--until-complete", nargs=2, metavar=("R1_REG", "R4_REG"))
    a = parser.parse_args()
    root = a.root.resolve()
    g = Guardian(root, until_complete=getattr(a, "until_complete", None))
    if a.action == "register":
        print(json.dumps(register(root, a.task, a.payload, a.nodes, a.hours, a.reserve_bytes,
                                  a.replace, a.reserved_only), indent=2))
    elif a.action == "worker":
        check(os.environ.get("PBS_QUEUE") in QUEUES.values(), "missing or unknown PBS_QUEUE")
        return worker(root, a.attempt.resolve())
    elif a.action == "status":
        print(json.dumps(dict(tasks=g.states(), heartbeat=read(g.control / "heartbeat.json"),
                              run_lock_held=active(g.control / "run.lock")), indent=2))
    elif a.action == "once":
        summary = g.once()
        print(json.dumps(summary))
        return 1 if summary["errors"] else 0
    else:
        g.run(a.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
