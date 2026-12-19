"""Reserved-only D³@verl R=1. Each successful allocation commits one stage.

A bootstrap interrupted after a durable save is still in the same stage. It can
resume at its limit to finish validation. A checkpoint alone never qualifies a
stage. The supervisor runs separately from the PBS controller.
"""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import time
import uuid

from d3_mopd import pbs
from d3_mopd.pbs import active, check, event, lock, now, read, sha, stamp, write
from d4_mopd.job_exit import failure_result
from d4_mopd.walltime_retry import retry_assessment
from .control_worker import NAMES, NODES, QUEUE, RELEASE, process, render, worker

STAGES = {"qualify4": (0, 4), "qualify8": (4, 8), "train": (8, 200)}
NEXT = {"qualify4": "qualify8", "qualify8": "train"}
END = {"BLOCKED", "DONE"}


def require_save_headroom(folder):
    """Fail before writing a ~428 GB checkpoint on stale or low quota."""
    folder = Path(folder)
    usage = read(folder / "storage.json") or read(folder / "storage_start.json")
    check(usage and -30 <= (now() - dt.datetime.fromisoformat(usage["utc"])).total_seconds() < 180
          and usage["headroom"] >= 500_000_000_000,
          "save blocked by stale quota or less than 500 GB headroom")


def classify(job, row, request):
    """Called only after PBS.observe bound owner, job name, queue and script."""
    folder = Path(job["folder"])
    owner = read(folder / "owner.json")
    outcome = read(folder / "outcome.json")
    result = failure_result(job)
    identity = request["identity"]
    if owner and (owner["id"] != job["id"] or owner["request_sha"] != job["request_sha"]):
        return "WRONG_WRITER"
    if (folder / "worker_error.json").exists():
        return "WORKER_ERROR"
    if outcome and (not owner or outcome["id"] != job["id"]):
        return "WRONG_OUTCOME"
    if result and (not owner or result.get("identity") != identity):
        return "UNBOUND_RESULT"
    code = str(row.get("Exit_status"))
    comment = " ".join(str(row.get("comment", "")).lower().split())
    if result.get("status") == "FAIL":
        decision = retry_assessment(row, result, job, identity)
        return ("EXTERNAL_" if decision["allowed"] else "FAIL_") + decision["reason"]
    if result.get("status") not in (None, "RUNNING", "PASS"):
        return "UNRECOGNIZED_RESULT"
    if code == "0" and owner and outcome and result.get("status") == "PASS":
        if (outcome["rc"] == 0 and not outcome["signals"] and
                outcome["result_sha"] == sha(folder / "result.json")
                and result["step"] == request["limit"]):
            return "PASS"
        return "INVALID_COMPLETION"
    if outcome and outcome["rc"] not in (0, -15, -9, 137, 143) and not outcome["signals"]:
        return "PAYLOAD_FAILURE"
    if code in ("265", "271") and re.fullmatch(
            r"(?:job run at .+ and )?terminated by root@[a-z0-9_.-]+", comment):
        return "EXTERNAL_ROOT"
    if code == "-29" and re.fullmatch(r"(?:job run at .+ and )?exceeded resource walltime", comment):
        return "EXTERNAL_WALLTIME"
    if re.fullmatch(r"(?:job run at .+ and )?(?:execution host down|node failure|system maintenance)", comment):
        return "EXTERNAL_NODE"
    return "UNCLASSIFIED"


def peer_usage(peer, live):
    """Read Slime reservations under its submission lock. Never change them."""
    reserved_bytes = 0
    seen = set()
    missing = []
    for path in sorted(peer.glob("tasks/*.json")) + sorted(peer.glob("challengers/*.json")):
        state = read(path)
        jobs = state["jobs"]
        if not jobs:
            continue
        folders = {j["folder"] for j in jobs.values()}
        if not folders <= seen:
            reserved_bytes += state["spec"]["reserve_bytes"]
            seen.update(folders)
        for j in jobs.values():
            if not j.get("id") or j["id"] not in live:
                missing.append(j.get("id") or j["folder"])
    return reserved_bytes, missing


def valid_start(stage, step):
    first, limit = STAGES[stage]
    return (type(step) is int and first <= step <= limit
            and (step in (first, limit) or (stage == "train" and step % 5 == 0)))


class Guardian:
    def __init__(self, root, client=None, runtime=None):
        if runtime is None:
            from . import runtime
        self.runtime = runtime
        self.root = root.resolve(strict=True)
        self.directory = self.root / "guardian"
        self.log = self.directory / "commands.jsonl"
        self.state = self.directory / "state.json"
        self.client = client or pbs.PBS(self.log)
        self.path = self.root / "plan.json"
        self.plan_sha = sha(self.path)
        self.plan = plan = read(self.path)
        check(plan["root"] == str(self.root) and plan["release"] == str(RELEASE)
              and plan["identity"] and Path(plan["python"]).is_absolute()
              and 0 < plan["reserve_bytes"] < pbs.USER_BYTES - pbs.MARGIN,
              "invalid D3@verl release or plan")
        self.peer = Path(plan["peer_root"]) / "guardian"
        self.verify()

    def verify(self):
        check(sha(self.path) == self.plan_sha, "campaign plan changed")
        self.runtime.verify_plan(self.root, self.plan)

    def latest(self):
        return self.runtime.latest(self.root, self.plan)

    def stopped(self):
        return (self.root / "STOP").exists()

    def writing(self):
        return active(self.directory / "writer.lock") or active(self.root / "writer.lock")

    def load(self):
        state = read(self.state)
        if state is None:
            check(not any((self.root / "attempts").glob("*/intent.json"))
                  and self.latest() == 0, "controller state missing from existing run")
            return dict(plan_sha=self.plan_sha, identity=self.plan["identity"],
                        stage="qualify4", status="READY", checkpoint=0, passed={})
        check(state["plan_sha"] == self.plan_sha and state["identity"] == self.plan["identity"],
              "plan or release conflicts with saved state")
        check(state["status"] in {"READY", "OPEN", *END} and
              (state["status"] == "BLOCKED" or (state["status"] == "OPEN") == bool(state.get("job"))),
              "inconsistent job registration")
        expected = set(list(STAGES)[:list(STAGES).index(state["stage"])])
        if state["status"] == "DONE":
            expected.add("train")
        check(expected == set(state["passed"]), "missing prerequisite stage")
        for stage, proof in state["passed"].items():
            folder = Path(proof["folder"])
            check(read(folder / "terminal.json") == proof and sha(folder / "result.json") == proof["result_sha"]
                  and proof["reason"] == "PASS" and proof["stage"] == stage
                  and proof["plan_sha"] == self.plan_sha, "damaged stage proof")
        return state

    def save(self, state):
        write(self.state, dict(state, updated=stamp()))

    def payload(self, state, folder):
        stage = state["stage"]
        start = state["checkpoint"]
        limit = STAGES[stage][1]
        check(valid_start(stage, start), "invalid recovery step")
        return dict(self.plan, folder=str(folder), start=start, limit=limit, stage=stage,
                    job_name=NAMES[stage], plan_sha=self.plan_sha)

    def request(self, state):
        job = state["job"]
        folder = Path(job["folder"])
        expected = self.payload(state, folder)
        check(state["status"] == "OPEN" and job["queue"] == "reserved"
              and job["name"] == expected["job_name"] and folder.resolve().parent == self.root / "attempts"
              and sha(folder / "request.json") == job["request_sha"]
              and read(folder / "request.json") == expected
              and sha(folder / "stage.pbs") == job["script_sha"]
              and (folder / "stage.pbs").read_text() == render(expected), "unbound PBS attempt")
        return expected

    def authorized(self, job):
        state = self.load()
        self.request(state)
        return (job == state["job"] and sha(self.path) == self.plan_sha and not self.stopped()
                and not self.writing())

    def submit(self, state):
        folder = self.root / "attempts" / uuid.uuid4().hex
        folder.mkdir(parents=True, exist_ok=False)
        req = self.payload(state, folder)
        write(folder / "request.json", req)
        write(folder / "stage.pbs", render(req))
        job = dict(folder=str(folder), queue="reserved", name=req["job_name"],
                   request_sha=sha(folder / "request.json"), script_sha=sha(folder / "stage.pbs"))
        state.update(status="OPEN", job=job)
        self.save(state)  # A crash from here on is reconciled by the exact script.
        event(self.log, "SUBMIT", job=job, stage=req["stage"], start=req["start"], plan_sha=self.plan_sha)
        job["id"] = self.client.submit(job, continuation=self.authorized)
        self.save(state)
        event(self.log, "SUBMITTED", job=job)

    def admit(self, state):
        if self.writing():
            return dict(reason="writer_lock_held")
        if state.get("retry_after") and now() < dt.datetime.fromisoformat(state["retry_after"]):
            return dict(reason="retry_backoff", retry_after=state["retry_after"])
        self.verify()
        check(self.latest() == state["checkpoint"], "checkpoint changed outside guardian")
        peer_lock = self.peer / "controller.lock"
        check(peer_lock.is_file() and self.peer.resolve() != self.directory.resolve(),
              "missing independent Slime admission lock")
        # Keep the shared critical section short. A busy peer is retried later.
        if not self.client.ready("reserved"):
            return dict(reason="reserved_queue_not_started")
        storage = self.client.storage()
        with lock(peer_lock):
            live = self.client.live()
            ids = {jid: pbs.nodes_for(row) for jid, row in live.items()
                   if row["job_state"] not in pbs.TERMINAL and row["queue"] == QUEUE}
            used = sum(ids.values())
            reserved, missing = peer_usage(self.peer, live)
            info = dict(queue=QUEUE, account_nodes=used, requested=NODES, cap=3, jobs=ids,
                        peer_reserve=reserved, required=self.plan["reserve_bytes"], **storage)
            if used + NODES > 3:
                return dict(reason="reserved_node_cap", **info)
            if missing:
                return dict(reason="peer_submission_unresolved", missing=missing, **info)
            if storage["headroom"] < reserved + self.plan["reserve_bytes"]:
                return dict(reason="storage_reserve", **info)
            if any(live[key]["Job_Name"] in NAMES.values() for key in ids):
                return dict(reason="other_verl_writer", **info)
            if self.stopped():
                return dict(reason="stopped")
            event(self.log, "ADMITTED", **info)
            self.submit(state)
            return dict(reason="submitted", **info)

    @staticmethod
    def retry(state):
        count = state.get("consecutive", 0) + 1
        wait = min(1800, 30 * 2**min(6, count - 1))
        state.update(status="READY", consecutive=count,
                     retry_after=(now() + dt.timedelta(seconds=wait)).isoformat())
        state.pop("job", None)

    def terminal(self, state, row, req):
        job = state["job"]
        folder = Path(job["folder"])
        stage = state["stage"]
        report = dict(stage=stage, folder=str(folder), job=job, plan_sha=self.plan_sha,
                      start=req["start"], limit=req["limit"], **stamp())
        try:
            reason = classify(job, row, req)
            step = self.latest()
            check(valid_start(stage, step) and req["start"] <= step,
                  "checkpoint rollback or unapproved recovery step")
            if reason == "PASS":
                check(step == req["limit"], "missing terminal checkpoint")
                self.runtime.verify_pass(req)
                report["result_sha"] = sha(folder / "result.json")
            state["checkpoint"] = step
            report.update(reason=reason, checkpoint=step)
        except Exception as exc:
            report.update(reason="INVALID_EVIDENCE", error=repr(exc))
        write(folder / "terminal.json", report)
        event(self.log, "TERMINAL", report=report)
        state["last_terminal"] = report
        if report["reason"] == "PASS":
            state["passed"][stage] = report
            state.pop("job")
            state.pop("retry_after", None)
            state["consecutive"] = 0
            if stage == "train":
                state["status"] = "DONE"
            else:
                state.update(status="READY", stage=NEXT[stage])
        elif report["reason"].startswith("EXTERNAL_"):
            if state["checkpoint"] > req["start"]:
                state["consecutive"] = 0
            self.retry(state)
        else:
            state.update(status="BLOCKED", error=report)
        self.save(state)

    def reconcile(self, state):
        req = self.request(state)
        job = state["job"]
        folder = Path(job["folder"])
        if not job.get("id"):
            rejection = read(folder / "rejected.json")
            intent = read(folder / "intent.json")
            if rejection or not intent:
                check(not (folder / "submitted.json").exists() and not (folder / "boot.json").exists()
                      and (not rejection or job == rejection["job"] == intent["job"]),
                      "conflicting submission evidence")
                event(self.log, "NOT_SUBMITTED", job=job, rejection=rejection)
                self.retry(state)
                self.save(state)
                return
            check(intent["job"] == job, "unknown submission intent")
            job["id"] = self.client.reconcile(job)
            self.save(state)
        check(read(folder / "submitted.json")["id"] == job["id"], "changed PBS ID")
        row = self.client.observe(job)
        job["observation"] = {k: row.get(k) for k in
                              ("job_state", "Exit_status", "comment", "stime", "resources_used")}
        self.save(state)
        if row["job_state"] in pbs.TERMINAL:
            check(not self.writing(), "PBS terminal but writer still active")
            self.terminal(state, row, req)

    def tick(self):
        summary = dict(**process(), plan_sha=self.plan_sha, stopped=self.stopped())
        try:
            state = self.load()
            if not summary["stopped"] and not self.state.exists():
                self.save(state)
            if not summary["stopped"] and state["status"] not in END:
                if state.get("job"):
                    self.reconcile(state)
                else:
                    summary["admission"] = self.admit(state)
            summary.update(status=state["status"], stage=state["stage"], checkpoint=state["checkpoint"],
                           job_id=(state.get("job") or {}).get("id"))
        except BlockingIOError:
            summary["admission"] = dict(reason="shared_admission_lock_busy")
        except Exception as exc:
            summary["error"] = repr(exc)
            event(self.log, "RECONCILE_REQUIRED", error=repr(exc))
        summary.update(process())
        write(self.directory / "heartbeat.json", summary)
        return summary

    def run(self):
        with lock(self.directory / "run.lock"):
            while True:
                summary = self.tick()
                if summary["stopped"] or summary.get("status") in END:
                    return
                time.sleep(40)


def status(root):
    directory = root / "guardian"
    locks = {name: directory / (name + ".lock") for name in ("run", "supervisor", "writer")}
    locks["driver"] = root / "writer.lock"
    return dict(stopped=(root / "STOP").exists(), state=read(directory / "state.json"),
                guardian=read(directory / "heartbeat.json"),
                supervisor=read(directory / "supervisor_heartbeat.json"),
                locks={k: path.exists() and active(path) for k, path in locks.items()})


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("supervise", "guardian", "worker", "status"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--attempt", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.action == "status":
        print(json.dumps(status(root), indent=2))
        return
    controller = Guardian(root)
    if args.action == "worker":
        check(args.attempt, "missing --attempt")
        return worker(controller, args.attempt)
    if args.action == "guardian":
        return controller.run()
    from .control_supervisor import Supervisor
    Supervisor(controller).run()


if __name__ == "__main__":
    raise SystemExit(main())
