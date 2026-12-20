"""A PBS candidate may advertise its allocation, but only the guardian assigns work."""
from datetime import datetime
import os
from pathlib import Path
import pwd
import socket
import time

from d3_mopd import pbs
from d3_mopd.pbs import check, lock, now, read, sha, write
from .control_worker import allocation, process, render, worker
from .flex import QUALIFICATION, slot as expected_slot, slot_key

SUBMIT_GRACE = 180
GUARDIAN_GRACE = 300
POLL = 10


def _check_slot(controller, folder, slot, jid):
    nodes, _ = allocation(slot)
    expected = expected_slot(controller, folder, slot["queue"], nodes,
                             preflight_race=slot.get("preflight_race", False))
    check(slot == expected and slot["flex"] is True and
          (folder / "stage.pbs").read_text() == render(slot), "unbound standby slot")
    check(pwd.getpwuid(os.getuid()).pw_name == pbs.ACCOUNT
          and os.environ.get("PBS_O_LOGNAME", pbs.ACCOUNT) == pbs.ACCOUNT,
          "wrong PBS job owner")
    check(pbs.ID.fullmatch(jid) and os.environ.get("PBS_JOBNAME") == slot["job_name"]
          and os.environ.get("PBS_QUEUE") == pbs.QUEUES[slot["queue"]], "wrong PBS allocation")
    hosts = set(Path(os.environ["PBS_NODEFILE"]).read_text().split())
    physical = {name.split(".")[0] for name in hosts}
    check(len(hosts) == len(physical) == nodes and socket.gethostname().split(".")[0] in physical,
          "unexpected standby hosts")


def _retire(folder, jid, reason):
    # Invalidate readiness under the same gate as assignment and cancellation.
    if (folder / "standby.json").exists():
        (folder / "standby.json").rename(folder / "standby_last.json")
    write(folder / "standby_exit.json", dict(id=jid, reason=reason, **process()))
    return 0


def standby(controller, folder):
    folder = Path(folder).resolve(strict=True)
    check(folder.parent == controller.root / "attempts", "foreign standby attempt")
    gate = folder.parent / "gate.lock"
    jid = os.environ.get("PBS_JOBID", "")
    slot_path = folder / "slot.json"
    slot_sha = sha(slot_path)
    slot = read(slot_path)
    _check_slot(controller, folder, slot, jid)
    with lock(gate, wait=True):
        check(not (folder / "boot.json").exists() and not (folder / "owner.json").exists(),
              "duplicate standby worker")
        if (folder / "revoked.json").exists() or controller.stopped():
            return _retire(folder, jid, "stopped_or_revoked")
        # qsub stdout can be lost. The guardian can reconcile via this ID.
        write(folder / "boot.json", dict(id=jid, **process()))

    start = last_healthy = time.monotonic()
    while True:
        with lock(gate, wait=True):
            if (folder / "revoked.json").exists() or controller.stopped():
                return _retire(folder, jid, "stopped_or_revoked")
            check(sha(slot_path) == slot_sha, "changed standby slot")
            submit = read(folder / "submitted.json")
            if submit is None:
                check(time.monotonic() - start < SUBMIT_GRACE, "unconfirmed PBS submission")
            else:
                check(submit["id"] == jid, "wrong PBS submission")
                state = controller.load()
                if state["status"] in ("BLOCKED", "DONE"):
                    return _retire(folder, jid, state["status"])
                if slot.get("preflight_race") and state["stage"] not in QUALIFICATION:
                    return _retire(folder, jid, "qualification_finished")
                job = state.get("job") or {}
                if job.get("id") == jid:
                    check(job["folder"] == str(folder), "foreign standby assignment")
                    req = controller.request(state)
                    if slot.get("three_race"):
                        from .overlap import check_grant
                        if not check_grant(controller, req, assigned=True):
                            return _retire(folder, jid, "original_started")
                        check(slot_key(job) == slot_key(slot) and job["slot_sha"] == slot_sha,
                              "foreign three-node assignment")
                    if slot.get("preflight_race"):
                        check(slot_key(job) == slot_key(slot) and job["slot_sha"] == slot_sha
                              and req["stage"] == state["stage"] and req["stage"] in QUALIFICATION,
                              "foreign qualification assignment")
                    check(all(req.get(k) == v for k, v in slot.items() if k != "stage")
                          and render(req) == render(slot), "assignment changed standby resources")
                    _check_slot(controller, folder, slot, jid)
                    break
                check(job.get("folder") != str(folder) or not job.get("id"), "wrong assigned PBS ID")
                pending = state.get("slots", {}).get(slot_key(slot))
                if not pending or pending["folder"] != str(folder):
                    return _retire(folder, jid, "slot_withdrawn")
                check(pending.get("id") in (None, jid) and pending["slot_sha"] == slot_sha,
                      "wrong pending PBS slot")
                if slot.get("preflight_race"):
                    check(slot_key(pending) == slot_key(slot), "wrong pending qualification queue")
                beat = read(controller.directory / "heartbeat.json")
                if beat:
                    check(beat["plan_sha"] == controller.plan_sha, "foreign guardian heartbeat")
                    age = (now() - datetime.fromisoformat(beat["utc"])).total_seconds()
                    if beat.get("stopped") or not -30 <= age <= GUARDIAN_GRACE:
                        return _retire(folder, jid, "stale_or_stopped_guardian")
                    if not beat.get("error"):
                        last_healthy = time.monotonic()
                # Repeated PBS errors can keep advancing the heartbeat forever.
                if time.monotonic() - last_healthy >= GUARDIAN_GRACE:
                    return _retire(folder, jid, "guardian_unavailable")
                write(folder / "standby.json", dict(id=jid, slot_sha=slot_sha, **process()))
        time.sleep(POLL if submit else 1)
    # Do not block other candidates while the assigned worker holds the writer lease.
    return worker(controller, folder)
