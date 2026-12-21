"""One-shot wait after two capacity-related standby exits. No PBS mutations here.

The original release is the working directory. Run via python -B -E -s -u -,
not by importing a modified training package. The unchanged supervisor performs
the actual submissions and the worker handoff, including fresh budget checks.
"""
import os
from pathlib import Path
import sys
import time

from d3_mopd.pbs import PBS, active, check, event, lock, read, sha, write
from direct_verl import val_continue as vc

WINDOW = 420  # the worker's contact timeout, longer than the observed quota dip
INTERVAL = 30
EXITS = {"a": "3267390.pbs1", "b": "3267391.pbs1"}


def sample(client, old):
    peers = {Path(read(old / a / "plan.json")["peer_root"]) / "guardian" for a in EXITS}
    check(len(peers) == 1, "Unexpected accounting roots")
    peer = peers.pop()
    check((peer / "controller.lock").is_file(), "Missing accounting lock")
    with lock(peer / "controller.lock"):
        live = client.live()
        reserve, missing = vc.peer_usage(peer, live)
        check(not missing, "Incomplete aggregate reservations")
        return vc.budget(old / "a", client, live, reserve)


def bound(base, digest):
    record = base / "recovery_3267390_3267391.json"
    check(sha(record) == digest, "Changed recovery")
    saved = read(record)
    check(saved["revision"] == vc.cw.RELEASE.name and saved["admission_sha"] == sha(base / "admission.json"),
          "Changed production identity")
    for arm, job in EXITS.items():
        state = read(base / arm / "state.json")
        check(state == saved["after"][arm] and state["status"] == "PENDING" and not state.get("job")
              and not state.get("folder") and state["standby_exit"]["id"] == job
              and not state["standby_exit"]["granted"] and state["consecutive"] == 2,
              "Recovery superseded")
        check(vc.approved(arm)["original"][arm] == vc.arm_job(arm), "Changed source")
    check(not active(base / "supervisor.lock") and not active(base / "watch.lock"), "Controller running")


def window(first, previous, ts, budget):
    if not budget or not budget["allowed"]:
        return None, 0
    if first is None or previous is None or ts - previous > 3 * INTERVAL:
        return ts, 0
    return first, int(ts - first)


def run(digest):
    base, old, _, _ = vc.paths()
    check(Path.cwd() == vc.cw.RELEASE and (Path.cwd() / "RELEASE_SHA").read_text().strip() == vc.cw.RELEASE.name,
          "Wrong immutable release")
    status = base / "capacity_wait.json"
    log = base / "operator.jsonl"
    client = PBS(base / "capacity_commands.jsonl")
    first = previous = None
    with lock(base / "capacity_wait.lock"):
        while all(vc.allowed(a) for a in EXITS):
            bound(base, digest)
            try:
                # A short accounting-lock collision is common. Reobserve
                # without holding the peer lock rather than spending a slot.
                for attempt in range(3):
                    try:
                        budget = sample(client, old)
                        break
                    except BlockingIOError:
                        if attempt == 2:
                            raise
                        time.sleep(2)
                error = None
            except (vc.pbs.Unknown, OSError, ValueError) as exc:
                budget, error = None, repr(exc)
            ts = time.monotonic()
            first, seconds = window(first, previous, ts, budget)
            previous = ts
            row = dict(recovery_sha=digest, status="WAIT", budget=budget, error=error,
                       stable_seconds=seconds, required_seconds=WINDOW, **vc.cw.process())
            write(status, row)
            if seconds >= WINDOW:
                with lock(base / "launch.lock"):
                    bound(base, digest)
                    args = [sys.executable, "-B", "-E", "-s", "-u", "-m", "direct_verl.val_continue", "supervise"]
                    event(log, "CAPACITY_READY_EXEC_SUPERVISOR", argv=args,
                          pid=os.getpid(), recovery_sha=digest, stable_seconds=seconds)
                    write(status, dict(row, status="EXEC"))
                    os.execv(sys.executable, args)
            time.sleep(INTERVAL)
        write(status, dict(recovery_sha=digest, status="STOP", **vc.cw.process()))


if __name__ == "__main__":
    run(sys.argv[1])
