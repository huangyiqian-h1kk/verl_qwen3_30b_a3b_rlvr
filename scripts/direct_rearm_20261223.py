"""Once only, reopen two expired Reserved pauses to their existing 50b238d watcher."""
from datetime import datetime
from pathlib import Path
import re
import sys

from d3_mopd.pbs import PBS, active, check, event, lock, now, read, sha, stamp, validate, write
from direct_verl import priority_control as pc, priority_handoff as hand, priority_worker as pw

REV = "50b238dbcf56033def2f60dce27c4d0c5b88bedd"
TARGETS = {
    "a": ("3275638.pbs1", "3270788.pbs1", 55),
    "b": ("3275684.pbs1", "3268192.pbs1", 50),
}


def controller():
    sup = read(pw.BASE / "supervisor.json")
    beat = read(pw.BASE / "heartbeat.json")
    check(pw.REV == REV and pw.cw.RELEASE == Path.cwd() and not pc.stopped()
          and active(pw.BASE / "supervisor.lock") and active(pw.BASE / "watch.lock")
          and sup["child"] == beat["pid"] and sup["host"] == beat["host"]
          and all(row["revision"] == REV and row["operator_sha"] == pc.OP
                  and row["admission_sha"] == pw.APPROVAL and pw.original().fresh(row, 240)
                  for row in (sup, beat)), "Original live controller changed")


def rearm(arm, revision, client):
    prior, slot, step = TARGETS[arm]
    base, root = pw.BASE / arm, pw.ROOT / arm
    journal = base / ("operator_rearm_" + prior + ".json")
    path = base / "reserved.json"
    if journal.exists():
        print("Prior operation retained, no replay", arm, journal, read(path)["status"], flush=True)
        return
    pw.authorized(arm)
    rs, st = read(path), read(base / "state.json")
    job = st.get("job") or {}
    if st["status"] != "STANDBY" or job.get("id") != slot or rs["status"] != "PAUSED":
        print("Protect advanced state", arm, st["status"], job.get("id"), rs["status"], flush=True)
        return
    last = rs["last"]
    check(rs == dict(status="PAUSED", consecutive=4, last=last)
          and last["decision"] == "READY" and last["id"] == prior and last["revision"] == REV
          and last["reason"] == "EXTERNAL_ROOT" and last["exit_status"] == 271
          and last["start"] == last["checkpoint"] == step, "Unexpected Reserved termination")
    age = (now() - datetime.fromisoformat(last["utc"])).total_seconds()
    check(age >= 1200, "Reserved cooldown not complete")
    matches = [p for p in (root / "attempts").glob("*/terminal.json") if read(p) == last]
    check(len(matches) == 1, "Unbound terminal record")
    f = matches[0].parent
    old = dict(read(f / "intent.json")["job"], id=prior)
    check(old["queue"] == "reserved" and pw.bound(arm, old) == f
          and hand._request(root, old, f)["start"] == step, "Reserved request changed")
    sf = pw.bound(arm, job)
    check(job["queue"] == "spot" and st["pbs"] == "Q" and st.get("retired"),
          "Unexpected standby slot")
    live = client.live()
    checked = validate(job, live[slot])
    if checked["job_state"] != "Q":
        print("Protect SPOT", arm, slot, checked["job_state"], flush=True)
        return
    names = {old["name"], job["name"]}
    if arm == "a":
        names.add("0390_di_a2r")
    check({k for k, row in live.items() if row["Job_Name"] in names} == {slot},
          "Unexpected live sibling")
    with lock(base / "retirement.lock"), lock(root / "guardian/writer.lock"), lock(root / "writer.lock"):
        controller()
        check(hand._fenced(root, base) and pc.latest(arm) == step
              and not journal.exists() and read(path) == rs and read(base / "state.json") == st
              and read(f / "terminal.json") == last and not any((sf / p).exists() for p in (
                  "boot.json", "standby.json", "grant.json", "owner.json", "request.json", "revoked.json",
                  "training_binding.json", "result.json", "outcome.json", "worker_error.json")),
              "Changed owner, queue or checkpoint")
        pending = dict(rs, status="PENDING")
        write(journal, dict(operator_revision=revision, arm=arm, prior=rs, after=pending,
                            age_seconds=age, spot=st, spot_qtime=checked.get("qtime"),
                            source=old, terminal_sha=sha(f / "terminal.json"), **stamp()))
        write(path, pending)
        event(base / "operator_rearm.jsonl", "RESERVED_REOPENED", arm=arm, operator_revision=revision,
              checkpoint=step, prior=prior, spot=slot, consecutive=4, journal=str(journal))
        print("Reopened for original watcher", arm, prior, step, slot, checked.get("qtime"), journal, flush=True)


if __name__ == "__main__":
    check(len(sys.argv) == 2 and re.fullmatch("[a-f0-9]{40}", sys.argv[1]), "Missing operator revision")
    with lock(pw.BASE / "launch.lock"):
        controller()
        client = PBS(pw.BASE / "observation.jsonl")
        for arm in TARGETS:
            rearm(arm, sys.argv[1], client)
