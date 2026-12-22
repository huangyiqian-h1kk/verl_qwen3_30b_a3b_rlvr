"""One-time operator reconciliation of the PBS termination during B50 validation."""
import sys

from d3_mopd.pbs import PBS, check, lock, read, sha, stamp, write
from direct_verl import priority_control as pc, priority_handoff as hand, priority_worker as pw


def reconcile(revision):
    base, root = pw.BASE / "b", pw.ROOT / "b"
    client = PBS(pw.BASE / "observation.jsonl")
    record = base / "operator_reconcile_3275684.json"
    check(pw.REV == "50b238dbcf56033def2f60dce27c4d0c5b88bedd", "Unexpected controller")
    pw.authorized("b")
    trace = client.command(["tracejob", "-n", "1", "3275684.pbs1"])
    deletion = "12/22/2026 23:39:49  S    Job to be deleted at request of root@login3"
    check(deletion in trace, "No confirmed deletion")
    with lock(pw.BASE / "launch.lock"), lock(base / "retirement.lock"), \
            lock(root / "guardian/writer.lock"), lock(root / "writer.lock"):
        st, rs = read(base / "state.json"), read(base / "reserved.json")
        j, spot = rs["job"], st["job"]
        check(j["id"] == "3275684.pbs1" and spot["id"] == "3268192.pbs1"
              and st["status"] == rs["status"] == "BLOCKED" and rs["consecutive"] == 3
              and hand._fenced(root, base) and not record.exists(), "Controller changed")
        f, sf = pw.bound("b", j), pw.bound("b", spot)
        req = hand._request(root, j, f)
        row = client.observe(j)
        outcome = read(f / "outcome.json")
        reason = hand.vh.classify(dict(j, request_sha=sha(f / "request.json")), row, req)
        print("B50", j["id"], row["job_state"], row.get("Exit_status"), reason, row.get("comment"))
        check(row["job_state"] == "F" and str(row["Exit_status"]) == "271"
              and row.get("comment", "").endswith("terminated by root@login3")
              and reason == "EXTERNAL_ROOT" and req["start"] == pc.latest("b") == 50
              and not (f / "worker_error.json").exists() and not list(f.glob("update_*.json"))
              and not hand.retirement_path(base, j).exists()
              and not (f / "terminal.json").exists(), "Conflicting exit or progress")
        expected = {
            f / "phase_events.jsonl": "1ae9cef31a5a9dc784203c21254fa440ae57588251fd372d387a956d872713b4",
            f / "outcome.json": "5c2814e1af00775660706870e661cd72780ad1a94b2a2bcc6f52cd08da2c26f0",
            f / "request.json": "62fdea88ba06714d07aff52700ea5c8a004086bcfbef895797396bd6cb8593f3",
            f / "result.json": "3f2c19c990aec821893c595554f8da3d033ba05c715609aff8f5cc0356d8e9a0",
            base / "reserved.json": "e9bad9f3165f722d3219b340b5c6482d3f7b47d38f39764091f2bbf0f27353ef",
            base / "state.json": "f29890c1aa8af0a010fa4b879069f76cc7ec813f34a7d0e876f2c0e299ff5605",
        }
        errors = [e for e in hand.vh._phases(f) if e["event"] == "ERROR"]
        check(len(errors) == 1 and errors[0]["utc"] == "2026-12-22T14:39:52.361451+00:00"
              and "Socket closed" in str(errors[0]) and outcome["signals"] == [15], "Unknown failure")
        for path, digest in expected.items():
            check(sha(path) == digest, f"Changed {path.name}")
        check(client.observe(spot)["job_state"] == "Q" and not any(
            (sf / p).exists() for p in ("boot.json", "grant.json", "training_binding.json", "outcome.json")
        ), "Original SPOT no longer queued")
        terminal = dict(decision="READY", reason=reason, checkpoint=50, exit_status=271,
                        id=j["id"], start=50, revision=pw.REV, **stamp())
        paused = dict(status="PAUSED", last=terminal, consecutive=4)
        ready = dict(st, status="STANDBY")
        ready.pop("reason")
        write(record, dict(operator_revision=revision, prior=[st, rs], after=[ready, paused],
                           digests={str(k): v for k, v in expected.items()}, deletion=deletion,
                           error=errors[0], row=row, **stamp()))
        write(f / "terminal.json", terminal)
        write(base / "reserved.json", paused)
        write(base / "state.json", ready)
        print(spot["id"], read(base / "state.json")["status"], read(base / "reserved.json")["status"], record)


if __name__ == "__main__":
    reconcile(sys.argv[1])
