"""SPOT-only validation submissions. Keep previous two-queue receipts readable."""
from contextlib import ExitStack
from pathlib import Path
import argparse
import os
import pwd
import re
import shlex
import socket
import sys

from d3_mopd import pbs
from d3_mopd.pbs import check, event, read, sha, stamp, write
from . import control_worker as cw


def inputs(root):
    release = cw.RELEASE
    rev = release.name
    check(re.fullmatch("[0-9a-f]{40}", rev) and (release / "RELEASE_SHA").read_text().strip() == rev
          and release.parent.name == "releases" and root.resolve(strict=True) == root
          and root.name == "replay" and root.parent.parent == release.parents[1] / "diagnostics"
          and root.parent.name.startswith("val1024_"), "not an isolated validation release/root")
    receipt = read(root / f"preflight_{rev[:8]}.json")
    check(receipt and receipt["status"] == "PASS", "missing validation preflight")
    jobs = {}
    for q in ("reserved", "spot"):
        folder = root / "attempts" / f"{rev[:8]}_{q}"
        path = folder / "request.json"
        check(path.resolve(strict=True) == path and sha(path) == receipt["request_sha"][q],
              "unverified validation request")
        r = read(path)
        check(r["root"] == str(root) and r["folder"] == str(folder) and r["queue"] == q
              and r["revision"] == rev and r["release"] == str(release) and r["python"] == sys.executable
              and r["validation_only"] is True and r["job_name"] == "0390_val1024_" + q[0]
              and r["reserve_bytes"] == 50_000_000_000 and r["identity"]
              and (r["nodes"], r["hours"]) == (3, 3), "wrong validation target")
        jobs[q] = dict(name=r["job_name"], queue=q, folder=str(folder),
                       request_sha=receipt["request_sha"][q], identity=r["identity"], revision=rev)
    check(jobs["spot"]["identity"] == jobs["reserved"]["identity"], "different replay targets")
    return jobs


def script(job):
    q = job["queue"]
    folder = Path(job["folder"])
    argv = [sys.executable, "-B", "-s", "-E", "-m", "direct_verl.val_queue", "worker",
            "--root", str(folder.parent.parent), "--queue", q]
    return "\n".join([
        "#!/bin/bash", "#PBS -P " + pbs.PROJECT, "#PBS -q " + pbs.QUEUES[q],
        *(["#PBS -v RTYPE=rt_HF"] if q == "reserved" else []),
        "#PBS -l select=3", "#PBS -l walltime=03:00:00", "#PBS -N " + job["name"],
        "#PBS -r n", "#PBS -c n", "#PBS -j oe", "#PBS -k oe",
        "set -euo pipefail", "umask 077",
        "exec > >(tee -a " + shlex.quote(str(folder / "pbs.log")) + ") 2>&1",
        "if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi",
        "module load gcc/13.2.0 hpcx/2.20", "cd " + shlex.quote(str(cw.RELEASE)),
        "exec " + shlex.join(argv), ""])


def bind_script(job, *, create=False):
    path = Path(job["folder"]) / "stage.pbs"
    if create and not path.exists() and not (path.parent / "intent.json").exists():
        write(path, script(job))
    check(path.resolve(strict=True) == path and path.read_text() == script(job), "validation script drift")
    return dict(job, script_sha=sha(path))


def submit(root, client, *, spot_only=True):
    jobs = inputs(root)
    result = {}
    with pbs.lock(root / "attempts/gate.lock", wait=True):
        check(not (root / "winner.json").exists() and not (root / "STOP").exists(), "already claimed or stopped")
        for q, item in jobs.items():
            if spot_only and q != "spot":
                continue
            job = bind_script(item, create=True)
            folder = Path(job["folder"])
            if (folder / "rejected.json").exists():
                result[q] = "previously rejected"
                continue
            try:
                if q == "spot" and not (folder / "intent.json").exists():
                    used, group = client.points()
                    ceiling = 3 * 3 * pbs.RATE
                    write(folder / "budget.json", dict(used=str(used), group_left=str(group),
                          ceiling=str(ceiling), **stamp()))
                    check(min(pbs.POINT_LIMIT - used, group) >= ceiling, "insufficient SPOT headroom")
                jid = client.submit(job, continuation=lambda j: not (root / "STOP").exists()
                                    and inputs(root)[q] == item and j == job)
                result[q] = jid
            except pbs.Unknown as exc:
                event(root / "commands.jsonl", "SUBMISSION_ERROR", queue=q, error=str(exc))
                result[q] = str(exc)
            print(q, result[q], flush=True)
    check(any(pbs.ID.fullmatch(x) for x in result.values()), "no confirmed replay ticket")
    return result


def _lost_reserved(root, previous, jobs, client):
    """A queued SPOT may replace a confirmed external loss before validation completes."""
    job = bind_script(jobs["reserved"])
    folder = Path(job["folder"])
    ticket = read(folder / "submitted.json") or {}
    if (not ticket or previous != read(folder / "owner.json")
            or previous.get("id") != ticket.get("id")
            or not all(previous.get(k) == val for k, val in job.items())
            or (read(folder / "intent.json") or {}).get("job") != job
            or pbs.active(root / "val_mpi.lock")
            or any((folder / name).exists() for name in
                   ("driver_done.json", "paired.json", "worker_error.json", "validation_generations/10.jsonl"))
            or (read(folder / "result.json") or {}).get("status") not in (None, "RUNNING")):
        return False
    row = client.observe(dict(job, id=ticket["id"]))
    return (row["job_state"] == "F" and str(row.get("Exit_status")) == "271"
            and "terminated by root@" in str(row.get("comment", "")))


def _halfway(folder):
    # Only a completed decode contributes to this count. If Ray drops its
    # progress lines, conservatively keep the backup until a successful exit.
    path = folder / "pbs.log"
    if not path.is_file():
        return False
    with path.open("rb") as log:
        log.seek(max(0, path.stat().st_size - 1024 * 1024))
        return any(512 <= int(n) <= 1024 for n in
                   re.findall(rb"\[val1024\] decoded=(\d+) queued=", log.read()))


def worker(root, q, client):
    jobs = inputs(root)
    folder = Path(jobs[q]["folder"])
    jid = os.environ["PBS_JOBID"]
    check(pbs.ID.fullmatch(jid) and os.environ["PBS_JOBNAME"] == jobs[q]["name"]
          and os.environ["PBS_QUEUE"] == pbs.QUEUES[q]
          and pwd.getpwuid(os.getuid()).pw_name == pbs.ACCOUNT
          and os.environ.get("PBS_O_LOGNAME", pbs.ACCOUNT) == pbs.ACCOUNT, "foreign PBS worker")
    hosts = list(dict.fromkeys(Path(os.environ["PBS_NODEFILE"]).read_text().split()))
    physical = {h.split(".")[0] for h in hosts}
    check(len(hosts) == len(physical) == 3 and socket.gethostname().split(".")[0] in physical,
          "expected three exclusive nodes")
    write(folder / "boot.json", dict(id=jid, **cw.process()))
    with ExitStack() as stack:
        with pbs.lock(root / "attempts/gate.lock", wait=True):
            job = bind_script(jobs[q])
            check(read(folder / "intent.json")["job"] == job and client.reconcile(job) == jid,
                  "validation job id/intent mismatch")
            previous = read(root / "winner.json")
            if ((root / "STOP").exists() or (folder / "revoked.json").exists()
                    or (previous and (q != "spot" or not _lost_reserved(root, previous, jobs, client)))):
                write(folder / "skipped.json", dict(id=jid, **stamp()))
                return 0
            lease = stack.enter_context(pbs.lock(root / "val_mpi.lock"))
            check(not (folder / "owner.json").exists() and inputs(root) == jobs, "stale validation worker")
            request = read(folder / "request.json")
            write(folder / "hosts", "".join(h + "\n" for h in hosts))
            write(folder / "python.txt", request["python"] + "\n")
            owner = dict(job, id=jid, **cw.process())
            if previous:
                write(folder / "replaced_reserved.json", previous)
            write(root / "winner.json", owner)
            write(folder / "owner.json", owner)
        checked = False

        def retire_sibling(completed=False):
            nonlocal checked
            if checked or previous:
                return
            try:
                if q == "reserved" and not completed and not _halfway(folder):
                    return
                other = jobs["spot" if q == "reserved" else "reserved"]
                sibling = Path(other["folder"])
                ticket = read(sibling / "submitted.json")
                if ticket and ticket["id"] != jid:
                    candidate = dict(bind_script(other), id=ticket["id"])
                    client.cancel_queued(candidate, authorize=lambda: read(root / "winner.json") == owner
                                         and read(sibling / "intent.json")["job"] == bind_script(other))
                checked = True
            except (pbs.Unknown, OSError, ValueError, KeyError, TypeError) as exc:
                event(folder / "commands.jsonl", "SIBLING_FENCED", error=str(exc))
        try:
            if q == "spot":
                retire_sibling()
            rc = cw.run_mpi(folder, request, lease, client, on_heartbeat=retire_sibling)
            if rc == 0:
                retire_sibling(completed=True)
            return rc
        except Exception as exc:
            write(folder / "worker_error.json", dict(error=repr(exc), id=jid, **stamp()))
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("submit", "worker"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--queue", choices=("reserved", "spot"))
    parser.add_argument("--spot-only", action="store_true", default=True,
                        help="Only submit to SPOT (default for this validation replay).")
    opts = parser.parse_args()
    client = pbs.PBS(opts.root / "commands.jsonl")
    if opts.action == "submit":
        submit(opts.root, client, spot_only=opts.spot_only)
        return 0
    check(opts.queue, "worker queue required")
    return worker(opts.root, opts.queue, client)


if __name__ == "__main__":
    raise SystemExit(main())
