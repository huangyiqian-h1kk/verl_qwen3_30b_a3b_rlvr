"""Two exclusive nodes, one controller-owned training writer, one PBS identity."""
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import time

from d3_mopd import pbs
from d3_mopd.pbs import check, event, read, sha, stamp, write

QUEUE = pbs.QUEUES["reserved"]
NODES = 2
RELEASE = Path(__file__).resolve().parents[1]
NAMES = {"qualify4": "0390_v3_q1", "qualify8": "0390_v3_q2", "train": "0390_v3_train"}


def process():
    return dict(pid=os.getpid(), host=socket.gethostname(), **stamp())


def command(plan, action):
    return [plan["python"], "-B", "-E", "-s", "-m", "d3_verl.control",
            action, "--root", plan["root"]]


def render(request):
    folder = Path(request["folder"])
    argv = command(request, "worker") + ["--attempt", str(folder)]
    return "\n".join([
        "#!/bin/bash", "#PBS -P " + pbs.PROJECT, "#PBS -q " + QUEUE,
        "#PBS -v RTYPE=rt_HF", "#PBS -l select=2", "#PBS -l walltime=24:00:00",
        "#PBS -N " + NAMES[request["stage"]], "#PBS -r n", "#PBS -c n", "#PBS -j oe", "#PBS -k oe",
        "set -euo pipefail", "umask 077",
        "exec > >(tee -a " + shlex.quote(str(folder / "pbs.log")) + ") 2>&1",
        '[[ "${PBS_QUEUE:?}" == ' + QUEUE + ' ]] || exit 64',
        "if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi",
        "module load gcc/13.2.0 hpcx/2.20",
        "cd " + shlex.quote(request["release"]),
        "exec " + shlex.join(argv), ""])


def run_mpi(folder, request, lease, client):
    log = folder / "commands.jsonl"
    storage = client.storage()
    write(folder / "storage_start.json", dict(storage, **stamp()))
    check(storage["headroom"] >= request["reserve_bytes"], "storage reserve lost while queued")
    argv = ["mpirun", "-np", "2", "--map-by", "ppr:1:node", "--bind-to", "none", "-x", "PBS_JOBID",
            "--hostfile", str(folder / "hosts"), "bash", str(RELEASE / "d3_verl/node.sh"),
            str(folder / "request.json")]
    signals = []
    event(log, "MPI_START", argv=argv, attempt=str(folder), id=os.environ["PBS_JOBID"])
    proc = subprocess.Popen(argv, cwd=RELEASE, pass_fds=(lease.fileno(),), start_new_session=True)

    def relay(sig, _frame=None):
        signals.append(int(sig))
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass

    handlers = {s: signal.signal(s, relay) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        failures = 0
        while proc.poll() is None:
            write(folder / "worker_heartbeat.json", dict(mpi_pid=proc.pid, **process()))
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                if signals:
                    break
                try:
                    storage = client.storage()
                    write(folder / "storage.json", dict(storage, **stamp()))
                    failures = 0
                except (pbs.Unknown, OSError, ValueError) as exc:
                    failures += 1
                    event(log, "QUOTA_UNKNOWN", error=str(exc))
                    if failures < 3:
                        continue
                    raise
                check(storage["headroom"] >= 0, "storage safety margin exhausted")
    finally:
        if proc.poll() is None:
            relay(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                relay(signal.SIGKILL)
                proc.wait(timeout=15)
        for s, handler in handlers.items():
            signal.signal(s, handler)
        event(log, "MPI_END", argv=argv, rc=proc.returncode, signals=signals)
    result = folder / "result.json"
    write(folder / "outcome.json", dict(id=os.environ["PBS_JOBID"], rc=proc.returncode,
          signals=signals, result_sha=sha(result) if result.is_file() else None, **stamp()))
    if signals:
        return 128 + signals[0]
    return proc.returncode if proc.returncode >= 0 else 128 - proc.returncode


def worker(controller, folder):
    folder = folder.resolve(strict=True)
    check(folder.parent == controller.root / "attempts", "foreign PBS attempt")
    jid = os.environ["PBS_JOBID"]
    check(pbs.ID.fullmatch(jid) and os.environ["PBS_QUEUE"] == QUEUE, "unexpected PBS allocation")
    write(folder / "boot.json", dict(id=jid, **process()))
    # A worker may beat qsub's stdout or a reconciliation after lost stdout.
    for _ in range(180):
        submit = read(folder / "submitted.json")
        if submit:
            break
        time.sleep(1)
    check(submit and submit["id"] == jid, "unconfirmed PBS submission")
    with pbs.lock(controller.directory / "writer.lock") as lease:
        state = controller.load()
        job = state.get("job") or {}
        check(job.get("folder") == str(folder) and job.get("id", jid) == jid
              and job["name"] == os.environ["PBS_JOBNAME"], "stale PBS attempt")
        request = controller.request(state)
        check(not (folder / "owner.json").exists() and not controller.stopped(), "fenced worker")
        check(not pbs.active(controller.root / "writer.lock"), "existing native writer")
        check(controller.latest() == request["start"], "checkpoint changed while queued")
        hosts = list(dict.fromkeys(Path(os.environ["PBS_NODEFILE"]).read_text().split()))
        check(len(hosts) == NODES, "expected two unique hosts")
        write(folder / "hosts", "".join(h + "\n" for h in hosts))
        write(folder / "python.txt", request["python"] + "\n")
        write(folder / "owner.json", dict(id=jid, request_sha=job["request_sha"], **process()))
        try:
            return run_mpi(folder, request, lease, pbs.PBS(folder / "commands.jsonl"))
        except Exception as exc:
            write(folder / "worker_error.json", dict(error=repr(exc), id=jid, **stamp()))
            raise
