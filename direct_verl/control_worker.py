"""Bind PBS, the allocated hosts and MPI ranks to one immutable Direct request."""
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import time

from d3_mopd import pbs
from d3_mopd.pbs import check, event, read, sha, stamp, write

# Resource declarations follow the layout. Never use a global node count.
RESOURCES = {"single_node": (1, 8), "joint_rollout": (2, 24)}
LAYOUT = {"single_probe": "single_node", "probe": "joint_rollout",
          "a": "joint_rollout", "b": "joint_rollout"}
RELEASE = Path(__file__).resolve().parents[1]
NAMES = {
    "single_probe": {"probe": "0390_di_sprobe"},
    "probe": {"probe": "0390_di_probe"},
    "a": {"qualify4": "0390_di_a1q1", "qualify8": "0390_di_a1q2", "train": "0390_di_a1"},
    "b": {"qualify4": "0390_di_b1q1", "qualify8": "0390_di_b1q2", "train": "0390_di_b1"},
}
# Submit once to the first admissible queue. Never race copies of an update.
ROUTES = {"single_probe": ("reserved",), "probe": ("reserved", "spot"),
          "a": ("spot", "reserved"), "b": ("reserved",)}


def nodes_for_arm(arm):
    check(arm in NAMES, "unknown Direct arm")
    return RESOURCES[LAYOUT[arm]][0]


def hours_for_arm(arm):
    check(arm in NAMES, "unknown Direct arm")
    return RESOURCES[LAYOUT[arm]][1]


def job_name(arm, stage, nodes):
    """Keep PBS identities distinct across single and joint allocations."""
    check(isinstance(arm, str) and arm in NAMES and isinstance(stage, str) and stage in NAMES[arm],
          "unknown Direct arm or stage")
    training = arm in ("a", "b")
    check(type(nodes) is int and nodes in (1, 2) and (training or nodes == nodes_for_arm(arm)),
          "invalid Direct node count")
    return NAMES[arm][stage] + ("s" if training and nodes == 1 else "")


def allocation(request):
    """Standby candidates bind the arm and resources before the stage is known."""
    arm, stage, queue = request.get("arm"), request.get("stage"), request.get("queue")
    check(isinstance(arm, str) and arm in ROUTES and queue in ROUTES[arm]
          and isinstance(stage, str) and stage in NAMES[arm], "forbidden Direct arm, stage or queue")
    flex = request.get("flex", False)
    check(type(flex) is bool and (not flex or arm in ("a", "b")), "invalid Direct standby request")
    nodes, hours = request.get("nodes", nodes_for_arm(arm)), hours_for_arm(arm)
    name = job_name(arm, "train" if flex else stage, nodes)
    check(request.get("job_name") == name, "wrong Direct job name")
    # The original dual-node requests omit both resource fields.
    if flex or arm == "single_probe" or "nodes" in request or "hours" in request:
        check("nodes" in request and type(request.get("hours")) is int and request["hours"] == hours,
              "unexpected Direct allocation size or duration")
    return nodes, hours


def process():
    return dict(pid=os.getpid(), host=socket.gethostname(), **stamp())


def command(plan, action):
    return [plan["python"], "-B", "-E", "-s", "-m", "direct_verl.control",
            action, "--root", plan["root"]]


def _standby_command(request):
    for key in ("python", "release", "root", "folder"):
        path = request.get(key)
        check(isinstance(path, str) and Path(path).is_absolute()
              and not any(c in path for c in ("\n", "\r", "\x00")), "invalid Direct standby path")
    folder = Path(request["folder"])
    check(".." not in folder.parts and folder.parent == Path(request["root"]) / "attempts",
          "foreign Direct standby attempt")
    return [request["python"], "-B", "-E", "-s", "-m", "direct_verl.flex", "standby",
            "--root", request["root"]]


def render(request):
    nodes, hours = allocation(request)
    queue = request["queue"]
    argv = _standby_command(request) if request.get("flex") else command(request, "worker")
    folder = Path(request["folder"])
    argv += ["--attempt", str(folder)]
    return "\n".join([
        "#!/bin/bash", "#PBS -P " + pbs.PROJECT, "#PBS -q " + pbs.QUEUES[queue],
        *(["#PBS -v RTYPE=rt_HF"] if queue == "reserved" else []),
        f"#PBS -l select={nodes}", f"#PBS -l walltime={hours:02d}:00:00",
        "#PBS -N " + request["job_name"], "#PBS -r n", "#PBS -c n", "#PBS -j oe", "#PBS -k oe",
        "set -euo pipefail", "umask 077",
        "exec > >(tee -a " + shlex.quote(str(folder / "pbs.log")) + ") 2>&1",
        '[[ "${PBS_QUEUE:?}" == ' + pbs.QUEUES[queue] + ' ]] || exit 64',
        "if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi",
        "module load gcc/13.2.0 hpcx/2.20",
        "cd " + shlex.quote(request["release"]),
        "exec " + shlex.join(argv), ""])


def run_mpi(folder, request, lease, client):
    nodes, _ = allocation(request)
    log = folder / "commands.jsonl"
    storage = client.storage()
    write(folder / "storage_start.json", dict(storage, **stamp()))
    check(storage["headroom"] >= request["reserve_bytes"], "storage reserve lost while queued")
    argv = ["mpirun", "-np", str(nodes), "--map-by", "ppr:1:node", "--bind-to", "none", "-x", "PBS_JOBID",
            "--hostfile", str(folder / "hosts"), "bash", str(RELEASE / "direct_verl/node.sh"),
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
    check(pbs.ID.fullmatch(jid) and os.environ["PBS_QUEUE"] in pbs.QUEUES.values(), "unexpected PBS allocation")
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
        nodes, _ = allocation(request)
        check(request["job_name"] == job["name"], "wrong Direct job name")
        check(os.environ["PBS_QUEUE"] == pbs.QUEUES[request["queue"]], "wrong PBS queue")
        check(not (folder / "owner.json").exists() and not controller.stopped(), "fenced worker")
        check(not pbs.active(controller.root / "writer.lock"), "existing native writer")
        check(controller.latest() == request["start"], "checkpoint changed while queued")
        hosts = list(dict.fromkeys(Path(os.environ["PBS_NODEFILE"]).read_text().split()))
        check(len(hosts) == nodes, f"expected {nodes} unique PBS hosts, got {len(hosts)}")
        write(folder / "hosts", "".join(h + "\n" for h in hosts))
        write(folder / "python.txt", request["python"] + "\n")
        write(folder / "owner.json", dict(id=jid, request_sha=job["request_sha"], **process()))
        try:
            return run_mpi(folder, request, lease, pbs.PBS(folder / "commands.jsonl"))
        except Exception as exc:
            write(folder / "worker_error.json", dict(error=repr(exc), id=jid, **stamp()))
            raise
