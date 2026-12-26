"""Bind PBS, the allocated hosts and MPI ranks to one immutable Direct request."""
from contextlib import ExitStack, nullcontext
from datetime import datetime
import os
from pathlib import Path
import pwd
import shlex
import signal
import socket
import subprocess
import time

from . import SCALE
from d3_mopd import pbs
from d3_mopd.pbs import check, event, read, sha, stamp, write

# Resource declarations follow the layout. Never use a global node count.
RESOURCES = {"single_node": (1, 8), "joint_rollout": (2, 24)}
for _n in SCALE.values():
    RESOURCES[f"scale_{_n}"] = (_n, 4)
LAYOUT = {**{a: f"scale_{n}" for a,n in SCALE.items()}, "single_probe": "single_node", "probe": "joint_rollout",
          "a": "joint_rollout", "b": "joint_rollout"}
RELEASE = Path(__file__).resolve().parents[1]
NAMES = {
    **{a: {"probe": f"0390_di_{n}p_r"} for a, n in SCALE.items()},
    "single_probe": {"probe": "0390_di_sprobe"},
    "probe": {"probe": "0390_di_probe"},
    "a": {"qualify4": "0390_di_a1q1", "qualify8": "0390_di_a1q2", "train": "0390_di_a1"},
    "b": {"qualify4": "0390_di_b1q1", "qualify8": "0390_di_b1q2", "train": "0390_di_b1"},
}
SPOT_NAMES = {**{a: f"0390_di_{n}p_s" for a,n in SCALE.items()}, "single_probe": "0390_di_spr_sp", "probe": "0390_di_pr_sp"}
SPOT_HEARTBEAT_GRACE = 300
# Submit once to the first admissible queue. Never race copies of an update.
ROUTES = {**dict.fromkeys(SCALE, ("reserved",)), "single_probe": ("reserved",), "probe": ("reserved", "spot"),
          "a": ("spot", "reserved"), "b": ("reserved",)}

# Keep the original three-node campaign identity for checkpoint continuity.
# Only fast-validation training may use a separately named Reserved sibling.
THREE_SCHEMA = "direct-verl-three-spot-v1"
THREE_PREFIX = "direct_three_spot_"
THREE_NAMES = {
    "probe": {"probe": "0390_di_3probe"},
    "a": {"qualify4": "0390_di_a3q1", "qualify8": "0390_di_a3q2", "train": "0390_di_a3"},
    "b": {"qualify4": "0390_di_b3q1", "qualify8": "0390_di_b3q2", "train": "0390_di_b3"},
}
THREE_HOURS = {"probe": 6, "a": 24, "b": 24}
DUAL_TRAIN_NAME = "0390_di_a2r"
DUAL_TRAIN_NAMES = {"a": DUAL_TRAIN_NAME, "b": "0390_di_b2r"}
DUAL_SPOT_NAMES = {"a": "0390_di_a2s", "b": "0390_di_b2s"}


def three_spot(plan):
    root = plan.get("root")
    tagged = plan.get("schema") == THREE_SCHEMA
    directory = isinstance(root, str) and Path(root).parent.name.startswith(THREE_PREFIX)
    check(tagged == directory, "three-node SPOT schema and campaign path disagree")
    if tagged:
        path = Path(root)
        check(path.is_absolute() and ".." not in path.parts and path.name == plan.get("arm")
              and path.name in THREE_NAMES, "invalid three-node SPOT root")
    return tagged


def _three_allocation(request):
    arm = request["arm"]
    stage = request["stage"]
    start, limit = request.get("start"), request.get("limit")
    first, last = {"probe": (0, 2), "qualify4": (0, 4), "qualify8": (4, 8), "train": (8, 200)}[stage]
    # A restart at the qualification limit finishes its outstanding sync.
    check(type(start) is int and type(limit) is int and limit == last and
          (start == first or (stage != "probe" and start == last) or
           (stage == "train" and first < start < last and start % 5 == 0)),
          "invalid three-node SPOT segment")
    reserved = request["queue"] == "reserved"
    if reserved:
        check(arm in ("a", "b") and stage == "train" and request.get("fast_validation") is True,
              "Reserved requires fast-validation Direct A/B training")
    if request.get("dual_training"):
        from .scale_rollout import dual_training_start
        optimized = request.get("optimized_dual", False)
        check(arm in DUAL_TRAIN_NAMES and dual_training_start(start, arm)
              and stage == "train" and request.get("fast_validation") is True
              and request["queue"] == ("spot" if optimized else "reserved"),
              "Two-node training requires a valid queue and eligible Direct checkpoint (A55+ or B80+)")
        nodes, name = 2, (DUAL_SPOT_NAMES if optimized else DUAL_TRAIN_NAMES)[arm]
    else:
        nodes, name = 3, THREE_NAMES[arm][stage] + ("r" if reserved else "")
    check((request["queue"] == "spot" or reserved) and not request.get("flex") and not request.get("preflight_race")
          and request.get("job_name") == name
          and type(request.get("nodes")) is int and request["nodes"] == nodes
          and type(request.get("hours")) is int and request["hours"] == THREE_HOURS[arm]
          and isinstance(request.get("folder"), str)
          and ".." not in Path(request["folder"]).parts
          and Path(request["folder"]).parent == Path(request["root"]) / "attempts",
          "unbound Direct campaign request")
    return nodes, THREE_HOURS[arm]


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
    check(type(nodes) is int and (nodes in (1, 2) if training else nodes == nodes_for_arm(arm)),
          "invalid Direct node count")
    return NAMES[arm][stage] + ("s" if training and nodes == 1 else "")


def allocation(request):
    """Standby candidates bind the arm and resources before the stage is known."""
    if request.get("p01"):
        from .p01_control import verify_request
        verify_request(request)
        return 2, 3
    if "optimized_dual" in request:
        check(request["optimized_dual"] is True and request.get("dual_training") is True
              and request.get("queue") == "spot" and request.get("dual_recovery", False) is False,
              "Optimized dual SPOT requires a production training request")
    if "dual_training" in request:
        check(request["dual_training"] is True and three_spot(request)
              and not request.get("dual_recovery") and not request.get("validation_only"),
              "Conflicting two-node production request")
    if request.get("dual_recovery"):
        from .dual_recovery import check_request
        check_request(request)
        return 2, 3
    if request.get("validation_only"):
        from .val_replay import check_request
        check_request(request)
        return 3, 3
    arm, stage, queue = request.get("arm"), request.get("stage"), request.get("queue")
    check(isinstance(arm, str) and arm in ROUTES
          and isinstance(stage, str) and stage in NAMES[arm], "forbidden Direct arm, stage or queue")
    flex = request.get("flex", False)
    check(type(flex) is bool and (not flex or arm in ("a", "b")), "invalid Direct standby request")
    if three_spot(request):
        return _three_allocation(request)
    root = request.get("root")
    shadow = arm in SPOT_NAMES and isinstance(root, str) and Path(root).parent.name == "spot"
    if arm in SCALE:
        check(isinstance(root, str) and Path(root).name == arm and
              (Path(root).parents[1] if shadow else Path(root).parent).name == "speed_check"
              and not flex and stage == "probe" and (request.get("start"), request.get("limit")) == (0, 2),
              "scale probes require an isolated 0->2 run")
    if shadow:
        check(queue == "spot" and Path(root).name == arm and Path(root).is_absolute()
              and ".." not in Path(root).parts and isinstance(request.get("folder"), str)
              and Path(request["folder"]).parent == Path(root) / "attempts", "foreign SPOT probe")
    else:
        # A flex slot uses a train placeholder until a real update range is assigned.
        placeholder = stage == "train" and "start" not in request and "limit" not in request
        preflight = (arm == "b" and flex and queue == "spot"
                     and request.get("preflight_race") is True
                     and (placeholder or stage in ("qualify4", "qualify8")))
        check(queue in ROUTES[arm] or preflight, "forbidden Direct queue")
    nodes, hours = request.get("nodes", nodes_for_arm(arm)), hours_for_arm(arm)
    name = job_name(arm, "train" if flex else stage, nodes)
    if shadow:
        name = SPOT_NAMES[arm]
    check(request.get("job_name") == name, "wrong Direct job name")
    # The original dual-node requests omit both resource fields.
    if shadow or flex or arm in SCALE or arm == "single_probe" or "nodes" in request or "hours" in request:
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
    if request.get("p01"):
        argv = [request["python"], "-B", "-s", "-E", "-m", "direct_verl.p01_control",
                "worker", str(folder)]
    elif request.get("dual_recovery"):
        argv = [request["python"], "-B", "-s", "-E", "-m", "direct_verl.dual_recovery", "worker"]
    else:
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


def run_mpi(folder, request, lease, client, *, on_heartbeat=None):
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
            if on_heartbeat is not None:
                on_heartbeat()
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


def _worker_inputs(controller, folder, jid, shadow):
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
    if shadow or three_spot(request):
        check(request["root"] == str(controller.root) and request["arm"] == controller.root.name
              and job["request_sha"] == sha(folder / "request.json")
              and read(folder / "submitted.json")["id"] == jid, "foreign SPOT request")
        check(pwd.getpwuid(os.getuid()).pw_name == pbs.ACCOUNT
              and os.environ.get("PBS_O_LOGNAME", pbs.ACCOUNT) == pbs.ACCOUNT, "wrong PBS job owner")
        physical = {host.split(".")[0] for host in hosts}
        check(len(physical) == nodes and socket.gethostname().split(".")[0] in physical,
              "unexpected SPOT hosts")
    return job, request, hosts


def _withdraw(folder, jid, reason):
    if (folder / "spot_ready.json").exists():
        (folder / "spot_ready.json").rename(folder / "spot_ready_last.json")
    write(folder / "spot_exit.json", dict(id=jid, reason=reason, **process()))
    return 0


def _spot_granted(folder, jid, job):
    """Publish readiness under the cancellation gate. Only the arbiter grants."""
    identity = dict(id=jid, request_sha=job["request_sha"])
    grant = read(folder / "spot_grant.json")
    if grant is not None:
        check(all(grant.get(k) == v for k, v in identity.items()), "wrong SPOT grant")
        return True
    write(folder / "spot_ready.json", dict(**identity, **process()))
    return False


def _spot_health(controller, folder, started):
    base = controller.root.parents[1]
    if controller.stopped() or (base / "STOP").exists() or (folder / "revoked.json").exists():
        return "stopped_or_revoked"
    beat = read(base / "queue_race.json")
    if not beat:
        return "missing_arbiter" if time.monotonic() - started >= SPOT_HEARTBEAT_GRACE else "waiting"
    age = (pbs.now() - datetime.fromisoformat(beat["utc"])).total_seconds()
    return "ready" if -30 <= age <= SPOT_HEARTBEAT_GRACE else "stale_arbiter"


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
    shadow = controller.root.parent.name == "spot" and controller.root.name in SPOT_NAMES
    writer = controller.directory / "writer.lock"
    started = time.monotonic()
    with ExitStack() as stack:
        while True:
            with pbs.lock(folder.parent / "gate.lock", wait=True) if shadow else nullcontext():
                granted = not shadow
                if shadow:
                    health = _spot_health(controller, folder, started)
                    if health == "ready":
                        check(not pbs.active(writer), "existing probe writer")
                        job, _, _ = _worker_inputs(controller, folder, jid, True)
                        granted = _spot_granted(folder, jid, job)
                    elif health != "waiting":
                        return _withdraw(folder, jid, health)
                if granted:
                    # Acquire and mark ownership before dropping the gate. Do not
                    # hold the cancellation gate during MPI or while waiting.
                    lease = stack.enter_context(pbs.lock(writer))
                    job, request, hosts = _worker_inputs(controller, folder, jid, shadow)
                    if shadow and (_spot_health(controller, folder, started) != "ready"
                                   or not _spot_granted(folder, jid, job)):
                        return _withdraw(folder, jid, "grant_withdrawn")
                    write(folder / "hosts", "".join(h + "\n" for h in hosts))
                    write(folder / "python.txt", request["python"] + "\n")
                    write(folder / "owner.json", dict(id=jid, request_sha=job["request_sha"], **process()))
                    break
            time.sleep(10)
        try:
            return run_mpi(folder, request, lease, pbs.PBS(folder / "commands.jsonl"))
        except Exception as exc:
            write(folder / "worker_error.json", dict(error=repr(exc), id=jid, **stamp()))
            raise
