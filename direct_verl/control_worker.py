"""Bind PBS, the allocated hosts and MPI ranks to one immutable Direct request."""
from contextlib import ExitStack, nullcontext
from datetime import datetime
import json
import os
from pathlib import Path
import pwd
import shlex
import signal
import socket
import subprocess
import time

from . import SCALE
from .three_binding import is_race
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

# This is a standalone campaign. None of its allocations compete with a
# Reserved copy, nor do they consume the older speed or flex receipts.
THREE_SCHEMA = "direct-verl-three-spot-v1"
THREE_PREFIX = "direct_three_spot_"
THREE_NAMES = {
    "probe": {"probe": "0390_di_3probe"},
    "a": {"qualify4": "0390_di_a3q1", "qualify8": "0390_di_a3q2", "train": "0390_di_a3"},
    "b": {"qualify4": "0390_di_b3q1", "qualify8": "0390_di_b3q2", "train": "0390_di_b3"},
}
THREE_HOURS = {"probe": 6, "a": 24, "b": 24}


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


def queue_name(arm, queue):
    check(arm in ("a", "b") and queue in ("reserved", "spot"), "unknown queue candidate")
    return f"0390_di_{arm}3_{queue[0]}"


def _three_allocation(request):
    arm = request["arm"]
    stage = request["stage"]
    start, limit = request.get("start"), request.get("limit")
    first, last = {"probe": (0, 2), "qualify4": (0, 4), "qualify8": (4, 8), "train": (8, 200)}[stage]
    # A restart at the qualification limit finishes its outstanding sync.
    race = is_race(request)
    placeholder = race and stage == "train" and "start" not in request and "limit" not in request
    check(placeholder or (type(start) is int and type(limit) is int and limit == last and
          (start == first or (stage != "probe" and start == last) or
           (stage == "train" and first < start < last and start % 5 == 0))),
          "invalid three-node SPOT segment")
    if race:
        check(request.get("flex") is True and request.get("three_race") is True
              and request.get("job_name") == queue_name(arm, request["queue"]),
              "unbound three-node standby")
    else:
        check(request["queue"] == "spot" and not request.get("flex") and not request.get("three_race")
              and request.get("job_name") == THREE_NAMES[arm][stage], "unbound three-node SPOT request")
    check(not request.get("preflight_race")
          and type(request.get("nodes")) is int and request["nodes"] == 3
          and type(request.get("hours")) is int and request["hours"] == THREE_HOURS[arm]
          and isinstance(request.get("folder"), str)
          and ".." not in Path(request["folder"]).parts
          and Path(request["folder"]).parent == Path(request["root"]) / "attempts",
          "unbound three-node SPOT request")
    return 3, THREE_HOURS[arm]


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


def _adaptive_progress(folder, req, launching):
    """Use only a quiet native save or a training rollout after a complete publication."""
    from .receipts import latest
    root = Path(req["root"])
    step = req["start"]
    if launching:
        if (folder / "result.json").exists() or (folder / "phase_events.jsonl").exists():
            return
    else:
        events = [json.loads(line) for line in (folder / "phase_events.jsonl").read_text().splitlines()]
        if (not events or (events[-1]["stage"], events[-1]["event"]) != ("student_generation", "START")
                or any(e["event"] == "ERROR" for e in events)):
            return
        publications = [e["step"] for e in events if e["stage"] == "student_weight_sync"
                        and e["event"] == "FINISH"]
        if not publications or publications != list(range(step, publications[-1]+1)):
            return
        step = publications[-1]
        sync = read(folder / f"sync_{step}.json")
        validation = read(root / "validation" / f"step_{step//10*10}.json")
        if (not sync or sync["status"] != "PASS" or sync["identity"] != req["identity"]
                or sync["step"] != step or sync["replicas"] != 6 or not validation
                or validation["identity"] != req["identity"] or validation["status"] != "PASS"
                or validation["step"] != step//10*10 or validation["split"] != "validation"
                or validation["arm"] != "direct_" + req["arm"]):
            return
    save = req["limit"] if req["stage"] != "train" else min(200, (step//5+1)*5)
    if save - step <= 2:
        return
    checkpoint = latest(root, req)
    if checkpoint != max(req["start"], step//5*5 if req["stage"] == "train" else 0):
        return
    if any(not (d / "mopd_complete.json").is_file()
           for d in (root / "checkpoints").glob("global_step_*")):
        return
    return dict(checkpoint=checkpoint, completed=step, next_save=save)


def _early_yield(folder, req, proc=None):
    """Stop only this worker's own child, under the same gate as SPOT withdrawal."""
    if req.get("three_race") and (folder / "old_spot_won.json").is_file():
        from .overlap import yield_to_original
        return yield_to_original(folder, req, proc)
    if (req.get("three_race") is not True or req["queue"] != "reserved" or not is_race(req)
            or not (folder / "early_handoff.json").is_file()):
        return
    root, jid = Path(req["root"]), os.environ["PBS_JOBID"]
    intent = folder / "yield_intent.json"
    try:
        progress = _adaptive_progress(folder, req, proc is None)
        if not progress:
            return
        with pbs.lock(folder.parent / "gate.lock"):
            state = read(root / "guardian/state.json")
            target = state["slots"]["3:spot"]
            standby = Path(target["folder"])
            proof = read(folder / "successor.json")
            beat = read(standby / "standby.json")
            slot = read(standby / "slot.json")
            owner = read(folder / "owner.json")
            policy = read(root.parent / "queue_policy.json")
            marker = dict(identity=req["identity"], attempt=folder.name, from_nodes=3,
                          to_nodes=3, from_queue="reserved", to_queue="spot")
            if not (policy["handover"] == "adaptive" and policy["plans"][req["arm"]] == req["plan_sha"]
                    and read(folder / "early_handoff.json") == marker and read(folder / "request.json") == req
                    and state["status"] == "OPEN" and state["job"]["folder"] == str(folder)
                    and state["job"]["id"] == owner["id"] == jid and owner["pid"] == os.getpid()
                    and state["job"]["request_sha"] == owner["request_sha"] == sha(folder / "request.json")
                    and standby != folder and standby.resolve(strict=True) == standby
                    and standby.parent == folder.parent and proof["folder"] == slot["folder"] == str(standby)
                    and target["pbs"] == "R" and slot["nodes"] == 3 and slot["queue"] == "spot"
                    and all(slot[k] == req[k] for k in ("identity", "root", "plan_sha", "arm", "three_race"))
                    and target["id"] == proof["id"] == beat["id"] == read(standby/"submitted.json")["id"] != jid
                    and target["slot_sha"] == proof["slot_sha"] == beat["slot_sha"] == sha(standby / "slot.json")
                    and all(0 <= (pbs.now()-datetime.fromisoformat(d["utc"])).total_seconds() <= age
                            for d, age in ((proof, 180), (beat, 100)))
                    and not any(p.exists() for p in (intent, root/"STOP", root.parent/"STOP",
                            standby/"owner.json", standby/"revoked.json", standby/"standby_exit.json",
                            folder/"worker_error.json", folder/"finished", folder/"driver_done.json"))):
                return
            if proc is not None:
                result = read(folder / "result.json")
                if (result["status"] != "RUNNING" or result["identity"] != req["identity"]
                        or proc.poll() is not None or progress != _adaptive_progress(folder, req, False)):
                    return
            write(intent, dict(id=jid, request_sha=owner["request_sha"], marker=marker,
                               successor=proof, standby=beat, mpi_pid=proc.pid if proc else None,
                               **progress, **stamp()))
            digest = sha(intent)
            if proc is not None:
                if proc.poll() is not None:
                    return
                os.kill(proc.pid, signal.SIGTERM)
            return digest
    except (KeyError, TypeError, ValueError, OSError, RuntimeError):
        # Incomplete observations never authorize an interruption.
        return


def run_mpi(folder, request, lease, client):
    nodes, _ = allocation(request)
    log = folder / "commands.jsonl"
    storage = client.storage()
    write(folder / "storage_start.json", dict(storage, **stamp()))
    check(storage["headroom"] >= request["reserve_bytes"], "storage reserve lost while queued")
    yielded = _early_yield(folder, request)
    if yielded:
        write(folder / "outcome.json", dict(id=os.environ["PBS_JOBID"], rc=None, signals=[],
              result_sha=None, yield_sha=yielded, **stamp()))
        event(log, "YIELD_BEFORE_MPI", yield_sha=yielded)
        return 0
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
                yielded = _early_yield(folder, request, proc)
                if yielded:
                    event(log, "YIELD_SIGTERM", pid=proc.pid, yield_sha=yielded)
                    proc.wait(timeout=120)
                    break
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
          signals=signals, result_sha=sha(result) if result.is_file() else None,
          **({"yield_sha": yielded} if yielded else {}), **stamp()))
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
