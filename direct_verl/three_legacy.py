"""One-way handoff from the original three-node SPOT qualification.

The original worker acquires guardian/writer.lock, checks STOP, then records
ownership before starting MPI. Fence exactly that path. A Q -> R race after
the fence can launch the wrapper but cannot launch training. Never grant the
replacement on the strength of qdel alone.
"""
from datetime import datetime
import os
from pathlib import Path

from d3_mopd import pbs
from d3_mopd.pbs import check, event, lock, read, sha, stamp, write
from . import three_binding as binding
from .control_worker import THREE_PREFIX, queue_name

# Observed before migration. No other attempt, including a retry, is cancellable.
PIN = {
    "a": dict(id="3255320.pbs1", attempt="961e2854130e411788455be1c6d61442",
              name="0390_di_a3q1",
              request_sha="6ae442a78cfb8294b1296f12b777285501b43e8f71d9e949b38ecdf5da45e275",
              script_sha="5686270246b983f8c245bd825015ffa8a0dc02195a76b6f8c1bca950f1594019"),
    "b": dict(id="3255331.pbs1", attempt="bf04bb421317488aa504fe4cf7c10f6e",
              name="0390_di_b3q1",
              request_sha="e8d1ece388536cf55f34ebd893f7d098c597cc95b53c4bcbbd98214336b1d113",
              script_sha="3bb05b1faea080bda01f133fd83ed4063f1185b88ac27f9a8766f12c0ea0f563"),
}
PRISTINE = {"request.json", "stage.pbs", "submitted.json", "intent.json"}
AFTER_STOP = PRISTINE | {"revoked.json", "boot.json", "pbs.log", "terminal.json"}


def _bound(g):
    arm = g.root.name
    check(binding.is_race(g.plan) and g.plan["root"] == str(g.root)
          and g.root.parent.name == binding.PREFIX + g.plan["revision"]
          and g.root.resolve() == g.root and read(g.root / "plan.json") == g.plan,
          "Unbound migration destination")
    old = g.root.parents[1] / (THREE_PREFIX + binding.SOURCE) / arm
    pin = PIN[arm]
    folder = old / "attempts" / pin["attempt"]
    check(folder.resolve(strict=True) == folder and (old / "guardian").resolve() == old / "guardian",
          "Indirect prior SPOT attempt")
    plan_sha = binding.SOURCE_PLANS[arm]
    plan = read(old / "plan.json")
    check(sha(old / "plan.json") == plan_sha and plan["arm"] == arm
          and plan["revision"] == binding.SOURCE and plan["root"] == str(old)
          and all(plan[k] == g.plan[k] for k in ("manifest_sha", "tau", "probe_result_sha",
                                                 "sampler_identity")), "Prior SPOT plan changed")
    job = {k: v for k, v in pin.items() if k != "attempt"}
    job.update(folder=str(folder), queue="spot")
    request = dict(plan, start=0, limit=4, nodes=3, hours=24, queue="spot", stage="qualify4",
                   folder=str(folder), job_name=job["name"], plan_sha=plan_sha)
    check(all((folder / k).is_file() and not (folder / k).is_symlink() for k in PRISTINE)
          and sha(folder / "request.json") == job["request_sha"]
          and sha(folder / "stage.pbs") == job["script_sha"]
          and read(folder / "request.json") == request
          and read(folder / "submitted.json")["id"] == job["id"]
          and read(folder / "intent.json")["job"] == {k: v for k, v in job.items() if k != "id"},
          "Prior SPOT request or receipt changed")
    token = dict(job=job, plan_sha=plan_sha, identity=plan["identity"],
                 submitted_sha=sha(folder / "submitted.json"), intent_sha=sha(folder / "intent.json"),
                 destination=g.plan["identity"],
                 destination_root=str(g.root))
    return old, folder, token


def _state(old, token):
    state = read(old / "guardian/state.json")
    check(state and state["identity"] == token["identity"] and state["plan_sha"] == token["plan_sha"],
          "Unbound prior SPOT guardian")
    return state


def _pristine(old, folder, token, *, fenced=False):
    state = _state(old, token)
    job = state.get("job") or (state.get("last_terminal") or {}).get("job") or {}
    if (state["checkpoint"] != 0 or state["stage"] != "qualify4" or state["passed"]
            or state.get("slots") or any((old / "checkpoints").glob("*"))
            or any(p != folder and p.is_dir() for p in folder.parent.iterdir())
            or any(p.name not in (AFTER_STOP if fenced else PRISTINE) for p in folder.iterdir())):
        return False
    check(all(job.get(k) == v for k, v in token["job"].items()), "Prior guardian job changed")
    if fenced:
        return True
    observed = job.get("observation") or {}
    return (state["status"] == "OPEN" and not state.get("last_terminal")
            and observed.get("job_state", "Q") == "Q" and not observed.get("stime")
            and not observed.get("resources_used"))


def _stopped(root):
    return any(p.exists() for p in (root.parent / "STOP", root / "STOP",
                                     root / "SUPERVISOR_STOP", root / "guardian/SUPERVISOR_STOP"))


def _ours(old, token):
    stop, marker = old / "STOP", old / "legacy_fence.json"
    check(stop.is_file() and not stop.is_symlink() and not marker.is_symlink()
          and marker.is_file() and marker.samefile(stop) and read(stop)["binding"] == token,
          "Missing or foreign prior SPOT fence")
    observed = pbs.validate(token["job"], read(stop)["pbs"])
    check(observed["job_state"] == "Q" and not observed["stime"] and not observed["resources_used"],
          "Prior SPOT was not queued at fence")


def _no_writer(old, folder, token):
    _ours(old, token)
    check(_pristine(old, folder, token, fenced=True)
          and not pbs.active(old / "guardian/writer.lock") and not pbs.active(old / "writer.lock"),
          "Prior SPOT writer or progress detected after fence")


def _record(g, s, status, token):
    entry = dict(status=status, id=token["job"]["id"], folder=token["job"]["folder"])
    if s.get("legacy_transition") != entry:
        s["legacy_transition"] = entry
        g.save(s)
        event(g.log, "PRIOR_SPOT", **entry)
    return status


def _observe(g, job):
    row = pbs.validate(job, g.client.observe(job))
    # Keep a small, non-sensitive terminal proof after PBS expires the job.
    return {k: row.get(k) for k in ("Job_Owner", "Submit_arguments", "Job_Name", "queue",
                                   "job_state", "stime", "resources_used", "Exit_status", "comment")}


def _initial_reserved(g, req):
    """Only this isolated, unsaved prefix can be discarded for an original SPOT start."""
    folder = Path(req["folder"])
    expected = dict(g.plan, folder=str(folder), plan_sha=sha(g.root / "plan.json"),
                    queue="reserved", job_name=queue_name(g.root.name, "reserved"),
                    stage="qualify4", start=0, limit=4, nodes=3, hours=24,
                    flex=True, three_race=True)
    check(req == expected and req["three_race"] is req["flex"] is True
          and type(req["start"]) is int and type(req["limit"]) is int
          and folder.parent == g.root / "attempts" and folder.resolve(strict=True) == folder
          and not any((g.root / "checkpoints").glob("global_step_*"))
          and not (folder / "incomplete_checkpoints").exists(),
          "Only the unsaved first Reserved segment may overlap original SPOT")
    return folder


def assert_parallel(g, req):
    """Check both at grant and at acceptance. Fresh PBS observation is on the guardian."""
    old, folder, token = _bound(g)
    _initial_reserved(g, req)
    check(not _stopped(g.root) and not _stopped(old)
          and not (old / "legacy_fence.json").exists()
          and not (g.root / "guardian/legacy_retired.json").exists()
          and _pristine(old, folder, token)
          and _state(old, token)["job"].get("observation", {}).get("job_state") == "Q",
          "Original SPOT no longer untouched and queued")
    return True


def _age(record):
    return (pbs.now() - datetime.fromisoformat(record["utc"])).total_seconds()


def _owner(root, job, identity, *, original):
    """Never probe a worker's nonblocking lease until it has published ownership."""
    folder = Path(job["folder"])
    boot, owner = read(folder / "boot.json"), read(folder / "owner.json")
    if not boot or not owner:
        return False
    check(boot["id"] == owner["id"] == job["id"] and owner["request_sha"] == job["request_sha"]
          and boot["pid"] == owner["pid"] and boot["host"] == owner["host"]
          and type(owner["pid"]) is int and owner["pid"] > 0 and owner["host"],
          "Unbound three-node boot or owner")
    if (any((folder / name).exists() for name in ("worker_error.json", "finished",
            "driver_done.json", "outcome.json", "terminal.json", "revoked.json", "standby_exit.json"))
            or not pbs.active(root / "guardian/writer.lock")):
        return False
    if any((read(folder / f"{name}_{i}.json") or {}).get("status") == "FAIL"
           for name in ("gpu_node", "cuda_runtime") for i in range(3)):
        return False
    beat, result = read(folder / "worker_heartbeat.json"), read(folder / "result.json")
    if result is not None and (result.get("identity") != identity or result.get("status") != "RUNNING"):
        return False
    if beat is None:
        return not original and result is None  # Reserved can yield before its MPI launch.
    if not (beat["pid"] == owner["pid"] and beat["host"] == owner["host"]
            and type(beat["mpi_pid"]) is int and beat["mpi_pid"] > 0 and -30 <= _age(beat) <= 120):
        return False
    return True


def old_won(g, s):
    """Ask just this Reserved worker to yield to the pinned running SPOT. No qdel."""
    old, _, token = _bound(g)
    original = token["job"]
    job = s["job"]
    folder = _initial_reserved(g, g.request(s))
    marker = folder / "old_spot_won.json"
    expected = dict(id=job["id"], request_sha=job["request_sha"],
                    successor=original["id"], identity=g.plan["identity"])
    check(s.get("legacy_transition", {}).get("status") == "legacy"
          and original["id"] != job["id"] and not s.get("passed") and not s.get("error")
          and s["stage"] == "qualify4" and s["checkpoint"] == 0 and g.latest() == 0,
          "Invalid Reserved withdrawal")
    if marker.exists():
        prior = read(marker)
        check(not marker.is_symlink() and all(prior[k] == v for k, v in expected.items()),
              "Foreign Reserved withdrawal marker")
        if -30 <= _age(prior) <= 90 or (folder / "yield_intent.json").exists():
            return True
    if any(_observe(g, j)["job_state"] != "R" for j in (job, original)):
        return False
    with lock(folder.parent / "gate.lock", wait=True):
        check(_bound(g)[2] == token and not _stopped(old) and not _stopped(g.root),
              "Original SPOT binding changed or halted")
        before, current = _state(old, token), g.load()
        check(before["status"] == "OPEN" and all(before["job"].get(k) == v for k, v in original.items())
              and not before.get("error") and not current.get("error")
              and current.get("job") == job and current.get("legacy_transition") == s["legacy_transition"]
              and _initial_reserved(g, g.request(current)) == folder,
              "Original SPOT or Reserved writer changed")
        if ((folder / "yield_intent.json").exists()
                or not _owner(old, original, token["identity"], original=True)
                or not _owner(g.root, job, g.plan["identity"], original=False)):
            return False
        write(marker, dict(**expected, **stamp()))
        event(g.log, "RESERVED_YIELD_TO_PRIOR_SPOT", **expected)
    return True


def assert_retired(g):
    """Recheck the immutable terminal proof and exclusion before each new writer."""
    old, folder, token = _bound(g)
    path = g.root / "guardian/legacy_retired.json"
    proof = read(path)
    _no_writer(old, folder, token)
    check(not path.is_symlink() and proof and proof["binding"] == token and proof["stop_sha"] == sha(old / "STOP")
          and pbs.validate(token["job"], proof["pbs"])["job_state"] in pbs.TERMINAL,
          "Unverified prior SPOT retirement")
    return True


def transition(g, s, *, replace=False):
    """Called by the single successor guardian. Only explicit replacement may qdel."""
    check(type(replace) is bool, "Invalid prior SPOT replacement flag")
    old, folder, token = _bound(g)
    job = token["job"]
    proof = g.root / "guardian/legacy_retired.json"
    previous = s.get("legacy_transition", {}).get("status")
    if proof.exists() or previous == "retired":
        assert_retired(g)
        return _record(g, s, "retired", token)
    if previous == "legacy":
        return "legacy"
    check(not s.get("passed") and s.get("checkpoint", 0) == 0
          and s.get("stage", "qualify4") == "qualify4"
          and s.get("status", "READY") == ("OPEN" if s.get("job") else "READY"),
          "New arm has progress before retirement")
    if s.get("job"):
        _initial_reserved(g, g.request(s))
    stop, marker = old / "STOP", old / "legacy_fence.json"
    if not stop.exists():
        check(previous != "transition", "Prior SPOT fence disappeared")
        if not _pristine(old, folder, token):
            return _record(g, s, "legacy", token)
        observed = _observe(g, job)
        if (observed["job_state"] != "Q" or observed["stime"] or observed["resources_used"]):
            return _record(g, s, "legacy", token)
        if not replace:
            return _record(g, s, "queued", token)
        # Avoid holding the old worker's nonblocking acquisition lock during qstat.
        check(not _stopped(g.root) and not _stopped(old), "Operator halt during migration")
        fence = dict(binding=token, pbs=observed, **stamp())
        with lock(old / "guardian/writer.lock"), lock(old / "writer.lock"):
            check(_bound(g)[2] == token, "Prior SPOT binding changed")
            if not _pristine(old, folder, token):
                return _record(g, s, "legacy", token)
            check(not _stopped(g.root) and not _stopped(old), "Operator halt during migration")
            if not marker.exists():
                write(marker, fence)
            check(read(marker)["binding"] == token and not marker.is_symlink(), "Foreign SPOT marker")
            os.link(marker, stop)  # Never replace an operator STOP.
            fd = os.open(old, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        event(g.log, "PRIOR_SPOT_FENCED", binding=token)
    _ours(old, token)
    _record(g, s, "transition", token)
    row = _observe(g, job)
    if row["job_state"] in pbs.TERMINAL:
        _no_writer(old, folder, token)
        write(proof, dict(binding=token, stop_sha=sha(stop), pbs=row, **stamp()))
        assert_retired(g)
        return _record(g, s, "retired", token)
    if replace and row["job_state"] == "Q" and not row["stime"] and not row["resources_used"]:
        def authorize():
            check(_bound(g)[2] == token, "Changed prior SPOT job")
            _no_writer(old, folder, token)
            return not _stopped(g.root) and not (folder / "boot.json").exists()

        if authorize():
            event(g.log, "PRIOR_SPOT_CANCEL_REQUEST", job=job)
            g.client.cancel_queued(job, authorize=authorize)
    return "transition"
