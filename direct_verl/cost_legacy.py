"""Fence the two original SPOT probes without rewriting their frozen requests.

Run prepare_legacy once before enabling this release. The caller holds *new*
case dispatch.lock when polling inspect_legacy. Only 'waiting' permits a new
Reserved contender (no new SPOT); call retire=True at Reserved acquisition,
then wait for None before beginning work. 'active' includes a retiring job.
'pass' and 'blocked' are terminal imports, not new attempts. The old scheduler
uses its own dispatch.lock, shared here for both the STOP fence and retirement.
"""
from contextlib import ExitStack
from pathlib import Path
import os
import re
import socket

from d3_mopd import pbs
from d3_mopd.pbs import active, check, event, lock, read, sha, stamp, write
from d4_teachers.common import digest

REV = "d340f07f6e4878c18aac3762bee09ed1c55bbd1d"
# From the verified deployment, CPU preflight identities and PBS receipts.
PINS = {
    "single": ("3316426.pbs1", "5b269ac3376a4ea0a6ebff798f93460c",
               "3376cf3600ea65263f6d9b07c8c8e2f7c7f21fa69ceca7d37dfabfd5e5b9157f"),
    "dual": ("3316428.pbs1", "8f78d9f64e134cc69dd59e2d49c59e50",
             "6a2a826f3d11908fb6ae976601eecc9bd6fef537a0fdae2b64175effcd176875"),
}
FOLLOW = ("vanilla", "d3")


def _base(c):
    return c.BASE.parent / ("verl_cost_" + REV)


def _binding(c):
    return dict(source_revision=REV, source_root=str(_base(c)), revision=c.REV,
                jobs={k: v[0] for k, v in PINS.items()})


def _fence(c, root, case, reason):
    path = root / "STOP"
    record = dict(**_binding(c), case=case, reason=reason)
    if path.exists():
        check(read(path) == record, "Unexpected old benchmark fence")
    else:
        write(path, record)
        event(c.BASE/"events.jsonl", "LEGACY_FENCE", **record)


def _bound_job(c, case):
    jid, token, identity = PINS[case]
    root = _base(c)/case
    f = root/"attempts"/token
    check(f.resolve(strict=True) == f, "Unexpected legacy directory")
    req = read(f/"request.json")
    check(req["identity"] == identity == digest({k: v for k, v in req.items()
                                                if k not in ("identity", "folder")})
          and req["folder"] == str(f) and req["root"] == str(root)
          and req["revision"] == REV and req["cost_case"] == case
          and req["queue"] == "spot" and req["cost_marker"] == c.MARKER
          and req["cost_method"] == case + "_probe", "Legacy CPU identity mismatch")
    job = dict(folder=str(f), name=req["job_name"], queue="spot", nodes=req["nodes"],
               hours=req["hours"], script_sha=sha(f/"stage.pbs"), request_sha=sha(f/"request.json"))
    check(read(f/"intent.json")["job"] == job and read(f/"submitted.json")["id"] == jid
          and read(root/"spot.json") in (None, job), "Unexpected legacy job or successor")
    return dict(job, id=jid), req


def _verify(c, case, job, req):
    """Re-verify old proof in place. Never relabel its results as this release."""
    f = Path(job["folder"])
    proof = read(f/"accepted.json")
    report = read(f/"cost_summary.json")
    result = read(f/"result.json")
    check(proof["id"] == job["id"] and result["status"] == report["status"] == "PASS"
          and report["identity"] == result["identity"] == req["identity"]
          and result["step"] == report["step"] == 174 and report["measured_steps"] == [172,173,174]
          and report["case"] == result["cost_case"] == case
          and report["method"] == result["cost_method"] == req["cost_method"]
          and report["nodes"] == result["nodes"] == req["nodes"], "Incomplete legacy result")
    files = [f"{kind}_{step}.json" for step in range(171, 175)
             for kind in ("sync", "update", "cost_step")]
    files += ["driver_done.json", "resume.json", "result.json", "cost_summary.json"]
    expected = {k: sha(f/k) for k in files}
    if case == "dual":
        expected["choice"] = c.decision(report)
    check(proof["proof"] == expected, "Legacy benchmark evidence changed")
    return dict(choice=expected.get("choice", {}).get("method"),
                accepted=sha(f/"accepted.json"), summary_path=str(f/"cost_summary.json"),
                summary_sha=expected["cost_summary.json"])


def retirement_pending(case):
    """A fenced v1 candidate can no longer become a writer, even during Q->R."""
    from . import cost_control as c
    if case not in PINS or not (c.BASE/"legacy.json").exists():
        return False
    return (not (c.BASE/case/"legacy_done.json").exists() and
            read(_base(c)/case/"STOP") == dict(**_binding(c), case=case, reason="retire_queued"))


def _reserved_started(c, case, client):
    # PBS commands normally run on the supervisor's login host. A worker is
    # also identifiable through PBS_JOBID, but never infer a start from queue
    # membership alone. Both paths require a matching boot and a fresh R row.
    root = c.BASE/case
    job = read(root/"reserved.json")
    check(job and job["queue"] == "reserved", "No replacement Reserved job")
    f = Path(job["folder"])
    check(f.parent == root/"attempts" and f.resolve(strict=True) == f
          and sha(f/"request.json") == job["request_sha"]
          and sha(f/"stage.pbs") == job["script_sha"]
          and read(f/"intent.json")["job"] == job, "Foreign replacement request")
    req = read(f/"request.json")
    check(req["revision"] == c.REV and req["cost_case"] == case
          and req["queue"] == "reserved" and req["folder"] == str(f)
          and req["nodes"] == job["nodes"], "Wrong Reserved replacement")
    jid = client.reconcile(job)
    supervisor = read(c.BASE/"supervisor.json", {})
    local_supervisor = (supervisor.get("pid") == os.getpid()
                        and supervisor.get("host") == socket.gethostname()
                        and active(c.BASE/"supervisor.lock"))
    check((local_supervisor or jid == os.environ.get("PBS_JOBID"))
          and read(f/"boot.json", {}).get("id") == jid,
          "Only the active supervisor or booted Reserved worker may retire a queued legacy job")
    row = client.observe(dict(job, id=jid))
    check(row["job_state"] == "R" and pbs.nodes_for(row) == req["nodes"],
          "Reserved not running")
    return jid


def _inspect_locked(c, case, client, retire):
    root, new = _base(c)/case, c.BASE/case
    job, req = _bound_job(c, case)
    f = Path(job["folder"])
    jid = job["id"]
    row = client.observe(job)
    check(pbs.nodes_for(row) == req["nodes"], "Legacy node count mismatch")
    state = row["job_state"]
    occupied = (active(root/"mpi.lock") or active(root/"writer.lock"))
    owner = read(root/"owner.json")
    if owner:
        check(owner["id"] == jid, "Foreign legacy owner")
    if state not in pbs.TERMINAL:
        check(read(root/"spot.json") == {k:v for k,v in job.items() if k != "id"},
              "Live legacy attempt is no longer registered")
        if (state != "Q" or occupied or owner or row.get("stime") or
                (f/"boot.json").exists() or (f/"owner.json").exists()):
            return "active"
        if not retire and not (root/"STOP").exists():
            return "waiting"
        # A Q -> R race can write boot before dispatch.lock. STOP prevents the
        # worker from acquiring ownership even when PBS has already started it.
        if not retirement_pending(case):
            replacement = _reserved_started(c, case, client)
            row = client.observe(job)
            if row["job_state"] != "Q" or row.get("stime") or (f/"boot.json").exists():
                return "active"
            event(c.BASE/"events.jsonl", "LEGACY_RETIRE_INTENT", case=case, id=jid,
                  replacement=replacement, state="Q", request_sha=job["request_sha"],
                  script_sha=job["script_sha"], nodes=req["nodes"], hours=req["hours"])
        _fence(c, root, case, "retire_queued")
        client.cancel_queued(job, authorize=lambda: not (f/"boot.json").exists()
                             and not (root/"owner.json").exists() and (root/"STOP").exists())
        return "active"
    if occupied:
        return "active"
    # PBS is terminal and neither lock is held. The old supervisor may still
    # need one cycle to record its own outcome and clear its owner.
    record = dict(**_binding(c), case=case, id=jid, attempt=f.name, state=state,
                  exit=str(row.get("Exit_status")), comment=row.get("comment"),
                  resources=row.get("resources_used"), **stamp())
    if (root/"STOP").exists() and read(root/"STOP").get("reason") == "retire_queued":
        _fence(c, root, case, "retire_queued")
        check(not owner and not (f/"owner.json").exists(), "Retirement raced with an owner")
        outcome = None
    elif record["exit"] == "0" and (f/"accepted.json").exists():
        info = _verify(c, case, job, req)
        _fence(c, root, case, "accepted")
        write(new/"legacy_pass.json", dict(record, **info))
        outcome = "pass"
    else:
        _fence(c, root, case, "terminal")
        # No progress was publishable by v1. Only a positively attributed
        # external exit is eligible for a fresh v2 attempt.
        if (record["exit"] in ("271","265","-11","-10","143","137","-9")
                and re.search(r"(?:deleted at request of|terminated by) root@[\w.-]+",
                              str(record["comment"])) and not (f/"worker_error.json").exists()):
            outcome = None
        else:
            write(new/"blocked.json", dict(record, reason="legacy probe failed"))
            outcome = "blocked"
    write(new/"legacy_done.json", dict(record, outcome=outcome))
    event(c.BASE/"events.jsonl", "LEGACY_EXIT", case=case, id=jid, outcome=outcome)
    return outcome


def _finish(c):
    base = _base(c)
    if all((c.BASE/k/"legacy_done.json").exists() for k in PINS):
        # Every case is individually fenced. Let the old supervisor finalize
        # its own receipts before stopping it, even on later downstream polls.
        with lock(base/"cost_retirement.lock", wait=True):
            if all((base/k/"STOP").exists() and not (base/k/"spot.json").exists()
                   and not (base/k/"owner.json").exists() and not active(base/k/"mpi.lock")
                   and not active(base/k/"writer.lock") for k in (*PINS, *FOLLOW)):
                _fence(c, base, "all", "retired")


def inspect_legacy(case, client, retire=False):
    from . import cost_control as c
    binding = read(c.BASE/"legacy.json")
    if binding is None:
        return None
    check(binding == _binding(c) and case in (*PINS, *FOLLOW), "Wrong predecessor")
    outcome = None
    if case in PINS:
        with lock(_base(c)/case/"dispatch.lock", wait=True):
            done = read(c.BASE/case/"legacy_done.json")
            if done:
                check(done["id"] == PINS[case][0] and done["source_revision"] == REV
                      and done["state"] in pbs.TERMINAL and (_base(c)/case/"STOP").exists(),
                      "Lost legacy retirement evidence")
                outcome = done["outcome"]
            else:
                outcome = _inspect_locked(c, case, client, retire)
    _finish(c)
    return outcome


def prepare_legacy(client, replace=False):
    """Before launch, block old downstream submissions, then inspect each probe."""
    from . import cost_control as c
    base = _base(c)
    binding = _binding(c)
    check(replace is False, "Original SPOT queue positions must be preserved until Reserved runs")
    check(c.REV != REV and base.resolve(strict=True) == base
          and read(base/"prepared.json")["revision"] == REV
          and sha(base/"prepared.json") == read(base/"enabled.json")["proof"],
          "Old cost campaign unavailable or changed")
    with ExitStack() as stack:
        for k in (*PINS, *FOLLOW):
            check((base/k).resolve(strict=True) == base/k, "Foreign legacy case")
            stack.enter_context(lock(base/k/"dispatch.lock", wait=True))
        current = read(c.BASE/"legacy.json")
        check(current in (None, binding), "Another legacy transition is in progress")
        if current is None:
            check(not (c.BASE/"enabled.json").exists() and not (base/"STOP").exists(),
                  "Legacy binding must precede activation")
            for case in PINS:
                _bound_job(c, case)
            for case in FOLLOW:
                root = base/case
                check(not any((root/name).exists() for name in
                              ("spot.json", "owner.json", "pass.json", "blocked.json"))
                      and not list((root/"attempts").glob("*/intent.json"))
                      and not active(root/"writer.lock") and not active(root/"mpi.lock"),
                      "Legacy cycle already submitted")
            for case in FOLLOW:
                _fence(c, base/case, case, "downstream_moved")
            write(c.BASE/"legacy.json", binding)
    return {case: inspect_legacy(case, client) for case in PINS}


def verified_choice(legacy):
    """Revalidate the immutable dual evidence rather than trusting a copied method."""
    from . import cost_control as c
    case = "dual"
    job, req = _bound_job(c, case)
    info = _verify(c, case, job, req)
    check(read(c.BASE/"legacy.json") == _binding(c)
          and isinstance(legacy, dict) and legacy == read(c.BASE/case/"legacy_pass.json")
          and all(legacy.get(k) == v for k, v in {**_binding(c), **info}.items())
          and legacy["case"] == case and legacy["id"] == job["id"]
          and legacy["attempt"] == Path(job["folder"]).name
          and legacy["state"] in pbs.TERMINAL and legacy["exit"] == "0"
          and read(_base(c)/case/"STOP") == dict(**_binding(c), case=case, reason="accepted"),
          "Unverified predecessor choice")
    return info["choice"]
