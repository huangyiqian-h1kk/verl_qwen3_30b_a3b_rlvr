"""Classify a drained Direct A/B two-node Reserved or SPOT allocation. Never mutate PBS."""
from datetime import datetime, timedelta
from pathlib import Path
import re

from d3_mopd import pbs
from d3_mopd.pbs import read, sha
from . import priority_handoff as hand, receipts
from .reserved_policy import _helper, socket_exit
from .scale_rollout import dual_training_start

_ray = _helper("ab_planned_ray_exit")
_need = hand.check


def _queued_root(job, row, folder, client):
    """PBS may omit the exit status when an administrator deletes a queued job."""
    if (
        row.get("stime")
        or row.get("resources_used")
        or row.get("Exit_status") is not None
        or any((folder / name).exists() for name in ("boot.json", "standby.json", "owner.json"))
    ):
        return False
    comment = " ".join(str(row.get("comment", "")).split())
    if re.fullmatch(r"(?:terminated by|Job (?:to be )?deleted at request of) root@[\w.-]+", comment):
        return True
    if client is None or re.search(r"terminated by|request of|deleted by", comment, re.I):
        return False
    trace = client.command(["tracejob", "-n", "2", job["id"]])
    headers = re.findall(r"^\s*Job:\s*(\S+)", trace, re.M)
    removals = [" ".join(line.split()) for line in trace.splitlines() if "deleted at request" in line]
    return (
        headers in ([], [job["id"]])
        and len(removals) == 1
        and re.fullmatch(
            r"\d\d/\d\d/\d{4} \d\d:\d\d:\d\d S Job (?:to be )?deleted at request of root@[\w.-]+",
            removals[0],
        )
        is not None
    )


def _walltime_rpc(job, row, trace, start, err, outcome):
    """Require both PBS's walltime ruling and an isolated socket loss at the deadline.

    tracejob records the final accounting time, not the instant SIGTERM was sent.
    """
    jid = job["id"]
    used = row["resources_used"]["walltime"]
    _need(
        job.get("optimized_dual") is True and job["queue"] == "spot"
        and row["queue"] == "rt_HF" and row["job_state"] == "F"
        and str(row["Exit_status"]) == "-29"
        and row["comment"].endswith("exceeded resource walltime")
        and row["Resource_List"]["walltime"] == "24:00:00"
        and re.fullmatch(r"24:[0-5]\d:[0-5]\d", used)
        and outcome["id"] == jid,
        "Missing SPOT walltime ruling",
    )
    lines = [" ".join(x.split()) for x in trace.splitlines() if "Exit_status=" in x]
    _need(
        re.findall(r"^\s*Job:\s*(\S+)", trace, re.M) == [jid]
        and not re.search(r"delete job request|sent signal|deleted at request|terminated by", trace, re.I)
        and len(lines) == 1 and " S Exit_status=-29 " in lines[0]
        and ("resources_used.walltime=" + used) in lines[0].split(),
        "Conflicting SPOT accounting",
    )
    jst = socket_exit._JST
    deadline = datetime.strptime(row["stime"], "%a %b %d %H:%M:%S %Y").replace(tzinfo=jst) + timedelta(hours=24)
    finished = datetime.strptime(lines[0][:19], "%m/%d/%Y %H:%M:%S").replace(tzinfo=jst)
    error, exit_at = (socket_exit._time(x["utc"]) for x in (err, outcome))
    _need(
        socket_exit._time(start["utc"]) < error <= exit_at <= finished + timedelta(seconds=1)
        and 0 <= (error - deadline).total_seconds() <= 180
        and (exit_at - error).total_seconds() <= 15
        and (finished - deadline).total_seconds() <= 300,
        "Ray loss outside SPOT walltime shutdown",
    )


def _check_spot_log(folder, req, done):
    """Only rank zero prints reward_macro. Check every rank's receipt instead."""
    warnings = []
    with (folder / 'pbs.log').open() as log:
        for line in log:
            if not _ray._BAD.search(line):
                continue
            clean = _ray._ANSI.sub("", line).rstrip()
            if clean.endswith(_ray._RAY_WARNING) and len(_ray._BAD.findall(clean)) == 1:
                continue
            if ("WARNING:" in clean and "flash_attn.cute (FlashAttention-4)" in clean
                    and len(_ray._BAD.findall(clean)) == 1
                    and re.search(r"Cause: AttributeError: module 'cutlass\.cute\.core' has no attribute "
                                  r"'ThrMma'(?: \[repeated \d+x across cluster\])?$", clean)):
                continue
            alloc = _ray._ALLOCATOR.fullmatch(re.sub(r" \[repeated [1-9]\d*x across cluster\]$", "", clean))
            _need(alloc and re.search(r"\[rank[0-7]\]:", clean), "Independent failure in SPOT log")
            warnings.append(alloc["at"])
    if not warnings:
        return
    # An allocator retry is benign only if all eight workers returned gradients
    # and the student's update and publication succeeded after that warning.
    jst = socket_exit._JST
    previous = socket_exit._time(read(folder / f"sync_{req['start']}.json")["at_utc"]).astimezone(jst)
    pending = set(warnings)
    for step in range(req["start"] + 1, done + 1):
        u, s, r = [read(folder / f"{key}_{step}.json") for key in ("update", "sync", "shared_reward")]
        t = socket_exit._time(u["at_utc"]).astimezone(jst)
        synced = socket_exit._time(s["at_utc"]).astimezone(jst)
        workers = r["workers"]
        metrics = u['direct']['metrics']
        _need(all(p["identity"] == req["identity"] and p["step"] == step for p in (u, s, r))
              and previous < t <= synced and s["replicas"] == 4
              and s["status"] == u["direct"]["status"] == u["verifier"]["status"] == "PASS"
              and u["optimizer_updates_per_rollout_batch"] == 1
              and metrics["scale_transport_verified"] == 1 and metrics["scale_reward_world"] == 8
              and metrics["scale_weight_step"] == step - 1
              and sorted(w["rank"] for w in workers) == list(range(8))
              and all(w["step"] == step and w["reward_bytes"] > 0 and len(w["timings"]) == 4
                      and w["optimizer_steps"] == w["scheduler_steps"] == 0 for w in workers)
              and sum(w["reward_bytes"] for w in workers) == metrics["scale_reward_bytes"],
              "Incomplete reward gradient or update after allocation warning")
        for at in tuple(pending):
            warned = datetime.strptime(str(t.year) + at, "%Y%m%d %H:%M:%S").replace(tzinfo=jst)
            if previous <= warned and warned + timedelta(seconds=1) <= t:
                pending.remove(at)
        previous = synced
    _need(not pending, "Unresolved reward allocation failure")


def _rpc_after_kill(job, row, folder, req, events, outcome, result, client):
    """A closed Ray connection alone is not proof of interruption."""
    _need(
        client
        and result.get("status") == "RUNNING"
        and outcome
        and outcome["signals"] == [15]
        and outcome["rc"] == 1
        and len(events) >= 2,
        "Unconfirmed Ray exit",
    )
    start, err = events[-2:]
    done = max(
        (e["step"] for e in events if e["stage"] == "student_weight_sync" and e["event"] == "FINISH"),
        default=req["start"],
    )
    if err["stage"] == "validation_generation":
        socket_exit._ray_error(events)
    else:
        intent = dict(phase="student_generation", generation_utc=start["utc"], completed=done)
        _ray._isolated_error(events, intent, req["start"])
    trace = client.command(["tracejob", "-n", "2", job["id"]])
    if job.get("optimized_dual") and str(row.get("Exit_status")) == "-29":
        _walltime_rpc(job, row, trace, start, err, outcome)
        _check_spot_log(folder, req, done)
        return
    killed, _ = socket_exit._delete_time(row, trace, job["id"])
    error = socket_exit._time(err["utc"])
    _need(
        socket_exit._time(start["utc"]) < killed
        and 1 <= (error - killed).total_seconds() <= 15
        and 0 <= (socket_exit._time(outcome["utc"]) - error).total_seconds() <= 30,
        "Ray failure not attributable to the administrator signal",
    )
    _ray._check_log(folder / "pbs.log", req["start"], done)


def _classify(a, job, row, client):
    pbs.validate(job, row)
    f = Path(job["folder"])
    root = f.parents[1]
    optimized = job.get("optimized_dual", False)
    if optimized:
        from . import priority_worker as pw
        _need(optimized is True and pw.bound(a, job) == f, "Unbound optimized SPOT job")
    _need(
        a in ("a", "b")
        and job["arm"] == a == root.name
        and job["queue"] == ("spot" if optimized else "reserved")
        and job["name"] == (f"0390_di_{a}2s" if optimized else f"0390_di_{a}2r")
        and job["dual_training"] is True
        and row["job_state"] in pbs.TERMINAL
        and pbs.nodes_for(row) == 2
        and f.parent == root / "attempts"
        and f.resolve(strict=True) == f
        and sha(f / "stage.pbs") == job["script_sha"]
        and read(f / "submitted.json")["id"] == job["id"]
        and read(f / "intent.json")["job"] == {k: v for k, v in job.items() if k != "id"},
        "Wrong two-node Direct attempt",
    )
    _need(
        not any((f / k).exists() for k in ("worker_error.json", "revoked.json"))
        and all(
            (read(f / f"{k}_{rank}.json") or {}).get("status") != "FAIL"
            for k in ("gpu_node", "cuda_runtime")
            for rank in (0, 1)
        ),
        "Worker or GPU failure, or revoked attempt",
    )
    req = hand._request(root, job, f)
    if req is None and _queued_root(job, row, f, client):
        return "EXTERNAL_ROOT"
    bound = job
    if req:
        _need(dual_training_start(req["start"], a), "Invalid recovery step")
        bound = dict(job, request_sha=sha(f / "request.json"))
    reason = hand.vh.classify(bound, row, req or read(root / "plan.json"))
    events = hand.vh._phases(f)
    errors = [
        e
        for e in events
        if e["event"] in ("ERROR", "FAIL", "FAILED") or e.get("error_type") or e.get("error")
    ]
    if reason == "PASS":
        _need(req and not errors, "Inconsistent completion")
        receipts.verify_pass(req)
        return reason
    _need(
        (optimized and reason == "EXTERNAL_NODE")
        or reason in ("EXTERNAL_ROOT", "EXTERNAL_WALLTIME")
        or reason.startswith(("EXTERNAL_pbs_root_sigterm_", "EXTERNAL_pbs_walltime_")),
        "Unverified or conflicting exit: " + reason,
    )
    result, outcome = read(f / "result.json", {}), read(f / "outcome.json")
    if outcome:
        _need(
            outcome["result_sha"] == (sha(f / "result.json") if result else None)
            and all(sig in (9, 15) for sig in outcome["signals"])
            and outcome["rc"] in (0, 1, 15, -15, -9, 137, 143),
            "Unexpected MPI exit",
        )
    if errors:
        _need(
            req and errors == [events[-1]] and errors[0]["event"] == "ERROR", "Conflicting phase failures"
        )
        err = errors[0]
        kind, message = err["error_type"], err["error"]
        if kind == "RayTaskError(ActorUnavailableError)":
            _rpc_after_kill(job, row, f, req, events, outcome, result, client)
        elif (kind, message) == ("SystemExit", "1"):
            _need(hand.vh.ray_exit_trace(result), "Unverified SystemExit(1)")
        else:
            _need(
                (kind, message) in (("CancelledError", ""), ("SystemExit", "15")),
                "Independent phase failure: " + kind,
            )
    if reason == "EXTERNAL_NODE":
        return reason
    return "EXTERNAL_WALLTIME" if str(row.get("Exit_status")) == "-29" else "EXTERNAL_ROOT"


def terminal(a, job, row, *, client=None):
    """The caller observes the exact job and waits for both writer locks to drain."""
    try:
        return _classify(a, job, row, client)
    except (KeyError, TypeError, IndexError, AttributeError, ValueError, RuntimeError, OSError) as exc:
        return "BLOCKED: " + str(exc)
