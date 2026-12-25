"""Yield a three-node Reserved attempt to the same arm's live SPOT worker.

The caller serializes grants under the campaign controller lock. This module
never grants or edits either queue ledger. A READY result is a recovery boundary,
not permission to skip the successor's normal live checks and writer leases.
"""
import json
from pathlib import Path
import re

from d3_mopd import pbs
from d3_mopd.pbs import active, event, lock, read, sha, stamp, write
from . import receipts, val_handoff as vh
from .val_handoff import check

_LEASES = ("guardian/writer.lock", "writer.lock")


def retirement_path(state_dir, source_job):
    check(pbs.ID.fullmatch(source_job["id"]), "Invalid retirement ID")
    return Path(state_dir) / ("retire_reserved_" + source_job["id"] + ".json")


def _fenced(root, state_dir):
    return (
        vh._fenced(root)
        and not any((p / "STOP").exists() for p in (state_dir, state_dir.parent))
        and read(root.parent / "STOP")
        == dict(replacement=str(state_dir.parent), approval_sha=sha(state_dir.parent / "admission.json"))
    )


def _slot(root, job, queue):
    f = Path(job["folder"])
    if job.get("optimized_dual") or (queue == "reserved" and job.get("revision") ==
            "9a9c31168ad58e4bd2dbb49359c2400bb4d1891a"):
        from . import spot_route
        return spot_route.handoff_slot(root, job, queue)
    script = f / "stage.pbs"
    dual = job.get("dual_training", False)
    if dual:
        from . import dual_gate
        check(dual is True and queue == "reserved" and root.name == "a"
              and job.get("qualification_sha") == dual_gate.require(), "Unqualified dual source")
    check(
        root.name in ("a", "b")
        and root.parent.name == vh.THREE_PREFIX + vh.SOURCE
        and f.parent == root / "attempts"
        and re.fullmatch("[0-9a-f]{32}", f.name)
        and f.resolve(strict=True) == f
        and pbs.ID.fullmatch(job["id"])
        and job["queue"] == queue
        and job["name"] == ("0390_di_a2r" if dual else vh.THREE_NAMES[root.name]["train"] + ("r" if queue == "reserved" else ""))
        and read(f / "submitted.json")["id"] == job["id"]
        and not script.is_symlink()
        and job["script_sha"] == sha(script)
        and read(f / "intent.json")["job"] == {k: v for k, v in job.items() if k != "id"},
        "Unbound " + queue + " attempt",
    )
    return f


def _request(root, job, f):
    optimized = job.get("optimized_dual", False)
    check(type(optimized) is bool and (not optimized or (job["queue"] == "spot"
          and job.get("dual_training") is True)), "Invalid optimized grant")
    grant = read(f / "grant.json")
    owner = read(f / "owner.json")
    if grant is None:
        check(
            not any(
                (f / p).exists()
                for p in (
                    "grant.json",
                    "owner.json",
                    "result.json",
                    "driver_done.json",
                    "outcome.json",
                    "worker_heartbeat.json",
                    "phase_events.jsonl",
                )
            ),
            "Writer evidence without a grant",
        )
        return None
    req = read(f / "request.json")
    check(
        grant["id"] == job["id"]
        and grant["request_sha"] == sha(f / "request.json")
        and grant["start"] == req["start"]
        and 8 <= req["start"] <= 200
        and req["identity"] == read(root / "plan.json")["identity"]
        and req["arm"] == root.name
        and req["plan_sha"] == sha(root / "plan.json")
        and req["root"] == str(root)
        and req["folder"] == str(f)
        and req.get("dual_training", False) is job.get("dual_training", False)
        and req["nodes"] == (2 if job.get("dual_training") else 3)
        and req["stage"] == "train"
        and req["limit"] == 200
        and req["fast_validation"] is True
        and req.get("optimized_dual", False) is optimized
        and req["queue"] == ("spot" if optimized else "reserved")
        and req["job_name"] == job["name"]
        and req["revision"] == job["revision"]
        and (owner is None or (owner["id"] == job["id"] and owner["request_sha"] == grant["request_sha"])),
        "Reserved grant, request or writer mismatch",
    )
    return req


def _standby(root, job):
    f = _slot(root, job, "spot")
    boot, beat = read(f / "boot.json"), read(f / "standby.json")
    return (
        boot
        and beat
        and boot["id"] == job["id"]
        and vh._standby(job)
        and boot["pid"] == beat["pid"]
        and boot["host"] == beat["host"]
        and not any((f / p).exists() for p in ("grant.json", "outcome.json", "result.json"))
    )


def _terminal(job, row, plan, req, intent, checkpoint, result):
    """Only count a user qdel as ours with a matching pre-existing intent."""
    f = Path(job["folder"])
    if req is None:
        reason = vh.classify(job, row, plan)
        if reason.startswith("EXTERNAL_"):
            return reason
        check(
            intent
            and intent["mode"] == "standby"
            and (read(f / "revoked.json") or {}).get("id") == job["id"]
            and reason == "UNCLASSIFIED",
            "Unconfirmed standby exit: " + reason,
        )
        # A queued cancellation may leave no exit status or termination comment.
        # No grant existed and the revoked slot is provably dead.
        return "reserved_standby_withdrawn"
    bound = dict(job, request_sha=sha(f / "request.json"))
    reason = vh.classify(bound, row, req)
    if reason == "PASS":
        receipts.verify_pass(req)
        check(checkpoint == 200, "Missing final save")
        return reason
    captured = vh.ray_exit_trace(result) and result.get("exit_details") == dict(
        schema=vh.EXIT_SCHEMA, type="SystemExit", code=1, ray_terminate_msg=vh.RAY_DRIVER_SIGTERM
    )
    for e in vh._phases(f):
        if e["event"] == "ERROR":
            check(
                (e.get("error_type"), e.get("error"))
                in (("SystemExit", "15"), ("CancelledError", ""), ("SystemExit", "1" if captured else "15"))
                and (reason.startswith("EXTERNAL_") or e["stage"] == "student_generation"),
                "Conflicting Reserved phase failure",
            )
    if reason.startswith("EXTERNAL_"):
        return reason
    check(
        intent
        and intent["mode"] == "writer"
        and intent["phase"] == "student_generation"
        and intent["checkpoint"] == checkpoint
        and (f / "owner.json").is_file(),
        "Unexpected Reserved termination: " + reason,
    )
    comment = " ".join(str(row.get("comment", "")).split())
    check(
        str(row.get("Exit_status")) == "271"
        and re.fullmatch(
            rf"(?:Job run at .+ and )?terminated by {re.escape(pbs.ACCOUNT)}@[A-Za-z0-9_.-]+", comment
        ),
        "Unconfirmed Reserved termination attribution",
    )
    # Ray's own signal handler can surface as SystemExit(15) or as
    # SystemExit(1) with the explicit Ray signal-bridge fingerprint.
    trace = result.get("traceback", "")
    direct = (
        result.get("status") == "FAIL"
        and result.get("error") == "15"
        and result.get("exit_details")
        == dict(schema=vh.EXIT_SCHEMA, type="SystemExit", code=15, ray_terminate_msg=None)
        and trace.count("Traceback (most recent call last):") == 1
        and trace.rstrip().endswith("SystemExit: 15")
        and "in sigterm_handler" in trace
        and "sys.exit(signum)" in trace
    )
    outcome = read(f / "outcome.json")
    check(
        (result.get("status") == "RUNNING" or captured or direct)
        and not (f / "driver_done.json").exists()
        and (
            not outcome
            or (
                outcome["id"] == job["id"]
                and (not outcome.get("result_sha") or outcome["result_sha"] == sha(f / "result.json"))
                and all(s in (15, 9) for s in outcome["signals"])
                and (
                    outcome["rc"] in (-15, -9, 137, 143, 15)
                    or (outcome["rc"] == 1 and (captured or direct))
                )
            )
        ),
        "Unexpected exit during Reserved retirement: " + reason,
    )
    return "retired_for_spot"


def _generation(root, req, checkpoint):
    f = Path(req["folder"])
    # The fast validator has only one generation batch. Always protect it,
    # including scoring, publication, and best-checkpoint selection.
    events = vh._phases(f)
    if not events or (events[-1]["event"], events[-1]["stage"]) != ("START", "student_generation"):
        return None
    progress = vh._progress(root, req, checkpoint)
    if progress and progress["phase"] == "student_generation" and progress["completed"] < 200:
        return progress


def advance(root, client, source_job, successor, state_dir):
    """Poll once. successor=None only reconciles a previous or external exit."""
    job, checkpoint = source_job, 0

    def report(decision, reason, **details):
        reply = dict(decision=decision, reason=reason, checkpoint=checkpoint, **details)
        event(
            state_dir / "priority_handoff.jsonl",
            "PRIORITY_HANDOFF",
            source=job.get("id"),
            successor=(successor or {}).get("id"),
            **reply,
        )
        return reply

    try:
        with lock(state_dir / "retirement.lock"):
            check(state_dir.name == root.name, "Wrong arm controller")
            if not _fenced(root, state_dir):
                return report("WAIT", "controller_not_fenced")
            f = _slot(root, job, "reserved")
            path = retirement_path(state_dir, job)
            intent = read(path)
            row = client.observe(job)
            ended = row["job_state"] in pbs.TERMINAL
            req = _request(root, job, f)
            mode = "writer" if req else "standby"
            binding = dict(
                mode=mode,
                id=job["id"],
                folder=str(f),
                script_sha=job["script_sha"],
                request_sha=sha(f / "request.json") if req else None,
            )
            check(
                (not path.exists() or (intent and all(intent[k] == v for k, v in binding.items())))
                and (not (f / "revoked.json").exists() or (intent and not req)),
                "Reserved retirement intent mismatch",
            )
            leases = [active(root / p) for p in _LEASES]
            if ended and any(leases):
                return report("WAIT", "source_writer_releasing")
            if not ended and (intent or successor is None):
                return report("WAIT", "retirement_pending_terminal" if intent else "awaiting_spot")
            plan = read(root / "plan.json")
            result = read(f / "result.json") or {}
            check(
                not (f / "worker_error.json").exists()
                and all(
                    (read(f / f"{kind}_{i}.json") or {}).get("status") != "FAIL"
                    for i in range(2 if job.get("dual_training") else 3)
                    for kind in ("gpu_node", "cuda_runtime")
                )
                and (not result or result.get("identity") == plan["identity"]),
                "Reserved worker failed or changed identity",
            )
            if not ended:
                if req and (
                    row["job_state"] != "R"
                    or not all(leases)
                    or not (f / "owner.json").exists()
                    or result.get("status") != "RUNNING"
                ):
                    return report("WAIT", "initializing_or_exiting")
                if not req and (any(leases) or row["job_state"] not in ("Q", "H", "R")):
                    return report("WAIT", "standby_not_releasable")
                if req:
                    events = vh._phases(f)
                    check(all(e["event"] != "ERROR" for e in events), "Reserved phase failure")
                    if not events or (events[-1]["stage"], events[-1]["event"]) != (
                        "student_generation",
                        "START",
                    ):
                        return report("WAIT", "waiting_for_safe_generation")
            checkpoint = receipts.latest(root, req or plan)
            check((req["start"] if req else 8) <= checkpoint <= 200, "Invalid recovery checkpoint")
            if ended:
                try:
                    reason = _terminal(job, row, plan, req, intent, checkpoint, result)
                except ValueError:
                    if not (successor and successor.get("optimized_dual") and intent and req
                            and _standby(root, successor) and row["job_state"] == "F"
                            and str(row.get("Exit_status")) == "271"):
                        raise
                    from . import spot_route, dual_retry
                    trace = client.command(["tracejob", "-n", "2", job["id"]])
                    proof = dual_retry._ray._verify(spot_route.legacy().pc, root.name, job,
                                                    successor, f, req, intent, row, trace)
                    event(state_dir / "priority_handoff.jsonl", "RESERVED_RAY_EXIT_VERIFIED",
                          source=job["id"], successor=successor["id"], proof=proof)
                    reason = "retired_for_spot"
                return report("READY", reason, exit_status=row.get("Exit_status"))
            progress = {}
            if req:
                progress = _generation(root, req, checkpoint)
                if not progress:
                    return report("WAIT", "waiting_for_safe_generation")
                if progress["next_save"] - progress["completed"] <= 2:
                    return report("WAIT", "near_checkpoint", **progress)
            check(job["id"] != successor["id"] and job["folder"] != successor["folder"], "Duplicate slot")
            if not _standby(root, successor):
                return report("WAIT", "awaiting_spot_boot")
            # Slow PBS calls first. Recheck all local authorization after them.
            if (
                client.observe(successor)["job_state"] != "R"
                or client.observe(job)["job_state"] != row["job_state"]
            ):
                return report("WAIT", "queue_state_changed")
            with lock(f.parent / "gate.lock"):
                if (
                    not _fenced(root, state_dir)
                    or not _standby(root, successor)
                    or _slot(root, job, "reserved") != f
                    or req != _request(root, job, f)
                    or (f / "worker_error.json").exists()
                    or (f / "revoked.json").exists()
                    or [active(root / p) for p in _LEASES] != leases
                    or (read(f / "result.json") or {}) != result
                    or (
                        req
                        and (
                            not (f / "owner.json").exists()
                            or progress != _generation(root, req, checkpoint)
                        )
                    )
                ):
                    return report("WAIT", "recheck_source_and_standby")
                write(
                    path,
                    dict(
                        **binding, successor=successor["id"], checkpoint=checkpoint, **progress, **stamp()
                    ),
                )
                if not req:
                    write(f / "revoked.json", dict(id=job["id"], **stamp()))
            # Never repeat a potentially successful command after a timeout.
            client.command(["qdel", job["id"]])
            return report("WAIT", "retirement_requested", **progress)
    except (BlockingIOError, json.JSONDecodeError, pbs.Unknown) as exc:
        return report("WAIT", str(exc))
    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
        return report("BLOCKED", str(exc))
