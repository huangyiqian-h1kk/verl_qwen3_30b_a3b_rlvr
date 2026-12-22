"""Retire one original Direct writer when its fast-validation SPOT worker is live."""
from datetime import datetime
import json
from pathlib import Path
import re

from d3_mopd import pbs
from d3_mopd.pbs import active, event, now, read, sha, stamp, write
from d3_verl.control import classify
from d4_mopd.job_exit import RAY_DRIVER_SIGTERM, ray_exit_trace
from d4_mopd.job_exit_v2 import EXIT_SCHEMA
from . import receipts
from .control_worker import THREE_NAMES, THREE_PREFIX

SOURCE = "ad630ae22e6cb498d0465733bd7e5e17e463cfe6"


def check(value, message):
    if not value:
        raise ValueError(message)


def _fresh(beat, seconds):
    return bool(beat and -15 <= (now() - datetime.fromisoformat(beat["utc"])).total_seconds() <= seconds)


def _bound(root, job, new):
    arm = root.name
    f, target = Path(job["folder"]), Path(new["folder"])
    check(arm in ("a", "b") and root.parent.name == THREE_PREFIX + SOURCE
          and f != target and f.parent == target.parent == root / "attempts"
          and f.resolve(strict=True) == f and target.resolve(strict=True) == target
          and job["id"] != new["id"] and all(
              pbs.ID.fullmatch(j["id"]) and j["name"] == THREE_NAMES[arm]["train"] and j["queue"] == "spot"
              and read(Path(j["folder"]) / "submitted.json")["id"] == j["id"] for j in (job, new)),
          "Unbound Direct SPOT pair")
    plan, req = read(root / "plan.json"), read(f / "request.json")
    state, owner = read(root / "guardian/state.json"), read(f / "owner.json")
    old = state["job"]
    check(state["status"] == "OPEN" and state["stage"] == "train" and not state.get("error")
          and state["identity"] == req["identity"] == plan["identity"]
          and state["plan_sha"] == req["plan_sha"] == sha(root / "plan.json")
          and all(old[k] == job[k] for k in ("id", "name", "queue", "folder"))
          and old["id"] == owner["id"] and old["script_sha"] == sha(f / "stage.pbs")
          and old["request_sha"] == owner["request_sha"] == sha(f / "request.json")
          and req["revision"] == SOURCE and req["root"] == str(root) and req["folder"] == str(f)
          and req["arm"] == arm and req["job_name"] == job["name"] and req["queue"] == "spot"
          and req["nodes"] == 3 and req["stage"] == "train" and req["limit"] == 200
          and state["checkpoint"] == req["start"] >= 8, "Original training ownership changed")
    return req


def _fenced(root):
    stop = root.parent / "STOP"
    return (stop.is_file() and not stop.is_symlink() and not (root / "STOP").exists()
            and not any(active(root / "guardian" / name) for name in ("run.lock", "supervisor.lock")))


def _standby(new):
    f = Path(new["folder"])
    beat = read(f / "standby.json")
    return (_fresh(beat, 90) and beat["id"] == new["id"]
            and not any((f / name).exists() for name in (
                "revoked.json", "owner.json", "standby_exit.json", "worker_error.json", "finished")))


def _phases(folder):
    path = folder / "phase_events.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def _progress(root, req, checkpoint):
    folder = Path(req["folder"])
    events = _phases(folder)
    beat, owner = read(folder / "worker_heartbeat.json"), read(folder / "owner.json")
    if (not events or events[-1]["event"] != "START" or
            events[-1]["stage"] not in ("student_generation", "validation_generation")
            or not _fresh(beat, 180) or beat["pid"] != owner["pid"] or beat["host"] != owner["host"]
            or any((folder / p).exists() for p in ("driver_done.json", "outcome.json", "finished"))
            or any(not (d / "mopd_complete.json").is_file()
                   for d in (root / "checkpoints").glob("global_step_*"))):
        return None
    completed = [i for i,e in enumerate(events)
                 if (e["stage"], e["event"]) == ("student_weight_sync", "FINISH")]
    syncs = [events[i]["step"] for i in completed]
    check(syncs and syncs == list(range(req["start"], syncs[-1]+1)), "Missing weight publication")
    step = syncs[-1]
    sync = read(folder / f"sync_{step}.json")
    val = read(root / "validation" / f"step_{step//10*10}.json")
    check(step <= 200 and checkpoint == max(req["start"], step//5*5)
          and sync and sync["status"] == "PASS" and sync["step"] == step and sync["replicas"] == (4 if req.get("dual_training") else 6)
          and sync["identity"] == req["identity"], "Unverified sync or save")
    phase = events[-1]["stage"]
    details = dict(completed=step, next_save=(step//5+1)*5, generation_utc=events[-1]["utc"], phase=phase)
    if phase == "validation_generation":
        # The old trainer publishes the official result only after 128 batches.
        # Never interrupt the final one, score collection or best-model selection.
        batches = sum(e["stage"] == phase and e["event"] == "START" for e in events[completed[-1]+1:])
        if (step != checkpoint or step % 10 or batches >= 128 or val is not None
                or (folder / f"validation_{step}.json").exists()
                or (folder / "validation_generations" / f"{step}.jsonl").exists()
                or (read(root / "best_validation.json") or {}).get("step") == step):
            return None
        return dict(details, pending_validation=step, batch=batches)
    check(val and val["status"] == "PASS" and val["split"] == "validation"
          and val["step"] == step//10*10 and val["arm"] == "direct_" + root.name
          and sync["identity"] == val["identity"] == req["identity"], "Unverified sync, save or validation")
    return details


def _terminal(job, row, req, intent, checkpoint, result):
    """Require both our durable intent and the site's matching termination attribution."""
    job = dict(job, request_sha=sha(Path(job["folder"]) / "request.json"))
    reason = classify(job, row, req)
    if reason.startswith("EXTERNAL_"):
        return reason
    folder = Path(job["folder"])
    comment = " ".join(str(row.get("comment", "")).split())
    check(intent and intent["checkpoint"] == checkpoint and intent["id"] == job["id"]
          and intent["request_sha"] == sha(folder / "request.json")
          and str(row.get("Exit_status")) == "271" and re.fullmatch(
              rf"(?:Job run at .+ and )?terminated by {re.escape(pbs.ACCOUNT)}@[A-Za-z0-9_.-]+", comment),
          "Unconfirmed source retirement: " + reason)
    signal = (ray_exit_trace(result) and result.get("exit_details") ==
              dict(schema=EXIT_SCHEMA, type="SystemExit", code=1, ray_terminate_msg=RAY_DRIVER_SIGTERM))
    outcome = read(folder / "outcome.json")
    check((result.get("status") == "RUNNING" or signal) and not (folder / "driver_done.json").exists()
          and (not outcome or (outcome["id"] == job["id"] and outcome.get("signals") in ([], [15])
               and (outcome["rc"] in (-15, -9, 137, 143, 15) or (outcome["rc"] == 1 and signal)))),
          "Unexpected exit during source retirement: " + reason)
    return "retired_for_fast_validation"


def advance(root: Path, client: pbs.PBS, source_job: dict, successor: dict, state_dir: Path, *, timing=None) -> dict:
    """One poll. After recording intent, never send another qdel, even after a timeout."""
    job, new = source_job, successor
    checkpoint = 0

    def report(decision, reason, **details):
        reply = dict(decision=decision, reason=reason, checkpoint=checkpoint, **details)
        event(state_dir / "handoff.jsonl", "HANDOFF", source=job["id"], successor=new["id"], **reply)
        return reply

    try:
        with pbs.lock(state_dir / "retirement.lock"):
            if not _fenced(root):
                return report("WAIT", "source_controller_not_fenced")
            req = _bound(root, job, new)
            f = Path(job["folder"])
            path = state_dir / ("retire_" + job["id"] + ".json")
            intent = read(path)
            row = client.observe(job)
            locks = [active(root / p) for p in ("guardian/writer.lock", "writer.lock")]
            ended = row["job_state"] in pbs.TERMINAL
            if ended and any(locks):
                return report("WAIT", "source_writer_releasing")
            checkpoint = receipts.latest(root, req)
            check(req["start"] <= checkpoint <= 200, "Invalid recovery checkpoint")
            result = read(f / "result.json") or {}
            if not ended and (intent or row["job_state"] != "R"):
                return report("WAIT", "retirement_pending_terminal" if intent else "source_not_running")
            captured = (ray_exit_trace(result) and result.get("exit_details") == dict(
                schema=EXIT_SCHEMA, type="SystemExit", code=1, ray_terminate_msg=RAY_DRIVER_SIGTERM))
            check(result.get("identity") == req["identity"] and not (f / "worker_error.json").exists()
                  and all((read(f / f"{kind}_{i}.json") or {}).get("status") != "FAIL"
                          for i in range(3) for kind in ("cuda_runtime", "gpu_node"))
                  and all(e["event"] != "ERROR" or
                          (ended and e["stage"] in ("student_generation", "validation_generation")
                           and (e.get("error_type"), e.get("error")) in
                           (("SystemExit", "15"), ("CancelledError", ""), ("SystemExit", "1" if captured else "15")))
                          for e in _phases(f)),
                  "Source worker or training failure")
            if ended:
                reason = _terminal(job, row, req, intent, checkpoint, result)
                return report("READY", reason, exit_status=row.get("Exit_status"))
            if not all(locks) or result.get("status") != "RUNNING":
                return report("WAIT", "source_not_running")
            progress = _progress(root, req, checkpoint)
            if progress is None:
                return report("WAIT", "waiting_for_safe_generation")
            if progress["next_save"] - progress["completed"] <= 2:
                return report("WAIT", "near_checkpoint", **progress)
            if timing and "batch" in progress and "new_seconds" in timing:
                # Keep a validation that should finish before a fresh replay.
                remaining = (129 - progress["batch"]) * timing["old_seconds"] / 128
                if remaining <= timing["new_seconds"]:
                    return report("WAIT", "near_validation_completion", **progress)
            # All slow observations precede the final phase check.
            if (client.observe(new)["job_state"] != "R" or client.observe(job)["job_state"] != "R"
                    or not _fenced(root) or req != _bound(root, job, new)
                    or not _standby(new) or not all(active(root / p) for p in ("guardian/writer.lock", "writer.lock"))
                    or read(f / "result.json") != result or progress != _progress(root, req, checkpoint)):
                return report("WAIT", "recheck_source_and_standby")
            write(path, dict(id=job["id"], request_sha=sha(f / "request.json"), successor=new["id"],
                             checkpoint=checkpoint, **progress, **stamp()))
            client.command(["qdel", job["id"]])
            return report("WAIT", "retirement_requested", **progress)
    except (BlockingIOError, json.JSONDecodeError, pbs.Unknown) as exc:
        return report("WAIT", str(exc))
    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
        return report("BLOCKED", str(exc))
