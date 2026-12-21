"""One three-node SPOT successor per arm with late checkpoint binding.

New control files live under the release-specific fast_validation_... campaign.
Only attempt files, normal training outputs and writer leases use the original
data directories. The original plan, history and all old requests stay intact.
"""
import argparse
from datetime import datetime
import math
import os
from pathlib import Path
import pwd
import re
import shlex
import socket
import subprocess
import sys
import time
import uuid

from d3_mopd import pbs
from d3_mopd.pbs import active, check, event, lock, now, read, sha, stamp, write
from d3_mopd.guardian import wall_hours
from d3_verl.control import classify, peer_usage
from . import control_worker as cw, receipts, val_execution, val_handoff

SOURCE = val_handoff.SOURCE
RACE = "b2af19b51ecdb49d7ced6fe5851f5ca2ec69991c"
REPLAY = "e0f3d6c9847e43a5a94235a6b98ff66e252c0b7e"
JOB = "3263569.pbs1"
OLD = {"a": "3259601.pbs1", "b": "3259783.pbs1"}


def paths():
    home = cw.RELEASE.parents[1]
    return (
        home / "campaigns" / ("fast_validation_" + cw.RELEASE.name),
        home / "campaigns" / (cw.THREE_PREFIX + SOURCE),
        home / "campaigns" / ("direct_three_spot_race_" + RACE),
        home / "diagnostics/val1024_a10_20261221_r3/replay/attempts/e0f3d6c9_spot",
    )


def fresh(row, age):
    return bool(row and -30 <= (now() - datetime.fromisoformat(row["utc"])).total_seconds() <= age)


def allowed(arm):
    base, old, _, _ = paths()
    return arm in OLD and not any((p / "STOP").exists() for p in [base, base / arm, old / arm])


def admission(measured_sha):
    # This hash is supplied *after* reviewing the paired results. PASS alone
    # cannot decide whether the observed validation deltas are acceptable.
    base, old, _, f = paths()
    pair, result = read(f / "paired.json"), read(f / "result.json")
    check(
        result
        and result["status"] == "PASS"
        and result["revision"] == REPLAY
        and result["step"] == 10
        and result["optimizer_steps"] == result["scheduler_steps"] == 0
        and sha(f / "paired.json") == result["paired_sha"] == measured_sha
        and pair["job"] == JOB
        and pair["original_job"] == OLD["a"]
        and pair["n"] == 1024
        and pair["step"] == 10
        and pair["order_equal"]
        and pair["overall"]["score_changed_same_output"] == 0
        and math.isfinite(pair["speedup"])
        and pair["speedup"] > 1
        and (read(f / "outcome.json") or {}).get("rc") == 0,
        "Replay not verified or not faster",
    )
    return dict(
        revision=cw.RELEASE.name,
        paired_sha=measured_sha,
        replay_job=JOB,
        executions={a: sha(base / a / "execution.json") for a in OLD},
        plan_sha={a: sha(old / a / "plan.json") for a in OLD},
    )


def approved(arm):
    base, old, _, _ = paths()
    record = read(base / "admission.json")
    check(
        allowed(arm)
        and record
        and record["proof"] == admission(record["proof"]["paired_sha"])
        and base.resolve(strict=True) == base
        and old.resolve(strict=True) == old,
        "Missing, stopped or changed production admission",
    )
    return record


def arm_job(arm):
    base, old, _, _ = paths()
    root = old / arm
    state = read(root / "guardian/state.json")
    job = state["job"]
    check(
        job["id"] == OLD[arm]
        and job["name"] == cw.THREE_NAMES[arm]["train"]
        and job["queue"] == "spot"
        and Path(job["folder"]).parent == root / "attempts"
        and state["plan_sha"] == sha(root / "plan.json")
        and state["status"] == "OPEN"
        and state["stage"] == "train"
        and {"qualify4", "qualify8"} <= set(state["passed"]),
        "Original arm changed; reconcile before migration",
    )
    return {key: job[key] for key in ("id", "folder", "queue", "name", "script_sha", "request_sha")}


def approve(digest, client):
    base, old, race, f = paths()
    check(
        not (base / "admission.json").exists() and not any((x / "STOP").exists() for x in (old, race)),
        "Stopped campaign or already approved",
    )
    proof = admission(digest)
    row = client.observe(read(f / "owner.json"))
    check(row["job_state"] in pbs.TERMINAL and str(row.get("Exit_status")) == "0", "Replay PBS not complete")
    jobs = {}
    for a in OLD:
        root = old / a
        check(allowed(a), "STOP set")
        j = arm_job(a)
        check(
            client.observe(j)["job_state"] == "R"
            and active(root / "guardian/writer.lock")
            and active(root / "writer.lock"),
            "Original writer not live",
        )
        step = receipts.latest(root, read(root / "plan.json"))
        trial = val_execution.request(base / a, root / "attempts" / uuid.uuid4().hex, step)
        check(trial["fast_validation"] and cw.allocation(trial) == (3, 24), "Missing live fast configuration")
        jobs[a] = j
    write(base / "admission.json", dict(proof=proof, original=jobs, **stamp()))


def fence(accepted):
    """Stop legacy resubmission only after a successor is alive. No arm STOP."""
    base, old, race, _ = paths()
    token = dict(replacement=str(base), approval_sha=sha(base / "admission.json"))
    for arm in OLD:
        prior = read(race / arm / "guardian/state.json")
        check(
            prior.get("legacy_won")
            and not prior.get("slots")
            and not prior.get("job")
            and not active(race / arm / "writer.lock")
            and not active(race / arm / "guardian/writer.lock"),
            "Queue race has another writer or slot",
        )
        check(arm_job(arm) == accepted["original"][arm], "Original controller changed")
    for c in (race, old):
        path = c / "STOP"
        if not path.exists():
            write(path, token)
            event(base / "actions.jsonl", "PAUSE_SUBMISSIONS", campaign=str(c), proof=token)
        check(read(path) == token, "Unrecognized STOP")
    return not any(
        active(c / lockname)
        for c in (race, old)
        for lockname in (
            "campaign.lock",
            "a/guardian/run.lock",
            "a/guardian/supervisor.lock",
            "b/guardian/run.lock",
            "b/guardian/supervisor.lock",
        )
    )


def slot(execution, folder):
    base, old, _, _ = paths()
    arm = execution.name
    check(
        arm in OLD
        and execution == base / arm
        and folder.parent == old / arm / "attempts"
        and re.fullmatch(r"[0-9a-f]{32}", folder.name)
        and folder.resolve() == folder,
        "Invalid SPOT attempt location",
    )
    return dict(
        name=cw.THREE_NAMES[arm]["train"],
        queue="spot",
        arm=arm,
        folder=str(folder),
        execution=str(execution),
        revision=cw.RELEASE.name,
        approval_sha=sha(base / "admission.json"),
        execution_sha=sha(execution / "execution.json"),
    )


def render(info):
    folder = Path(info["folder"])
    cmd = [
        sys.executable,
        "-B",
        "-E",
        "-s",
        "-u",
        "-m",
        "direct_verl.val_continue",
        "worker",
        "--attempt",
        str(folder),
    ]
    return "\n".join(
        [
            "#!/bin/bash",
            "#PBS -P " + pbs.PROJECT,
            "#PBS -q " + pbs.QUEUES["spot"],
            "#PBS -l select=3",
            "#PBS -l walltime=24:00:00",
            "#PBS -N " + info["name"],
            "#PBS -r n",
            "#PBS -c n",
            "#PBS -j oe",
            "#PBS -k oe",
            "set -euo pipefail",
            "umask 077",
            "exec > >(tee -a " + shlex.quote(str(folder / "pbs.log")) + ") 2>&1",
            "if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi",
            "module load gcc/13.2.0 hpcx/2.20",
            "cd " + shlex.quote(str(cw.RELEASE)),
            "exec " + shlex.join(cmd),
            "",
        ]
    )


def verify_grant(req):
    base, old, _, _ = paths()
    arm = req["arm"]
    approved(arm)
    folder = Path(req["folder"])
    job = read(folder / "intent.json")["job"]
    grant = read(folder / "grant.json")
    info = slot(base / arm, folder)
    check(
        job == dict(info, script_sha=sha(folder / "stage.pbs"))
        and grant["id"] == os.environ["PBS_JOBID"] == read(folder / "submitted.json")["id"]
        and grant["request_sha"] == sha(folder / "request.json")
        and grant["start"] == req["start"]
        and grant["approval_sha"] == info["approval_sha"]
        and req["root"] == str(old / arm)
        and req["fast_validation"]
        and read(old / "STOP")["replacement"] == str(base),
        "No bound grant",
    )


def worker(folder, client):
    base, old, _, _ = paths()
    arm = folder.parent.parent.name
    root, execution = old / arm, base / arm
    info = slot(execution, folder)
    jid = os.environ["PBS_JOBID"]
    approved(arm)
    hosts = list(dict.fromkeys(Path(os.environ["PBS_NODEFILE"]).read_text().split()))
    physical = {h.split(".")[0] for h in hosts}
    check(
        len(hosts) == len(physical) == 3
        and socket.gethostname().split(".")[0] in physical
        and pwd.getpwuid(os.getuid()).pw_name == pbs.ACCOUNT
        and os.environ["PBS_JOBNAME"] == info["name"]
        and os.environ["PBS_QUEUE"] == pbs.QUEUES["spot"]
        and pbs.ID.fullmatch(jid)
        and (folder / "stage.pbs").read_text() == render(info)
        and read(folder / "intent.json")["job"] == dict(info, script_sha=sha(folder / "stage.pbs")),
        "Invalid successor slot",
    )
    write(folder / "boot.json", dict(id=jid, **cw.process()))
    write(folder / "hosts", "".join(h + "\n" for h in hosts))
    write(folder / "python.txt", sys.executable + "\n")
    started = time.monotonic()
    while True:
        beat = read(base / "heartbeat.json")
        state = read(execution / "state.json") or {}
        contact = read(folder / "standby_ack.json")
        if (
            not allowed(arm)
            or state.get("status") == "BLOCKED"
            or (not fresh(contact, 420) and time.monotonic() - started > 420)
            or (not fresh(beat, 420) and time.monotonic() - started > 420)
        ):
            write(folder / "standby_exit.json", dict(id=jid, **cw.process()))
            return 2
        write(folder / "standby.json", dict(id=jid, **cw.process()))
        if (folder / "grant.json").is_file():
            break
        time.sleep(4)
    with lock(root / "guardian/writer.lock", wait=True) as lease:
        state = read(execution / "state.json")
        req = read(folder / "request.json")
        verify_grant(req)
        val_execution.verify_request(req)
        check(
            cw.allocation(req) == (3, 24)
            and not active(root / "writer.lock")
            and receipts.latest(root, req) == req["start"]
            and state["job"]["id"] == jid,
            "Unsafe restore",
        )
        write(folder / "owner.json", dict(id=jid, request_sha=sha(folder / "request.json"), **cw.process()))
        return cw.run_mpi(folder, req, lease, client)


SAVE_SLOT = 500_000_000_000


def incremental_storage(arm):
    """Account for in-place saves, never credit a shared or uncommitted checkpoint."""
    from d4_mopd import checkpoints

    plan = read(arm / "plan.json")
    fallback = plan["reserve_bytes"]
    journal = read(arm / "retention.json")
    if not journal or (arm / "receipt.json").exists():
        return fallback
    label = "direct_" + arm.name
    steps = journal["retained_steps"]
    identity = plan["identity"]
    if not (
        journal["status"] == "PASS"
        and journal["identity"] == identity
        and journal["arm"] == label
        and journal["keep_recent"] == 2
        and journal["final_step"] == 200
        and steps == sorted(set(steps))
        and 2 <= len(steps) <= 3
        and read(Path(plan["manifest"]))["spec"]["checkpoint_keep_recent"] == 2
    ):
        return fallback
    ckpts = arm / "checkpoints"
    dirs = {ckpts / f"global_step_{i}" for i in steps}
    if ckpts.is_symlink() or set(ckpts.glob("global_step_*")) != dirs:
        return fallback
    for step in steps:
        folder = ckpts / f"global_step_{step}"
        if folder.is_symlink():
            return fallback
        receipts.boundary(arm, plan, step)
        checkpoints.evaluation_reference(ckpts, identity, label, step, plan["sampler_identity"])
        used = 0
        for path in folder.rglob("*"):
            if path.is_symlink():
                return fallback
            if path.is_file():
                st = path.stat()
                if st.st_nlink != 1:
                    return fallback
                used += st.st_blocks * 512
        if not 420_000_000_000 <= used < SAVE_SLOT:
            return fallback
    # At most two recent states, the validation best, and a new save being written.
    return (4 - len(steps)) * SAVE_SLOT


def storage_budget(root, client, reserve):
    roots = [root.parent / a for a in OLD]

    def snapshot():
        return [
            (read(r / "retention.json"), sorted((r / "checkpoints").glob("global_step_*"))) for r in roots
        ]

    before = snapshot()
    extra = sum(incremental_storage(r) for r in roots)
    free = client.storage()["headroom"]
    check(before == snapshot(), "Retention changed during quota check")
    # The worker's original startup floor is an independent free-space test.
    # It is not additional data written by a second copy of the same arm.
    floor = max(read(r / "plan.json")["reserve_bytes"] for r in roots)
    return dict(
        headroom=free,
        needed=max(floor, reserve + extra),
        incremental=extra,
        peer=reserve,
        startup_floor=floor,
    )


def budget(root, p, live, reserve):
    """show_point already includes R job reservations. Budget unstarted tickets once."""
    used, group = p.points()
    pending = sum(
        (
            wall_hours(v) * pbs.nodes_for(v) * pbs.RATE
            for v in live.values()
            if v["queue"] == pbs.QUEUES["spot"] and v["job_state"] not in ("R", "E", "S", "F", "C")
        ),
        0,
    )
    cost = 3 * 24 * pbs.RATE
    disk = storage_budget(root, p, reserve)
    return dict(
        used=str(used),
        group=str(group),
        pending=str(pending),
        ceiling=str(cost),
        **disk,
        allowed=(disk["headroom"] >= disk["needed"] and min(pbs.POINT_LIMIT - used, group) >= pending + cost),
    )


def submit(execution, state, client):
    arm = execution.name
    root = paths()[1] / arm
    peer = Path(read(root / "plan.json")["peer_root"]) / "guardian"
    check((peer / "controller.lock").is_file(), "Shared admission lock missing")
    if not state.get("folder"):
        state["folder"] = str(root / "attempts" / uuid.uuid4().hex)
        write(execution / "state.json", state)
    folder = Path(state["folder"])
    info = slot(execution, folder)
    if not (folder / "intent.json").exists():
        write(folder / "stage.pbs", render(info))
    check((folder / "stage.pbs").read_text() == render(info), "Changed SPOT script")
    job = dict(info, script_sha=sha(folder / "stage.pbs"))
    with lock(peer / "controller.lock"):
        if (folder / "intent.json").exists():
            check((read(folder / "intent.json") or {}).get("job") == job, "Inconsistent submission")
            if (folder / "rejected.json").is_file():
                return dict(state, status="BLOCKED", reason="SPOT submission rejected")
            jid = client.reconcile(job)
        else:
            live = client.live()
            reserve, missing = peer_usage(peer, live)
            if missing:
                return dict(state, waiting="peer observation incomplete")
            allowance = budget(root, client, live, reserve)
            write(folder / "budget.json", dict(allowance, **stamp()))
            if not allowance["allowed"]:
                return dict(state, waiting="points or storage")
            if not client.ready("spot"):
                return dict(state, waiting="SPOT queue stopped")
            check(
                not any(
                    r.get("Job_Name") == info["name"]
                    and k != OLD[arm]
                    and r.get("job_state") not in pbs.TERMINAL
                    for k, r in live.items()
                ),
                "Another SPOT candidate is active",
            )
            if not state.get("retired"):
                check(arm_job(arm) == approved(arm)["original"][arm], "Prior job changed")
            try:
                jid = client.submit(job, continuation=lambda j: allowed(arm) and j == job)
            except pbs.Rejected as e:
                return dict(state, status="BLOCKED", reason="SPOT submission rejected: " + str(e))
        return dict(
            status="STANDBY",
            folder=str(folder),
            job=dict(job, id=jid),
            retired=state.get("retired"),
            last=state.get("last"),
            consecutive=state.get("consecutive", 0),
        )


def issue(execution, state, ready, client):
    job = state["job"]
    arm = execution.name
    base, old, _, _ = paths()
    root, folder = old / arm, Path(job["folder"])
    stop = read(old / "STOP")
    check(
        stop and stop["replacement"] == str(base) and stop["approval_sha"] == job["approval_sha"],
        "Missing source fence",
    )
    with lock(root / "guardian/writer.lock"), lock(root / "writer.lock"):
        plan = read(root / "plan.json")
        step = receipts.latest(root, plan)
        check(step == ready["checkpoint"] and 8 <= step <= 200, "Checkpoint changed after retirement")
        req = val_execution.request(execution, folder, step)
        val_execution.verify_request(req)
        check(
            req["identity"] == plan["identity"]
            and cw.allocation(req) == (3, 24)
            and req["job_name"] == job["name"]
            and job["script_sha"] == sha(folder / "stage.pbs")
            and read(folder / "submitted.json")["id"] == job["id"],
            "Unbound release",
        )
        check(
            not (folder / "owner.json").exists() and not (folder / "grant.json").exists(), "Duplicate grant"
        )
        if (folder / "request.json").exists():
            check(read(folder / "request.json") == req, "Partial grant drift")
        else:
            write(folder / "request.json", req)
        observed = client.observe(job)
        if (
            observed["job_state"] != "R"
            or not val_handoff._standby(job)
            or not allowed(arm)
            or (folder / "worker_error.json").exists()
        ):
            return dict(state, waiting="recheck successor")
        grant = dict(
            id=job["id"],
            request_sha=sha(folder / "request.json"),
            start=step,
            approval_sha=job["approval_sha"],
            boundary=ready,
            **stamp(),
        )
        write(folder / "grant.json", grant)
        return dict(state, status="GRANTED", start=step, retired=state.get("retired") or ready)


def complete(execution, state, client, row):
    job = state["job"]
    root, folder = paths()[1] / execution.name, Path(job["folder"])
    if active(root / "writer.lock") or active(root / "guardian/writer.lock"):
        if state.get("retired") or (folder / "grant.json").is_file():
            return dict(state, waiting="release writer locks")
    grant = read(folder / "grant.json")
    if not grant:
        # Source may still be active. Preserve any earlier retirement intent and
        # previous recovery point. No new progress belongs to this allocation.
        reason = "standby ended before grant"
        if not any(
            (folder / name).exists()
            for name in (
                "owner.json",
                "worker_error.json",
                "outcome.json",
                "standby_exit.json",
                "result.json",
                "driver_done.json",
            )
        ):
            reason = classify(job, row, read(root / "plan.json"))
        terminal = dict(
            id=job["id"],
            arm=execution.name,
            reason=reason,
            exit_status=row.get("Exit_status"),
            granted=False,
            **stamp(),
        )
        write(folder / "terminal.json", terminal)
        count = state.get("consecutive", 0) + 1
        if reason.startswith("EXTERNAL_") and count < 4:
            return dict(
                status="PENDING",
                last=state.get("last"),
                retired=state.get("retired"),
                standby_exit=terminal,
                consecutive=count,
            )
        return dict(state, status="BLOCKED", reason=reason, exit_status=row.get("Exit_status"))
    req = read(folder / "request.json")
    check(
        grant["id"] == job["id"] and grant["request_sha"] == sha(folder / "request.json"), "Changed request"
    )
    val_execution.verify_request(req)
    reason = classify(dict(job, request_sha=grant["request_sha"]), row, req)
    if any(
        (read(folder / f"{name}_2.json") or {}).get("status") == "FAIL"
        for name in ("gpu_node", "cuda_runtime")
    ):
        reason = "GPU_PREFLIGHT_FAILURE"
    step = receipts.latest(root, req)
    check(step >= req["start"], "Checkpoint rolled back")
    record = dict(
        id=job["id"],
        arm=execution.name,
        reason=reason,
        start=req["start"],
        checkpoint=step,
        exit_status=row.get("Exit_status"),
        walltime=(row.get("resources_used") or {}).get("walltime"),
        request_sha=grant["request_sha"],
        **stamp(),
    )
    if reason == "PASS":
        receipts.verify_pass(req)
        check(step == 200, "Missing final checkpoint")
        write(folder / "terminal.json", record)
        return dict(state, status="DONE", last=record)
    write(folder / "terminal.json", record)
    retries = 0 if step > req["start"] else state.get("consecutive", 0) + 1
    if reason.startswith("EXTERNAL_") and retries < 4:
        return dict(
            status="PENDING",
            last=record,
            retired=state.get("retired") or grant["boundary"],
            consecutive=retries,
        )
    return dict(state, status="BLOCKED", last=record, reason=reason)


def tick(execution, client):
    base, old, race, _ = paths()
    a = execution.name
    state = read(execution / "state.json") or dict(status="PENDING")
    if state.get("status") in ("DONE", "BLOCKED") or not allowed(a):
        return state
    accepted = approved(a)
    if not state.get("job"):
        return submit(execution, state, client)
    job = state["job"]
    folder = Path(job["folder"])
    info = slot(execution, folder)
    check(
        job == dict(info, script_sha=sha(folder / "stage.pbs"), id=job["id"])
        and (folder / "stage.pbs").read_text() == render(info)
        and read(folder / "submitted.json")["id"] == job["id"],
        "Standby identity drift",
    )
    row = client.observe(job)
    if row["job_state"] in pbs.TERMINAL:
        return complete(execution, state, client, row)
    if row["job_state"] != "R":
        return dict(state, pbs=row["job_state"])
    grant = read(folder / "grant.json")
    if grant:
        updates = [int(x.stem.split("_")[-1]) for x in folder.glob("update_*.json")]
        status = "TRAINING" if (folder / "resume.json").exists() else "GRANTED"
        return dict(
            state,
            status=status,
            pbs="R",
            start=grant["start"],
            retired=state.get("retired") or grant["boundary"],
            update=max(updates, default=None),
        )
    if not val_handoff._standby(job):
        return dict(state, pbs="R", waiting="standby boot")
    peer = Path(read(old / a / "plan.json")["peer_root"]) / "guardian"
    with lock(peer / "controller.lock"):
        reserve, missing = peer_usage(peer, client.live())
        check(not missing, "Incomplete shared quota observation")
        disk = storage_budget(old / a, client, reserve)
        write(folder / "standby_storage.json", dict(disk, **stamp()))
    if disk["headroom"] < disk["startup_floor"]:
        return dict(state, status="BLOCKED", reason="storage reserve lost while queued")
    if disk["headroom"] < disk["needed"]:
        # Do not interrupt an in-flight save while retention is changing.
        return dict(state, pbs="R", waiting="fresh rolling storage check")
    drained = fence(accepted)
    write(folder / "standby_ack.json", dict(id=job["id"], **stamp()))
    if not drained:
        return dict(state, pbs="R", waiting="legacy controllers draining")
    if not state.get("retired"):
        ready = val_handoff.advance(
            old / a, client, accepted["original"][a], job, execution, timing=read(paths()[3] / "paired.json")
        )
        if ready["decision"] == "BLOCKED":
            return dict(state, status="BLOCKED", reason=ready["reason"])
        if ready["decision"] != "READY":
            return dict(state, waiting=ready)
    else:
        ready = dict(decision="READY", checkpoint=state["last"]["checkpoint"], reason="external retry")
    return issue(execution, state, ready, client)


def watch():
    base = paths()[0]
    client = pbs.PBS(base / "commands.jsonl")
    with lock(base / "watch.lock"):
        while not (base / "STOP").exists():
            status = {}
            for arm in OLD:
                ex = base / arm
                try:
                    state = tick(ex, client)
                    write(ex / "state.json", state)
                    status[arm] = state
                except Exception as e:
                    event(base / "actions.jsonl", "OBSERVATION_ERROR", arm=arm, error=repr(e))
                    status[arm] = dict(status="OBSERVATION_ERROR", error=repr(e))
                write(base / "heartbeat.json", dict(arms=status, **cw.process()))
            if all(s["status"] in ("DONE", "BLOCKED") for s in status.values()):
                return
            time.sleep(
                12 if any(v["status"] == "STANDBY" and v.get("pbs") != "Q" for v in status.values()) else 36
            )


def supervise():
    base = paths()[0]
    with lock(base / "supervisor.lock"):
        while not (base / "STOP").exists():
            if not active(base / "watch.lock"):
                args = [sys.executable, "-B", "-E", "-s", "-u", "-m", "direct_verl.val_continue", "watch"]
                event(base / "actions.jsonl", "START_WATCH", argv=args)
                with (base / "watch.log").open("ab") as log:
                    proc = subprocess.Popen(args, stdout=log, stderr=log, cwd=cw.RELEASE)
                    while proc.poll() is None:
                        write(base / "supervisor.json", dict(child=proc.pid, **cw.process()))
                        time.sleep(16)
                event(base / "actions.jsonl", "WATCH_EXIT", returncode=proc.returncode)
                if proc.returncode == 0:
                    return
            time.sleep(30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("approve", "watch", "supervise", "worker"))
    parser.add_argument("--attempt", type=Path)
    parser.add_argument("--reviewed-pair-sha")
    args = parser.parse_args()
    base = paths()[0]
    if args.action == "approve":
        check(args.reviewed_pair_sha, "Provide reviewed measurements hash")
        with lock(base / "approve.lock"):
            approve(args.reviewed_pair_sha, pbs.PBS(base / "commands.jsonl"))
    elif args.action == "supervise":
        supervise()
    elif args.action == "watch":
        watch()
    else:
        folder = args.attempt.resolve(strict=True)
        try:
            worker_rc = worker(folder, pbs.PBS(folder / "commands.jsonl"))
        except Exception as e:
            write(folder / "worker_error.json", dict(error=repr(e), **cw.process()))
            raise
        raise SystemExit(worker_rc)


if __name__ == "__main__":
    main()
