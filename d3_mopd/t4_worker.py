"""Qualify T4 on a private checkpoint, then reuse the allocation for formal work.

The outer guardian worker keeps the challenger lease and storage monitor. Only
an explicit controller grant plus the ordinary arm lease permits a canonical
training launch. The login controller can verify the trial without GPU imports.
"""
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from . import checkpoint as ck, guardian, pbs, t4_snapshot
from .curriculum import digest
from .pbs import check, event, lock, now, read, sha, stamp, write


def _request(folder):
    req = read(folder / "request.json")
    spec, job = req["spec"], req["job"]
    owner = read(folder / "owner.json")
    task = spec["task"]
    root = Path(spec["root"])
    check(task in guardian.FORMAL and spec["nodes"] == 2 and job.get("challenge")
          and job["folder"] == str(folder) and folder.parent.parent == root / "pairs" / task
          and owner["task"] == task and owner["registration"] == req["registration"]
          and owner["folder"] == str(folder) and owner["queue"] == job["queue"]
          and owner["id"] == read(folder / "submitted.json")["id"]
          and pbs.queue_allowed(spec, job["queue"]),
          "T4 request or owner mismatch")
    return req, owner, root


def _token(owner):
    return {key: owner[key] for key in ("id", "registration", "generation")}


def _matches(record, **expected):
    return record and all(record.get(k) == v for k, v in expected.items())


def _updates(trial, i, r):
    files = trial / "optimizer"
    check(len(list(files.glob("*.json"))) == 8*r, "unexpected number of optimizer updates")
    for step in range(r):
        for rank in range(8):
            rec = read(files / f"{i:04d}-{step}-{rank}.json")
            check(_matches(rec, rollout=i, step=step, rank=rank, size=2048)
                  and math.isfinite(rec["grad_norm"]), "incomplete T4 rank updates")
    sync = []
    with (trial / "runtime.jsonl").open() as stream:
        for line in stream:
            item = json.loads(line)
            if item["event"] == "SYNCHRONIZED":
                sync.append((item["completed"], list(map(str, item["versions"]))))
    check(sync == [(i, ["1"]*4), (i+1, ["2"]*4)], "incomplete T4 engine synchronization")


def _evidence(folder):
    req, owner, root = _request(folder)
    spec = req["spec"]
    task = spec["task"]
    trial = folder / "trial"
    shadow = trial / "shadow"
    formal = root / "runs" / task
    check(trial.resolve() == trial and shadow.resolve() == shadow
          and read(trial / "request.json") == req and read(trial / "owner.json") == owner
          and len(set((trial / "hosts").read_text().split())) == 2
          and (trial / "hosts").read_bytes() == (folder / "hosts").read_bytes(),
          "wrong T4 trial or allocation")
    r = int(task[1])
    identity = digest(read(formal / "recipe.json"))
    check(identity == read(root / "guardian/adoptions" / (task + ".json"))["identity"]
          == digest(read(shadow / "recipe.json")), "T4 recipe mismatch")
    base = shadow / "checkpoints"
    with lock(base / ".d3.lock", wait=True):
        data = ck._ledger(base, identity, r)
        original = data["t4_snapshot"]["original"]
        parent = original["checkpoint_identity"]
        check(len(data["commits"]) == 2 and not data["retired"]
              and data["active"] == owner["generation"], "unexpected T4 trial commits")
        t4_snapshot._descends(base, data, parent)
        pin, proof = [ck._verify(base, data, e) for e in data["commits"]]
    history = ck._ledger(formal / "checkpoints", identity, r)
    check(any(e["digest"] == digest(original) for e in history["commits"] + history["retired"]),
          "trial was not pinned to this formal run")
    i = original["next_rollout_id"]
    n = i+1
    final = proof["checkpoint_identity"]
    check(2 <= i < 199 and pin["next_rollout_id"] == i and proof["next_rollout_id"] == n,
          "wrong trial boundary")
    binding = dict(task=task, job=owner["id"], generation=owner["generation"], layout="T4",
                   identity=identity, responses=r, release=Path(spec["release"]).name)
    check(_matches(read(trial / "plan.json"), **binding, arm=task, start=i, limit=n,
                   run=str(shadow), load=pin["load"], checkpoint_identity=pin["checkpoint_identity"])
          and _matches(read(trial / "resume.json"), status="PASS", checkpoint=pin["checkpoint_identity"],
                       first_rollout=n, completed_rollouts=i, optimizer_updates=i*r),
          "T4 resume proof mismatch")
    result = read(trial / "result.json")
    check(_matches(result, **binding, status="PASS", start_rollout=i, completed_rollouts=n,
                   optimizer_updates=n*r, checkpoint_identity=final)
          and result["synchronized"] is True
          and _matches(read(trial / f"rollout_{n:04d}.json"), rollout=n, saved=True)
          and (trial / "ray_finished").read_text().strip() == "0"
          and _matches(read(folder / "trial_exit.json"), **_token(owner), rc=0,
                       result_sha=sha(trial / "result.json")), "incomplete T4 trial")
    _updates(trial, i, r)
    return dict(**binding, id=owner["id"], registration=owner["registration"], status="PASS",
                start=i, parent=parent, pinned=pin["checkpoint_identity"], checkpoint_identity=final,
                completed_rollouts=n, optimizer_updates=n*r)


def verify(folder):
    """Return only a published receipt with independent matching durable evidence."""
    folder = Path(folder)
    receipt = read(folder / "trial_pass.json")
    check(_matches(receipt, **_evidence(folder)), "unverified T4 trial")
    return receipt


def _payload(folder, spec, *, lease=None):
    phase = "formal" if lease else "trial"
    target = folder if lease else folder / "trial"
    argv = ["/bin/bash", spec["payload"]]
    env = dict(os.environ, D3_ATTEMPT=str(target))
    if lease and (folder / "trial_pass.json").exists():
        # node.sh creates d3tmp on BOTH hosts and binds it to the container
        # /tmp. Nest the next d3tmp so old Ray addresses/sockets cannot leak.
        env["PBS_LOCALDIR"] = str(Path(env["PBS_LOCALDIR"]) / "d3tmp")
    check(sha(spec["payload"]) == spec["payload_sha"], "T4 payload changed")
    audit = folder / "commands.jsonl"
    info = dict(phase=phase, argv=argv, attempt=str(target), localdir=env["PBS_LOCALDIR"])
    event(audit, "T4_START", **info)
    try:
        proc = subprocess.run(argv, env=env, pass_fds=(lease.fileno(),) if lease else ())
    except Exception as exc:
        event(audit, "T4_ERROR", **info, error=str(exc))
        raise
    event(audit, "T4_END", **info, rc=proc.returncode)
    return proc.returncode


def _trial(folder, req, owner, root):
    trial = folder / "trial"
    trial.mkdir()
    for name in ("owner.json", "request.json", "hosts"):
        write(trial / name, (folder / name).read_text())
    for name in ("storage.json", "storage_start.json"):
        (trial / name).symlink_to(folder / name)
    task = owner["task"]
    adoption = read(root / "guardian/adoptions" / (task + ".json"))
    t4_snapshot.create_snapshot(root / "runs" / task, trial / "shadow",
                                identity=adoption["identity"], responses=int(task[1]))
    rc = _payload(folder, req["spec"])
    write(folder / "trial_exit.json", dict(**_token(owner), rc=rc, **stamp(),
          result_sha=sha(trial / "result.json") if (trial / "result.json").is_file() else None))
    check(rc == 0, f"T4 trial failed with status {rc}")
    write(folder / "trial_pass.json", dict(**_evidence(folder), **stamp()))


def _wait(folder, req, owner, root, *, direct):
    end = datetime.fromisoformat(owner["utc"]) + timedelta(hours=req["spec"]["hours"], minutes=-10)
    token = _token(owner)
    while True:
        if (root / "STOP").exists() or (folder / "abort.json").exists() or now() >= end:
            if not (folder / "handoff.json").exists():
                guardian.skipped(folder, "T4 not granted before abort, stop or walltime guard")
                return "abort"
            raise pbs.Unknown("T4 handoff conflicts with abort, stop or walltime guard")
        grant = read(folder / "handoff.json")
        qualify = direct and (folder / "qualify.json").exists()
        if grant:
            check(not qualify and _matches(grant, **token, status="PASS"), "stale T4 grant")
            return "formal"
        if qualify:
            return "trial"
        write(folder / "waiting.json", dict(**token, status="WAITING", direct=direct, **stamp()))
        time.sleep(10)


def _formal(folder, req, owner, root):
    task = owner["task"]
    # The controller grants only after the previous writer exits. Retry brief
    # contention with read-only active() checks, never displace a real writer.
    for _ in range(30):
        ctx = lock(guardian.writer(root, task))
        try:
            lease = ctx.__enter__()
            break
        except BlockingIOError:
            time.sleep(1)
    else:
        raise pbs.Unknown("T4 grant but canonical writer is still active")
    try:
        st = read(guardian.task_file(root, task))
        job = st["jobs"].get(owner["queue"])
        grant = read(folder / "handoff.json")
        check(st["status"] == "OPEN" and not st.get("challenge")
              and st["registration"] == owner["registration"]
              and job and pbs.effective_spec(st, job) == req["spec"] and st["pair"] == str(folder.parent)
              and _matches(job, id=owner["id"], folder=str(folder))
              and owner == read(folder / "owner.json") == read(folder.parent / "owner.json")
              and st.get("handoff") == grant
              and _matches(grant, **_token(owner), task=task, folder=str(folder), status="PASS")
              and not (root / "STOP").exists() and not (folder / "abort.json").exists(),
              "T4 formal ownership changed")
        trial = read(folder / "trial_pass.json")
        check((grant["direct"] and req["job"].get("qualified") and not trial) or
              (not grant["direct"] and _matches(trial, **_token(owner), status="PASS",
                   identity=grant["identity"], checkpoint_identity=grant["qualification"])),
              "wrong T4 qualification")
        proof = ck.recover(root / "runs" / task, responses=int(task[1]), identity=grant["identity"])
        check(_matches(proof, status="PASS", checkpoint_identity=grant["checkpoint_identity"],
                       next_rollout_id=grant["resume"]), "T4 resume point changed")
        write(folder / "accepted.json", dict(**_token(owner), status="PASS", resume=grant["resume"],
              checkpoint_identity=grant["checkpoint_identity"], **stamp()))
        return _payload(folder, req["spec"], lease=lease)
    finally:
        ctx.__exit__(None, None, None)


def main():
    folder = Path(os.environ["D3_ATTEMPT"]).resolve()
    if not read(folder / "request.json")["job"].get("challenge"):
        return 0  # Ordinary workers invoke payload.sh directly.
    req, owner, root = _request(folder)
    check(root == Path(os.environ["D3_ROOT"]).resolve() and owner["task"] == os.environ["D3_TASK"]
          and owner["generation"] == os.environ["D3_GENERATION"] and owner["id"] == os.environ["PBS_JOBID"]
          and owner["queue"] == os.environ["D3_QUEUE"] and pbs.QUEUES[owner["queue"]] == os.environ["PBS_QUEUE"]
          and owner == read(folder.parent / "owner.json") and req["spec"]["release"] == str(Path.cwd()),
          "T4 job identity changed")
    if owner["queue"] == "spot" and (owner["task"] == "r4" or req["spec"].get("formal_spot")):
        pbs.check_spot_policy(root, req["spec"], owner["registration"])
    action = _wait(folder, req, owner, root, direct=True) if req["job"].get("qualified") else "trial"
    if action == "trial":
        _trial(folder, req, owner, root)
        action = _wait(folder, req, owner, root, direct=False)
    return _formal(folder, req, owner, root) if action == "formal" else 65


if __name__ == "__main__":
    sys.exit(main())
