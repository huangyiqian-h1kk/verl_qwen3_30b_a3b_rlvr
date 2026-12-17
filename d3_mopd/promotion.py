"""One-shot, offline gate for registered ABCI dependencies. Dry run by default.

No PBS calls. With --register --release SHA --allow 11,31, approved tasks
become eligible for the independently running guardian to submit.
"""
import argparse
import json
import os
from pathlib import Path
import re

from . import checkpoint, guardian as g
from .curriculum import DOMAINS, digest, encode, publish
from .pbs import TERMINAL, check, read, sha


# The guardian also admits ready tasks in lexical order, so 14 precedes r1.
# Formal continuation is T1 only. Dual-node R4 awaits measured layout choice.
DEPENDENCIES = {"11": "env", "31": "env", "14": "11", "41": "31", "r1": "11", "r4": "14"}
HOURS = {"11": 3, "31": 3, "14": 8, "41": 3, "r1": 24, "r4": 24}
ARMS = {"11": "r1", "14": "r4", "31": "bench31", "41": "bench41"}


def frozen(path, revision):
    check(re.fullmatch(r"[0-9a-f]{40}", revision) and path.name == revision
          and (path / "RELEASE_SHA").read_text().strip() == revision, "wrong frozen release")


def completed(root, task):
    state = read(g.task_file(root, task))
    check(state and state["status"] == "DONE" and state["jobs"] == {}, "waiting for " + task)
    spec, report = state["spec"], state["pass_receipt"]
    job, obs = report["job"], report["pbs"]
    folder = Path(job["folder"])
    check(folder.resolve() == folder and folder.parent == Path(state["pair"])
          and folder.parent.parent == root / "pairs" / task and not (folder.parent / "owner.json").exists(),
          "wrong pair or unreleased owner")
    check(read(folder / "terminal.json") == report and report["result"] == "PASS"
          and job["observation"] == obs and obs["job_state"] in TERMINAL
          and g.classify(job, obs) == "PASS", "unverified terminal result")
    request, owner = read(folder / "request.json"), read(folder / "owner.json")
    check(request["spec"] == spec and spec["root"] == str(root)
          and state["registration"] == request["registration"] == owner["registration"]
          and request["job"] == {k: v for k, v in job.items() if k not in ("id", "observation")}
          and sha(folder / "stage.pbs") == job["script_sha"], "unbound submission")
    result = read(folder / "result.json")
    check(owner == read(folder / "retired_owner.json") and owner["folder"] == job["folder"]
          and owner["id"] == job["id"] == result["job"] == read(folder / "submitted.json")["id"]
          and owner["queue"] == job["queue"] and job["queue"] in spec["queues"]
          and owner["task"] == spec["task"] == result["task"] == task
          and spec["nodes"] == g.TESTS[task] and owner["generation"] == result["generation"],
          "wrong task, job or generation")
    frozen(Path(spec["release"]), result["release"])
    if task == "env":
        route = result["teacher_routing"]
        rows = route["evidence"]
        check(result["initial_sync"] is True and route == read(folder / "routing.json")
              and route["status"] == "PASS" and route["asset"]
              and {s["domain"] for s in rows} == set(DOMAINS)
              and all(0 < s["response"] == s["scored"] < s["length"] <= 65536 for s in rows)
              and any(s["length"] == 65536 for s in rows), "missing env routing or sync")
    return result, sha(folder / "result.json")


def adoption_path(root, arm):
    return root / "guardian" / "adoptions" / (arm + ".json")


def qualification(root, task, require_live):
    result, result_sha = completed(root, task)
    if task == "env":
        return None
    arm, r = ARMS[task], int(task[1])
    check(result["layout"] == "T" + task[0] and result["responses"] == r
          and result["completed_rollouts"] == 2 and result["optimizer_updates"] == 2 * r
          and result["synchronized"] is True, "short test output mismatch")
    run = root / "runs" / arm
    saved = read(adoption_path(root, arm)) if arm in g.FORMAL else None
    if saved and not require_live and g.task_file(root, arm).is_file():
        # The adopted state may have rolled out of recent2 + best. The original
        # ledger and seal remain independently verifiable in the receipt.
        proof = saved["proof"]
        ledger = read(run / "checkpoints" / checkpoint.LEDGER)
        check(any(e["rollout_id"] == 1 and e["digest"] == digest(proof)
                  for e in ledger["commits"] + ledger["retired"]), "lost adoption lineage")
    else:
        folder = run / "checkpoints"
        check((folder / checkpoint.LEDGER).is_file() and (folder / ".d3.lock").is_file(),
              "missing sealed checkpoint")
        proof = checkpoint.recover(run, identity=result["identity"], responses=r)
    check(proof and proof["status"] == "PASS" and proof["identity"] == result["identity"]
          and proof["responses"] == r and proof["rollout_id"] == 1
          and proof["next_rollout_id"] == 2 and proof["optimizer_updates"] == 2 * r
          and result["checkpoint_identity"] == proof["checkpoint_identity"]
          == digest({k: v for k, v in proof.items() if k != "checkpoint_identity"}),
          "unverified two-rollout state")
    record = dict(schema="0390-d3-adoption-v1", task=task, arm=arm, identity=proof["identity"],
                  checkpoint_identity=proof["checkpoint_identity"], proof=proof, result_sha=result_sha,
                  job=result["job"], generation=result["generation"], release=result["release"])
    check(saved is None or saved == record, "conflicting adoption receipt")
    return record


def evaluate(root, *, register=False, release=None, allow=(), step0_on_11=False):
    root = Path(root).resolve(strict=True)
    check(not set(allow) - DEPENDENCIES.keys(), "unknown or unqualified task")
    if register:
        check(release and allow, "registration needs explicit --release SHA and --allow TASKS")
        frozen(g.RELEASE, release)
    report = dict(eligible=[], waiting={}, existing={}, registered={})
    for task, parent in DEPENDENCIES.items():
        current = read(g.task_file(root, task))
        if current is not None:
            report["existing"][task] = current["status"]
            continue
        try:
            check(not g.Guardian(root).stopped(), "STOP or delegation expired")
            adoption = qualification(root, parent, require_live=task in g.FORMAL)
        except (KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
            report["waiting"][task] = str(exc)
            continue
        report["eligible"].append(task)
        if not register or task not in allow:
            continue
        if task in g.FORMAL:
            path = adoption_path(root, task)
            publish(path, encode(adoption))
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        check(not g.Guardian(root).stopped(), "STOP or delegation expired")
        state = g.register(root, task, g.RELEASE / "d3_mopd/payload.sh",
                           nodes=g.TESTS.get(task, 1),
                           hours=5 if task == "11" and step0_on_11 else HOURS[task],
                           reserve_bytes=2_500_000_000_000, reserved_only=(task == "r4"))
        report["registered"][task] = state["registration"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--release")
    parser.add_argument("--allow", type=lambda s: s.split(","), default=[])
    parser.add_argument("--step0-on-11", action="store_true")
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
