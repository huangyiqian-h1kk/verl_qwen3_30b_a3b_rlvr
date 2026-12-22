"""Temporary Direct A/B admission policy for the approved 4bfed76 SPOT campaign.

Run this separate operator from the original release directory. The PBS scripts,
training code, grants and immutable plans remain untouched. A file named
DISABLE_CURRENT_STORAGE in the fast campaign restores the original projected
storage requirement on the next check, including for an already queued job.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time

RELEASE = "4bfed76cbf48c85a1ce3df4091e1c5a38a716c1e"
SOURCE = "ad630ae22e6cb498d0465733bd7e5e17e463cfe6"
FLOOR = 2_400_000_000_000
DISABLE = "DISABLE_CURRENT_STORAGE"

if __name__ == "__main__":
    # The script is installed under campaigns/, outside both hashed releases.
    if Path.cwd().name != RELEASE or Path.cwd().parent.name != "releases":
        raise SystemExit("Expected original release directory")
    sys.path.insert(0, str(Path.cwd()))

from d3_mopd.pbs import active, check, event, lock, read, sha, write
from direct_verl import val_continue as vc


def policy(base):
    try:
        (base / DISABLE).lstat()
    except FileNotFoundError:
        return "current"
    return "projected"


def verify(script, operator_sha, admission_sha):
    release = vc.cw.RELEASE
    base, old, race, _ = vc.paths()
    home = release.parents[1]
    check(release == Path.cwd() == home / "releases" / RELEASE
          and (release / "RELEASE_SHA").read_text().strip() == RELEASE
          and base == home / "campaigns" / ("fast_validation_" + RELEASE)
          and old == home / "campaigns" / ("direct_three_spot_" + SOURCE)
          and set(vc.OLD) == {"a", "b"}, "Unexpected Direct campaign")
    check(script == base / ("current_storage_" + operator_sha + ".py")
          and script.resolve(strict=True) == script and sha(script) == operator_sha,
          "Unbound operator")
    approval = base / "admission.json"
    check(sha(approval) == admission_sha, "Admission changed")
    accepted = read(approval)
    check(accepted["proof"] == vc.admission(accepted["proof"]["paired_sha"]),
          "Changed release or execution proof")
    fence = dict(replacement=str(base), approval_sha=admission_sha)
    check(read(old / "STOP") == read(race / "STOP") == fence, "Missing source fence")
    for a in vc.OLD:
        plan = read(old / a / "plan.json")
        check(plan["arm"] == a and plan["reserve_bytes"] == FLOOR
              and plan["python"] == sys.executable
              and accepted["original"][a] == vc.arm_job(a), "Changed Direct source")
    return base, old


@contextmanager
def admission_policy(base, old, operator_sha, admission_sha):
    """Scope the policy to this watch process. Retain every original measurement."""
    original, tick = vc.storage_budget, vc.tick

    def budget(root, client, reserve):
        check(root in (old / "a", old / "b") and sha(base / "admission.json") == admission_sha,
              "Unbound storage check")
        disk = original(root, client, reserve)
        check(disk["startup_floor"] == FLOOR, "Worker startup requirement changed")
        mode = policy(base)
        return dict(disk, projected_needed=disk["needed"], storage_policy=mode,
                    operator_sha=operator_sha, needed=FLOOR if mode == "current" else disk["needed"])

    def observed_tick(execution, client):
        # Called from the original watch loop only after acquiring watch.lock.
        if execution == base / "a":
            write(base / "current_storage_watch.json", dict(
                operator_sha=operator_sha, admission_sha=admission_sha,
                storage_policy=policy(base), **vc.cw.process()))
        return tick(execution, client)

    vc.storage_budget, vc.tick = budget, observed_tick
    try:
        yield
    finally:
        vc.storage_budget, vc.tick = original, tick


def supervise(base, script, operator_sha, admission_sha):
    """Restart this same bound watcher if it fails, reusing the original locks."""
    log = base / "actions.jsonl"
    args = [sys.executable, "-B", "-E", "-s", "-u", str(script), "watch", operator_sha, admission_sha]
    with lock(base / "supervisor.lock"):
        while not (base / "STOP").exists():
            if not active(base / "watch.lock"):
                check(sha(script) == operator_sha, "Operator changed before watch start")
                event(log, "START_WATCH", argv=args, operator_sha=operator_sha)
                with (base / "watch.log").open("ab") as output:
                    child = subprocess.Popen(args, cwd=vc.cw.RELEASE, stdout=output, stderr=output)
                    while child.poll() is None:
                        write(base / "supervisor.json", dict(child=child.pid, operator_sha=operator_sha,
                              admission_sha=admission_sha, storage_policy=policy(base), **vc.cw.process()))
                        time.sleep(16)
                    event(log, "WATCH_EXIT", pid=child.pid, returncode=child.returncode,
                          operator_sha=operator_sha)
                    if child.returncode == 0:
                        return
            time.sleep(30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "supervise", "watch"))
    parser.add_argument("operator_sha")
    parser.add_argument("admission_sha")
    args = parser.parse_args()
    os.umask(0o077)
    script = Path(__file__).absolute()
    base, old = verify(script, args.operator_sha, args.admission_sha)
    if args.action == "check":
        print(json.dumps(dict(release=RELEASE, root=str(base), operator_sha=args.operator_sha,
                              admission_sha=args.admission_sha, storage_policy=policy(base),
                              startup_floor=FLOOR, disable=str(base / DISABLE))))
    elif args.action == "supervise":
        supervise(base, script, args.operator_sha, args.admission_sha)
    else:
        with admission_policy(base, old, args.operator_sha, args.admission_sha):
            vc.watch()


if __name__ == "__main__":
    main()
