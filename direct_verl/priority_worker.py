"""Direct A/B execute checked training revisions on their granted allocations.

The existing SPOT grant and request describe the original *launcher*. Its node.sh
reads python.txt only after the standby handshake. Bind a second, independently
verified training request before grant, and record both versions on all ranks.
"""
import argparse
from functools import lru_cache
import importlib.util
import json
import os
from pathlib import Path
import pwd
import shlex
import socket
import sys
import time

from d3_mopd import pbs
from d3_mopd.pbs import check, read, write, sha, stamp, lock, active, event
from . import control_worker as cw, val_execution as ve, receipts

LAUNCH = "4bfed76cbf48c85a1ce3df4091e1c5a38a716c1e"
APPROVAL = "5e931d0fdf98286f557adb74d1fc7e9b3f1846733c72033c642fd95d529d1d8c"
REV = cw.RELEASE.name
FOLDER = cw.RELEASE.parents[1]
BASE = FOLDER / "campaigns" / ("fast_validation_" + LAUNCH)
ROOT = FOLDER / "campaigns" / (cw.THREE_PREFIX + ve.SOURCE)
EXEC = FOLDER / "campaigns" / ("fast_validation_" + REV)
LAUNCHER = cw.RELEASE / "direct_verl/priority_python.sh"


@lru_cache(None)
def original():
    # Use both independent validators with their own release and package roots.
    import importlib

    path = cw.RELEASE.parent / LAUNCH
    check(
        (path / "RELEASE_SHA").read_text().strip() == LAUNCH and path.resolve() == path,
        "Unknown SPOT launcher",
    )
    name = "_direct_original_4bfed76"
    spec = importlib.util.spec_from_file_location(name, path / "direct_verl/__init__.py")
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[name] = pkg
    spec.loader.exec_module(pkg)
    vc = importlib.import_module(name + ".val_continue")
    check(vc.cw.RELEASE == path and vc.paths()[:2] == (BASE, ROOT), "Wrong SPOT validator")
    return vc


def authorized(a):
    check(
        a in ("a", "b")
        and (cw.RELEASE / "RELEASE_SHA").read_text().strip() == REV
        and sha(BASE / "admission.json") == APPROVAL
        and not (EXEC / "STOP").exists()
        and not (EXEC / a / "STOP").exists(),
        "Unrecognized or stopped priority campaign",
    )
    vc = original()
    vc.approved(a)
    check(
        read(ROOT / "STOP") == dict(replacement=str(BASE), approval_sha=APPROVAL),
        "Original controller no longer fenced",
    )
    receipt = read(EXEC / a / "execution.json")
    check(
        receipt["revision"] == REV
        and receipt["fast_validation"]
        and receipt["status"] == "PASS"
        and receipt["config"] == read(BASE / a / "execution.json")["config"]
        and receipt["sources"] == ve.plan.sources(),
        "Changed fast configuration",
    )
    return receipt


def info(a, folder, *, dual=False, optimized_dual=False):
    check(
        a in ("a", "b")
        and folder.parent == ROOT / a / "attempts"
        and folder.resolve() == folder
        and len(folder.name) == 32
        and all(c in "0123456789abcdef" for c in folder.name),
        "Wrong priority attempt",
    )
    check(type(dual) is bool and type(optimized_dual) is bool and (not optimized_dual or dual),
          "Invalid priority worker layout")
    extra = {}
    name = cw.DUAL_TRAIN_NAMES[a] if dual else cw.THREE_NAMES[a]["train"] + "r"
    if optimized_dual:
        from . import spot_route
        check((EXEC / a / "optimized_dual.json").is_file(), "Missing dual SPOT admission")
        extra = dict(dual_training=True, optimized_dual=True, qualification_sha=spot_route.require(a))
        name = cw.DUAL_SPOT_NAMES[a]
    elif dual:
        from . import dual_gate
        from . import dual_route
        if dual_route.route(a).exists():
            extra = dict(dual_training=True, qualification_sha=dual_route.require(a),
                         **dual_route.dependency(a, folder))
        else:
            check(a == "a", "Direct B requires its own dual execution proof")
            extra = dict(dual_training=True, qualification_sha=dual_gate.require())
    return dict(
        **extra,
        arm=a,
        queue="spot" if optimized_dual else "reserved",
        name=name,
        folder=str(folder),
        execution=str(EXEC / a),
        revision=REV,
        execution_sha=sha(EXEC / a / "execution.json"),
        approval_sha=APPROVAL,
    )


def render(i):
    optimized = i.get("optimized_dual", False)
    check(type(optimized) is bool and i["queue"] == ("spot" if optimized else "reserved")
          and (not optimized or (i.get("dual_training") is True and i["name"] == cw.DUAL_SPOT_NAMES[i["arm"]]
                                 and "after" not in i)), "Wrong priority queue")
    argv = [
        sys.executable,
        "-B",
        "-E",
        "-s",
        "-u",
        "-m",
        "direct_verl.priority_worker",
        "optimized" if optimized else "reserved",
        "--attempt",
        i["folder"],
    ]
    return "\n".join(
        [
            "#!/bin/bash",
            "#PBS -P " + pbs.PROJECT,
            "#PBS -q " + pbs.QUEUES[i["queue"]],
            *([] if optimized else ["#PBS -v RTYPE=rt_HF"]),
            "#PBS -l select=2" if i.get("dual_training") else "#PBS -l select=3",
            "#PBS -l walltime=24:00:00",
            "#PBS -N " + i["name"],
            *(["#PBS -W depend=afterany:" + i["after"]] if i.get("after") else []),
            "#PBS -r n",
            "#PBS -c n",
            "#PBS -j oe",
            "#PBS -k oe",
            "set -euo pipefail",
            "umask 077",
            "exec > >(tee -a " + shlex.quote(str(Path(i["folder"]) / "pbs.log")) + ") 2>&1",
            "if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi",
            "module load gcc/13.2.0 hpcx/2.20",
            "cd " + shlex.quote(str(cw.RELEASE)),
            "exec " + shlex.join(argv),
            "",
        ]
    )


def bound(a, job):
    f = Path(job["folder"])
    if job.get("optimized_dual"):
        slot = info(a, f, dual=True, optimized_dual=True)
        body = render(slot)
    elif job["queue"] == "spot":
        vc = original()
        slot = vc.slot(BASE / a, f)
        body = vc.render(slot)
    else:
        slot = info(a, f, dual=job.get("dual_training", False))
        body = render(slot)
    check(
        (f / "stage.pbs").read_text() == body
        and job == dict(slot, id=job["id"], script_sha=sha(f / "stage.pbs"))
        and read(f / "intent.json")["job"] == dict(slot, script_sha=job["script_sha"])
        and read(f / "submitted.json")["id"] == job["id"]
        and pbs.ID.fullmatch(job["id"]),
        "Changed priority slot",
    )
    return f


def verify_grant(req):
    a = req["arm"]
    authorized(a)
    f = Path(req["folder"])
    optimized = req.get("optimized_dual", False)
    queue = "spot" if optimized else "reserved"
    reserved_state = read(BASE / a / "reserved.json")
    if optimized:
        check(optimized is True and not reserved_state.get("job"),
              "Reserved ticket still outstanding at SPOT grant")
        job = read(EXEC / a / "spot.json")["job"]
    else:
        job = reserved_state["job"]
    check(
        job["queue"] == queue
        and job["id"] == os.environ["PBS_JOBID"]
        and f == bound(a, job)
        and req["queue"] == queue
        and job.get("optimized_dual", False) is optimized
        and req.get("dual_training", False) is job.get("dual_training", False)
        and req["job_name"] == job["name"]
        and not (f / "revoked.json").exists(),
        "Not the priority owner",
    )
    g = read(f / "grant.json")
    check(
        g["id"] == job["id"]
        and g["start"] == req["start"]
        and g["approval_sha"] == APPROVAL
        and g["request_sha"] == sha(f / "request.json")
        and g["revision"] == REV
        and req == read(f / "request.json"),
        "Unbound priority grant",
    )
    spot = read(BASE / a / "state.json").get("job")
    check(not spot or not (Path(spot["folder"]) / "grant.json").exists(), "Concurrent SPOT grant")


def reserved(f):
    return _standby(f, optimized_dual=False)


def _standby(f, *, optimized_dual):
    a = f.parent.parent.name
    authorized(a)
    dual = optimized_dual or os.environ["PBS_JOBNAME"] == cw.DUAL_TRAIN_NAMES[a]
    i = info(a, f, dual=dual, optimized_dual=optimized_dual)
    state = EXEC / a / "spot.json" if optimized_dual else BASE / a / "reserved.json"
    jid = os.environ["PBS_JOBID"]
    hosts = list(dict.fromkeys(Path(os.environ["PBS_NODEFILE"]).read_text().split()))
    unique = {h.split(".")[0] for h in hosts}
    check(
        len(hosts) == len(unique) == (2 if dual else 3)
        and socket.gethostname().split(".")[0] in unique
        and pwd.getpwuid(os.getuid()).pw_name == pbs.ACCOUNT
        and os.environ["PBS_JOBNAME"] == i["name"]
        and pbs.ID.fullmatch(jid)
        and os.environ["PBS_QUEUE"] == pbs.QUEUES[i["queue"]]
        and (f / "stage.pbs").read_text() == render(i)
        and read(f / "intent.json")["job"] == dict(i, script_sha=sha(f / "stage.pbs")),
        "Wrong priority boot",
    )
    write(f / "boot.json", dict(id=jid, **cw.process()))
    write(f / "hosts", "".join(h + "\n" for h in hosts))
    write(f / "python.txt", sys.executable + "\n")
    start = time.monotonic()
    vc = original()
    while True:
        if (
            (f / "revoked.json").exists()
            or not vc.allowed(a)
            or (EXEC / "STOP").exists()
            or (
                (EXEC / a / "STOP").exists()
                or (read(state) or {}).get("status") == "BLOCKED"
                or (read(BASE / a / "state.json") or {}).get("status") == "BLOCKED"
            )
            or (
                time.monotonic() - start > 420
                and not all(
                    vc.fresh(read(p), 420) for p in (BASE / "heartbeat.json", f / "standby_ack.json")
                )
            )
        ):
            write(f / "standby_exit.json", dict(id=jid, **cw.process()))
            return 2
        write(f / "standby.json", dict(id=jid, **cw.process()))
        if (f / "grant.json").exists():
            break
        time.sleep(4)
    root = ROOT / a
    with lock(root / "guardian/writer.lock", wait=True) as lease:
        req = read(f / "request.json")
        check(req.get("optimized_dual", False) is optimized_dual and req["queue"] == i["queue"],
              "Grant queue differs from standby")
        verify_grant(req)
        ve.verify_request(req)
        check(
            cw.allocation(req) == ((2 if dual else 3), 24)
            and not active(root / "writer.lock")
            and receipts.latest(root, req) == req["start"],
            "Priority resume drift",
        )
        write(f / "owner.json", dict(id=jid, request_sha=sha(f / "request.json"), **cw.process()))
        return cw.run_mpi(f, req, lease, pbs.PBS(f / "commands.jsonl"))


def same_training(old, new):
    allowed = {"execution", "execution_sha", "sources", "release", "revision"}
    check(
        {k: v for k, v in old.items() if k not in allowed}
        == {k: v for k, v in new.items() if k not in allowed}
        and old["revision"] == LAUNCH
        and new["revision"] == REV
        and new["queue"] == "spot"
        and new["fast_validation"]
        and cw.allocation(new) == (3, 24),
        "Unexpected SPOT training change",
    )


def binding(job, req):
    return dict(
        id=job["id"],
        script_sha=job["script_sha"],
        approval_sha=APPROVAL,
        revision=REV,
        launcher=LAUNCH,
        python_sha=sha(LAUNCHER),
        identity=req["identity"],
        start=req["start"],
        execution_sha=req["execution_sha"],
        training_sha=sha(Path(req["folder"]) / "training_request.json"),
    )


def arm_launcher(job, step):
    """Called only by sole watcher after standby and before issuing grant."""
    a = job["arm"]
    f = bound(a, job)
    vc = original()
    check(
        vc.val_handoff._standby(job)
        and not any((f / n).exists() for n in ("owner.json", "grant.json", "revoked.json"))
        and os.access(LAUNCHER, os.X_OK),
        "Not an ungranted SPOT standby",
    )
    old = vc.val_execution.request(BASE / a, f, step)
    req = ve.request(EXEC / a, f, step)
    same_training(old, req)
    check((f / "python.txt").read_text().strip() in (sys.executable, str(LAUNCHER)), "Unexpected Python")
    for name, obj in (("training_request.json", req), ("training_binding.json", None)):
        if obj is None:
            obj = binding(job, req)
        if not (f / name).exists():
            write(f / name, obj)
        check(read(f / name) == obj, "Training grant drift")
    write(f / "python.txt", str(LAUNCHER) + "\n")
    event(f / "commands.jsonl", "TRAINING_BINDING", **binding(job, req))
    return req


def spot_check(f):
    a = f.parent.parent.name
    authorized(a)
    job = read(BASE / a / "state.json")["job"]
    check(
        f == bound(a, job)
        and job["id"] == os.environ["PBS_JOBID"]
        and job["queue"] == "spot"
        and os.environ["D4_MOPD_ATTEMPT"] == f.name
        and not (f / "revoked.json").exists()
        and (f / "python.txt").read_text().strip() == str(LAUNCHER),
        "Wrong SPOT owner",
    )
    old = read(f / "request.json")
    vc = original()
    vc.val_execution.verify_request(old)
    vc.verify_grant(old)
    owner = read(f / "owner.json")
    check(
        owner["id"] == job["id"] and owner["request_sha"] == sha(f / "request.json"), "SPOT ownership drift"
    )
    req = read(f / "training_request.json")
    same_training(old, req)
    ve.verify_request(req)
    check(read(f / "training_binding.json") == binding(job, req), "Wrong SPOT training binding")
    return req


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=["reserved", "optimized", "proof", "train"])
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    f = args.attempt.resolve(strict=True)
    if args.role in ("reserved", "optimized"):
        try:
            return _standby(f, optimized_dual=args.role == "optimized")
        except Exception as e:
            write(f / "worker_error.json", dict(error=repr(e), **cw.process()))
            raise
    req = spot_check(f)
    check(
        Path.cwd() == cw.RELEASE and os.environ["PYTHONPATH"] == str(cw.RELEASE) + ":" + req["verl_src"],
        "Unknown Ray training path",
    )
    proof = read(f / "training_binding.json")
    if args.role == "proof":
        check(
            args.rank in range(3) and read(f / f"gpu_node_{args.rank}.json")["status"] == "PASS",
            "GPU checks",
        )
        write(f / f"training_version_{args.rank}.json", dict(binding=proof, **cw.process()))
        return 0
    # Non-head nodes may still be finishing their compiler probes.
    deadline = time.monotonic() + 900
    while not all((f / f"training_version_{i}.json").exists() for i in range(3)):
        check(time.monotonic() < deadline, "Missing training node")
        time.sleep(2)
    check(
        all(read(f / f"training_version_{i}.json")["binding"] == proof for i in range(3)),
        "Inconsistent training revision",
    )
    from .runtime import execute

    execute(req)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
