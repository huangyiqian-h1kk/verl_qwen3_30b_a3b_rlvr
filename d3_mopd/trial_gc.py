"""Retire only verified, superseded trial links after a terminal PBS observation.

The durable work list survives a controller restart. Never walk the campaign,
edit a formal ledger, or delete a directory. All calls run under controller.lock.
"""
import os
from pathlib import Path

from . import checkpoint as ck, guardian, handoff, pbs, t4_snapshot, t4_worker
from .curriculum import digest
from .pbs import check, event, lock, read, sha, stamp, write


def archive_metadata(base, data, entries=None):
    """Preserve sampler, RNG/scheduler metadata and receipts; no model copies.

    Caller holds the checkpoint lock. A retry accepts only the same inodes.
    """
    base = Path(base)
    check(base.resolve(strict=True) == base and data["root"] == str(base), "unsafe archive root")
    saved = []
    for entry in data["commits"] if entries is None else entries:
        proof = ck._verify(base, data, entry)
        source = Path(proof["load"])
        dest = base / "retired_metadata" / entry["attempt"] / source.name
        for rel, record in proof["files"].items():
            if rel.endswith(".distcp"):
                continue
            path = dest / rel
            check(not Path(rel).is_absolute() and ".." not in path.parts, "unsafe metadata path")
            parent = base
            for part in path.relative_to(base).parts[:-1]:
                parent = parent / part
                check(not parent.is_symlink(), "unsafe metadata directory")
                parent.mkdir(exist_ok=True)
            if not path.exists():
                os.link(source / rel, path, follow_symlinks=False)
            check(ck._file(path) == record and path.samefile(source / rel), "metadata changed")
            saved.append(str(path.relative_to(base)))
        write(dest / "archive.json", dict(checkpoint=proof["checkpoint_identity"],
              files={k:v for k,v in proof["files"].items() if not k.endswith(".distcp")}))
    return saved


def enqueue(ctrl, report):
    """Persist before forgetting the PBS job. Missing/ambiguous observations never enter."""
    job = report["job"]
    folder = Path(job["folder"])
    if (not job.get("challenge") or (folder / "trial_retired.json").exists()
            or not (folder / "trial/shadow/checkpoints" / ck.LEDGER).is_file()):
        return
    check(pbs.ID.fullmatch(job["id"]) and report["pbs"]["job_state"] in pbs.TERMINAL,
          "requires a terminal PBS observation")
    write(ctrl.control / "trial_gc" / (digest(str(folder)) + ".json"),
          dict(folder=str(folder), terminal=digest(report), job=job["id"]))


def _retire(ctrl, item):
    f = Path(item["folder"])
    check(f.resolve(strict=True) == f and f.parent.parent.parent == ctrl.root / "pairs",
          "unsafe trial path")
    req, owner, root = t4_worker._request(f)
    name = owner["task"]
    trial = f / "trial"
    base = trial / "shadow/checkpoints"
    check(root == ctrl.root and owner["registration"] == ctrl.registrations[name]
          and owner["id"] == item["job"] and read(trial / "owner.json") == owner
          and read(trial / "request.json") == req and base.resolve(strict=True) == base
          and not (base / ck.LEDGER).is_symlink(), "unbound trial")
    terminal = read(f / "terminal.json")
    job = terminal["job"]
    check(digest(terminal) == item["terminal"] and terminal["pbs"]["job_state"] in pbs.TERMINAL
          and job["id"] == owner["id"] and job["folder"] == str(f)
          and job.get("challenge") and job["queue"] == owner["queue"]
          and job["script_sha"] == req["job"]["script_sha"] == sha(f / "stage.pbs"),
          "terminal evidence changed")
    st = ctrl.formal_state(name)
    ch = read(guardian.record(root, name, True))
    check(ch and ch["registration"] == owner["registration"], "unknown challenger")
    for state in (st, ch):
        if any(j.get("id") == owner["id"] or j["folder"] == str(f) for j in state["jobs"].values()):
            return False
        if (state.get("retiring") or {}).get("candidate") == owner["id"]:
            return False
    with lock(f.parent / "gate.lock"), lock(guardian.writer(root, name + "_trial")):
        check(read(f / "retired_owner.json") == owner
              and read(f.parent / "owner.json", {}).get("folder") != str(f), "owner not retired")
        if (f / "trial_retired.json").exists():
            return True
        identity = handoff.options(ctrl)["identities"][name]
        r = int(name[1])
        data = ck._ledger(base, identity, r)
        orig = data["t4_snapshot"]["original"]
        t4_snapshot._descends(base, data, orig["checkpoint_identity"])
        # Do not discard a private successor until formal training has caught up.
        last = max(data["commits"] + data["retired"], key=lambda e: e["rollout_id"])
        official = root / "runs" / name / "checkpoints"
        with lock(official / ".d3.lock"):
            formal = ck._ledger(official, identity, r)
            check(any(e["digest"] == digest(orig) for e in formal["commits"] + formal["retired"]),
                  "unknown pin ancestry")
            current = ck._latest(official, formal)
            if not current or current["rollout_id"] < last["rollout_id"]:
                return False
        journal = data.get("t4_retirement")
        source = journal["expected_source"] if journal else ck._latest(base, data)["checkpoint_identity"]
        retired = t4_snapshot.retire_snapshot(base.parent, identity=identity, responses=r,
                                               expected_source=source)
        write(f / "trial_retired.json", dict(retired=retired, job=owner["id"], source=source,
              superseded_by=current["checkpoint_identity"], **stamp()))
        return True


def drain(ctrl):
    """Best effort, independent of admission. Retry interrupted retirement on later ticks."""
    for marker in (ctrl.control / "trial_gc").glob("*.json"):
        try:
            item = read(marker)
            check(not marker.is_symlink() and marker.stem == digest(item["folder"]), "invalid GC record")
            if _retire(ctrl, item):
                event(ctrl.log, "TRIAL_RETIRED", **item)
                marker.unlink()
        except BlockingIOError:
            continue
        except Exception as exc:
            event(ctrl.log, "TRIAL_RETIRE_DEFERRED", marker=str(marker), error=repr(exc))
