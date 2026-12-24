"""Pin Direct A step 55 for one isolated two-node restore.

Only committed checkpoint data are hardlinked. No lock, new validation or
temporary path is created on the training side. The private tree can outlive
normal retention of the original checkpoint.
"""
import json
import os
from pathlib import Path
import re
import tempfile

from d4_mopd import checkpoints
from d4_teachers.common import digest, file_sha, lock, need, now, read, write
from . import plan, receipts, val_execution
from .control_worker import THREE_PREFIX
from .scale_topology import _means

SCHEMA = "direct-a-dual-restore-snapshot-v1"
CP = Path("checkpoints/global_step_55")
RECEIPT = "dual_snapshot.json"


def _paths(root):
    release = plan.RELEASE
    base = release.parents[1]
    need(release.parent.name == "releases" and re.fullmatch("[0-9a-f]{40}", release.name)
         and (release / "RELEASE_SHA").read_text().strip() == release.name
         and root == base / "diagnostics" / ("dual_recovery_" + release.name) / "a"
         and root.resolve() == root, "Unsafe two-node diagnostic destination")
    return base / "campaigns" / (THREE_PREFIX + val_execution.SOURCE) / "a"


def _file(path):
    need(path.resolve(strict=True) == path and path.is_file(), "Expected regular file: " + str(path))
    return path


def _private(src, dst):
    need(_file(src).stat().st_size <= 32 << 20, "Unexpectedly large diagnostic metadata")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("xb") as f:
        f.write(src.read_bytes())
    need(file_sha(dst) == file_sha(src), "Source metadata changed while preparing snapshot")


def _link_checkpoint(source, stage):
    """No copying fallback, no chmod, utime or writes through a hard link."""
    src, dst = source / CP, stage / CP
    need(src.resolve(strict=True) == src, "Symlinked production checkpoint")
    dst.mkdir(parents=True)
    count = size = 0
    for entry in sorted(src.rglob("*")):
        need(not entry.is_symlink(), "Symlink inside native checkpoint")
        target = dst / entry.relative_to(src)
        if entry.is_dir():
            target.mkdir()
        else:
            before = _file(entry).stat()
            os.link(entry, target, follow_symlinks=False)
            # Compare devices only within one client. A GPU node may mount
            # the same filesystem under a different device number.
            need(os.path.samestat(before, _file(target).stat()), "Native checkpoint was replaced")
            count += 1
            size += before.st_size
    return dict(hardlinks=count, checkpoint_bytes=size, checkpoint_bytes_copied=0)


def _inputs(folder, source):
    p = read(_file(folder / "source_plan.json"))
    cpu = read(_file(folder / "cpu_preflight.json"))
    need(file_sha(folder / "source_plan.json") == val_execution.PLAN_SHA["a"]
         and p["revision"] == val_execution.SOURCE and p["arm"] == "a" and p["root"] == str(source)
         and p["identity"] == digest({k: v for k, v in p.items() if k != "identity"})
         and cpu["status"] == "PASS" and cpu["identity"] == p["identity"]
         and cpu["replay"]["sampler_identity"] == p["sampler_identity"]
         and _file(folder / "agent.yaml").read_text() == plan.joint.AGENT,
         "Unbound Direct A source or CPU preparation")
    return p


def _update_path(proof):
    name = proof["source_attempt"]
    need(re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,127}", name), "Invalid step 55 source attempt")
    return Path("attempts") / name / "update_55.json"


def _evidence(folder, source):
    p = _inputs(folder, source)
    cp = folder / CP
    need(cp.resolve(strict=True) == cp and list(cp.parent.iterdir()) == [cp]
         and not any(x.is_symlink() for x in cp.rglob("*"))
         and receipts.latest(folder, p) == 55, "Unexpected two-node checkpoint")
    proof = receipts.boundary(folder, p, 55)
    marker = read(cp / "mopd_complete.json")
    path = _file(folder / _update_path(proof))
    row = read(path)
    means = _means(row, p["identity"], 55)
    state = json.loads(proof["sampler"]["state_json"])
    obs = row["curriculum"]
    need(obs["step"] == 55 and obs["next_ratios"] == state["ratios"]
         and all(obs[k] == state["history"][-1][k] for k in ("influence", "ordered_ids")),
         "Step 55 update disagrees with checkpoint curriculum")
    return dict(source=str(source), source_attempt=proof["source_attempt"], step=55, arm="a",
                identity=p["identity"], sampler_identity=p["sampler_identity"],
                sampler_sha=proof["sampler"]["sha256"], checkpoint_identity=digest(marker),
                plan_sha=file_sha(folder / "source_plan.json"), cpu_sha=file_sha(folder / "cpu_preflight.json"),
                update_sha=file_sha(path), response_means=means)


def prepare(source, root):
    source, root = Path(source), Path(root)
    need(source == _paths(root) and source.resolve(strict=True) == source,
         "Expected original Direct A training directory")
    with lock(root.parent / "dual_snapshot.lock"):
        need(not root.exists() or (root.is_dir() and not any(root.iterdir())), "Existing diagnostic data")
        # Publish all files together. A failed link or concurrent source prune
        # leaves no usable half-checkpoint and only our private names are removed.
        with tempfile.TemporaryDirectory(dir=root.parent, prefix=".pin_a55_") as tmp:
            stage = Path(tmp)
            for name in ("plan.json", "agent.yaml", "cpu_preflight.json"):
                _private(source / name, stage / ("source_plan.json" if name == "plan.json" else name))
            p = _inputs(stage, source)
            ref = checkpoints.evaluation_reference(source / "checkpoints", p["identity"], "direct_a",
                                                   55, p["sampler_identity"])
            proof = receipts.boundary(source, p, 55)
            update = _update_path(proof)
            _private(source / update, stage / update)
            links = _link_checkpoint(source, stage)
            evidence = _evidence(stage, source)
            need(evidence["checkpoint_identity"] == ref["checkpoint_identity"], "Checkpoint changed during pin")
            record = dict(schema=SCHEMA, status="PASS", root=str(root), at_utc=now(), **links, **evidence)
            write(stage / RECEIPT, record)
            stage.rename(root)
    return verify(root)


def verify(root, req=None):
    """Re-verify the isolated files, independent of current production progress."""
    root = Path(root)
    source = _paths(root)
    record = read(_file(root / RECEIPT))
    need(record["schema"] == SCHEMA and record["root"] == str(root) and record["status"] == "PASS"
         and record["checkpoint_bytes_copied"] == 0 and record["hardlinks"] > 0
         and all(record[k] == v for k, v in _evidence(root, source).items()), "Two-node snapshot changed")
    if req is not None:
        need(req["root"] == str(root) and req["start"] == 55 and (
             (req.get("dual_recovery") is True and "triple_probe" not in req and req["nodes"] == 2)
             or (req.get("triple_probe") is True and "dual_recovery" not in req and req["nodes"] == 3))
              and req["queue"] == "spot"
             and all(req[k] == record[k] for k in ("identity", "arm", "sampler_identity")),
             "Request does not match the isolated Direct A snapshot")
    return record


# Direct A already rotated the production copy of 55. Reuse only the verified
# private diagnostic from 3275991, never a checkpoint chosen by glob or mtime.
PIN = "01bbe33a805f3f210cf4936121a67876e64b9b4a"
PIN_SHA = "b077ace52a92c7833b24aa76c8a84b3b44d13d94bee264f9e8f619008639200d"
RESULT_SHA = "aced5fa7bf60786ee6e2ad31f68dea60f82bc01374696d4431b668e721186b58"


def prepare_pinned(source, root):
    source, root = Path(source), Path(root)
    pin = root.parent.parent / ("dual_recovery_" + PIN) / "a"
    prior = pin / "attempts" / ("restore_" + PIN[:12])
    need(source == _paths(root) and pin != root and file_sha(_file(pin / RECEIPT)) == PIN_SHA,
         "Wrong historical A55 pin")
    accepted = read(_file(prior / "accepted.json"))
    need(accepted["status"] == "PASS" and accepted["step"] == 56 and accepted["revision"] == PIN
         and accepted["id"] == "3275991.pbs1" and accepted["sampler_match"] is True
         and accepted["result_sha"] == file_sha(_file(prior / "result.json")) == RESULT_SHA,
         "Unverified prior dual A56 result")
    old = read(pin / RECEIPT)
    evidence = _evidence(pin, source)
    need(old["root"] == str(pin) and old["status"] == "PASS" and old["schema"] == SCHEMA
         and all(old[k] == v for k, v in evidence.items()), "Stale A55 proof")
    with lock(root.parent / "dual_snapshot.lock"):
        need(not root.exists(), "Existing efficiency diagnostic")
        with tempfile.TemporaryDirectory(dir=root.parent, prefix=".bench_a55_") as tmp:
            stage = Path(tmp)
            for name in ("source_plan.json", "agent.yaml", "cpu_preflight.json", _update_path(evidence)):
                _private(pin / name, stage / name)
            links = _link_checkpoint(pin, stage)
            need(all(old[k] == v for k, v in links.items()) and _evidence(stage, source) == evidence,
                 "Changed A55 snapshot during benchmark pin")
            write(stage / RECEIPT, dict(schema=SCHEMA, status="PASS", root=str(root), at_utc=now(),
                                       origin_sha=PIN_SHA, origin_job=accepted["id"], **links, **evidence))
            stage.rename(root)
    return verify(root)
