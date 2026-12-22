"""Pin Direct B step 50 for one isolated two-node restore.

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

SCHEMA = "direct-b-dual-restore-snapshot-v1"
CP = Path("checkpoints/global_step_50")
RECEIPT = "dual_snapshot.json"


def _paths(root):
    release = plan.RELEASE
    base = release.parents[1]
    need(release.parent.name == "releases" and re.fullmatch("[0-9a-f]{40}", release.name)
         and (release / "RELEASE_SHA").read_text().strip() == release.name
         and root == base / "diagnostics" / ("dual_recovery_" + release.name) / "b"
         and root.resolve() == root, "Unsafe two-node diagnostic destination")
    return base / "campaigns" / (THREE_PREFIX + val_execution.SOURCE) / "b"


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
    need(file_sha(folder / "source_plan.json") == val_execution.PLAN_SHA["b"]
         and p["revision"] == val_execution.SOURCE and p["arm"] == "b" and p["root"] == str(source)
         and p["identity"] == digest({k: v for k, v in p.items() if k != "identity"})
         and cpu["status"] == "PASS" and cpu["identity"] == p["identity"]
         and cpu["replay"]["sampler_identity"] == p["sampler_identity"]
         and _file(folder / "agent.yaml").read_text() == plan.joint.AGENT,
         "Unbound Direct B source or CPU preparation")
    return p


def _update_path(proof):
    name = proof["source_attempt"]
    need(re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,127}", name), "Invalid step 50 source attempt")
    return Path("attempts") / name / "update_50.json"


def _evidence(folder, source):
    p = _inputs(folder, source)
    cp = folder / CP
    need(cp.resolve(strict=True) == cp and list(cp.parent.iterdir()) == [cp]
         and not any(x.is_symlink() for x in cp.rglob("*"))
         and receipts.latest(folder, p) == 50, "Unexpected two-node checkpoint")
    proof = receipts.boundary(folder, p, 50)
    marker = read(cp / "mopd_complete.json")
    path = _file(folder / _update_path(proof))
    row = read(path)
    means = _means(row, p["identity"], 50)
    state = json.loads(proof["sampler"]["state_json"])
    obs = row["curriculum"]
    need(obs["step"] == 50 and obs["next_ratios"] == state["ratios"]
         and all(obs[k] == state["history"][-1][k] for k in ("influence", "ordered_ids")),
         "Step 50 update disagrees with checkpoint curriculum")
    return dict(source=str(source), source_attempt=proof["source_attempt"], step=50, arm="b",
                identity=p["identity"], sampler_identity=p["sampler_identity"],
                sampler_sha=proof["sampler"]["sha256"], checkpoint_identity=digest(marker),
                plan_sha=file_sha(folder / "source_plan.json"), cpu_sha=file_sha(folder / "cpu_preflight.json"),
                update_sha=file_sha(path), response_means=means)


def prepare(source, root):
    source, root = Path(source), Path(root)
    need(source == _paths(root) and source.resolve(strict=True) == source,
         "Expected original Direct B training directory")
    with lock(root.parent / "dual_snapshot.lock"):
        need(not root.exists() or (root.is_dir() and not any(root.iterdir())), "Existing diagnostic data")
        # Publish all files together. A failed link or concurrent source prune
        # leaves no usable half-checkpoint and only our private names are removed.
        with tempfile.TemporaryDirectory(dir=root.parent, prefix=".pin_b50_") as tmp:
            stage = Path(tmp)
            for name in ("plan.json", "agent.yaml", "cpu_preflight.json"):
                _private(source / name, stage / ("source_plan.json" if name == "plan.json" else name))
            p = _inputs(stage, source)
            ref = checkpoints.evaluation_reference(source / "checkpoints", p["identity"], "direct_b",
                                                   50, p["sampler_identity"])
            proof = receipts.boundary(source, p, 50)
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
        need(req["root"] == str(root) and req["start"] == 50 and req.get("dual_recovery") is True
             and req["nodes"] == 2 and req["queue"] == "reserved"
             and all(req[k] == record[k] for k in ("identity", "arm", "sampler_identity")),
             "Request does not match the isolated Direct B snapshot")
    return record
