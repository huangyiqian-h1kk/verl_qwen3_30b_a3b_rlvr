"""Pin a sealed checkpoint in a private T4 run, or promote its latest successor.

The caller controls PBS ownership and the writer leases. Both checkpoint locks
protect the compare-and-swap against seal/prune. Only native files and the
sampler payload share inodes. The destination never writes to those inodes.
"""
from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import uuid

from . import checkpoint as ck
from .curriculum import digest
from .pbs import check, lock, read, stamp, write


@contextmanager
def _locked(source, target, identity, responses, *, initialize):
    src = Path(source).resolve(strict=True)
    dst = Path(target).resolve(strict=not initialize)
    check(not Path(source).is_symlink() and not Path(target).is_symlink()
          and src != dst and src / "checkpoints" not in dst.parents
          and dst / "checkpoints" not in src.parents
          and dst != src / "checkpoints" and src != dst / "checkpoints", "unsafe run paths")
    check((src / "checkpoints" / ck.LEDGER).is_file(), "missing source ledger")
    a, b = ck._directory(src), ck._directory(dst)
    check(not a.samefile(b) and a.stat().st_dev == b.stat().st_dev,
          "distinct runs on one filesystem required")
    with ExitStack() as stack:
        for base in sorted((a, b)):
            check(not any((base / name).is_symlink() for name in (ck.LEDGER, ".d3.lock"))
                  and not (base.parent / "recipe.json").is_symlink(), "unsafe control path")
            stack.enter_context(lock(base / ".d3.lock", wait=True))
        recipe = read(src / "recipe.json")
        check(recipe and recipe["responses"] == responses and digest(recipe) == identity,
              "source recipe mismatch")
        original = ck._ledger(a, identity, responses)
        data = ck._ledger(b, identity, responses)
        latest = ck._latest(a, original)
        _valid(latest, identity, responses)
        if initialize and not (dst / "recipe.json").exists():
            check(not data["saves"], "missing destination recipe")
            write(dst / "recipe.json", recipe)
        check(read(dst / "recipe.json") == recipe, "destination recipe mismatch")
        yield a, original, latest, b, data


def _valid(proof, identity, responses):
    check(proof and proof["status"] == "PASS" and proof["identity"] == identity
          and proof["responses"] == responses and proof["sampler_recipe"] and proof["sampler_history"]
          and 2 <= proof["next_rollout_id"] == proof["rollout_id"] + 1 <= 200
          and proof["optimizer_updates"] == proof["next_rollout_id"] * responses
          and proof["checkpoint_identity"] == digest({k: v for k, v in proof.items()
                                                       if k != "checkpoint_identity"}),
          "invalid sealed checkpoint")


def _links(source, folder, proof):
    """Resume interrupted link creation only when existing files are our exact inodes."""
    parents = {folder}
    for rel in proof["files"]:
        path = folder / rel
        parent = folder
        for part in Path(rel).parts[:-1]:
            parent = parent / part
            check(not parent.is_symlink(), "unsafe payload directory")
            if parent not in parents:
                parent.mkdir(exist_ok=True)
                parents.add(parent)
        if path.exists() or path.is_symlink():
            check(not path.is_symlink() and path.samefile(source / rel), "conflicting checkpoint file")
        else:
            os.link(source / rel, path, follow_symlinks=False)
    for parent in parents:
        fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    write(folder / ck.TRACKER, str(proof["rollout_id"]) + "\n")
    check(ck._inventory(folder, proof["rollout_id"]) == proof["files"], "payload mismatch")


def _publish(base, data, proof, parent, kind):
    source = Path(proof["load"])
    transfer = dict(kind=kind, source=str(source), checkpoint_identity=proof["checkpoint_identity"])
    save = ck._attempt(base, base / ("t4_" + kind + "_" + proof["checkpoint_identity"]))
    owner = data["saves"].get(save.name)
    if owner is None:
        check(not save.exists(), "unregistered transfer directory")
        owner = dict(save=str(save), token=uuid.uuid4().hex, identity=data["identity"],
                     responses=data["responses"], parent=parent, transfer=transfer, **stamp())
        # Register a resumable staging area first, without changing recovery or
        # the active writer. Uncommitted directories are never --load targets.
        data["saves"][save.name] = owner
        write(base / ck.LEDGER, data)
    check(owner["transfer"] == transfer and owner["parent"] == parent
          and owner["save"] == str(save), "conflicting transfer")
    save.mkdir(exist_ok=True)
    check(not (save / ck.OWNER).is_symlink(), "unsafe owner")
    if not (save / ck.OWNER).exists():
        write(save / ck.OWNER, owner)
    ck._owned(data, save)
    i = proof["rollout_id"]
    view = save / ck.VIEW / f"after_{i + 1:07d}"
    check(not view.parent.is_symlink() and not view.is_symlink(), "unsafe checkpoint view")
    view.mkdir(parents=True, exist_ok=True)
    for folder in (save, view):
        _links(source, folder, proof)
    local = dict(proof, load=str(view), parent=parent, transfer=transfer, **stamp())
    del local["checkpoint_identity"]
    local["checkpoint_identity"] = digest(local)
    write(view / "COMPLETE.json", local)
    entry = dict(attempt=save.name, rollout_id=i, digest=digest(local))
    ck._verify(base, data, entry)
    data["commits"].append(entry)
    data["active"] = None  # fence any retired writer, including a delayed seal
    if kind == "snapshot":
        data["t4_snapshot"] = dict(original=proof, pinned=local["checkpoint_identity"])
    write(base / ck.LEDGER, data)
    return local


def create_snapshot(source: Path, target: Path, *, identity: str, responses: int) -> dict:
    """Seed an isolated run once and return the original formal checkpoint proof."""
    with _locked(source, target, identity, responses, initialize=True) as (
            _, formal, proof, base, data):
        if "t4_snapshot" in data:
            pin = data["t4_snapshot"]
            original = pin["original"]
            _valid(original, identity, responses)
            check(any(e["digest"] == digest(original) for e in formal["commits"] + formal["retired"]),
                  "snapshot belongs to another run")
            current = ck._latest(base, data)
            check(current and current["checkpoint_identity"] == pin["pinned"], "snapshot has progressed")
            return original
        name = "t4_snapshot_" + proof["checkpoint_identity"]
        check(not data["commits"] and not data["retired"] and not data["active"]
              and not set(data["saves"]) - {name}, "non-empty snapshot run")
        _publish(base, data, proof, proof["checkpoint_identity"], "snapshot")
        return proof


def _descends(base, data, expected_target):
    """A pruned ancestor keeps its receipt, so verify the chain without reloading shards."""
    pin = data["t4_snapshot"]
    original = pin["original"]
    _valid(original, data["identity"], data["responses"])
    check(original["checkpoint_identity"] == expected_target, "candidate started from another checkpoint")
    commits = sorted(data["commits"] + data["retired"], key=lambda e: e["rollout_id"])
    previous = original
    for index, entry in enumerate(commits):
        save = ck._attempt(base, base / entry["attempt"])
        view = save / ck.VIEW / f'after_{entry["rollout_id"] + 1:07d}'
        check(view.resolve() == view, "unsafe ancestor path")
        proof = read(view / "COMPLETE.json")
        _valid(proof, data["identity"], data["responses"])
        check(digest(proof) == entry["digest"] and proof["load"] == str(view)
              and proof["rollout_id"] == entry["rollout_id"]
              and proof["parent"] == previous["checkpoint_identity"]
              and proof["sampler_recipe"] == previous["sampler_recipe"], "invalid candidate lineage")
        if index == 0:
            check(proof["checkpoint_identity"] == pin["pinned"] and proof["files"] == original["files"]
                  and proof["sampler_history"] == original["sampler_history"], "invalid pin")
        else:
            check(proof["rollout_id"] > previous["rollout_id"], "non-increasing candidate")
        previous = proof


def import_candidate(source: Path, target: Path, *, identity: str, responses: int,
                     expected_source: str, expected_target: str) -> dict:
    """Publish only the latest shadow commit. Caller has retired both writers."""
    with _locked(source, target, identity, responses, initialize=False) as (
            shadow, origin, proof, base, data):
        check(proof["checkpoint_identity"] == expected_source and "t4_snapshot" in origin,
              "wrong candidate checkpoint")
        current = ck._latest(base, data)
        _valid(current, identity, responses)
        transfer = dict(kind="import", source=proof["load"], checkpoint_identity=expected_source)
        if current.get("transfer") == transfer and current["parent"] == expected_target:
            return current  # lost acknowledgement after successful atomic publication
        check(current["checkpoint_identity"] == expected_target, "formal checkpoint changed")
        check(proof["next_rollout_id"] > current["next_rollout_id"], "no new rollout")
        _descends(shadow, origin, expected_target)
        return _publish(base, data, proof, expected_target, "import")


def retire_snapshot(run: Path, *, identity: str, responses: int, expected_source: str) -> list:
    """Fenced private trial only. Journal the verified hardlink sets before unlinking.

    The caller has retired the PBS writer and decided to discard this trial or
    already verified its adoption. Keep receipts and all uncommitted files.
    """
    path = Path(run)
    check(path.name == "shadow" and path.parent.name == "trial" and not path.is_symlink()
          and not path.parent.is_symlink(), "not a private trial/shadow run")
    base = path.resolve(strict=True) / "checkpoints"
    check(not base.is_symlink() and (base / ck.LEDGER).is_file()
          and not any((base / name).is_symlink() for name in (ck.LEDGER, ".d3.lock")),
          "missing or unsafe shadow ledger")
    with lock(base / ".d3.lock", wait=True):
        data = ck._ledger(base, identity, responses)
        pin = data.get("t4_snapshot")
        check(pin and digest(read(base.parent / "recipe.json")) == identity, "not a T4 snapshot")
        journal = data.get("t4_retirement")
        if journal is None:
            proof = ck._latest(base, data)
            check(proof and proof["checkpoint_identity"] == expected_source, "shadow checkpoint changed")
            _descends(base, data, pin["original"]["checkpoint_identity"])
            for entry in data["commits"]:
                proof = ck._verify(base, data, entry)
                save = ck._attempt(base, base / entry["attempt"])
                # The native and recovery names must still point to the same
                # regular inodes before we authorize retiring either name.
                check(ck._inventory(save, entry["rollout_id"]) == proof["files"],
                      "shadow native payload changed")
                data["retired"].append(dict(entry, retired=stamp()))
            from .trial_gc import archive_metadata
            archive_metadata(base, data)
            journal = dict(expected_source=expected_source, best=data.get("best"),
                           digests=[e["digest"] for e in data["retired"] if "cleared" not in e],
                           **stamp())
            data.update(t4_retirement=journal, active=None, commits=[], best=-1)
            write(base / ck.LEDGER, data)
        check(journal["expected_source"] == expected_source and not data["commits"]
              and data["active"] is None, "retirement identity mismatch")
        removed = []
        for entry in data["retired"]:
            if "cleared" in entry or entry["digest"] not in journal["digests"]:
                continue
            save = ck._attempt(base, base / entry["attempt"])
            ck._owned(data, save)
            i = entry["rollout_id"]
            view = save / ck.VIEW / f"after_{i + 1:07d}"
            check(view.resolve() == view and not (view / "COMPLETE.json").is_symlink(),
                  "unsafe retirement view")
            proof = read(view / "COMPLETE.json")
            check(proof and digest(proof) == entry["digest"] and proof["load"] == str(view)
                  and proof["rollout_id"] == i, "invalid retirement receipt")
            entries = []
            for root in (view, save):
                for rel, record in proof["files"].items():
                    item = root / rel
                    check(not Path(rel).is_absolute() and ".." not in Path(rel).parts
                          and item.parent.resolve() == item.parent
                          and (rel == ck._sampler(i) or rel.startswith(ck._native(i) + "/")),
                          "unsafe retirement path")
                    entries.append((item, record))
            ck._clear(entries)
            entry["cleared"] = stamp()
            write(base / ck.LEDGER, data)
            removed.append(i)
        return removed
