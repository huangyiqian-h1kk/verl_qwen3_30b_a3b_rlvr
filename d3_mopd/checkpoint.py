"""Commit matched Slime/Megatron and D3 sampler state under the arm's writer lease.

The driver's --save is a fresh run/checkpoints/<attempt>. A native tracker in
there is never used for --load. The only commit point is a durable, atomic
replacement of the arm ledger, after verification of a separate hardlink view
with its own tracker. Thus neither a later partial save nor a stale attempt can
change recovery. No PyTorch import on the login node is required.
"""
import json
import os
from pathlib import Path
import pickletools
import re
import stat
import uuid
import zipfile

from .curriculum import digest, DOMAINS
from .pbs import check, lock, read, sha, stamp, write


SCHEMA = "0390-d3-checkpoints-v1"
TRACKER = "latest_checkpointed_iteration.txt"
LEDGER = ".d3-ledger.json"
OWNER = ".d3-owner.json"
VIEW = ".d3-views"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,160}")


def _directory(run):
    base = Path(run).resolve() / "checkpoints"
    base.mkdir(parents=True, exist_ok=True)
    check(not base.is_symlink(), "symlinked checkpoint directory")
    return base


def _ledger(base, identity, responses):
    check(isinstance(identity, str) and identity.strip(), "missing experiment identity")
    check(type(responses) is int and responses in (1, 4), "invalid R")
    binding = dict(schema=SCHEMA, root=str(base), identity=identity, responses=responses)
    data = read(base / LEDGER)
    if data is None:
        check(not any(base.glob("*/" + OWNER)), "missing checkpoint ledger")
        return dict(binding, saves={}, active=None, commits=[], retired=[])
    check(all(data[k] == v for k, v in binding.items()), "checkpoint lineage mismatch")
    return data


def _attempt(base, save):
    path = Path(save).absolute()
    check(".." not in path.parts and path.parent.resolve() == base
          and NAME.fullmatch(path.name) and not path.is_symlink(),
          "save must be run/checkpoints/<unique-attempt>")
    return base / path.name


def _owned(data, save):
    binding = data["saves"].get(save.name)
    check(binding and read(save / OWNER) == binding and binding["save"] == str(save)
          and not (save / OWNER).is_symlink(), "unowned save directory")
    return binding


def _native(i):
    return f"iter_{i:07d}"


def _sampler(i):
    return f"rollout/global_dataset_state_dict_{i}.pt"


def _file(path):
    attrs = path.lstat()
    check(stat.S_ISREG(attrs.st_mode), f"unsafe checkpoint entry {path}")
    # Rehash small control files and detect replacement, growth or truncation of
    # model shards without streaming hundreds of GB on every login-node check.
    return dict(bytes=attrs.st_size, inode=attrs.st_ino, mtime_ns=attrs.st_mtime_ns,
                sha256=sha(path) if attrs.st_size <= 16 * 1024**2 else None)


def _files(path):
    check(path.is_dir() and not path.is_symlink(), f"missing or unsafe {path}")
    for item in sorted(path.iterdir()):
        if item.is_dir() and not item.is_symlink():
            yield from _files(item)
        else:
            yield item


def _inventory(root, i):
    model = root / _native(i)
    sampler = root / _sampler(i)
    check(not sampler.parent.is_symlink(), "symlinked sampler directory")
    paths = list(_files(model)) + [sampler]
    return {str(p.relative_to(root)): _file(p) for p in paths}


def _check_tracker(folder, i):
    path = folder / TRACKER
    check(path.is_file() and not path.is_symlink() and path.read_text().strip() == str(i),
          "wrong Megatron tracker")


def _check_native(model):
    """Inspect the local, synchronous native torch_dist save before publication."""
    try:
        from torch.distributed.checkpoint import FileSystemReader
    except ImportError:  # older CPU test installations
        from torch.distributed._shard.checkpoint import FileSystemReader

    for name in (".metadata", "common.pt", "metadata.json"):
        path = model / name
        check(path.is_file() and path.stat().st_size > 0, "missing Megatron " + name)
    check(read(model / "metadata.json").get("sharded_backend") == "torch_dist",
          "expected Megatron torch_dist")
    metadata = FileSystemReader(str(model)).read_metadata()
    check(metadata.storage_data, "empty native shard table")
    for item in metadata.storage_data.values():
        relative = Path(item.relative_path)
        check(len(relative.parts) == 1 and relative.suffix == ".distcp", "invalid shard path")
        path = model / relative
        check(path.is_file() and item.offset >= 0 and item.length > 0
              and path.stat().st_size >= item.offset + item.length, "missing or truncated native shard")
    keys = set(metadata.state_dict_metadata)
    check(any("weight" in k and "optimizer" not in k for k in keys), "missing student weights")
    check(any("optimizer" in k for k in keys), "missing optimizer shards")
    # Avoid unpickling arbitrary saved trainer arguments to check common keys.
    with zipfile.ZipFile(model / "common.pt") as packed:
        blobs = [p for p in packed.namelist() if p.endswith("/data.pkl")]
        check(len(blobs) == 1, "malformed Megatron common state")
        strings = {v for _, v, _ in pickletools.genops(packed.read(blobs[0])) if isinstance(v, str)}
    check("iteration" in strings and strings.intersection({"opt_param_scheduler", "lr_scheduler"}),
          "missing iteration or optimizer scheduler")
    check("rng_state" in strings or any("rng_state" in k for k in keys)
          or any(p.name.startswith("rng_state") for p in model.iterdir()), "missing RNG state")


def _check_sampler(path, i, data, previous):
    import torch
    wrapper = torch.load(path, map_location="cpu", weights_only=True)
    state = json.loads(wrapper["state_json"])
    check(wrapper["sha256"] == digest(state), "sampler digest mismatch")
    recipe, history = state["recipe"], state["history"]
    r = data["responses"]
    check(recipe["identity"] == data["identity"] and recipe["responses"] == r
          and recipe["batch"] == 2048 and recipe["seed"] == 42, "sampler recipe mismatch")
    check(len(history) == i + 1 and state["sample_group_index"] == 2048 * (i + 1)
          and state["sample_index"] == 2048 * r * (i + 1), "sampler cursor mismatch")
    check(state["watcher"] and set(state["offset"]) == set(state["epoch"]) == set(DOMAINS),
          "missing curriculum or domain cursors")
    for index, item in enumerate(history):
        draw, obs = item["draw"], item["observation"]
        check(draw["identity"] == obs["identity"] == data["identity"]
              and draw["rollout_id"] == obs["rollout_id"] == index
              and draw["responses"] == obs["responses"] and set(obs["kl"]) == set(DOMAINS)
              and set(draw["responses"]) == set(DOMAINS)
              and sum(draw["responses"].values()) == 2048 * r, "incomplete sampler history")
    if previous:
        check(previous["sampler_recipe"] == digest(recipe) and
              previous["sampler_history"] == digest(history[:previous["next_rollout_id"]]),
              "sampler history diverged from previous commit")
    return dict(sampler_recipe=digest(recipe), sampler_history=digest(history))


def _verify(base, data, entry):
    save = _attempt(base, base / entry["attempt"])
    _owned(data, save)
    i = entry["rollout_id"]
    view = save / VIEW / f"after_{i + 1:07d}"
    check(not view.is_symlink() and not view.parent.is_symlink(), "unsafe view")
    proof = read(view / "COMPLETE.json")
    check(proof and digest(proof) == entry["digest"] and proof["load"] == str(view)
          and proof["identity"] == data["identity"] and proof["responses"] == data["responses"]
          and proof["rollout_id"] == i, "invalid checkpoint receipt")
    _check_tracker(view, i)
    check(_inventory(view, i) == proof["files"], "committed checkpoint changed")
    return proof


def _latest(base, data):
    if not data["commits"]:
        return None
    return _verify(base, data, data["commits"][-1])


def recover(run, *, identity, responses):
    """Fail closed on a damaged commit. Never follow a native mutable tracker."""
    base = _directory(run)
    with lock(base / ".d3.lock", wait=True):
        return _latest(base, _ledger(base, identity, responses))


def begin(run, save, *, identity, responses):
    """Fence the previous attempt. Call once under the guardian's writer lease."""
    base = _directory(run)
    with lock(base / ".d3.lock", wait=True):
        data = _ledger(base, identity, responses)
        previous = _latest(base, data)
        save = _attempt(base, save)
        check(save.name not in data["saves"], "attempt already registered")
        save.mkdir(exist_ok=True)
        check(not any(save.iterdir()), "expected empty save directory")
        if not (base / LEDGER).exists():
            write(base / LEDGER, data)
        owner = dict(save=str(save), token=uuid.uuid4().hex, identity=identity, responses=responses,
                     parent=previous["checkpoint_identity"] if previous else None, **stamp())
        write(save / OWNER, owner)
        data["saves"][save.name] = owner
        data["active"] = save.name
        write(base / LEDGER, data)
        return previous


def seal(run, save, rollout_id, *, identity, responses):
    """After synchronous actor_model.save_model and ray.get(sampler.save)."""
    base = _directory(run)
    i = rollout_id
    check(type(i) is int and 1 <= i < 10**7, "first native save requires at least two rollouts")
    with lock(base / ".d3.lock", wait=True):
        data = _ledger(base, identity, responses)
        save = _attempt(base, save)
        _owned(data, save)
        check(data["active"] == save.name, "stale writer")
        previous = _latest(base, data)
        check(not previous or i > previous["rollout_id"], "non-increasing checkpoint")
        _check_tracker(save, i)
        files = _inventory(save, i)
        _check_native(save / _native(i))
        sampler = _check_sampler(save / _sampler(i), i, data, previous)
        folder = save / VIEW
        check(not folder.is_symlink(), "symlinked view root")
        view = folder / f"after_{i + 1:07d}"
        view.mkdir(parents=True)
        for rel in files:
            target = view / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(save / rel, target, follow_symlinks=False)
        write(view / TRACKER, str(i) + "\n")
        proof = dict(status="PASS", identity=identity, responses=responses, rollout_id=i,
                     next_rollout_id=i + 1, optimizer_updates=(i + 1) * responses,
                     load=str(view), files=files, bytes=sum(f["bytes"] for f in files.values()),
                     parent=previous["checkpoint_identity"] if previous else None, **sampler, **stamp())
        proof["checkpoint_identity"] = digest(proof)
        write(view / "COMPLETE.json", proof)
        entry = dict(attempt=save.name, rollout_id=i, digest=digest(proof))
        _check_tracker(save, i)
        _verify(base, data, entry)
        data["commits"].append(entry)
        write(base / LEDGER, data)
        return proof


def _clear(entries):
    """Delete only the files itemized in a durable retirement receipt."""
    for path, recorded in entries:
        if not path.exists() and not path.is_symlink():
            continue
        check(_file(path) == recorded, "refusing to delete a replaced file")
        path.unlink()


def prune(run, *, identity, responses, best=None):
    """Retain last two + best zero-based rollout ID. -1 selects the HF base.

    Call only under the writer lease after scoring and persisting best. If not
    specified, retain the previously pinned best. Keep receipts permanently.
    """
    base = _directory(run)
    with lock(base / ".d3.lock", wait=True):
        data = _ledger(base, identity, responses)
        if not data["commits"]:
            return []
        if best is None:
            best = data.get("best", -1)
        check(type(best) is int and (best == -1 or any(
            e["rollout_id"] == best for e in data["commits"])), "unknown best checkpoint")
        keep = {e["rollout_id"] for e in data["commits"][-2:]} | {best}
        data["best"] = best
        for entry in data["commits"]:
            proof = _verify(base, data, entry)
            if entry["rollout_id"] not in keep:
                # Both source and linked names must be ours before retirement.
                save = base / entry["attempt"]
                check(_inventory(save, entry["rollout_id"]) == proof["files"],
                      "changed native checkpoint, refusing retirement")
                data["retired"].append(dict(entry, retired=stamp()))
        data["commits"] = [e for e in data["commits"] if e["rollout_id"] in keep]
        write(base / LEDGER, data)
        removed = []
        for entry in data["retired"]:
            if "cleared" in entry:
                continue
            save = _attempt(base, base / entry["attempt"])
            _owned(data, save)
            i = entry["rollout_id"]
            view = save / VIEW / f"after_{i + 1:07d}"
            check(not view.parent.is_symlink() and not view.is_symlink(), "unsafe retired view")
            proof = read(view / "COMPLETE.json")
            check(proof and digest(proof) == entry["digest"], "retirement receipt changed")
            for root in (view, save):
                for rel in proof["files"]:
                    path = root / rel
                    check(path.parent.resolve() == path.parent, "symlink in retirement path")
                _clear((root / rel, record) for rel, record in proof["files"].items())
            entry.update(cleared=stamp())
            removed.append(i)
            write(base / LEDGER, data)
        return removed


def discard_partial(run, save, *, identity, responses):
    """Explicit cleanup of a previously fenced, inactive --save attempt.

    Keep the tracker and manifests for diagnosis. A subsequent begin() must
    already have fenced this directory. Never infer ownership from an ID alone.
    """
    base = _directory(run)
    with lock(base / ".d3.lock", wait=True):
        data = _ledger(base, identity, responses)
        save = _attempt(base, save)
        _owned(data, save)
        check(data["active"] != save.name, "cannot clean active save")
        committed = {e["rollout_id"] for e in data["commits"] + data["retired"]
                     if e["attempt"] == save.name}
        paths = []
        for root in (save / VIEW, save / "rollout"):
            check(not root.is_symlink(), "unsafe attempt directory")
        for path in save.glob("iter_*"):
            if re.fullmatch("iter_[0-9]{7}", path.name) and int(path.name[5:]) not in committed:
                paths.extend(_files(path))
        for path in (save / "rollout").glob("global_dataset_state_dict_*.pt"):
            matched = re.fullmatch(r"global_dataset_state_dict_(\d+)\.pt", path.name)
            if matched and int(matched[1]) not in committed:
                paths.append(path)
        for root in (save / VIEW).glob("after_*"):
            if re.fullmatch("after_[0-9]{7}", root.name) and int(root.name[6:]) - 1 not in committed:
                paths.extend(p for p in _files(root) if p.name not in (TRACKER, "COMPLETE.json"))
        if not paths:
            return []
        check(all(path.name in (".metadata", "metadata.json", "common.pt", ".metadata.tmp")
                  or path.suffix in (".pt", ".distcp") for path in paths),
              "unknown partial file, review manually")
        inventory = {str(p.relative_to(save)): _file(p) for p in paths}
        write(save / (".d3-partial-" + uuid.uuid4().hex + ".json"),
              dict(files=inventory, owner=data["saves"][save.name], **stamp()))
        _clear((save / rel, recorded) for rel, recorded in inventory.items())
        return list(inventory)
