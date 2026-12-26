"""Private, transient, native Reserved checkpoints. No writes to Mix170 or formal paths."""
from pathlib import Path
import re
import shutil

from d3_mopd import pbs
from d4_mopd import checkpoints
from d4_teachers.common import digest, file_sha, need, read, write

START = 170
SAVE_MIN = 2_900_000_000_000
_TOKEN = re.compile("[a-f0-9]{32}")


def _root(req):
    root = Path(req["root"])
    need(root.is_absolute() and root.resolve(strict=True) == root and root.name == req["cost_case"]
         and root.parent.name == "verl_cost_" + req["revision"] and root.parent.parent.name == "diagnostics"
         and root.name in ("single", "dual", "vanilla", "d3") and req["start"] == START
         and req["limit"] == (174 if root.name in ("single", "dual") else 180)
         and re.fullmatch("[a-f0-9]{40}", req["revision"]), "Unbound private checkpoint root")
    return root


def _paths(req, token, step):
    root = _root(req)
    need(_TOKEN.fullmatch(token) and type(step) is int and START < step < req["limit"],
         "Bad recovery attempt or step")
    folder = root / "attempts" / token
    path = folder / "recovery" / f"global_step_{step}"
    need(folder.resolve(strict=True) == folder and path.resolve() == path, "Unsafe private path")
    original = read(folder / "request.json")
    need(all(original[k] == req[k] for k in ("identity", "root", "cost_case", "cost_method", "revision",
                                             "start", "limit", "cost_checkpoint", "cost_marker"))
         and original["queue"] == "reserved" and original["folder"] == str(folder), "Foreign checkpoint")
    return folder, path


def _receipts(folder, step):
    return {name: file_sha(folder / name)
            for k in range(START + 1, step + 1)
            for name in (f"update_{k}.json", f"cost_step_{k}.json", f"sync_{k}.json")}


def _validate(req, record):
    step = record["step"]
    folder, path = _paths(req, record["attempt"], step)
    need(record["identity"] == req["identity"] and record["folder"] == str(folder)
         and record["path"] == str(path) and record["receipts"] == _receipts(folder, step)
         and record["next_draw"] == read(folder / f"cost_step_{step}.json")["next_draw"]
         and record["next_draw"]["model_step"] == step+1
         and record["marker"] == file_sha(path / "mopd_complete.json"), "Changed private recovery receipt")
    proof = read(path / "mopd_complete.json")
    need(proof["step"] == step and proof["identity"] == req["identity"] and proof["status"] == "PASS"
         and proof["arm"] == "cost_" + req["cost_case"] and proof["contents"] == checkpoints.inventory(path)
         and not any(p.is_symlink() for p in path.rglob("*")), "Changed private checkpoint")
    checkpoints.validate_native(path, step)
    return record


def latest(req):
    root = _root(req)
    with pbs.lock(root / "publication.lock", wait=True):
        record = pbs.read(root / "recovery.json")
        return None if record is None else _validate(req, record)


def handoff(folder):
    root = folder.parent.parent
    return pbs.read(root / "handoff.json", {}).get("attempt") == folder.name


def stage(trainer, step):
    """Native save at the same safe, pre-weight-sync point as upstream verl."""
    import random
    import numpy as np
    import torch
    from d4_mopd.phase_runtime import assert_training_ready

    folder, c = trainer.folder, trainer.config.mopd
    req = read(folder / "request.json")
    root = _root(req)
    f, path = _paths(req, folder.name, step)
    need(folder == f and req["identity"] == c.identity and trainer.plan.completed == step
         and trainer.plan.pending is None and not path.exists()
         and not trainer.config.actor_rollout_ref.actor.checkpoint.get("async_save", False),
         "Unsafe checkpoint staging")
    assert_training_ready(trainer)
    with pbs.lock(root.parent / "save.lock", wait=True):
        try:
            capacity = pbs.PBS(folder / "commands.jsonl").storage()
            need(capacity["headroom"] >= SAVE_MIN, "Insufficient private checkpoint headroom")
        except (pbs.Unknown, RuntimeError, OSError, ValueError) as exc:
            pbs.event(folder / "commands.jsonl", "SAVE_DEFERRED", step=step, reason=str(exc))
            return None
        pbs.event(folder / "commands.jsonl", "STAGE_SAVE", step=step, capacity=capacity)
        path.mkdir(parents=True, exist_ok=False)
        trainer.actor_rollout_wg.save_checkpoint(str(path / "actor"), None, step, max_ckpt_to_keep=None)
        torch.save(trainer.train_dataloader.state_dict(), path / "data.pt")
        torch.save(dict(random=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state()),
                   path / "driver.pt")
        write(path / "sampler.json", trainer.plan.sampler.state_dict())
        checkpoints.commit(path, c.identity, "cost_" + req["cost_case"], step,
                           trainer.plan.sampler.identity, resumed_from=c.segment_start)
        return path


def _remove(req, token, step, reason):
    folder, path = _paths(req, token, step)
    if not path.exists():
        return
    need(path.is_dir() and not any(p.is_symlink() for p in path.rglob("*")), "Unsafe cleanup target")
    log = folder / "commands.jsonl"
    pbs.event(log, "PRIVATE_REMOVE", step=step, reason=reason, checkpoint=str(path))
    shutil.rmtree(path)
    pbs.event(log, "PRIVATE_REMOVED", step=step, reason=reason, checkpoint=str(path))


def publish(folder, step, draw):
    """Make a save visible only after sync, the next real draw and the whole partial trace."""
    from .cost_topology import verify_trace
    req = read(folder / "request.json")
    root = _root(req)
    f, path = _paths(req, folder.name, step)
    need(f == folder, "Unexpected publishing attempt")
    trace = verify_trace(req, end_step=step)
    rec = dict(identity=req["identity"], attempt=f.name, step=step, path=str(path), folder=str(f),
               next_draw=draw, marker=file_sha(path / "mopd_complete.json"),
               receipts=_receipts(f, step), trace=trace, **pbs.stamp())
    with pbs.lock(root / "publication.lock", wait=True):
        old = pbs.read(root / "recovery.json")
        need(old is None or old["step"] < step, "Repeated or regressing recovery boundary")
        _validate(req, rec)
        write(f / f"recovery_{step}.json", rec)
        write(root / "recovery.json", rec)
        if old is not None:
            _remove(req, old["attempt"], old["step"], "superseded")
    return rec


def _clean(req, final):
    root = _root(req)
    with pbs.lock(root / "writer.lock"), pbs.lock(root / "mpi.lock"), pbs.lock(root / "publication.lock"):
        current = pbs.read(root / "recovery.json")
        if final:
            done = read(root / "pass.json")
            need(done["state"] in pbs.TERMINAL and str(done["exit"]) == "0"
                 and _TOKEN.fullmatch(done["attempt"]), "No accepted final result")
            accepted = root / "attempts" / done["attempt"]
            need(accepted.resolve(strict=True) == accepted and read(accepted / "request.json")["identity"]
                 == req["identity"] and file_sha(accepted / "accepted.json") == done["accepted"],
                 "Wrong final receipt")
            if current:
                (root / "recovery.json").rename(root / "last_released_recovery.json")
        for f in (root / "attempts").iterdir():
            if not _TOKEN.fullmatch(f.name) or not (f / "recovery").is_dir():
                continue
            for step in range(START + 1, req["limit"]):
                if not final and current and (current["attempt"], current["step"]) == (f.name, step):
                    continue
                if (f / "recovery" / f"global_step_{step}").exists():
                    _remove(req, f.name, step, "accepted" if final else "unpublished")


def cleanup(req):
    _clean(req, True)


def cleanup_partial(req):
    _clean(req, False)


def prefix(folder, plan, start, prior):
    req = read(folder / "request.json")
    rec = latest(req)
    need(rec and rec["step"] == start and rec["folder"] == prior
         and rec["attempt"] != folder.name, "Changed recovery boundary")
    for name, fingerprint in rec["receipts"].items():
        if name == f"sync_{start}.json":
            continue
        dest = folder / name
        need(not dest.exists() and not dest.is_symlink(), "Repeated recovery import")
        shutil.copyfile(Path(prior) / name, dest)
        need(file_sha(dest) == fingerprint, "Changed recovery prefix")
    rows = [read(folder / f"update_{k}.json") for k in range(START + 1, start + 1)]
    plan.recover(rows, start)
    need(digest(plan.sampler.state_dict()) == digest(read(Path(rec["path"]) / "sampler.json")),
         "Cost sampler restore mismatch")
    return rec, [read(folder / f"cost_step_{k}.json") for k in range(START + 1, start + 1)]
