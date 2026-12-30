"""Immutable input adoption and acceptance for the isolated A10 projection job."""
from pathlib import Path
import os
import uuid

from d3_mopd.pbs import check, read, sha, write
from d4_teachers.common import digest, file_sha
from . import h35_math, pack22_math, pack22_trace, scale_engine

SCHEMA = "direct-pack22-a10-k1-training-route-v1"
PASS_SHA = "ff214de4d64bd7400b960c1f4c0cdbb6a291eefa7d9f1b5a27f2ef1ba5c6b2f9"
ORIGINAL = "e9fbb1c7c080ff14f8255291acfd2b73e91984e4b3211a54f611bf0107c6d013"
SCORES = "1acbb677050629496c29846cb53252b3df037fbfc26426a47968e379fad04478"


def link_cache(src, dst):
    """Publish only when all 2,050 regular files are linked. Never write through a link."""
    names = ["complete.json", "scores.bin"] + [f"{i:04d}.bin" for i in range(2048)]
    check(src.resolve(strict=True) == src and dst.resolve() == dst and src != dst, "Unsafe rollout path")
    create = not dst.exists()
    stage = dst.parent / (".rollout_" + uuid.uuid4().hex) if create else dst
    if create:
        stage.mkdir()
    for name in names:
        a, b = src / name, stage / name
        check(not a.is_symlink() and a.is_file() and a.stat().st_size > 0, "Missing input " + name)
        if create:
            os.link(a, b, follow_symlinks=False)
        check(not b.is_symlink() and a.samefile(b), "Replaced input " + name)
    check(set(names) == {f.name for f in stage.iterdir()}, "Unexpected cache entries")
    if create:
        stage.rename(dst)


def adopt(root, prior, rev, preview):
    from .p01_rollout import H35_ROLLOUT_SHA, _read
    from d3_mopd.curriculum import digest as draw_digest
    source = prior / "a10"
    check(source.resolve(strict=True) == source and root.name == "a10" and
          root.parent.name == "direct_pack22_" + rev and sha(source / "pass.json") == PASS_SHA,
          "Unbound A10 source")
    old = read(source / "pass.json")
    accepted = source / "attempts" / old["attempt"] / "accepted.json"
    check(sha(accepted) == old["accepted"] and old["id"] == "3316363.pbs1" and
          old["exit"] == "0" and old["state"] == "F", "Wrong source attempt")
    proof = read(accepted)["proof"]
    check(proof["status"] == "PASS" and proof["case"] == "a10" and proof["step"] == 11 and
          prior.name == "direct_p01_" + proof["revision"] and
          proof["grad_sha"] == sha(source / "grad/result.json") and
          sha(source / "grad/inputs.json") == ORIGINAL and
          proof["rollout_sha"] == H35_ROLLOUT_SHA == sha(source / "rollout/complete.json") and
          file_sha(source / "rollout/scores.bin") == SCORES, "Changed A10 inputs")
    original = read(source / "grad/inputs.json")
    cache = read(source / "rollout/complete.json")
    check(cache["ordered_ids"] == preview["ordered_ids"] and cache["rows"] == 2048
          and cache["response_tokens"] == 4592273 and original["rollout"] == H35_ROLLOUT_SHA
          and original["counts"] == list(h35_math.COUNTS), "Not the accepted A10 rollout")
    link_cache(source / "rollout", root / "rollout")
    rows = [_read(root / "rollout" / f"{i:04d}.bin")[2] for i in range(2048)]
    check(draw_digest(rows) == cache["batch_sha256"], "Corrupt A10 cache")
    spec = dict(schema=SCHEMA, source=str(source), job=old["id"], revision=rev,
                inputs=original, modes=list(pack22_math.ROUNDS), scores=SCORES)
    path = root / "h35.json"
    if not path.exists():
        write(path, spec)
    check(not path.is_symlink() and read(path) == spec, "Changed H35 binding")
    return sha(path)


def verify_rounds(root, grad):
    rows, info = grad["rounds"], grad["inputs"]
    original = read(root / "h35.json")["inputs"]
    check(all(info[k] == original[k] for k in ("case","step","counts","folds","rollout","shards"))
          and info["h35_sha256"] == sha(root / "h35.json") and info["modes"] == list(pack22_math.ROUNDS)
          and info["leaf_counts"] == [list(x) for x in h35_math.LEAF_COUNTS]
          and len(info["leaf_shards"]) == 8 and digest(info) == grad["binding"]
          and grad["summary"] == pack22_math.assess(rows) and "adam" not in grad, "Wrong Pack22 summary")
    verify_factorial(root, grad)


def verify_factorial(root, grad):
    rows = grad["rounds"]
    for mode, row in rows.items():
        files = [f"{mode}_{side}_{rank}.json" for side in ("g","h") for rank in range(8)]
        check(row["mode"] == mode and row["status"] == "PASS" and row["binding"] == grad["binding"]
              and read(root / "grad" / f"{mode}.json") == row
              and row["checksum"] == digest({k:v for k,v in row.items() if k != "checksum"})
              and row["routes"] == {p:sha(root / "grad" / p) for p in files}, "Invalid H35 round " + mode)
    check(grad["summary"]["single_factorial_run"]
          and grad["trace"] == pack22_trace.validate(root / "grad", rows),
          "Unpaired 2x2 cells or incomplete trace evidence")


def verify(req, draw):
    from .dual_forward import verify_receipt
    root, f = Path(req["root"]), Path(req["folder"])
    identity = req["identity"]
    verify_receipt(f, identity, step=11, optimized_dual=True, p01="a10")
    resume, state, driver, result, sync, measurement, routes = [
        read(f / (k + ".json")) for k in ("resume","curriculum_resume","driver_done","result",
                                          "sync_10","h35_measurement","routes")]
    grad, cache = read(root / "grad/result.json"), read(root / "rollout/complete.json")
    direct = measurement["direct"]
    metrics = direct["metrics"]
    check(req["schema"] == SCHEMA and req["p01"] == driver["p01"] == cache["case"] == "a10"
          and req["start"] == resume["step"] == state["step"] == driver["start"] == driver["weight_step"]
          == sync["step"] == 10 and resume["model_optimizer_scheduler_rng_and_loader"]
          and driver["terminal_draw"] == 11 * 2048 and sync["replicas"] == 4
          and driver["identity"] == result["identity"] == measurement["identity"] == sync["identity"] == identity
          and req["limit"] == driver["step"] == result["step"] == measurement["step"] == grad["step"]
          == cache["step"] == 11 and state["sampler"] == draw["sampler"] and cache["rows"] == 2048
          and cache["ordered_ids"] == draw["ordered_ids"] and measurement["draw"] ==
          {k:draw[k] for k in ("ordered_ids","ratios","counts")}
          and sync["status"] == result["status"] == measurement["verifier"]["status"] ==
          direct["status"] == grad["status"] == routes["status"] == "PASS"
          and driver["optimizer_steps"] == measurement["optimizer_steps"] == metrics["optimizer_steps"]
          == metrics["scheduler_steps"] == 0 and metrics["h35_no_update"] == 1
          and not any(f.glob("update_*.json")) and not (f / "sync_11.json").exists()
          and sha(root / "rollout/complete.json") == grad["inputs"]["rollout"], "H35 measurement failed")
    scale_engine.verify_shared_reward(f, identity, 11, metrics)
    verify_rounds(root, grad)
    return dict(step=11, weight_step=10, optimizer_steps=0, case="a10", revision=req["revision"],
                grad_sha=sha(root / "grad/result.json"), route_sha=sha(f / "routes.json"),
                measurement_sha=sha(f / "h35_measurement.json"), rollout_sha=grad["inputs"]["rollout"],
                status="PASS")
