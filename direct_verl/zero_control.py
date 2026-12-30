"""Accept only one cold-start batch and a complete, paired, read-only probe."""
from pathlib import Path

from d3_mopd.pbs import check, read, sha
from d4_teachers.common import digest
from . import h35_control, pack22_math, pack22_trace, scale_engine

SCHEMA = "direct-pack0-k1-training-route-v1"


def assert_empty_state(root):
    target = root / "checkpoints"
    check(root.name == "a0" and root.resolve() == root and not target.is_symlink()
          and (not target.exists() or target.is_dir() and not any(target.iterdir()))
          and not (root/"h35.json").exists() and not (root/"h35.json").is_symlink()
          and not (root/"validation").exists(), "Unexpected checkpoint or foreign diagnostic state")


def verify_cache(root, cache):
    from d3_mopd.curriculum import digest as draw_digest
    from .p01_rollout import _read
    folder = root / "rollout"
    hashes, ids = [], []
    for index in range(2048):
        meta, _, row_sha = _read(folder / f"{index:04d}.bin")
        check(meta["row"] == index and meta["case"] == "a0" and meta["version"] == 0,
              "Wrong rollout row or student version")
        hashes.append(row_sha)
        ids.append(meta["sample_id"])
    header, _, sig = _read(folder / "scores.bin")
    check(draw_digest(hashes) == cache["batch_sha256"] and draw_digest(ids) == cache["ordered_ids"]
          and sig == cache["scores_sha256"] and header == {k:v for k,v in cache.items() if k != "scores_sha256"},
          "Changed rollout or teacher scores")


def verify_rounds(root, grad, attempt):
    rows, info = grad["rounds"], grad["inputs"]
    folder = root / "grad"
    saved = read(folder / "inputs.json")
    coverage = pack22_trace.zero_coverage(folder, info)
    check(info["schema"] == pack22_trace.ZERO_SCHEMA and info["weight_step"] == 0
          and info["modes"] == list(pack22_math.ROUNDS) and len(info["shards"]) == 8
          and all(info[k] == v for k,v in coverage.items())
          and saved["binding"] == digest(info) == grad["binding"] and saved["attempt"] == attempt
          and all(saved[k] == v for k,v in info.items())
          and saved["run"] == rows["natural"]["run"]
          and grad["summary"] == pack22_math.assess(rows) and "adam" not in grad,
          "Invalid released-weight gradient evidence")
    marker = read(folder / "factorial.json")
    check(marker == dict(run=rows["mixed"]["run"], checksums={
            k: rows[k]["checksum"] for k in pack22_math.CELLS}), "Missing paired intervention block")
    for mode in pack22_math.ROUNDS[1:]:
        row = rows[mode]
        reference = read(folder / "references" / digest(row["run"]) / "natural.json")
        check(reference["status"] == "PASS" and reference["binding"] == grad["binding"]
              and reference["run"] == row["run"] and reference["mode"] == "natural"
              and reference["checksum"] == row["paired_reference"] ==
              digest({k:v for k,v in reference.items() if k != "checksum"}),
              "Stale reference for " + mode)
    h35_control.verify_factorial(root, grad)


def verify(req, draw):
    from .dual_forward import verify_receipt
    root, f = Path(req["root"]), Path(req["folder"])
    identity = req["identity"]
    verify_receipt(f, identity, step=1, optimized_dual=True, p01="a0")
    resume, state, driver, result, sync, measurement, routes = [
        read(f / (k + ".json")) for k in ("resume","curriculum_resume","driver_done","result",
                                          "sync_0","h35_measurement","routes")]
    grad, cache = read(root / "grad/result.json"), read(root / "rollout/complete.json")
    direct = measurement["direct"]
    metrics = direct["metrics"]
    check(req["schema"] == SCHEMA and req["p01"] == driver["p01"] == cache["case"] == "a0"
          and req["start"] == resume["step"] == state["step"] == driver["start"] == driver["weight_step"]
          == sync["step"] == 0 and resume["model_optimizer_scheduler_rng_and_loader"] is False
          and resume["checkpoint"] is None and resume["identity"] == state["identity"] == identity
          and driver["terminal_draw"] == 2048 and sync["replicas"] == 4
          and driver["identity"] == result["identity"] == measurement["identity"] == sync["identity"] == identity
          and req["limit"] == driver["step"] == result["step"] == measurement["step"] == grad["step"]
          == cache["step"] == 1 and state["sampler"] == draw["sampler"] and cache["rows"] == 2048
          and cache["ordered_ids"] == draw["ordered_ids"] and measurement["draw"] ==
          {k:draw[k] for k in ("ordered_ids","ratios","counts")}
          and sync["status"] == result["status"] == measurement["verifier"]["status"] ==
          direct["status"] == grad["status"] == routes["status"] == "PASS"
          and driver["optimizer_steps"] == measurement["optimizer_steps"] == metrics["optimizer_steps"]
          == metrics["scheduler_steps"] == 0 and metrics["h35_no_update"] == 1
          and not any(f.glob("update_*.json")) and not (f / "sync_1.json").exists()
          and sha(root / "rollout/complete.json") == grad["inputs"]["rollout"], "Released-weight measurement failed")
    scale_engine.verify_shared_reward(f, identity, 1, metrics)
    verify_rounds(root, grad, f.name)
    # Re-read cache hashes on final acceptance only. Fresh a0 has no earlier
    # signed cache to link against, so check each row against the bound draw.
    verify_cache(root, cache)
    return dict(step=1, weight_step=0, optimizer_steps=0, case="a0", revision=req["revision"],
                grad_sha=sha(root / "grad/result.json"), route_sha=sha(f / "routes.json"),
                measurement_sha=sha(f / "h35_measurement.json"), rollout_sha=grad["inputs"]["rollout"],
                status="PASS")
