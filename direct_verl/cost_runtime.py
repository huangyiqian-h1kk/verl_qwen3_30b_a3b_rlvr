"""Run the isolated SPOT / Reserved cost comparison through the existing node launcher.

This entry point deliberately bypasses formal latest-checkpoint discovery,
recovery, selection, cleanup and validation. All receipts use the private
attempt, including the final sample prepared but never generated.
"""
import os
from pathlib import Path
import time

from d3_verl import plan as joint
from d4_mopd import phase_runtime
from d4_teachers.common import digest, file_sha, need, now, read, write
from . import cost_topology as topology


def compose(m, req):
    case, method = req["cost_case"], req["cost_method"]
    start, prior = topology.restore_segment(req)
    need(all(Path(req[k]).is_absolute() for k in ("cost_history", "cost_checkpoint", "root", "folder"))
         and not any(req.get(k) for k in
             ("dual_recovery", "dual_training", "validation_only", "optimized_dual")),
         "Cost configuration cannot be combined with training or diagnostic requests")
    # The data layer uses d3_r1's explicit-count check for every draw, including
    # fixed Mix draws. The case and measured sampler clock stay separate.
    common = dict(identity=req["identity"], control_root=req["root"], upstream=req["upstream"],
                  segment_start=req["start"], segment_limit=req["limit"],
                  sampler_identity=req["sampler_identity"])
    if case == "single":
        from d4_mopd.config import compose as base
        cfg = base(m, joint.ARM, req["root"], qualification=False, execution_profile=phase_runtime.PROFILE)
        cfg.mopd.update(common)
    else:
        cfg = joint.compose(m, req)
    cfg.mopd.update(dict(segment_start=start, cost_resume_step=start, cost_resume_folder=prior,
                         cost_queue=req.get("queue", "spot"), cost_case=case, cost_method=method,
                         cost_helper=method in topology.HELPER,
                         cost_checkpoint=req["cost_checkpoint"], cost_history=req["cost_history"]))
    cfg.trainer.project_name = "0390_mopd_cost"
    cfg.trainer.experiment_name = "cost_" + case + "_" + method
    cfg.trainer.validation_data_dir = str(Path(req["folder"]) / "unused_validation")
    cfg.trainer.val_before_train = False
    cfg.trainer.save_freq = cfg.trainer.test_freq = -1
    if case != "single":
        topology.scale_topology.configure(cfg, 2)
    topology.validate(cfg)
    return cfg


def dispatch(action, path, req, rank):
    from .cost_control import inputs
    inputs(req)
    root, folder = Path(req["root"]), Path(req["folder"])
    topology.restore_segment(req)
    need(action in ("gpu-node", "execute") and folder / "request.json" == path
         and folder.resolve(strict=True) == folder and folder.parent == root / "attempts"
         and os.environ["D4_MOPD_ATTEMPT"] == folder.name,
         "Unbound cost attempt")
    owner = read(folder / "owner.json")
    need(owner["id"] == os.environ["PBS_JOBID"] and owner["request_sha"] == file_sha(path),
         "Cost attempt owner mismatch")
    if action == "gpu-node":
        from d4_mopd.preflight import gpu_node
        need(type(rank) is int and rank in range(req["nodes"]), "Unexpected cost GPU rank")
        return gpu_node(req["manifest"], folder, rank)
    need(rank is None, "Only rank zero launches the cost driver")
    return execute(req)


def execute(req):
    from d4_mopd.job_exit_v2 import failure_record
    from d4_training_continuation.common import locked
    root, folder = Path(req["root"]), Path(req["folder"])
    with locked(root / "writer.lock"):
        path = folder / "result.json"
        need(not path.exists() and not (root / "STOP").exists()
             and not any((root / "checkpoints").glob("global_step_*")),
             "Used, stopped, or non-isolated cost destination")
        try:
            write(path, dict(status="RUNNING", identity=req["identity"], at_utc=now()))
            result = _execute(req, root, folder)
            write(path, result)
            return result
        except BaseException as exc:
            write(path, failure_record(exc, req["identity"]))
            raise


def _yielded(req, folder):
    from .cost_checkpoint import latest
    record, saved = read(folder / "yield.json"), latest(req)
    need(req["queue"] == "reserved" and saved and record["identity"] == req["identity"]
         and record["attempt"] == saved["attempt"] == folder.name
         and record["step"] == saved["step"] < req["limit"]
         and not (folder / "driver_done.json").exists()
         and not (folder / "cost_summary.json").exists(), "Unverified benchmark handoff")
    return dict(status="YIELDED", identity=req["identity"], start=req["start"], step=saved["step"],
                cost_case=req["cost_case"], cost_method=req["cost_method"], nodes=req["nodes"], at_utc=now())


def _execute(req, root, folder):
    import ray
    from omegaconf import OmegaConf
    from verl.trainer.main_ppo import run_ppo
    from d4_mopd.assets import verify
    from d4_mopd.preflight import validate_native_config
    from d4_mopd.profile_report import memory_summary
    from .cost_trainer import Runner

    manifest = verify(req["manifest"])
    cfg = compose(manifest, req)
    with topology.install(cfg):
        validate_native_config(cfg)
    OmegaConf.save(cfg, folder / "resolved.yaml")
    env = {k: os.environ[k] for k in ("PYTHONPATH", "D4_MOPD_ATTEMPT", "HF_HUB_OFFLINE",
           "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "VLLM_ALLOW_LONG_MAX_MODEL_LEN",
           "CUDA_DEVICE_MAX_CONNECTIONS")}
    n = req["nodes"]
    ray.init(address=os.environ["RAY_ADDRESS"], runtime_env={"env_vars": env})
    try:
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            live = [r for r in ray.nodes() if r["Alive"]]
            if len(live) == n and all(r["Resources"].get("GPU") == 8 for r in live):
                break
            time.sleep(2)
        else:
            raise RuntimeError(f"Expected {n} dedicated 8-GPU cost nodes")
        cpu = read(root / "cpu_preflight.json")
        for rank in range(n):
            proof = read(folder / f"gpu_node_{rank}.json")
            need(proof["rank"] == rank and proof["status"] == cpu["status"] == "PASS"
                 and proof["identity"] == manifest["identity"] and proof["versions"] == cpu["versions"],
                 "Missing or mismatched GPU preflight")
        run_ppo(cfg, Runner)
        if (folder / "yield.json").exists():
            return _yielded(req, folder)
        driver = read(folder / "driver_done.json")
        need(driver["identity"] == req["identity"] and driver["start"] == req["start"]
             and driver["step"] == req["limit"] and driver["summary_sha256"] == digest(read(folder / "cost_summary.json"))
             and not any((root / "checkpoints").glob("global_step_*")),
             "Unexpected cost run endpoint or checkpoint write")
        trace = topology.verify_trace(req)
        return dict(status="PASS", identity=req["identity"], start=req["start"], step=driver["step"],
                    cost_case=req["cost_case"], cost_method=req["cost_method"], nodes=n,
                    at_utc=now(), trace=trace,
                    physical_gpu_memory=memory_summary(folder, n, max_age_seconds=60))
    finally:
        ray.shutdown()
