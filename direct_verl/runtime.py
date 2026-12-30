"""Direct R1: preflight, loss-isolated diagnostic and training execution."""
import argparse
import json
import os
from pathlib import Path
import time

from d4_teachers.common import file_sha, need, now, read, write
from . import PROBES, SCALE
from .control_worker import three_spot
from .plan import compose, prepare, request_nodes, verify_plan
from .receipts import latest, verify_pass


def execute(req):
    from d4_mopd.job_exit_v2 import failure_record
    from d4_training_continuation.common import locked
    root, folder = Path(req["root"]), Path(req["folder"])
    with locked(root / "writer.lock"):
        try:
            write(folder / "result.json", dict(status="RUNNING", identity=req["identity"], at_utc=now()))
            _execute(req, root, folder)
            if req.get("p01"):
                from .p01_control import verify_results
                verify_results(req)
            elif not req.get("validation_only"):
                verify_pass(req)
        except BaseException as exc:
            write(folder / "result.json", failure_record(exc, req["identity"]))
            raise


def _execute(req, root, folder):
    import ray
    from omegaconf import OmegaConf
    from verl.trainer.main_ppo import run_ppo
    from d4_mopd.assets import verify
    from d4_mopd.preflight import validate_native_config
    from d4_mopd.profile_report import memory_summary
    from .trainer import Runner
    m = verify(req["manifest"])
    if req.get("p01") == "a0":
        from .p01_rollout import _context
        need(_context() == (root / "rollout", "a0", 0) and (req["start"], req["limit"]) == (0, 1)
             and not any((root / "checkpoints").glob("global_step_*")),
             "Expected an isolated initial-weight run without checkpoints")
    need(latest(root, req) == req["start"] and not (root / "STOP").exists(), "Unexpected launch state")
    for path in (root / "checkpoints").glob("global_step_*"):
        if path.is_dir() and not (path / "mopd_complete.json").exists():
            dest = folder / "incomplete_checkpoints" / path.name
            dest.parent.mkdir(exist_ok=True)
            path.rename(dest)
    cfg = compose(m, req)
    validate_native_config(cfg)
    OmegaConf.save(cfg, folder / "resolved.yaml")
    env = {k:os.environ[k] for k in ("PYTHONPATH","D4_MOPD_ATTEMPT","HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE",
                                      "HF_DATASETS_OFFLINE","VLLM_ALLOW_LONG_MAX_MODEL_LEN","CUDA_DEVICE_MAX_CONNECTIONS")}
    if req.get("p01"):
        env.update({k: os.environ[k] for k in ("DIRECT_P01_DIR","DIRECT_P01_CASE")})
    if req.get("validation_only") or req.get("dual_recovery"):
        diagnostics = folder / "math_diagnostics"
        diagnostics.mkdir(exist_ok=True)
        env["D4_VAL_REPLAY_MATH"] = str(diagnostics)
    ray.init(address=os.environ["RAY_ADDRESS"], runtime_env={"env_vars":env})
    try:
        expected_nodes = request_nodes(req)
        deadline = time.monotonic()+900
        while time.monotonic()<deadline:
            nodes = [n for n in ray.nodes() if n["Alive"]]
            if len(nodes)==expected_nodes and all(n["Resources"].get("GPU")==8 for n in nodes):
                break
            time.sleep(2)
        else:
            raise RuntimeError(f"Expected {expected_nodes} exclusive 8-GPU Ray nodes")
        for rank in range(expected_nodes):
            proof = read(folder / f"gpu_node_{rank}.json")
            need(proof["status"] == "PASS" and proof["identity"] == m["identity"] and
                 proof["versions"] == read(root / ("preflight_" + req["revision"][:8] + ".json"
                      if req.get("validation_only") else "cpu_preflight.json"))["versions"], "GPU preflight missing")
        run_ppo(cfg, Runner)
        driver = read(folder / "driver_done.json")
        result = dict(status="PASS", identity=req["identity"], step=driver["step"], start=req["start"],
                      at_utc=now(), physical_gpu_memory=memory_summary(folder, expected_nodes, max_age_seconds=60))
        if req.get("p01"):
            from .p01_routes import compare_sides
            report = compare_sides(root)
            need(report["status"] == "PASS", "Cross-side route check failed")
            write(folder / "routes.json", report)
        if req.get("validation_only"):
            from .val_replay import finalize
            result.update(finalize(req, driver))
        if "handoff_to_nodes" in driver:
            result["handoff_to_nodes"] = driver["handoff_to_nodes"]
        if req["arm"] in SCALE:
            result["scale_nodes"] = expected_nodes
        elif req["arm"] in PROBES:
            result["tau"] = read(folder / "update_2.json")["direct"]["probe_tau"]
        if result["step"] == 200:
            result["selection"] = read(root / "best_validation.json")
        write(folder / "result.json", result)
    finally:
        ray.shutdown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare","gpu-node","execute"])
    for arg in ("root","manifest","upstream","peer","request"):
        parser.add_argument("--"+arg,type=Path)
    parser.add_argument("--rank",type=int)
    a = parser.parse_args()
    if a.action == "prepare":
        print(json.dumps(prepare(a.root,a.manifest,a.upstream,a.peer),indent=2))
        return
    req = read(a.request)
    root, folder = Path(req["root"]), Path(req["folder"])
    if req.get("p01"):
        from .p01_control import verify_worker
        verify_worker(req)
        plan = {}
    elif req.get("dual_recovery"):
        from .dual_recovery import verify_worker
        verify_worker(req)
        plan = {}
    elif req.get("fast_validation"):
        from .val_execution import verify_request
        if req.get("queue") == "reserved" or req.get("optimized_dual"):
            from .priority_worker import verify_grant
        else:
            from .val_continue import verify_grant
        verify_request(req)
        verify_grant(req)
        plan = {}
    elif req.get("validation_only"):
        from .val_replay import verify_replay
        verify_replay(req)
        plan = {}
    else:
        plan = read(root / "plan.json")
        verify_plan(root, plan)
    owner = read(folder / "owner.json")
    need(all(req[k]==v for k,v in plan.items()) and folder / "request.json" == a.request and
         os.environ["PBS_JOBID"] == owner["id"] and owner["request_sha"] == file_sha(a.request) and
         os.environ["D4_MOPD_ATTEMPT"] == folder.name, "Unbound MPI request")
    if req.get("p01"):
        need(request_nodes(req) == 2, "Wrong diagnostic allocation")
    elif req.get("dual_recovery"):
        need(request_nodes(req) == 2, "Wrong dual recovery allocation")
    elif req.get("validation_only"):
        need(request_nodes(req) == 3, "Expected three validation nodes")
    elif req.get("dual_training"):
        need(three_spot(req) and req["arm"] in ("a", "b")
             and req["queue"] == ("spot" if req.get("optimized_dual") else "reserved")
             and request_nodes(req) == 2, "Wrong formal Direct allocation")
    elif three_spot(req):
        need(request_nodes(req) == 3 and (req["queue"] == "spot" or
             (req["queue"] == "reserved" and req.get("fast_validation") is True)), "Wrong three-node execution")
    elif req["arm"] not in PROBES:
        from .calibration import eligible
        need(request_nodes(req) in eligible(root.parent), "Requested Direct layout has not passed its GPU probe")
    if a.action == "gpu-node":
        from d4_mopd.preflight import gpu_node
        need(a.rank in range(request_nodes(req)), "GPU rank outside allocation")
        gpu_node(req["manifest"], folder, a.rank)
    else:
        execute(req)


if __name__ == "__main__":
    main()
