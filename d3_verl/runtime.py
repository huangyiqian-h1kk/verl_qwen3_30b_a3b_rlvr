"""D³ R1 admission, native GPU launch and read-only handoff verification."""
import argparse
import json
import math
import os
from pathlib import Path
import time

from d4_mopd import checkpoints
from d4_mopd.metrics import SELECTION_KEY
from d4_teachers.common import need, now, read, write
from .plan import ARM, compose, prepare, verify_plan


def boundary(root, plan, step):
    folder = Path(root) / "checkpoints" / f"global_step_{step}"
    proof, commit = read(folder / "d3.json"), read(folder / "mopd_complete.json")
    s = proof["sampler"]
    need(commit["identity"] == proof["identity"] == plan["identity"] and commit["status"] == "PASS"
         and commit["arm"] == ARM and commit["step"] == proof["step"] == step and 0 < step <= 200
         and (step in (4, 8) or (step >= 10 and step % 5 == 0))
         and commit["resumed_from"] == proof["loaded_step"]
         and commit["sampler_identity"] == s["identity"] == plan["sampler_identity"]
         and s["cursor"] == 2048 * step, "Incomplete or foreign D3 checkpoint")
    state = json.loads(s["state_json"])
    from d3_mopd.curriculum import digest as state_digest
    need(state_digest(state) == s["sha256"] and state["cursor"] == s["cursor"]
         and len(state["history"]) == step and state["identity"] == s["identity"],
         "Inconsistent D3 sampler history")
    if step in (4,8):
        need(proof["loaded_step"] == step-4, "Qualification requires 0->4 and 4->8")
    return proof


def latest(root, plan):
    folder = checkpoints.latest(Path(root) / "checkpoints", plan["identity"], ARM, plan["sampler_identity"])
    if folder is None:
        return 0
    step = read(folder / "mopd_complete.json")["step"]
    boundary(root, plan, step)
    return step


def verify_trace(folder, identity, start, end, *, sync_end=None):
    events = [json.loads(line) for line in (folder / "phase_events.jsonl").read_text().splitlines()]
    checked = [e for e in events if e["event"] == "VERIFIED"]
    need(any(e["stage"] == "joint_placement" for e in checked), "Missing two-node placement proof")
    versions = {e["step"]:e["versions"] for e in checked if e["stage"] == "joint_versions"}
    routing = [e for e in checked if e["stage"] == "joint_dispatch" and not e["validation"]]
    need([e["step"] for e in routing] == list(range(start+1, end+1)), "Lost or repeated training draw")
    for step in range(start, (sync_end if sync_end is not None else end)+1):
        need(versions.get(step) == [[i,step] for i in range(4)], "Missing version proof")
        sync = read(folder / f"sync_{step}.json")
        need(sync["status"] == "PASS" and sync["identity"] == identity and sync["step"] == step,
             "Missing synchronous rollout commit")
    for e in routing:
        counts = e["prompts_by_replica"]
        step = e["step"]
        need(len(counts) == 4 and min(counts)>0 and sum(counts) == 2048 and e["weight_step"] == step-1,
             "Stale or incomplete dual generation")
        upd = read(folder / f"update_{step}.json")
        obs = upd["curriculum"]
        need(upd["identity"] == identity and upd["step"] == obs["step"] == step
             and upd["optimizer_updates_per_rollout_batch"] == 1 and sum(obs["counts"].values()) == 2048
             and len(obs["kl"]) == 4 and all(math.isfinite(x) for x in obs["kl"].values()),
             "Missing D3 update or nonfinite KL")


def verify_pass(req):
    root, folder = Path(req["root"]), Path(req["folder"])
    identity, start, end = req["identity"], req["start"], req["limit"]
    need(latest(root, req) == end, "Missing final checkpoint")
    proof = boundary(root, req, end)
    result, driver = read(folder / "result.json"), read(folder / "driver_done.json")
    resume, replay = read(folder / "resume.json"), read(folder / "curriculum_resume.json")
    need(result["status"] == "PASS" and result["step"] == driver["step"] == end
         and identity == result["identity"] == resume["identity"] == replay["identity"] == driver["identity"]
         and resume["step"] == replay["step"] == driver["start"] == start
         and resume["model_optimizer_scheduler_rng_and_loader"] is bool(start)
         and driver["sampler"] == proof["sampler"]["sha256"], "Incomplete continuation evidence")
    if start and end <= 8:
        need(replay["sampler"] == boundary(root, req, start)["sampler"]["sha256"],
             "Qualification sampler changed across restart")
    verify_trace(folder, identity, start, end)
    if end in (4,8):
        original = root / "attempts" / proof["source_attempt"]
        need(original.parent == root / "attempts", "Invalid checkpoint origin")
        source = read(original / "request.json")
        need(source["start"] == end-4 and source["limit"] == end and source["identity"] == identity,
             "Wrong qualification source")
        # A PBS interruption after save can be recovered by synchronizing all
        # four replicas in a fresh process. Its past draws must still be proven.
        if original != folder:
            verify_trace(original, identity, end-4, end, sync_end=end-1)
            final = read(original / f"update_{end}.json")
            need(final["step"] == end and final["identity"] == identity, "Missing final update")
        if end == 8:
            prior = boundary(root, req, 4)
            need(prior["source_attempt"] != proof["source_attempt"] and
                 read(original / "curriculum_resume.json")["sampler"] == prior["sampler"]["sha256"],
                 "Fourth-step restart did not restore the original sampler")
    for step in range(0, end+1, 10):
        evaluation = read(root / "validation" / f"step_{step}.json")
        need(evaluation["identity"] == identity and evaluation["status"] == "PASS" and
             evaluation["step"] == step and evaluation["arm"] == ARM and
             math.isfinite(evaluation["metrics"][SELECTION_KEY]), "Missing official validation")
    nodes = result["physical_gpu_memory"]["nodes"]
    need(len(nodes) == 2 and all(len(n["devices"]) == 8 for n in nodes), "Missing GPU telemetry")


def execute(req):
    from d4_mopd.job_exit_v2 import failure_record
    from d4_training_continuation.common import locked
    root, folder = Path(req["root"]), Path(req["folder"])
    with locked(root / "writer.lock"):
        try:
            write(folder / "result.json", dict(status="RUNNING", identity=req["identity"], at_utc=now()))
            _execute(req, root, folder)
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
    ray.init(address=os.environ["RAY_ADDRESS"], runtime_env={"env_vars":env})
    try:
        deadline = time.monotonic()+900
        while time.monotonic()<deadline:
            nodes = [n for n in ray.nodes() if n["Alive"]]
            if len(nodes)==2 and all(n["Resources"].get("GPU")==8 for n in nodes):
                break
            time.sleep(2)
        else:
            raise RuntimeError("Two exclusive 8-GPU Ray nodes did not register")
        for rank in range(2):
            proof = read(folder / f"gpu_node_{rank}.json")
            need(proof["status"] == "PASS" and proof["identity"] == m["identity"] and
                 proof["versions"] == read(root / "cpu_preflight.json")["versions"], "GPU preflight missing")
        run_ppo(cfg, Runner)
        result = dict(status="PASS", identity=req["identity"], step=req["limit"], start=req["start"],
                      at_utc=now(), physical_gpu_memory=memory_summary(folder, 2, max_age_seconds=60))
        if req["limit"] == 200:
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
    plan = read(root / "plan.json")
    verify_plan(root, plan)
    need(all(req[k]==v for k,v in plan.items()) and folder / "request.json" == a.request and
         os.environ["PBS_JOBID"] == read(folder / "owner.json")["id"] and
         os.environ["D4_MOPD_ATTEMPT"] == folder.name, "Unbound MPI request")
    if a.action == "gpu-node":
        from d4_mopd.preflight import gpu_node
        gpu_node(req["manifest"], folder, a.rank)
    else:
        execute(req)


if __name__ == "__main__":
    main()
