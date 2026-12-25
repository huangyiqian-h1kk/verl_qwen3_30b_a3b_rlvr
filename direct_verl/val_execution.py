"""Bind the fast validation runtime to the original three-node Direct trajectories.

CPU preparation writes only the execution record. It never starts training,
selects a checkpoint, authorizes rollout, or changes the source controller.
"""
import argparse
import os
from pathlib import Path
import re
import sys

from d4_teachers.common import digest, file_sha, lock, need, now, read, write
from . import control, plan
from .control_worker import DUAL_SPOT_NAMES, DUAL_TRAIN_NAMES, THREE_NAMES, THREE_PREFIX, THREE_SCHEMA, allocation
from .scale_rollout import DUAL_FIRST_STEP
from .val_replay import SOURCE

SCHEMA = "direct-fast-validation-execution-v1"
# Frozen plan.json file digests from the original 3-node campaign registration.
PLAN_SHA = {
    "a": "48a56729543291f569b13bfab63c1232660b443ead257c1986e3bca67d09e35a",
    "b": "d7ef3978d4e9e8fcf4b78108ba2e8fbe64cff28aa434c26cb0a0a905a31eb0d1",
    "probe": "5f587647aae5763b57947bbce87dbaa86aeaed1c0640cb09dd3300ac9a5f02a4",
}


def _paths(root, execution):
    release = plan.RELEASE
    base = release.parents[1] / "campaigns"
    need(root.name in ("a", "b") and release.parent.name == "releases"
         and re.fullmatch("[a-f0-9]{40}", release.name) and release.name != SOURCE
         and root == base / (THREE_PREFIX + SOURCE) / root.name
         and execution == base / ("fast_validation_" + release.name) / root.name
         and root.resolve(strict=True) == root and execution.resolve() == execution
         and (release / "RELEASE_SHA").read_text().strip() == release.name,
         "Unexpected fast-validation root or release")


def _source_digest(release):
    # Recalculate plan.sources for the previous release without importing or
    # writing to that release, or changing the current process's plan.RELEASE.
    return digest(dict(joint=plan.joint.sources(release), direct={
        str(p.relative_to(release)): file_sha(p) for p in sorted((release / "direct_verl").rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts}))


def _calibration(root, original):
    probe = root.parent / "probe"
    state = read(probe / "guardian/state.json")
    p = read(probe / "plan.json")
    need(p["root"] == original["probe_root"] == str(probe)
         and p["release"] == original["release"] and p["revision"] == SOURCE
         and p["sources"] == original["sources"] and p["arm"] == "probe"
         and state["plan_sha"] == file_sha(probe / "plan.json") == PLAN_SHA["probe"]
         and state["identity"] == p["identity"] and state["status"] == "DONE"
         and state["stage"] == "probe" and not state.get("job") and state["checkpoint"] == 0
         and set(state["passed"]) == {"probe"}, "Missing original calibration")
    proof = state["passed"]["probe"]
    need((proof["start"], proof["limit"], proof["checkpoint"]) == (0, 2, 0)
         and proof["job"]["queue"] == "spot" and proof["job"]["name"] == THREE_NAMES["probe"]["probe"]
         and proof["result_sha"] == original["probe_result_sha"], "Original probe binding changed")
    result = control._proof(probe, p, state["plan_sha"], "probe", proof)
    need(control._tau(result) == original["tau"], "Original calibration changed")


def _original(root, execution):
    _paths(root, execution)
    arm = root.name
    old = plan.RELEASE.parent / SOURCE
    need(not os.environ.get("D4_MOPD_EXECUTION_RECORD")
         and file_sha(root / "plan.json") == PLAN_SHA[arm], "Foreign Direct plan or execution override")
    p = read(root / "plan.json")
    need(p["root"] == str(root) and p["schema"] == THREE_SCHEMA and p["arm"] == arm
         and p["identity"] == digest({k: v for k, v in p.items() if k != "identity"})
         and p["release"] == str(old) and p["revision"] == SOURCE == (old / "RELEASE_SHA").read_text().strip()
         and p["sources"] == _source_digest(old) and p["python"] == sys.executable
         and p["manifest_id"] == plan.joint.MANIFEST_ID and p["manifest_sha"] == file_sha(p["manifest"])
         and (root / "agent.yaml").read_text() == plan.joint.AGENT, "Original Direct inputs changed")
    cpu = read(root / "cpu_preflight.json")
    need(cpu["status"] == "PASS" and cpu["identity"] == p["identity"] and cpu["reward"]["status"] == "PASS"
         and cpu["pins"] == plan.pins(p["verl_src"]) and cpu["replay"]["arm"] == arm
         and cpu["replay"]["sampler_identity"] == p["sampler_identity"] and cpu["replay"]["steps"] == 41,
         "Missing original CPU proof")
    plan.validate_three_configs(cpu["configs"], arm)
    _calibration(root, p)
    return p, cpu


def _binding(root, execution, p):
    return dict(schema=SCHEMA, status="PASS", execution=str(execution), root=str(root), arm=p["arm"],
                identity=p["identity"], sampler_identity=p["sampler_identity"], tau=p["tau"],
                probe_result_sha=p["probe_result_sha"], plan_sha=PLAN_SHA[p["arm"]],
                cpu_sha=file_sha(root / "cpu_preflight.json"), config_sha=file_sha(root / "cpu_config_3n_200.yaml"),
                original_sources=p["sources"], original_revision=SOURCE, revision=plan.RELEASE.name,
                release=str(plan.RELEASE), sources=plan.sources(), fast_validation=True)


def _build(p, binding, folder, start, *, queue="spot", dual_training=False, optimized_dual=False):
    need(queue in ("spot", "reserved") and type(dual_training) is bool and "dual_training" not in p
         and type(optimized_dual) is bool and "optimized_dual" not in p
         and (not optimized_dual or dual_training and queue == "spot"),
         "Unknown fast-validation queue or layout")
    req = dict(p, execution=binding["execution"], revision=binding["revision"], release=binding["release"],
               sources=binding["sources"], plan_sha=binding["plan_sha"], fast_validation=True,
               folder=str(folder), start=start, queue=queue, stage="train", nodes=3, hours=24, limit=200,
               job_name=THREE_NAMES[p["arm"]]["train"] + ("r" if queue == "reserved" else ""))
    if dual_training:
        req.update(dual_training=True, nodes=2, job_name=DUAL_TRAIN_NAMES[p["arm"]])
        if optimized_dual:
            req.update(optimized_dual=True, job_name=DUAL_SPOT_NAMES[p["arm"]])
    allocation(req)
    return req


def _native(m, req, cpu):
    from d4_mopd.preflight import validate_native_config
    from omegaconf import OmegaConf
    from . import scale_topology
    root = Path(req["root"])
    # Original config is from the exact same 8->200 production segment. Keep
    # the old CPU-only placeholder path so the diff needs no path exemptions.
    previous = OmegaConf.load(root / "cpu_config_3n_200.yaml")
    old = cpu["configs"]["3n_200"]
    recipe = digest({key: OmegaConf.to_container(value, resolve=True) for key, value in (
        ("actor", previous.actor_rollout_ref.actor), ("model", previous.actor_rollout_ref.model),
        ("data", previous.data), ("distillation", previous.distillation))})
    need(recipe == old["recipe"] and previous.data.val_batch_size == 8, "Original CPU recipe mismatch")
    expected = OmegaConf.to_container(previous, resolve=False)
    expected["data"]["val_batch_size"] = 1024
    expected["reward"]["custom_reward_function"]["path"] = "pkg://direct_verl.val_verifier"
    expected["reward"]["num_workers"] = 8
    expected["actor_rollout_ref"]["rollout"]["disable_log_stats"] = False
    expected["mopd"]["fast_validation"] = True
    nodes = 3
    if req.get("dual_training"):
        nodes, _ = allocation(req)
        # Same CPU placeholder basename keeps the NCCL group identical. The
        # dual validator requires even a dry run to live under attempts/.
        expected["trainer"]["validation_data_dir"] = str(root / "attempts/cpu_config_3n_200/validation_generations")
        expected["mopd"].update(three_spot=False, dual_training=True, scale_nodes=2, segment_start=DUAL_FIRST_STEP[req["arm"]])
        if req.get("optimized_dual"):
            expected["mopd"]["optimized_dual"] = True
    with scale_topology.install():
        cfg = plan.compose(m, req)
        checks = validate_native_config(cfg)
        need(scale_topology.validate_config(cfg) == nodes and not cfg.trainer.val_only
             and all(old[k] == v for k, v in checks.items()), "Changed native training configuration")
        actual = digest(OmegaConf.to_container(cfg, resolve=False))
        need(actual == digest(expected), "Unexpected change outside the validation and layout settings")
    return dict(checks, original_recipe=recipe, config_digest=actual, val_batch_size=1024, nodes=nodes,
                student_replicas=nodes * 2, train_batch_size=cfg.data.train_batch_size,
                context=cfg.actor_rollout_ref.rollout.max_model_len, rollouts=cfg.actor_rollout_ref.rollout.n)


def _check_dual_config(config, dual):
    need(isinstance(dual, dict) and isinstance(dual.get("config_digest"), str)
         and re.fullmatch("[a-f0-9]{64}", dual["config_digest"])
         and config.get("config_digest") != dual["config_digest"]
         and dual == dict(config, nodes=2, student_replicas=4, config_digest=dual["config_digest"])
         and (config.get("nodes"), config.get("student_replicas"), config.get("train_batch_size"),
              config.get("context"), config.get("rollouts"), config.get("val_batch_size")) ==
             (3, 6, 2048, 65536, 1, 1024), "Missing or inconsistent Direct two-node CPU proof")


def _preflight(root, p, cpu, binding):
    from d4_mopd import assets, preflight, spec
    from d4_mopd.cpu_replay import compiler_runtime
    _, runtime = compiler_runtime()
    m = assets.verify(p["manifest"])
    need(m["identity"] == p["manifest_id"] and m["spec"] == spec.load_spec()
         and m["python"] == sys.executable and m["verl_src"] == p["verl_src"], "Changed source manifest")
    need(preflight.environment(gpu_packages=True) == cpu["versions"], "Changed native environment")
    preflight.require_native_abi(preflight.native_abi())
    sys.path.insert(1, p["verl_src"])
    from .trainer import Runner
    from .val_verifier import compute_score
    need(callable(Runner) and callable(compute_score), "Missing native validation adapter")
    req = _build(p, binding, root / "attempts" / "cpu_config_3n_200", 8)
    # Preserve the original CPU config placeholder, never used as a job.
    req["folder"] = str(root / "cpu_config_3n_200")
    checks = _native(m, req, cpu)
    dual = _build(p, binding, root / "attempts" / "cpu_config_3n_200", DUAL_FIRST_STEP[p["arm"]],
                  queue="reserved", dual_training=True)
    proof = _native(m, dual, cpu)
    _check_dual_config(checks, proof)
    optimized = _build(p, binding, root / "attempts" / "cpu_config_3n_200", DUAL_FIRST_STEP[p["arm"]],
                       queue="spot", dual_training=True, optimized_dual=True)
    optimized_proof = _native(m, optimized, cpu)
    _check_dual_config(checks, optimized_proof)
    need(optimized_proof["config_digest"] != proof["config_digest"], "Missing SPOT configuration change")
    checks["dual_config"] = proof
    checks["optimized_config"] = optimized_proof
    need(compiler_runtime()[1] == runtime, "Compiler runtime changed during preflight")
    return checks


def prepare(root: Path, execution: Path) -> dict:
    root, execution = Path(root), Path(execution)
    _paths(root, execution)
    path = execution / "execution.json"
    with lock(execution / "prepare.lock"):
        need(not path.exists() and not path.is_symlink(), "Existing fast-validation execution")
        p, cpu = _original(root, execution)
        binding = _binding(root, execution, p)
        config = _preflight(root, p, cpu, binding)
        need(binding == _binding(root, execution, p), "Execution inputs changed during preflight")
        # Preserve the exact three-node configuration used by queued SPOT jobs.
        dual = config.pop("dual_config", None)
        optimized = config.pop("optimized_config", None)
        record = dict(binding, config=config, versions=cpu["versions"], at_utc=now())
        if dual is not None:
            record["dual_config"] = dual
        if optimized is not None:
            record["optimized_config"] = optimized
        write(path, dict(record, sha256=digest(record)))
        return read(path)


def request(execution: Path, folder: Path, start: int, *, queue="spot", dual_training=False,
            optimized_dual=False) -> dict:
    execution, folder = Path(execution), Path(folder)
    root = plan.RELEASE.parents[1] / "campaigns" / (THREE_PREFIX + SOURCE) / execution.name
    _paths(root, execution)
    path = execution / "execution.json"
    need(path.resolve(strict=True) == path and folder.resolve() == folder
         and folder.parent == root / "attempts" and re.fullmatch("[a-f0-9]{32}", folder.name),
         "Invalid execution or attempt location")
    record = read(path)
    need(record.pop("sha256") == digest(record), "Fast-validation receipt changed")
    p, cpu = _original(root, execution)
    binding = _binding(root, execution, p)
    need(all(record[k] == v for k, v in binding.items()) and record["versions"] == cpu["versions"]
         and record["config"]["original_recipe"] == cpu["configs"]["3n_200"]["recipe"]
         and record["config"]["val_batch_size"] == 1024, "Stale fast-validation CPU receipt")
    req = _build(p, binding, folder, start, queue=queue, dual_training=dual_training, optimized_dual=optimized_dual)
    if dual_training:
        _check_dual_config(record["config"], record.get("dual_config"))
    if optimized_dual:
        _check_dual_config(record["config"], record.get("optimized_config"))
        need(record["optimized_config"]["config_digest"] != record["dual_config"]["config_digest"],
             "Duplicate SPOT and Reserved configuration")
    return dict(req, execution_sha=file_sha(path))


def verify_request(req: dict) -> None:
    args = (Path(req["execution"]), Path(req["folder"]), req["start"])
    if "optimized_dual" in req:
        expected = request(*args, queue="spot", dual_training=True, optimized_dual=True)
    elif "dual_training" in req:
        expected = request(*args, queue="reserved", dual_training=True)
    else:
        expected = request(*args, queue="reserved") if req.get("queue") == "reserved" else request(*args)
    need(digest(req) == digest(expected), "Foreign fast-validation request")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("execution", type=Path)
    args = parser.parse_args()
    print("Prepared Direct fast-validation execution", prepare(args.root, args.execution), flush=True)
