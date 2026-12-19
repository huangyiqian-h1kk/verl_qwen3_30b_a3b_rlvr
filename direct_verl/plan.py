"""Freeze per-arm inputs and require a matching, independently verified probe."""
from pathlib import Path
import math
import os
import sys

from d4_teachers.common import digest, file_sha, need, now, read, write
from d4_mopd import assets, spec
from d3_verl import plan as joint, topology
from . import ARMS

RELEASE = Path(__file__).resolve().parents[1]
RESERVE = {"probe": 150_000_000_000, "a": 2_400_000_000_000, "b": 2_400_000_000_000}
PINS = {
    "workers/engine_workers.py":"23c8053c2b3c555de5b37fbe27b7be664cf5b884e6c64ea7be1cd85402b30dfe",
    "workers/engine/megatron/transformer_impl.py":"405dcf1962348a774efa006a08fe13176199fd5fcae1cf4e98b3cfb507b62cff",
    "trainer/ppo/ray_trainer.py":"eb41f99ccc66976eab14ebe35aa1aa5b7318e02469240ef1569ac4c884c94312",
    "utils/megatron_utils.py":"79610f306d5ca0b87f8bf0fad43cb60e7662b9facdf940f30ac590028ab67776",
}


def sources():
    return digest(dict(joint=joint.sources(RELEASE),
                       direct={str(p.relative_to(RELEASE)): file_sha(p)
                               for p in sorted((RELEASE / "direct_verl").rglob("*"))
                               if p.is_file() and "__pycache__" not in p.parts}))


def pins(verl_src):
    base = Path(verl_src) / "verl"
    for f, value in PINS.items():
        need(file_sha(base / f) == value, "Changed native actor source " + f)
    return {**topology.verify_upstream_contract(base), **PINS}


def compose(m, req):
    # Reuse only the generation/teacher layout and native K1/GPG recipe.
    c = joint.compose(m, req)
    arm = req["arm"]
    c.mopd.arm = c.trainer.experiment_name = "direct_" + arm
    c.trainer.project_name = "0390_direct_influence"
    c.mopd.direct_arm = arm
    c.mopd.direct_tau = req["tau"] if arm == "a" else 0.0
    if arm == "probe":
        c.trainer.val_before_train = False
        c.trainer.save_freq = -1
        c.trainer.test_freq = -1
    actor = c.actor_rollout_ref.actor
    loss = c.distillation.distillation_loss
    need(actor.loss_agg_mode == "seq-mean-token-mean" and actor.optim.lr == 1e-6
         and actor.use_dynamic_bsz and not actor.shuffle and loss.loss_mode == "k1"
         and not loss.use_task_rewards and loss.loss_max_clamp == 5.0, "Changed actor recipe")
    return c


def roots(base):
    return {a + "_root": str(base / a) for a in ARMS}


def binding(root, arm):
    if arm == "probe":
        return dict(tau=None, probe_result_sha=None)
    from .control import probe_binding
    p = root.parent / "probe"
    need(read(p / "plan.json")["release"] == str(RELEASE), "Foreign diagnostic release")
    b = probe_binding(p)
    need(math.isfinite(b["tau"]) and b["tau"] > 0, "Missing measured scale")
    return b


def verify_plan(root, plan):
    root = Path(root).resolve()
    need(not os.environ.get("D4_MOPD_EXECUTION_RECORD"), "Foreign execution override")
    need(str(root) == plan["root"] and plan == read(root / "plan.json") and
         digest({k:v for k,v in plan.items() if k != "identity"}) == plan["identity"], "Plan changed")
    need(plan["release"] == str(RELEASE) and plan["revision"] == RELEASE.name ==
         (RELEASE / "RELEASE_SHA").read_text().strip() and plan["sources"] == sources(),
         "Release drift")
    arm = plan["arm"]
    need(plan["schema"] == "direct-verl-joint-r1-v1" and root.name == arm and arm in ARMS
         and all(plan[k] == v for k,v in roots(root.parent).items())
         and plan["manifest_id"] == joint.MANIFEST_ID and file_sha(plan["manifest"]) == plan["manifest_sha"]
         and plan["reserve_bytes"] == RESERVE[arm] and (root / "agent.yaml").read_text() == joint.AGENT,
         "Changed experiment")
    need(plan["python"] == str(Path(sys.executable).absolute()), "Wrong interpreter")
    receipt = read(root / "cpu_preflight.json")
    need(receipt["status"] == "PASS" and receipt["identity"] == plan["identity"] and
         receipt["replay"]["sampler_identity"] == plan["sampler_identity"] and
         receipt["reward"]["status"] == "PASS" and receipt["pins"] == pins(plan["verl_src"]),
         "Missing bound preflight")
    need(all(plan[k] == v for k,v in binding(root,arm).items()), "Calibration changed")


def prepare(root, manifest, upstream, peer):
    from d4_mopd.preflight import environment, native_abi, require_native_abi, validate_native_config
    from d4_mopd.cpu_replay import compiler_runtime
    from .preflight import replay
    from .reward import preflight
    root = Path(root).resolve()
    arm = root.name
    need(arm in ARMS and not (root / "plan.json").exists() and not (root / "attempts").exists(),
         "Unexpected arm or existing campaign")
    cfg = binding(root, arm)
    root.mkdir(parents=True, exist_ok=True)
    write(root / "cpu_preflight.json", dict(status="RUNNING", at_utc=now()))
    _, runtime = compiler_runtime()
    m = assets.verify(manifest)
    need(m["identity"] == joint.MANIFEST_ID and m["spec"] == spec.load_spec(), "Changed base recipe")
    need(m["python"] == sys.executable, "Wrong verl interpreter")
    need((peer / "guardian").is_dir(), "Missing account admission lock")
    versions = environment(gpu_packages=True)
    abi = native_abi()
    require_native_abi(abi)
    bound = pins(m["verl_src"])
    sys.path.insert(1, m["verl_src"])
    reward = preflight(m["manifest_path"], root / "reward_preflight")
    need(reward["status"] == "PASS", "Real verifier regression failed")
    checks = replay(m, upstream, arm, cfg["tau"] if arm == "a" else 0.0)
    dry_run = {}
    if arm == "probe":
        for name, scale in (("a",1e-7),("b",0.0)):
            dry_run[name] = replay(m, upstream, name, scale)
    print("Direct verifier and recovery checks", reward, checks["restart_draws"], flush=True)
    registration = dict(schema="direct-verl-joint-r1-v1", root=str(root), release=str(RELEASE),
                        revision=RELEASE.name, sources=sources(), manifest=m["manifest_path"],
                        manifest_sha=file_sha(manifest), manifest_id=m["identity"], arm=arm,
                        python=m["python"], verl_src=m["verl_src"], upstream=str(upstream.resolve()),
                        peer_root=str(peer.resolve()), reserve_bytes=RESERVE[arm],
                        sampler_identity=checks["sampler_identity"], **roots(root.parent), **cfg)
    registration["identity"] = digest(registration)
    (root / "agent.yaml").write_text(joint.AGENT)
    from verl.checkpoint_engine import CheckpointEngineRegistry
    from d4_mopd.batch_contract import probe
    from .trainer import Runner
    from d3_verl.weight_sync import _remote_group
    from verl.checkpoint_engine.base import RayWorkerGroup, RayClassWithInitArgs, _worker_cls
    from omegaconf import OmegaConf
    need(CheckpointEngineRegistry.get("nccl") is not None, "Missing NCCL checkpoint engine")
    contract = probe()
    configs = {}
    with topology.install():
        for start, limit in (((0,2),) if arm == "probe" else ((0,4),(4,8),(8,200))):
            r = dict(registration, start=start, limit=limit, folder=str(root / f"cpu_config_{limit}"))
            c = compose(m, r)
            configs[str(limit)] = validate_native_config(c)
            OmegaConf.save(c, root / f"cpu_config_{limit}.yaml")
    need(compiler_runtime()[1] == runtime, "Compiler runtime changed during replay")
    write(root / "cpu_preflight.json", dict(status="PASS", identity=registration["identity"],
          at_utc=now(), versions=versions, runtime=runtime, abi=abi, configs=configs,
          pins=bound, batch_contract=contract, replay=checks, reward=reward, dry_run=dry_run))
    write(root / "plan.json", registration)
    verify_plan(root, registration)
    return registration
