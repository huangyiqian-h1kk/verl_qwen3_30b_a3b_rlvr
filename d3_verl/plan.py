"""One immutable D³ R1 run. Qualification uses its first two native saves."""
from pathlib import Path
import os
import sys

from d4_teachers.common import digest, file_sha, need, now, read, write
from d4_mopd import assets, spec
from . import topology

ARM = "d3_r1"
MANIFEST_ID = "57661ece9b4f4bebccd344840d74002b105b1b8d2d1937d89e93b9a4db381c37"
RELEASE = Path(__file__).resolve().parents[1]
AGENT = "- name: d4_plain_mopd\n  _target_: d4_mopd.agent_loop.MOPDAgentLoop\n"
RESERVE = 2_400_000_000_000


def sources(release):
    return digest({str(p.relative_to(release)): file_sha(p)
                  for pkg in ("d3_verl", "d3_mopd", "d4_mopd", "d4_teachers",
                              "d4_training_continuation", "multidomain", "config/mopd")
                  for p in sorted((release / pkg).rglob("*"))
                  if p.is_file() and "__pycache__" not in p.parts})


def compose(m, req):
    from d4_mopd.config import compose as base
    from omegaconf import OmegaConf
    # Only reuse the pinned native model, loss, dataset and validation config.
    c = base(m, ARM, req["root"], qualification=False)
    OmegaConf.set_struct(c, False)
    c.trainer.project_name = "0390_d3_verl_r1"
    c.trainer.save_freq = 4 if req["limit"] <= 8 else 5
    c.trainer.validation_data_dir = str(Path(req["folder"]) / "validation_generations")
    roll = c.actor_rollout_ref.rollout
    roll.agent.agent_loop_manager_class = "d3_verl.topology.JointAgentLoopManager"
    roll.checkpoint_manager_class = "d3_verl.topology.JointCheckpointEngineManager"
    roll.checkpoint_engine.backend = "nccl"
    # A single rank publishes full exported tensors. Every actor participates
    # in Megatron export even when not sending across nodes.
    OmegaConf.update(c, "actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.nccl",
                     {"multi_sender": False, "group_name": "d3_joint_" + Path(req["folder"]).name},
                     force_add=True)
    c.mopd.update(dict(identity=req["identity"], execution_profile=topology.PROFILE,
                       d3_joint_rollout=True, control_root=req["root"], upstream=req["upstream"],
                       sampler_identity=req["sampler_identity"], segment_start=req["start"],
                       segment_limit=req["limit"]))
    topology.validate_config(c)
    need(c.trainer.total_training_steps == 200 and c.trainer.test_freq == 10 and
         c.data.dataloader_num_workers == 0 and not c.data.mopd_qualification, "Shortened native config")
    return c


def verify_plan(root, plan):
    root = Path(root).resolve()
    need(not os.environ.get("D4_MOPD_EXECUTION_RECORD"), "Foreign execution override")
    need(str(root) == plan["root"] and plan == read(root / "plan.json") and
         digest({k:v for k,v in plan.items() if k != "identity"}) == plan["identity"], "Plan changed")
    need(plan["release"] == str(RELEASE) and plan["revision"] == RELEASE.name ==
         (RELEASE / "RELEASE_SHA").read_text().strip() and plan["sources"] == sources(RELEASE),
         "Release drift")
    need(plan["manifest_id"] == MANIFEST_ID and file_sha(plan["manifest"]) == plan["manifest_sha"]
         and plan["reserve_bytes"] == RESERVE and plan["arm"] == ARM and
         (root / "agent.yaml").read_text() == AGENT, "Changed experiment")
    need(plan["python"] == str(Path(sys.executable).absolute()), "Wrong interpreter")
    receipt = read(root / "cpu_preflight.json")
    need(receipt["status"] == "PASS" and receipt["identity"] == plan["identity"] and
         receipt["replay"]["sampler_identity"] == plan["sampler_identity"], "Missing bound preflight")
    topology.verify_upstream_contract(Path(plan["verl_src"]) / "verl")


def prepare(root, manifest, upstream, peer):
    from d4_mopd.preflight import environment, native_abi, require_native_abi, validate_native_config
    from d4_mopd.cpu_replay import compiler_runtime
    from .preflight import replay
    root = Path(root).resolve()
    need(not (root / "plan.json").exists() and not (root / "attempts").exists(),
         "Refusing to replace a prepared campaign")
    root.mkdir(parents=True, exist_ok=True)
    write(root / "cpu_preflight.json", dict(status="RUNNING", at_utc=now()))
    compiler, runtime = compiler_runtime()
    m = assets.verify(manifest)
    need(m["identity"] == MANIFEST_ID and m["spec"] == spec.load_spec(), "Changed base recipe")
    need(m["python"] == sys.executable, "Wrong verl interpreter")
    need((peer / "guardian").is_dir(), "Missing peer controller")
    print("Frozen data, model inventory and configuration verified", flush=True)
    versions = environment(gpu_packages=True)
    abi = native_abi()
    require_native_abi(abi)
    pins = topology.verify_upstream_contract(Path(m["verl_src"]) / "verl")
    sys.path.insert(1, m["verl_src"])
    checks = replay(m, upstream)
    print("D3 sampler and restart", checks, flush=True)
    registration = dict(schema="d3-verl-joint-r1-v1", root=str(root), release=str(RELEASE),
                        revision=RELEASE.name, sources=sources(RELEASE), manifest=m["manifest_path"],
                        manifest_sha=file_sha(manifest), manifest_id=m["identity"], arm=ARM,
                        python=m["python"], verl_src=m["verl_src"], upstream=str(upstream.resolve()),
                        peer_root=str(peer.resolve()), reserve_bytes=RESERVE,
                        sampler_identity=checks["sampler_identity"])
    registration["identity"] = digest(registration)
    (root / "agent.yaml").write_text(AGENT)
    from verl.checkpoint_engine import CheckpointEngineRegistry
    from d4_mopd.batch_contract import probe
    from .trainer import Runner
    from .weight_sync import _remote_group
    from verl.checkpoint_engine.base import RayWorkerGroup, RayClassWithInitArgs, _worker_cls
    from omegaconf import OmegaConf
    need(CheckpointEngineRegistry.get("nccl") is not None, "Missing NCCL checkpoint engine")
    contract = probe()
    configs = {}
    with topology.install():
        for start, limit in ((0,4),(4,8),(8,200)):
            r = dict(registration, start=start, limit=limit, folder=str(root / f"cpu_config_{limit}"))
            c = compose(m, r)
            configs[str(limit)] = validate_native_config(c)
            OmegaConf.save(c, root / f"cpu_config_{limit}.yaml")
    need(compiler_runtime()[1] == runtime, "Compiler runtime changed during replay")
    write(root / "cpu_preflight.json", dict(status="PASS", identity=registration["identity"],
          at_utc=now(), versions=versions, runtime=runtime, abi=abi, configs=configs,
          pins=pins, batch_contract=contract, replay=checks))
    write(root / "plan.json", registration)
    verify_plan(root, registration)
    return registration
