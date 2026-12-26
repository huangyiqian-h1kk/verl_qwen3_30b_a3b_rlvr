"""Freeze per-arm inputs and require a matching, independently verified probe."""
from contextlib import nullcontext
from pathlib import Path
import math
import os
import sys

from d4_teachers.common import digest, file_sha, need, now, read, write
from d4_mopd import DOMAINS, assets, phase_runtime, spec
from d3_verl import plan as joint, topology
from . import ARMS, JOINT_ARMS, PROBES, SCALE
from .control_worker import THREE_SCHEMA, THREE_PREFIX, allocation, three_spot

RELEASE = Path(__file__).resolve().parents[1]
RESERVE = {**dict.fromkeys(SCALE, 150_000_000_000), "single_probe": 150_000_000_000, "probe": 150_000_000_000,
           "a": 2_400_000_000_000, "b": 2_400_000_000_000}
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


def schema(arm):
    if arm in SCALE:
        return f"direct-verl-speed-{SCALE[arm]}n-r1-v1"
    if arm in ("a", "b"):
        return "direct-verl-flex-r1-v2"
    return "direct-verl-single-probe-r1-v1" if arm == "single_probe" else "direct-verl-joint-r1-v1"


def campaign_schema(base, arm):
    if Path(base).name.startswith(THREE_PREFIX):
        need(arm in JOINT_ARMS, "Only probe, A and B belong to the three-node campaign")
        return THREE_SCHEMA
    return schema(arm)


def layouts(arm):
    need(arm in ARMS, "Unknown Direct arm")
    if arm in SCALE:
        return (SCALE[arm],)
    return {"single_probe": (1,), "probe": (2,)}.get(arm, (1, 2))


def request_nodes(req):
    if req.get("dual_recovery") or "dual_training" in req or "optimized_dual" in req:
        return allocation(req)[0]
    if req.get("validation_only"):
        from .val_replay import check_request
        check_request(req)
        return 3
    if three_spot(req):
        if req.get("queue") == "reserved":
            # Reserved never participates in the probe or qualification paths.
            return allocation(req)[0]
        nodes = req.get("nodes")
        need(type(nodes) is int and nodes == 3 and req.get("queue", "spot") == "spot",
             "Expected exactly three SPOT nodes")
        return nodes
    allowed = layouts(req["arm"])
    # Legacy CPU config callers and probe traces may omit the allocation.
    # Actual flexible PBS attempts always pin it in the immutable request.
    nodes = req.get("nodes", None if "stage" in req and req["arm"] not in PROBES else allowed[-1])
    need(type(nodes) is int and nodes in allowed, "Invalid Direct node count")
    return nodes


def _single(m, req):
    from d4_mopd.config import compose as base
    arm = req["arm"]
    if arm == "single_probe":
        need((req["start"], req["limit"], req["tau"]) == (0, 2, None),
             "The isolated single-node probe must start from base and stop after two updates")
        arm = "probe"
    c = base(m, "direct_" + arm, req["root"], qualification=False, execution_profile=phase_runtime.PROFILE)
    c.trainer.save_freq = 4 if req["limit"] <= 8 else 5
    c.trainer.validation_data_dir = str(Path(req["folder"]) / "validation_generations")
    c.mopd.update(dict(identity=req["identity"], control_root=req["root"], upstream=req["upstream"],
                       sampler_identity=req["sampler_identity"], segment_start=req["start"],
                       segment_limit=req["limit"]))
    actor, roll = c.actor_rollout_ref.actor, c.actor_rollout_ref.rollout
    mg = actor.megatron
    need(phase_runtime.is_phased_config(c) and c.trainer.nnodes == 1 and c.trainer.n_gpus_per_node == 8
         and c.trainer.total_training_steps == 200 and c.trainer.test_freq == 10
         and not c.data.mopd_qualification
         and c.data.dataloader_num_workers == 0 and c.distillation.enabled
         and c.distillation.teacher_key == "data_source"
         and all(c.distillation.teacher_models[d].inference.tensor_model_parallel_size == 2
                 and c.distillation.teacher_models[d].num_replicas == 1 for d in DOMAINS)
         and (mg.tensor_model_parallel_size, mg.pipeline_model_parallel_size, mg.expert_model_parallel_size)
         == (2, 2, 2) and mg.param_offload and mg.optimizer_offload,
         "Changed single-node actor or teacher layout")
    need((c.data.train_batch_size, actor.ppo_mini_batch_size, actor.ppo_epochs, roll.n, roll.max_model_len,
          actor.ppo_max_token_len_per_gpu, roll.log_prob_max_token_len_per_gpu, roll.max_num_seqs,
          roll.max_num_batched_tokens) == (2048, 2048, 1, 1, 65536, 65536, 65536, 16, 8192),
         "Changed single-node scheduling budget")
    need(roll.name == "vllm" and roll.free_cache_engine and roll.get("enable_sleep_mode", True)
         and (roll.tensor_model_parallel_size, roll.data_parallel_size, roll.pipeline_model_parallel_size)
         == (4, 1, 1) and roll.checkpoint_engine.backend == "naive"
         and roll.agent.agent_loop_manager_class == "d4_mopd.phase_runtime.PhasedAgentLoopManager"
         and roll.checkpoint_manager_class == "d4_mopd.phase_runtime.PhasedCheckpointEngineManager",
         "Missing single-node phased rollout and synchronization")
    return c


def compose(m, req):
    dual = req.get("dual_recovery", False)
    dual_training = req.get("dual_training", False)
    need(type(dual) is bool, "Invalid diagnostic marker")
    fast = req.get("fast_validation", False)
    need(type(fast) is bool and (not fast or dual or dual_training or (
        not req.get("validation_only") and three_spot(req) and req.get("nodes") == 3
        and req["arm"] in ("a", "b") and req.get("stage") == "train" and req.get("limit") == 200
        and type(req.get("start")) is int
        and (req["start"] == 8 or 10 <= req["start"] <= 200 and req["start"] % 5 == 0))),
        "Fast validation requires a bound Direct A/B training segment")
    # The single-node diagnostic replays the very same probe draws. Its PBS
    # identity, run directory and receipts remain independent of the joint run.
    nodes = request_nodes(req)
    c = _single(m, req) if nodes == 1 else joint.compose(m, req)
    arm = "probe" if req["arm"] in PROBES else req["arm"]
    c.mopd.arm = "direct_" + arm
    c.trainer.experiment_name = "direct_" + req["arm"]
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
    if fast or req.get("validation_only"):
        c.data.val_batch_size = 1024
        c.reward.custom_reward_function.path = "pkg://direct_verl.val_verifier"
        c.reward.num_workers = 8
        c.actor_rollout_ref.rollout.disable_log_stats = False
    if req.get("validation_only"):
        from . import scale_topology
        c.mopd.validation_only = True
        c.mopd.three_spot = True  # select the qualified 3-node topology, independent of PBS queue
        c.trainer.val_only = True
        scale_topology.configure(c, 3)
    elif dual:
        from . import scale_topology
        c.mopd.dual_recovery = True
        c.mopd.fast_validation = True
        scale_topology.configure(c, 2)
    elif req.get("p01"):
        from . import scale_topology
        c.mopd.update(dict(three_spot=False, fast_validation=True, dual_training=True,
                           optimized_dual=True, p01=req["p01"]))
        c.trainer.val_before_train = False
        c.trainer.save_freq = -1
        c.trainer.test_freq = -1
        roll = c.actor_rollout_ref.rollout
        roll.enable_rollout_routing_replay = True
        # vLLM's AuxOutput connector stores expert traces alongside KV blocks.
        roll.enable_prefix_caching = True
        roll.calculate_log_probs = False
        scale_topology.configure(c, nodes)
    elif three_spot(req):
        from . import scale_topology
        c.mopd.three_spot = not dual_training
        if dual_training:
            c.mopd.dual_training = True
            if req.get("optimized_dual"):
                c.mopd.optimized_dual = True
        if fast:
            c.mopd.fast_validation = True
        if arm == "probe":
            need((req["start"], req["limit"], req["tau"]) == (0, 2, None), "Invalid calibration segment")
        else:
            need(math.isfinite(req["tau"]) and req["tau"] > 0 and req.get("probe_result_sha"),
                 "The training layout requires the measured probe binding")
        scale_topology.configure(c, nodes)
    elif req["arm"] in SCALE:
        from . import scale_topology
        need((req["start"], req["limit"], req["tau"]) == (0, 2, None), "Scale diagnostics require two fresh steps")
        scale_topology.configure(c, request_nodes(req))
    return c


def roots(base, arm="probe"):
    if arm in SCALE:
        return {arm + "_root": str(base / arm)}
    names = {"single_probe": ("single_probe",), "probe": JOINT_ARMS}.get(arm, (*JOINT_ARMS, "single_probe"))
    return {a + "_root": str(base / a) for a in names}


def binding(root, arm):
    if arm in PROBES:
        return dict(tau=None, probe_result_sha=None)
    from .control import probe_binding
    p = root.parent / "probe"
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
    need(plan["schema"] == campaign_schema(root.parent, arm) and root.name == arm and arm in ARMS
         and all(plan[k] == v for k,v in roots(root.parent, arm).items())
         and plan["manifest_id"] == joint.MANIFEST_ID and file_sha(plan["manifest"]) == plan["manifest_sha"]
         and plan["reserve_bytes"] == RESERVE[arm] and (root / "agent.yaml").read_text() == joint.AGENT,
         "Changed experiment")
    need(plan["python"] == str(Path(sys.executable).absolute()), "Wrong interpreter")
    receipt = read(root / "cpu_preflight.json")
    need(receipt["status"] == "PASS" and receipt["identity"] == plan["identity"] and
         receipt["replay"]["sampler_identity"] == plan["sampler_identity"] and
         receipt["reward"]["status"] == "PASS" and receipt["pins"] == pins(plan["verl_src"]),
         "Missing bound preflight")
    if arm in SCALE:
        cfg = receipt["configs"]["2"]
        need(cfg["physical_nodes"] == SCALE[arm] and cfg["student_replicas"] == SCALE[arm] * 2
             and cfg["reward_gpus"] == cfg["student_gpus"] == cfg["teacher_gpus"] == 8
             and receipt["replay"]["arm"] == "probe" and receipt["replay"]["steps"] == 2,
             "Wrong scale CPU evidence")
    if three_spot(plan):
        validate_three_configs(receipt["configs"], arm)
        replay = receipt["replay"]
        need(replay["arm"] == arm and replay["steps"] == (2 if arm == "probe" else 41)
             and all(plan[k] == v for k, v in binding(root, arm).items()),
             "Wrong three-node replay or calibration")
    elif arm not in PROBES:
        from .calibration import validate_training
        validate_layouts(receipt["configs"])
        validate_training(plan)
    else:
        need(all(plan[k] == v for k,v in binding(root,arm).items()), "Calibration changed")


def validate_layouts(configs):
    expected = {f"{n}n_{limit}" for n in (1, 2) for limit in (4, 8, 200)}
    need(set(configs) == expected and len({c["recipe"] for c in configs.values()}) == 1
         and all(c["student_gpus"] == c["teacher_gpus"] == 8 and c["optimizer_updates_per_rollout_batch"] == 1
                 for c in configs.values()), "Single and joint native actor/optimizer configurations diverged")


def validate_three_configs(configs, arm):
    need(arm in JOINT_ARMS and set(configs) == ({"2"} if arm == "probe" else {"3n_4", "3n_8", "3n_200"})
         and all(c["physical_nodes"] == 3 and c["student_replicas"] == 6
                 and c["reward_gpus"] == c["student_gpus"] == c["teacher_gpus"] == 8
                 and c["optimizer_updates_per_rollout_batch"] == 1 for c in configs.values()),
         "Incomplete three-node configuration proof")
    if arm != "probe":
        need(len({c["recipe"] for c in configs.values()}) == 1, "Training recipe changed between segments")


def validate_configs(m, registration, root):
    from d4_mopd.preflight import validate_native_config
    from omegaconf import OmegaConf
    arm = registration["arm"]
    configs = {}
    three = three_spot(registration)
    for nodes in ((3,) if three else layouts(arm)):
        if three or arm in SCALE:
            from . import scale_topology
            context = scale_topology.install()
        else:
            context = nullcontext() if nodes == 1 else topology.install()
        with context:
            for start, limit in (((0,2),) if arm in PROBES else ((0,4),(4,8),(8,200))):
                key = str(limit) if arm in PROBES else f"{nodes}n_{limit}"
                r = dict(registration, nodes=nodes, start=start, limit=limit, folder=str(root / f"cpu_config_{key}"))
                c = compose(m, r)
                configs[key] = validate_native_config(c)
                if three:
                    need(c.mopd.scale_nodes == 3 and c.mopd.direct_arm == arm and c.mopd.three_spot,
                         "Three-node arm changed")
                    configs[key].update(physical_nodes=nodes, student_replicas=2*nodes, reward_gpus=8)
                elif arm in SCALE:
                    need(c.mopd.scale_nodes == nodes and c.mopd.direct_arm == "probe"
                         and c.trainer.save_freq == c.trainer.test_freq == -1, "Scale isolation lost")
                    configs[key].update(physical_nodes=nodes, student_replicas=2*nodes, reward_gpus=8)
                if arm not in PROBES:
                    # Only rollout placement, orchestration and the sync backend may vary.
                    configs[key]["recipe"] = digest({
                        k: OmegaConf.to_container(v, resolve=True) for k, v in (
                            ("actor", c.actor_rollout_ref.actor), ("model", c.actor_rollout_ref.model),
                            ("data", c.data), ("distillation", c.distillation))})
                OmegaConf.save(c, root / f"cpu_config_{key}.yaml")
    if three:
        validate_three_configs(configs, arm)
    elif arm not in PROBES:
        validate_layouts(configs)
    return configs


def prepare(root, manifest, upstream, peer):
    from d4_mopd.preflight import environment, native_abi, require_native_abi
    from d4_mopd.cpu_replay import compiler_runtime
    from .preflight import replay
    from .reward import preflight
    root = Path(root).resolve()
    arm = root.name
    need(arm in ARMS and not (root / "plan.json").exists() and not (root / "attempts").exists(),
         "Unexpected arm or existing campaign")
    if arm in SCALE:
        base = root.parents[1] if root.parent.name == "spot" else root.parent
        need(base.name == "speed_check", "Only the isolated speed campaign can register scale probes")
    version = campaign_schema(root.parent, arm)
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
    checks = replay(m, upstream, "probe" if arm in PROBES else arm, cfg["tau"] if arm == "a" else 0.0)
    dry_run = {}
    if arm == "probe":
        for name, scale in (("a",1e-7),("b",0.0)):
            dry_run[name] = replay(m, upstream, name, scale)
    print("Direct verifier and recovery checks", reward, checks["restart_draws"], flush=True)
    registration = dict(schema=version, root=str(root), release=str(RELEASE),
                        revision=RELEASE.name, sources=sources(), manifest=m["manifest_path"],
                        manifest_sha=file_sha(manifest), manifest_id=m["identity"], arm=arm,
                        python=m["python"], verl_src=m["verl_src"], upstream=str(upstream.resolve()),
                        peer_root=str(peer.resolve()), reserve_bytes=RESERVE[arm],
                        sampler_identity=checks["sampler_identity"], **roots(root.parent, arm), **cfg)
    registration["identity"] = digest(registration)
    (root / "agent.yaml").write_text(joint.AGENT)
    from verl.checkpoint_engine import CheckpointEngineRegistry
    from d4_mopd.batch_contract import probe
    from .trainer import Runner
    if version != THREE_SCHEMA and 1 in layouts(arm):
        need(CheckpointEngineRegistry.get("naive") is not None, "Missing native checkpoint engine")
        phase_runtime._load_adapters()
    if version == THREE_SCHEMA or arm in SCALE:
        from . import scale_engine, scale_reward, scale_scoring, scale_topology
        need(all(callable(fn) for fn in (scale_engine.verify_metrics, scale_reward.init_replica,
             scale_reward.install_worker, scale_reward.update, scale_scoring.verify_receipt,
             scale_scoring.attach_rewards, scale_topology.verify_trace)), "Missing scale adapter")
    if 2 in layouts(arm) or arm in SCALE:
        from d3_verl.weight_sync import _remote_group
        from verl.checkpoint_engine.base import RayWorkerGroup, RayClassWithInitArgs, _worker_cls
        need(CheckpointEngineRegistry.get("nccl") is not None, "Missing NCCL checkpoint engine")
    contract = probe()
    configs = validate_configs(m, registration, root)
    need(compiler_runtime()[1] == runtime, "Compiler runtime changed during replay")
    write(root / "cpu_preflight.json", dict(status="PASS", identity=registration["identity"],
          at_utc=now(), versions=versions, runtime=runtime, abi=abi, configs=configs,
          pins=bound, batch_contract=contract, replay=checks, reward=reward, dry_run=dry_run))
    write(root / "plan.json", registration)
    verify_plan(root, registration)
    return registration
