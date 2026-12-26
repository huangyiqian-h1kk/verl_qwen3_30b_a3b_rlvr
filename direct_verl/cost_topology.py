"""Isolated cost runs: one training group, optional second backward group.

The one-node diagnostic uses the single-node phase controller. For two nodes
the existing dynamic router publishes a common policy on four TP4 replicas.
After rollout the first node computes old log-probabilities while the second
scores with four TP2 teachers. Only after both complete may the second group
use the teacher GPUs. No Direct verifier runs in the dual comparisons.
"""
from contextlib import nullcontext
from copy import deepcopy
import json
import math
import re
from pathlib import Path

from d3_verl import topology as joint
from d4_mopd import DOMAINS, phase_runtime as phase
from d4_mopd.phase_runtime import _need as need
from d4_teachers.common import digest, read, write
from . import scale_topology
from .scale_rollout import BATCH, WINDOW

METHODS = {"single": ("single_probe",), "dual": ("dual_probe",),
           "vanilla": ("native", "split"), "d3": ("native", "split")}
HELPER = ("dual_probe", "split")


def check_layout(case, method, nodes, start, limit):
    need(case in METHODS and method in METHODS[case], "Unknown cost case or method")
    need(all(type(v) is int for v in (nodes, start, limit)) and nodes == (1 if case == "single" else 2)
         and start == 170 and limit == (174 if case in ("single", "dual") else 180),
         "Unexpected cost run length or node count")
    return method


def restore_segment(req):
    """Resolve only the immutable per-attempt assignment, never a moving latest pointer."""
    check_layout(req["cost_case"], req["cost_method"], req["nodes"], req["start"], req["limit"])
    folder = Path(req["folder"])
    if req.get("schema") != "verl-r1-cost-v2":
        need(req.get("queue", "spot") == "spot", "Legacy cost request must use SPOT")
        return 170, ""
    need(req["queue"] in ("reserved", "spot") and req.get("queue_binding") == req["queue"],
         "Mismatched benchmark queue")
    if folder.name == "0" * 32 and not (folder / "restore.json").exists():
        return 170, ""  # CPU preflight only
    restore = read(folder / "restore.json")
    step, attempt = restore["step"], restore["attempt"]
    need(restore["identity"] == req["identity"] and type(step) is int and 170 <= step < req["limit"]
         and isinstance(attempt, str), "Unbound cost resume step")
    if step == 170:
        need(attempt == "", "Stale attempt for initial cost run")
        return step, ""
    source = Path(req["root"]) / "attempts" / attempt
    need(re.fullmatch("[a-f0-9]{32}", attempt) and attempt not in ("0"*32, folder.name)
         and source.resolve(strict=True) == source and source.is_dir(), "Invalid cost resume source")
    update = read(source / f"update_{step}.json")
    need(update["step"] == step and update["identity"] == req["identity"]
         and update["case"] == req["cost_case"] and update["method"] == req["cost_method"],
         "Incorrect benchmark history")
    return step, str(source)


def mode(config):
    c = config.mopd
    need(type(c.segment_start) is int and 170 <= c.segment_start < c.segment_limit
         and c.segment_start == c.get("cost_resume_step", 170)
         and bool(c.get("cost_resume_folder")) == (c.segment_start > 170),
         "Unbound cost segment")
    return check_layout(c.cost_case, c.cost_method, c.get("scale_nodes", 1), 170, c.segment_limit)


def validate(config):
    c, t, data = config.mopd, config.trainer, config.data
    method = mode(config)
    actor, roll = config.actor_rollout_ref.actor, config.actor_rollout_ref.rollout
    mg, dist = actor.megatron, config.distillation
    loss = dist.distillation_loss
    need(c.arm == "d3_r1" and c.cost_helper is (method in HELPER)
         and not any(c.get(k) for k in ("dual_training", "dual_recovery", "three_spot", "direct_arm",
                   "optimized_dual", "fast_validation", "validation_only", "qualification", "test_checkpoint"))
         and (t.save_freq, t.test_freq) == (-1, -1) and not t.val_before_train and not t.val_only
         and not t.del_local_ckpt_after_load and t.resume_mode == "disable"
         and t.total_training_steps == 200 and Path(t.default_local_dir) == Path(c.run_dir) / "checkpoints"
         and Path(c.cost_checkpoint).name == "global_step_170"
         and Path(c.cost_checkpoint).parent != Path(t.default_local_dir),
         "Cost replay must be read-only and isolated from training")
    need(data.train_batch_size == actor.ppo_mini_batch_size == BATCH and data.dataloader_num_workers == 0
         and not data.mopd_qualification and actor.ppo_epochs == 1 and actor.use_dynamic_bsz
         and not actor.shuffle and t.balance_batch and actor.optim.lr == 1e-6
         and actor.loss_agg_mode == "seq-mean-token-mean" and not loss.use_task_rewards
         and loss.loss_mode == "k1" and loss.policy_loss_mode == "gpg" and loss.loss_max_clamp == 5.
         and (t.nnodes, t.n_gpus_per_node) == (1, 8)
         and (mg.tensor_model_parallel_size, mg.pipeline_model_parallel_size, mg.expert_model_parallel_size)
         == (2, 2, 2) and mg.param_offload and mg.optimizer_offload, "Changed cost benchmark actor")
    need(dist.enabled and dist.teacher_key == "data_source"
         and all(dist.teacher_models[d].inference.tensor_model_parallel_size == 2
                 and dist.teacher_models[d].num_replicas == 1 for d in DOMAINS)
         and roll.name == "vllm" and roll.free_cache_engine and roll.get("enable_sleep_mode", True)
         and (roll.tensor_model_parallel_size, roll.data_parallel_size, roll.pipeline_model_parallel_size)
         == (4, 1, 1) and roll.n == 1 and roll.agent.num_workers == 8
         and actor.ppo_max_token_len_per_gpu == roll.log_prob_max_token_len_per_gpu == roll.max_model_len == 65536
         and (roll.max_num_seqs, roll.max_num_batched_tokens) == (16, 8192),
         "Changed teacher, rollout or scheduling budget")
    if method == "single_probe":
        need(c.execution_profile == phase.PROFILE and roll.checkpoint_engine.backend == "naive"
             and roll.agent.agent_loop_manager_class == "d4_mopd.phase_runtime.PhasedAgentLoopManager"
             and roll.checkpoint_manager_class == "d4_mopd.phase_runtime.PhasedCheckpointEngineManager",
             "Missing single-node phase controller")
    return method


def validate_dual(config):
    need(validate(config) != "single_probe" and config.mopd.scale_nodes == 2,
         "Expected a dual-node cost replay")
    copied = deepcopy(config)
    roll = copied.actor_rollout_ref.rollout
    need(roll.agent.agent_loop_manager_class == scale_topology.AGENT
         and roll.checkpoint_manager_class == scale_topology.CHECKPOINT,
         "Wrong dynamic dispatch adapters")
    roll.agent.agent_loop_manager_class = joint.__name__ + ".JointAgentLoopManager"
    roll.checkpoint_manager_class = joint.__name__ + ".JointCheckpointEngineManager"
    joint.validate_config(copied)
    return 2


def install(config):
    if validate(config) == "single_probe":
        return nullcontext()
    validate_dual(config)
    return scale_topology.install()


def install_worker(runner, config):
    from . import cost_engine
    cost_engine.install_worker(runner, mode(config), config.mopd)


def init_replica(trainer):
    from . import cost_engine, dual_forward
    method = validate(trainer.config)
    if method == "single_probe":
        manager, runtime = trainer.async_rollout_manager, trainer.phase_runtime
        manager.scale_tokenizer, manager.scale_folder = trainer.tokenizer, trainer.folder
        generate = runtime.generate

        async def shared(generation, scoring, *, validate, expected_count):
            need(not validate and expected_count == BATCH, "Unexpected single-probe draw")

            async def teachers(batch):
                return await score_teachers(manager, batch, trainer.global_steps)

            return await generate(generation, teachers, validate=False, expected_count=expected_count)

        runtime.generate = shared
    else:
        dual_forward.install(trainer)
    if method in HELPER:
        cost_engine.init_replica(trainer, method)


def score(trainer, batch):
    """The single probe times the training verifier separately from common work."""
    from . import reward
    trainer.phase_runtime.assert_training_ready()
    need("influence_reward" not in batch.batch, "Duplicate verifier or score contamination")
    if mode(trainer.config) != "single_probe":
        return None
    step = trainer.global_steps
    with trainer.phase_runtime.recorder.stage("training_verifier", step=step):
        return reward.attach_rewards(batch, trainer.tokenizer, trainer.config.mopd.manifest_path,
                                     trainer.folder, step)


async def score_teachers(manager, batch, step):
    from . import scale_scoring
    c, runtime = manager.config.mopd, manager.phase_runtime
    path = Path(manager.scale_folder) / f"scoring_step_{step}.json"
    need(c.segment_start < step <= c.segment_limit and runtime.state == "SCORING"
         and runtime.teachers.phase_state == "AWAKE" and runtime.checkpoint.student_asleep
         and len(batch) == BATCH and "influence_reward" not in batch.batch and not path.exists(),
         "Unexpected or duplicate cost scoring")
    workers = manager.agent_loop_workers
    source, domains = ([str(x) for x in batch.non_tensor_batch[k]] for k in phase.FIELDS[:2])
    need(len(set(source)) == len(source) == BATCH and len(workers) == 8, "Unexpected teacher client inputs")
    columns, calls = await scale_scoring._teachers(batch, workers, manager.scale_tokenizer.pad_token_id)
    first, last = min(x["start_ns"] for x in calls), max(x["end_ns"] for x in calls)
    stats = dict(status="PASS", identity=c.identity, step=step, rows=BATCH, teacher_workers=len(workers),
                 verifier_workers=0, rpc_cap=phase.TEACHER_RPC_LIMIT_PER_WORKER,
                 full_width=sum(batch.batch[k].shape[1] for k in ("prompts", "responses")),
                 transported_positions=sum(x["width"]*len(x["rows"]) for x in calls),
                 teacher_seconds=(last-first)/1e9, source_uid_sha256=digest(source))
    write(path, dict(stats, calls=calls, source_uids=source, domains=domains))
    for key, value in columns.items():
        batch.batch[key] = value
    runtime.recorder.event("cost_scoring", "VERIFIED", **stats)
    return batch


def verify_teachers(folder, identity, step):
    from . import scale_scoring
    proof = read(Path(folder) / f"scoring_step_{step}.json")
    source, calls, domains = proof["source_uids"], proof["calls"], proof["domains"]
    need(proof["status"] == "PASS" and proof["identity"] == identity and proof["step"] == step
         and len(source) == len(set(source)) == len(domains) == proof["rows"] == BATCH
         and set(domains) == set(DOMAINS) and proof["source_uid_sha256"] == digest(source)
         and proof["verifier_workers"] == 0 and proof["teacher_workers"] == 8
         and proof["rpc_cap"] == phase.TEACHER_RPC_LIMIT_PER_WORKER,
         "Unbound teacher evidence")
    need(sorted(i for call in calls for i in call["rows"]) == list(range(BATCH)),
         "Lost or repeated teacher examples")
    for call in calls:
        need(0 < len(call["rows"]) <= scale_scoring._CHUNK and 0 <= call["worker"] < 8
             and all(domains[i] == call["domain"] for i in call["rows"])
             and 0 < call["start_ns"] < call["end_ns"] and 0 < call["width"] <= proof["full_width"]
             and len(call["rows"]) <= call["tokens"] <= len(call["rows"])*call["width"],
             "Wrong teacher route, time, or token count")
    need(proof["teacher_seconds"] == (max(x["end_ns"] for x in calls) - min(x["start_ns"] for x in calls))/1e9
         and proof["transported_positions"] == sum(x["width"]*len(x["rows"]) for x in calls),
         "Changed teacher timing evidence")
    return proof


def forward_receipt(folder, identity, clock, uids, step):
    from . import dual_forward
    scores = verify_teachers(folder, identity, step)
    need(len(uids) == BATCH and set(uids) == set(scores["source_uids"]),
         "Different student and teacher rows")
    # No CPU verifier on these paths. Use the same union-of-RPCs calculation
    # as Direct without substituting a dummy CPU interval for a measured one.
    times = dual_forward._timings(clock, scores, teacher_only=True)
    return dict(status="PASS" if times["teacher_overlap_seconds"] > 0 else "NO_OVERLAP",
                identity=identity, step=step, weight_step=step-1, rows=BATCH,
                input_checks=list(dual_forward._INPUTS), source_uid_sha256=scores["source_uid_sha256"],
                balanced_uid_sha256=digest(uids), **clock, **times)


def _verify_dual(events, start, end, helper):
    verified = [e for e in events if e["event"] == "VERIFIED"]
    placement, = [e for e in verified if e["stage"] == "joint_placement"]
    check = scale_topology.check_placement([tuple(x) for x in placement["student_devices"]],
                                          [tuple(x) for x in placement["teacher_devices"]], 2,
                                          optimized_dual=helper)
    need(placement["nodes"] == 2 and placement["auxiliary_ranks"] == [2]*4 + [3]*4
         and all(check[k] == placement[k] for k in ("actor_node", "teacher_node", "reward_pool_node")),
         "Invalid two-node cost placement")
    versions = [e for e in verified if e["stage"] == "joint_versions"]
    need([e["step"] for e in versions] == list(range(start, end+1))
         and all(e["versions"] == [[i, e["step"]] for i in range(4)] for e in versions),
         "One or more dual weight publications missing")
    dispatch = [e for e in verified if e["stage"] == "joint_dispatch"]
    need([e["step"] for e in dispatch] == list(range(start+1, end+1))
         and not any(e["validation"] for e in dispatch), "Unexpected cost rollout history")
    return {e["step"]: e for e in dispatch}


def verify_trace(req, end_step=None):
    """Validate every measured batch and synchronization before exposing PASS."""
    root, folder = Path(req["root"]), Path(req["folder"])
    identity, nodes = req["identity"], req["nodes"]
    start, prior = restore_segment(req)
    end = req["limit"] if end_step is None else end_step
    need(type(end) is int and start < end <= req["limit"], "Invalid benchmark segment endpoint")
    if req.get("schema") == "verl-r1-cost-v2":
        resumed = read(folder / "resume.json")
        need(resumed["step"] == start and resumed["identity"] == identity,
             "Resume differs from assigned cost segment")
    helper = req["cost_method"] in HELPER
    events = [json.loads(line) for line in (folder / "phase_events.jsonl").read_text().splitlines()]
    need(not any(e["event"] == "ERROR" or e["stage"] == "validation_generation" for e in events)
         and not any((root / "checkpoints").glob("global_step_*")), "Failed or non-isolated benchmark")
    phases = ("student_generation", "student_sleep", "teachers_wake", "teacher_scoring",
              "teachers_sleep", *(("training_verifier",) if nodes == 1 else ()), "student_update",
              "student_weight_sync")
    finished = [e["stage"] for e in events if e["event"] == "FINISH" and
                e["stage"] in (*phases, "training_verifier")]
    need(finished == ["student_weight_sync"] + list(phases)*(end-start),
         "Unexpected score, verifier, update or publication order")
    dispatch = _verify_dual(events, start, end, helper) if nodes == 2 else {}
    peers = [e for e in events if e["stage"] == "cost_peer_idle" and e["event"] == "VERIFIED"]
    need([e["step"] for e in peers] == (list(range(start+1, end+1)) if helper else []),
         "Missing, repeated, or unexpected second-group update")
    overlap, history = [], {}
    if prior and nodes == 2:
        history = scale_topology._means(read(Path(prior) / f"update_{start}.json"), identity, start)
    for step in range(start, end+1):
        sync = read(folder / f"sync_{step}.json")
        need(sync["status"] == "PASS" and sync["identity"] == identity and sync["step"] == step
             and sync["replicas"] == nodes*2 and sync["seconds"] >= 0, "Incomplete weight publication")
        if nodes == 1:
            need(sync["versions"] == [[0, step], [1, step]], "Stale single-node rollout weights")
        if step == start:
            continue
        update = read(folder / f"update_{step}.json")
        need(update["optimizer_updates_per_rollout_batch"] == 1 and update["case"] == req["cost_case"]
             and update["method"] == req["cost_method"], "Wrong cost optimizer path")
        if helper:
            from . import cost_engine
            cost_engine.verify(dict(update["metrics"]), step, req["cost_method"], peers[step-start-1]["workers"])
        means = scale_topology._means(update, identity, step)
        verifier = folder / "influence_verifier" / f"step_{step}" / "scores.json"
        if nodes == 1:
            teachers = verify_teachers(folder, identity, step)
            scores = read(verifier)
            need(scores["summary"]["status"] == "PASS" and scores["summary"]["step"] == step
                 and scores["summary"]["records_sha256"] == digest(scores["records"])
                 and len(scores["records"]) == BATCH
                 and {r["uid"] for r in scores["records"]} == set(teachers["source_uids"]),
                 "The serial Direct path did not use the common training draw")
            continue
        need(not verifier.exists(), "Unexpected Direct verifier in dual baseline")
        forward = read(folder / f"dual_forward_{step}.json")
        clock = {k: forward[k] for k in ("start_ns", "end_ns", "actor_start_ns", "actor_end_ns")}
        uids = forward["balanced_uids"]
        need(forward == dict(forward_receipt(folder, identity, clock, uids, step), balanced_uids=uids),
             "Student forward evidence changed")
        overlap.append(forward["teacher_overlap_seconds"])
        draw = dispatch[step]
        replicas = draw["by_replica"]
        need(draw["weight_step"] == step - 1 and draw["prior_mean_response"] == history
             and draw["window"] == WINDOW and [p["rank"] for p in replicas] == list(range(4))
             and all(0 < p["peak"] <= WINDOW and p["active"] == p["work"] == 0 and p["prompts"] > 0
                     and 0 <= p["first_s"] <= p["last_s"] < math.inf for p in replicas)
             and [p["prompts"] for p in replicas] == draw["prompts_by_replica"]
             and sum(draw["prompts_by_replica"]) == BATCH
             and sum(p["response_tokens"] for p in replicas) == draw["response_tokens"]
             == sum(s["response_tokens"] for s in update["domains"].values()),
             "Wrong rollout version, predictor, or token totals")
        history = means
    return dict(rollout_replicas=nodes*2, synchronized_versions=end-start+1, updates=end-start,
                helper=helper, teacher_forward_overlap_seconds=overlap,
                verifier_steps=end-start if nodes == 1 else 0)
