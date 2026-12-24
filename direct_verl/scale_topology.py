"""Direct probes, isolated recovery and training with one 8-rank actor.

Every node hosts two TP4 student engines. The teacher and optional reward pools
reuse their GPUs only after all rollout engines have acknowledged sleep. In the
two-node production layout the actor computes REINFORCE before MOPD. The
isolated A55 replay instead lends the parked teacher pool to REINFORCE.
"""
import json
import math
import os
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

from d3_verl import topology as joint
from d4_mopd import DOMAINS, phase_runtime as phase
from d4_mopd.phase_runtime import _need
from d4_teachers.common import read
from .scale_rollout import (BATCH, CONCURRENCY, VALIDATION_BATCH, VALIDATION_BATCHES, WINDOW,
                            SlotRouter, dual_training_start)

POOLS = ("global_pool", "teacher_pool", "reward_pool", "extra_pool")
AGENT = __name__ + ".ScaleAgentLoopManager"
CHECKPOINT = __name__ + ".ScaleCheckpointEngineManager"
_ADAPTERS = ("ScaleClient", "ScaleAgentLoopManager", "ScaleLLMServerManager", "ScaleCheckpointEngineManager")


def configure(config, nodes):
    joint.validate_config(config)
    config.mopd.scale_nodes = nodes
    rollout = config.actor_rollout_ref.rollout
    rollout.agent.agent_loop_manager_class = AGENT
    rollout.checkpoint_manager_class = CHECKPOINT
    validate_config(config)
    return config


def validate_config(config):
    c = config.mopd
    nodes = c.scale_nodes
    roll = config.actor_rollout_ref.rollout
    recovery = c.get("dual_recovery", False)
    dual_training = c.get("dual_training", False)
    _need(type(recovery) is bool and type(dual_training) is bool and not (recovery and dual_training),
          "Conflicting two-node modes")
    triple = c.get("triple_probe", False)
    _need(type(triple) is bool and (not triple or (nodes == 3 and not (recovery or dual_training))),
          "Invalid triple probe layout")
    dual = recovery or dual_training
    _need(type(nodes) is int and (nodes == 2 if dual else nodes in (3, 4))
          and roll.agent.agent_loop_manager_class == AGENT
          and roll.checkpoint_manager_class == CHECKPOINT, "Invalid scale managers")
    start, limit = c.segment_start, c.segment_limit
    replay = c.get("validation_only", False)
    fast = c.get("fast_validation", False)
    _need(type(fast) is bool and not (fast and replay), "Conflicting validation modes")
    if recovery or triple:
        _need(fast and not c.get("three_spot") and c.direct_arm == "a" and (start, limit) == (55, 56)
              and config.trainer.val_before_train
              and not config.trainer.val_only and not roll.disable_log_stats,
              "Diagnostic layout is restricted to the A55 recovery test")
    elif dual_training:
        _need(fast and c.get("three_spot", False) is False and c.direct_arm in ("a", "b")
              and dual_training_start(start, c.direct_arm) and type(limit) is int and limit == 200
              and (not config.trainer.val_only or start == 200) and not roll.disable_log_stats,
              "Unsafe Direct two-node training segment")
    elif fast:
        _need(c.get("three_spot") and c.direct_arm in ("a", "b") and 8 <= start <= limit == 200
              and (not config.trainer.val_only or start == 200) and not roll.disable_log_stats,
              "Unsafe live validation")
    if replay:
        _need(start == 10 and limit == 200 and c.direct_arm == "a" and config.trainer.val_only,
              "Unsafe isolated evaluation")
    if replay or fast:
        _need(c.test_checkpoint is None and not config.trainer.del_local_ckpt_after_load
              and config.reward.custom_reward_function.path == "pkg://direct_verl.val_verifier"
              and config.reward.num_workers == 8 and not config.data.validation_shuffle
              and roll.val_kwargs.temperature == 0, "Unsafe validation settings")
    if c.direct_arm == "probe":
        _need((start, limit) == (0, 2) and config.trainer.save_freq == config.trainer.test_freq == -1
              and not config.trainer.val_before_train, "Unexpected scale diagnostic")
    else:
        _need((dual or triple or nodes == 3 and limit in (4, 8, 200))
              and c.direct_arm in ("a", "b") and c.arm == "direct_" + c.direct_arm
              and 0 <= start <= limit
              and config.trainer.total_training_steps == 200 and config.trainer.test_freq == 10
              and config.trainer.save_freq == (4 if limit <= 8 else 5)
              and (start % 10 != 0 or config.trainer.val_before_train)
              and config.data.val_batch_size == (1024 if replay or fast else VALIDATION_BATCH)
              and roll.agent.num_workers == 8
              and c.effective_spec.validation_per_domain * len(DOMAINS) == VALIDATION_BATCH * VALIDATION_BATCHES
              and roll.val_kwargs.n == 1 and not roll.val_kwargs.do_sample,
              "Unexpected Direct training segment or validation recipe")
    # Apply the original pinned budgets and Megatron layout to a copy without
    # depending on any mutable global change to existing joint adapters.
    baseline = deepcopy(config)
    baseline.actor_rollout_ref.rollout.agent.agent_loop_manager_class = joint.__name__ + ".JointAgentLoopManager"
    baseline.actor_rollout_ref.rollout.checkpoint_manager_class = joint.__name__ + ".JointCheckpointEngineManager"
    joint.validate_config(baseline)
    return nodes


def _means(update, identity, step):
    domains = update["domains"]
    _need(update["identity"] == identity and update["step"] == step and set(domains) == set(DOMAINS)
          and sum(r["prompts"] for r in domains.values()) == BATCH
          and all(0 < r["prompts"] <= r["response_tokens"] < 65536*r["prompts"]
                  for r in domains.values()), "Invalid training lengths in rollout history")
    return {d: round(r["response_tokens"] / r["prompts"]) for d, r in domains.items()}


def _resume_means(c):
    """Restore scheduling estimates from the update that produced the selected checkpoint."""
    step = c.segment_start
    if not step:
        return {}
    root = Path(c.run_dir)
    proof = read(root / "checkpoints" / f"global_step_{step}" / "direct.json")
    folder = root / "attempts" / proof["source_attempt"]
    _need(proof["step"] == step and proof["identity"] == c.identity
          and folder.resolve().parent == (root / "attempts").resolve(), "Wrong rollout history source")
    return _means(read(folder / f"update_{step}.json"), c.identity, step)


def check_replicas(actor, replicas, nodes):
    _need(nodes in (2, 3, 4) and actor.world_size == len(actor.workers) == 8,
          "Expected one eight-rank Megatron actor")
    _need([r.replica_rank for r in replicas] == list(range(nodes * 2))
          and [r.rollout_mode.name for r in replicas] == ["HYBRID"] * 2 + ["COLOCATED"] * (nodes*2-2),
          "Missing or duplicate scale student replica")
    _need(all(r.world_size == len(r.workers) == r.config.tensor_model_parallel_size == 4
              and len(r.servers) == r.nnodes == 1 and r.config.enable_sleep_mode
              and r.config.free_cache_engine and r.server_handle is not None and r.server_address for r in replicas)
          and len({r.server_address for r in replicas}) == 2 * nodes, "Wrong TP4 replica or endpoint")
    _need(all(x is y for x, y in zip(actor.workers, replicas[0].workers + replicas[1].workers, strict=True)),
          "Hybrid replicas must share actor ranks")


def check_placement(student, teachers, nodes, *, dual_recovery=False):
    _need(nodes in (2, 3, 4) and len(student) == nodes * 8, "Incomplete student placement")
    _need(not dual_recovery or nodes == 2, "Unexpected shared teacher pool")
    proof = joint.check_placement(student[:8], student[8:16], teachers)
    hosts = []
    for i in range(nodes):
        group = student[i*8:i*8+8]
        host = group[0][0]
        _need(host and host not in hosts and len(set(group)) == 8 and all(h == host for h, _ in group),
              "Student pools must map to distinct eight-GPU nodes")
        hosts.append(host)
    reward_host = hosts[1] if dual_recovery else (None if nodes == 2 else hosts[2])
    proof.update(student_devices=student, node_ids=hosts, reward_pool_node=reward_host)
    return proof


def _check_tp4_partition(name, pool, pair):
    # On first use verl returns the original list and caches a sorted copy.
    # Each of our pools spans a single host. Ray's ID identifies its placement.
    _need(pool.world_size == 8 and len(pool.pgs or ()) == 1,
          f"{name}: expected a single eight-rank placement group")
    parent = pool.pgs[0]
    _need(parent.id is not None and parent.bundle_count == 8,
          f"{name}: invalid Ray placement or bundle count")
    _need([part.start_bundle_index for part in pair] == [0, 4],
          f"{name}: TP4 slices must start at bundles 0 and 4")
    for part in pair:
        _need(part.world_size == 4 and len(part.pgs or ()) == 1
              and part.pgs[0].id == parent.id and part.pgs[0].bundle_count == 8,
              f"{name}: unbound TP4 slice at bundle {part.start_bundle_index}")


async def _launch(manager, teachers, pools):
    from verl.single_controller.ray.base import split_resource_pool

    nodes = validate_config(manager.config)
    _need(manager.start_rank == 0 and manager.worker_group.world_size == 8 and teachers.phase_state == "ASLEEP"
          and manager.rollout_resource_pool is pools["global_pool"] and teachers.resource_pool is pools["teacher_pool"]
          and set(pools) == set(POOLS[:nodes]), "Unexpected scale pools")
    parts = []
    for name in POOLS[1:nodes]:
        pool = pools[name]
        pair = split_resource_pool(pool, split_size=4)
        _check_tp4_partition(name, pool, pair)
        parts.extend(pair)
    fleet = [manager.rollout_replica_class(replica_rank=i, config=manager.rollout_config,
             model_config=manager.model_config, gpus_per_node=8) for i in range(2 * nodes)]
    recorder = teachers.phase_recorder
    with recorder.stage("joint_student_init", nodes=nodes):
        await phase.await_all([r.init_hybrid(manager.worker_group) for r in fleet[:2]]
                              + [r.init_colocated(p) for r, p in zip(fleet[2:], parts, strict=True)])
        check_replicas(manager.worker_group, fleet, nodes)
        groups = teachers.teacher_model_managers
        _need(set(groups) == set(DOMAINS) and all(len(m.rollout_replicas) == 1 for m in groups.values()),
              "Expected four distinct teachers")
        teachers_tp2 = [groups[d].rollout_replicas[0] for d in DOMAINS]
        _need(all(len(t.workers) == t.config.tensor_model_parallel_size == 2 for t in teachers_tp2),
              "Teacher TP2 groups changed")
        loc = await phase.await_all([w.__ray_call__.remote(joint._worker_location)
                                     for r in fleet + teachers_tp2 for w in r.workers])
        ranks = await phase.await_all([w.get_replica_rank.remote() for r in fleet[2:] for w in r.workers])
        _need(ranks == [i for i in range(2, nodes*2) for _ in range(4)], "Bad NCCL receiver ranks")
        recorder.event("joint_placement", "VERIFIED", nodes=nodes, auxiliary_ranks=ranks,
                       **check_placement(loc[:-8], loc[-8:], nodes,
                                         dual_recovery=manager.config.mopd.get("dual_recovery", False)))
    manager.rollout_replicas = fleet
    manager.server_handles = [r.server_handle for r in fleet]
    manager.server_addresses = [r.server_address for r in fleet]


async def _publish(manager, step):
    from d3_verl.weight_sync import _remote_group
    actor, fleet, runtime = manager.actor_wg, manager.replicas, manager.phase_runtime
    runtime.assert_training_ready()
    nodes = manager.nodes
    _need(type(step) is int and step == (manager.start if manager.published_step is None else manager.published_step + 1)
          and manager.start <= step <= manager.limit and manager.backend == "nccl", "Nonsequential scale policy")
    check_replicas(actor, fleet, nodes)
    handles = [w for r in fleet[2:] for w in r.workers]
    _need(len(set(handles)) == (nodes-1)*8, "Duplicate or missing remote NCCL receivers")
    group = _remote_group(handles)
    _need(group.world_size == len(handles), "Missing NCCL rank")
    with runtime.recorder.stage("student_weight_sync", step=step):
        started = time.monotonic()
        await phase.await_all([r.wake_up() for r in fleet[2:]])
        manager.build_process_group(group)
        await phase.await_all([*actor.update_weights(global_steps=step, mode="nccl"),
                               *group.update_weights(global_steps=step)])
        await phase.await_all([*actor.execute_checkpoint_engine(["finalize"] * actor.world_size),
                               *group.execute_checkpoint_engine(["finalize"] * group.world_size)])
        middle = time.monotonic()
        await phase.await_all(actor.update_weights(global_steps=step, mode="naive"))
        versions = await phase.await_all([r.server_handle.__ray_call__.remote(joint._version) for r in fleet])
        _need(versions == [(i, step) for i in range(2*nodes)], "Stale or missing rollout weights")
        runtime.recorder.event("joint_versions", "VERIFIED", step=step, versions=versions)
        manager.published_step, manager.student_asleep = step, False
        return {"joint/remote_seconds": middle - started, "joint/hybrid_seconds": time.monotonic() - middle}


def _load_adapters():
    if all(key in globals() for key in _ADAPTERS):
        return
    import ray
    from verl.checkpoint_engine import CheckpointEngineManager
    from verl.experimental.agent_loop.agent_loop import AgentLoopManager
    from verl.utils.ray_utils import auto_await
    from verl.workers.rollout.llm_server import LLMServerClient, LLMServerManager

    class ScaleClient(LLMServerClient):
        """The native generation call stays unchanged. Release a slot after actual decode."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._requests = {}

        async def _acquire_server(self, request_id, **extra):
            rank, handle = await self._load_balancer.acquire.remote(
                request_id, int(extra["priority"]), len(extra["prompt_ids"]), int(extra["sampling_params"]["max_tokens"]))
            self._requests[request_id] = rank
            return rank, handle

        def _release_server(self, server_id, request_id=None):
            # Parent generate() calls this synchronously in finally. The wrapper
            # below waits for the receipt, including exact response length/version.
            _need(self._requests.get(request_id) == server_id, "Wrong server returned a response")

        async def generate(self, request_id, **kwargs):
            output = await super().generate(request_id=request_id, **kwargs)
            rank = self._requests.pop(request_id)
            await self._load_balancer.complete.remote(request_id, rank, len(output.token_ids),
                                                      output.extra_fields["global_steps"])
            return output

    class ScaleLLMServerManager(LLMServerManager):
        async def _initialize_llm_servers(self, start_rank=None):
            _need(start_rank is None and self._load_balancer_cls is None, "Alternate router configured")
            await _launch(self, self.parked_teachers, self.pools)

        async def _init_global_load_balancer(self):
            c = self.config.mopd
            self.global_load_balancer = ray.remote(num_cpus=0, max_concurrency=CONCURRENCY)(
                SlotRouter).remote(self.server_handles, c.segment_start, _resume_means(c),
                                   validation_batch=self.config.data.val_batch_size,
                                   fast_validation=c.get("fast_validation", False),
                                   dual_recovery=c.get("dual_recovery", False),
                                   dual_training=c.get("dual_training", False),
                                   triple_probe=c.get("triple_probe", False))

        def get_client(self):
            return super().get_client(client_cls=ScaleClient)

    class ScaleCheckpointEngineManager(CheckpointEngineManager):
        def __init__(self, config, actor_wg, replicas):
            self.nodes = len(replicas) // 2
            check_replicas(actor_wg, replicas, self.nodes)
            super().__init__(config=config, actor_wg=actor_wg, replicas=replicas)
            self.student_asleep = False
            self.published_step = None
            self.phase_runtime = None

        sleep_replicas = joint.JointCheckpointEngineManager.sleep_replicas

        @auto_await
        async def update_weights(self, global_steps=None):
            try:
                return await _publish(self, global_steps)
            except BaseException:
                if self.phase_runtime is not None:
                    self.phase_runtime.state = "FAILED"
                raise

    class ScaleAgentLoopManager(phase.PhasedAgentLoopManager):
        @auto_await
        async def generate_sequences(self, prompts):
            from . import scale_scoring
            runtime = self.phase_runtime
            uids = list(prompts.non_tensor_batch["uid"])
            domains = [str(x) for x in prompts.non_tensor_batch["data_source"]]
            step = int(prompts.meta_info["global_steps"])
            version = runtime.checkpoint.published_step
            validation = bool(prompts.meta_info.get("validate", False))
            replay = getattr(self, "validation_only", False)
            fast = getattr(self, "fast_validation", False)
            recovery = getattr(self, "dual_recovery", False)
            dual = recovery or getattr(self, "dual_training", False)
            _need(not replay or validation, "No training draws during replay")
            size = (1024 if replay or fast else VALIDATION_BATCH) if validation else BATCH
            _need(len(prompts) == len(domains) == len(uids) == len(set(uids)) == size
                  and version == (step if validation else step-1) and step <= runtime.checkpoint.limit
                  and (not validation or (runtime.checkpoint.nodes == (2 if dual else 3) and runtime.checkpoint.limit != 2
                                          and (step == 55 if recovery or getattr(self, "triple_probe", False) else step % 10 == 0))), "Wrong draw or stale student")
            if "priority" in prompts.non_tensor_batch:
                _need(list(prompts.non_tensor_batch["priority"]) == list(range(size)), "Unexpected priority")

            async def generation():
                await self.router.begin.remote(step, version, domains, validation)
                if validation and (replay or fast):
                    from .val_kv import monitor
                    filename = "val_kv.jsonl" if replay else f"val_kv_{step}.jsonl"
                    async with monitor(runtime.checkpoint.replicas, self.scale_folder / filename):
                        batch = await AgentLoopManager.generate_sequences(self, prompts)
                else:
                    batch = await AgentLoopManager.generate_sequences(self, prompts)
                joint.check_response_versions(batch, version)
                rows, report = await self.router.finish.remote(step)
                if validation:
                    # The native validation path skips teacher metadata entirely.
                    width = batch.batch["prompts"].shape[1]
                    mask = batch.batch["attention_mask"]
                    lengths = zip(mask[:, :width].sum(-1).tolist(), mask[:, width:].sum(-1).tolist(), strict=True)
                    _need([(p, r) for p, r, _ in rows] == list(lengths), "Wrong validation response lengths")
                    runtime.recorder.event("joint_dispatch", "VERIFIED", validation=True, **report)
                    return batch
                fields = batch.non_tensor_batch
                phase.require_same_order(uids, fields[phase.FIELDS[0]])
                phase.require_same_order(domains, fields[phase.FIELDS[1]])
                _need(len(rows) == BATCH and all((p, r) == (pl, rl) for (p, r, _), pl, rl in zip(
                    rows, fields[phase.FIELDS[3]], fields[phase.FIELDS[4]], strict=True)),
                    "Router and measured generation lengths disagree")
                runtime.recorder.event("joint_dispatch", "VERIFIED", validation=False, **report)
                return batch

            async def scoring(batch):
                return await scale_scoring.parallel_score(self, prompts, batch)

            return await runtime.generate(generation, scoring, validate=validation, expected_count=size)

    for cls in (ScaleClient, ScaleAgentLoopManager, ScaleLLMServerManager, ScaleCheckpointEngineManager):
        cls.__qualname__ = cls.__name__
        globals()[cls.__name__] = cls


def __getattr__(name):
    if name in _ADAPTERS:
        _load_adapters()
        return globals()[name]
    raise AttributeError(name)


def _bind(trainer, observer=None):
    nodes = validate_config(trainer.config)
    manager, teachers = trainer.llm_server_manager, trainer.teacher_model_manager
    agent, checkpoint = trainer.async_rollout_manager, trainer.checkpoint_manager
    _need(isinstance(teachers, phase.ParkedMultiTeacherModelManager)
          and isinstance(manager, ScaleLLMServerManager) and manager.parked_teachers is teachers
          and isinstance(agent, ScaleAgentLoopManager) and isinstance(agent.llm_client, ScaleClient)
          and isinstance(checkpoint, ScaleCheckpointEngineManager) and checkpoint.student_asleep
          and checkpoint.nodes == nodes and checkpoint.replicas is manager.get_replicas(), "Bad scale binding")
    check_replicas(trainer.actor_rollout_wg, checkpoint.replicas, nodes)
    checkpoint.start = trainer.config.mopd.segment_start
    checkpoint.limit = trainer.config.mopd.segment_limit
    agent.router = manager.global_load_balancer
    agent.validation_only = trainer.config.mopd.get("validation_only", False)
    agent.fast_validation = trainer.config.mopd.get("fast_validation", False)
    agent.dual_recovery = trainer.config.mopd.get("dual_recovery", False)
    agent.triple_probe = trainer.config.mopd.get("triple_probe", False)
    agent.dual_training = trainer.config.mopd.get("dual_training", False)
    agent.scale_tokenizer = trainer.tokenizer
    agent.scale_folder = Path(trainer.config.mopd.run_dir) / "attempts" / os.environ["D4_MOPD_ATTEMPT"]
    if observer is not None:
        teachers.phase_recorder.observer = observer
    runtime = phase.PhaseRuntime(checkpoint, teachers, teachers.phase_recorder)
    checkpoint.phase_runtime = agent.phase_runtime = trainer.phase_runtime = runtime
    return runtime


@contextmanager
def install():
    """Install only while this independent Ray driver owns the native startup hooks."""
    original = phase.teacher_initialization_hook
    with phase._INIT_LOCK:
        _need(original is joint._NATIVE_HOOK, "Nested scale hook")
        joint.verify_upstream_contract()
        pools = {}

        def pool_manager(config, mapping):
            from verl.single_controller.ray.base import ResourcePoolManager
            from verl.trainer.ppo.utils import Role
            nodes = validate_config(config)
            _need(set(mapping) in ({Role.ActorRollout, Role.TeacherModel},
                                    {Role.ActorRolloutRef, Role.TeacherModel}), "Unexpected scale role")
            return ResourcePoolManager(resource_pool_spec={k: [8] for k in POOLS[:nodes]},
                mapping={r: POOLS[int(r == Role.TeacherModel)] for r in mapping},
                max_colocate_count=3, resource_pool_dict=pools)

        @contextmanager
        def hook(config, observer=None):
            from verl.experimental import teacher_loop
            from verl.trainer.ppo import ray_trainer
            from verl.workers.rollout.llm_server import LLMServerManager
            _load_adapters()
            with original(config, observer):
                _need(ray_trainer.LLMServerManager is LLMServerManager, "Competing rollout hook")

                class BoundManager(ScaleLLMServerManager):
                    parked_teachers = None

                BoundManager.pools = pools

                class Capture(teacher_loop.MultiTeacherModelManager):
                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        _need(self.phase_state == "ASLEEP" and BoundManager.parked_teachers is None,
                              "Missing or repeated parked teachers")
                        BoundManager.parked_teachers = self

                with joint._replace(teacher_loop, "MultiTeacherModelManager", Capture), \
                     joint._replace(ray_trainer, "LLMServerManager", BoundManager):
                    yield

        with joint._replace(phase, "shared_resource_pool_manager", pool_manager), \
             joint._replace(phase, "teacher_initialization_hook", hook), \
             joint._replace(phase, "bind_phase_runtime", _bind):
            yield


def _verify_triple_placement(fields, events, rewards):
    """Both 8-rank reward groups borrow sleeping engines. Only N2 shares teachers."""
    _need(sorted(r.get("node", 0) for r in rewards) == [2, 3], "Missing reward group")
    for row in rewards:
        n = row["node"]
        expected = fields["student_devices"][8*(n-1):8*n]
        _need(len(row["devices"]) == 8 and {tuple(d) for d in row["devices"]} == set(expected)
              and (n != 2 or set(expected) == set(fields["teacher_devices"])), "Wrong reward devices")

    def at(stage, event="VERIFIED", **kw):
        hits = [i for i, e in enumerate(events) if e["stage"] == stage and e["event"] == event
                and all(e.get(k) == v for k,v in kw.items())]
        _need(len(hits) == 1, f"Missing or repeated triple event {stage} {kw}")
        return hits[0]

    sync = at("triple_weight_sync", step=55)
    publication = at("joint_versions", step=55)
    sleep = at("student_sleep", "FINISH")
    teachers = at("teachers_sleep", "FINISH")
    early = at("triple_reward_dispatch", node=3, step=56)
    late = at("triple_reward_dispatch", node=2, step=56)
    _need(sync < publication < sleep < at("teachers_wake", "FINISH") < early < teachers < late,
          "Invalid REINFORCE launch or teacher handoff")
    for n in (2, 3):
        for step in (55, 56):
            idx = at("triple_reward_idle", node=n, step=step)
            workers = events[idx]["workers"]
            _need((idx < sync if step == 55 else late < idx < at("joint_versions", step=56))
                  and sorted(r["rank"] for r in workers) == list(range(8))
                  and all(r["buffers"] > 0 and r["threads"] == 1 and
                          0 <= r["reserved_gib"] < math.inf for r in workers),
                  "Incomplete triple reward offload")


def verify_trace(folder, identity, start, end, *, nodes=None, sync_end=None, training=False, replay=False,
                 fast_validation=False, dual_recovery=False, dual_training=False, triple_probe=False):
    """Recheck placement, all actual response work, and every publication offline."""
    folder = Path(folder)
    if nodes is None:
        nodes = read(folder / "request.json")["nodes"]
    last = end if sync_end is None else sync_end
    _need(type(fast_validation) is bool and (not fast_validation or (training and not replay and start >= 8)),
          "Unexpected live validation trace")
    val_size = 1024 if replay or fast_validation else VALIDATION_BATCH
    if replay:
        _need(training and start == end == last == 10, "Replay must have no update")
    _need(type(dual_recovery) is bool and type(dual_training) is bool and not (dual_recovery and dual_training),
          "Conflicting two-node traces")
    _need(type(triple_probe) is bool and (not triple_probe or
          (not dual_recovery and not dual_training and not replay and training and fast_validation
           and nodes == 3 and (start, end, last) == (55, 56, 56))), "Invalid three-node diagnostic trace")
    if dual_recovery:
        _need(training and fast_validation and nodes == 2 and (start, end, last) == (55, 56, 56),
              "Missing or unexpected dual recovery segment")
    elif dual_training:
        _need(training and fast_validation and nodes == 2 and dual_training_start(start)
              and start <= last <= end <= 200 and last in (end, end-1),
              "Unexpected two-node training segment")
    elif training:
        _need(nodes == 3 and 0 <= start <= last <= end <= 200 and last in (end, end-1),
              "Unexpected training segment")
    else:
        _need((start, end, sync_end) == (0, 2, None) and nodes in (3, 4), "Unexpected scale segment")
    events = [json.loads(line) for line in (folder / "phase_events.jsonl").read_text().splitlines()]
    _need(all(e["event"] != "ERROR" or (last < end and e["stage"] == "student_weight_sync"
              and e.get("step") == end) for e in events), "Failed scale phase")
    verified = [e for e in events if e["event"] == "VERIFIED"]
    placement, = [e for e in verified if e["stage"] == "joint_placement"]
    fields = check_placement([tuple(i) for i in placement["student_devices"]],
                             [tuple(i) for i in placement["teacher_devices"]], nodes, dual_recovery=dual_recovery)
    _need(placement["nodes"] == nodes and all(fields[k] == placement[k] for k in
          ("node_ids", "actor_node", "teacher_node", "reward_pool_node")) and
          placement["auxiliary_ranks"] == [i for i in range(2, nodes*2) for _ in range(4)],
          "Changed rollout placement")
    rewards = [e for e in verified if e["stage"] == "reward_replica"]
    if triple_probe:
        _verify_triple_placement(fields, events, rewards)
    elif dual_recovery:
        _need(len(rewards) == 1 and len(rewards[0].get("devices", [])) == 8
              and {tuple(d) for d in rewards[0]["devices"]} == set(fields["teacher_devices"]),
              "Reward replica did not reuse exactly the eight teacher GPUs")
        stages = {"shared_reward_idle", "shared_reward_ready", "joint_versions",
                  "teachers_sleep", "teachers_wake", "student_sleep"}
        trace = [(e["stage"], e["event"], e.get("step")) for e in events if e["stage"] in stages
                 and e["event"] in ("VERIFIED", "FINISH")]
        _need(trace == [
            ("shared_reward_idle", "VERIFIED", 55), ("joint_versions", "VERIFIED", 55),
            ("student_sleep", "FINISH", None), ("teachers_wake", "FINISH", None),
            ("teachers_sleep", "FINISH", None), ("shared_reward_ready", "VERIFIED", 56),
            ("shared_reward_idle", "VERIFIED", 56), ("joint_versions", "VERIFIED", 56)],
            "Missing or out-of-order teacher and reward handoff")
        for ev in verified:
            if ev["stage"] == "shared_reward_idle":
                workers = ev.get("workers", [])
                _need(len(workers) == 8 and sorted(r["rank"] for r in workers) == list(range(8))
                      and all(r["buffers"] > 0 and r["threads"] == 1 and
                              0 <= r["reserved_gib"] < math.inf for r in workers),
                      "Missing per-rank reward offload")
    elif dual_training:
        _need(not rewards, "Separate reward replica forbidden on two nodes")
    else:
        _need(len(rewards) == 1 and len(rewards[0]["devices"]) == 8 and
              {tuple(d) for d in rewards[0]["devices"]} == set(fields["student_devices"][16:24]),
              "Reward group did not reuse the third rollout pool")
    stream = [e for e in verified if e["stage"].startswith("joint_")]
    _need(stream and stream[0] == placement, "Missing initial scale placement")
    cursor = 1
    history = {} if start == 0 else None
    for version in range(start, end + 1):
        # A segment may have saved its checkpoint immediately before a lost
        # publication. Only a new attempt can supply that last sync receipt.
        if version > last and cursor == len(stream):
            break
        _need(cursor < len(stream) and stream[cursor]["stage"] == "joint_versions",
              "Missing or misplaced weight publication")
        v = stream[cursor]
        cursor += 1
        _need(v["step"] == version and v["versions"] == [[i, version] for i in range(nodes*2)],
              "Missing active replica version")
        if version <= last:
            sync = read(folder / f"sync_{version}.json")
            _need(sync["status"] == "PASS" and sync["step"] == version and sync["identity"] == identity
                  and sync["replicas"] == nodes * 2, "Missing active replica weight receipt")
        batches = 0
        while cursor < len(stream) and stream[cursor].get("validation") is True:
            d = stream[cursor]
            counts = d["prompts_by_replica"]
            batches += 1
            cursor += 1
            _need(training and version <= last and (version == 55 if dual_recovery or triple_probe else version % 10 == 0) and d["stage"] == "joint_dispatch"
                  and d["step"] == d["weight_step"] == version and d["batch"] == batches
                  and len(counts) == nodes*2 and all(type(n) is int and n >= 0 for n in counts)
                  and sum(counts) == val_size and d["response_tokens"] >= val_size,
                  "Stale or misplaced evaluation batch")
            if fast_validation:
                replicas = d["by_replica"]
                _need(d["window"] == WINDOW and 0 < d["queue_peak"] <= d["deferred"] <= val_size
                      and [r["rank"] for r in replicas] == list(range(nodes*2))
                      and [r["prompts"] for r in replicas] == counts and min(counts) > 0
                      and all(0 < r["peak"] <= WINDOW and r["work"] == r["active"] == 0 for r in replicas)
                      and sum(r["response_tokens"] for r in replicas) == d["response_tokens"],
                      "Unverified live validation dispatch")
        if training and (version == 55 if dual_recovery or triple_probe else version % 10 == 0) and version <= last:
            # A verified canonical validation can be reused on restart. Such a
            # cache hit produces no local generation or validation receipt.
            if not batches:
                _need(not (replay or dual_recovery or triple_probe), "Fresh validation required for replay or recovery")
                cached = folder.parent.parent / "validation" / f"step_{version}.json"
                _need(version == start and cached.is_file() and not (folder / f"validation_{version}.json").exists(),
                      "Missing validation draws")
                row = read(cached)
                _need(row["identity"] == identity and row["step"] == version and row["status"] == "PASS"
                      and row["split"] == "validation", "Foreign validation cache")
            else:
                _need(batches == 1024 // val_size, "Incomplete or duplicated validation")
        if version == end:
            break
        _need(cursor < len(stream) and stream[cursor]["stage"] == "joint_dispatch",
              "Missing training draw")
        d = stream[cursor]
        cursor += 1
        step = version + 1
        u = read(folder / f"update_{step}.json")
        replicas = d["by_replica"]
        _need(d["step"] == step and d["weight_step"] == step - 1 and d["validation"] is False
              and d["window"] == WINDOW and 0 < d["queue_peak"] <= d["deferred"] <= BATCH
              and [r["rank"] for r in replicas] == list(range(nodes*2))
              and [r["prompts"] for r in replicas] == d["prompts_by_replica"]
              and sum(d["prompts_by_replica"]) == BATCH, "Unverified scale batch dispatch")
        _need(all(0 < r["peak"] <= WINDOW and r["active"] == r["work"] == 0 and
                  min(r["prompt_tokens"], r["response_tokens"]) >= r["prompts"] > 0
                  and 0 <= r["first_s"] <= r["last_s"] < math.inf for r in replicas), "Bad server telemetry")
        if triple_probe:
            from .scale_rollout import verify_tail
            verify_tail(d)
        finish = [r["last_s"] for r in replicas]
        _need(u["identity"] == identity and u["step"] == step and set(u["domains"]) == set(DOMAINS)
              and d["response_tokens"] == sum(r["response_tokens"] for r in replicas)
              == sum(r["response_tokens"] for r in u["domains"].values())
              and math.isclose(max(finish)-min(finish), d["finish_gap_s"]), "Generated workload mismatch")
        if training:
            prior = d["prior_mean_response"]
            _need((prior == history if history is not None else set(prior) == set(DOMAINS)
                   and all(type(v) is int and 0 < v < 65536 for v in prior.values())),
                  "Changed rollout cost estimates")
            history = _means(u, identity, step)
    _need(cursor == len(stream), "Extraneous rollout evidence")
