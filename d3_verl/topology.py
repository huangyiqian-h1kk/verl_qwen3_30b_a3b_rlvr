"""Two-node D³ R=1 rollout over a single 8-rank Megatron training group.

A owns hybrid replicas 0/1. B runs replicas 2/3 in the exact same placement
group as the four parked teachers. Only the native actor worker group trains.
The existing phase controller drains every student before waking any teacher.
"""
from contextlib import contextmanager
import hashlib
import importlib
from pathlib import Path

from d4_mopd import DOMAINS, phase_runtime as phase
from d4_mopd.phase_runtime import _need

PROFILE = "joint_rollout"
UPSTREAM_SHA256 = {
    "checkpoint_engine/nccl_checkpoint_engine.py": "e32bfa5d650d86016e8e38307c7b26eb81e818bc1e809202dd62a55bd6cb22a6",
    "workers/rollout/llm_server.py": "a31a51faf3bc7a877628eff52917cb442b1d3e17ae5249a7f3cdbc9282a45e96",
    "workers/rollout/router.py": "3c6f74df9fdaea7d1b6c71f0994ef70d47f951035cd61df77db719e815be9263",
    "workers/rollout/vllm_rollout/vllm_rollout.py": "e82e1c6782573e03c871b982eb0653801f54cb1647367a604aa8b1c5454773cb",
    "workers/engine_workers.py": "23c8053c2b3c555de5b37fbe27b7be664cf5b884e6c64ea7be1cd85402b30dfe",
}
_NATIVE_HOOK = phase.teacher_initialization_hook
_ADAPTERS = ("JointCheckpointEngineManager", "JointAgentLoopManager", "JointLLMServerManager")


def verify_upstream_contract(root=None):
    if root is None:
        root = Path(importlib.import_module("verl").__file__).resolve().parent
    pins = phase.verify_upstream_contract(root)
    for name, digest in UPSTREAM_SHA256.items():
        path = Path(root) / name
        _need(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
              f"Missing or changed pinned joint rollout source: {path}")
    return {**pins, **UPSTREAM_SHA256}


def validate_config(config):
    _need(config.mopd.execution_profile == PROFILE and phase.is_phased_config(config),
          "Explicit joint_rollout profile and d3_joint_rollout=True required")
    a, b = config.trainer, config.distillation
    _need((a.nnodes, a.n_gpus_per_node, b.nnodes, b.n_gpus_per_node) == (1, 8, 1, 8)
          and b.enabled and b.teacher_key == "data_source", "Expected one actor and one teacher node")
    actor, roll = config.actor_rollout_ref.actor, config.actor_rollout_ref.rollout
    m = actor.megatron
    _need((m.tensor_model_parallel_size, m.pipeline_model_parallel_size, m.expert_model_parallel_size)
          == (2, 2, 2), "Actor TP/PP/EP must remain 2/2/2")
    _need((config.data.train_batch_size, actor.ppo_mini_batch_size, actor.ppo_epochs,
           roll.n, roll.max_model_len, actor.ppo_max_token_len_per_gpu, roll.log_prob_max_token_len_per_gpu)
          == (2048, 2048, 1, 1, 65536, 65536, 65536), "B2048/R1/64K budgets required")
    _need(roll.name == "vllm" and roll.free_cache_engine and roll.get("enable_sleep_mode", True)
          and not roll.disaggregation.enabled and not roll.get("router_config_path")
          and not roll.get("full_determinism", False)
          and (roll.n_gpus_per_node, roll.tensor_model_parallel_size, roll.data_parallel_size,
               roll.pipeline_model_parallel_size, roll.max_num_seqs, roll.max_num_batched_tokens)
          == (8, 4, 1, 1, 16, 8192), "Expected sleepable TP4 vLLM with unchanged scheduling budgets")
    _need(roll.checkpoint_engine.backend == "nccl"
          and roll.agent.agent_loop_manager_class == __name__ + ".JointAgentLoopManager"
          and roll.checkpoint_manager_class == __name__ + ".JointCheckpointEngineManager",
          "Joint rollout requires explicit checkpoint and agent loop adapters")


def resource_pool_manager(config, mapping):
    validate_config(config)
    from verl.single_controller.ray.base import ResourcePoolManager
    from verl.trainer.ppo.utils import Role
    _need(set(mapping) in ({Role.ActorRollout, Role.TeacherModel}, {Role.ActorRolloutRef, Role.TeacherModel}),
          "Only the actor and four domain teachers may own resource pools")
    return ResourcePoolManager(
        resource_pool_spec={"global_pool": [8], "teacher_pool": [8]},
        mapping={role: "teacher_pool" if role == Role.TeacherModel else "global_pool" for role in mapping},
        max_colocate_count=3,
    )


def check_replicas(actor_wg, replicas):
    _need(actor_wg.world_size == len(actor_wg.workers) == 8, "Expected eight actor ranks")
    _need([r.replica_rank for r in replicas] == [0, 1, 2, 3], "Expected four ordered student replicas")
    _need([r.rollout_mode.name for r in replicas] == ["HYBRID"] * 2 + ["COLOCATED"] * 2,
          "Only replicas 0 and 1 may share the actor processes")
    _need(all(r.world_size == len(r.workers) == 4 and len(r.servers) == r.nnodes == 1
              and r.config.tensor_model_parallel_size == 4 and r.config.enable_sleep_mode
              and r.config.free_cache_engine and r.server_handle is not None for r in replicas),
          "Expected four sleepable TP4 replicas")
    _need(all(x is y for x, y in zip(actor_wg.workers, replicas[0].workers + replicas[1].workers, strict=True)),
          "Hybrid workers must be the original actor ranks")
    addresses = [r.server_address for r in replicas]
    _need(all(addresses) and len(set(addresses)) == 4, "Duplicate or missing student server address")


def check_placement(hybrid, auxiliary, teachers):
    """Check actual (Ray node id, GPU id) pairs, independently of requested pools."""
    def node(group):
        _need(len(group) == len(set(group)) == 8 and len({host for host, _ in group}) == 1,
              "Each pool must cover exactly eight distinct GPUs on one node")
        return group[0][0]

    a, b = node(hybrid), node(auxiliary)
    _need(a != b and node(teachers) == b and set(auxiliary) == set(teachers),
          "Auxiliary student replicas must cover precisely the teacher GPUs on a separate node")
    return {"actor_node": a, "teacher_node": b, "student_devices": hybrid + auxiliary,
            "teacher_devices": teachers}


def _worker_location(worker):
    import ray
    ctx = ray.get_runtime_context()
    device, = ctx.get_accelerator_ids()["GPU"]
    return ctx.get_node_id(), str(device)


async def _observe_placement(replicas, teachers):
    groups = teachers.teacher_model_managers
    _need(set(groups) == set(DOMAINS) and all(len(m.rollout_replicas) == 1 for m in groups.values()),
          "Expected a single TP2 teacher per domain")
    teacher_replicas = [groups[key].rollout_replicas[0] for key in DOMAINS]
    _need(all(len(r.workers) == r.config.tensor_model_parallel_size == 2 for r in teacher_replicas),
          "Expected four teacher pairs")
    locations = await phase.await_all([w.__ray_call__.remote(_worker_location)
                                       for r in replicas + teacher_replicas for w in r.workers])
    ranks = await phase.await_all([w.get_replica_rank.remote() for r in replicas[2:] for w in r.workers])
    _need(ranks == [2] * 4 + [3] * 4, "Remote adapters have wrong vLLM destination ranks")
    teachers.phase_recorder.event("joint_placement", "VERIFIED", auxiliary_ranks=ranks,
                                  **check_placement(locations[:8], locations[8:16], locations[16:]))


async def _launch(manager, teachers):
    from verl.single_controller.ray.base import split_resource_pool
    validate_config(manager.config)
    _need(manager.start_rank == 0 and manager.worker_group.world_size == 8,
          "Joint rollout requires a single eight-rank actor starting at rank zero")
    pool = teachers.resource_pool
    _need(teachers.phase_state == "ASLEEP" and pool.world_size == 8 and pool.pgs
          and manager.rollout_resource_pool is not pool, "Teacher placement must be established and asleep")
    # Reuse B's placement group. Allocating a new pool here would require a third host.
    pools = split_resource_pool(pool, split_size=4)
    _need([p.start_bundle_index for p in pools] == [0, 4]
          and all(p.pgs is pool.pgs and p.world_size == 4 for p in pools), "Bad auxiliary rollout partitions")
    replicas = [manager.rollout_replica_class(replica_rank=i, config=manager.rollout_config,
                                             model_config=manager.model_config, gpus_per_node=8)
                for i in range(4)]
    with teachers.phase_recorder.stage("joint_student_init"):
        await phase.await_all([r.init_hybrid(manager.worker_group) for r in replicas[:2]]
                              + [r.init_colocated(p) for r, p in zip(replicas[2:], pools, strict=True)])
        check_replicas(manager.worker_group, replicas)
        await _observe_placement(replicas, teachers)
    # Native LLMServerManager.create constructs one global load balancer *after* this returns.
    manager.rollout_replicas = replicas
    manager.server_handles = [r.server_handle for r in replicas]
    manager.server_addresses = [r.server_address for r in replicas]


def _version(server):
    return server.replica_rank, server.global_steps


async def _publish(manager, step):
    from .weight_sync import sync_replicas
    runtime = manager.phase_runtime
    _need(runtime is not None, "Unbound checkpoint manager")
    runtime.assert_training_ready()
    _need(type(step) is int and step >= 0, "Explicit student weight step required")
    check_replicas(manager.actor_wg, manager.replicas)
    with runtime.recorder.stage("student_weight_sync", step=step):
        result = await sync_replicas(manager, step)
        # vLLM sets global_steps only after its IPC transfer and cache reset.
        versions = await phase.await_all([r.server_handle.__ray_call__.remote(_version) for r in manager.replicas])
        _need(versions == [(i, step) for i in range(4)], "Stale or missing vLLM weight version")
        runtime.recorder.event("joint_versions", "VERIFIED", step=step, versions=versions)
        manager.published_step = step
        manager.student_asleep = False
        return result


def check_routing(before, after, expected, validate):
    _need(len(before) == len(after) == 4, "Joint rollout lost a server")
    counts = [end - start for start, end in zip(before, after, strict=True)]
    _need(sum(counts) == expected and all(n >= 0 for n in counts), "Prompt routing count mismatch")
    _need(validate or min(counts) > 0, "A student replica did not participate in training")
    return counts


def check_response_versions(output, expected):
    """The pinned LLM client and text-only agent preserve these per-response fields."""
    for key in ("global_steps", "min_global_steps", "max_global_steps"):
        steps = output.non_tensor_batch.get(key, ())
        _need(len(steps) == len(output) and all(step == expected for step in steps),
              f"Generated response has a missing or stale student version ({key})")


def _load_adapters():
    if all(name in globals() for name in _ADAPTERS):
        return
    verify_upstream_contract()
    from verl.checkpoint_engine import CheckpointEngineManager
    from verl.utils.ray_utils import auto_await
    from verl.workers.rollout.llm_server import LLMServerManager
    from verl.workers.rollout.router import GlobalRequestLoadBalancer

    class CountingRouter(GlobalRequestLoadBalancer):
        """Keep verl's native least-loaded policy and report actual dispatch per replica."""
        def __init__(self, servers, **kwargs):
            super().__init__(servers=servers, **kwargs)
            self.dispatched = dict.fromkeys(servers, 0)

        def acquire_server(self, request_id):
            sid, handle = super().acquire_server(request_id)
            self.dispatched[sid] += 1
            return sid, handle

        def counts(self):
            _need(list(self.dispatched) == self.get_all_servers(), "Student router membership changed")
            return list(self.dispatched.values())

    class JointLLMServerManager(LLMServerManager):
        async def _initialize_llm_servers(self, start_rank=None):
            _need(start_rank is None and self._load_balancer_cls is None, "Unexpected alternate rollout route")
            self._load_balancer_cls = CountingRouter
            await _launch(self, self.parked_teachers)

    class JointCheckpointEngineManager(CheckpointEngineManager):
        def __init__(self, config, actor_wg, replicas):
            _need(config.backend == "nccl", "No local-only weight transport for joint rollout")
            check_replicas(actor_wg, replicas)
            super().__init__(config=config, actor_wg=actor_wg, replicas=replicas)
            self.student_asleep = False
            self.published_step = None
            self.phase_runtime = None

        @auto_await
        async def sleep_replicas(self):
            runtime = self.phase_runtime
            if runtime is not None:
                runtime.assert_teachers_asleep()
            if self.student_asleep:
                return
            try:
                await phase.await_all([r.sleep() for r in self.replicas])
                self.student_asleep = True
            except BaseException:
                if runtime is not None:
                    runtime.state = "FAILED"
                raise

        @auto_await
        async def update_weights(self, global_steps=None):
            try:
                return await _publish(self, global_steps)
            except BaseException:
                if self.phase_runtime is not None:
                    self.phase_runtime.state = "FAILED"
                raise

    class JointAgentLoopManager(phase.PhasedAgentLoopManager):
        @auto_await
        async def generate_sequences(self, prompts):
            runtime = self.phase_runtime
            _need(runtime is not None, "Unbound joint rollout")
            try:
                validate = bool(prompts.meta_info.get("validate", False))
                step = prompts.meta_info["global_steps"]
                version = runtime.checkpoint.published_step
                _need(version == (step if validate else step - 1), "Generation requested with stale student")
                before = await self.joint_router.counts.remote()
                output = await super().generate_sequences(prompts)
                check_response_versions(output, version)
                after = await self.joint_router.counts.remote()
                counts = check_routing(before, after, len(prompts), validate)
                runtime.recorder.event("joint_dispatch", "VERIFIED", step=step, weight_step=version,
                                       validation=validate, prompts_by_replica=counts)
                return output
            except BaseException:
                runtime.state = "FAILED"
                raise

    for cls in (JointAgentLoopManager, JointCheckpointEngineManager, JointLLMServerManager):
        cls.__qualname__ = cls.__name__
        globals()[cls.__name__] = cls


def __getattr__(name):
    if name in _ADAPTERS:
        _load_adapters()
        return globals()[name]
    raise AttributeError(name)


def bind_phase_runtime(trainer, observer=None):
    validate_config(trainer.config)
    _load_adapters()
    ckpt, agent = trainer.checkpoint_manager, trainer.async_rollout_manager
    llm, teachers = trainer.llm_server_manager, trainer.teacher_model_manager
    _need(isinstance(teachers, phase.ParkedMultiTeacherModelManager)
          and isinstance(llm, JointLLMServerManager) and llm.parked_teachers is teachers
          and isinstance(ckpt, JointCheckpointEngineManager) and ckpt.student_asleep
          and isinstance(agent, JointAgentLoopManager) and ckpt.replicas is llm.get_replicas(),
          "Joint rollout initialization incomplete")
    check_replicas(trainer.actor_rollout_wg, ckpt.replicas)
    agent.joint_router = llm.global_load_balancer
    if observer is not None:
        teachers.phase_recorder.observer = observer
    runtime = phase.PhaseRuntime(ckpt, teachers, teachers.phase_recorder)
    ckpt.phase_runtime = agent.phase_runtime = trainer.phase_runtime = runtime
    return runtime


@contextmanager
def _replace(module, name, replacement):
    original = getattr(module, name)
    setattr(module, name, replacement)
    try:
        yield
    finally:
        changed = getattr(module, name) is not replacement
        setattr(module, name, original)
        _need(not changed, f"Unexpected concurrent modification of {name}")


@contextmanager
def teacher_initialization_hook(config, observer=None):
    """Bind the parked teachers to the student's factory only during native init_workers."""
    validate_config(config)
    _load_adapters()
    from verl.experimental import teacher_loop
    from verl.trainer.ppo import ray_trainer
    from verl.workers.rollout.llm_server import LLMServerManager

    with _NATIVE_HOOK(config, observer):
        _need(ray_trainer.LLMServerManager is LLMServerManager, "LLM server factory already modified")

        class BoundManager(JointLLMServerManager):
            parked_teachers = None

        class CaptureTeachers(teacher_loop.MultiTeacherModelManager):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                _need(self.phase_state == "ASLEEP" and BoundManager.parked_teachers is None,
                      "Missing or repeated teacher initialization")
                BoundManager.parked_teachers = self

        with _replace(teacher_loop, "MultiTeacherModelManager", CaptureTeachers), \
             _replace(ray_trainer, "LLMServerManager", BoundManager):
            yield


@contextmanager
def install():
    """Enter only in the dedicated Ray task runner process, before MOPDTrainer.init_workers."""
    with phase._INIT_LOCK:
        _need(phase.teacher_initialization_hook is _NATIVE_HOOK, "Nested joint rollout hook")
        verify_upstream_contract()
        with _replace(phase, "shared_resource_pool_manager", resource_pool_manager), \
             _replace(phase, "teacher_initialization_hook", teacher_initialization_hook), \
             _replace(phase, "bind_phase_runtime", bind_phase_runtime):
            yield
