"""Pinned verl CPU integration. GPU and Ray RPC endpoints are stand-ins."""
from copy import deepcopy
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

from d3_verl import plan, topology as joint, weight_sync
from d4_mopd import DOMAINS, phase_runtime as phase
from d4_mopd.spec import load_spec

VERL = Path(os.environ.get("D4_MOPD_VERL_SRC", Path(__file__).resolve().parents[3] / "upstream_verl"))
sys.path.append(str(VERL))
Error = phase.PhaseContractError


@pytest.fixture(scope="module")
def config(tmp_path_factory):
    folder = tmp_path_factory.mktemp("joint")
    base = dict(spec=load_spec(), verl_src=str(VERL), max_prompt_tokens=4096,
                data={s: [str(folder / (s + ".parquet"))] for s in ("train", "validation", "test")},
                student={"path": str(folder / "student")},
                teachers={d: {"path": str(folder / d)} for d in DOMAINS},
                manifest_path=str(folder / "manifest.json"), identity="mock")
    return plan.compose(base, dict(root=str(folder), folder=str(folder / "attempts" / "mock"),
                                   identity="mock", upstream="checkout", sampler_identity="sampler",
                                   start=8, limit=200))


def test_upstream_and_scoped_factory_restoration(config):
    from verl.experimental import teacher_loop
    from verl.trainer.ppo import ray_trainer
    from verl.trainer.ppo.utils import Role
    from verl.utils.import_utils import load_class_from_fqn

    assert joint.verify_upstream_contract(VERL / "verl") == {**phase.UPSTREAM_SHA256, **joint.UPSTREAM_SHA256}
    old = phase.teacher_initialization_hook, teacher_loop.MultiTeacherModelManager, ray_trainer.LLMServerManager
    with pytest.raises(RuntimeError, match="interrupted"):
        with joint.install():
            pool = phase.shared_resource_pool_manager(config, {Role.ActorRollout: "", Role.TeacherModel: ""})
            assert pool.resource_pool_spec == {"global_pool": [8], "teacher_pool": [8]}
            assert pool.get_n_gpus() == 16 and pool.mapping[Role.TeacherModel] == "teacher_pool"
            with pytest.raises(Error):
                phase.shared_resource_pool_manager(config, {Role.ActorRollout: ""})
            with phase.teacher_initialization_hook(config):
                r = config.actor_rollout_ref.rollout
                assert load_class_from_fqn(r.checkpoint_manager_class) is joint.JointCheckpointEngineManager
                assert load_class_from_fqn(r.agent.agent_loop_manager_class) is joint.JointAgentLoopManager
                assert issubclass(teacher_loop.MultiTeacherModelManager, phase.ParkedMultiTeacherModelManager)
                assert issubclass(ray_trainer.LLMServerManager, joint.JointLLMServerManager)
                raise RuntimeError("interrupted")
    assert old == (phase.teacher_initialization_hook, teacher_loop.MultiTeacherModelManager,
                   ray_trainer.LLMServerManager)


@pytest.mark.parametrize("key,value", [
    ("mopd.execution_profile", "single_node"), ("mopd.d3_joint_rollout", False),
    ("trainer.nnodes", 2), ("distillation.nnodes", 2), ("data.train_batch_size", 512),
    ("actor_rollout_ref.actor.megatron.tensor_model_parallel_size", 4),
    ("actor_rollout_ref.rollout.n", 4), ("actor_rollout_ref.rollout.max_model_len", 8192),
    ("actor_rollout_ref.rollout.max_num_seqs", 8), ("actor_rollout_ref.rollout.free_cache_engine", False),
    ("actor_rollout_ref.rollout.tensor_model_parallel_size", 2),
    ("actor_rollout_ref.rollout.checkpoint_engine.backend", "naive"),
])
def test_no_other_topology_or_budget(config, key, value):
    from omegaconf import OmegaConf
    bad = deepcopy(config)
    OmegaConf.update(bad, key, value)
    with pytest.raises(Error):
        joint.validate_config(bad)


def test_actual_bundles_checked():
    a, b = [[(node, str(i)) for i in range(8)] for node in ("A", "B")]
    assert joint.check_placement(a, b, b[::-1])["teacher_node"] == "B"
    for args in [(a, a, a), (a, b[:-1], b), (a, b, b[:4] * 2), (a, b, a), (a, b, b[:7] + a[:1])]:
        with pytest.raises(Error):
            joint.check_placement(*args)


def test_each_replica_required_on_training_batches():
    before = [10, 11, 12, 13]
    assert joint.check_routing(before, [522, 523, 524, 525], 2048, False) == [512] * 4
    assert joint.check_routing(before, [11, 11, 12, 13], 1, True) == [1, 0, 0, 0]
    for after in [[1034, 1035, 12, 13], [1034, 1035, 13, 14], [1034, 1035]]:
        with pytest.raises(Error):
            joint.check_routing(before, after, 2048, False)


@pytest.mark.parametrize("key", ["global_steps", "min_global_steps", "max_global_steps"])
def test_stale_or_missing_response_version(key):
    class Output:
        non_tensor_batch = {k: [8, 8] for k in ("global_steps", "min_global_steps", "max_global_steps")}

        def __len__(self):
            return 2

    output = Output()
    joint.check_response_versions(output, 8)
    output.non_tensor_batch[key][-1] = 7
    with pytest.raises(Error, match="stale"):
        joint.check_response_versions(output, 8)
    del output.non_tensor_batch[key]
    with pytest.raises(Error, match="missing"):
        joint.check_response_versions(output, 8)


def rpc(fn):
    async def remote(*args):
        return fn(*args)
    return NS(remote=remote)


def worker(node, device, rank):
    return NS(__ray_call__=rpc(lambda fn: (node, str(device))), get_replica_rank=rpc(lambda: rank))


def test_native_joint_replica_and_phase_flow(config, monkeypatch):
    from verl.checkpoint_engine.base import CheckpointEngineRegistry
    from verl.experimental import teacher_loop
    from verl.single_controller.ray.base import RayResourcePool
    from verl.trainer.ppo import ray_trainer
    from verl.workers.rollout import replica, llm_server

    records, sleeps = [], []
    actors = NS(world_size=8, workers=[worker("A", i, i // 4) for i in range(8)])
    pool = RayResourcePool([8], max_colocate_count=3)
    pool.pgs = [object()]  # No Ray cluster. Both native TP4 subpools reuse this object.

    class Replica(replica.RolloutReplica):
        async def launch_servers(self):
            self._server_address = f"server_{self.replica_rank}"
            self._server_handle = NS(replica_rank=self.replica_rank, global_steps=None)
            self._server_handle.__ray_call__ = rpc(lambda fn: fn(self._server_handle))
            self.servers = [self._server_handle]

        async def sleep(self):
            sleeps.append(self.replica_rank)

    def init_teachers(self, config, resource_pool):
        self.phase_recorder = phase.StageRecorder(emit=records.append)
        self.phase_state = "ASLEEP"
        self.resource_pool = resource_pool
        self.teacher_model_managers = {}
        for i, key in enumerate(DOMAINS):
            pair = NS(config=NS(tensor_model_parallel_size=2),
                      workers=[worker("B", 2 * i + j, 0) for j in range(2)])
            self.teacher_model_managers[key] = NS(rollout_replicas=[pair])

    def group(resource_pool, ray_cls_with_init, **kw):
        rank = ray_cls_with_init.kwargs["replica_rank"]
        start = resource_pool.start_bundle_index
        assert start == (rank - 2) * 4
        return NS(workers=[worker("B", i, rank) for i in range(start, start + 4)])

    async def router_init(self):
        self.router = self._load_balancer_cls(dict(zip(self.server_addresses, self.server_handles)))
        self.global_load_balancer = NS(counts=rpc(self.router.counts))

    monkeypatch.setattr(phase.ParkedMultiTeacherModelManager, "__init__", init_teachers)
    monkeypatch.setattr(replica, "RayWorkerGroup", group)
    monkeypatch.setattr(llm_server, "get_rollout_replica_class", lambda *a, **k: Replica)
    monkeypatch.setattr(joint.JointLLMServerManager, "_init_global_load_balancer", router_init)
    monkeypatch.setattr(CheckpointEngineRegistry, "get", lambda backend: object())

    with joint.install(), phase.teacher_initialization_hook(config):
        teachers = teacher_loop.MultiTeacherModelManager(config, pool)
        servers = ray_trainer.LLMServerManager.create(config=config, worker_group=actors,
                                                       rollout_resource_pool=RayResourcePool([8]))
    assert records[1]["stage"] == "joint_placement" and records[1]["actor_node"] == "A"
    replicas = servers.get_replicas()
    assert [r.replica_rank for r in replicas] == [0, 1, 2, 3]
    with pytest.raises(Error):
        joint.check_replicas(actors, replicas[:2])
    with pytest.raises(Error):
        joint.check_replicas(NS(world_size=16, workers=actors.workers * 2), replicas)

    ckpt = joint.JointCheckpointEngineManager(config.actor_rollout_ref.rollout.checkpoint_engine,
                                             actors, replicas)
    try:
        ckpt.sleep_replicas()
        assert sorted(sleeps) == [0, 1, 2, 3]
        loop = joint.JointAgentLoopManager(config, llm_client=servers.get_client())
        trainer = NS(config=config, checkpoint_manager=ckpt, async_rollout_manager=loop,
                     llm_server_manager=servers, teacher_model_manager=teachers, actor_rollout_wg=actors)
        runtime = joint.bind_phase_runtime(trainer)

        async def sync(manager, step):
            for r in manager.replicas:
                if r.replica_rank != 3 or step == 8:
                    r.server_handle.global_steps = step
            return {"step": step}

        monkeypatch.setattr(weight_sync, "sync_replicas", sync)
        assert ckpt.update_weights(8) == {"step": 8}
        assert not ckpt.student_asleep and ckpt.published_step == 8

        class Prompts:
            meta_info = {"global_steps": 9}
            non_tensor_batch = dict.fromkeys(("global_steps", "min_global_steps", "max_global_steps"), [8] * 2048)

            def __len__(self):
                return 2048

        async def generation(self, prompts):
            async def generate():
                for i in range(len(prompts)):
                    servers.router.acquire_server(str(i))
                return prompts

            async def score(batch):
                assert sorted(sleeps) == [0, 0, 1, 1, 2, 2, 3, 3]
                assert teachers.phase_state == "AWAKE"
                return batch

            return await runtime.generate(generate, score, validate=False, expected_count=len(prompts))

        async def wake():
            teachers.phase_state = "AWAKE"

        async def park():
            teachers.phase_state = "ASLEEP"

        monkeypatch.setattr(teachers, "wake_teachers", wake)
        monkeypatch.setattr(teachers, "sleep_teachers", park)
        monkeypatch.setattr(phase.PhasedAgentLoopManager, "generate_sequences", generation)
        assert len(loop.generate_sequences(Prompts())) == 2048
        assert records[-1]["prompts_by_replica"] == [512] * 4
        assert records[-1]["weight_step"] == 8
        ckpt.sleep_replicas()  # Native trainer calls this again. It must be idempotent.
        assert len(sleeps) == 8
        runtime.assert_training_ready()
        with pytest.raises(Error, match="Stale"):
            ckpt.update_weights(9)
        assert runtime.state == "FAILED"
        with pytest.raises(Error):
            runtime.assert_training_ready()
    finally:
        ckpt.close()
