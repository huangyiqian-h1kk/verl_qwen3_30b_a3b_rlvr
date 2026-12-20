"""Exercise the real pinned verl factories, using stand-ins at RPC/GPU boundaries."""
import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

from d3_verl import weight_sync
from d4_mopd import DOMAINS, phase_runtime as phase
from d4_mopd.spec import load_spec
from d4_teachers.common import write
from direct_verl import plan, scale_topology as scale
from direct_verl.scale_rollout import SlotRouter, BATCH, WINDOW

VERL = Path(os.environ.get("D4_MOPD_VERL_SRC", Path(__file__).resolve().parents[3] / "upstream_verl"))
sys.path.append(str(VERL))
Error = phase.PhaseContractError


def cfg(tmp_path, n):
    m = dict(spec=load_spec(), verl_src=str(VERL), max_prompt_tokens=4096,
             data={s: [str(tmp_path / (s + ".parquet"))] for s in ("train","validation","test")},
             student={"path": "student"}, teachers={d: {"path": d} for d in DOMAINS},
             manifest_path=str(tmp_path/"manifest.json"), identity="original")
    return plan.compose(m, dict(start=0, limit=2, root=str(tmp_path), folder=str(tmp_path/"attempts/probe"),
                       identity="diag", upstream="ref", sampler_identity="sampler", arm=f"scale{n}_probe",
                       tau=None, nodes=n))


@pytest.mark.parametrize("n", (3, 4))
def test_config_and_scope(tmp_path, n):
    from d4_mopd.preflight import validate_native_config
    from verl.utils.import_utils import load_class_from_fqn
    from verl.trainer.ppo import ray_trainer
    from verl.trainer.ppo.utils import Role

    c = cfg(tmp_path, n)
    native = ray_trainer.LLMServerManager
    with scale.install():
        assert validate_native_config(c)["student_gpus"] == 8
        rpm = phase.shared_resource_pool_manager(c, {Role.ActorRollout: "", Role.TeacherModel: ""})
        assert rpm.get_n_gpus() == 8*n and "reward_pool" in rpm.resource_pool_spec
        with phase.teacher_initialization_hook(c):
            assert issubclass(ray_trainer.LLMServerManager, scale.ScaleLLMServerManager)
            assert load_class_from_fqn(scale.CHECKPOINT) is scale.ScaleCheckpointEngineManager
            assert load_class_from_fqn(scale.AGENT) is scale.ScaleAgentLoopManager
        assert ray_trainer.LLMServerManager is native
    for key, value in (("mopd.direct_arm", "a"), ("trainer.nnodes", 2), ("trainer.test_freq", 10),
                       ("actor_rollout_ref.rollout.n", 4), ("actor_rollout_ref.rollout.max_num_seqs", 8),
                       ("actor_rollout_ref.rollout.max_model_len", 8192), ("data.train_batch_size", 512)):
        from omegaconf import OmegaConf
        bad = deepcopy(c)
        OmegaConf.update(bad, key, value)
        with pytest.raises(Error):
            scale.validate_config(bad)


@pytest.mark.parametrize("n", (3, 4))
def test_actual_devices(n):
    groups = [[(str(j), str(i)) for i in range(8)] for j in range(n)]
    loc = sum(groups, [])
    assert scale.check_placement(loc, groups[1], n)["reward_pool_node"] == "2"
    for student, teachers in [(loc, groups[2]), (loc[:-1], groups[1]), (loc[:-8]+groups[0], groups[1])]:
        with pytest.raises(Error):
            scale.check_placement(student, teachers, n)


@pytest.mark.parametrize("n", (3, 4))
def test_async_late_dispatch(n):
    # Hold every request on one replica until the others have drained the central queue.
    async def draw():
        router = SlotRouter(list(range(n * 2)))
        router.begin(1, 0, list(DOMAINS) * 512)
        held = []
        async def work(i):
            rank, handle = await router.acquire(str(i), i, 100, 65000)
            assert handle == rank
            if rank == 0:
                held.append(i)
            else:
                await asyncio.sleep(0)
                router.complete(str(i), rank, i % 4 + 1, 0)
        await asyncio.gather(*(work(i) for i in range(BATCH)))
        assert len(held) == WINDOW and not router.waiting
        with pytest.raises(Error):
            router.finish(1)
        for i in held:
            router.complete(str(i), 0, i % 4 + 1, 0)
        rows, report = router.finish(1)
        assert report["deferred"] == BATCH - WINDOW * n*2
        assert len(rows) == BATCH and [r[1] for r in rows] == [1, 2, 3, 4]*512
        assert report["response_tokens"] == 5120 and report["prompts_by_replica"][0] == WINDOW
        assert router.means == dict(zip(DOMAINS, [1,2,3,4]))
        assert all(x["peak"] == WINDOW for x in report["by_replica"])
        with pytest.raises(Error):
            router.begin(2, 0, list(DOMAINS) * 512)
        router.begin(2, 1, list(DOMAINS) * 512)
        rank, _ = await router.acquire("a", 0, 4096, 61440)
        for req, idx, p, r in [("a", 1, 1, 1), ("b", 0, 1, 1), ("c", 2, 4096, 61441)]:
            with pytest.raises(Error):
                await router.acquire(req, idx, p, r)
        with pytest.raises(Error):
            router.complete("a", rank, 10, 0)
        with pytest.raises(Error):
            router.complete("a", rank + 1, 10, 1)
    asyncio.run(draw())


def rpc(fn):
    async def remote(*args, **kwargs):
        return fn(*args, **kwargs)
    return NS(remote=remote)


def test_client_reports_real_prompt_response_lengths(tmp_path):
    from ray import cloudpickle
    c = cfg(tmp_path, 3)
    output = NS(token_ids=[123, 456, 789], extra_fields={"global_steps": 0})
    srv = NS(generate=rpc(lambda **kw: output))
    observed = []
    lb = NS(captured=observed, acquire=rpc(lambda *a: observed.append(a) or (2, srv)),
            complete=rpc(lambda *a: observed.append(a)))
    client = scale.ScaleClient(config=c, load_balancer_handle=lb)
    client = cloudpickle.loads(cloudpickle.dumps(client))
    got = asyncio.run(client.generate(request_id="key", prompt_ids=[12,33], priority=7,
                                      sampling_params={"max_tokens": 65400}))
    assert got.token_ids == output.token_ids
    captured = client._load_balancer.captured
    assert captured == [("key", 7, 2, 65400), ("key", 2, 3, 0)]


def test_tp4_partition_matches_ray_ids_and_rejects_invalid_slices():
    def group():
        return NS(id="reward", bundle_count=8)

    parent = NS(world_size=8, pgs=[group()])
    pair = [NS(world_size=4, start_bundle_index=i, pgs=[group()]) for i in (0, 4)]
    validate = scale._check_tp4_partition
    validate("reward_pool", parent, pair)
    for bad in (dict(world_size=4), dict(pgs=None), dict(pgs=[group(), group()]),
                dict(pgs=[NS(id="reward", bundle_count=4)])):
        with pytest.raises(Error, match="reward_pool"):
            validate("reward_pool", NS(**(vars(parent) | bad)), pair)
    for bad in (dict(world_size=8), dict(start_bundle_index=0), dict(start_bundle_index=5),
                dict(pgs=[]), dict(pgs=[group(), group()]), dict(pgs=[NS(id="foreign", bundle_count=8)]),
                dict(pgs=[NS(id="reward", bundle_count=4)])):
        with pytest.raises(Error, match="reward_pool"):
            validate("reward_pool", parent, [pair[0], NS(**(vars(pair[1]) | bad))])
    for invalid in (pair[:1], pair[::-1], pair + pair[:1]):
        with pytest.raises(Error, match="reward_pool"):
            validate("reward_pool", parent, invalid)


@pytest.mark.parametrize("n", (3, 4))
@pytest.mark.parametrize("cold", [True, False], ids=["cold", "cached"])
def test_native_pool_init_and_publish(tmp_path, n, cold, monkeypatch):
    from verl.checkpoint_engine.base import CheckpointEngineRegistry
    from verl.experimental import teacher_loop
    from verl.single_controller.ray import base as ray_base
    from verl.trainer.ppo import ray_trainer
    from verl.trainer.ppo.utils import Role
    from verl.workers.rollout import replica, llm_server
    c = cfg(tmp_path, n)
    sleeps, wakes, events = [], [], []

    class Worker:
        def __init__(self, node, i, rank):
            self.__ray_call__ = rpc(lambda fn: (node, str(i)))
            self.get_replica_rank = rpc(lambda: rank)

    class Replica(replica.RolloutReplica):
        async def launch_servers(self):
            self._server_address = str(self.replica_rank)
            self._server_handle = NS(replica_rank=self.replica_rank, global_steps=None)
            self._server_handle.__ray_call__ = rpc(lambda fn: fn(self._server_handle))
            self.servers = [self._server_handle]

        async def sleep(self):
            sleeps.append(self.replica_rank)

        async def wake_up(self):
            wakes.append(self.replica_rank)

    def init_teacher(self, config, resource_pool):
        self.phase_recorder = phase.StageRecorder(emit=events.append)
        self.phase_state, self.resource_pool = "ASLEEP", resource_pool
        self.teacher_model_managers = {}
        for i, domain in enumerate(DOMAINS):
            teacher = NS(config=NS(tensor_model_parallel_size=2),
                         workers=[Worker("teacher_pool", 2*i+j, 0) for j in range(2)])
            self.teacher_model_managers[domain] = NS(rollout_replicas=[teacher])

    def group(resource_pool, ray_cls_with_init, **kwargs):
        rank = ray_cls_with_init.kwargs["replica_rank"]
        pool = resource_pool.pgs[0].id
        assert pool == scale.POOLS[rank//2]
        base = resource_pool.start_bundle_index
        assert base == (rank % 2)*4
        return NS(workers=[Worker(pool, i, rank) for i in range(base, base+4)])

    async def init_router(self):
        self.global_load_balancer = SlotRouter(self.server_handles)

    monkeypatch.setattr(phase.ParkedMultiTeacherModelManager, "__init__", init_teacher)
    monkeypatch.setattr(replica, "RayWorkerGroup", group)
    monkeypatch.setattr(llm_server, "get_rollout_replica_class", lambda *args, **kw: Replica)
    monkeypatch.setattr(scale.ScaleLLMServerManager, "_init_global_load_balancer", init_router)
    monkeypatch.setattr(CheckpointEngineRegistry, "get", lambda backend: object())
    monkeypatch.setenv("D4_MOPD_ATTEMPT", "probe")
    # Run the actual verl first allocation, sorting, caching, and splitting.
    # Only replace Ray RPCs. A teacher has already used its pool at this point.
    created = []

    def placement_group(*, bundles, strategy, name, lifetime):
        node = name.split("verl_group_")[0]
        created.append(node)
        return NS(id=node, bundle_count=len(bundles), ready=lambda: None)

    monkeypatch.setattr(ray_base, "placement_group", placement_group)
    monkeypatch.setattr(ray_base.ray, "get", lambda refs: None)
    monkeypatch.setattr(ray_base.ray, "nodes", lambda: [
        dict(NodeID=node, NodeManagerAddress=str(i)) for i, node in enumerate(scale.POOLS[:n])])
    monkeypatch.setattr(ray_base.ray._private.state.state, "placement_group_table",
                        lambda pg_id: {"bundles_to_node_id": {0: pg_id}})
    actor = NS(world_size=8, workers=[Worker("global_pool", i, i//4) for i in range(8)])
    with scale.install():
        rpm = phase.shared_resource_pool_manager(c, {Role.ActorRollout: "", Role.TeacherModel: ""})
        with phase.teacher_initialization_hook(c):
            for name in rpm.resource_pool_spec:
                pool = ray_base.RayResourcePool([8], max_colocate_count=3, name_prefix=name)
                if not cold or name in ("global_pool", "teacher_pool"):
                    pool.get_placement_groups()
                rpm.resource_pool_dict[name] = pool
            assert (rpm.resource_pool_dict["reward_pool"].pgs is None) == cold
            teachers = teacher_loop.MultiTeacherModelManager(c, rpm.resource_pool_dict["teacher_pool"])
            llm = ray_trainer.LLMServerManager.create(config=c, worker_group=actor,
                                                       rollout_resource_pool=rpm.resource_pool_dict["global_pool"])
        assert created == list(scale.POOLS[:n])
        replicas = llm.get_replicas()
        ckpt = scale.ScaleCheckpointEngineManager(c.actor_rollout_ref.rollout.checkpoint_engine, actor, replicas)
        try:
            ckpt.sleep_replicas()
            assert ckpt.student_asleep and sorted(sleeps) == list(range(2*n))
            loop = scale.ScaleAgentLoopManager(c, llm_client=llm.get_client())
            trainer = NS(config=c, checkpoint_manager=ckpt, async_rollout_manager=loop,
                         llm_server_manager=llm, teacher_model_manager=teachers,
                         actor_rollout_wg=actor, tokenizer=object())
            runtime = phase.bind_phase_runtime(trainer)
            assert runtime.state == "IDLE" and events[1]["reward_pool_node"] == "reward_pool"

            async def noop():
                return None

            def finalize(calls):
                assert all(x=="finalize" for x in calls)
                return [noop() for _ in calls]

            def update(global_steps, mode=None):
                targets = replicas[:2] if mode=="naive" else replicas[2:] if mode is None else []
                for r in targets:
                    if not (global_steps==1 and r is replicas[-1]):
                        r.server_handle.global_steps = global_steps
                return [noop()]

            def remote(handles):
                assert len(set(handles)) == (n-1)*8
                return NS(world_size=len(handles), execute_checkpoint_engine=finalize, update_weights=update)

            actor.execute_checkpoint_engine, actor.update_weights = finalize, update
            monkeypatch.setattr(weight_sync, "_remote_group", remote)
            monkeypatch.setattr(ckpt, "build_process_group", lambda g:None)
            ckpt.update_weights(0)
            assert sorted(wakes) == list(range(2,n*2))
            assert ckpt.published_step == 0 and not ckpt.student_asleep
            ckpt.sleep_replicas()
            with pytest.raises(Error, match="Stale"):
                ckpt.update_weights(1)
            assert runtime.state == "FAILED" and ckpt.published_step == 0
        finally:
            ckpt.close()


@pytest.mark.parametrize("n", (3, 4))
def test_offline_receipt(tmp_path, n):
    devices = [(str(j), str(i)) for j in range(n) for i in range(8)]
    placement = scale.check_placement(devices, devices[8:16], n)
    events = [dict(event="VERIFIED", stage="joint_placement", nodes=n,
                   auxiliary_ranks=[i//4 for i in range(8,n*8)], **placement),
              dict(event="VERIFIED", stage="reward_replica", devices=devices[16:24])]
    for step in range(3):
        if step:
            portions = [BATCH//(2*n) + int(i < BATCH%(2*n)) for i in range(n*2)]
            replicas = [dict(rank=i, prompts=b, prompt_tokens=2*b, response_tokens=3*b,
                             active=0, work=0, peak=20, first_s=0, last_s=i+1)
                        for i,b in enumerate(portions)]
            events.append(dict(event="VERIFIED", stage="joint_dispatch", validation=False,
                               step=step, weight_step=step-1, prompts_by_replica=portions,
                               response_tokens=3*BATCH, by_replica=replicas, window=WINDOW,
                               deferred=900, queue_peak=800, finish_gap_s=n*2-1))
            write(tmp_path/f"update_{step}.json", dict(identity="diag", step=step,
                  domains={d:dict(response_tokens=3*512) for d in DOMAINS}))
        events.append(dict(event="VERIFIED", stage="joint_versions", step=step,
                           versions=[[i,step] for i in range(2*n)]))
        write(tmp_path/f"sync_{step}.json",dict(identity="diag",step=step,replicas=2*n,status="PASS"))

    def verify(rows):
        (tmp_path/"phase_events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in rows))
        scale.verify_trace(tmp_path, "diag", 0, 2, nodes=n)

    verify(events)
    for i, change in [(1,dict(devices=devices[:8])), (3,dict(weight_step=1)), (3,dict(response_tokens=1)),
                      (5,dict(deferred=0)), (6,dict(versions=events[4]["versions"]))]:
        with pytest.raises(Error):
            verify(events[:i]+[dict(events[i],**change)]+events[i+1:])
