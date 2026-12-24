"""The A55 recovery test alone may use four TP4 engines with fast validation."""
import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

from d4_mopd import DOMAINS, phase_runtime as phase
from d4_mopd.spec import load_spec
from d4_teachers.common import write
from direct_verl import scale_topology as top
from direct_verl.scale_rollout import SlotRouter, WINDOW


VERL = Path(os.environ.get("D4_MOPD_VERL_SRC", Path(__file__).resolve().parents[3] / "upstream_verl"))
sys.path.append(str(VERL))
Error = phase.PhaseContractError
MEANS = dict(zip(DOMAINS, [42, 321, 1520, 4096]))


def test_dual_resource_map_and_segment(tmp_path):
    from d3_verl import plan as joint
    from d4_mopd.preflight import validate_native_config
    from omegaconf import OmegaConf
    from verl.trainer.ppo.utils import Role

    m = dict(spec=load_spec(), verl_src=str(VERL), max_prompt_tokens=4096,
             data={s: [str(tmp_path / (s + ".parquet"))] for s in ("train", "validation", "test")},
             student={"path": "student"}, teachers={d: {"path": d} for d in DOMAINS},
             manifest_path=str(tmp_path / "manifest.json"), identity="original")
    req = dict(start=55, limit=56, root=str(tmp_path), folder=str(tmp_path / "attempts" / "trial"),
               identity="test", upstream="ref", sampler_identity="sampler")
    with top.install():
        cfg = joint.compose(m, req)
        cfg.mopd.update(dict(direct_arm="a", arm="direct_a", dual_recovery=True, fast_validation=True))
        cfg.data.val_batch_size = 1024
        cfg.reward.custom_reward_function.path = "pkg://direct_verl.val_verifier"
        cfg.reward.num_workers = 8
        cfg.actor_rollout_ref.rollout.disable_log_stats = False
        top.configure(cfg, 2)
        assert validate_native_config(cfg)["student_gpus"] == 8
        rpm = phase.shared_resource_pool_manager(cfg, {Role.ActorRollout: "", Role.TeacherModel: ""})
        assert rpm.resource_pool_spec == {"global_pool": [8], "teacher_pool": [8]}
        assert rpm.get_n_gpus() == 16
        assert rpm.max_colocate_count == 3
        for key, value in [("mopd.dual_recovery", False), ("mopd.three_spot", True),
                           ("mopd.scale_nodes", 3), ("mopd.segment_limit", 200), ("mopd.segment_start", 45),
                           ("mopd.fast_validation", False), ("trainer.val_only", True),
                           ("trainer.val_before_train", False), ("data.val_batch_size", 8),
                           ("actor_rollout_ref.rollout.max_num_seqs", 32)]:
            bad = deepcopy(cfg)
            OmegaConf.update(bad, key, value)
            with pytest.raises(Error):
                top.validate_config(bad)


def test_two_distinct_nodes_and_four_replicas():
    devices = [(str(i // 8), str(i % 8)) for i in range(16)]
    assert top.check_placement(devices, devices[8:], 2)["reward_pool_node"] is None
    for teachers in (devices[:8], devices[7:15], devices[8:15] * 2):
        with pytest.raises(Error):
            top.check_placement(devices, teachers, 2)
    workers = list(range(16))
    actor = NS(workers=workers[:8], world_size=8)
    fleet = [NS(replica_rank=i, world_size=4, nnodes=1, server_handle=object(), servers=[object()],
                config=NS(enable_sleep_mode=True, tensor_model_parallel_size=4, free_cache_engine=True),
                server_address=str(i), workers=workers[4*i:4*i+4],
                rollout_mode=NS(name="HYBRID" if i < 2 else "COLOCATED")) for i in range(4)]
    top.check_replicas(actor, fleet, 2)
    for invalid in (fleet[:3], fleet + fleet[:2], [*fleet[:2], fleet[3], fleet[2]]):
        with pytest.raises(Error):
            top.check_replicas(actor, invalid, 2)


@pytest.mark.parametrize("change", [dict(dual_recovery=False), dict(fast_validation=False), dict(start=45),
                                    dict(validation_batch=8), dict(servers=range(6))])
def test_no_implicit_four_replica_training(change):
    with pytest.raises(Error):
        SlotRouter(**dict(dict(servers=range(4), start=55, means=MEANS, validation_batch=1024,
                               fast_validation=True, dual_recovery=True), **change))


def test_dynamic_validation_then_one_update(tmp_path):
    folder = tmp_path / "attempts" / "test"
    router = SlotRouter(range(4), 55, MEANS, validation_batch=1024, fast_validation=True, dual_recovery=True)
    devices = [(str(i // 8), str(i % 8)) for i in range(16)]
    workers = [dict(rank=i, buffers=2, threads=1, reserved_gib=.3) for i in range(8)]
    events = [dict(event="VERIFIED", stage="joint_placement", nodes=2,
                   auxiliary_ranks=[2]*4+[3]*4, **top.check_placement(devices, devices[8:], 2, dual_recovery=True)),
              dict(event="VERIFIED", stage="reward_replica", devices=devices[8:]),
              dict(event="VERIFIED", stage="shared_reward_idle", step=55, workers=workers)]

    def sync(step):
        write(folder / f"sync_{step}.json", dict(identity="test", status="PASS", step=step, replicas=4))
        events.append(dict(event="VERIFIED", stage="joint_versions", step=step,
                           versions=[[i, step] for i in range(4)]))

    async def dispatch(validation):
        step, count = (55, 1024) if validation else (56, 2048)
        router.begin(step, 55, list(DOMAINS)*(count//4), validation)
        waiting = [asyncio.create_task(router.acquire(str(i), i, 24, 65512)) for i in range(count)]
        await asyncio.sleep(0)
        assert len(router.running) == WINDOW * 4
        # Training estimates differ per domain, so dispatch is not FIFO.
        async def complete(i):
            rank, _ = await waiting[i]
            router.complete(str(i), rank, 3, 55)

        await asyncio.gather(*(complete(i) for i in range(1, count)))
        assert list(router.running) == ["0"]
        await complete(0)
        _, report = router.finish(step)
        assert report["queue_peak"] == count - WINDOW*4
        assert min(report["prompts_by_replica"]) > 0
        events.append(dict(event="VERIFIED", stage="joint_dispatch", validation=validation, **report))

    async def run():
        sync(55)
        with pytest.raises(Error):
            router.begin(56, 55, list(DOMAINS)*512)
        await dispatch(True)
        assert router.last == 55 and router.means == MEANS
        await dispatch(False)
        assert router.last == 56 and events[-1]["prior_mean_response"] == MEANS
        with pytest.raises(Error):
            router.begin(57, 56, list(DOMAINS)*512)
        write(folder / "update_56.json", dict(identity="test", step=56, domains={
            d: dict(prompts=512, response_tokens=3*512) for d in DOMAINS}))
        events.extend(dict(event="FINISH", stage=stage) for stage in
                      ("student_sleep", "teachers_wake", "teachers_sleep"))
        events.append(dict(event="VERIFIED", stage="shared_reward_ready", step=56))
        events.append(dict(event="VERIFIED", stage="shared_reward_idle", step=56, workers=workers))
        sync(56)

    asyncio.run(asyncio.wait_for(run(), 15))

    def verify(rows, **changes):
        (folder / "phase_events.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
        top.verify_trace(folder, "test", 55, 56,
                         **dict(dict(nodes=2, training=True, dual_recovery=True, fast_validation=True), **changes))

    verify(events)
    for bad in (dict(dual_recovery=False), dict(nodes=3), dict(training=False), dict(sync_end=55)):
        with pytest.raises(Error):
            verify(events, **bad)
    write(tmp_path / "validation" / "step_55.json", dict(identity="test", status="PASS", step=55, split="validation"))
    for bad in [events[:-1], events[:2]+events[3:], events[:4]+events[5:],
                [events[0], dict(events[1], devices=devices[:8]), *events[2:]],
                events[:-4]+[events[-3], events[-4]]+events[-2:],
                events[:-2]+[dict(events[-2], workers=workers[:-1]), events[-1]],
                events+[dict(event="VERIFIED", stage="reward_replica")],
                events[:-1]+[dict(events[-1], versions=[[i, 55] for i in range(4)])]]:
        with pytest.raises(Error):
            verify(bad)
