"""Two-node production uses four TP4 engines and the regular validation cadence."""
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


def test_dual_training_layout_and_resume_boundaries(tmp_path):
    from d3_verl import plan as joint
    from d4_mopd.preflight import validate_native_config
    from omegaconf import OmegaConf
    from verl.trainer.ppo.utils import Role

    manifest = dict(spec=load_spec(), verl_src=str(VERL), max_prompt_tokens=4096,
                    data={s: [str(tmp_path / (s + ".parquet"))] for s in ("train", "validation", "test")},
                    student={"path": "student"}, teachers={d: {"path": d} for d in DOMAINS},
                    manifest_path=str(tmp_path / "manifest.json"), identity="original")
    req = dict(start=55, limit=200, root=str(tmp_path), folder=str(tmp_path / "attempts" / "run"),
               identity="test", upstream="ref", sampler_identity="sampler")
    with top.install():
        cfg = joint.compose(manifest, req)
        cfg.mopd.update(dict(direct_arm="a", arm="direct_a", dual_training=True,
                             three_spot=False, fast_validation=True))
        cfg.data.val_batch_size = 1024
        cfg.reward.custom_reward_function.path = "pkg://direct_verl.val_verifier"
        cfg.reward.num_workers = 8
        cfg.actor_rollout_ref.rollout.disable_log_stats = False
        top.configure(cfg, 2)
        assert validate_native_config(cfg)["student_gpus"] == 8
        rpm = phase.shared_resource_pool_manager(cfg, {Role.ActorRollout: "", Role.TeacherModel: ""})
        assert rpm.resource_pool_spec == {"global_pool": [8], "teacher_pool": [8]}
        for start in range(55, 201, 5):
            cfg.mopd.segment_start = start
            cfg.trainer.val_only = start == 200
            cfg.trainer.val_before_train = start % 10 == 0
            assert top.validate_config(cfg) == 2
        cfg.mopd.segment_start = 60
        cfg.trainer.val_only = False
        for key, value in [("mopd.dual_training", False), ("mopd.dual_recovery", True),
                           ("mopd.three_spot", True), ("mopd.scale_nodes", 3),
                           ("mopd.segment_start", 50), ("mopd.segment_start", 61),
                           ("mopd.segment_limit", 56), ("mopd.fast_validation", False),
                           ("mopd.validation_only", True), ("trainer.val_only", True),
                           ("trainer.val_before_train", False), ("data.val_batch_size", 8),
                           ("trainer.test_freq", 5), ("actor_rollout_ref.rollout.max_num_seqs", 32)]:
            bad = deepcopy(cfg)
            OmegaConf.update(bad, key, value)
            with pytest.raises(Error):
                top.validate_config(bad)
        cfg.mopd.direct_arm, cfg.mopd.arm = "b", "direct_b"
        with pytest.raises(Error):
            top.validate_config(cfg)
        for start in (80, 85, 195, 200):
            cfg.mopd.segment_start = start
            cfg.trainer.val_only = start == 200
            cfg.trainer.val_before_train = start % 10 == 0
            assert top.validate_config(cfg) == 2
        cfg.mopd.arm = "direct_a"
        with pytest.raises(Error):
            top.validate_config(cfg)


def router(**changes):
    opts = dict(servers=range(4), start=55, means=MEANS, validation_batch=1024,
                fast_validation=True, dual_training=True)
    return SlotRouter(**{**opts, **changes})


@pytest.mark.parametrize("change", [dict(dual_training=False), dict(dual_training=1),
                                    dict(dual_recovery=True), dict(validation_batch=8),
                                    dict(start=50), dict(start=56), dict(start=205),
                                    dict(servers=range(6)), dict(fast_validation=False)])
def test_four_engines_require_explicit_dual_training(change):
    with pytest.raises(Error):
        router(**change)


def test_two_node_agent_validates_only_at_regular_boundaries(monkeypatch, tmp_path):
    import torch
    from verl.experimental.agent_loop.agent_loop import AgentLoopManager
    events = []
    checkpoint = NS(published_step=60, nodes=2, student_asleep=False, limit=200, replicas=[])
    runtime = phase.PhaseRuntime(checkpoint, NS(phase_state="ASLEEP"), phase.StageRecorder(emit=events.append))
    r = router(start=60)

    def rpc(fn):
        async def call(*args):
            return fn(*args)
        return NS(remote=call)

    agent = NS(phase_runtime=runtime, router=NS(begin=rpc(r.begin), finish=rpc(r.finish)),
               fast_validation=True, dual_training=True, scale_folder=tmp_path)

    class Data(NS):
        def __len__(self):
            return 1024

    async def native(self, prompts):
        for i in range(1024):
            rank, _ = await r.acquire(str(i), i, 2, 10)
            r.complete(str(i), rank, 3, 60)
        return Data(batch={"prompts": torch.ones(1024, 2), "attention_mask": torch.ones(1024, 5)},
                    non_tensor_batch={k: [60]*1024 for k in ("global_steps", "min_global_steps", "max_global_steps")})

    monkeypatch.setattr(AgentLoopManager, "generate_sequences", native)
    prompts = Data(meta_info={"validate": True, "global_steps": 60},
                   non_tensor_batch={"uid": list(range(1024)), "data_source": list(DOMAINS) * 256})
    assert len(top.ScaleAgentLoopManager.generate_sequences(agent, prompts)) == 1024
    assert runtime.state == "IDLE" and r.last == 60 and r.means == MEANS
    assert [e["stage"] for e in events] == ["validation_generation", "joint_dispatch", "validation_generation"]
    assert len(events[1]["by_replica"]) == 4
    checkpoint.published_step = prompts.meta_info["global_steps"] = 55
    with pytest.raises(Error):
        top.ScaleAgentLoopManager.generate_sequences(agent, prompts)


async def draw(r, step, validation):
    count = 1024 if validation else 2048
    version = step if validation else step - 1
    r.begin(step, version, list(DOMAINS) * (count // 4), validation)
    waiting = [asyncio.create_task(r.acquire(str(i), i, 32, 65504)) for i in range(count)]
    await asyncio.sleep(0)
    assert len(r.running) == WINDOW * 4

    async def complete(i):
        rank, _ = await waiting[i]
        r.complete(str(i), rank, 99 if validation else 3, version)

    await asyncio.gather(*(complete(i) for i in reversed(range(count))))
    _, report = r.finish(step)
    assert report["queue_peak"] == count - WINDOW * 4
    assert len(report["by_replica"]) == 4 and min(report["prompts_by_replica"]) > 0
    return dict(event="VERIFIED", stage="joint_dispatch", validation=validation, **report)


@pytest.mark.parametrize("start,end,cached", [(55, 61, False), (60, 61, False), (60, 61, True),
                                              (200, 200, False), (200, 200, True)])
def test_validation_schedule_and_trace(tmp_path, start, end, cached):
    folder = tmp_path / "attempts" / "run"
    r = router(start=start)
    devices = [(str(i // 8), str(i % 8)) for i in range(16)]
    events = [dict(event="VERIFIED", stage="joint_placement", nodes=2,
                   auxiliary_ranks=[2]*4 + [3]*4, **top.check_placement(devices, devices[8:], 2))]

    async def run():
        for step in range(start, end + 1):
            write(folder / f"sync_{step}.json", dict(identity="test", status="PASS", step=step, replicas=4))
            events.append(dict(event="VERIFIED", stage="joint_versions", step=step,
                               versions=[[i, step] for i in range(4)]))
            if step % 10:
                with pytest.raises(Error):
                    r.begin(step, step, list(DOMAINS) * 256, True)
            elif cached:
                write(tmp_path / "validation" / f"step_{step}.json",
                      dict(identity="test", status="PASS", step=step, split="validation"))
            else:
                previous = dict(r.means)
                if step != start:
                    with pytest.raises(Error):
                        r.begin(step + 1, step, list(DOMAINS) * 512)
                events.append(await draw(r, step, True))
                assert r.last == step and r.means == previous
                with pytest.raises(Error):
                    r.begin(step, step, list(DOMAINS) * 256, True)
            if step < end:
                events.append(await draw(r, step + 1, False))
                write(folder / f"update_{step+1}.json", dict(identity="test", step=step + 1, domains={
                    d: dict(prompts=512, response_tokens=3 * 512) for d in DOMAINS}))

    asyncio.run(asyncio.wait_for(run(), 20))

    def verify(rows, **changes):
        opts = dict(nodes=2, training=True, dual_training=True, fast_validation=True)
        (folder / "phase_events.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
        top.verify_trace(folder, "test", start, end, **{**opts, **changes})

    verify(events)
    for bad in (dict(dual_recovery=True), dict(nodes=3), dict(training=False), dict(fast_validation=False)):
        with pytest.raises(Error):
            verify(events, **bad)
    if not cached:
        with pytest.raises(Error):
            verify([e for e in events if not e.get("validation")])
    with pytest.raises(Error):
        verify(events + [dict(event="VERIFIED", stage="reward_replica")])
    with pytest.raises(Error):
        verify(events[:1] + [dict(events[1], versions=[[i, start] for i in range(6)])] + events[2:])
