"""CPU replay of the production dual-node reward/actor dispatch protocol."""
from contextlib import nullcontext
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from d4_teachers.common import write
from direct_verl import engine, scale_engine as wire, scale_reward as sr
from direct_verl.gradients import DOMAINS, Shard


class Config(dict):
    __getattr__ = dict.__getitem__


def config(**kw):
    return Config(dict(identity="live", direct_arm="a", scale_nodes=2, optimized_dual=True,
                       dual_training=True, fast_validation=True, segment_start=95, segment_limit=200), **kw)


def metrics(step):
    m = dict(step=step, world_size=8, probe=0, verified=1, scale_transport_verified=1,
             optimizer_steps=1, scheduler_steps=1, scale_reward_world=8, scale_baseline=0,
             scale_training=1, scale_optimized_dual=1, scale_reward_optimizer_steps=0,
             scale_reward_scheduler_steps=0, scale_weight_step=step-1,
             scale_weight_bytes=40, scale_reward_bytes=32, bank_bytes_per_node=32,
             scale_sync_seconds=1., scale_receive_seconds=1., scale_reward_seconds=5.,
             scale_mopd_seconds=4., scale_overlap_seconds=3., scale_reward_peak_gib=41.,
             preclip_norm=.6, scale_merge_seconds=2., load_optimizer_seconds=1., adam_seconds=.5)
    for d, n in zip(DOMAINS, [800, 544, 450, 254], strict=True):
        m["prompts_" + d] = n
        m["influence_" + d] = .01
        m["scale_mopd_" + d + "_seconds"] = 1.
    return m


def workers(step):
    return [dict(rank=r, step=step, optimizer_steps=0, scheduler_steps=0, weight_bytes=40,
                 reward_bytes=4, offload=dict(rank=r, threads=1, buffers=3, reserved_gib=0.5),
                 timings=[dict(domain=d, backward_s=1., host_merge_s=.5, cpu_threads=1)
                          for d in DOMAINS]) for r in range(8)]


@pytest.mark.parametrize("bad", [dict(optimized_dual=1), dict(optimized_dual=False),
    dict(dual_training=False), dict(dual_recovery=True), dict(three_spot=True),
    dict(fast_validation=False), dict(validation_only=True), dict(scale_nodes=3),
    dict(direct_arm="probe"), dict(direct_arm="b", segment_start=55),
    dict(segment_start=96), dict(segment_limit=198)])
def test_only_approved_shared_schedules(bad):
    with pytest.raises(RuntimeError):
        sr._schedule(config(**bad))


@pytest.mark.parametrize("arm,start", [("a", 95), ("b", 85), ("b", 195)])
def test_shared_training_multiple_updates_after_restore(tmp_path, monkeypatch, arm, start):
    c = config(direct_arm=arm, segment_start=start)
    events = []
    actor, replica = NS(), NS()
    assert sr._schedule(c) == ("optimized_" + arm, start, 200)

    def open_channel(step, schedule):
        sr._begin(actor, schedule, step)
        actor.scale_endpoint = (step, 0)
        return [(step, i) for i in range(8)]

    def pair(endpoints, schedule):
        sr._begin(replica, schedule, endpoints[0][0])
        replica.scale_endpoint = endpoints[0]

    def submit(worker, step, tag):
        assert worker.scale_endpoint[0] == step
        events.append((tag, step))
        del worker.scale_endpoint
        worker.scale_done = step

    def reward(step):
        submit(replica, step, "reward")
        return workers(step)

    def apply(step):
        submit(actor, step, "student")
        return NS(meta_info={"metrics": {engine.PREFIX + k:v for k, v in metrics(step).items()}})

    actor.open_replica_channel, actor.update_actor = open_channel, apply
    replica.pair_replica, replica.reward_backward = pair, reward
    recorder = NS(event=lambda name, status, **kw: events.append((name, kw["step"])))
    trainer = NS(actor_rollout_wg=actor, reward_replica_wg=replica, folder=tmp_path,
                 config=NS(mopd=c), checkpoint_manager=NS(student_asleep=True),
                 phase_runtime=NS(recorder=recorder, assert_training_ready=lambda: None))
    ray_trainer = NS(_update_actor=lambda t, batch: t.actor_rollout_wg.update_actor(batch))
    monkeypatch.setitem(sys.modules, "ray", NS(get=lambda rows, timeout: rows))
    monkeypatch.setitem(sys.modules, "verl.trainer.ppo.ray_trainer", NS(RayPPOTrainer=ray_trainer))
    for step in range(start + 1, start + 4):
        trainer.global_steps = step
        sr.update(trainer, step)
        assert trainer.actor_rollout_wg is actor
        assert events[-4:] == [(name, step) for name in
                               ("shared_reward_ready", "reward", "student", "shared_reward_idle")]
        assert wire.verify_shared_reward(tmp_path, "live", step, metrics(step))
        for stale in (step, step + 2):
            with pytest.raises(RuntimeError):
                sr._begin(replica, sr._schedule(c), stale)
        with pytest.raises(RuntimeError):
            sr._begin(actor, ("optimized_" + ("b" if arm == "a" else "a"), start, 200), step + 1)
    trainer.checkpoint_manager.student_asleep = False
    trainer.global_steps += 1
    with pytest.raises(RuntimeError):
        sr.update(trainer, trainer.global_steps)


@pytest.mark.parametrize("bad", [dict(optimizer_steps=1), dict(scheduler_steps=1), dict(rank=3),
    dict(weight_bytes=32), dict(reward_bytes=8), dict(step=95), dict(timings=[]),
    dict(offload=dict(rank=1, threads=1, buffers=3, reserved_gib=.5))])
def test_reject_stale_or_incomplete_shared_reward(tmp_path, bad):
    rows = workers(96)
    rows[0].update(bad)
    write(tmp_path / "shared_reward_96.json", dict(identity="live", step=96, workers=rows))
    with pytest.raises(RuntimeError):
        wire.verify_shared_reward(tmp_path, "live", 96, metrics(96))


def test_optimized_receipt_excludes_controls():
    m = metrics(96)
    assert wire.verify_metrics(m, 96, training=True, optimized_dual=True)
    with pytest.raises(RuntimeError):
        wire.verify_metrics(m, 96, training=True)
    for bad in (dict(scale_training=0), dict(scale_optimized_dual=0), dict(scale_weight_step=94),
                dict(scale_baseline=1), dict(scale_overlap_seconds=0), dict(scale_comparison_seconds=1),
                dict(scale_reference_seconds=2), dict(serial_reinforce_seconds=2),
                dict(scale_mopd_math_seconds=0), dict(scale_reward_scheduler_steps=1)):
        with pytest.raises(RuntimeError):
            wire.verify_metrics({**m, **bad}, 96, training=True, optimized_dual=True)


def test_parallel_training_syncs_each_weight_and_never_runs_reference(monkeypatch):
    monkeypatch.setattr(sr.dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(sr.dist, "barrier", lambda: None)
    tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda x, **kw: tensor(x, dtype=kw.get("dtype")))
    native = NS(to=None, train_batch=None, optimizer_step=None, lr_scheduler_step=None)
    p = torch.nn.Parameter(torch.zeros(8))
    p.main_grad = torch.zeros_like(p)
    seen = []
    monkeypatch.setattr(sr, "_reserve", lambda update, banks: seen.append(banks))
    monkeypatch.setattr(sr, "_sync", lambda update, *args: seen.append(update.step - 1) or 40)
    monkeypatch.setattr(engine, "_select", lambda data, mask: mask.nonzero()[0].item())
    monkeypatch.setattr(wire, "start_reward", lambda sock: None)
    monkeypatch.setattr(wire, "get_timing", lambda *args: {})
    monkeypatch.setattr(wire, "transfer", lambda sock, banks, sending: banks[0].fill_(2.).numel() * 4)
    for step in (86, 87):
        actor = sr.Student(native, step, object(), training=True, optimized_dual=True)
        assert actor.reference is False
        actor.shards = [Shard(p, p, 0, 8, True, False, None, {})]
        actor.loss, actor.lr = object(), 1e-6
        actor.clock = NS(phase=lambda name: nullcontext())
        actor.details["bank_bytes_per_node"] = 32

        def backward(d, loss):
            assert loss is actor.loss
            seen.append(d)
            p.main_grad.fill_(d+1)

        actor._backward = backward
        _, influence = actor._grouped(dict(di_domain=torch.arange(4)), [512]*4, "direct")
        assert list(influence.values()) == pytest.approx([64e-6, 128e-6, 192e-6, 256e-6])
        assert p.main_grad.equal(torch.full_like(p, 10.))
        assert actor.details["scale_optimized_dual"] == 1 and actor.details["scale_baseline"] == 0
    assert seen == [4, 85, 0, 1, 2, 3, 4, 86, 0, 1, 2, 3]
