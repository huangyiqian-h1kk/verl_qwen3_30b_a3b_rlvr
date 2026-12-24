"""A55 isolated dual-node simultaneous backward controls, CPU replay only."""
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
import torch

from direct_verl import engine, scale_engine as wire, scale_reward as sr
from direct_verl.gradients import DOMAINS, Shard, reinforce_loss


class Config(dict):
    __getattr__ = dict.__getitem__


def schedule(**changes):
    return Config(dict(dual_recovery=True, fast_validation=True, scale_nodes=2,
                       direct_arm="a", segment_start=55, segment_limit=56), **changes)


def test_shared_pool_scope():
    assert sr._schedule(schedule()) == ("dual_recovery", 55, 56)
    for change in (dict(dual_recovery=False), dict(dual_recovery=1), dict(dual_training=True),
                   dict(three_spot=True), dict(fast_validation=False), dict(scale_nodes=3),
                   dict(segment_start=50), dict(segment_limit=200), dict(direct_arm="b")):
        with pytest.raises(RuntimeError):
            sr._schedule(schedule(**change))


def test_requires_real_offload_all_ranks(monkeypatch):
    monkeypatch.setattr(sr.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 512)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    params = torch.empty(0)
    params.cpu_data = torch.ones(1)
    buf = NS(param_data=params, grad_data=torch.empty(0))
    actor = NS(is_param_offload_enabled=True, is_optimizer_offload_enabled=True,
               module=[NS(buffers=[buf], expert_parallel_buffers=[])])
    row = sr._parked(actor)
    proof = [dict(row, rank=i) for i in range(8)]
    sr._check_parked(proof)
    for bad in (proof[:-1], proof[:-1] + [proof[0]], proof[:-1] + [dict(proof[-1], threads=2)]):
        with pytest.raises(RuntimeError):
            sr._check_parked(bad)
    buf.grad_data = torch.ones(1)
    with pytest.raises(RuntimeError):
        sr._parked(actor)


def test_serial_and_parallel_share_samples_and_macro(monkeypatch):
    monkeypatch.setattr(sr.dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(sr.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(sr.dist, "barrier", lambda: None)
    monkeypatch.setattr(sr.dist, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor",
                        lambda x, **kw: tensor(x, **{k:v for k,v in kw.items() if k != "device"}))
    native = NS(to=None, train_batch=None, optimizer_step=None, lr_scheduler_step=None)
    student = sr.Student(native, 56, object(), dual_recovery=True)
    p = torch.nn.Parameter(torch.zeros(16))
    p.main_grad = torch.zeros_like(p)
    student.shards = [Shard(p, p, 0, 16, True, False, None, {})]
    student.tracker = NS(get_states=lambda: {}, set_states=lambda state: None)
    student.loss, student.lr = object(), 1e-6
    student.clock = NS(phase=lambda name: nullcontext())
    student.details["bank_bytes_per_node"] = 64
    monkeypatch.setattr(sr, "_reserve", lambda u, banks: None)
    monkeypatch.setattr(sr, "_sync", lambda *args: 32)
    monkeypatch.setattr(engine, "_select", lambda data, mask: mask.nonzero()[0].item())
    monkeypatch.setattr(wire, "start_reward", lambda sock: None)
    monkeypatch.setattr(wire, "get_timing", lambda *args: {})
    received = []

    def transfer(sock, tensors, sending):
        assert not sending
        tensors[0].fill_(10.)
        received.append(True)
        return 64

    calls = []

    def backward(d, loss):
        assert loss in (reinforce_loss, student.loss)
        calls.append((d, loss))
        p.main_grad.fill_(d+1)

    monkeypatch.setattr(wire, "transfer", transfer)
    student._backward = backward
    counts = [800, 544, 450, 254]
    _, influence = student._grouped(dict(di_domain=torch.arange(4)), counts, "direct")
    assert calls == [(d, fn) for fn in (reinforce_loss, student.loss, student.loss) for d in range(4)]
    assert received == [True] and student.details["scale_dual_recovery"] == 1
    assert student.details["scale_reference_seconds"] > 0 and student.details["scale_comparison_seconds"] > 0
    assert all(student.details[k] == 0 for k in wire.LIMITS)
    assert list(influence.values()) == pytest.approx(
        [16 * 10 * (d + 1) * 1e-6 * 2048/n for d, n in enumerate(counts)])
    assert torch.equal(p.main_grad, torch.full_like(p, 10.))


def test_recovery_proof_must_include_controls_and_overlap():
    m = dict(step=56, world_size=8, probe=0, verified=1, scale_transport_verified=1,
             optimizer_steps=1, scheduler_steps=1, scale_reward_world=8, scale_baseline=1,
             scale_reward_optimizer_steps=0, scale_reward_scheduler_steps=0, scale_weight_step=55,
             scale_weight_bytes=40, scale_reward_bytes=32, bank_bytes_per_node=32,
             scale_sync_seconds=1., scale_receive_seconds=1., scale_reward_seconds=5.,
             scale_mopd_seconds=4., scale_overlap_seconds=3., scale_reward_peak_gib=41.,
             scale_comparison_seconds=.3, scale_reference_seconds=9., scale_dual_recovery=1,
             serial_reinforce_seconds=4., **dict.fromkeys(wire.LIMITS, .01))
    for d, n in zip(DOMAINS, [800, 544, 450, 254], strict=True):
        m["prompts_" + d] = n
        m["influence_" + d] = .01
        m["serial_" + d + "_seconds"] = 1.
    assert wire.verify_metrics(m, 56, dual_recovery=True)
    for field in ("scale_comparison_seconds", "scale_reference_seconds", "serial_reinforce_seconds",
                  "scale_dual_recovery", "scale_baseline", "scale_overlap_seconds"):
        with pytest.raises(RuntimeError):
            wire.verify_metrics({**m, field: 0}, 56, dual_recovery=True)
    for field in wire.LIMITS:
        with pytest.raises(RuntimeError):
            wire.verify_metrics({**m, field: 1}, 56, dual_recovery=True)
    with pytest.raises(RuntimeError):
        wire.verify_metrics(m, 56, training=True)
