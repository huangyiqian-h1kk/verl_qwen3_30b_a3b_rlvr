"""CPU checks for the independent A55 triple-reward probe."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import socket
import time
from types import SimpleNamespace

import pytest
import torch

from direct_verl import triple_reward as t
from direct_verl.gradients import DOMAINS, reward_objective


@pytest.mark.parametrize("fail_at", [None, "backward", "sync", "finalize"])
def test_n2_releases_only_cached_memory_before_native_sync(monkeypatch, fail_at):
    calls = []
    model, receipt = object(), object()

    def event(tag):
        calls.append(tag)
        if tag == fail_at:
            raise RuntimeError(tag)

    def original(m, *, num_tokens):
        assert m is model and num_tokens == 42
        event("finalize")
        return receipt

    cfg = SimpleNamespace(finalize_model_grads_func=original)
    monkeypatch.setattr(t.dist, "get_rank", lambda: 2)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: event("sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: event("release"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (8 if "release" in calls else 1, 16))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 7 if "release" in calls else 14)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 6)

    def run():
        with t._reward_sync(cfg, 2, "math") as record:
            event("backward")
            assert cfg.finalize_model_grads_func(model, num_tokens=42) is receipt
        assert record == dict(free_before=1, free_after=8, reserved_before=14,
                              reserved_after=7, allocated=6)

    if fail_at:
        with pytest.raises(RuntimeError, match=fail_at):
            run()
    else:
        run()
    order = ["backward", "sync", "release", "finalize"]
    assert calls == (order[:order.index(fail_at)+1] if fail_at else order)
    assert cfg.finalize_model_grads_func is original


def test_n3_unchanged_and_missing_n2_finalizer_fails_closed():
    original = lambda: "native"
    cfg = SimpleNamespace(finalize_model_grads_func=original)
    with t._reward_sync(cfg, 3, "math") as record:
        assert not record and cfg.finalize_model_grads_func is original
    with pytest.raises(RuntimeError, match="bypassed"):
        with t._reward_sync(cfg, 2, "math"):
            pass
    assert cfg.finalize_model_grads_func is original


def test_two_nodes_get_minimum_gap_nonempty_whole_domains():
    for tokens in itertools.product((3, 9, 16, 200), repeat=4):
        got = t.partition(tokens)
        assert sorted(got[2]+got[3]) == list(range(4))
        n2, n3 = (sum(tokens[d] for d in got[n]) for n in (2, 3))
        assert n3 >= n2 > 0
        assert n3-n2 == min(abs(sum(tokens) - 2*sum(c))
                            for i in range(1, 4) for c in itertools.combinations(tokens, i))
    assert t.partition((220, 1, 1, 1))[3] == [0]
    for bad in ((1, 2), (True, 1, 1, 1), (1, 0, 2, 4), (1, 2, 3, -4)):
        with pytest.raises(RuntimeError):
            t.partition(bad)


@pytest.mark.parametrize("counts", [(512,)*4, (939, 475, 369, 265), (4, 5, 12, 2027)])
def test_actual_reward_objective_fixed_macro_split(counts):
    generator = torch.Generator().manual_seed(42)
    d = torch.repeat_interleave(torch.arange(4), torch.tensor(counts))
    x = torch.randn(2048, 8, dtype=torch.float64, generator=generator)
    r = torch.rand(2048, generator=generator)
    mask = torch.rand((2048, 8), generator=generator) > .1
    w = torch.randn(8, dtype=torch.float64, generator=generator, requires_grad=True)

    def grad(ids):
        logp = w * x[ids]
        loss = reward_objective(logp, mask[ids], r[ids], torch.tensor(counts)[d[ids]], 2)
        return torch.autograd.grad(loss, w)[0]

    ref = grad(slice(None))
    pieces = [grad(d == j) for j in range(4)]
    assignment = t.partition([int(mask[d == j].sum().item()) for j in range(4)])
    local = [sum(pieces[j] for j in assignment[node]) for node in (2, 3)]
    torch.testing.assert_close(sum(local), ref)
    assert not torch.allclose(sum(local)/2, ref)


def test_pinned_ddp_weights_with_padding_and_identity_checks(monkeypatch):
    def actor(value, swap=False):
        data = torch.full((8,), value, dtype=torch.bfloat16)
        p, q = (torch.nn.Parameter(torch.empty(n, dtype=data.dtype)) for n in (2, 3))
        group = SimpleNamespace(param_data=SimpleNamespace(cpu_data=data),
                                param_index_map={p: (5, 7, 1), q: (1, 4, 0)})
        module = SimpleNamespace(buffers=[group], expert_parallel_buffers=[],
                                 named_parameters=lambda: [("a" if not swap else "c", p), ("b", q)])
        return SimpleNamespace(module=[module], get_data_parallel_rank=lambda: 0), data

    monkeypatch.setattr(t.shared, "_parked", lambda a: None)
    monkeypatch.setattr(t.dist, "get_rank", lambda: 3)
    sender, source = actor(1.)
    receiver, target = actor(-2.)
    a, b = socket.socketpair()
    with a, b, ThreadPoolExecutor(1) as pool:
        future = pool.submit(t._weights, receiver, b, 2, False)
        assert t._weights(sender, a, 2, True) == future.result() == 10
    assert source.tolist() == [1.]*8
    assert target.tolist() == [-2., 1., 1., 1., -2., 1., 1., -2.]
    other, unchanged = actor(2., swap=True)
    a, b = socket.socketpair()
    with a, b, ThreadPoolExecutor(1) as pool:
        future = pool.submit(t._weights, other, b, 2, False)
        with pytest.raises(RuntimeError, match="mismatch"):
            t._weights(sender, a, 2, True)
        with pytest.raises(RuntimeError, match="mismatch"):
            future.result()
    assert unchanged.tolist() == [2.]*8


def test_async_gradient_returns_with_clock_alignment():
    fingerprint = hashlib.sha256(b"same actor forward").digest()
    digest = t._proof(fingerprint, 3, [0, 1])
    assert digest not in (t._proof(fingerprint, 2, [0, 1]), t._proof(fingerprint, 3, [1, 0]))
    a, b = socket.socketpair()
    grad = torch.arange(300, dtype=torch.float32)
    received = torch.empty_like(grad)
    with a, b, ThreadPoolExecutor(1) as pool:
        future = pool.submit(t._receive, a, digest, received)
        t.wire.wait_for_signal(b)
        now = time.monotonic()
        t.wire.send_timing(b, now-1, now, 88.)
        t.wire.check_layout(b, digest)
        assert t.wire.transfer(b, [grad], True) == 1200
        sample = future.result()
    assert sample["size"] == 1200 and sample["peak"] == 88. and sample["seconds"] == pytest.approx(1.)
    torch.testing.assert_close(grad, received)


def test_timings_take_union_without_double_counting():
    def make(a, b):
        return dict(start=a, end=b, error=0., peak=22., transfer=1., seconds=b-a)
    result = t._timings({2: make(7, 10), 3: make(2, 9)}, 6, 13)
    assert result["triple_early_seconds"] == 4
    assert result["triple_headstart_seconds"] == 5
    assert result["scale_overlap_seconds"] == 4
    assert result["scale_reward_seconds"] == 8
    assert result["triple_overlap_seconds"] == 2


def receipt():
    counts, tokens = [939, 475, 369, 265], [5500, 1900, 4200, 4800]
    plan = t.partition(tokens)
    m = dict(step=56, triple_probe=1, scale_baseline=1, probe=0, world_size=8, verified=1,
             optimizer_steps=1, scheduler_steps=1, scale_reward_world=16,
             scale_reward_optimizer_steps=0, scale_reward_scheduler_steps=0,
             scale_transport_verified=1, scale_weight_step=55, scale_training=0,
             scale_reward_bytes=160, bank_bytes_per_node=80, scale_weight_bytes=192,
             scale_overlap_seconds=1., triple_overlap_seconds=1., triple_early_seconds=1.,
             triple_headstart_seconds=1., scale_reward_peak_gib=8., scale_clock_uncertainty=.001,
             **dict.fromkeys(t.wire.LIMITS, 0.))
    for name in ("scale_sync", "scale_reference", "scale_comparison", "scale_mopd", "scale_reward",
                 "scale_receive", "scale_merge", "serial_reinforce", "triple_n2", "triple_n3",
                 "triple_n2_transfer", "triple_n3_transfer"):
        m[name+"_seconds"] = 2.
    for d, c, tok in zip(DOMAINS, counts, tokens):
        m["scale_mopd_" + d + "_seconds"] = m["serial_" + d + "_seconds"] = 1.
        m["influence_"+d] = m["triple_serial_influence_"+d] = .1
        m["prompts_"+d] = c
        m["triple_tokens_"+d] = tok
    groups = []
    for n in (2, 3):
        rows = [dict(node=n, rank=r, step=56, domains=plan[n], counts=counts, tokens=tokens,
                     seconds=2., peak_gib=8., weight_bytes=12, reward_bytes=10, sha256="01"*32,
                     optimizer_steps=0, scheduler_steps=0,
                     offload=dict(rank=r, buffers=1, threads=1, reserved_gib=1),
                     timings=[dict(domain=DOMAINS[d], backward_s=.5, host_merge_s=.1)
                              for d in plan[n]]) for r in range(8)]
        groups.append(dict(node=n, workers=rows))
    return dict(step=56, identity="id", metrics=m, groups=groups, sync=dict(
        step=55, seconds=3., workers=[dict(rank=i, sizes=[12, 12], seconds=2.) for i in range(8)]))


@pytest.mark.parametrize("field,bad", [
    ("scale_reward_world", 8), ("scale_weight_step", 54), ("scale_reward_scheduler_steps", 1),
    ("scale_reward_optimizer_steps", 1), ("scale_reward_bytes", 80), ("scale_merged_relative", .101),
    ("scale_reward_relative", .11), ("scale_influence_relative", .02), ("triple_overlap_seconds", 0),
    ("triple_early_seconds", -1), ("scale_mopd_seconds", float("nan")), ("optimizer_steps", 2)
])
def test_reject_invalid_metrics(field, bad):
    proof = receipt()
    t._validate(proof, "id")
    proof["metrics"][field] = bad
    with pytest.raises(RuntimeError):
        t._validate(proof, "id")


def test_offline_receipt_binding(tmp_path):
    proof = receipt()
    (tmp_path / t._FILE).write_text(json.dumps(proof))
    record = dict(step=56, identity="id", direct=dict(metrics=proof["metrics"]),
                  domains={d: dict(response_tokens=1000) for d in DOMAINS})
    (tmp_path / "update_56.json").write_text(json.dumps(record))
    assert t.verify_receipt(tmp_path, "id") == proof
    proof["groups"][1]["workers"][6]["domains"] = [0, 1, 2, 3]
    (tmp_path / t._FILE).write_text(json.dumps(proof))
    with pytest.raises(RuntimeError, match="assignment"):
        t.verify_receipt(tmp_path, "id")
