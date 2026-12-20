"""Exercise memory planning, reference lifetimes and the original numeric gates."""
from contextlib import contextmanager
from types import SimpleNamespace as Obj
import weakref

import pytest
import torch

from direct_verl import engine
from direct_verl.engine import GIB
from direct_verl.gradients import DOMAINS, Shard, snapshot

BANK = (906797268992 - 48 * GIB) // 7
OBSERVED = 791305936896


def simulated_world(monkeypatch, available, peer_limit):
    tensor = torch.tensor

    def fake_tensor(value, **kw):
        assert kw.pop("device") == "cuda"
        return tensor(value, **kw)

    def minimum(value, op):
        assert op == engine.dist.ReduceOp.MIN
        value.fill_(min(value.item(), peer_limit))
    monkeypatch.setattr(engine.torch, "tensor", fake_tensor)
    monkeypatch.setattr(engine, "sum_world", lambda v: v * 8)
    monkeypatch.setattr(engine.dist, "all_reduce", minimum)
    monkeypatch.setattr(engine.psutil, "virtual_memory", lambda: Obj(available=available))


@pytest.mark.parametrize("probe,budget,banks", [
    (True, OBSERVED, 5), (True, 7*BANK + 48*GIB, 7), (True, 5*BANK + 48*GIB, 5),
    (True, 5*BANK + 48*GIB - 1, 0), (False, 2*BANK + 48*GIB, 2),
    (False, 2*BANK + 48*GIB - 1, 0),
])
def test_host_minimum(monkeypatch, probe, budget, banks):
    simulated_world(monkeypatch, 2000*GIB, budget)
    shards = [Obj(n=BANK//32)]
    if not banks:
        with pytest.raises(RuntimeError, match="host RAM"):
            engine._memory_guard(shards, probe)
        return
    report = engine._memory_guard(shards, probe)
    assert report["bank_bytes_per_node"] == BANK
    if probe:
        assert report["probe_host_banks"] == banks
        assert report["probe_gpu_references"] == (banks == 5)
    else:
        assert set(report) == {"bank_bytes_per_node", "host_available_gib"}


@pytest.mark.parametrize("free,peer,ok", [(56*GIB, GIB, True), (56*GIB-1, GIB, False),
                                         (99*GIB, -1, False)])
def test_device_guard_counts_both_local_shards_and_transient(monkeypatch, free, peer, ok):
    simulated_world(monkeypatch, OBSERVED, peer)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free, 140*GIB))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 44*GIB)
    native = Obj(numel=lambda: 4*GIB, element_size=lambda: 4)
    if ok:
        assert engine._reference_guard(native, 60) == 0
    else:
        with pytest.raises(RuntimeError, match="GPU space"):
            engine._reference_guard(native, 60)


def test_snapshot_direct_destination_and_independence():
    shard = Obj(n=3, grad=torch.arange(3, dtype=torch.float32))
    assert snapshot([shard], device="meta").device.type == "meta"
    copy = snapshot([shard], device=shard.grad.device)
    shard.grad.zero_()
    assert copy.tolist() == [0., 1., 2.] and copy.dtype == torch.float32


@pytest.mark.parametrize("low", [0, 1])
def test_probe_replay_retains_checks_and_releases_references(monkeypatch, low):
    actor = engine.ActorUpdate.__new__(engine.ActorUpdate)
    actor.tracker = Obj(get_states=lambda: {}, set_states=lambda states: None)
    actor.engine = Obj(get_data_parallel_group=lambda: None)
    p = torch.nn.Parameter(torch.zeros(3))
    p.main_grad = torch.ones(3)
    actor.shards = [Shard(p, p, 0, 3, True, False, None, {})]
    actor.details = {"probe_gpu_references": low}
    actor.loss = object()
    phases, refs = [], []

    @contextmanager
    def phase(tag):
        phases.append(tag)
        yield

    def capture(shards, **kwargs):
        if len(refs) == 2:
            assert refs[1]() is None
        out = snapshot(shards, **kwargs)
        refs.append(weakref.ref(out))
        return out

    def grouped(data, counts, tag, reward=True):
        phases.append(tag)
        assert reward == (tag != "grouped")
        return {}, dict.fromkeys(DOMAINS, 2.0 if tag == "half1" else 1.0)

    actor.clock = Obj(phase=phase, stats={"delayed": [10, 60]})
    actor._backward = lambda data, loss: None
    actor.move = lambda *args, **kw: None
    actor._grouped = grouped
    monkeypatch.setattr(engine, "_draw", lambda data, group, fold: (data, [1]*4))
    monkeypatch.setattr(engine, "snapshot", capture)
    monkeypatch.setattr(engine, "_reference_guard", lambda ref, peak: 5.5)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    _, scores, native = actor._full_probe({}, [2]*4)
    assert native.device.type == "cpu" and torch.equal(native, p.main_grad)
    assert len(refs) == 3 and refs[1]() is refs[2]() is None
    assert scores == dict.fromkeys(DOMAINS, 1.0)
    assert actor.details["probe_tau"] == .5 and actor.details["rng_verified"] == 1
    assert actor.details["gradient_tolerance"] == .025
    assert phases == ["native", "native_repeat", "park_optimizer", "delayed"] + (
        ["probe_refs_in"] if low else []) + ["grouped", "half0", "half1", "repeat", "direct"] + (
        ["probe_refs_out"] if low else [])
