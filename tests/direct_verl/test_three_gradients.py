"""Three-node Direct calibration, parallel training and restart invariants."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace as Obj

import pytest
import torch

from direct_verl import engine, scale_engine as wire, scale_packing, scale_reward as parallel
from direct_verl.gradients import BATCH, DOMAINS, Shard


class Config(dict):
    __getattr__ = dict.__getitem__


def config(arm, start=0, end=200):
    return Config(three_spot=True, direct_arm=arm, scale_nodes=3,
                  segment_start=start, segment_limit=end)


def actor_stub():
    return Obj(to=lambda *a, **kw: None, train_batch=None, optimizer_step=None,
               lr_scheduler_step=None, forward_backward_batch=object(),
               get_data_parallel_group=lambda: None)


def shard():
    p = torch.nn.Parameter(torch.zeros(8))
    p.main_grad = torch.ones_like(p)
    return Shard(p, p, 0, 8, True, False, None, {})


@pytest.mark.parametrize("arm", ["a", "b"])
@pytest.mark.parametrize("start,end", [(0, 4), (4, 8), (8, 200), (195, 200)])
def test_schedule_rejects_segment_drift(arm, start, end):
    schedule = parallel._schedule(config(arm, start, end))
    worker = Obj(enable_routing_replay=False)
    with pytest.raises(RuntimeError):
        parallel._begin(worker, schedule, start + 2)
    for step in range(start+1, end+1):
        parallel._begin(worker, schedule, step)
        worker.scale_endpoint = (step, 0)
        data = dict(di_step=torch.full((4,), step), di_probe=torch.zeros(4, dtype=torch.bool))
        assert parallel._step(data, worker) == step
        with pytest.raises(RuntimeError):
            parallel._begin(worker, schedule, step)
        with pytest.raises(RuntimeError):
            parallel._step(dict(data, di_step=data["di_step"]-1), worker)
        del worker.scale_endpoint
        worker.scale_done = step
        with pytest.raises(RuntimeError):
            parallel._begin(worker, ("speed", 0, 2), step + 1)
    with pytest.raises(RuntimeError):
        parallel._begin(worker, schedule, end + 1)


def test_three_node_scope_and_legacy_speed_probe():
    c = config("probe", 0, 2)
    assert parallel._schedule(c) == ("calibration", 0, 2)
    for bad in (Config(c, scale_nodes=4), Config(c, segment_limit=3),
                Config(config("b"), three_spot=False), config("a", 0, 201), config("c")):
        with pytest.raises(RuntimeError):
            parallel._schedule(bad)
    for nodes in (3, 4):
        legacy = Config(c, three_spot=False, scale_nodes=nodes)
        assert parallel._schedule(legacy) == ("speed", 0, 2)


def test_calibration_flag_only_after_first_parallel_step():
    batch = Obj(non_tensor_batch={"data_source": list(DOMAINS) * 512},
                batch={"attention_mask": torch.ones(BATCH, 2)}, reorder=lambda order: None)
    for step, probe in [(1, True), (2, False), (3, False)]:
        with pytest.raises(RuntimeError):
            engine.prepare_batch(batch, [0.]*BATCH, step=step, probe=probe, aligned_probe=True)
    engine.prepare_batch(batch, [0.]*BATCH, step=2, probe=True, aligned_probe=True)
    worker = Obj(scale_schedule=("calibration", 0, 2), enable_routing_replay=False)
    with pytest.raises(RuntimeError):
        parallel._aligned_step(batch.batch, worker)
    worker.scale_done = 1
    assert parallel._aligned_step(batch.batch, worker) == 2
    with pytest.raises(RuntimeError):
        parallel._begin(worker, worker.scale_schedule, 2)
    for field in ("di_step", "di_probe", "di_aligned_probe"):
        corrupted = batch.batch[field].clone()
        corrupted[1] = 0
        with pytest.raises(RuntimeError):
            parallel._aligned_step({**batch.batch, field: corrupted}, worker)
    for schedule in (("speed", 0, 2), ("a", 0, 200), ("b", 0, 200)):
        worker.scale_schedule = schedule
        with pytest.raises(RuntimeError):
            parallel._aligned_step(batch.batch, worker)


def test_only_the_three_native_full_probe_calls_use_aligned_packing(monkeypatch):
    monkeypatch.setattr(engine.dist, "get_world_size", lambda: 8)
    eng = actor_stub()
    actor = engine.ActorUpdate(eng, 2, True, aligned_probe=True)
    actor.shards, actor.loss = [shard()], object()
    actor.details["probe_gpu_references"] = 0
    actor.tracker = Obj(get_states=lambda: {}, set_states=lambda states: None)
    actor.clock = Obj(phase=lambda name: nullcontext())
    events, active = [], []

    @contextmanager
    def aligned(backward):
        assert backward is eng.forward_backward_batch
        assert not active
        active.append(True)
        yield [71]
        active.pop()

    def native(data, loss):
        assert active and loss is actor.loss
        events.append("aligned")

    def grouped(data, counts, tag, reward=True):
        assert not active and reward == (tag != "grouped")
        events.append(tag)
        scores = dict(zip(DOMAINS, [-1., .5, -.25, .125], strict=True))
        if tag == "half1":
            scores[DOMAINS[0]] = -.5
        return {}, scores

    monkeypatch.setattr(engine, "_draw", lambda data, group, fold: (data, [1]*4))
    monkeypatch.setattr(scale_packing, "aligned", aligned)
    actor._backward, actor._grouped = native, grouped
    _, values, native_grad = actor._full_probe({}, [2]*4)
    assert native_grad.equal(torch.ones(8))
    assert events == ["aligned"]*3 + ["grouped", "half0", "half1", "repeat", "direct"]
    assert values[DOMAINS[0]] == -1.
    assert actor.details["aligned_probe"] == actor.details["rng_verified"] == 1
    assert actor.details["aligned_microbatches"] == 71
    assert actor.details["probe_tau"] == .25 and actor.details["gradient_tolerance"] == .025


@pytest.mark.parametrize("step", [1, 2, 9, 200])
def test_training_never_executes_serial_reference(monkeypatch, step):
    monkeypatch.setattr(engine.dist, "get_world_size", lambda: 8)
    update = parallel.Student(actor_stub(), step, object(), training=True)
    assert not update.reference
    update.loss, update.shards, update.lr = object(), [shard()], 1e-6
    update.details["bank_bytes_per_node"] = 32
    phases = []
    def phase(name):
        phases.append(name)
        return nullcontext()
    update.clock = Obj(phase=phase)
    def backward(d, loss):
        assert loss is update.loss
        update.shards[0].grad.fill_(d+1)
    update._backward = backward
    monkeypatch.setattr(parallel, "_reserve", lambda u, n: phases.append(n))
    monkeypatch.setattr(parallel, "_sync", lambda *a: 100)
    monkeypatch.setattr(wire, "start_reward", lambda sock: None)
    monkeypatch.setattr(wire, "get_timing", lambda *a: {})
    def receive(sock, banks, sending):
        assert not sending
        banks[0].fill_(1.)
        return 32
    monkeypatch.setattr(wire, "transfer", receive)
    monkeypatch.setattr(parallel.dist, "barrier", lambda: None)
    monkeypatch.setattr(engine, "_select", lambda data, mask: int(mask.nonzero()[0].item()))
    tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor",
                        lambda v, **kw: tensor(v, **{k: w for k, w in kw.items() if k != "device"}))
    _, values = update._grouped({"di_domain": torch.arange(4)}, [512]*4, "direct")
    assert phases == [4, "scale_sync"] + ["scale_mopd_" + d for d in DOMAINS] + [
        "scale_wait", "scale_receive", "scale_merge"]
    assert update.details["scale_baseline"] == 0 and update.details["scale_training"] == 1
    assert update.shards[0].grad.equal(torch.full((8,), 10.))
    assert list(values.values()) == pytest.approx([32e-6, 64e-6, 96e-6, 128e-6])


@pytest.mark.parametrize("step", [1, 2, 8, 199, 200])
def test_training_receipt_uses_live_counts_and_forbids_reference(step):
    metrics = dict(step=step, world_size=8, probe=0, verified=1, scale_transport_verified=1,
                   optimizer_steps=1, scheduler_steps=1, scale_reward_world=8,
                   scale_reward_optimizer_steps=0, scale_reward_scheduler_steps=0,
                   scale_weight_step=step-1, scale_baseline=0, scale_training=1,
                   scale_weight_bytes=60, scale_reward_bytes=80, bank_bytes_per_node=80,
                   scale_sync_seconds=2., scale_receive_seconds=1., scale_reward_seconds=5.,
                   scale_mopd_seconds=4., scale_overlap_seconds=3., scale_reward_peak_gib=60.)
    for d, n in zip(DOMAINS, [301, 402, 510, 835], strict=True):
        metrics["prompts_" + d] = float(n)
        metrics["influence_" + d] = -.01
    assert wire.verify_metrics(metrics, step, training=True)
    with pytest.raises(RuntimeError):
        wire.verify_metrics(metrics, step)
    for key, value in dict(prompts_math=300, scale_training=0, scale_reference_seconds=1,
                           scale_baseline=1, packing_tolerance=.025, scale_merged_relative=0,
                           aligned_probe=1, scale_reward_scheduler_steps=1,
                           scale_reward_bytes=22, scale_weight_step=step).items():
        with pytest.raises(RuntimeError):
            wire.verify_metrics({**metrics, key: value}, step, training=True)
