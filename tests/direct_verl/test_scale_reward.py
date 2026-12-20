import hashlib
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from direct_verl import scale_engine as wire, scale_reward as parallel
from direct_verl.gradients import DOMAINS, Merge, Shard, snapshot


def _params():
    params = []
    for index, n in enumerate([7, 19, 10]):
        p = torch.nn.Parameter(torch.empty(n+2))
        p.main_grad = torch.zeros(n+2)
        params.append(Shard(p, p, 1, n+1, index != 2, index == 1, None, {}))
    return params


def _set(shards, values):
    for shard, value in zip(shards, values, strict=True):
        shard.grad.copy_(value)


@pytest.mark.parametrize("counts", [[512]*4, [939, 475, 369, 265]])
def test_merge_matches_native_dense_and_expert_and_replica(counts):
    shards = _params()
    generator = torch.Generator().manual_seed(381)
    samples = [[torch.randn(s.n, generator=generator) for s in shards] for _ in range(4)]
    h = torch.randn(sum(s.n for s in shards), generator=generator)
    native = Merge(shards, counts, 1e-6, h)
    saved = []
    for d, values in enumerate(samples):
        _set(shards, values)
        native.add(d)
        if d < 3:
            saved.append(snapshot(shards))
    native.restore()
    expected = snapshot(shards)
    _set(shards, samples[-1])
    metrics, influence = parallel.merge(shards, counts, 1e-6, saved, h, h)
    assert torch.equal(snapshot(shards), expected)
    assert native.influence == influence
    assert metrics == dict(native.metrics, scale_reward_relative=0.)
    # A changed macro estimate must change the observation only, never Adam input.
    _set(shards, samples[-1])
    metrics, influence = parallel.merge(shards, counts, 1e-6, saved, h * 2, h)
    assert torch.equal(snapshot(shards), expected)
    assert metrics["scale_reward_relative"] == pytest.approx(1.)
    assert all(influence[d] == pytest.approx(2*native.influence[d]) for d in DOMAINS)


@pytest.mark.parametrize("step", [1, 2])
def test_live_loopback_pair_sends_weights_and_returns_gradient(step):
    rank = step+1
    model = [torch.arange(7).to(torch.bfloat16), torch.arange(3094, dtype=torch.float32)]
    peer = [torch.zeros_like(p) for p in model]
    gradient = torch.linspace(-5, 5, 2010)
    got = torch.zeros_like(gradient)
    fingerprint = hashlib.sha256(b"step2").digest()
    server, endpoint = wire.listen("127.0.0.1", step, rank)
    def other():
        with wire.channel(endpoint, step, rank) as s:
            wire.check_layout(s, fingerprint)
            wire.transfer(s, peer, False, limit=73)
            wire.wait_for_signal(s)
            now = time.monotonic()
            time.sleep(.025)
            wire.send_timing(s, now, time.monotonic(), 42.)
            wire.transfer(s, [gradient], True, limit=8192)
    with server, ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(other)
        with wire.channel(endpoint, step, rank, server) as s:
            wire.check_layout(s, fingerprint)
            assert wire.transfer(s, model, True, limit=2048) == 7*2+3094*4
            calibrated = wire.start_reward(s)
            now = time.monotonic()
            time.sleep(.025)
            metrics = wire.get_timing(s, calibrated, now, time.monotonic())
            assert metrics["scale_reward_peak_gib"] == 42. and metrics["scale_overlap_seconds"] > 0
            assert wire.transfer(s, [got], False, limit=41) == gradient.numel()*4
        pending.result()
    assert torch.equal(gradient, got)
    assert all(torch.equal(p, q) for p, q in zip(model, peer, strict=True))


def test_fragment_loss_and_digest_mismatch_are_fatal():
    s, t = socket.socketpair()
    with s,t:
        s.sendall(b"A"*36)
        with pytest.raises(RuntimeError, match="transport mismatch"):
            wire.transfer(t, [torch.zeros(1)], False)
        s.shutdown(socket.SHUT_WR)
        with pytest.raises(RuntimeError, match="incomplete"):
            wire.recv(t, 3)
    with pytest.raises(RuntimeError, match="misrouted"):
        with wire.channel((1, 2), 1, 1):
            pass


def test_fingerprint_includes_ownership_batch_and_order():
    shards = _params()
    named = [(str(i), s.param) for i, s in enumerate(shards)]
    data = {key: torch.arange(4) for key in ("input_ids", "position_ids", "response_mask",
            "di_count", "di_domain", "di_step", "influence_reward")}
    data["input_ids"] = torch.nested.nested_tensor_from_jagged(torch.arange(4),
                                                               torch.tensor([0, 1, 4]))
    def get(rank=0, step=1, dp=0):
        return wire.fingerprint(data, rank, step, dp, named, shards)
    expected = get()
    assert expected not in (get(rank=1), get(step=2), get(dp=1))
    shards.reverse()
    assert get() != expected
    shards.reverse()
    data["influence_reward"][0] = 1
    assert get() != expected
    data["influence_reward"][0] = 0
    data["input_ids"] = torch.nested.nested_tensor_from_jagged(torch.arange(4),
                                                               torch.tensor([0, 2, 4]))
    assert get() != expected


def _receipt(step):
    m = dict(step=step, world_size=8, probe=0, verified=1, scale_transport_verified=1,
             optimizer_steps=1, scheduler_steps=1, scale_reward_world=8,
             scale_reward_optimizer_steps=0, scale_reward_scheduler_steps=0,
             scale_weight_step=step-1, scale_baseline=int(step == 1),
             scale_weight_bytes=260, scale_reward_bytes=40, bank_bytes_per_node=40,
             scale_sync_seconds=2., scale_receive_seconds=1., scale_reward_seconds=5.,
             scale_mopd_seconds=4., scale_overlap_seconds=3., scale_reward_peak_gib=41.)
    if step == 1:
        m.update(scale_reference_seconds=20., packing_merged_relative=.01, packing_tolerance=.03,
                 **dict.fromkeys(wire.LIMITS, 0.))
    m.update(dict.fromkeys(["influence_" + d for d in DOMAINS], .03))
    m.update(dict(zip(["prompts_" + d for d in DOMAINS],
                      [512]*4 if step == 1 else [939, 475, 369, 265])))
    return m


@pytest.mark.parametrize("step", [1,2])
def test_receipt_accepts_matching_forward_and_backward_only(step):
    m = _receipt(step)
    assert wire.verify_metrics(m, step)
    for k, v in dict(scale_weight_step=99, scale_overlap_seconds=0, scale_reward_optimizer_steps=1,
                     scale_reward_scheduler_steps=1, scale_overlap_fraction=float("nan"),
                     scale_transport_verified=0, scale_reward_bytes=39, prompts_math=10,
                     scale_reward_relative=.99).items():
        with pytest.raises(RuntimeError):
            wire.verify_metrics({**m, k: v}, step)
    if step == 1:
        with pytest.raises(RuntimeError, match="packed native"):
            wire.verify_metrics({**m, "packing_merged_relative": .1316}, step)
    rows = [dict(rank=i, step=step, weight_bytes=260, reward_bytes=5,
                 optimizer_steps=0, scheduler_steps=0) for i in range(8)]
    parallel.confirm(rows, m, step)
    with pytest.raises(RuntimeError):
        parallel.confirm(rows[:-1] + [rows[0]], m, step)


def test_placement_requires_same_gpu_set_and_different_nodes():
    g = lambda name: [(name, str(i)) for i in range(8)]
    parallel.check_placement(g("c")[::-1] + g("c") + g("a"))
    for devices in [g("c")+g("b")+g("a"), g("c")*3, g("a")]:
        with pytest.raises(RuntimeError):
            parallel.check_placement(devices)


def test_pinned_verl_dispatch_contract(monkeypatch):
    local = Path(__file__).resolve().parents[3] / "upstream_verl"
    if local.exists():
        monkeypatch.syspath_prepend(str(local))
    from verl.single_controller.base.decorator import MAGIC_ATTR
    from verl.trainer.ppo.ray_trainer import Role
    runner = SimpleNamespace(role_worker_mapping={Role.ActorRollout: None})
    parallel.install_worker(runner)
    actor = runner.role_worker_mapping[Role.ActorRollout]
    assert getattr(actor.open_replica_channel, MAGIC_ATTR)["blocking"]
    worker = parallel._reward_class()
    spec = getattr(worker.reward_backward, MAGIC_ATTR)
    assert spec["blocking"] is False
    assert spec["dispatch_mode"]["collect_fn"](None, list(range(8))) == list(range(8))
