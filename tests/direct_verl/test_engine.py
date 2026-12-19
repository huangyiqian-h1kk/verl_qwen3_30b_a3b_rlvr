"""CPU invariants of the real Direct backward and validation code."""
import contextlib
import random
from types import SimpleNamespace as Obj

import numpy as np
import pytest
import torch

from direct_verl.engine import (
    _append_output, _override, ActorUpdate, dp_order, prepare_batch, read_result,
)
from direct_verl.gradients import (
    BATCH, DOMAINS, Merge, Shard, blocks, inventory, reward_objective, shards_for, snapshot, squared_norm,
)
from direct_verl.probe import AdamCheck, RNG, calibration, check_gradient_noise


QUOTAS = [939, 475, 369, 265]


def shard(grad, *, unique=True, expert=False, start=0, n=None):
    p = torch.nn.Parameter(torch.zeros_like(grad))
    p.main_grad = grad
    end = start + n if n else grad.numel()
    return Shard(p, torch.zeros(end-start), start, end, unique, expert, None, {})


@pytest.mark.parametrize("counts", (QUOTAS, [512] * 4, [205, 198, 252, 1393], [204, 1368, 267, 209]))
def test_dp_order(counts):
    domains = [i for i, n in enumerate(counts) for _ in range(n)]
    lengths = [65536 if i % 4 == 0 else 1 + (81*i % 2000) for i in range(BATCH)]
    global_state = random.getstate()
    order, halves = dp_order(domains, lengths, 2)
    assert sorted(order) == list(range(BATCH))
    assert global_state == random.getstate()
    assert (order, halves) == dp_order(domains, lengths, 2)
    for i, n in enumerate(counts):
        for rank in [order[:1024], order[1024:]]:
            subset = [j for j in rank if domains[j] == i]
            assert abs(len(subset) * 2 - n) <= 1
            assert abs(sum(halves[j] for j in subset) * 2 - len(subset)) <= 1


def test_prepare_alignment():
    class Batch:
        non_tensor_batch = dict(data_source=np.repeat(DOMAINS, QUOTAS))
        batch = dict(attention_mask=torch.arange(1, BATCH+1)[:, None],
                     influence_reward=torch.arange(BATCH) / BATCH,
                     token_level_rewards=torch.zeros(BATCH, 1))

        def reorder(self, order):
            self.batch = {k: v[order] for k, v in self.batch.items()}
            self.non_tensor_batch["data_source"] = self.non_tensor_batch["data_source"][order.numpy()]

    b = Batch()
    with pytest.raises(RuntimeError, match="replaced"):
        prepare_batch(b, [0.0] * BATCH, step=1, probe=True)
    prepare_batch(b, b.batch["influence_reward"].tolist(), step=2, probe=True)
    assert torch.equal(b.batch["influence_reward"] * BATCH, b.batch["attention_mask"][:, 0] - 1)
    assert not b.batch["token_level_rewards"].any()
    assert list(b.non_tensor_batch["data_source"]) == [DOMAINS[i] for i in b.batch["di_domain"]]
    assert b.batch["di_probe"].all() and (b.batch["di_step"] == 2).all()


def test_macro_dp_odd_and_token_sum():
    generator = torch.Generator().manual_seed(42)
    x = torch.rand((2048, 8), generator=generator, dtype=torch.float64, requires_grad=True)
    mask = torch.rand(x.shape, generator=generator) > .4
    mask[:, 0] = True
    counts = torch.repeat_interleave(torch.tensor(QUOTAS), torch.tensor(QUOTAS))
    rewards = torch.rand((2048,), generator=generator, requires_grad=True, dtype=torch.float64)
    reference = -torch.stack([t.mean() for t in ((x * mask).sum(-1) * rewards).split(QUOTAS)]).mean()
    split = torch.randperm(BATCH, generator=generator)
    actual = sum(reward_objective(x[i], mask[i], rewards[i], counts[i], 2)
                 for rank in split.split(1024) for i in rank.split(59)) / 2
    torch.testing.assert_close(actual, reference)
    gradient, r = torch.autograd.grad(actual, (x, rewards), allow_unused=True)
    torch.testing.assert_close(gradient, torch.autograd.grad(reference, x)[0])
    assert r is None and not gradient[~mask].any()


def test_exact_enumerated_reinforce_sign():
    # For each domain enumerate the two outcomes with their detached policy masses.
    theta = torch.tensor([0.2, -0.3, 0.6, -1.], dtype=torch.float64, requires_grad=True)
    prob = theta.sigmoid()
    features = torch.stack([1-prob, prob], 1)
    scores = torch.tensor([[1., 0.], [0., 1.], [.2, .8], [.6, .4]])
    objective = (features * scores).sum(1).mean()
    # Two equally weighted samples supply both outcomes per domain.
    loss = reward_objective(features.log().reshape(-1, 1), torch.ones(8, 1),
                            (2 * scores * features.detach()).flatten(), torch.full((8,), 2), 1)
    h = torch.autograd.grad(loss, theta, retain_graph=True)[0]
    torch.testing.assert_close(h, -torch.autograd.grad(objective, theta)[0])
    direction = torch.tensor([1., 0., 0., 0.], dtype=torch.float64)
    assert torch.dot(h, direction) > 0  # decreasing theta[0] raises the reward


def test_grouped_merge_excludes_padding_and_replicas_but_updates_both():
    dense = shard(torch.tensor([99., 0., 0., -100.]), start=1, n=2)
    exp = shard(torch.zeros(3), expert=True)
    replica = shard(torch.zeros(2), unique=False)
    shards = [dense, exp, replica]
    h = torch.tensor([3., -1., 2., 5., 2., 3., -1.])
    merged = Merge(shards, QUOTAS, 1e-6, h)
    expected = torch.zeros_like(h)
    for domain, n in enumerate(QUOTAS):
        g = torch.tensor([1., 4., -1., 0., 3., 1., 4.]) * (domain-1)
        v = g * n / BATCH
        for s, local, flat in blocks(shards, limit=2):
            s.grad[local].copy_(v[flat])
        expected += v
        merged.add(domain)
        assert merged.influence[DOMAINS[domain]] == pytest.approx(1e-6 * (g[:5] @ h[:5]).item())
    merged.restore()
    torch.testing.assert_close(snapshot(shards), expected)
    assert dense.param.main_grad[[0, 3]].tolist() == [99., -100.]
    norm, error = squared_norm(shards, expected)
    assert norm == pytest.approx(expected[:5].square().sum().item())
    assert error == 0


def test_bad_merge_rejected():
    s = shard(torch.zeros(3))
    merged = Merge([s], QUOTAS, 1e-6)
    with pytest.raises(RuntimeError, match="incomplete"):
        merged.restore()
    with pytest.raises(RuntimeError, match="order"):
        merged.add(1)
    s.grad[1] = float("nan")
    with pytest.raises(RuntimeError, match="bad gradient"):
        merged.add(0)


def test_optimizer_owned_slices():
    p = torch.nn.Parameter(torch.zeros(11, dtype=torch.bfloat16))
    p.main_grad = torch.arange(11, dtype=torch.float32)
    p.allreduce = False
    master = torch.zeros(4)
    fake = Obj(model_float16_groups=[[p]], model_fp32_groups=[[]],
               shard_fp32_from_float16_groups=[[master]], shard_fp32_groups=[[]],
               optimizer=Obj(param_groups=[{"params": [master]}]), model_param_gbuf_map={p: None},
               config=Obj(use_distributed_optimizer=True, use_precision_aware_optimizer=False, clip_grad=1),
               ddp_config=Obj(use_megatron_fsdp=False), grad_scaler=None,
               get_loss_scale=lambda: torch.tensor(1.), is_stub_optimizer=False,
               _get_model_param_range_map=lambda _: {"param": Obj(start=2, end=6)})
    chain = Obj(chained_optimizers=[Obj(is_stub_optimizer=True), fake])
    pieces = shards_for(chain, unique=lambda p, opt: True)
    assert len(pieces) == 1 and pieces[0].expert and pieces[0].unique
    assert pieces[0].grad.tolist() == [2., 3., 4., 5.]
    with pytest.raises(RuntimeError, match="ownership"):
        inventory(pieces)
    fake.grad_scaler = Obj()
    with pytest.raises(RuntimeError, match="unscaled"):
        shards_for(chain)
    fake.grad_scaler = None
    chain.chained_optimizers.append(fake)
    with pytest.raises(RuntimeError, match="duplicate"):
        shards_for(chain, unique=lambda p, opt: True)


@pytest.mark.parametrize("corrupt", ("none", "moment", "delta", "step"))
def test_adam_probe(corrupt):
    x = torch.nn.Parameter(torch.linspace(-.03, .03, 80))
    opt = torch.optim.AdamW([x], lr=1e-6, weight_decay=.01, foreach=False)
    x.grad = torch.arange(80) / 10000
    opt.step()
    x.grad = torch.linspace(1, -1, 80)
    x.main_grad = x.grad
    s = Shard(x, x, 0, 80, True, False, opt, opt.param_groups[0])
    check = AdamCheck([s], x.grad.clone(), x.grad.norm().item())
    torch.nn.utils.clip_grad_norm_([x], 1., foreach=False)
    opt.step()
    if corrupt == "none":
        values = check.check(.025)
        assert max(values.values()) < .01
    else:
        if corrupt == "moment":
            opt.state[x]["exp_avg_sq"].mul_(1.5)
        if corrupt == "delta":
            x.data.add_(.01)
        if corrupt == "step":
            opt.state[x]["step"].add_(1)
        with pytest.raises(RuntimeError):
            check.check(.025)


def test_rng_restore():
    tracker = Obj(value={"a": torch.arange(10)})
    tracker.get_states = lambda: tracker.value
    tracker.set_states = lambda v: setattr(tracker, "value", v)
    rng = RNG(tracker)
    assert rng.same()
    tracker.value["a"].zero_()
    assert not rng.same()
    random.random()
    np.random.rand()
    torch.rand(3)
    rng.restore()
    assert rng.same()


def test_calibration():
    def vec(v):
        return dict(zip(DOMAINS, (v, 0., 0., -v)))
    assert calibration(vec(1), vec(1.01), vec(1.3), vec(.7))["probe_tau"] == pytest.approx(.3)
    assert calibration(vec(1), vec(1.01), vec(1.), vec(.99))["probe_tau"] == pytest.approx(.1)
    for bad in (vec(0.), vec(float("nan")), vec(2.)):
        with pytest.raises(RuntimeError):
            calibration(vec(1.), bad, vec(1.), vec(.9))
    with pytest.raises(RuntimeError):
        calibration(*(vec(0.) for i in range(4)))


def test_gradient_gate():
    d = {k + "_relative": 1e-3 for k in ("native_repeat", "delayed", "merged", "direct",
                                             "direct_vs_merged", "direct_repeat")}
    assert check_gradient_noise(d) == .025
    for key in d:
        with pytest.raises(RuntimeError):
            check_gradient_noise({**d, key: .3})


def test_metrics_checked():
    metrics = dict(world_size=8, optimizer_steps=1, scheduler_steps=1, verified=1,
                   probe=1, step=1)
    def read():
        return read_result(Obj(meta_info={"metrics": {"actor/direct/"+k: v for k, v in metrics.items()}}))
    assert read()["status"] == "PRIMED"
    metrics.update({"influence_"+d: i * 1.e-7 for i, d in enumerate(DOMAINS)})
    metrics.update(step=2, probe_tau=1e-8, adam_verified=1)
    assert read()["influence"]["if"] == 1.e-7
    metrics["scheduler_steps"] = 2
    with pytest.raises(RuntimeError):
        read()


def test_override_restores_on_failure():
    class Dummy:
        def to(self):
            return 7
    dummy = Dummy()
    with pytest.raises(ValueError):
        with _override(dummy, to=lambda: 2):
            assert dummy.to() == 2
            raise ValueError
    assert dummy.to() == 7 and "to" not in vars(dummy)


def test_offload_does_not_clear_merged_grad():
    calls = []
    engine = Obj(to=lambda **kwargs: calls.append(kwargs), train_batch=lambda *args: None,
                 lr_scheduler_step=lambda: 1e-6, optimizer_step=lambda: 2.2)
    clock = Obj(phase=lambda _: contextlib.nullcontext())
    # Construct without requiring a live process group.
    update = ActorUpdate.__new__(ActorUpdate)
    update.clock, update.move, update.entered, update.probe = clock, engine.to, False, False
    update.move_tensors("cuda")
    assert calls[0] == dict(device="cuda", model=True, optimizer=False, grad=True)
    with pytest.raises(RuntimeError, match="reload"):
        update.move_tensors("cuda")
    update.move_tensors("cpu")
    assert calls[-1] == dict(device="cpu", model=True, optimizer=True, grad=True)
    update.details = dict(optimizer_steps=0, scheduler_steps=0)
    update.apply, update.advance = engine.optimizer_step, engine.lr_scheduler_step
    with pytest.raises(RuntimeError, match="scheduler"):
        update.scheduler_step()
    assert update.optimizer_step() == 2.2
    with pytest.raises(RuntimeError, match="second"):
        update.optimizer_step()
    assert update.scheduler_step() == 1e-6
    with pytest.raises(RuntimeError, match="scheduler"):
        update.scheduler_step()


def test_native_micro_metrics_remain_lists():
    out = {"loss": [], "metrics": {}, "model_output": {}}
    for i in range(2):
        _append_output(out, {"loss": [i], "metrics": {"a": [i, i+2]}})
    assert out == dict(loss=[0, 1], metrics={"a": [0, 2, 1, 3]}, model_output={})
