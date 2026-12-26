"""CPU contracts for the paired benchmark, including real verl packing and K1."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import socket
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from direct_verl import cost_engine as ce, engine, scale_engine as wire, scale_reward as sr
from direct_verl.gradients import BATCH, DOMAINS, Shard


@pytest.fixture
def upstream(monkeypatch):
    local = Path(__file__).resolve().parents[3] / "upstream_verl"
    if local.exists():
        monkeypatch.syspath_prepend(str(local))
    import verl
    return verl


class Config(dict):
    __getattr__ = dict.__getitem__


def spec(case, mode, **changes):
    return Config(dict(cost_case=case, cost_method=mode, segment_start=170,
                       scale_nodes=1 if case == "single" else 2,
                       segment_limit=174 if case in ("single", "dual") else 180), **changes)


@pytest.mark.parametrize("case,mode", [("single", "single_probe"), ("dual", "dual_probe"),
                                      ("vanilla", "native"), ("vanilla", "split"),
                                      ("d3", "native"), ("d3", "split")])
def test_schedule_excludes_formal_runs(case, mode):
    c = spec(case, mode)
    assert ce.schedule(c, mode) == (mode, 170, c.segment_limit)
    for change in (dict(cost_case="direct_a"), dict(dual_training=True), dict(optimized_dual=True),
                   dict(cost_method="dual"), dict(segment_start=0), dict(segment_limit=200),
                   dict(scale_nodes=3), dict(validation_only=True), dict(three_spot=True)):
        with pytest.raises(RuntimeError):
            ce.schedule(Config(c, **change), mode)


def test_disjoint_partition_with_duplicate_rejection():
    weights = [17, 8, 8, 8, 5, 4, 2]
    groups, loads = ce.partition(weights)
    assert sum(loads) == sum(weights) and max(loads) - min(loads) <= max(weights)
    assert ce.partition(weights) == (groups, loads)
    for invalid in ([], [1], [1, 0], [2., 3.]):
        with pytest.raises(RuntimeError):
            ce.partition(invalid)
    with pytest.raises(RuntimeError, match="duplicate"):
        ce.subset(["a", "b"], [[0], [0, 2]], [0, 1], 0)


def test_native_k1_complementary_mopd_shards_with_uneven_dp(upstream):
    from verl.trainer.distillation.losses import distillation_loss
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.utils import prepare_micro_batches, postprocess_batch_func

    theta = torch.nn.Parameter(torch.randn(3, generator=torch.Generator().manual_seed(501)))
    cfg = NS(global_batch_info={}, loss_agg_mode="seq-mean-token-mean", loss_scale_factor=None)
    dcfg = NS(distillation_loss=NS(loss_mode="k1", use_policy_gradient=True, policy_loss_mode="gpg",
                                  global_batch_info={}, loss_max_clamp=5.))
    total = torch.zeros_like(theta)
    per_side = [torch.zeros_like(theta), torch.zeros_like(theta)]
    for dp, counts in enumerate(([3, 5, 4, 8], [4, 4, 5, 7])):
        n = sum(counts)
        labels = torch.repeat_interleave(torch.arange(4), torch.tensor(counts))
        mask = torch.arange(3) < (1 + torch.arange(n) % 3)[:, None]
        teacher = torch.arange(n * 5, dtype=torch.float32).view(n, 5).remainder(11).neg()
        x = torch.randn((n, 5, 3), generator=torch.Generator().manual_seed(7 + dp))
        batch = tu.get_tensordict(tensor_dict={
            "teacher_logprobs": teacher.reshape(-1, 5, 1), "attention_mask": torch.ones(n, 5, dtype=torch.long),
            "input_ids": torch.zeros(n, 5), "prompts": torch.zeros(n, 2), "responses": torch.zeros(n, 3),
            "response_mask": mask, "di_domain": labels, "sample": torch.arange(n),
            "old_log_probs": torch.full((n, 3), -1.), "x": x,
        }, non_tensor_dict={"dp_size": 2, "global_batch_size": 2*n, "use_dynamic_bsz": True,
                            "max_token_len_per_gpu": 15, "batch_num_tokens": int(mask.sum())})
        pieces, ids = ce.scale_packing.regroup(batch, prepare_micro_batches, engine._select,
                                              same_micro_num_in_dp=True)
        owners, _ = ce.partition([len(group) * 5 for group in ids])
        seen = []
        for side in (0, 1):
            selected, order = ce.subset(pieces, ids, owners, side)
            output = []
            for mb in selected:
                assert mb["di_domain"].unique().numel() == 1 and mb["global_batch_size"] == 2*n
                seen.extend(mb["sample"].tolist())
                mb["teacher_logprobs"] = torch.nested.as_nested_tensor(
                    list(mb["teacher_logprobs"].unbind()), layout=torch.jagged)
                values = -(mb["x"] @ theta).square()
                lp = torch.nested.nested_tensor_from_jagged(
                    values.flatten(), offsets=torch.arange(0, values.numel()+1, 5))
                loss, _ = distillation_loss(cfg, dcfg, {"log_probs": lp}, mb)
                per_side[side].add_(torch.autograd.grad(loss, theta)[0].div(2))
                output.append({"model_output": {"log_probs": lp.detach()}})
            restored = postprocess_batch_func(output, order, batch)
            assert len(restored["model_output"]["log_probs"].unbind()) == sum(map(len, order))
        assert sorted(seen) == list(range(n))
        lp = -(x @ theta).square()[:, 1:4]
        adv = (teacher[:, 1:4] - lp).detach().clamp(-5, 5) * mask
        obj = -(lp * adv).sum(-1) / mask.sum(-1)
        total.add_(torch.autograd.grad(obj.sum() / (2*n), theta)[0])
    theta.main_grad = per_side[0].clone()
    live = [Shard(theta, theta, 0, 3, True, False, None, {})]
    ce.add_shards(live, per_side[1])
    torch.testing.assert_close(theta.main_grad, total)
    ce.add_shards(live, per_side[0], restore=True)
    torch.testing.assert_close(theta.main_grad, per_side[0])


def cpu(monkeypatch):
    monkeypatch.setattr(ce.dist, "barrier", lambda: None)
    monkeypatch.setattr(ce.dist, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setattr(ce.dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sr, "_reserve", lambda *a: None)


def primary(mode, step=171):
    module = torch.nn.Linear(4, 1)
    module.register_buffer("counter", torch.tensor(0))
    native = NS(module=[module], to=None, train_batch=None, optimizer_step=None, lr_scheduler_step=None)
    p = module.weight
    p.main_grad = torch.zeros(4)
    actor = ce.Primary(native, step, mode)
    actor.shards = [Shard(p, p, 0, 4, True, False, None, {})]
    actor.clock = NS(phase=lambda _: nullcontext())
    actor.tracker = NS(get_states=lambda: {}, set_states=lambda _: None)
    return actor


@pytest.mark.parametrize("mode", ["dual_probe", "single_probe"])
def test_probe_warmup_and_timed_paths_commit_only_native(monkeypatch, mode):
    cpu(monkeypatch)
    actor = primary(mode)
    live = actor.shards[0].grad
    model = actor.engine.module[0]
    original = torch.arange(4).float()
    for step in range(171, 175):
        actor.step = step
        events, rng = [], []

        def run(name, noise):
            events.append(name)
            rng.append(torch.rand(2))
            assert model.counter.item() == step - 171
            model.counter.add_(1 if name == "native" else 3)
            live.copy_(original + noise)
            return dict(name=name)

        def grouped(_, data, counts, tag, *, reward):
            assert reward is (tag == "serial")
            return run(tag, -.002), dict.fromkeys(DOMAINS, 1.5) if reward else {}

        monkeypatch.setattr(engine.ActorUpdate, "_grouped", grouped)
        actor.native = lambda data: run("native", 0.)
        actor.split = lambda data: run("split", .001)
        out, obs = actor._grouped(None, [512]*4, "direct")
        assert out == {"name": "native"} and model.counter.item() == step-170
        assert all(torch.equal(rng[0], value) for value in rng)
        torch.testing.assert_close(live, original)
        assert events.count("native") == 1 + int(step == 171)
        assert actor.details["cost_tolerance"] == .025
        if mode == "single_probe":
            assert obs == dict.fromkeys(DOMAINS, 1.5) and set(events) == {"native", "grouped", "serial"}
        else:
            assert obs == {} and set(events) == {"native", "split"}


def test_mismatch_fails_before_optimizer(monkeypatch):
    cpu(monkeypatch)
    actor = primary("dual_probe")
    actor.native = lambda _: actor.shards[0].grad.fill_(1.)
    actor.split = lambda _: actor.shards[0].grad.fill_(.5)
    with pytest.raises(RuntimeError, match="pre-clip gradient mismatch"):
        actor._grouped(None, [512]*4, "direct")
    assert actor.details["optimizer_steps"] == actor.details["scheduler_steps"] == 0
    for repeat in (.036, -.001, float("nan")):
        with pytest.raises(RuntimeError):
            ce.tolerance(repeat)


@pytest.mark.parametrize("mode", ["native", "split"])
def test_ten_update_path_has_no_reference_or_reinforce(monkeypatch, mode):
    cpu(monkeypatch)
    actor = primary(mode)
    calls = []
    setattr(actor, mode, lambda _: calls.append(actor.step))
    for step in range(171, 181):
        actor.step = step
        assert actor._grouped(None, [512]*4, "direct") == (None, {})
    assert calls == list(range(171, 181))


def test_peer_transport_and_weighted_global_loss(upstream):
    a, b = socket.socketpair()
    first, second = torch.arange(3).float(), torch.arange(4).float()
    merged = torch.zeros(7)
    with a, b, ThreadPoolExecutor(1) as pool:
        sent = pool.submit(wire.transfer, a, iter([first, second]), True, 5)
        assert wire.transfer(b, [merged], False, 13) == sent.result() == 28
    torch.testing.assert_close(merged, torch.cat([first, second]))
    result = ce._combine_loss(dict(loss=[.1, .4], metrics={"partial": .4}), .8)
    assert result["loss"] == [1.3] and result["metrics"]["distillation/loss"].aggregate() == 1.3
    assert "partial" not in result["metrics"]
    assert ce._combine_loss({}, 0.) == {}
    with pytest.raises(RuntimeError):
        ce._combine_loss({}, float("nan"))


def test_worker_dispatch(upstream):
    from verl.single_controller.base.decorator import MAGIC_ATTR
    from verl.trainer.ppo.ray_trainer import Role
    runner = NS(role_worker_mapping={Role.ActorRollout: None})
    ce.install_worker(runner, "dual_probe")
    assert getattr(runner.role_worker_mapping[Role.ActorRollout].open_cost_channel, MAGIC_ATTR)["blocking"]
    spec = getattr(ce.peer_class("split").cost_backward, MAGIC_ATTR)
    assert not spec["blocking"]
    assert spec["dispatch_mode"]["collect_fn"](None, list(range(8))) == list(range(8))


def proof(step=171):
    m = dict(step=step, verified=1, optimizer_steps=1, scheduler_steps=1, world_size=8, probe=0,
             preclip_norm=.2, cost_tolerance=.025, cost_native_repeat_relative=.004,
             cost_split_relative=.008, cost_split_seconds=5., cost_native_seconds=8.,
             cost_native_repeat_seconds=7., cost_split_overlap_seconds=3.,
             cost_split_weight_bytes=8, cost_split_grad_bytes=32, bank_bytes_per_node=32,
             cost_packs_peer=11, cost_packs_primary=11, cost_tokens_peer=195,
             cost_tokens_primary=199, **{"prompts_" + d: 512 for d in DOMAINS})
    metrics = {engine.PREFIX + k: [v] for k, v in m.items()}
    rows = [dict(rank=i, step=step, weight_bytes=8, grad_bytes=4,
                 optimizer_steps=0, scheduler_steps=0, cost_packs_peer=11, cost_packs_primary=11,
                 cost_tokens_peer=195, cost_tokens_primary=199,
                 offload=dict(rank=i, threads=1, buffers=6, reserved_gib=.3),
                 timings=dict(load_seconds=.24)) for i in range(8)]
    return metrics, rows


@pytest.mark.parametrize("bad", [{"rank": 1}, {"optimizer_steps": 1}, {"step": 172},
                                  {"weight_bytes": 9}, {"grad_bytes": 8}, {"cost_tokens_peer": 196}])
def test_rejects_peer_divergence(bad):
    metrics, rows = proof()
    rows[0].update(bad)
    with pytest.raises(RuntimeError):
        ce.verify(metrics, 171, "dual_probe", rows)


@pytest.mark.parametrize("bad", [{"cost_native_repeat_relative": .036}, {"cost_split_relative": .03},
                                  {"cost_split_overlap_seconds": 0.}, {"cost_split_seconds": float("nan")},
                                  {"optimizer_steps": 2}, {"influence_math": 0.}])
def test_invalid_receipts_must_not_influence_selection(bad):
    metrics, rows = proof()
    metrics.update({engine.PREFIX + k: v for k, v in bad.items()})
    with pytest.raises(RuntimeError):
        ce.verify(metrics, 171, "dual_probe", rows)


def test_update_dispatches_once_uses_both_groups_without_reward(monkeypatch):
    metrics, rows = proof()
    actor, peer = NS(), NS()
    observed = []
    batch = NS(batch={"attention_mask": torch.ones((BATCH, 2), dtype=torch.long),
                      "token_level_rewards": torch.zeros((BATCH, 1))},
               non_tensor_batch={"data_source": list(DOMAINS) * 512},
               reorder=lambda order: observed.append(("order", order.tolist())))
    trainer = NS(config=NS(mopd=spec("dual", "dual_probe")), global_steps=171,
                 actor_rollout_wg=actor, reward_replica_wg=peer, checkpoint_manager=NS(student_asleep=True),
                 phase_runtime=NS(recorder=NS(event=lambda *a, **kw: None), assert_training_ready=lambda: None))
    actor.open_cost_channel = lambda step, spec: [(step, i) for i in range(8)]
    peer.pair_cost = lambda endpoints, spec: observed.append(("pair", endpoints))

    def backward(data):
        assert data is batch and "influence_reward" not in data.batch
        observed.append(("peer", 171))
        return rows

    def update(data):
        assert data is batch and "influence_reward" not in data.batch
        observed.append(("primary", 171))
        return NS(meta_info={"metrics": metrics})

    actor.update_actor, peer.cost_backward = update, backward
    driver = NS(_update_actor=lambda t, batch: t.actor_rollout_wg.update_actor(batch))
    monkeypatch.setitem(sys.modules, "ray", NS(get=lambda refs, timeout: refs))
    monkeypatch.setitem(sys.modules, "verl.trainer.ppo.ray_trainer", NS(RayPPOTrainer=driver))
    raw = ce.update(trainer, batch, "dual_probe")
    assert sorted(observed[0][1]) == list(range(BATCH))
    assert [key for key, _ in observed] == ["order", "pair", "peer", "primary"]
    assert trainer.actor_rollout_wg is actor
    assert raw["actor/direct/cost_split_seconds"] == 5.
    assert raw["actor/direct/cost_peer_load_seconds"] == .24
    with pytest.raises(RuntimeError, match="reward channel"):
        ce.update(trainer, batch, "dual_probe", rewards=[0.] * BATCH)


def test_cost_fingerprint_covers_shared_loss_and_teacher_inputs():
    batch = {key: torch.ones(2) for key in (
        "input_ids", "position_ids", "response_mask", "di_count", "di_domain", "di_step",
        "teacher_logprobs", "old_log_probs", "loss_mask")}
    def digest():
        return wire.fingerprint(batch, 0, 171, 0, [], [], cost=True)
    expected = digest()
    for key in batch:
        batch[key][0] = 0.
        assert digest() != expected
        batch[key][0] = 1.
