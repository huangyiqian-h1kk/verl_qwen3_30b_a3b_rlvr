"""CPU invariants of the isolated eight-round Direct worker."""
from types import SimpleNamespace as NS
from contextlib import nullcontext

import pytest
import torch
from torch import nn

from d4_teachers.common import digest, file_sha, write
from direct_verl import engine, scale_engine, scale_reward, p01_grad as worker, p01_grad_math as p
from direct_verl.gradients import DOMAINS, Shard, reward_objective


class Config(dict):
    __getattr__ = dict.__getitem__


@pytest.mark.parametrize("case", ["a10", "a55", "b50"])
def test_isolated_step_only(monkeypatch, tmp_path, case):
    start = int(case[1:])
    c = Config(
        direct_arm=case[0],
        scale_nodes=2,
        optimized_dual=True,
        fast_validation=True,
        dual_training=True,
        segment_start=start,
        segment_limit=start + 1,
    )
    monkeypatch.setenv("DIRECT_P01_CASE", case)
    monkeypatch.delenv("DIRECT_P01_DIR", raising=False)
    assert not scale_engine.p01_active(start + 1)
    with pytest.raises(RuntimeError):
        scale_reward._schedule(c)
    monkeypatch.setenv("DIRECT_P01_DIR", str(tmp_path.resolve()))
    assert scale_engine.p01_active(start + 1)
    assert worker.directory(start + 1) == tmp_path.resolve() / "grad"
    assert not scale_engine.p01_active(start + 2)
    assert scale_reward._schedule(c) == ("optimized_" + case[0], start, start + 1)
    with pytest.raises(RuntimeError):
        scale_reward._schedule(Config(c, segment_limit=200))
    with pytest.raises(RuntimeError):
        scale_reward._schedule(Config(c, direct_arm="b" if case[0] == "a" else "a"))


@pytest.mark.parametrize("counts", [(344, 921, 309, 474), (348, 618, 511, 571), (309, 392, 1051, 296)])
def test_stratified_full_scale_balanced_and_grouped(counts):
    codes = [d for d, n in enumerate(counts) for _ in range(n)]
    ids = [str(i) for i in range(2048)]
    ids[1] = ids[0]
    sources = ["secondary" if i < 151 else DOMAINS[d] for i, d in enumerate(codes)]
    for seed in range(15):
        folds = p.stratified(codes, sources, ids, seed)
        assert folds[0] == folds[1] and sum(folds) == 1024
        for key in set(sources):
            assert abs(sum(1 - 2 * f for s, f in zip(sources, folds) if s == key)) <= 1
        for d in range(4):
            assert abs(sum(1 - 2 * f for k, f in zip(codes, folds) if k == d)) <= 1


def test_prompt_identity_and_pairing():
    with pytest.raises(RuntimeError, match="ambiguous"):
        p.stratified([0, 1], ["s", "s"], [1, 1], 11)
    with pytest.raises(RuntimeError, match="unable"):
        p.stratified([0, 1], ["s", "s"], [1, 2], 11)


@pytest.mark.parametrize("which", [0, 1])
def test_half_keeps_shape_and_normalizations(which):
    ids = torch.tensor([0] * 3 + [1] * 3 + [2] * 2 + [3] * 2)
    folds = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 1, 0])
    chosen = folds == which
    n = torch.bincount(ids)
    k = torch.bincount(ids[chosen])
    rewards = torch.arange(10) / 10
    mask = torch.tensor([[True, False], [True, True]] * 5)
    logp = torch.arange(20).view(10, 2).float()
    h = dict(di_domain=ids, di_fold=folds, influence_reward=rewards, response_mask=mask)
    g = dict(h)
    p.apply_fold(h, which, n.tolist(), k.tolist(), True)
    p.apply_fold(g, which, n.tolist(), k.tolist(), False)
    assert h["response_mask"] is g["response_mask"] is mask
    assert g["rollout_is_weights"].shape == (10, 1)
    observed_h = reward_objective(logp, mask, h["influence_reward"], n[ids], 1)
    expect_h = reward_objective(logp[chosen], mask[chosen], rewards[chosen], k[ids[chosen]], 1)
    torch.testing.assert_close(observed_h, expect_h)
    per_row = (mask * logp).sum(-1) / mask.sum(-1)
    observed_g = (g["rollout_is_weights"] * mask * logp).sum(-1).div(mask.sum(-1)).mean()
    expect_g = sum((n[i] / 10) * per_row[chosen & (ids == i)].mean() for i in range(4))
    torch.testing.assert_close(observed_g, expect_g)
    with pytest.raises(RuntimeError, match="replace"):
        p.apply_fold(g, which, n.tolist(), k.tolist(), False)


def shard(tensor, unique=True, expert=False):
    tensor.main_grad = torch.ones_like(tensor)
    return Shard(tensor, tensor, 0, tensor.numel(), unique, expert, None, {})


def test_projection_and_layer_attribution():
    chunk = nn.Module()
    layer = nn.Module()
    layer.layer_number = 25
    layer.self_attention = nn.Linear(2, 1, bias=False)
    layer.router = nn.Linear(2, 1, bias=False)
    layer.expert = nn.Linear(2, 1, bias=False)
    chunk.layers = nn.ModuleList([layer])
    chunk.output_layer = nn.Linear(2, 1, bias=False)
    shards = [
        shard(layer.self_attention.weight),
        shard(layer.router.weight),
        shard(layer.expert.weight, expert=True),
        shard(chunk.output_layer.weight, unique=False),
    ]
    index = p.layer_index(NS(module=[chunk]), shards)
    a, b = torch.arange(8).float(), torch.arange(8).float() * 2 - 1
    h, g = a - 1, b + 3
    for i, s in enumerate(shards):
        s.grad.copy_(g[2 * i : 2 * i + 2])
    row = p.project(shards, h, index, 0.1, {"orig": (a, b)}, full=False)
    assert row["influence"] == pytest.approx(torch.dot(h[:6], g[:6]).item() * 0.1)
    cp = row["comparisons"]["orig"]
    assert cp["reference_h_current_g"] == pytest.approx(torch.dot(a[:6], g[:6]).item() * 0.1)
    assert cp["current_h_reference_g"] == pytest.approx(torch.dot(h[:6], b[:6]).item() * 0.1)
    assert cp["h"]["relative_l2"] == pytest.approx(float(torch.norm(h[:6] - a[:6]) / torch.norm(a[:6])))
    assert cp["g"]["cosine"] == pytest.approx(float(torch.cosine_similarity(g[:6], b[:6], dim=0)))
    assert set(row["layers"]["25"]) == {"attention", "router", "experts"}
    assert row["layers"]["outside"] == {}
    assert sum(x["influence"] for x in row["layers"]["25"].values()) == pytest.approx(row["influence"])
    with pytest.raises(RuntimeError, match="every unique"):
        p.project(shards, h, index, 0.1, {}, full=True)


def test_actual_optimizer_projection():
    param = nn.Parameter(torch.tensor([0.125, -0.25, 0.125]))
    optimizer = torch.optim.AdamW([param], lr=1e-3, weight_decay=0.02)
    for i in range(10):
        param.grad = torch.tensor([0.03, -0.1, 0.05])
        optimizer.step()
    shard_ = Shard(param, param, 0, 3, True, False, optimizer, optimizer.param_groups[0])
    param.main_grad = torch.tensor([-1.0, 2.0, 0.5])
    h = torch.tensor([1.0, 3.0, -0.5])
    before = param.detach().clone()
    projection = p.AdamProjection([shard_], h, param.main_grad.norm().item(), 11)
    param.grad = param.main_grad.clone()
    torch.nn.utils.clip_grad_norm_([param], max_norm=1.0)
    optimizer.step()
    got = projection.measure()
    assert got["actual"] == pytest.approx(torch.dot(before - param.detach(), h).item(), abs=1e-9)
    assert got["clipped"] == pytest.approx(0.001 * torch.dot(param.grad, h).item())
    assert got["actual_minus_zero"] == got["actual"] - got["zero_gradient"]
    assert abs(got["predicted"] - got["actual"]) < 1.0e-6
    optimizer.state[param]["exp_avg"].add_(1.0)
    with pytest.raises(RuntimeError, match="first_moment"):
        projection.measure()


def test_paired_round_gate_references():
    rounds = {k: dict(influence=i, comparisons={}) for i, k in enumerate(worker.ROUNDS)}
    for key, refs in worker.REFS.items():
        for ref in refs:
            rounds[key]["comparisons"][ref] = dict(
                g=dict(relative_l2=0.01),
                h=dict(relative_l2=0.02),
                reference_influence=-3,
                reference_h_current_g=2,
                current_h_reference_g=4,
            )
    got = p.assess(rounds)
    assert got["packing"] == dict(aa=-3, ab=2, ba=4, bb=1)
    assert got["same_half"] == 1.5 and got["cross_half"] == 3.0
    rounds["self"]["comparisons"]["natural"]["g"]["relative_l2"] = 0.3
    with pytest.raises(RuntimeError, match="self-replay"):
        p.assess(rounds)


def test_resume_validates_quorum_and_integrity(tmp_path):
    def commit(mode, run):
        paths = worker._trace_files(mode)
        for name in paths:
            write(tmp_path / name, {"status": "PASS"})
        record = dict(
            binding="id",
            run=run,
            status="PASS",
            mode=mode,
            routes={name: file_sha(tmp_path / name) for name in paths},
        )
        write(tmp_path / f"{mode}.json", dict(record, checksum=digest(record)))

    commit("mixed", 1)
    commit("x", 1)
    commit("y", 2)
    assert set(worker._resume(tmp_path, "id")) == {"mixed"}
    commit("x", 2)
    assert set(worker._resume(tmp_path, "id")) == {"mixed", "x", "y"}
    with pytest.raises(RuntimeError, match="changed"):
        worker._resume(tmp_path, "other")
    write(tmp_path / "x_g_0.json", {"status": "FAIL"})
    with pytest.raises(RuntimeError, match="evidence"):
        worker._resume(tmp_path, "id")


def test_native_fold_gradients_and_packing(monkeypatch):
    """Exercise actual K1/GPG loss, macro REINFORCE, packing and merging on tiny data."""
    from pathlib import Path

    local = Path(__file__).resolve().parents[3] / "upstream_verl"
    if local.exists():
        monkeypatch.syspath_prepend(str(local))
    from verl.trainer.distillation.losses import distillation_loss
    from verl.utils import tensordict_utils as tu
    from direct_verl.gradients import reinforce_loss

    counts = [5, 7, 9, 11]
    n = sum(counts)
    labels = torch.repeat_interleave(torch.arange(4), torch.tensor(counts))
    mask = torch.arange(3) < (1 + torch.arange(n) % 3)[:, None]
    teacher = torch.arange(n * 5, dtype=torch.float32).view(n, 5).remainder(16).neg()
    theta = nn.Parameter(torch.tensor([-0.2, 0.7, 0.02, -0.9]))
    x = torch.randn((n, 5, 4), generator=torch.Generator().manual_seed(99))
    fold = torch.arange(n) % 2
    batch = tu.get_tensordict(
        tensor_dict={
            "teacher_logprobs": teacher.reshape(-1, 5, 1),
            "attention_mask": torch.ones(n, 5, dtype=torch.long),
            "prompts": torch.zeros(n, 2),
            "responses": torch.zeros(n, 3),
            "response_mask": mask,
            "di_fold": fold,
            "di_domain": labels,
            "di_count": torch.tensor(counts)[labels],
            "old_log_probs": torch.full((n, 3), -1.0),
            "influence_reward": torch.linspace(0.1, 1.0, n),
            "x": x,
        },
        non_tensor_dict={"dp_size": 1, "global_batch_size": n, "batch_num_tokens": int(mask.sum())},
    )
    cfg = NS(global_batch_info={}, loss_agg_mode="seq-mean-token-mean", loss_scale_factor=None)
    dcfg = NS(
        distillation_loss=NS(
            loss_mode="k1",
            use_policy_gradient=True,
            policy_loss_mode="gpg",
            global_batch_info={},
            loss_max_clamp=5.0,
        )
    )

    def backward(selected, fn):
        theta.main_grad = torch.zeros_like(theta)
        losses = []
        for ids in torch.arange(len(selected)).split(3):
            mb = tu.index_select_tensor_dict(selected, ids)
            mb["teacher_logprobs"] = torch.nested.as_nested_tensor(
                list(mb["teacher_logprobs"].unbind()), layout=torch.jagged
            )
            lp = -(mb["x"] @ theta).square()
            values = torch.nested.nested_tensor_from_jagged(
                lp.flatten(), offsets=torch.arange(0, lp.numel() + 1, 5)
            )
            loss, _ = fn(model_output={"log_probs": values}, data=mb)
            losses.append(loss.item())
            theta.main_grad += torch.autograd.grad(loss, theta)[0]
        return dict(loss=losses, metrics={})

    session = worker.Session.__new__(worker.Session)
    session.counts = counts
    session.folds = [torch.bincount(labels[fold == i]).tolist() for i in (0, 1)]
    session.meter = NS(pp=1, tp=0, capture=lambda _: nullcontext())
    session.u = NS(
        shards=[shard(theta)],
        clock=NS(phase=lambda _: nullcontext()),
        loss=lambda **kw: distillation_loss(cfg, dcfg, **kw),
        _backward=backward,
    )
    lp = -(x @ theta).square()[:, 1:4]
    seq = -(lp * (teacher[:, 1:4] - lp).detach().clamp(-5, 5) * mask).sum(-1) / mask.sum(-1)
    reward = -(lp * mask).sum(-1) * batch["influence_reward"]
    for mode in worker.ROUNDS:
        session.side = "g"
        session.losses = {}
        out, saved = worker._student_pass(session, batch, mode)
        if saved:
            scale_reward.merge(session.u.shards, counts, 1e-6, saved, torch.ones_like(theta))
        assert bool(out["loss"]) == (mode == "repeat")
        chosen = (fold == int(mode == "y")) if mode in ("x", "y") else torch.ones(n, dtype=torch.bool)
        g = sum(counts[i] / n * seq[chosen & (labels == i)].mean() for i in range(4))
        torch.testing.assert_close(theta.main_grad, torch.autograd.grad(g, theta, retain_graph=True)[0])
        assert sum(session.losses.values()) == pytest.approx(g.item(), abs=1e-5)
        session.side = "h"
        actual = torch.zeros_like(theta)
        for i in range(4):
            backward(session.subset(batch, i, mode), reinforce_loss)
            actual += theta.main_grad
        h = sum(reward[chosen & (labels == i)].mean() for i in range(4)) / 4
        torch.testing.assert_close(actual, torch.autograd.grad(h, theta, retain_graph=True)[0])
        assert "rollout_is_weights" not in batch


def test_loss_ownership_and_durability(tmp_path):
    for side in ("h", "g"):
        for rank in range(8):
            tp, dp, pp = rank % 2, rank // 2 % 2, rank // 4
            record = dict(
                mode="natural",
                status="PASS",
                side=side,
                tp=tp,
                dp=dp,
                pp=pp,
                loss={name: dp + 1 for name in DOMAINS} if pp == 1 and tp == 0 else {},
            )
            write(tmp_path / f"natural_{side}_{rank}.json", record)
    assert worker._losses(tmp_path, "natural") == {
        side: {name: 1.5 for name in DOMAINS} for side in ("h", "g")
    }


@pytest.mark.parametrize("mode", ["natural", "self", "x"])
def test_p01_reference_placement_preserves_fp32_and_gradient(mode, monkeypatch):
    s = shard(torch.tensor([9., 8., 7.]))
    h = torch.tensor([1.125, 2.25, -0.000017])
    s.grad.copy_(torch.tensor([1.025, -4.21, 0.000123]))
    saved_g = s.grad.clone()
    calls = []
    monkeypatch.setattr(worker.dist, "get_rank", lambda: 1)
    monkeypatch.setattr(engine, "_reference_guard", lambda x, peak: calls.append((id(x), peak)) or 9.75)
    clock = NS(stats={"p01_natural_" + d: [1., n] for d,n in zip(DOMAINS, [41.,58.,43.,52.])})
    u = NS(shards=[s], clock=clock, details={})
    x, y = worker._reference_pair(u, mode, h)
    s.grad.zero_()
    assert torch.equal(y, saved_g) and torch.equal(x, h)
    assert x.dtype == y.dtype == torch.float32
    if mode == "natural":
        assert x.data_ptr() != h.data_ptr() and calls == [(id(h), 58.)]
        assert u.details == dict(p01_reference_margin_gib=9.75, p01_host_banks=4)
    else:
        assert x is h and not calls


def test_p01_reference_rejects_insufficient_device_room(monkeypatch):
    def guard(*args):
        raise RuntimeError("insufficient GPU space")
    monkeypatch.setattr(engine, "_reference_guard", guard)
    clock = NS(stats={"p01_natural_" + d: [1., 70.] for d in DOMAINS})
    with pytest.raises(RuntimeError, match="insufficient GPU space"):
        worker._reference_pair(NS(clock=clock), "natural", torch.zeros(1))


def test_p01_host_reference_lifetime():
    # Grouped snapshots are dropped before saving the self pair, and the
    # X/Y sum is dropped before receiving h. Both comparison pairs are
    # freed immediately after they are used.
    refs = set()
    high = 0
    for mode in worker.ROUNDS:
        host = len(refs) * 2
        working = 4 if mode in ("natural", "self", "r3", "repeat") else 1
        high = max(high, host + working)
        if mode in ("self", "x"):
            refs.add(mode)
        if mode in ("fixed", "y"):
            refs.remove("self" if mode == "fixed" else "x")
    assert not refs and high == 4
