"""CPU checks of the frozen A10 masks, pinned verl loss and signed projections."""
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from direct_verl import engine, h35_math as h35, p01_rollout
from direct_verl.gradients import DOMAINS, reinforce_loss
from direct_verl.p01_grad_math import stratified


def synthetic_draw():
    # Real source counts, synthetic IDs with 20 repeats and nontrivial input order.
    populations = [
        [86, 218, 40], [308, 307, 306], [309], [317, 157],
    ]
    rows = [(d, f"s{d}-{j}", f"id{d}-{j}-{i}")
            for d, splits in enumerate(populations) for j, n in enumerate(splits) for i in range(n)]
    rows[1300:1320] = rows[1320:1340]
    shuffled = [rows[i] for i in torch.randperm(2048, generator=torch.Generator().manual_seed(500)).tolist()]
    codes, sources, ids = map(list, zip(*shuffled))
    return codes, sources, ids, stratified(codes, sources, ids, 53)


def test_preserves_seeded_original_and_nested_splits():
    codes, sources, ids, folds = synthetic_draw()
    leaves = h35.nested_folds(codes, sources, ids, folds)
    assert len(set(zip(ids, leaves))) == 2028
    assert [x // 4 for x in leaves] == folds
    for level in range(3):
        for j in range(2**level):
            parent = [i for i, k in enumerate(leaves) if k >> (3 - level) == j]
            labels = stratified(*[[col[i] for i in parent] for col in (codes, sources, ids)],
                                53 + level * 100 + j)
            assert labels == [(leaves[i] >> (2 - level)) % 2 for i in parent]
    for k, target in enumerate(h35.LEAF_COUNTS):
        assert tuple(sum(leaf == k and code == d for leaf, code in zip(leaves, codes))
                     for d in range(4)) == target


def test_fails_closed_on_changed_membership():
    codes, src, ids, halves = synthetic_draw()
    with pytest.raises(RuntimeError, match="assignment"):
        h35.nested_folds(codes, src, ids, [1 - x for x in halves])
    with pytest.raises(RuntimeError, match="frozen draw"):
        h35.nested_folds(codes, src, list(range(2048)), halves)
    with pytest.raises(RuntimeError, match="frozen draw"):
        h35.nested_folds(codes, ["one"] * len(src), ids, halves)


@pytest.mark.parametrize("enabled", [False, True])
def test_engine_leaf_follows_dp_order(tmp_path, monkeypatch, enabled):
    codes, src, ids, folds = synthetic_draw()
    extra = [dict(source=s, sample_id=uid) for s, uid in zip(src, ids)]
    meta = {"data_source": [DOMAINS[k] for k in codes], "extra_info": extra}
    batch = NS(batch={"attention_mask": torch.ones(2048, 2)}, non_tensor_batch=meta)
    batch.reorder = lambda order: batch.batch.update({k: v[order] for k, v in batch.batch.items()})
    monkeypatch.setenv("DIRECT_P01_CASE", "a10")
    monkeypatch.setenv("DIRECT_P01_DIR", str(tmp_path))
    monkeypatch.setattr(p01_rollout, "attach_rows",
                        lambda b, s: b.batch.update(p01_row=torch.arange(2048)))
    if enabled:
        (tmp_path / "h35.json").write_text("{}")
    engine.prepare_batch(batch, torch.ones(2048), step=11, probe=False)
    idx = batch.batch["p01_row"]
    assert torch.equal(batch.batch["di_fold"], torch.tensor(folds)[idx])
    if enabled:
        expected = torch.tensor(h35.nested_folds(codes, src, ids, folds))
        assert torch.equal(batch.batch["di_h35"], expected[idx])
    else:
        assert "di_h35" not in batch.batch


@pytest.mark.parametrize("mode", h35.ROUNDS[3:])
def test_full_draw_mask_matches_explicit_means(mode):
    codes, sources, ids, folds = synthetic_draw()
    leaves = torch.tensor(h35.nested_folds(codes, sources, ids, folds))
    d = torch.tensor(codes)
    n = torch.tensor(h35.COUNTS)
    sample_h, sample_g = torch.randn(2, 2048, 3, dtype=torch.float64,
                                     generator=torch.Generator().manual_seed(800))
    data = dict(di_domain=d, di_fold=torch.tensor(folds), di_h35=leaves,
                influence_reward=torch.ones(2048))
    h, g = dict(data), dict(data)
    h35.apply_mask(h, mode, n.tolist(), True)
    h35.apply_mask(g, mode, n.tolist(), False)
    assert g["rollout_is_weights"].shape == (2048, 1)
    assert torch.equal(h["influence_reward"], g["rollout_is_weights"][:, 0])
    observed_h = (sample_h * h["influence_reward"][:, None] / (4 * n[d, None])).sum(0)
    observed_g = (sample_g * g["rollout_is_weights"]).sum(0) / 2048
    if "_" in mode:
        size, i = map(int, mode[1:].split("_"))
        pairs = [(2 * i, 1), (2 * i + 1, -1)]
    else:
        size, pairs = 1024, [(int(mode[-1] == "y"), 1)]
    expected_h, expected_g = 0, 0
    for side, sign in pairs:
        for domain in range(4):
            mask = (leaves // (size // 256) == side) & (d == domain)
            expected_h += sign * sample_h[mask].mean(0) / 4
            expected_g += sign * sample_g[mask].mean(0) * n[domain] / 2048
    torch.testing.assert_close(observed_h, expected_h)
    torch.testing.assert_close(observed_g, expected_g)
    assert "rollout_is_weights" not in data and torch.all(data["influence_reward"] == 1)


def test_reject_malformed_mask():
    data = dict(di_domain=torch.tensor([0]), di_h35=torch.tensor([0]), di_fold=torch.tensor([0]))
    for malformed, mode, counts in (
        (data, "r3", h35.COUNTS), (data, "n256_4", h35.COUNTS), (data, "x", [2048]),
        (dict(data, di_h35=torch.tensor([-1])), "y", h35.COUNTS),
        (dict(data, di_fold=torch.tensor([1])), "y", h35.COUNTS),
        (dict(data, rollout_is_weights=torch.ones(1)), "x", h35.COUNTS),
    ):
        with pytest.raises(RuntimeError):
            h35.apply_mask(malformed, mode, counts, False)


def test_native_k1_signed_weights_after_clip_and_detach(monkeypatch):
    """A microbatch with nonzero, negative and zero weights, two DP ranks."""
    local = Path(__file__).resolve().parents[3] / "upstream_verl"
    if local.exists():
        monkeypatch.syspath_prepend(str(local))
    from verl.trainer.distillation.losses import distillation_loss
    from verl.utils import tensordict_utils as tu

    cfg = NS(loss_agg_mode="seq-mean-token-mean", global_batch_info={}, loss_scale_factor=None)
    dist = NS(distillation_loss=NS(loss_mode="k1", use_policy_gradient=True, policy_loss_mode="gpg",
                                   global_batch_info={}, loss_max_clamp=5.0))
    mask = torch.tensor([[1, 1], [1, 0], [1, 1]])
    lp = torch.tensor([-1., -8., 0., -1., -2., 0., -3., -2., 0.], requires_grad=True)
    teacher = torch.tensor([[-21., -1., 0.], [-3., 0., 0.], [-4., -4., 0.]], requires_grad=True)
    weights = torch.tensor([921 / 116, -921 / 115, 0.])

    def fresh():
        return tu.get_tensordict(
            tensor_dict={"responses": torch.zeros(3, 2), "prompts": torch.zeros(3, 1),
                         "attention_mask": torch.ones(3, 3, dtype=torch.long), "response_mask": mask,
                         "old_log_probs": torch.zeros(3, 2), "di_domain": torch.ones(3, dtype=torch.long),
                         "di_h35": torch.arange(3), "di_fold": torch.zeros(3, dtype=torch.long),
                         "influence_reward": torch.tensor([0.5, 1., 1.]), "di_count": torch.full((3,), 921),
                         "teacher_logprobs": torch.nested.nested_tensor_from_jagged(
                             teacher.reshape(9, 1), offsets=torch.arange(0, 10, 3))},
            non_tensor_dict={"dp_size": 2, "global_batch_size": 2048, "batch_num_tokens": 10000},
        )

    g, h = fresh(), fresh()
    h35.apply_mask(g, "r256_0", h35.COUNTS, False)
    h35.apply_mask(h, "r256_0", h35.COUNTS, True)
    grad_loss, _ = distillation_loss(cfg, dist, {"log_probs": lp}, g)
    reward_loss, _ = reinforce_loss(model_output={"log_probs": lp}, data=h)
    grad, teacher_grad = torch.autograd.grad(grad_loss, (lp, teacher), allow_unused=True)
    assert teacher_grad is None
    expected_g = weights[:, None] * torch.tensor([[2.5, -2.5, 0.], [2., 0., 0.], [0., 0., 0.]])
    expected_h = -weights[:, None] * torch.tensor([[0.5, 0.5, 0.], [1., 0., 0.], [0., 0., 0.]])
    torch.testing.assert_close(grad.view(3, 3), expected_g * 2 / 2048)
    torch.testing.assert_close(torch.autograd.grad(reward_loss, lp)[0].view(3, 3), expected_h * 2 / (4 * 921))


def projections():
    rows = {name: dict(influence=1e-6, run="pass1") for name in h35.ROUNDS}
    rows["self"]["comparisons"] = {"natural": {k: dict(relative_l2=0.01) for k in ("h", "g")}}
    for prefix, scale in (("", 1e-6), ("r3", -2e-6)):
        rows[prefix + "x"]["influence"] = -8 * scale
        rows[prefix + "y"].update(influence=-4 * scale, comparisons={prefix + "x": dict(
            reference_influence=-8 * scale, reference_h_current_g=-3 * scale, current_h_reference_g=scale)})
    rows["n1024_0"]["influence"] = -10e-6
    rows["r256_3"]["influence"] = 5e-6
    return rows


def test_measurements_preserve_units_sign_and_pair_order():
    rows = projections()
    assert len(h35.ROUNDS) == len(rows) == 20
    result = h35.assess(rows)
    assert result["halves"]["natural"] == pytest.approx(dict(
        xx=-8e-6, xy=-3e-6, yx=1e-6, yy=-4e-6, same=-6e-6, cross=-1e-6, d=-5e-6))
    assert result["interaction"] == pytest.approx(15e-6)
    assert result["cross_effect"] == pytest.approx(3e-6)
    assert result["groups"]["256"]["r3"]["mean"] == pytest.approx(1e-6)
    assert result["groups"]["1024"]["natural"]["pairs"] == pytest.approx([-5e-6])
    assert result["control"]["absolute_error"] < 1e-20


def test_contrast_gate_and_receipt_isolation():
    rows = projections()
    rows["n1024_0"]["influence"] *= 1.09
    h35.validate_contrast(rows)
    rows["n1024_0"]["influence"] = -11.1e-6
    with pytest.raises(RuntimeError, match="signed contrast mismatch"):
        h35.validate_contrast(rows)
    rows = projections()
    rows["r3y"]["run"] = "pass2"
    with pytest.raises(RuntimeError, match="mixed attempts"):
        h35.assess(rows)
    rows = projections()
    rows["self"]["comparisons"]["natural"]["h"]["relative_l2"] = 0.3
    with pytest.raises(RuntimeError, match="self-replay"):
        h35.assess(rows)
    rows = projections()
    rows["r256_0"]["influence"] = float("nan")
    with pytest.raises(RuntimeError, match="invalid projection"):
        h35.assess(rows)
