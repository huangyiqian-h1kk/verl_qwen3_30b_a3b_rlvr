"""Exercise the pinned verl TensorDict, K1/GPG and actor-facing Direct code on CPU."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest
import torch

from direct_verl.engine import ActorUpdate, _append_output
from direct_verl.gradients import DOMAINS, Shard


@pytest.fixture
def verl_native(monkeypatch):
    local = Path(__file__).resolve().parents[3] / "upstream_verl"
    if local.exists():
        monkeypatch.syspath_prepend(str(local))
    import verl
    return verl


def test_metric_combine_preserves_native_aggregation(verl_native):
    from verl.utils.metric import Metric, AggregationType
    from verl.utils.py_functional import append_to_dict

    target = dict(metrics={}, loss=[])
    for d in range(4):
        group = {}
        for value in (d, d + 1):
            append_to_dict(group, {"distillation/loss": Metric(AggregationType.SUM, value)})
        _append_output(target, dict(loss=[d], metrics=group))
    assert target["metrics"]["distillation/loss"].aggregate() == 16


def test_same_actor_batch_exact_direct_pass(verl_native):
    from verl.trainer.distillation.losses import distillation_loss
    from verl.utils import tensordict_utils as tu
    from verl.workers.utils.padding import no_padding_2_padding

    counts = [5, 7, 9, 11]
    n = sum(counts)
    labels = torch.repeat_interleave(torch.arange(4), torch.tensor(counts))
    mask = torch.arange(3) < (1 + torch.arange(n) % 3)[:, None]
    teacher = torch.arange(n * 5, dtype=torch.float32).view(n, 5).remainder(16).neg()
    theta = torch.nn.Parameter(torch.tensor([-.2, .7, .02, -.9]))
    x = torch.randn((n, 5, 4), generator=torch.Generator().manual_seed(99))
    # Preserve the native shifted next-token alignment and score mask.
    batch = tu.get_tensordict(tensor_dict={
        "teacher_logprobs": teacher.reshape(-1, 5, 1),
        "attention_mask": torch.ones(n, 5, dtype=torch.long), "prompts": torch.zeros(n, 2),
        "responses": torch.zeros(n, 3), "response_mask": mask,
        "di_domain": labels, "di_count": torch.tensor(counts)[labels],
        "old_log_probs": torch.full((n, 3), -1.0),
        "influence_reward": torch.linspace(.1, 1., n), "x": x,
    }, non_tensor_dict={"dp_size": 1, "global_batch_size": n, "batch_num_tokens": int(mask.sum())})
    cfg = Obj(global_batch_info={}, loss_agg_mode="seq-mean-token-mean", loss_scale_factor=None)
    dcfg = Obj(distillation_loss=Obj(loss_mode="k1", use_policy_gradient=True, policy_loss_mode="gpg",
                                    global_batch_info={}, loss_max_clamp=5.0))

    def native(*, model_output, data, dp_group=None):
        return distillation_loss(cfg, dcfg, model_output, data)

    # Only replace distributed engine execution. Use the real selected rows,
    # reward objective and split/merge code, including multiple microbatches.
    seen = []

    def backward(selected, fn):
        theta.main_grad = torch.zeros_like(theta)
        seen.append((len(selected), selected["di_domain"].unique().tolist()))
        for ids in torch.arange(len(selected)).split(3):
            mb = tu.index_select_tensor_dict(selected, ids)
            mb["teacher_logprobs"] = torch.nested.as_nested_tensor(
                list(mb["teacher_logprobs"].unbind()), layout=torch.jagged)
            lp = -(mb["x"] @ theta).square()
            values = torch.nested.nested_tensor_from_jagged(
                lp.flatten(), offsets=torch.arange(0, lp.numel() + 1, 5))
            output = {"log_probs": values}
            torch.testing.assert_close(no_padding_2_padding(values, mb), lp[:, 1:4])
            loss, _ = fn(model_output=output, data=mb)
            theta.main_grad += torch.autograd.grad(loss, theta)[0]
        return dict(loss=[], metrics={})

    actor = ActorUpdate.__new__(ActorUpdate)
    actor.shards = [Shard(theta, theta, 0, 4, True, False, None, {})]
    actor.clock = Obj(phase=lambda _: nullcontext())
    actor.lr, actor.loss, actor.details = 1e-6, native, {}
    actor.tracker = Obj(get_states=lambda: {}, set_states=lambda _: None)
    actor._backward = backward
    _, influence = actor._grouped(batch, counts, "direct")
    assert seen == [(count, [i]) for i, count in enumerate(counts)] * 2
    lp = -(x @ theta).square()[:, 1:4]
    masked_adv = (teacher[:, 1:4] - lp).detach().clamp(-5, 5) * mask
    seq = -(lp * masked_adv).sum(-1) / mask.sum(-1)
    expected = torch.autograd.grad(seq.mean(), theta, retain_graph=True)[0]
    torch.testing.assert_close(theta.main_grad, expected)
    reward_terms = -(lp * mask).sum(-1) * batch["influence_reward"]
    h = torch.autograd.grad(torch.stack([t.mean() for t in reward_terms.split(counts)]).mean(),
                            theta, retain_graph=True)[0]
    for domain, segment in zip(DOMAINS, seq.split(counts), strict=True):
        gc = torch.autograd.grad(segment.mean(), theta, retain_graph=True)[0]
        assert influence[domain] == pytest.approx(1e-6 * torch.dot(h, gc).item(), rel=1e-5)
