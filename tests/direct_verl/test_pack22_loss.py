"""CPU replay of the token probe with pinned verl and independently shifted labels."""
import json
import os
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest
import torch

from direct_verl.pack22_loss import CoefficientBank


@pytest.fixture
def example(monkeypatch):
    local = Path(os.environ.get("D4_MOPD_VERL_SRC", Path(__file__).resolve().parents[3] / "upstream_verl"))
    if local.exists():
        monkeypatch.syspath_prepend(str(local))
    from verl.trainer.distillation.losses import distillation_loss
    from verl.utils import tensordict_utils as tu
    from verl.workers.utils.padding import left_right_2_no_padding

    config = Obj(global_batch_info={}, loss_agg_mode="seq-mean-token-mean", loss_scale_factor=None)
    dc = Obj(distillation_loss=Obj(loss_mode="k1", use_policy_gradient=True, policy_loss_mode="gpg",
                                 global_batch_info={}, loss_max_clamp=5.0))

    def native(*, model_output, data, dp_group):
        return distillation_loss(config, dc, model_output, data)

    n = 8
    prompt = torch.arange(3) >= torch.arange(n)[:, None] % 3
    answer = torch.arange(6) < (torch.arange(n)[:, None] % 6 + 1)
    active = answer & (torch.arange(6) != 2)
    mask = torch.cat((prompt, answer), 1)
    ids = torch.arange(n * 9).reshape(n, -1)
    domain = torch.arange(n) % 4
    teacher = -torch.ones_like(ids, dtype=torch.float32) * 10.
    a = teacher + torch.arange(n * 9).reshape_as(ids) % 18 - 9
    batch = tu.get_tensordict(tensor_dict={
        "p01_row": torch.arange(n), "di_domain": domain, "input_ids": ids, "position_ids": mask.cumsum(-1) - 1,
        "prompts": ids[:, :3], "responses": ids[:, 3:], "attention_mask": mask.int(), "response_mask": active,
        "teacher_logprobs": teacher[..., None], "teacher_ids": ids[..., None], "old_log_probs": a[:, 2:8],
    }, non_tensor_dict={"global_batch_size": n * 2, "dp_size": 2, "batch_num_tokens": int(active.sum())})
    batch = left_right_2_no_padding(batch)
    mixed = [[0, 4, 1, 3], [2, 7, 5], [6]]
    grouped = [[3, 7], [0, 4], [2, 6], [1, 5]]

    def evaluate(fn, score, groups):
        score = score.detach().requires_grad_()
        loss = 0.
        for ix in groups:
            part = tu.index_select_tensor_dict(batch, ix)
            valid = mask[ix]
            values = score[ix][valid]
            output = torch.nested.nested_tensor_from_jagged(values, offsets=part["input_ids"].offsets())
            loss = loss + fn(model_output={"log_probs": output}, data=part, dp_group=None)[0]
        return loss.item(), torch.autograd.grad(loss, score)[0]

    def oracle(score, source, code=None):
        score = score.detach().requires_grad_()
        c = (source - teacher).clamp(-5, 5)[:, 2:8]
        seq = (c * score[:, 2:8] * active).sum(-1) / active.sum(-1)
        loss = (seq if code is None else seq * (domain == code)).mean()
        return loss.item(), torch.autograd.grad(loss, score)[0]

    return Obj(native=native, a=a, b=teacher*2 - a, mixed=mixed, grouped=grouped,
               evaluate=evaluate, oracle=oracle, active=active, batch=batch)


def test_crossed_freeze_gradient_and_fingerprint(example):
    x, bank = example, CoefficientBank()
    for mode in ("natural", "mixed", "repeat", "coef", "fixed", "both", "self"):
        grouped = mode in ("natural", "repeat", "self")
        frozen = mode in ("self", "coef", "both")
        score = x.a if grouped else x.b
        actual = x.evaluate(bank.wrap(x.native, mode), score, x.grouped if grouped else x.mixed)
        expected = x.oracle(score, x.a if frozen else score)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-6)
        report = bank.report(mode)
        json.dumps(report, allow_nan=False)
        assert report["rows"] == 8 and report["tokens"] == x.active.sum().item()
        assert report["frozen"] == frozen
        assert report["applied_sha256"] == report["reference_sha256" if frozen else "live_sha256"]
        assert (report["live_sha256"] == report["reference_sha256"]) == grouped
        assert all(d["rows"] == 2 for d in report["by_domain"].values())
        delta = (score - x.a)[:, 2:8][x.active].abs()
        assert report["sign_flip_count"] == delta.count_nonzero().item()
        assert report["coefficient_relative_l2"] == (0. if grouped else 2.)


def test_non_output_stage():
    bank = CoefficientBank()
    for mode in ("natural", "mixed", "both"):
        bank.wrap(None, mode)
        assert bank.report(mode) == {}


def test_different_wrap_per_domain(example):
    x, bank = example, CoefficientBank()
    for mode in ("natural", "self"):
        for group in x.grouped:
            x.evaluate(bank.wrap(x.native, mode), x.a, [group])
        assert bank.report(mode)["rows"] == 8


@pytest.mark.parametrize("problem", ("truncated", "duplicate", "invalid_domain", "wrong_position", "wrong_row"))
def test_missing_or_misaligned_coefficients_rejected(example, problem):
    x, bank = example, CoefficientBank()
    x.evaluate(bank.wrap(x.native, "natural"), x.a, x.grouped)
    bank.report("natural")
    groups = x.mixed
    if problem == "truncated":
        groups = groups[1:]
    elif problem == "duplicate":
        groups = groups + [groups[0]]
    elif problem == "invalid_domain":
        x.batch["di_domain"][0] = 3
    elif problem == "wrong_position":
        x.batch["response_mask"][3, 2:4] = torch.tensor([True, False])
    else:
        x.batch["p01_row"][[0, 4]] = torch.tensor([4, 0])
    with pytest.raises(RuntimeError, match="K1"):
        x.evaluate(bank.wrap(x.native, "both"), x.b, groups)
        bank.report("both")
