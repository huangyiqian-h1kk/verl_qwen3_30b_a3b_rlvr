"""CPU comparison of the pinned policy loss with and without zero-weight entropy."""

from __future__ import annotations

import ast
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

from d3_mopd import patch_no_entropy as patcher


@pytest.fixture
def source(tmp_path):
    if "D3MOPD_UPSTREAM" not in os.environ:
        pytest.skip("D3MOPD_UPSTREAM must point to the unpatched Slime checkout")
    upstream = Path(os.environ["D3MOPD_UPSTREAM"])
    target = tmp_path / patcher.TARGET
    target.parent.mkdir(parents=True)
    shutil.copyfile(upstream / patcher.TARGET, target)
    return upstream, target


def test_pin_replace_and_repeat(source, tmp_path):
    upstream, target = source
    backup = tmp_path / "original"
    os.link(target, backup)
    assert patcher.patch(tmp_path)
    assert backup.read_bytes() == (upstream / patcher.TARGET).read_bytes()
    assert hashlib.sha256(target.read_bytes()).hexdigest() == patcher.PATCHED_SHA256
    assert not patcher.patch(tmp_path)
    # The full upstream module uses 'match' dispatch (Python >= 3.10).
    if sys.version_info >= (3, 10):
        compile(target.read_bytes(), str(target), "exec")
    target.write_bytes(target.read_bytes() + b"\n")
    with pytest.raises(RuntimeError, match="Unexpected"):
        patcher.patch(tmp_path)
    target.unlink()
    target.symlink_to(backup)
    with pytest.raises(RuntimeError, match="symlink"):
        patcher.patch(tmp_path)


def test_patch_cli(source, tmp_path):
    for status in ("installed", "already installed"):
        result = subprocess.run([sys.executable, "-B", "-m", "d3_mopd.patch_no_entropy", str(tmp_path)],
                                cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, check=True)
        assert result.stdout.strip() == f"{status} {patcher.TARGET} {patcher.PATCHED_SHA256}"


def _extract(path, scope, names):
    # Retain Slime's real tensor operations and autograd logic. Skip imports
    # of Megatron and the unrelated Python 3.10 loss dispatcher for CPU CI.
    src = path.read_text().split("def loss_function(")[0]
    names = set(names.split())
    body = [stmt for stmt in ast.parse(src).body
            if isinstance(stmt, (ast.FunctionDef, ast.ClassDef)) and stmt.name in names]
    assert {stmt.name for stmt in body} == names
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), scope)


def _loss_code(upstream, policy):
    torch = pytest.importorskip("torch")

    def compute_log_probs(logits, tokens, group):
        # CPU equivalent of the fused vocab-parallel kernel for a single rank.
        return logits.log_softmax(dim=-1).gather(1, tokens[:, None])

    class EagerTorch:
        @staticmethod
        def compile(**kwargs):
            return lambda f: f

        def __getattr__(self, name):
            return getattr(torch, name)

    scope = dict(torch=EagerTorch(), compute_log_probs=compute_log_probs,
                 dist=NS(all_reduce=lambda *a, **kw: None, ReduceOp=NS(MAX=1)),
                 mpu=NS(get_context_parallel_world_size=lambda: 1, get_tensor_model_parallel_group=lambda: None))
    if sys.version_info < (3, 10):
        def compat_zip(*seqs, strict=False):
            if strict:
                assert len({len(s) for s in seqs}) == 1
            return zip(*seqs)
        scope["zip"] = compat_zip
    _extract(upstream / "slime/utils/ppo_utils.py", scope,
             "compute_cispo_loss calculate_log_probs_and_entropy _VocabParallelEntropy compute_entropy_from_logits")
    _extract(upstream / "slime/backends/megatron_utils/cp_utils.py", scope,
             "get_sum_of_sample_mean reduce_train_step_metrics")
    _extract(policy, scope, "_build_shifted_tokens _extract_per_sample get_log_probs_and_entropy "
             "vanilla_tis_function policy_loss_function")
    return scope


def _step(scope, coefficient):
    import torch

    args = NS(advantage_estimator="cispo", eps_clip=0.2, eps_clip_high=0.2, use_opsm=False,
              use_rollout_logprobs=False, get_mismatch_metrics=False, use_tis=True,
              custom_tis_function_path=None, tis_clip_low=0, tis_clip=2, use_kl_loss=False,
              calculate_per_token_loss=False, qkv_format="thd", allgather_cp=False,
              log_probs_chunk_size=64, entropy_coef=coefficient)
    # Two packed samples, unequal response lengths, two logits chunks and
    # an off-policy ratio over the TIS clipping threshold.
    logits = torch.randn((1, 69, 11), generator=torch.Generator().manual_seed(123), requires_grad=True)
    batch = dict(advantages=[torch.tensor([0.7, -0.4]), torch.tensor([-0.1, 0.3, 0.5])],
                 log_probs=[torch.tensor([-1., -2.]), torch.tensor([-3., -5., -1.])],
                 rollout_log_probs=[torch.tensor([-2., -2.]), torch.tensor([-4., -4., -3.])],
                 unconcat_tokens=[torch.arange(34) % 11, torch.arange(35) % 11],
                 response_lengths=[2, 3], total_lengths=[34, 35],
                 loss_masks=[torch.ones(2), torch.ones(3)], rollout_mask_sums=torch.tensor([2, 3]))
    reducer = scope["get_sum_of_sample_mean"](batch["total_lengths"], batch["response_lengths"],
                                              batch["loss_masks"], batch["rollout_mask_sums"])
    retained = []

    def pack(t):
        if t.ndim == 2 and t.size(1) == logits.size(2) and t.is_floating_point():
            retained.append(t.numel())
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss, metrics = scope["policy_loss_function"](args, batch, logits, reducer)
    loss.backward()
    assert logits.grad.isfinite().all() and logits.grad.abs().sum() > 0
    # Upstream logging builds names from the returned keys. Test the real
    # reducer with an absent entropy metric, including CISPO/TIS diagnostics.
    packet = {"keys": list(metrics), "values": torch.tensor([0, *metrics.values()])}
    logs = scope["reduce_train_step_metrics"]([packet], calculate_per_token_loss=False,
                                              step_global_batch_size=2, cp_size=1, dp_with_cp_group=None)
    assert logs["tis_clipfrac"] > 0 and logs["pg_clipfrac"] > 0
    return loss.item(), logits.grad, logs, sum(retained)


@pytest.mark.parametrize("coefficient", [0.0, 0.03])
def test_packed_cispo_gradients_metrics_and_saved_tensors(source, tmp_path, coefficient):
    upstream, target = source
    assert patcher.patch(tmp_path)
    original = _loss_code(upstream, upstream / patcher.TARGET)
    optimized = _loss_code(upstream, target)
    loss, grad, logs, retained = _step(original, coefficient)
    if coefficient == 0.0:
        def forbidden_entropy(*args, **kwargs):
            pytest.fail("zero-coefficient entropy path executed")
        optimized["compute_entropy_from_logits"] = forbidden_entropy
        assert logs.pop("entropy_loss") > 0
    out, new_grad, new_logs, new_retained = _step(optimized, coefficient)
    assert out == loss and new_grad.equal(grad)
    assert new_logs == logs
    # Each chunk originally saves its cloned logits and softmax. Across
    # both chunks those tensors occupy exactly two full packed matrices.
    assert retained - new_retained == (2 * 69 * 11 if coefficient == 0.0 else 0)
