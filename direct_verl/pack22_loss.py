"""A10 training-side K1 intervention. One CPU bank per output-stage rank.

The cache row follows the prompt through DP balancing and unpadding. Match by
that row *and valid response positions*, never by the current microbatch order.
All statistics/fingerprints are local; sum only one TP replica per DP shard.
"""
from __future__ import annotations

import hashlib
import math
import struct
from typing import NamedTuple
from types import SimpleNamespace

import torch

from .gradients import BATCH, DOMAINS, require

FROZEN = frozenset(("self", "coef", "both"))
LIVE = frozenset(("natural", "repeat", "mixed", "fixed"))


class _Row(NamedTuple):
    domain: int
    positions: torch.Tensor
    teacher: torch.Tensor
    coefficient: torch.Tensor


def _frozen_loss(data, logp, mask, coefficient):
    """Same pinned verl GPG, same DP/global batch denominator, live Jacobian."""
    from verl.trainer.ppo.core_algos import compute_policy_loss_gpg

    info = {key: data[key] for key in ("global_batch_size", "dp_size", "batch_num_tokens")}
    old = data["old_log_probs"]
    return compute_policy_loss_gpg(
        old_log_prob=old.to_padded_tensor(0.) if old.is_nested else old,
        log_prob=logp, advantages=-coefficient.detach(), response_mask=mask,
        loss_agg_mode="seq-mean-token-mean", config=SimpleNamespace(global_batch_info=info),
        rollout_is_weights=data.get("rollout_is_weights", None),
    )


def _fingerprint(row, entry):
    h = hashlib.sha256(struct.pack("<qqq", row, entry.domain, entry.positions.numel()))
    for x in (entry.positions, entry.teacher, entry.coefficient):
        h.update(str(x.dtype).encode())
        h.update(x.contiguous().view(torch.uint8).numpy().tobytes())
    return h.digest()


def _summary(stats):
    rows, n, delta2, norm2, flips, zeros, delta1 = stats
    return dict(rows=rows, tokens=n, coefficient_delta_squared=delta2,
                reference_squared=norm2, coefficient_mae=delta1/max(1, n),
                coefficient_relative_l2=math.sqrt(delta2/norm2) if norm2 else (None if delta2 else 0.),
                sign_flip_count=flips, sign_flip_rate=flips/max(1, n), zero_transition_count=zeros)


class CoefficientBank:
    def __init__(self):
        self._reference = {}
        self._mode = self._sha = None

    def wrap(self, native, mode):
        require(mode in LIVE | FROZEN and self._mode in (None, mode), "bad or overlapping K1 pass")
        if self._mode is None:
            self._mode = mode
            self._seen = {}
            self._stats = [[0] * 7 for _ in DOMAINS]

        def measured(*, model_output, data, dp_group=None):
            from verl.workers.utils.padding import no_padding_2_padding

            require(self._mode == mode, "stale K1 callback")
            with torch.set_grad_enabled(mode in FROZEN and torch.is_grad_enabled()):
                lp = no_padding_2_padding(model_output["log_probs"], data)
            mask, frozen = self._observe(data, lp)
            if mode in FROZEN:
                return _frozen_loss(data, lp, mask, frozen)
            return native(model_output=model_output, data=data, dp_group=dp_group)

        return measured

    @torch.no_grad()
    def _observe(self, data, lp):
        from verl.workers.utils.padding import no_padding_2_padding

        mask = data["response_mask"]
        if mask.is_nested:
            mask = mask.to_padded_tensor(False)
        teacher = no_padding_2_padding(data["teacher_logprobs"], data).squeeze(-1)
        require(lp.shape == teacher.shape == mask.shape and lp.ndim == 2, "K1 mask mismatch")
        ix, pos = mask.nonzero(as_tuple=True)
        student, teacher = lp[ix, pos], teacher[ix, pos]
        # Match native arithmetic before converting anything for diagnostics.
        live = (student - teacher).clamp(-5, 5)
        require(torch.isfinite(student).all() and torch.isfinite(teacher).all(), "nonfinite K1 inputs")
        teacher, live, positions = teacher.cpu(), live.cpu(), pos.cpu()
        ids = data["p01_row"].reshape(-1).tolist()
        domains = data["di_domain"].reshape(-1).tolist()
        lengths = torch.bincount(ix, minlength=len(mask)).tolist()
        require(len(ids) == len(mask), "missing K1 row IDs")
        saved = []
        start = 0
        for r, code, n in zip(ids, domains, lengths, strict=True):
            require(r in range(BATCH) and r not in self._seen and code in range(len(DOMAINS)),
                    "invalid or duplicate K1 row")
            sl = slice(start, start+n)
            start += n
            row = _Row(code, positions[sl], teacher[sl], live[sl])
            if self._mode == "natural":
                require(r not in self._reference and self._sha is None, "repeated K1 reference")
                self._reference[r] = row
            ref = self._reference.get(r)
            require(ref is not None and code == ref.domain and torch.equal(row.positions, ref.positions)
                    and torch.equal(row.teacher, ref.teacher) and row.coefficient.dtype == ref.coefficient.dtype,
                    "changed row, domain, teacher or token alignment in K1 replay")
            self._seen[r] = _fingerprint(r, row)
            saved.append(ref.coefficient)
            a, b = ref.coefficient.double(), row.coefficient.double()
            diff = b - a
            values = [1, n, diff.square().sum().item(), a.square().sum().item(), (a*b < 0).sum().item(),
                      ((a == 0) != (b == 0)).sum().item(), diff.abs().sum().item()]
            self._stats[code] = [x+y for x, y in zip(self._stats[code], values, strict=True)]
        if self._mode not in FROZEN:
            return mask, None
        frozen = live.new_zeros(mask.shape, device=lp.device)
        original = torch.cat(saved)
        frozen[ix, pos] = original.to(lp.device)
        require(torch.equal(frozen[ix, pos].cpu(), original), "K1 replay changed applied coefficients")
        return mask, frozen

    def report(self, mode):
        require(mode == self._mode and mode is not None, "wrong K1 pass")
        self._mode = None
        require(self._seen.keys() == self._reference.keys(), "incomplete K1 coverage")
        if not self._seen:
            return {}  # Non-output pipeline stage. Caller checks PP ownership.
        live = hashlib.sha256(b"".join(self._seen[r] for r in sorted(self._seen))).hexdigest()
        if mode == "natural":
            self._sha = live
        require(self._sha is not None, "missing K1 reference")
        # Deltas describe live coefficients BEFORE intervention. Applied K1
        # equals the immutable reference in frozen passes by construction.
        return dict(mode=mode, frozen=mode in FROZEN, reference_sha256=self._sha,
                    applied_sha256=self._sha if mode in FROZEN else live, live_sha256=live,
                    **_summary([sum(col) for col in zip(*self._stats, strict=True)]),
                    by_domain={d: _summary(s) for d, s in zip(DOMAINS, self._stats, strict=True)})
