"""Isolated second-step checks. The actor's Adam and LR advance only once.

A native full-batch gradient is evaluated before any candidate. Independent
counterfactual AdamW updates use its gradient and the actual per-shard state
at step one. They never replace model weights or alter any optimizer state.
"""
from __future__ import annotations

import math
import random
import numpy as np
import torch

from .gradients import DOMAINS, bank, blocks, require, sum_world


class RNG:
    """Save the state of all random sources used by the pinned worker."""
    def __init__(self, tracker):
        self.tracker = tracker
        self.cpu = torch.get_rng_state()
        self.cuda = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        self.py = random.getstate()
        self.np = np.random.get_state()
        self.states = {k: v.clone() for k, v in tracker.get_states().items()}

    def restore(self):
        torch.set_rng_state(self.cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state(self.cuda)
        self.tracker.set_states({k: v.clone() for k, v in self.states.items()})
        random.setstate(self.py)
        np.random.set_state(self.np)

    def same(self):
        other = RNG(self.tracker)
        return (torch.equal(self.cpu, other.cpu)
                and (self.cuda is None or torch.equal(self.cuda, other.cuda))
                and self.py == other.py and self.np[0] == other.np[0]
                and np.array_equal(self.np[1], other.np[1]) and self.np[2:] == other.np[2:]
                and self.states.keys() == other.states.keys()
                and all(torch.equal(self.states[k], other.states[k]) for k in self.states))


def calibration(first, second, left, right):
    require(all(set(x) == set(DOMAINS) and all(math.isfinite(v) for v in x.values())
                for x in (first, second, left, right)), "missing or non-finite probe influences")
    repeat = max(abs(first[d] - second[d]) for d in DOMAINS)
    halves = max(abs(left[d] - right[d]) for d in DOMAINS)
    peak = max(abs(v) for v in second.values())
    # Diagnostic scale, not a confidence interval. Full-batch replays should
    # reproduce the signal more closely than disjoint samples do.
    tau = max(10 * repeat, 0.5 * halves)
    require(peak > 0 and math.isfinite(tau) and tau > 0 and repeat <= 0.2 * peak,
            f"unresolved influence scale: repeat={repeat}, halves={halves}, peak={peak}")
    return dict(probe_tau=tau, repeat_abs_max=repeat, split_abs_max=halves,
                signal_abs_max=peak, repeat_relative=repeat / peak,
                **{f"half_{name}_{d}": x[d] for name, x in (("left", left), ("right", right))
                   for d in DOMAINS})


def check_gradient_noise(diagnostic):
    # Absolute bounds on relative L2 error backstop a tolerance informed
    # by the native repeat. Regrouping changes BF16 order and MoE routing.
    repeat = diagnostic["native_repeat_relative"]
    tolerance = min(0.10, max(0.025, repeat * 5))
    for key, bound in (("native_repeat_relative", 0.035),
                       ("delayed_relative", tolerance),
                       ("merged_relative", tolerance),
                       ("direct_relative", tolerance),
                       ("direct_vs_merged_relative", tolerance),
                       ("direct_repeat_relative", tolerance)):
        value = diagnostic[key]
        require(math.isfinite(value) and 0 <= value <= bound,
                f"gradient mismatch {key}={value} exceeds {bound}")
    return tolerance


def _iteration(shard):
    value = shard.group.get("step")
    if value is None:
        value = shard.optimizer.state[shard.master].get("step")
    require(value is not None and float(value) == int(value), "no Adam step counter")
    return int(value)


def _adam_update(param, m, v, grad, group, step):
    """FP32 AdamW algebra for the actual LR/decay on each optimizer group."""
    b1, b2 = group["betas"]
    m1 = m.mul(b1).add_(grad, alpha=1 - b1)
    v1 = v.mul(b2).addcmul_(grad, grad, value=1 - b2)
    denom = v1.sqrt().div_(math.sqrt(1 - b2 ** step)).add_(group["eps"])
    direction = (m1 / (1 - b1 ** step)).div_(denom).add_(param, alpha=group["weight_decay"])
    delta = param.add(direction, alpha=-group["lr"]) - param
    return delta, m1, v1


class AdamCheck:
    """Pageable host snapshots only, compared in bounded GPU chunks."""
    @torch.no_grad()
    def __init__(self, shards, native, native_norm):
        self.shards = shards
        self.native = native
        self.clip = min(1., 1. / (native_norm + 1e-6))
        self.before = [bank(shards) for _ in range(3)]
        for s in shards:
            state = s.optimizer.state[s.master]
            require(_iteration(s) == 1 and "exp_avg" in state and "exp_avg_sq" in state
                    and not s.group.get("amsgrad", False) and s.group.get("bias_correction", True)
                    and tuple(s.group["betas"]) == (0.9, 0.999)
                    and math.isclose(s.group["lr"], 1e-6, rel_tol=1e-6)
                    and math.isclose(s.group["eps"], 1e-8, rel_tol=1e-6),
                    "probe did not start with initialized first-step AdamW state")
        for s, i, j in blocks(shards):
            for buf, val in zip(self.before, self._values(s), strict=True):
                require(val.dtype == torch.float32, "expected FP32 master and moments")
                buf[j].copy_(val.view(-1)[i])

    @staticmethod
    def _values(shard):
        state = shard.optimizer.state[shard.master]
        return shard.master, state["exp_avg"], state["exp_avg_sq"]

    @torch.no_grad()
    def check(self, gradient_tolerance):
        device = self.shards[0].grad.device
        acc = torch.zeros(3, 3, device=device, dtype=torch.float64)
        for s in self.shards:
            require(_iteration(s) == 2 and s.master.grad is not None, "expected one native Adam step")
        for s, i, j in blocks(self.shards):
            previous = [v[j].to(device) for v in self.before]
            current = [v.view(-1)[i] for v in self._values(s)]
            current[0] = current[0] - previous[0]
            for kind, grad in enumerate((self.native[j].to(device) * self.clip, s.master.grad.view(-1)[i])):
                predicted = _adam_update(*previous, grad, s.group, 2)
                for k, (target, value) in enumerate(zip(predicted, current, strict=True)):
                    acc[k, kind] += (target-value).square().sum(dtype=torch.float64)
                    if kind == 0:
                        acc[k, 2] += target.square().sum(dtype=torch.float64)
        stats = sum_world(acc).tolist()
        results = {}
        for name, (native_err, direct_err, base) in zip(("delta", "moment1", "moment2"), stats, strict=True):
            require(math.isfinite(base) and base > 0, f"empty Adam {name}")
            native, direct = math.sqrt(native_err/base), math.sqrt(direct_err/base)
            results[name + "_vs_native"] = native
            results[name + "_vs_direct"] = direct
            # Parameter updates below an FP32 ULP may round differently
            # between a fused and a decomposed AdamW implementation.
            require(direct <= (0.01 if name == "delta" else 1e-4)
                    and native <= min(0.15, max(0.05, 2.5 * gradient_tolerance)),
                    f"Adam {name} mismatch vs native {native}, vs candidate {direct}")
        return results
