"""Direct Influence on the exact FP32 shards consumed by the distributed Adam.

The Megatron optimizer's DP shard map excludes alignment padding. TP and
shared-weight duplicates still have to be trained, but must not enter the
dot product twice. The expert and dense TP groups differ in this recipe.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import torch

from d4_mopd import DOMAINS

BATCH = 2048
PARAMETERS = 30_532_122_624
EXPERT_PARAMETERS = 48 * 128 * 3 * 768 * 2048
CHUNK = 4 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise RuntimeError("Direct Influence: " + message)


def reward_objective(logp, mask, rewards, counts, dp):
    """Negative REINFORCE objective, summed tokens and equal domain weights.

    counts[i] is the *global* number of responses from sample i's domain.
    DP averages gradients and the pinned Megatron wrapper cancels its own
    microbatch denominator. Never divide by the local number of responses.
    """
    require(logp.ndim == 2 and logp.shape == mask.shape and
            rewards.shape == counts.shape == logp.shape[:1], "bad macro reward inputs")
    dtype = torch.float64 if logp.dtype == torch.float64 else torch.float32
    seq = logp.to(dtype).masked_fill(~mask.bool(), 0).sum(dim=-1)
    return -(seq * rewards.detach().to(dtype) / counts.to(dtype)).sum() * (dp / len(DOMAINS))


def reinforce_loss(*, model_output, data, dp_group=None):
    from verl.workers.utils.padding import no_padding_2_padding

    logp = no_padding_2_padding(model_output["log_probs"], data)
    loss = reward_objective(logp, data["response_mask"], data["influence_reward"],
                            data["di_count"], data["dp_size"])
    return loss, {}


@dataclass(frozen=True)
class Shard:
    param: torch.Tensor
    master: torch.Tensor
    start: int
    end: int
    unique: bool
    expert: bool
    optimizer: object
    group: dict

    @property
    def grad(self):
        # Read this view afresh after each grad-buffer reset.
        return self.param.main_grad.view(-1)[self.start:self.end]

    @property
    def n(self):
        return self.end - self.start


def _keep(param, opt):
    from megatron.core import tensor_parallel, parallel_state as mpu
    from megatron.core.transformer.module import param_is_not_shared

    return (param_is_not_shared(param)
            and tensor_parallel.param_is_not_tensor_parallel_duplicate(
                param, tp_group=getattr(opt, "tp_group", None) or mpu.get_tensor_model_parallel_group(),
                expert_tp_group=getattr(opt, "expert_tp_group", None) or mpu.get_expert_tensor_parallel_group())
            and tensor_parallel.param_is_not_gtp_duplicate(param))


def shards_for(optimizer, unique: Callable = _keep):
    """Mirror DistributedOptimizer._copy_model_grads_to_main_grads before clip."""
    seen, slices = set(), []
    for opt in getattr(optimizer, "chained_optimizers", [optimizer]):
        if opt.is_stub_optimizer:
            continue
        require(opt.config.use_distributed_optimizer and not opt.ddp_config.use_megatron_fsdp
                and not opt.config.use_precision_aware_optimizer and opt.grad_scaler is None
                and float(opt.get_loss_scale().item()) == 1.0 and opt.config.clip_grad == 1,
                "expected unscaled BF16 distributed Adam with FP32 main grads and clip 1")
        groups = {id(p): g for g in opt.optimizer.param_groups for p in g["params"]}
        used = set()
        for models, masters in ((opt.model_float16_groups, opt.shard_fp32_from_float16_groups),
                                (opt.model_fp32_groups, opt.shard_fp32_groups)):
            for params, copies in zip(models, masters, strict=True):
                for param, master in zip(params, copies, strict=True):
                    require(id(param) not in seen and id(master) not in used
                            and id(master) in groups, "duplicate or missing distributed optimizer shard")
                    seen.add(id(param))
                    used.add(id(master))
                    bound = opt._get_model_param_range_map(param)["param"]
                    shard = Shard(param, master, bound.start, bound.end, unique(param, opt),
                                  not getattr(param, "allreduce", True), opt.optimizer,
                                  groups[id(master)])
                    require(0 <= shard.start < shard.end <= param.numel()
                            and shard.n == master.numel() == shard.grad.numel()
                            and master.dtype == shard.grad.dtype == torch.float32
                            and shard.grad.is_contiguous(), "FP32 gradient range mismatch")
                    slices.append(shard)
        require(used == groups.keys() and set(opt.model_param_gbuf_map) ==
                {s.param for s in slices if s.optimizer is opt.optimizer},
                "unaccounted optimizer or model shard")
    require(slices, "empty local gradient inventory")
    return slices


def sum_world(values):
    """One reduction over the whole actor world, never a second DP average."""
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.SUM)
    return values


def inventory(shards):
    dense, expert = (sum(s.n for s in shards if s.unique and s.expert == kind) for kind in (False, True))
    total = sum(s.n for s in shards)
    world = sum_world(torch.tensor([dense, expert, total], dtype=torch.int64,
                                   device=shards[0].grad.device)).tolist()
    require(world[0] + world[1] == PARAMETERS and world[1] == EXPERT_PARAMETERS,
            f"Qwen3-30B-A3B ownership mismatch (dense, expert, including replicas) {world}")
    return dict(dense_elements=world[0], expert_elements=world[1], replicated_elements=world[2]-PARAMETERS)


def blocks(shards, limit=CHUNK):
    offset = 0
    for shard in shards:
        for start in range(0, shard.n, limit):
            size = min(limit, shard.n - start)
            yield shard, slice(start, start+size), slice(offset, offset+size)
            offset += size


def bank(shards):
    # Large page-locked copies could starve vLLM. Reserve only pageable host
    # storage, and use bounded transfers when reading back onto the GPU.
    return torch.empty(sum(s.n for s in shards), device="cpu", dtype=torch.float32)


@torch.no_grad()
def snapshot(shards, *, device="cpu"):
    # Allocate at the destination. CPU staging of the diagnostic GPU reference
    # would add another full optimizer-sized allocation to host memory.
    out = torch.empty(sum(s.n for s in shards), device=device, dtype=torch.float32)
    for shard, local, flat in blocks(shards):
        out[flat].copy_(shard.grad[local])
    return out


@torch.no_grad()
def squared_norm(shards, reference=None):
    """World gradient norm and optional squared distance from a host snapshot."""
    device = shards[0].grad.device
    stats = torch.zeros(3, dtype=torch.float64, device=device)
    for shard, local, flat in blocks(shards):
        grad = shard.grad[local]
        if shard.unique:
            stats[0] += (grad * grad).sum(dtype=torch.float64)
            if reference is not None:
                ref = reference[flat].to(device)
                stats[1] += (grad - ref).square().sum(dtype=torch.float64)
                stats[2] += ref.square().sum(dtype=torch.float64)
        else:
            # A broken replica would still corrupt the optimizer step.
            stats[0] += grad.sum(dtype=torch.float64) * 0
    norm, err, base = sum_world(stats).tolist()
    require(all(math.isfinite(v) for v in [norm, err, base]), "nonfinite gradient")
    return norm, math.sqrt(err / max(base, 1e-80))


class Merge:
    """One live Megatron grad buffer plus host banks for h and sum(v_c)."""

    def __init__(self, shards, counts, lr, reward=None):
        require(len(counts) == len(DOMAINS) and all(n > 0 for n in counts)
                and lr > 0 and math.isfinite(lr), "invalid global counts or LR")
        self.shards = shards
        self.counts, self.lr = counts, lr
        self.reward = reward
        self.total = bank(shards)
        self.metrics = {}
        self.influence = {}

    @torch.no_grad()
    def add(self, domain):
        require(domain == len(self.influence) < len(DOMAINS), "unexpected gradient order")
        device = self.shards[0].grad.device
        stats = torch.zeros(3, device=device, dtype=torch.float64)
        for shard, local, flat in blocks(self.shards):
            grad = shard.grad[local]
            if shard.unique:
                stats[0] += grad.square().sum(dtype=torch.float64)
                if self.reward is not None:
                    h = self.reward[flat].to(device)
                    stats[1 + int(shard.expert)] += (grad * h).sum(dtype=torch.float64)
            if domain == 0:
                self.total[flat].copy_(grad)
            else:
                self.total[flat].add_(grad.cpu())
        norm, dense, expert = sum_world(stats).tolist()
        require(all(math.isfinite(v) for v in (norm, dense, expert)), "bad gradient dot or norm")
        name = DOMAINS[domain]
        # The loss used by Megatron already divides by global_batch_size.
        scale = sum(self.counts) / self.counts[domain]
        self.influence[name] = self.lr * scale * (dense + expert)
        self.metrics["domain_norm_" + name] = math.sqrt(norm) * scale
        self.metrics["expert_dot_" + name] = self.lr * scale * expert
        self.metrics["dense_dot_" + name] = self.lr * scale * dense

    @torch.no_grad()
    def restore(self):
        require(len(self.influence) == len(DOMAINS), "incomplete domain merge")
        for shard, local, flat in blocks(self.shards):
            shard.grad[local].copy_(self.total[flat])
        self.reward = self.total = None
