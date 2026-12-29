"""Isolated projections for the eight-round Direct ablations.

The reward gradient is that of the negative objective, so a positive dot
with the MOPD loss gradient is a positive predicted reward improvement.
"""
import math
import random
import re

import torch

from .gradients import DOMAINS, PARAMETERS, bank, blocks, require, sum_world
from .probe import _iteration, _adam_update

PARTS = ("attention", "router", "experts", "norm", "embedding", "head", "other")
LAYERS = 48


def stratified(codes, sources, ids, seed):
    """Shuffle within each source, never split occurrences of a repeated prompt."""
    groups = {}
    labels = {}
    for i, (code, src, uid) in enumerate(zip(codes, sources, ids, strict=True)):
        require(labels.setdefault(uid, (code, src)) == (code, src), "ambiguous prompt source")
        groups.setdefault((code, src), {}).setdefault(uid, []).append(i)
    rng = random.Random(seed)
    result = [-1] * len(codes)
    total = [0, 0]
    by_domain = [[0, 0] for _ in DOMAINS]
    rng_order = list(sorted(groups))
    rng.shuffle(rng_order)
    # Keep all sources of the same domain together while assigning odd rows.
    rng_order.sort(key=lambda key: key[0])
    for key in rng_order:
        blocks_ = list(groups[key].values())
        rng.shuffle(blocks_)
        sizes = [0, 0]
        domain = by_domain[key[0]]
        for rows in sorted(blocks_, key=len, reverse=True):
            rank = min((0, 1), key=lambda i: (sizes[i], domain[i], total[i], i))
            for idx in rows:
                result[idx] = rank
            for cnt in (sizes, domain, total):
                cnt[rank] += len(rows)
    require(
        total[0] == total[1] and all(min(z) > 0 for z in by_domain),
        f"unable to split prompt groups equally: {total} {by_domain}",
    )
    return result


def apply_fold(data, which, counts, sizes, reward):
    """Call on one domain's fresh TensorDict. Preserve token masks and pack shapes."""
    group = data["di_domain"]
    include = data["di_fold"] == which
    scale = (
        torch.tensor(
            [n / k for n, k in zip(counts, sizes, strict=True)], dtype=torch.float32, device=group.device
        )[group]
        * include
    )
    if reward:
        data["influence_reward"] = data["influence_reward"] * scale
    else:
        # K1 GPG multiplies its token losses by this field *after* advantage
        # clipping. Original global_batch_size and every token mask are retained.
        require("rollout_is_weights" not in data, "fold cannot replace existing rollout weights")
        data["rollout_is_weights"] = scale.unsqueeze(-1)


def layer_index(actor, shards):
    """Resolve global layer number through TransformerLayer, including PP2."""
    layers, names = {}, {}
    for chunk in actor.module:
        for prefix, mod in chunk.named_modules():
            if re.search(r"(?:^|\.)layers\.\d+$", prefix):
                no = int(mod.layer_number)
                require(1 <= no <= LAYERS, "invalid TransformerLayer index")
                for param in mod.parameters():
                    layers[id(param)] = no
        for name, p in chunk.named_parameters():
            names[id(p)] = name
    result = {}
    for s in shards:
        key = id(s.param)
        nm = names[key].lower()
        layer = layers.get(key, 0)
        require(layer or "layers." not in nm, "cannot resolve transformer layer for " + nm)
        if s.expert:
            part = "experts"
        elif "router" in nm:
            part = "router"
        elif "norm" in nm:
            part = "norm"
        elif "attention" in nm:
            part = "attention"
        elif "embedding" in nm:
            part = "embedding"
        elif "output_layer" in nm:
            part = "head"
        else:
            part = "other"
        result[key] = layer, PARTS.index(part)
    return result


def _compare(own, ref, distance, dot):
    require(own > 0 and ref > 0 and distance >= 0, "degenerate gradient comparison")
    return dict(
        relative_l2=math.sqrt(distance / ref),
        norm_ratio=math.sqrt(own / ref),
        cosine=dot / math.sqrt(own * ref),
    )


@torch.no_grad()
def project(shards, h, index, lr, refs, full=True, *, layer_error=False):
    """Stream the current live g and CPU h. Reference pairs can be on either device."""
    device = shards[0].grad.device
    accum = torch.zeros((1 + LAYERS, len(PARTS), 4), dtype=torch.float64, device=device)
    layer_delta = torch.zeros_like(accum[..., 0]) if layer_error and refs else None
    if layer_delta is not None:
        require(tuple(refs) == ("natural",), "layer errors require one common reference")
    extra = torch.zeros((len(refs), 8), dtype=torch.float64, device=device)
    for s, local, flat in blocks(shards):
        if not s.unique:
            continue
        a, b = h[flat].to(device), s.grad[local]
        row = accum[index[id(s.param)]]
        row[0] += a.square().sum(dtype=torch.float64)
        row[1] += b.square().sum(dtype=torch.float64)
        row[2] += (a * b).sum(dtype=torch.float64)
        row[3] += b.numel()
        for j, (prev_h, prev_g) in enumerate(refs.values()):
            x, y = prev_h[flat].to(device), prev_g[flat].to(device)
            for k, v in enumerate(
                (x.square(), y.square(), (a - x).square(), (b - y).square(), a * x, b * y, x * b, a * y)
            ):
                reduced = v.sum(dtype=torch.float64)
                extra[j, k] += reduced
                if layer_delta is not None and k == 3:
                    layer_delta[index[id(s.param)]] += reduced
    vals = sum_world(accum)
    h2, g2, dot, numel = vals.sum(dim=(0, 1)).tolist()
    require(all(math.isfinite(x) for x in (h2, g2, dot)) and min(h2, g2) > 0, "invalid gradient")
    if full:
        require(
            numel == PARAMETERS and (vals[1:, :, 3].sum(dim=1) > 0).all().item(),
            "layer attribution did not cover every unique parameter",
        )
    items = vals.tolist()
    layers = {
        str(i)
        if i
        else "outside": {
            part: dict(h2=u, g2=v, influence=lr * score, n=int(n))
            for part, (u, v, score, n) in zip(PARTS, layer, strict=True)
            if n
        }
        for i, layer in enumerate(items)
    }
    result = dict(
        h_norm=math.sqrt(h2),
        g_norm=math.sqrt(g2),
        cosine=dot / math.sqrt(h2 * g2),
        influence=lr * dot,
        layers=layers,
        comparisons={},
    )
    if refs:
        for name, (x2, y2, dx, dy, ax, by, xb, ay) in zip(refs, sum_world(extra).tolist(), strict=True):
            result["comparisons"][name] = dict(
                h=_compare(h2, x2, dx, ax),
                g=_compare(g2, y2, dy, by),
                reference_h_current_g=lr * xb,
                current_h_reference_g=lr * ay,
            )
    if layer_delta is not None:
        errors = sum_world(layer_delta)
        require(math.isclose(errors.sum().item(), dy, rel_tol=1e-8, abs_tol=1e-24),
                "incomplete per-layer gradient error")
        for i, parts in enumerate(errors.tolist()):
            layer = layers[str(i) if i else "outside"]
            for k, err in zip(PARTS, parts, strict=True):
                if k in layer:
                    layer[k]["g_delta2"] = err
    return result


def assess(rounds):
    """A numerical gate, never a test of the research hypothesis."""
    ref = rounds["natural"]
    repeat = rounds["repeat"]["comparisons"]["natural"]
    same = rounds["self"]["comparisons"]["natural"]
    for side in ("g", "h"):
        noise = repeat[side]["relative_l2"]
        require(0 <= noise <= 0.10, f"{side} repeated gradient mismatch {noise}")
        require(
            0 <= same[side]["relative_l2"] <= min(0.10, max(0.025, 5 * noise)),
            f"{side} self-replay mismatch {same[side]}",
        )

    def pair(first, second):
        cp = rounds[second]["comparisons"][first]
        return dict(
            aa=cp["reference_influence"],
            ab=cp["reference_h_current_g"],
            ba=cp["current_h_reference_g"],
            bb=rounds[second]["influence"],
        )

    packed = pair("natural", "mixed")
    halves = pair("x", "y")
    same_half = (halves["aa"] + halves["bb"]) / 2
    cross_half = (halves["ab"] + halves["ba"]) / 2
    return dict(
        packing=packed,
        packing_interaction=packed["aa"] + packed["bb"] - packed["ab"] - packed["ba"],
        fixed_packing=pair("self", "fixed"),
        r3=pair("natural", "r3"),
        halves=halves,
        same_half=same_half,
        cross_half=cross_half,
        cross_minus_same=cross_half - same_half,
        repeat_absolute=abs(ref["influence"] - rounds["repeat"]["influence"]),
    )


class AdamProjection:
    """Compare one native AdamW displacement against its full-state prediction."""

    @torch.no_grad()
    def __init__(self, shards, h, norm, step):
        self.shards, self.h, self.step = shards, h, step
        self.clip = min(1.0, 1.0 / (norm + 1e-6))
        self.old = [bank(shards) for _ in range(3)]
        for s in shards:
            require(
                _iteration(s) == step - 1
                and not s.group.get("amsgrad", False)
                and s.group.get("bias_correction", True),
                "unexpected AdamW history",
            )
        for s, i, j in blocks(shards):
            state = s.optimizer.state[s.master]
            for buf, val in zip(
                self.old, (s.master, state["exp_avg"], state["exp_avg_sq"]), strict=True
            ):
                require(val.dtype == torch.float32, "non-FP32 master or moments")
                buf[j].copy_(val.view(-1)[i])

    @torch.no_grad()
    def measure(self):
        device = self.shards[0].grad.device
        stats = torch.zeros(15, dtype=torch.float64, device=device)
        for s in self.shards:
            require(_iteration(s) == self.step and s.master.grad is not None, "missing native Adam step")
        for s, i, j in blocks(self.shards):
            if not s.unique:
                continue
            p, m, v = (t[j].to(device) for t in self.old)
            h = self.h[j].to(device)
            g = s.master.grad.view(-1)[i]
            group = s.group
            lr, (b1, b2) = group["lr"], group["betas"]
            delta, m1, v1 = _adam_update(p, m, v, g, group, self.step)
            update = s.master.view(-1)[i] - p
            state = s.optimizer.state[s.master]
            mom = m1 / (1 - b1 ** self.step)
            adam = mom / (v1.sqrt() / math.sqrt(1 - b2 ** self.step) + group["eps"])
            decay = p * group["weight_decay"]
            zero, _, _ = _adam_update(p, m, v, torch.zeros_like(g), group, self.step)
            for k, d in enumerate((lr * g, lr * mom, lr * adam, lr * decay, -delta, -update, -zero)):
                stats[k] += (d * h).sum(dtype=torch.float64)
            stats[7] += update.square().sum(dtype=torch.float64)
            stats[8] += h.square().sum(dtype=torch.float64)
            for k, (pred, actual) in enumerate(
                zip(
                    (delta, m1, v1),
                    (update, state["exp_avg"].view(-1)[i], state["exp_avg_sq"].view(-1)[i]),
                    strict=True,
                )
            ):
                stats[9 + k * 2] += (pred - actual).square().sum(dtype=torch.float64)
                stats[10 + k * 2] += pred.square().sum(dtype=torch.float64)
        vals = sum_world(stats).tolist()
        require(
            all(map(math.isfinite, vals)) and min(vals[7], vals[8]) > 0,
            "empty or nonfinite Adam outcome",
        )
        names = (
            "clipped",
            "momentum",
            "adaptive",
            "weight_decay",
            "predicted",
            "actual",
            "zero_gradient",
        )
        out = dict(
            zip(names, vals[:7], strict=True),
            clip_factor=self.clip,
            eta_included=True,
            actual_minus_zero=vals[5] - vals[6],
            delta_norm=math.sqrt(vals[7]),
            cosine_with_reward=vals[5] / math.sqrt(vals[7] * vals[8]),
        )
        for k, key in enumerate(("delta", "first_moment", "second_moment")):
            err = math.sqrt(vals[9 + k * 2] / max(vals[10 + k * 2], 1e-80))
            require(err <= (0.01 if k == 0 else 1e-4), f"unexpected {key} relative L2 {err}")
            out[key + "_relative_l2"] = err
        return out
