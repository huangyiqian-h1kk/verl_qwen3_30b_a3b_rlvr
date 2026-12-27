"""A10-only nested gradient contrasts, with torch-free receipt validation.

h is the gradient of the negative reward objective, so I(U,V) = lr h(U)·g(V).
Rows in a signed round carry the *raw* projection of two differences. Divide
by two exactly once to compare it with the mean same minus mean cross score.
"""
from __future__ import annotations

import math

ROUNDS = (
    "natural", "self", "r3", "x", "y", "r3x", "r3y", "n1024_0",
    "n512_0", "n512_1", "r512_0", "r512_1",
    "n256_0", "n256_1", "n256_2", "n256_3",
    "r256_0", "r256_1", "r256_2", "r256_3",
)
# Measured on the frozen A10 draw, in DOMAINS order. Each pair of adjacent
# leaves shares a parent. A source may straddle groups, a prompt may not.
COUNTS = (344, 921, 309, 474)
LEAF_COUNTS = (
    (43, 116, 38, 59), (43, 115, 39, 59), (43, 115, 39, 59), (43, 115, 38, 60),
    (43, 115, 39, 59), (43, 115, 39, 59), (43, 115, 39, 59), (43, 115, 38, 60),
)


def _check(ok, message):
    if not ok:
        raise RuntimeError("A10 H35: " + message)


def nested_folds(codes, sources, ids, folds):
    """Return leaf indices in input order, before DP reordering."""
    from .p01_grad_math import stratified

    _check(len(codes) == len(sources) == len(ids) == len(folds) == 2048
           and len(set(ids)) == 2028 and len(set(sources)) == 9,
           "unexpected frozen draw")
    groups = [list(range(2048))]
    for level in range(3):
        children = []
        for j, parent in enumerate(groups):
            sub = [[column[i] for i in parent] for column in (codes, sources, ids)]
            labels = stratified(*sub, seed=53 + 100 * level + j)
            if level == 0:
                _check(labels == list(folds), "original X/Y assignment changed")
            for side in (0, 1):
                child = [i for i, label in zip(parent, labels, strict=True) if label == side]
                _check(2 * len(child) == len(parent) and len({sources[i] for i in child}) == 9,
                       "unbalanced split or missing source")
                children.append(child)
        groups = children

    leaves = [-1] * len(codes)
    seen = {}
    for k, group in enumerate(groups):
        counts = tuple(sum(codes[i] == d for i in group) for d in range(4))
        _check(counts == LEAF_COUNTS[k], f"leaf {k} counts {counts} differ from A10")
        for i in group:
            _check(seen.setdefault(ids[i], k) == k and k // 4 == folds[i], "prompt crosses groups")
            leaves[i] = k
    _check(min(leaves) == 0, "unassigned A10 row")
    return leaves


def _weights(mode):
    """Table indexed by leaf and domain. Outside the current pair the loss is zero."""
    _check(mode in ROUNDS[3:], "unknown masked round")
    if mode in ("x", "y", "r3x", "r3y"):
        sides = [(int(mode.endswith("y")), 1)]
        width = 4
    else:
        size, pair = mode[1:].split("_")
        width = int(size) // 256
        sides = [(2 * int(pair), 1), (2 * int(pair) + 1, -1)]
    result = [(0.0,) * 4] * 8
    for side, sign in sides:
        start = side * width
        rows = LEAF_COUNTS[start:start + width]
        factor = tuple(sign * n / sum(col) for n, col in zip(COUNTS, zip(*rows), strict=True))
        result[start:start + width] = [factor] * width
    return result


def apply_mask(part, mode, counts, reward: bool):
    """Weight one fresh domain selection. Keep response masks and denominators intact."""
    import torch

    _check(tuple(counts) == COUNTS and type(reward) is bool, "invalid full counts or side")
    _check("rollout_is_weights" not in part, "refusing to replace existing loss weights")
    leaf, domain = part["di_h35"], part["di_domain"]
    _check(leaf.ndim == 1 and leaf.shape == domain.shape == part["di_fold"].shape
           and leaf.dtype == domain.dtype == torch.long
           and ((leaf >= 0) & (leaf < 8) & (domain >= 0) & (domain < 4)
                & (leaf // 4 == part["di_fold"])).all().item(), "invalid membership")
    factors = torch.tensor(_weights(mode), dtype=torch.float32, device=domain.device)[leaf, domain]
    if reward:
        _check(part["influence_reward"].shape == leaf.shape, "invalid reward vector")
        part["influence_reward"] = part["influence_reward"] * factors
    else:
        # Pinned verl clamps K1 before detaching. GPG multiplies by these
        # weights afterwards, with no clipping or renormalization of weights.
        part["rollout_is_weights"] = factors.unsqueeze(-1)


def _finite(value):
    _check(type(value) in (float, int) and math.isfinite(value), "invalid projection")
    return value


def _halves(rows, prefix):
    first, second = prefix + "x", prefix + "y"
    a, b = rows[first], rows[second]
    _check(a.get("run") == b.get("run"), "mixed attempts within a paired projection")
    ref = b["comparisons"][first]
    xx, yy = _finite(a["influence"]), _finite(b["influence"])
    _check(ref.get("reference_influence", xx) == xx, "stale first-half projection")
    xy = _finite(ref["reference_h_current_g"])
    yx = _finite(ref["current_h_reference_g"])
    same, cross = (xx + yy) / 2, (xy + yx) / 2
    return dict(xx=xx, xy=xy, yx=yx, yy=yy, same=same, cross=cross, d=_finite(same - cross))


def validate_contrast(rows):
    """Gate the shorter signed rounds on agreement with a four-projection reference."""
    expected = _halves(rows, "")["d"]
    observed = _finite(rows["n1024_0"]["influence"]) / 2
    error = abs(expected - observed)
    limit = max(1e-7, 0.10 * abs(expected))
    _check(error <= limit, f"signed contrast mismatch {observed} vs {expected}, limit {limit}")
    return dict(expected=expected, observed=observed, absolute_error=error, limit=limit)


def assess(rows):
    """Report sign-agnostic H3, H5 and interaction estimates, in raw units."""
    _check(set(rows) == set(ROUNDS), "expected exactly 20 rounds")
    full = {mode: _finite(rows[mode]["influence"]) for mode in ROUNDS[:3]}
    ref = rows["self"]["comparisons"]["natural"]
    for side in ("h", "g"):
        _check(0 <= _finite(ref[side]["relative_l2"]) <= 0.05, f"{side} self-replay mismatch")
    control = validate_contrast(rows)
    halves = {"natural": _halves(rows, ""), "r3": _halves(rows, "r3")}
    groups = {}
    for size in (1024, 512, 256):
        block = {}
        for route, code in (("natural", "n"), ("r3", "r")):
            if size == 1024:
                pairs = [halves[route]["d"]]
            else:
                pairs = [_finite(rows[f"{code}{size}_{i}"]["influence"]) / 2
                         for i in range(1024 // size)]
            block[route] = dict(pairs=pairs, mean=math.fsum(pairs) / len(pairs))
        groups[str(size)] = block
    return dict(full=full, halves=halves, groups=groups, control=control,
                interaction=halves["r3"]["d"] - halves["natural"]["d"],
                cross_effect=halves["r3"]["cross"] - halves["natural"]["cross"])
