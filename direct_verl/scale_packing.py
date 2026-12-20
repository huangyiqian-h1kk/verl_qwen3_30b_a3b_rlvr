"""Isolate the numerical effect of packing from splitting a backward by domain.

Only used in step 1 of the standalone throughput probes. The aligned control
calls the SAME native loss once over a single list of homogeneous microbatches.
The optimizer is untouched and the original RNG state is restored.
"""
from contextlib import contextmanager
import math

from .gradients import DOMAINS, require, snapshot, squared_norm
from .probe import RNG


def regroup(data, prepare, select, **kwargs):
    """Use the native dynamic packer independently on each local domain.

    Return indices in original DP-shard coordinates for native postprocessing.
    No row duplication or re-normalization. Odd local counts are permitted.
    """
    parts, indices = [], []
    for code in range(len(DOMAINS)):
        mask = data["di_domain"] == code
        local = mask.nonzero(as_tuple=True)[0].tolist()
        require(local, "empty local domain in packing control")
        pieces, offsets = prepare(data=select(data, mask), **kwargs)
        require(offsets is not None and len(pieces) == len(offsets)
                and sorted(int(i) for group in offsets for i in group) == list(range(len(local))),
                "incomplete native domain pack")
        for part, group in zip(pieces, offsets, strict=True):
            require(len(group) and len(part) == len(group), "bad packed group")
            indices.append([local[int(i)] for i in group])
            parts.append(part)
    require(sorted(i for group in indices for i in group) == list(range(len(data))),
            "packing control did not cover DP shard")
    return parts, indices


@contextmanager
def aligned(backward):
    from .engine import _select
    from verl.workers.engine.megatron import transformer_impl as impl
    original = impl.prepare_micro_batches
    require(backward.__func__.__globals__.get("prepare_micro_batches") is original,
            "unexpected Megatron packing interface")
    calls = []
    def pack(data, **kwargs):
        require(not calls and kwargs.get("same_micro_num_in_dp") is True, "unexpected packing call")
        batches, indices = regroup(data, original, _select, **kwargs)
        calls.append(len(batches))
        return batches, indices
    impl.prepare_micro_batches = pack
    try:
        yield calls
    finally:
        impl.prepare_micro_batches = original
    require(len(calls) == 1 and calls[0] > 0, "aligned native backward not exercised")


def compare(actor, data, counts):
    """The independent serial Direct replay supplies the fourth measurement."""
    from .engine import _memory_guard
    require(sum(counts) == 2048 and actor.step == 1, "unexpected packing comparison")
    _memory_guard(actor.shards, False)
    start = RNG(actor.tracker)
    try:
        with actor.clock.phase("pack_mixed"):
            actor._backward(data, actor.loss)
            mixed = snapshot(actor.shards)
        start.restore()
        with actor.clock.phase("pack_repeat"):
            actor._backward(data, actor.loss)
            norm, repeat = squared_norm(actor.shards, mixed)
        require(norm > 0 and math.isfinite(repeat), "nonfinite packing reference")
        start.restore()
        with actor.clock.phase("pack_aligned"):
            with aligned(actor.engine.forward_backward_batch) as calls:
                actor._backward(data, actor.loss)
            _, change = squared_norm(actor.shards, mixed)
            del mixed
            reference = snapshot(actor.shards)
        metrics = dict(packing_mixed_repeat=repeat, packing_mixed_to_aligned=change,
                       packing_microbatches=calls[0], packing_tolerance=min(.10, max(.025, repeat * 5)))
        print("[scale] packing control", metrics, flush=True)
        return metrics, reference
    finally:
        start.restore()
