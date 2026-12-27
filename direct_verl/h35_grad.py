"""Isolated, read-only A10 H3 x H5 projections on the original P01 batch.

Only per-round scalars, layer summaries and route evidence survive a restart.
Each pair needs two live gradient vectors, so recompute an interrupted pair
together. The natural round always rebuilds the route table and verl output.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import torch
import torch.distributed as dist

from d4_teachers.common import digest, file_sha, now, read, write
from . import engine, h35_math, p01_grad as base, scale_engine as wire
from .gradients import DOMAINS, bank, blocks, reinforce_loss, require, snapshot, sum_world
from .p01_grad_math import layer_index, project
from .probe import RNG

ROUNDS = h35_math.ROUNDS
FULL = ("natural", "self", "r3")
PAIRS = {"x": "y", "r3x": "r3y"}
GATE = "n1024_0"
SMALL = ROUNDS[ROUNDS.index(GATE) + 1:]
BLOCKS = (("self",), ("r3",), *PAIRS.items(), (GATE,), *((m,) for m in SMALL))
REFS = {m: () for m in ROUNDS}
REFS.update(self=("natural",), r3=("natural",), y=("x",), r3y=("r3x",))


def _verify_original(original, actual):
    require(
        actual["case"] == "a10" and actual["step"] == 11
        and all(original[k] == actual[k] for k in ("case", "step", "counts", "folds", "rollout", "shards")),
        "H35 input differs from original A10 gradient shards",
    )


def signature(data, step, counts, group):
    require(step == 11 and os.environ["DIRECT_P01_CASE"] == "a10", "H35 is A10 only")
    root, info = base.signature(data, step, counts, group)
    plan = root.parent / "h35.json"
    _verify_original(read(plan)["inputs"], info)
    # Check membership AFTER dispatch, without changing the original shard
    # hashes. Both gradient workers must see the same ordered leaf assignment.
    leaf = data["di_h35"].long()
    domain = data["di_domain"].long()
    require(
        leaf.shape == domain.shape and torch.equal(leaf // 4, data["di_fold"])
        and int(leaf.min()) >= 0 and int(leaf.max()) < 8,
        "invalid H35 leaf assignment or half",
    )
    hist = torch.bincount(leaf * 4 + domain, minlength=32).view(8, 4).to("cuda")
    dist.all_reduce(hist, group=group)
    require(hist.tolist() == [list(row) for row in h35_math.LEAF_COUNTS], "H35 domain counts changed")
    sha = hashlib.sha256(wire._bytes(leaf)).digest()
    local = torch.tensor(list(sha), device="cuda", dtype=torch.uint8)
    hashes = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(hashes, local)
    info.update(
        h35_sha256=file_sha(plan), leaf_shards=[bytes(t.tolist()).hex() for t in hashes],
        leaf_counts=hist.tolist(), modes=list(ROUNDS),
    )
    return root, info


def _pair_receipt(rows, first):
    last = PAIRS[first]
    a, b = rows[first], rows[last]
    require(
        a["run"] == b["run"] and a["binding"] == b["binding"]
        and b["comparisons"][first]["reference_influence"] == a["influence"],
        f"H35 {first}/{last} cross-projection reference mismatch",
    )
    return dict(run=a["run"], binding=a["binding"], checksums={m: rows[m]["checksum"] for m in (first, last)})


def _resume(root, key):
    """Never open partial pair evidence, even if stale JSON files still exist."""
    rows = {}
    for block in BLOCKS:
        marker = root / f"block_{block[0]}.json"
        if len(block) == 2 and not marker.is_file():
            continue
        if len(block) == 1 and not (root / f"{block[0]}.json").is_file():
            continue
        for mode in block:
            row = read(root / f"{mode}.json")
            require(
                row["mode"] == mode and row["binding"] == key and row["status"] == "PASS"
                and row["checksum"] == digest({k: v for k, v in row.items() if k != "checksum"}),
                f"invalid H35 {mode} receipt or diagnostic inputs changed",
            )
            require(
                row["routes"] == {p: file_sha(root / p) for p in base._trace_files(mode)},
                f"changed H35 {mode} route evidence",
            )
            rows[mode] = row
        if len(block) == 2:
            require(read(marker) == _pair_receipt(rows, block[0]), f"changed H35 {block[0]} pair")
    if GATE in rows:
        require("x" in rows and "y" in rows, "missing H35 contrast references")
        h35_math.validate_contrast(rows)
    require(GATE in rows or not any(m in rows for m in SMALL), "unverified H35 small-sample results")
    return rows


def _pending(flags):
    require(len(flags) == len(ROUNDS) and all(x in (0, 1) for x in flags), "invalid H35 resume mask")
    pending = [m for m, done in zip(ROUNDS, flags, strict=True) if not done]
    require("natural" in pending and all((x in pending) == (y in pending) for x, y in PAIRS.items()),
            "inconsistent H35 restart")
    return pending


class Session(base.Session):
    def __init__(self, actor, data, counts, side):
        from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
        from .p01_routes import RouteMeter

        self.u, self.counts, self.side = actor, counts, side
        self.root, self.info = signature(data, actor.step, counts, actor.engine.get_data_parallel_group())
        self.key = digest(self.info)
        wire.check_layout(actor.sock, bytes.fromhex(self.key))
        self.refs, self.rows, self.losses = {}, {}, {}
        self.rank = dist.get_rank()
        self.modes = self._broadcast_schedule()
        if side == "g":
            self.index = layer_index(actor.engine, actor.shards)
        self.meter = RouteMeter(actor.engine, data, side)
        self.initial = RNG(get_cuda_rng_tracker())

    def _broadcast_schedule(self):
        if self.side == "h":
            return _pending(wire.recv(self.u.sock, len(ROUNDS)))
        flags = torch.zeros(len(ROUNDS), device="cuda", dtype=torch.uint8)
        failure = None
        if self.rank == 0:
            try:
                self.rows = _resume(self.root, self.key)
                flags.copy_(torch.tensor([int(m in self.rows) for m in ROUNDS], dtype=torch.uint8))
                self.run = now()
                write(self.root / "inputs.json", dict(self.info, binding=self.key,
                                                      resumed=list(self.rows), run=self.run))
            except Exception as exc:
                # Both groups must abort before either starts its next collective.
                failure = exc
                flags.fill_(2)
        dist.broadcast(flags, src=0)
        mask = bytes(flags.tolist())
        self.u.sock.sendall(mask)
        if failure is not None:
            raise failure
        return _pending(mask)

    def subset(self, data, idx, mode):
        part = engine._select(data, data["di_domain"] == idx)
        if mode not in FULL:
            h35_math.apply_mask(part, mode, self.counts, self.side == "h")
        return part

    def commit(self, mode, row):
        super().commit(mode, row)
        if mode in PAIRS.values():
            if self.rank == 0:
                first, = REFS[mode]
                # The marker is last. A crash before this point invalidates
                # BOTH rows, including any traces overwritten during a retry.
                write(self.root / f"block_{first}.json", _pair_receipt(self.rows, first))
            dist.barrier()
        if mode == GATE:
            # Complete the check on rank 0 before any rank signals the peer
            # to run a smaller contrast. A resume validates the same receipt.
            ok = torch.ones(1, dtype=torch.uint8, device="cuda")
            failure = None
            if self.rank == 0:
                try:
                    h35_math.validate_contrast(self.rows)
                except Exception as exc:
                    failure = exc
                    ok.zero_()
            dist.broadcast(ok, src=0)
            if failure is not None:
                raise failure
            require(bool(ok.item()), "H35 1024 contrast check failed on rank 0")


def _add(shards, partial, idx):
    for s, slc, flat in blocks(shards):
        if idx == 0:
            partial[flat].copy_(s.grad[slc])
        else:
            partial[flat].add_(s.grad[slc].cpu())


def reward_rounds(u, data, counts):
    sess = Session(u, data, counts, "h")
    for mode in sess.modes:
        sess.initial.restore()
        require(sess.initial.same(), "random state not restored")
        wire.wait_for_signal(u.sock)
        name = "h35_reward_" + mode
        with u.clock.phase(name):
            start = time.monotonic()
            with sess.meter.capture(mode):
                u.fast2_timings = []
                h = bank(u.shards)
                for i, d in enumerate(DOMAINS):
                    torch.cuda.synchronize()
                    before = time.monotonic()
                    sess.backward(sess.subset(data, i, mode), reinforce_loss, d)
                    torch.cuda.synchronize()
                    boundary = time.monotonic()
                    _add(u.shards, h, i)
                    torch.cuda.synchronize()
                    u.fast2_timings.append(dict(
                        domain=d, backward_s=boundary - before, host_merge_s=time.monotonic() - boundary,
                        cpu_threads=torch.get_num_threads(), allocated_gib=torch.cuda.memory_allocated() / engine.GIB,
                        reserved_gib=torch.cuda.memory_reserved() / engine.GIB,
                        retries=torch.cuda.memory_stats().get("num_alloc_retries", 0),
                    ))
            torch.cuda.synchronize()
            end = time.monotonic()
        if mode == "natural":
            natural_timings = u.fast2_timings
        sess.report(mode)
        wire.send_timing(u.sock, start, end, u.clock.stats[name][1])
        u.reward_bytes = wire.transfer(u.sock, [h], True)
        del h
    u.fast2_timings = natural_timings
    return u.last_output


def _student_pass(sess, data, mode):
    u = sess.u
    output = {"loss": [], "metrics": {}, "model_output": {}}
    saved = []
    # Only unmasked references require four separate domain vectors.
    # A paired/contrast pass accumulates the signed gradient in one bank.
    partial = None if mode in FULL else bank(u.shards)
    with sess.meter.capture(mode):
        for i, d in enumerate(DOMAINS):
            stage = ("scale_mopd_" if mode == "natural" else "h35_" + mode + "_") + d
            with u.clock.phase(stage):
                item = sess.backward(sess.subset(data, i, mode), u.loss, d)
                if mode == "natural":
                    engine._append_output(output, item)
                del item
                if partial is not None:
                    _add(u.shards, partial, i)
                elif i < 3:
                    saved.append(snapshot(u.shards))
        if partial is not None:
            for s, slc, flat in blocks(u.shards):
                s.grad[slc].copy_(partial[flat])
    return output, saved


def _references(sess, mode, h):
    u = sess.u
    if mode == "natural":
        if any(m in sess.modes for m in ("self", "r3")):
            peak = max(u.clock.stats["scale_mopd_" + d][1] for d in DOMAINS)
            margin = engine._reference_guard(h, peak)
            u.details.update(p01_reference_margin_gib=margin, p01_host_banks=4)
            device = u.shards[0].grad.device
            sess.refs[mode] = h.to(device, copy=True), snapshot(u.shards, device=device)
    elif mode == "r3" or (mode == "self" and "r3" not in sess.modes):
        del sess.refs["natural"]
    elif mode in PAIRS:
        require(not sess.refs, "overlapping H35 gradient references")
        sess.refs[mode] = h, snapshot(u.shards)
    elif mode in PAIRS.values():
        del sess.refs[REFS[mode][0]]


def _merge(sess, mode, h, saved):
    from .scale_reward import merge

    u = sess.u
    with u.clock.phase("scale_merge" if mode == "natural" else "h35_merge_" + mode):
        per_layer = base._domain_layers(sess, h, saved)
        metrics, influence = merge(u.shards, sess.counts, u.lr, saved, h)
        saved.clear()
        if mode == "natural":
            u.details.update(metrics)
        domains = {}
        for d in DOMAINS:
            require(base.math_close(sum(per_layer[d]), influence[d]), "domain attribution mismatch")
            domains[d] = dict(norm=metrics["domain_norm_" + d], influence=influence[d],
                              layers=per_layer[d], dense=metrics["dense_dot_" + d],
                              expert=metrics["expert_dot_" + d])
    return domains, influence


def student_rounds(u, data, counts):
    from .scale_reward import _reserve

    _reserve(u, 4)
    sess = Session(u, data, counts, "g")
    for mode in sess.modes:
        sess.initial.restore()
        require(sess.initial.same(), "random state not restored")
        if sess.rank == 0:
            print("[h35] starting", mode, flush=True)
        dist.barrier()
        calibrated = wire.start_reward(u.sock)
        start = time.monotonic()
        current, saved = _student_pass(sess, data, mode)
        torch.cuda.synchronize()
        end = time.monotonic()
        sess.report(mode)
        times = wire.get_timing(u.sock, calibrated, start, end)
        for k, t in times.items():
            v = torch.tensor(t, device="cuda", dtype=torch.float64)
            dist.all_reduce(v, op=dist.ReduceOp.MIN if k == "scale_overlap_seconds" else dist.ReduceOp.MAX)
            times[k] = v.item()
        if mode == "natural":
            u.details.update(times)
        with u.clock.phase("scale_receive" if mode == "natural" else "h35_receive_" + mode):
            h = bank(u.shards)
            n = wire.transfer(u.sock, [h], False)
            size = int(sum_world(torch.tensor(n, dtype=torch.int64, device="cuda")).item())
            require(size == u.details["bank_bytes_per_node"], "bad gradient transfer size")
            u.details.update(scale_reward_bytes=size, scale_transport_verified=1)
        domains = {}
        if saved:
            domains, influence = _merge(sess, mode, h, saved)
        with u.clock.phase("h35_projection_" + mode):
            row = project(u.shards, h, sess.index, u.lr, {k: sess.refs[k] for k in REFS[mode]})
            row.update(times=times, domains=domains)
            if domains:
                total = sum(n * domains[d]["influence"] / 2048 for d, n in zip(DOMAINS, counts, strict=True))
                require(base.math_close(total, row["influence"]), "inconsistent weighted batch projection")
            if mode == "natural":
                output, natural = current, influence
                u.details["h35_natural_norm"] = row["g_norm"]
            if sess.rank == 0:
                for ref in REFS[mode]:
                    row["comparisons"][ref].update(
                        reference_influence=sess.rows[ref]["influence"], reference_loss=sess.rows[ref]["loss"]
                    )
            _references(sess, mode, h)
        sess.commit(mode, row)
        del h
    require(not sess.refs, "unreleased H35 gradient references")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if sess.rank == 0:
        rows = {m: sess.rows[m] for m in ROUNDS}
        result = dict(status="PASS", binding=sess.key, step=u.step, inputs=sess.info,
                      rounds=rows, summary=h35_math.assess(rows), utc=now())
        json.dumps(result, allow_nan=False)
        write(sess.root / "result.json", result)
    dist.barrier()
    return output, natural
