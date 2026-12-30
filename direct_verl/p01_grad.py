"""Single-step diagnostic worker for an isolated copy of a Direct checkpoint."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from d4_teachers.common import digest, file_sha, read, write, now
from . import engine, scale_engine as wire
from .gradients import DOMAINS, require, bank, blocks, sum_world, snapshot, reinforce_loss
from .p01_grad_math import apply_fold, layer_index, project, assess, LAYERS
from .probe import RNG

ROUNDS = ("natural", "mixed", "self", "fixed", "r3", "x", "y", "repeat")
# Each block contains the references it needs, in addition to natural which
# must always be rebuilt for the route tables, comparisons and repeat gate.
BLOCKS = (("mixed",), ("self", "fixed"), ("r3",), ("x", "y"))
REFS = {
    "natural": (),
    "mixed": ("natural",),
    "self": ("natural",),
    "fixed": ("self", "natural"),
    "r3": ("natural",),
    "x": ("natural",),
    "y": ("x", "natural"),
    "repeat": ("natural",),
}


def directory(step):
    path = Path(os.environ["DIRECT_P01_DIR"])
    case = os.environ["DIRECT_P01_CASE"]
    require(
        case in ("a0", "a10", "a55", "b50")
        and step == int(case[1:]) + 1
        and path.is_absolute()
        and path.is_dir()
        and ".." not in path.parts
        and not (path / "grad").is_symlink(),
        "unexpected P01 identity",
    )
    return path / "grad"


def signature(data, step, counts, group):
    root = directory(step)
    h = hashlib.sha256()
    # Enforce matching inputs for restarted projections, including actual LP
    # and fold membership, not newly generated Ray request IDs.
    for name in (
        "input_ids",
        "response_mask",
        "di_domain",
        "di_fold",
        "p01_row",
        "influence_reward",
        "teacher_logprobs",
        "teacher_ids",
    ):
        t = data[name]
        if t.is_nested:
            h.update(wire._bytes(t.offsets()))
            t = t.values()
        h.update(str((name, list(t.shape), str(t.dtype))).encode())
        h.update(wire._bytes(t))
    local = torch.tensor(list(h.digest()), device="cuda", dtype=torch.uint8)
    all_ranks = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(all_ranks, local)
    sizes = []
    for i in (0, 1):
        n = torch.bincount(data["di_domain"][data["di_fold"] == i], minlength=len(DOMAINS)).to("cuda")
        dist.all_reduce(n, group=group)
        sizes.append(n.tolist())
    require(
        all(sum(row) == 1024 and min(row) > 0 for row in sizes)
        and [sum(p) for p in zip(*sizes)] == counts,
        "inconsistent diagnostic folds",
    )
    info = dict(
        case=os.environ["DIRECT_P01_CASE"],
        step=step,
        counts=counts,
        folds=sizes,
        rollout=file_sha(root.parent / "rollout" / "complete.json"),
        shards=[bytes(t.tolist()).hex() for t in all_ranks],
    )
    return root, info


def _trace_files(mode):
    return [f"{mode}_{side}_{rank}.json" for side in ("g", "h") for rank in range(8)]


def _losses(root, mode):
    """Each side emits pre-PP-scale microbatch losses on one TP peer per DP shard."""
    scores = {}
    for side in ("g", "h"):
        ranks = [read(root / f"{mode}_{side}_{i}.json") for i in range(8)]
        require(
            all(r["mode"] == mode and r["side"] == side and r["status"] == "PASS" for r in ranks),
            "misrouted training traces",
        )
        peers = [r for r in ranks if r["pp"] == 1 and r["tp"] == 0]
        require(sorted(r["dp"] for r in peers) == [0, 1], "bad loss ownership")
        names = ("batch",) if mode in ("mixed", "fixed", "coef", "both") else DOMAINS
        scores[side] = {name: sum(r["loss"][name] for r in peers) / 2 for name in names}
    return scores


def _resume(root, key):
    rows = {}
    for block in BLOCKS:
        if not all((root / f"{m}.json").is_file() for m in block):
            continue
        prior = {m: read(root / f"{m}.json") for m in block}
        # Partial reruns cannot be compared to an older half of a pair.
        if len({v["run"] for v in prior.values()}) != 1:
            continue
        for m, r in prior.items():
            require(
                r["binding"] == key
                and r["mode"] == m
                and r["status"] == "PASS"
                and r["checksum"] == digest({k: v for k, v in r.items() if k != "checksum"}),
                f"invalid {m} receipt or diagnostic inputs changed",
            )
            require(
                r["routes"] == {p: file_sha(root / p) for p in _trace_files(m)},
                f"changed {m} route evidence",
            )
        rows.update(prior)
    return rows


class Session:
    def __init__(self, actor, data, counts, side):
        from .p01_routes import RouteMeter
        from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

        self.side = side
        self.u = actor
        self.counts = counts
        self.root, self.info = signature(
            data, actor.step, counts, actor.engine.get_data_parallel_group()
        )
        self.key = digest(self.info)
        wire.check_layout(actor.sock, bytes.fromhex(self.key))
        self.folds = self.info["folds"]
        self.refs = {}
        self.rows = {}
        self.rank = dist.get_rank()
        if side == "g":
            flags = torch.zeros(len(ROUNDS), device="cuda", dtype=torch.uint8)
            if self.rank == 0:
                self.rows = _resume(self.root, self.key)
                flags.copy_(torch.tensor([int(m in self.rows) for m in ROUNDS], dtype=torch.uint8))
                self.run = now()
                write(
                    self.root / "inputs.json",
                    dict(self.info, binding=self.key, resumed=list(self.rows), run=self.run),
                )
            dist.broadcast(flags, src=0)
            mask = bytes(flags.tolist())
            actor.sock.sendall(mask)
            self.index = layer_index(actor.engine, actor.shards)
        else:
            mask = wire.recv(actor.sock, len(ROUNDS))
        self.modes = [m for m, skip in zip(ROUNDS, mask, strict=True) if not skip]
        require(self.modes[0] == "natural" and self.modes[-1] == "repeat", "bad restart sequence")
        self.meter = RouteMeter(actor.engine, data, side)
        self.initial = RNG(get_cuda_rng_tracker())
        self.losses = {}

    def backward(self, data, fn, name):
        result = self.u._backward(data, fn)
        if self.meter.pp == 1 and self.meter.tp == 0:
            output = self.u.last_output if self.side == "h" else result
            require(name not in self.losses and len(output["loss"]) > 0, "missing or repeated loss")
            self.losses[name] = math.fsum(output["loss"])
        return result

    def subset(self, data, idx, mode):
        part = engine._select(data, data["di_domain"] == idx)
        if mode in ("x", "y"):
            i = int(mode == "y")
            apply_fold(part, i, self.counts, self.folds[i], self.side == "h")
        return part

    def report(self, mode):
        routing = self.meter.finish()
        require(routing.get("status") == "PASS", f"routing rejected {mode} {self.side}")
        routing["loss"], self.losses = self.losses, {}
        json.dumps(routing, allow_nan=False)
        write(self.root / f"{mode}_{self.side}_{self.rank}.json", routing)
        dist.barrier()

    def commit(self, mode, row):
        if self.rank == 0:
            row.update(
                status="PASS",
                mode=mode,
                binding=self.key,
                run=self.run,
                utc=now(),
                loss=_losses(self.root, mode),
                routes={p: file_sha(self.root / p) for p in _trace_files(mode)},
            )
            json.dumps(row, allow_nan=False)
            row["checksum"] = digest(row)
            write(self.root / f"{mode}.json", row)
            print("[p01] completed", mode, row["influence"], flush=True)
            self.rows[mode] = row
        dist.barrier()


def reward_rounds(u, data, counts):
    sess = Session(u, data, counts, "h")
    for mode in sess.modes:
        sess.initial.restore()
        require(sess.initial.same(), "random state not restored")
        wire.wait_for_signal(u.sock)
        name = "p01_reward_" + mode
        with u.clock.phase(name):
            start = time.monotonic()
            with sess.meter.capture(mode):
                if mode in ("mixed", "fixed"):
                    sess.backward(data, reinforce_loss, "batch")
                    h = snapshot(u.shards)
                else:
                    u.fast2_timings = []
                    h = bank(u.shards)
                    for i, d in enumerate(DOMAINS):
                        torch.cuda.synchronize()
                        before = time.monotonic()
                        sess.backward(sess.subset(data, i, mode), reinforce_loss, d)
                        torch.cuda.synchronize()
                        boundary = time.monotonic()
                        for s, l, j in blocks(u.shards):
                            if i == 0:
                                h[j].copy_(s.grad[l])
                            else:
                                h[j].add_(s.grad[l].cpu())
                        torch.cuda.synchronize()
                        u.fast2_timings.append(
                            dict(
                                domain=d,
                                backward_s=boundary - before,
                                host_merge_s=time.monotonic() - boundary,
                                cpu_threads=torch.get_num_threads(),
                                allocated_gib=torch.cuda.memory_allocated() / engine.GIB,
                                reserved_gib=torch.cuda.memory_reserved() / engine.GIB,
                                retries=torch.cuda.memory_stats().get("num_alloc_retries", 0),
                            )
                        )
            torch.cuda.synchronize()
            end = time.monotonic()
        sess.report(mode)
        wire.send_timing(u.sock, start, end, u.clock.stats[name][1])
        u.reward_bytes = wire.transfer(u.sock, [h], True)
        del h
    return u.last_output


def _student_pass(sess, data, mode):
    u = sess.u
    output = {"loss": [], "metrics": {}, "model_output": {}}
    grouped = mode not in ("mixed", "fixed")
    # For X/Y only the merged vectors are used. Accumulate one bank directly
    # so keeping X on the host during Y needs at most three host banks.
    halves = mode in ("x", "y")
    saved = []
    partial = bank(u.shards) if halves else None
    with sess.meter.capture(mode):
        if grouped:
            for i, d in enumerate(DOMAINS):
                stage = ("scale_mopd_" if mode == "repeat" else "p01_" + mode + "_") + d
                with u.clock.phase(stage):
                    item = sess.backward(sess.subset(data, i, mode), u.loss, d)
                    if mode == "repeat":
                        engine._append_output(output, item)
                    del item
                    if halves:
                        for s, l, j in blocks(u.shards):
                            if i == 0:
                                partial[j].copy_(s.grad[l])
                            else:
                                partial[j].add_(s.grad[l].cpu())
                    elif i < 3:
                        saved.append(snapshot(u.shards))
            if halves:
                for s, l, j in blocks(u.shards):
                    s.grad[l].copy_(partial[j])
        else:
            sess.backward(data, u.loss, "batch")
    return output, saved


@torch.no_grad()
def _domain_layers(sess, h, saved):
    u = sess.u
    acc = torch.zeros((4, LAYERS + 1), device="cuda", dtype=torch.float64)
    for s, l, j in blocks(u.shards):
        if s.unique:
            a = h[j].to("cuda")
            layer, _ = sess.index[id(s.param)]
            for k in range(4):
                g = saved[k][j].to("cuda") if k < 3 else s.grad[l]
                acc[k, layer] += (a * g).sum(dtype=torch.float64)
    return {
        d: [v * u.lr * 2048 / n for v in values]
        for d, n, values in zip(DOMAINS, sess.counts, sum_world(acc).tolist(), strict=True)
    }


def _reference_pair(u, mode, h):
    """Only the long-lived natural pair shares the student GPUs with backward."""
    require(mode in ("natural", "self", "x"), "unexpected reference mode")
    if mode != "natural":
        return h, snapshot(u.shards)
    # Natural has just executed all four domains without references. Budget
    # its maximum activation peak again plus both full FP32 shards and 8 GiB.
    peak = max(u.clock.stats["p01_natural_" + d][1] for d in DOMAINS)
    margin = engine._reference_guard(h, peak)
    device = u.shards[0].grad.device
    u.details.update(p01_reference_margin_gib=margin, p01_host_banks=4)
    if dist.get_rank() == 0:
        print("[p01] natural references", device, "min extra GiB", margin, flush=True)
    return h.to(device, copy=True), snapshot(u.shards, device=device)


def student_rounds(u, data, counts):
    from .scale_reward import merge, _reserve

    # Three domain snapshots and h. self/fixed and x/y never keep the
    # paired CPU references at the same time as three domain snapshots.
    _reserve(u, 4)
    sess = Session(u, data, counts, "g")
    for mode in sess.modes:
        sess.initial.restore()
        require(sess.initial.same(), "random state not restored")
        if sess.rank == 0:
            print("[p01] starting", mode, flush=True)
        dist.barrier()
        calibrated = wire.start_reward(u.sock)
        start = time.monotonic()
        output, saved = _student_pass(sess, data, mode)
        torch.cuda.synchronize()
        end = time.monotonic()
        sess.report(mode)
        times = wire.get_timing(u.sock, calibrated, start, end)
        for k, t in times.items():
            v = torch.tensor(t, device="cuda", dtype=torch.float64)
            dist.all_reduce(
                v, op=dist.ReduceOp.MIN if k == "scale_overlap_seconds" else dist.ReduceOp.MAX
            )
            times[k] = v.item()
        u.details.update(times)
        with u.clock.phase("scale_receive"):
            h = bank(u.shards)
            n = wire.transfer(u.sock, [h], False)
            size = int(sum_world(torch.tensor(n, dtype=torch.int64, device="cuda")).item())
            require(size == u.details["bank_bytes_per_node"], "bad gradient transfer size")
            u.details.update(scale_reward_bytes=size, scale_transport_verified=1)
        domains = {}
        if saved:
            with u.clock.phase("scale_merge"):
                per_layer = _domain_layers(sess, h, saved)
                metrics, influence = merge(u.shards, counts, u.lr, saved, h)
                u.details.update(metrics)
                saved.clear()
                for d in DOMAINS:
                    require(math_close(sum(per_layer[d]), influence[d]), "domain attribution mismatch")
                    domains[d] = dict(
                        norm=metrics["domain_norm_" + d],
                        influence=influence[d],
                        layers=per_layer[d],
                        dense=metrics["dense_dot_" + d],
                        expert=metrics["expert_dot_" + d],
                    )
        with u.clock.phase("p01_projection_" + mode):
            row = project(u.shards, h, sess.index, u.lr, {k: sess.refs[k] for k in REFS[mode]})
            row.update(times=times, domains=domains)
            if domains:
                total = sum(
                    n * domains[d]["influence"] / 2048 for d, n in zip(DOMAINS, counts, strict=True)
                )
                require(math_close(total, row["influence"]), "inconsistent weighted batch projection")
            for ref in REFS[mode]:
                if sess.rank == 0:
                    row["comparisons"][ref]["reference_influence"] = sess.rows[ref]["influence"]
                    row["comparisons"][ref]["reference_loss"] = sess.rows[ref]["loss"]
                    if domains and sess.rows[ref]["domains"]:
                        row["comparisons"][ref]["domain_difference"] = {
                            d: domains[d]["influence"] - sess.rows[ref]["domains"][d]["influence"]
                            for d in DOMAINS
                        }
            if mode in ("natural", "self", "x"):
                sess.refs[mode] = _reference_pair(u, mode, h)
            elif mode in ("fixed", "y"):
                del sess.refs["self" if mode == "fixed" else "x"]
        sess.commit(mode, row)
        if mode == "repeat":
            u.p01_reward = h
        del h
    sess.refs.clear()
    # The natural pair must be gone before AdamW is reloaded. Only the
    # repeat h remains on CPU for the actual displacement projection.
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if sess.rank == 0:
        u.p01_result = dict(
            status="PENDING_ADAM",
            binding=sess.key,
            step=u.step,
            inputs=sess.info,
            rounds=sess.rows,
            summary=assess(sess.rows),
        )
    dist.barrier()
    return output, influence


def math_close(a, b):
    return abs(a - b) <= 1e-9 + 1e-5 * max(abs(a), abs(b))


def finish(u, adam):
    if dist.get_rank() == 0:
        row = u.p01_result
        raw = row["rounds"]["repeat"]["influence"]
        require(math_close(adam["clipped"], raw * adam["clip_factor"]), "clipping projection mismatch")
        row.update(status="PASS", adam=dict(adam, raw=raw), utc=now())
        json.dumps(row, allow_nan=False)
        write(directory(u.step) / "result.json", row)
    dist.barrier()
