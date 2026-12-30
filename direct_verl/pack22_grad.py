"""Released-weight paired 2x2 diagnostic on one frozen rollout, no update.

Two cheap controls resume independently. The four mixed interventions are
one indivisible block: an interrupted block must rebuild the same grouped
reference for all four cells. Save small reference receipts, never gradients.
"""
from __future__ import annotations

import json
import os
import time

import torch
import torch.distributed as dist

from d4_teachers.common import digest, file_sha, now, read, write
from . import engine, h35_grad, pack22_math, pack22_trace, p01_grad as base, scale_engine as wire
from .gradients import DOMAINS, bank, blocks, reinforce_loss, require, snapshot, sum_world
from .p01_grad_math import layer_index, project
from .pack22_loss import CoefficientBank
from .probe import RNG

ROUNDS, CELLS = pack22_math.ROUNDS, pack22_math.CELLS
REFS = {m: () if m == "natural" else ("natural",) for m in ROUNDS}


def signature(data, step, counts, group):
    require(step == 1 and os.environ["DIRECT_P01_CASE"] == "a0"
            and tuple(counts) == pack22_trace.ZERO_COUNTS, "Expected initial balanced A0 draw")
    root, info = base.signature(data, step, counts, group)
    info.update(weight_step=0, modes=list(ROUNDS), schema=pack22_trace.ZERO_SCHEMA,
                **pack22_trace.zero_coverage(root, info))
    return root, info


def _reference(root, row):
    return root / "references" / digest(row["run"])


def _proof(root, key, mode):
    row = read(root / (mode + ".json"))
    require(row["mode"] == mode and row["binding"] == key and row["status"] == "PASS"
            and row["checksum"] == digest({k:v for k,v in row.items() if k != "checksum"}),
            "unbound pack22 receipt: " + mode)
    require(row["routes"] == {p:file_sha(root / p) for p in base._trace_files(mode)},
            "changed pack22 trace: " + mode)
    return row


def _block(rows):
    runs = {rows[m]["run"] for m in CELLS}
    require(len(runs) == 1, "mixed cells must share one reference")
    return dict(run=runs.pop(), checksums={m:rows[m]["checksum"] for m in CELLS})


def _resume(root, key):
    rows = {}
    marker = root / "factorial.json"
    for mode in ROUNDS[1:]:
        if mode in CELLS:
            if not marker.is_file():
                continue
        elif not (root / (mode + ".json")).is_file():
            continue
        row = _proof(root, key, mode)
        natural = _proof(_reference(root, row), key, "natural")
        require(row["run"] == natural["run"] and row["paired_reference"] == natural["checksum"]
                and row["comparisons"]["natural"]["reference_influence"] == natural["influence"],
                "wrong paired natural for " + mode)
        rows[mode] = row
    if marker.is_file():
        require(read(marker) == _block(rows), "invalid factorial marker")
    return rows


def _pending(flags):
    require(len(flags) == len(ROUNDS) and all(x in (0, 1) for x in flags), "invalid pack22 schedule")
    pending = [m for m, done in zip(ROUNDS, flags, strict=True) if not done]
    require("natural" in pending and sum(m in pending for m in CELLS) in (0,4),
            "split 2x2 matrix or missing reference")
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
            self.coef = CoefficientBank()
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
                                                      resumed=list(self.rows), attempt=os.environ["D4_MOPD_ATTEMPT"], run=self.run))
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

    def report(self, mode):
        trace = self.meter.finish()
        require(trace.get("status") == "PASS" and trace["mode"] == mode, "missing routing evidence")
        if self.side == "g":
            trace["k1"] = self.coef.report(mode)
            require((trace["pp"] == 1 and trace["k1"].get("rows") == 1024)
                    or (trace["pp"] == 0 and not trace["k1"]), "bad K1 coverage")
        trace["loss"], self.losses = self.losses, {}
        json.dumps(trace, allow_nan=False)
        write(self.root / f"{mode}_{self.side}_{self.rank}.json", trace)
        dist.barrier()

    def commit(self, mode, row):
        if self.rank == 0 and mode != "natural":
            row["paired_reference"] = self.rows["natural"]["checksum"]
        super().commit(mode, row)
        if self.rank == 0:
            if mode == "natural":
                archive = _reference(self.root, row)
                for path, expected in row["routes"].items():
                    write(archive / path, read(self.root / path))
                    require(file_sha(archive / path) == expected, "reference trace changed")
                write(archive / "natural.json", row)
            elif mode == CELLS[-1]:
                write(self.root / "factorial.json", _block(self.rows))
        dist.barrier()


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
        name = "pack22_reward_" + mode
        with u.clock.phase(name):
            start = time.monotonic()
            with sess.meter.capture(mode):
                if mode in CELLS:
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
    loss = sess.coef.wrap(u.loss, mode)
    with sess.meter.capture(mode):
        if mode in CELLS:
            with u.clock.phase("pack22_mixed_" + mode):
                sess.backward(data, loss, "batch")
        else:
            for i, d in enumerate(DOMAINS):
                stage = ("scale_mopd_" if mode == "natural" else "pack22_" + mode + "_") + d
                with u.clock.phase(stage):
                    item = sess.backward(sess.subset(data, i, mode), loss, d)
                    if mode == "natural":
                        engine._append_output(output, item)
                    del item
                    if i < 3:
                        saved.append(snapshot(u.shards))
    return output, saved


def _references(sess, mode, h):
    u = sess.u
    if mode == "natural" and len(sess.modes) > 1:
        peak = max(u.clock.stats["scale_mopd_" + d][1] for d in DOMAINS)
        margin = engine._reference_guard(h, peak)
        u.details.update(p01_reference_margin_gib=margin, p01_host_banks=4)
        device = u.shards[0].grad.device
        sess.refs[mode] = h.to(device, copy=True), snapshot(u.shards, device=device)
    elif mode != "natural" and mode == sess.modes[-1]:
        del sess.refs["natural"]


def student_rounds(u, data, counts):
    from .scale_reward import _reserve

    _reserve(u, 4)
    sess = Session(u, data, counts, "g")
    for mode in sess.modes:
        sess.initial.restore()
        require(sess.initial.same(), "random state not restored")
        if sess.rank == 0:
            print("[pack22] starting", mode, flush=True)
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
        with u.clock.phase("scale_receive" if mode == "natural" else "pack22_receive_" + mode):
            h = bank(u.shards)
            n = wire.transfer(u.sock, [h], False)
            size = int(sum_world(torch.tensor(n, dtype=torch.int64, device="cuda")).item())
            require(size == u.details["bank_bytes_per_node"], "bad gradient transfer size")
            u.details.update(scale_reward_bytes=size, scale_transport_verified=1)
        domains = {}
        if saved:
            domains, influence = h35_grad._merge(sess, mode, h, saved)
        with u.clock.phase("pack22_projection_" + mode):
            row = project(u.shards, h, sess.index, u.lr, {k: sess.refs[k] for k in REFS[mode]}, layer_error=True)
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
    require(not sess.refs, "unreleased pack22 gradient references")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if sess.rank == 0:
        rows = {m: sess.rows[m] for m in ROUNDS}
        result = dict(status="PASS", binding=sess.key, step=u.step, inputs=sess.info,
                      rounds=rows, summary=pack22_math.assess(rows),
                      trace=pack22_trace.validate(sess.root, rows), utc=now())
        json.dumps(result, allow_nan=False)
        write(sess.root / "result.json", result)
    dist.barrier()
    return output, natural
