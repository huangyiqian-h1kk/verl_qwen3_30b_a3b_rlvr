"""One isolated A55 -> A56 replay with two actor-only REINFORCE replicas.

Ranks on N1 publish their parked Megatron weights to the same ranks on N2/N3
before rollout. N3 can begin on verifier completion. N2 must wait for the
teacher release. Whole domains are assigned once, keeping the native DP
partitions and fixed macro denominator. Only N1 calls Adam or the scheduler.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import struct
import time
import traceback
from types import SimpleNamespace

import torch
import torch.distributed as dist

from . import engine, scale_engine as wire, scale_reward as shared
from .gradients import (BATCH, DOMAINS, bank, blocks, inventory, reinforce_loss, require,
                        shards_for, snapshot, squared_norm, sum_world)
from .probe import RNG

_NODES = (2, 3)
_FILE = "triple_reward_56.json"


def _check(c):
    require(c.get("triple_probe") is True and c.get("dual_recovery", False) is False
            and not c.get("dual_training") and c.direct_arm == "a" and c.scale_nodes == 3
            and (c.segment_start, c.segment_limit) == (55, 56), "expected isolated A55 triple probe")


def partition(tokens):
    """Closest whole-domain bipartition. Give the heavier share to the early starter."""
    require(len(tokens) == len(DOMAINS) and all(type(n) is int and n > 0 for n in tokens),
            "missing domain work")
    target = sum(tokens)
    candidates = []
    for mask in range(1, (1 << len(tokens)) - 1):
        work = sum(n for i, n in enumerate(tokens) if mask & (1 << i))
        if work * 2 >= target:
            candidates.append((work, mask))
    _, heavier = min(candidates)
    return {node: [d for d in range(len(tokens)) if bool(heavier & (1 << d)) == (node == 3)]
            for node in _NODES}


def _plan(u, data):
    lengths = data["input_ids"].offsets().diff().to(device="cuda", dtype=torch.int64)
    codes = data["di_domain"].to("cuda")
    work = torch.stack([lengths[codes == i].sum() for i in range(len(DOMAINS))])
    dist.all_reduce(work, group=u.engine.get_data_parallel_group())
    tokens = work.tolist()
    named = [(f"{i}.{key}", p) for i, module in enumerate(u.engine.module)
             for key, p in module.named_parameters()]
    fingerprint = wire.fingerprint(data, dist.get_rank(), u.step, u.engine.get_data_parallel_rank(),
                                   named, u.shards)
    return tokens, partition(tokens), fingerprint


def _proof(fingerprint, node, domains):
    # A gradient from the right rank with the wrong assignment must fail too.
    return hashlib.sha256(fingerprint + bytes([node, *domains])).digest()


def _weights(actor, sock, node, source):
    """Transfer only named weights, via contiguous CPU views of offloaded DDP buffers.

    Match tensor names, shapes, dtype and rank before writing a byte. Never
    reload optimizer state or use GPU space on a sleeping inference worker.
    """
    shared._parked(actor)
    layout, tensors = [], []
    for i, module in enumerate(actor.module):
        mapping = {}
        for buf in [*module.buffers, *module.expert_parallel_buffers]:
            host = buf.param_data.cpu_data.view(-1)
            for p, bounds in buf.param_index_map.items():
                a, b = bounds[:2]
                require(0 <= a < b <= host.numel() and b - a == p.numel() and p not in mapping
                        and host.dtype == p.dtype, "invalid offloaded parameter layout")
                mapping[p] = host[a:b]
        for name, p in module.named_parameters():
            require(p in mapping and p.requires_grad and p.is_contiguous(), "unmapped actor parameter")
            layout.append((i, name, list(p.shape), str(p.dtype)))
            tensors.append(mapping.pop(p))
        require(not mapping, "unaccounted DDP weight")
    identity = (node, 55, dist.get_rank(), actor.get_data_parallel_rank(), layout)
    wire.check_layout(sock, hashlib.sha256(json.dumps(identity).encode()).digest())
    return wire.transfer(sock, tensors, source)


def _receive(sock, digest, out):
    # CPU only, on a background thread. The peer starts its backward without
    # any prompt from this thread. Three pings just before return align clocks.
    error, offset = wire.start_reward(sock)
    begin, end, peak = struct.unpack("!ddd", wire.recv(sock, 24))
    require(0 < begin < end and peak > 0 and end - begin > 2 * error, "bad reward clock")
    wire.check_layout(sock, digest)
    start = time.monotonic()
    size = wire.transfer(sock, [out], False)
    return dict(start=begin + offset + error, end=end + offset - error, seconds=end - begin,
                peak=peak, error=error, size=size, transfer=time.monotonic() - start)


def _timings(times, start, end):
    a, b = times[2], times[3]
    common = max(0., min(a["end"], b["end"]) - max(a["start"], b["start"]))
    overlap = sum(max(0., min(r["end"], end) - max(r["start"], start)) for r in times.values())
    overlap -= max(0., min(a["end"], b["end"], end) - max(a["start"], b["start"], start))
    result = dict(scale_mopd_seconds=end-start,
                  scale_reward_seconds=a["seconds"] + b["seconds"] - common,
                  scale_overlap_seconds=overlap, triple_overlap_seconds=common,
                  triple_early_seconds=start-b["start"], triple_headstart_seconds=a["start"]-b["start"],
                  scale_clock_uncertainty=max(a["error"], b["error"]),
                  scale_reward_peak_gib=max(a["peak"], b["peak"]),
                  scale_receive_seconds=max(a["transfer"], b["transfer"]))
    for node, row in times.items():
        result[f"triple_n{node}_seconds"] = row["seconds"]
        result[f"triple_n{node}_transfer_seconds"] = row["transfer"]
    return result


def _maxima(details, minima=()):
    device = torch.tensor(list(details.values()), dtype=torch.float64, device="cuda")
    sign = torch.tensor([-1 if k in minima else 1 for k in details], device="cuda")
    device *= sign
    dist.all_reduce(device, op=dist.ReduceOp.MAX)
    return dict(zip(details, (device * sign).tolist(), strict=True))


@contextmanager
def _reward_sync(config, node, domain):
    """Give NCCL the unused allocator segments on the teacher-sharing node.

    Megatron reaches this hook after the final microbatch of this domain,
    immediately before finish_grad_sync. Live gradients stay in their native
    buffers. Include the release time in the measured backward interval.
    """
    record = {}
    if node != 2:
        yield record
        return
    original = config.finalize_model_grads_func
    require(callable(original), "missing native gradient finalizer")

    def finalize(*args, **kwargs):
        require(not record, "repeated reward gradient finalization")
        torch.cuda.synchronize()
        record["free_before"] = torch.cuda.mem_get_info()[0]
        record["reserved_before"] = torch.cuda.memory_reserved()
        torch.cuda.empty_cache()
        record["free_after"] = torch.cuda.mem_get_info()[0]
        record["reserved_after"] = torch.cuda.memory_reserved()
        record["allocated"] = torch.cuda.memory_allocated()
        print(f"[triple] N2 rank={dist.get_rank()} {domain} before gradient sync bytes={record}", flush=True)
        return original(*args, **kwargs)

    config.finalize_model_grads_func = finalize
    try:
        yield record
        require(bool(record), "reward gradient finalization bypassed")
    finally:
        config.finalize_model_grads_func = original


class Reward(shared.Reward):
    """Evaluate whole domains. Each local gradient already includes 1/4."""
    def __init__(self, actor, node, weight_bytes):
        super().__init__(actor, 56, None)
        self.node = node
        self.weight_bytes = weight_bytes
        self.fast2_probe = True  # discard each processed domain output before the next pass

    def train(self, data, loss_function):
        from verl.utils import tensordict_utils as tu

        require(self.entered and not self.called and len(data) == BATCH // 2
                and tu.get(data, "global_batch_size") == BATCH and tu.get(data, "use_dynamic_bsz")
                and tu.get(data, "max_token_len_per_gpu") == 65536
                and self.engine.get_data_parallel_size() == 2
                and not self.engine.engine_config.dynamic_context_parallel
                and self.engine.tf_config.finalize_model_grads_func is not None, "wrong reward engine")
        self.called = True
        self.shards = shards_for(self.engine.optimizer)
        self.details.update(inventory(self.shards))
        self.details.update(engine._memory_guard(self.shards, False))
        data, self.counts = engine._draw(data, self.engine.get_data_parallel_group())
        self.tokens, plan, fingerprint = _plan(self, data)
        self.domains = plan[self.node]
        self.digest = _proof(fingerprint, self.node, self.domains)
        self.partial = bank(self.shards)
        self.reward_bytes = self.partial.numel() * self.partial.element_size()
        self.timings = []
        with self.clock.phase("reward_macro"):
            self.start = time.monotonic()
            for j, d in enumerate(self.domains):
                before = time.monotonic()
                with _reward_sync(self.engine.tf_config, self.node, DOMAINS[d]) as memory:
                    self._backward(engine._select(data, data["di_domain"] == d), reinforce_loss)
                torch.cuda.synchronize()
                boundary = time.monotonic()
                for shard, local, flat in blocks(self.shards):
                    if j == 0:
                        self.partial[flat].copy_(shard.grad[local])
                    else:
                        self.partial[flat].add_(shard.grad[local].cpu())
                torch.cuda.synchronize()
                self.timings.append(dict(domain=DOMAINS[d], sync_memory_bytes=memory, backward_s=boundary-before,
                                         host_merge_s=time.monotonic()-boundary))
            self.end = time.monotonic()
        return self.last_output

    def finish(self, sock, row):
        # The model and gradients have already been parked. Send the CPU sum
        # only after the student signals that the receive buffers are ready.
        wire.wait_for_signal(sock)
        peak = self.clock.stats["reward_macro"][1]
        wire.send_timing(sock, self.start, self.end, peak)
        wire.check_layout(sock, self.digest)
        require(wire.transfer(sock, [self.partial], True) == self.reward_bytes, "bad reward payload")
        row.update(node=self.node, domains=self.domains, counts=self.counts, tokens=self.tokens,
                   seconds=self.end-self.start, peak_gib=peak, timings=self.timings,
                   sha256=self.digest.hex(), offload=shared._parked(self.engine))
        return row


class Student(engine.ActorUpdate):
    def __init__(self, actor, sockets, sizes):
        super().__init__(actor, 56, False)
        self.sockets, self.sizes = sockets, sizes
        self.serial_h = None

    def _macro(self, data):
        require(self.serial_h is None, "repeated serial reference")
        self.serial_h = super()._macro(data)
        return self.serial_h

    def _control(self, data, counts, initial, h, influence):
        """Replay the serial algorithm *after* the concurrent interval, before Adam."""
        dist.barrier()
        torch.cuda.synchronize()
        started = time.monotonic()
        parallel = snapshot(self.shards)
        after = RNG(self.tracker)
        initial.restore()
        serial_out, scores = super()._grouped(data, counts, "serial")
        del serial_out
        require(after.same(), "parallel training changed the actor RNG state")
        torch.cuda.synchronize()
        boundary = time.monotonic()
        # Keep the legacy error denominator: the serial baseline norm.
        self.details["scale_reward_relative"] = shared._compare_macro(self.shards, h, self.serial_h)
        self.serial_h = None
        serial = snapshot(self.shards)
        for shard, local, flat in blocks(self.shards):
            shard.grad[local].copy_(parallel[flat])
        del parallel
        self.details["scale_merged_relative"] = squared_norm(self.shards, serial)[1]
        del serial
        peak = max(abs(x) for x in scores.values())
        require(peak > 0, "empty reference influence")
        self.details["scale_influence_relative"] = max(abs(influence[d]-scores[d]) for d in DOMAINS)/peak
        for key, limit in wire.LIMITS.items():
            require(0 <= self.details[key] <= limit, f"{key}={self.details[key]} exceeds {limit}")
        self.details.update({"triple_serial_influence_" + d: scores[d] for d in DOMAINS})
        torch.cuda.synchronize()
        self.details.update(_maxima(dict(scale_reference_seconds=boundary-started,
                                         scale_comparison_seconds=time.monotonic()-boundary)))

    def _grouped(self, data, counts, tag, *, reward=True):
        require(tag == "direct" and reward, "unexpected triple mode")
        shared._reserve(self, 5)
        tokens, plan, fingerprint = _plan(self, data)
        self.details.update(scale_weight_step=55, scale_baseline=1, scale_training=0,
                            scale_reward_world=16, scale_reward_optimizer_steps=0,
                            scale_reward_scheduler_steps=0, triple_probe=1)
        self.details.update({"triple_tokens_" + d: n for d, n in zip(DOMAINS, tokens, strict=True)})
        initial = RNG(self.tracker)
        output = {"loss": [], "metrics": {}, "model_output": {}}
        saved = []
        halves = {n: bank(self.shards) for n in _NODES}
        with ThreadPoolExecutor(max_workers=2) as executor:
            pending = {n: executor.submit(_receive, self.sockets[n], _proof(fingerprint, n, plan[n]),
                                          halves[n]) for n in _NODES}
            try:
                start = time.monotonic()
                for d, name in enumerate(DOMAINS):
                    with self.clock.phase("scale_mopd_" + name):
                        item = self._backward(engine._select(data, data["di_domain"] == d), self.loss)
                        engine._append_output(output, item)
                        del item
                        if d < len(DOMAINS)-1:
                            saved.append(snapshot(self.shards))
                end = time.monotonic()
                with self.clock.phase("scale_wait"):
                    times = {n: pending[n].result() for n in _NODES}
            except BaseException:
                import socket
                for sock in self.sockets.values():
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                raise
        minima = ("scale_overlap_seconds", "triple_overlap_seconds",
                  "triple_early_seconds", "triple_headstart_seconds")
        self.details.update(_maxima(_timings(times, start, end), minima))
        sums = sum_world(torch.tensor([self.sizes[n] for n in _NODES] + [times[n]["size"] for n in _NODES],
                                      device="cuda", dtype=torch.int64)).tolist()
        require(sums[0] == sums[1] > 0 and sums[2] == sums[3] == self.details["bank_bytes_per_node"],
                "wrong transmitted sizes")
        self.details.update(scale_weight_bytes=sum(sums[:2]), scale_reward_bytes=sum(sums[2:]),
                            scale_transport_verified=1)
        with self.clock.phase("scale_merge"):
            h = halves.pop(2)
            h.add_(halves.pop(3))
            metrics, influence = shared.merge(self.shards, counts, self.lr, saved, h)
            self.details.update(metrics)
            del saved, pending
        self._control(data, counts, initial, h, influence)
        return output, influence


def _check_step(worker, data):
    require(not worker.enable_routing_replay and not hasattr(worker, "triple_entered")
            and hasattr(worker, "triple_channels") and "di_aligned_probe" not in data
            and (data["di_step"] == 56).all().item() and not data["di_probe"].any().item(),
            "wrong or repeated triple update")
    worker.triple_entered = True


def install_worker(runner):
    import ray
    from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
    from verl.trainer.ppo.ray_trainer import Role
    from verl.workers.engine_workers import ActorRolloutRefWorker

    class StudentWorker(ActorRolloutRefWorker):
        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def publish_triple(self, endpoints):
            rank = dist.get_rank()
            require(not hasattr(self, "triple_channels") and set(endpoints) == set(_NODES),
                    "unexpected triple publication")
            start = time.monotonic()
            with ExitStack() as stack:
                self.triple_sockets, self.triple_sizes = {}, {}
                for node in _NODES:
                    sock = stack.enter_context(wire.channel(endpoints[node][rank], 55, rank))
                    self.triple_sizes[node] = _weights(self.actor.engine, sock, node, True)
                    self.triple_sockets[node] = sock
                self.triple_channels = stack.pop_all()
            self.triple_sync_seconds = time.monotonic()-start
            return dict(rank=rank, sizes=[self.triple_sizes[n] for n in _NODES],
                        seconds=self.triple_sync_seconds)

        @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
        def update_actor(self, data):
            with self.triple_channels:
                _check_step(self, data)
                u = Student(self.actor.engine, self.triple_sockets, self.triple_sizes)
                u.details.update(_maxima(dict(scale_sync_seconds=self.triple_sync_seconds)))
                return u.run(super().update_actor, data)

    require(Role.ActorRollout in runner.role_worker_mapping
            and Role.ActorRolloutRef not in runner.role_worker_mapping, "unexpected actor role")
    runner.role_worker_mapping[Role.ActorRollout] = ray.remote(StudentWorker)


def _reward_class():
    import ray
    from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
    from verl.workers.engine_workers import ActorRolloutRefWorker

    dispatch = make_nd_compute_dataproto_dispatch_fn(mesh_name="actor")
    dispatch["collect_fn"] = lambda wg, refs: refs

    class RewardWorker(ActorRolloutRefWorker):
        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def prepare_triple(self, node):
            require(node in _NODES and not hasattr(self, "triple_node"), "repeated reward group")
            torch.set_num_threads(1)
            self.triple_node = node
            return shared._parked(self.actor.engine)

        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def open_triple(self):
            require(not hasattr(self, "triple_listener"), "repeated triple sync")
            self.triple_listener, self.endpoint = wire.listen(ray.util.get_node_ip_address(), 55, dist.get_rank())
            return self.endpoint

        @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
        def pull_triple(self):
            rank = dist.get_rank()
            with self.triple_listener, ExitStack() as stack:
                self.sock = stack.enter_context(wire.channel(self.endpoint, 55, rank, self.triple_listener))
                self.size = _weights(self.actor.engine, self.sock, self.triple_node, False)
                self.triple_channels = stack.pop_all()
            return dict(rank=rank, node=self.triple_node, size=self.size)

        @register(dispatch_mode=dispatch, blocking=False)
        def triple_backward(self, data):
            with self.triple_channels:
                _check_step(self, data)
                torch.set_num_threads(1)
                u = Reward(self.actor.engine, self.triple_node, self.size)
                try:
                    row = u.backward_only(super().update_actor, data)
                except Exception:
                    # N1 may report a secondary connection reset before Ray
                    # retrieves this worker's exception. Keep the source trace.
                    print(f"[triple] N{self.triple_node} rank={dist.get_rank()} reward failed", flush=True)
                    traceback.print_exc()
                    raise
                del u.last_output
                return u.finish(self.sock, row)

    return ray.remote(RewardWorker)


def init_replica(trainer):
    import ray
    from verl.single_controller.ray.base import RayClassWithInitArgs
    from d3_verl.topology import _worker_location

    c, runtime = trainer.config, trainer.phase_runtime
    _check(c.mopd)
    runtime.assert_training_ready()
    manager = trainer.checkpoint_manager
    require(len(manager.replicas) == 6 and not hasattr(trainer, "triple_groups"),
            "expected six sleeping rollout replicas")
    trainer.triple_groups = {}
    for node, name in zip(_NODES, ("teacher_pool", "reward_pool"), strict=True):
        pool = trainer.resource_pool_manager.resource_pool_dict[name]
        require(pool.world_size == 8 and pool.pgs and pool.max_colocate_count >= (3 if node == 2 else 2)
                and (node != 2 or runtime.teachers.resource_pool is pool), "missing shared pool slot")
        cls = RayClassWithInitArgs(cls=_reward_class(), config=c.actor_rollout_ref,
                                   distillation_config=c.get("distillation"), role="actor")
        worker = trainer.ray_worker_group_cls(resource_pool=pool, ray_cls_with_init=cls,
                                               device_name=trainer.device_name)
        witnesses = [w for r in manager.replicas[2*node-2:2*node] for w in r.workers]
        require(len(witnesses) == worker.world_size == trainer.actor_rollout_wg.world_size == 8,
                "expected two TP4 replicas per node")
        devices = ray.get([w.__ray_call__.remote(_worker_location) for w in
                           list(worker.workers)+witnesses+list(trainer.actor_rollout_wg.workers)], timeout=120)
        shared.check_placement(devices)
        runtime.recorder.event("reward_replica", "VERIFIED", node=node, devices=devices[:8])
        with runtime.recorder.stage("reward_replica_init", node=node):
            worker.init_model()
            rows = worker.prepare_triple(node)
            shared._check_parked(rows)
            runtime.assert_training_ready()
            runtime.recorder.event("triple_reward_idle", "VERIFIED", node=node, step=55, workers=rows)
        trainer.triple_groups[node] = worker


def sync(trainer):
    """Publish the actual loaded A55 model once, before rollout or old-LP."""
    import ray

    runtime = trainer.phase_runtime
    _check(trainer.config.mopd)
    runtime.assert_training_ready()
    require(trainer.global_steps == 55 and not hasattr(trainer, "triple_sync"), "stale triple load")
    begin = time.monotonic()
    endpoints = {n: tuple(trainer.triple_groups[n].open_triple()) for n in _NODES}
    require(all([ep[:2] for ep in endpoints[n]] == [(55, i) for i in range(8)] for n in _NODES),
            "incorrect triple rank mapping")
    pending = {n: trainer.triple_groups[n].pull_triple() for n in _NODES}
    rows = trainer.actor_rollout_wg.publish_triple(endpoints)
    require([r["rank"] for r in rows] == list(range(8)), "missing triple publisher")
    for index, n in enumerate(_NODES):
        received = ray.get(pending[n], timeout=180)
        require(received == [dict(rank=r["rank"], node=n, size=r["sizes"][index]) for r in rows],
                "incomplete triple model copy")
    trainer.triple_sync = dict(step=55, seconds=time.monotonic()-begin, workers=rows)
    runtime.recorder.event("triple_weight_sync", "VERIFIED", **trainer.triple_sync)


def _proxy(trainer, callback):
    return SimpleNamespace(config=trainer.config, distillation_config=trainer.distillation_config,
                           actor_rollout_wg=SimpleNamespace(update_actor=callback))


def start(trainer, batch):
    """Async N3 dispatch during teacher scoring, using native unpadding and DP dispatch.

    The temporary proxy avoids touching the live trainer that is simultaneously
    computing old log probabilities on N1. No teacher or old LP is needed here.
    """
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.utils import tensordict_utils as tu

    runtime = trainer.phase_runtime
    _check(trainer.config.mopd)
    require(runtime.state == "SCORING" and runtime.checkpoint.student_asleep
            and runtime.checkpoint.published_step == trainer.triple_sync["step"] == 55
            and trainer.global_steps == 56 and not hasattr(trainer, "triple_early"),
            "out-of-order early reward")
    view = replace(batch, meta_info=dict(batch.meta_info))

    def dispatch(data):
        require(not tu.get(data, "distillation_use_topk") and not tu.get(data, "distillation_only"),
                "early reward must not depend on teacher scores")
        refs = trainer.triple_groups[3].triple_backward(data)
        require(len(refs) == 8, "missing early dispatch")
        trainer.triple_early = refs
        runtime.recorder.event("triple_reward_dispatch", "VERIFIED", node=3, step=56)
        # Discard the proxy return. The caller waits on the actual eight
        # references below; no placeholder metrics enter training or receipts.
        return tu.get_tensordict(tensor_dict={}, non_tensor_dict={"metrics": {"mfu": None}})

    RayPPOTrainer._update_actor(_proxy(trainer, dispatch), view)


def update(trainer, batch):
    """Schedule N2 only after verified teacher offload and N1 on the same TensorDict."""
    import ray
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from d4_teachers.common import write

    runtime, c = trainer.phase_runtime, trainer.config.mopd
    _check(c)
    runtime.assert_training_ready()
    require(trainer.global_steps == 56 and trainer.checkpoint_manager.published_step == 55
            and not (trainer.folder / _FILE).exists(), "wrong triple update")
    pending = {3: trainer.triple_early}

    def dispatch(data):
        runtime.assert_training_ready()
        pending[2] = trainer.triple_groups[2].triple_backward(data)
        runtime.recorder.event("triple_reward_dispatch", "VERIFIED", node=2, step=56)
        return trainer.actor_rollout_wg.update_actor(data)

    result = RayPPOTrainer._update_actor(_proxy(trainer, dispatch), batch)
    metrics = engine.read_result(result)["metrics"]
    groups = []
    for n in _NODES:
        rows = sorted(ray.get(pending[n], timeout=180), key=lambda r: r["rank"])
        idle = [r["offload"] for r in rows]
        shared._check_parked(idle)
        runtime.recorder.event("triple_reward_idle", "VERIFIED", node=n, step=56, workers=idle)
        groups.append(dict(node=n, workers=rows))
    runtime.assert_training_ready()
    proof = dict(identity=c.identity, step=56, sync=trainer.triple_sync, groups=groups, metrics=metrics)
    write(trainer.folder / _FILE, proof)
    _validate(proof, c.identity)
    return result


def verify_metrics(m, step):
    require(step == 56 and all(type(v) in (int, float) and math.isfinite(v) for v in m.values()),
            "nonfinite or wrong triple update")
    keys = dict(triple_probe=1, step=56, world_size=8, verified=1, probe=0,
                optimizer_steps=1, scheduler_steps=1, scale_reward_world=16,
                scale_reward_optimizer_steps=0, scale_reward_scheduler_steps=0,
                scale_transport_verified=1, scale_weight_step=55, scale_baseline=1, scale_training=0)
    require(all(m.get(k) == v for k, v in keys.items()) and m["bank_bytes_per_node"] > 0
            and m["scale_reward_bytes"] == 2 * m["bank_bytes_per_node"] and m["scale_weight_bytes"] > 0,
            "wrong triple topology or transport")
    for prefix in ("scale_sync", "scale_reference", "scale_comparison", "scale_mopd", "scale_reward",
                   "scale_receive", "scale_merge", "serial_reinforce", "triple_n2", "triple_n3",
                   "triple_n2_transfer", "triple_n3_transfer"):
        require(m[prefix+"_seconds"] > 0, "missing timing for " + prefix)
    require(m["scale_reward_peak_gib"] > 0 and m["scale_clock_uncertainty"] >= 0
            and 0 < m["scale_overlap_seconds"] <= min(m["scale_reward_seconds"], m["scale_mopd_seconds"]) + .001
            and 0 < m["triple_overlap_seconds"] <= min(m["triple_n2_seconds"], m["triple_n3_seconds"]) + .001
            and m["triple_early_seconds"] > 0 and m["triple_headstart_seconds"] > 0,
            "unconfirmed triple backward overlap")
    counts = [m["prompts_" + d] for d in DOMAINS]
    require(sum(counts) == BATCH and all(n >= 4 and int(n) == n for n in counts),
            "wrong triple batch")
    for d in DOMAINS:
        require(m["scale_mopd_" + d + "_seconds"] > 0 and m["serial_" + d + "_seconds"] > 0
                and m["prompts_" + d] < m["triple_tokens_" + d] <= 65536 * m["prompts_" + d],
                "unverified domain work")
    ref = {d: m["triple_serial_influence_" + d] for d in DOMAINS}
    peak = max(map(abs, ref.values()))
    require(peak > 0 and math.isclose(m["scale_influence_relative"],
            max(abs(m["influence_" + d]-ref[d]) for d in DOMAINS)/peak, rel_tol=1e-6, abs_tol=1e-10)
            and all(0 <= m.get(k, -1) <= limit for k, limit in wire.LIMITS.items()),
            "serial triple disagreement")
    return True


def _validate(proof, identity):
    m, sync, groups = proof["metrics"], proof["sync"], proof["groups"]
    verify_metrics(m, proof["step"])
    require(proof["identity"] == identity and sync["step"] == 55 and 0 < sync["seconds"] < math.inf
            and [r["rank"] for r in sync["workers"]] == list(range(8))
            and [g["node"] for g in groups] == list(_NODES), "incomplete triple receipt")
    require(all(0 < r["seconds"] <= sync["seconds"] + .01 and len(r["sizes"]) == 2
                and r["sizes"][0] == r["sizes"][1] > 0 for r in sync["workers"])
            and sum(sum(r["sizes"]) for r in sync["workers"]) == m["scale_weight_bytes"],
            "triple weight publication mismatch")
    tokens = [int(m["triple_tokens_" + d]) for d in DOMAINS]
    counts = [int(m["prompts_" + d]) for d in DOMAINS]
    plan = partition(tokens)
    for index, group in enumerate(groups):
        n, rows = group["node"], group["workers"]
        require([r["rank"] for r in rows] == list(range(8))
                and sum(r["reward_bytes"] for r in rows) == m["bank_bytes_per_node"]
                and math.isclose(max(r["seconds"] for r in rows), m[f"triple_n{n}_seconds"]),
                "missing rank or corrupt triple telemetry")
        shared._check_parked([r["offload"] for r in rows])
        for i, r in enumerate(rows):
            require(r["step"] == 56 and r["node"] == n and r["rank"] == r["offload"]["rank"]
                    and r["optimizer_steps"] == r["scheduler_steps"] == 0
                    and r["weight_bytes"] == sync["workers"][i]["sizes"][index]
                    and r["tokens"] == tokens and r["counts"] == counts and r["domains"] == plan[n]
                    and len(bytes.fromhex(r["sha256"])) == 32 and r["reward_bytes"] > 0
                    and 0 < r["seconds"] < math.inf and 0 < r["peak_gib"] <= m["scale_reward_peak_gib"]
                    and [t["domain"] for t in r["timings"]] == [DOMAINS[d] for d in plan[n]]
                    and all(0 < t[k] < math.inf for t in r["timings"] for k in ("backward_s", "host_merge_s")),
                    "incorrect reward assignment or worker receipt")
    return proof


def verify_receipt(folder, identity):
    from d4_teachers.common import read

    folder = Path(folder)
    proof = _validate(read(folder / _FILE), identity)
    record = read(folder / "update_56.json")
    require(record["identity"] == identity and record["step"] == 56
            and record["direct"]["metrics"] == proof["metrics"]
            and all(record["domains"][d]["response_tokens"] < proof["metrics"]["triple_tokens_" + d]
                    for d in DOMAINS), "triple evidence does not match update")
    return proof
